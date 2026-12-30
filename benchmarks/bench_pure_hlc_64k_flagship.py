#!/usr/bin/env python3
"""Flagship 16L x 16H (d=1024, 208.8M) 4K -> 16K (256 pairs) -> 64K (1,024 pairs, k=16) Pure Sparse HLC Scaling Suite.

Uses the verified zero-overlap, 50/50 parity-balanced `3529a35` partition with 3-split (`seen / unseen / all`) reporting,
proper GPT-2 residual initialization (`0.02 / sqrt(2*L)`), and the proven Q-Norm + Adaptive Quiet-HLC (`delta_0 = 0.0`)
recipes from our `2x2` factorial!

Arms:
  1. `pure_QKboth_adapt_d0.0`          : 100% PURE SPARSE (0 dense layers), QK-RMSNorm, adaptive sink delta_0=0.0
  2. `pure_Qonly_adapt_d0.0`           : 100% PURE SPARSE (0 dense layers), Q-only RMSNorm, adaptive sink delta_0=0.0
  3. `hybrid_87.5_12.5_QKboth_adapt_d0`: 87.5% HLC + 2 global layers at [0, 8], QK-RMSNorm, adaptive sink delta_0=0.0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from axyndra_c_flash import block_xor_cayley_attention
from axyndra_c_flash.mqar_partition import sample_balanced_vals
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid


def sample_long_mqar(
    B: int, N: int, n_pairs: int, n_keys: int, n_vals: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str = "train",
):
    """Randomized stored positions in `[0 .. N//2)` and randomized query positions in `[N//2 .. N)`.
    All remaining positions filled with `n_dist` active random distractor IDs. Exact 0% overlap, 50/50 parity.
    """
    k_dist_off = n_keys + 1
    v_dist_off = n_vals + 1
    ki = torch.randint(k_dist_off, k_dist_off + n_dist, (B, N), generator=gen, dtype=torch.long)
    vi = torch.randint(v_dist_off, v_dist_off + n_dist, (B, N), generator=gen, dtype=torch.long)
    ri = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    half = N // 2
    for b in range(B):
        spos = torch.randperm(half, generator=gen)[:n_pairs]
        keys = torch.randperm(n_keys, generator=gen)[:n_pairs] + 1
        vals = sample_balanced_vals(keys, n_keys, n_vals, split, gen)
        ki[b, spos] = keys
        vi[b, spos] = vals
        ri[b, spos] = 1
        qo = torch.randperm(n_pairs, generator=gen)
        qpos = half + torch.randperm(N - half, generator=gen)[:n_pairs]
        ki[b, qpos] = keys[qo]
        vi[b, qpos] = 0
        ri[b, qpos] = 2
        y[b, qpos] = vals[qo]
    return ki.to(dev), vi.to(dev), ri.to(dev), y.to(dev)


class FlagshipBlock(nn.Module):
    def __init__(
        self, d: int, hq: int, kind: str, sp_idx: int, n_sp: int, total_layers: int,
        q_norm: bool, k_norm: bool, sink_init: float | None, adaptive_sink: bool,
    ):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.sp_idx, self.n_sp = kind, sp_idx, n_sp
        self.k_sh = 4
        self.adaptive_sink = adaptive_sink
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn = nn.RMSNorm(self.hd) if q_norm else None
        self.kn = nn.RMSNorm(self.hd) if k_norm else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        # GPT-2 residual init so 16-layer stack maintains clean gradients from step 1!
        res_std = 0.02 / math.sqrt(2.0 * total_layers)
        nn.init.normal_(self.qkv.weight, 0.0, 0.02)
        nn.init.normal_(self.op.weight, 0.0, res_std)
        nn.init.normal_(self.mlp[0].weight, 0.0, 0.02)
        nn.init.normal_(self.mlp[2].weight, 0.0, res_std)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].bias)
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32)) if (sink_init is not None and kind != "dense") else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        if self.qn is not None:
            q = self.qn(q)
        if self.kn is not None:
            k = self.kn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.kind == "dense":
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=2, max_xor_blocks=self.k_sh,
                layer_idx=self.sp_idx, num_layers=self.n_sp, per_head=True,
                sink_logit=self.sink, adaptive_sink=self.adaptive_sink,
            )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class FlagshipNet(nn.Module):
    def __init__(
        self, n_keys, n_vals, n_dist, arch_mode: str, q_norm: bool, k_norm: bool,
        sink_init: float | None, adaptive_sink: bool, d=1024, layers=16, hq=16, max_n=131072,
    ):
        super().__init__()
        self.d, self.layers, self.hq = d, layers, hq
        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)

        if arch_mode == "dense":
            sched = ["dense"] * layers
        elif arch_mode == "hybrid_87.5":
            # 2 global layers at [0, layers//2], 14 pure HLC layers (87.5% sparse!)
            sched = ["dense" if (l == 0 or l == layers // 2) else "hlc" for l in range(layers)]
        else:
            sched = ["hlc"] * layers
        sp_layers = [l for l, t in enumerate(sched) if t == "hlc"]
        sp_map = {l: i for i, l in enumerate(sp_layers)}
        n_sp = max(1, len(sp_layers))

        self.blks = nn.ModuleList([
            FlagshipBlock(d, hq, sched[l], sp_map.get(l, 0), n_sp, layers, q_norm, k_norm, sink_init, adaptive_sink)
            for l in range(layers)
        ])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e7 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_n, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])
        self.use_ckpt = False

    def forward_queries(self, ki, vi, ri, y):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.size(1)
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blks:
            if self.use_ckpt and self.training:
                h = checkpoint(b, h, c, s, use_reentrant=False)
            else:
                h = b(h, c, s)
        mk = (y != -100)
        return self.head(self.ln(h[mk])), y[mk]


@torch.no_grad()
def eval_long(m: FlagshipNet, val_batches) -> float:
    m.eval()
    ok = tot = 0
    for ki, vi, ri, y in val_batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, yt = m.forward_queries(ki, vi, ri, y)
        ok += int((logits.argmax(-1) == yt).sum())
        tot += int(yt.numel())
    return 100.0 * ok / tot


@torch.no_grad()
def eval_3splits(m: FlagshipNet, vd: dict) -> dict:
    return {sp: round(eval_long(m, vb), 2) for sp, vb in vd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="pure_QKboth_adapt_d0.0,pure_Qonly_adapt_d0.0,hybrid_87.5_12.5_QKboth_adapt_d0")
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    n_keys, n_vals, n_dist = 2048, 2048, 512

    print(f"=== FLAGSHIP {args.layers}L x {args.heads}H (d={args.d}) 4K->16K->64K (3529a35 3-SPLIT) on {gpu} ===", flush=True)
    evg = torch.Generator().manual_seed(99977)
    mk3 = lambda B, N, P, nb: {sp: [sample_long_mqar(B, N, P, n_keys, n_vals, n_dist, evg, dev, sp) for _ in range(nb)] for sp in ("train", "unseen", "all")}
    val_1k = mk3(16,  1024,   32, 3)
    val_4k = mk3(16,  4096,   64, 3)
    val_16k = mk3(4, 16384,  256, 3)
    val_64k = mk3(2, 65536, 1024, 2)
    val_128k = mk3(1, 131072, 2048, 2)

    arm_specs = {
        # (arch_mode, q_norm, k_norm, sink_init, adaptive_sink)
        "pure_QKboth_adapt_d0.0":           ("hlc",         True,  True,  0.0, True),
        "pure_Qonly_adapt_d0.0":            ("hlc",         True,  False, 0.0, True),
        "hybrid_87.5_12.5_QKboth_adapt_d0": ("hybrid_87.5", True,  True,  0.0, True),
        "dense_100_control":                ("dense",       True,  True,  None, False),
    }
    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "gpu": gpu, "d": args.d, "layers": args.layers, "heads": args.heads,
        "n_keys": n_keys, "n_vals": n_vals, "n_dist": n_dist,
        "partition": "parity_balanced_50_50_zero_overlap", "arms": {},
    }

    for label in wanted:
        arch_mode, qn, kn, sink_init, adapt = arm_specs[label]
        torch.manual_seed(42)
        m = FlagshipNet(n_keys, n_vals, n_dist, arch_mode, qn, kn, sink_init, adapt, d=args.d, layers=args.layers, hq=args.heads).to(dev)
        n_params = sum(p.numel() for p in m.parameters())
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42077)
        print(f"\n=== {label} (params={n_params/1e6:.1f}M, mode={arch_mode}, qn={qn}, kn={kn}, delta0={sink_init}) ===", flush=True)
        arm_out = {"params_M": round(n_params / 1e6, 2), "arch_mode": arch_mode, "q_norm": qn, "k_norm": kn, "stages": {}}
        t_arm = time.perf_counter()

        # Curriculum: 1K (until >=98%) -> 4K (64 pairs) -> 16K (256 pairs, k=10) -> 64K (1024 pairs, k=16 = 2.002x double cover!)
        stages = [
            ("1K",   1024,   32, 32, 1,  900,  4, val_1k,  98.50),
            ("4K",   4096,   64, 16, 1,  900,  6, val_4k,  99.60),
            ("16K", 16384,  256,  8, 1,  900, 10, val_16k, 99.50),
            ("64K", 65536, 1024,  2, 4,  800, 16, val_64k, 99.00),
        ]

        for sn, N, npa, B, ga, max_st, ks, vd, stop_acc in stages:
            m.use_ckpt = (N >= 16384)
            for b in m.blks:
                b.k_sh = ks
            hist = []
            acc = 0.0
            zs = eval_long(m, vd["unseen"]) if sn != "1K" else 0.0
            if sn != "1K":
                print(f"  [{label:32s} {sn:3s} k={ks:2d} st=   0] zeroshot_unseen={zs:6.2f}%", flush=True)

            torch.cuda.synchronize(); t_st = time.perf_counter()
            step_times = []
            for st in range(1, max_st + 1):
                sc = min(1.0, st / 40.0) if st <= 40 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / max(1, max_st - 40))))
                t0 = time.perf_counter()
                opt.zero_grad()
                tot_loss = 0.0
                for _ in range(ga):
                    ki, vi, ri, y = sample_long_mqar(B, N, npa, n_keys, n_vals, n_dist, tg, dev, "train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, yt = m.forward_queries(ki, vi, ri, y)
                        loss = F.cross_entropy(logits, yt) / ga
                    loss.backward()
                    tot_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(sc)
                if st >= 5 and len(step_times) < 20:
                    torch.cuda.synchronize()
                    step_times.append(1000.0 * (time.perf_counter() - t0))

                if st % 100 == 0 or st == max_st:
                    acc = eval_long(m, vd["unseen"])
                    svals = [b.sink.detach().float().cpu() for b in m.blks if b.sink is not None]
                    ex = f" | delta={torch.cat(svals).mean():+.2f}[{torch.cat(svals).min():+.2f},{torch.cat(svals).max():+.2f}]" if svals else ""
                    ms_step = sum(step_times) / max(1, len(step_times))
                    hist.append({"step": st, "loss": round(tot_loss, 4), "unseen": round(acc, 2)})
                    print(f"  [{label:32s} {sn:3s} k={ks:2d} st={st:4d}] loss={tot_loss:.4f} unseen={acc:6.2f}% ({ms_step:.0f}ms/st){ex}", flush=True)
                    if acc >= stop_acc and st >= 200:
                        break

            sp3 = eval_3splits(m, vd)
            ms_avg = round(sum(step_times) / max(1, len(step_times)), 1)
            tok_s = round((B * ga * N) / max(1e-3, ms_avg / 1000.0), 0)
            arm_out["stages"][sn] = {
                "N": N, "pairs": npa, "k_shifts": ks,
                "zeroshot_unseen": round(zs, 2),
                "splits": sp3,
                "final_unseen": sp3["unseen"],
                "final_loss": round(tot_loss, 4),
                "steps_run": st,
                "ms_per_step": ms_avg,
                "tok_per_sec": tok_s,
                "stage_s": round(time.perf_counter() - t_st, 1),
                "history": hist,
            }
            print(f"  [3-SPLIT {label:32s} {sn:3s}] seen={sp3['train']:6.2f}% | unseen={sp3['unseen']:6.2f}% | all={sp3['all']:6.2f}% | {ms_avg:.0f}ms/st ({tok_s:.0f} tok/s)", flush=True)
            res["arms"][label] = arm_out
            out_p.write_text(json.dumps(res, indent=2))
            if sn in ("4K", "16K") and sp3["unseen"] < 75.0:
                print(f"  [{label}] Stopping early after {sn} because unseen={sp3['unseen']:.2f}% < 75%", flush=True)
                break

        if "64K" in arm_out["stages"]:
            for b in m.blks:
                b.k_sh = 16
            zs128 = eval_3splits(m, val_128k)
            arm_out["zeroshot_128K_3splits"] = zs128
            print(f"  [128K ZEROSHOT {label:32s}] seen={zs128['train']:6.2f}% | unseen={zs128['unseen']:6.2f}% | all={zs128['all']:6.2f}%", flush=True)

        arm_out["total_s"] = round(time.perf_counter() - t_arm, 1)
        res["arms"][label] = arm_out
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt
        torch.cuda.empty_cache()

    print(f"DONE_FLAGSHIP_64K_V2 -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
