#!/usr/bin/env python3
"""Flagship 16L x 16H (d=1024) 4K -> 16K -> 64K Pure Sparse HLC & Adaptive Quiet-HLC Scaling Benchmark.

Tests the exact `16L x 16H, head_dim=64` architecture that achieved `46.41x` (k=16 double-cover) on RTX 3090
and `30.83x` (k=8) / `27.62x` (k=14) on PRO 6000, with ZERO dense global layers (`100%` pure sparse) and NO QK-RMSNorm!

Difficulty Matrix (exact 0.000% unseen holdout pools, randomized stored AND query positions, 512 active distractors):
  - Stage 0 (warmup):  1K (N= 1,024,    32 pairs, k= 4)
  - Stage 1 (4K):      4K (N= 4,096,    64 pairs, k= 4)  [target: 99.9%]
  - Stage 2 (16K):    16K (N=16,384,   256 pairs, k= 8)  [target: 99.0%]
  - Stage 3 (64K):    64K (N=65,536, 1,024 pairs, k=16)  [target: 98.0%+, 2.002x double coverage!]
  - Zero-shot extrap: 128K (N=131,072, 2,048 pairs, k=16)

Arms:
  1. `pure_hlc_100_noQK`         : 100% pure sparse HLC (zero dense layers, no sink, no QK-Norm)
  2. `pure_quiet_adapt_d2_noQK`  : 100% pure sparse HLC + Adaptive Sink tau = log(n_i) + delta (delta_0=+2.0)
  3. `dense_100_control`         : Matched 100% dense FlashAttention-2 control (1K -> 4K -> 16K + 64K step timing)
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
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid

_POOL_CACHE: dict[tuple[int, int, str], list[torch.Tensor]] = {}


def _is_unseen(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (((k * 2654435761) ^ (v * 2246822519)) & 0xFFFFFFFF) % 10 == 0


def _sample_exact_vals(keys: torch.Tensor, n_keys: int, n_vals: int, split: str, gen: torch.Generator) -> torch.Tensor:
    ck = (n_keys, n_vals, split)
    pools = _POOL_CACHE.get(ck)
    if pools is None:
        want = (split == "unseen")
        all_v = torch.arange(1, n_vals + 1, dtype=torch.long)
        pools = [torch.empty(0, dtype=torch.long)]
        for k_id in range(1, n_keys + 1):
            valid = all_v[_is_unseen(torch.full_like(all_v, k_id), all_v) == want]
            assert valid.numel() > 0
            pools.append(valid)
        _POOL_CACHE[ck] = pools
    vals = torch.empty_like(keys)
    r = torch.randint(0, 1 << 30, keys.shape, generator=gen, dtype=torch.long)
    for i, k_id in enumerate(keys.tolist()):
        p = pools[k_id]
        vals[i] = p[int(r[i].item()) % p.numel()]
    assert bool((_is_unseen(keys, vals) == (split == "unseen")).all().item()), "Unseen holdout leak!"
    return vals


def sample_long_mqar(
    B: int, N: int, n_pairs: int, n_keys: int, n_vals: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str = "train",
):
    """Randomized stored positions in `[0 .. N//2)` and randomized query positions in `[N//2 .. N)`.
    All remaining positions filled with active random distractor tokens (`n_dist` distinct noise IDs).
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
        vals = _sample_exact_vals(keys, n_keys, n_vals, split, gen)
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
    def __init__(self, d: int, hq: int, kind: str, layer_idx: int, num_layers: int, sink_init: float | None, adaptive_sink: bool):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.layer_idx, self.num_layers = kind, layer_idx, num_layers
        self.k_sh = 4
        self.adaptive_sink = adaptive_sink
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32)) if (sink_init is not None and kind != "dense") else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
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
                layer_idx=self.layer_idx, num_layers=self.num_layers, per_head=True,
                sink_logit=self.sink, adaptive_sink=self.adaptive_sink,
            )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class FlagshipNet(nn.Module):
    def __init__(self, n_keys, n_vals, n_dist, kind, sink_init, adaptive_sink, d=1024, layers=16, hq=16, max_n=131072):
        super().__init__()
        self.d, self.layers, self.hq = d, layers, hq
        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([FlagshipBlock(d, hq, kind, l, layers, sink_init, adaptive_sink) for l in range(layers)])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        # High RoPE base 1e7 so 64K & 128K relative positions remain crisp without aliasing
        inv = 1.0 / (1e7 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_n, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])
        self.use_ckpt = False

    def forward_queries(self, ki, vi, ri, y):
        """Run full causal backbone and project ONLY supervised query positions (zero mathematical change, huge VRAM/speed win at 64K!)."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="pure_hlc_100_noQK,pure_quiet_adapt_d2_noQK,dense_100_control")
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    n_keys, n_vals, n_dist = 2048, 2048, 512

    print(f"=== FLAGSHIP {args.layers}L x {args.heads}H (d={args.d}) 4K->16K->64K PURE SPARSE HLC BENCHMARK on {gpu} ===", flush=True)
    print(f"Precomputing exact 0.000%-leak pools (n_keys={n_keys}, n_vals={n_vals}, n_dist={n_dist})...", flush=True)
    evg = torch.Generator().manual_seed(99977)
    val_1k = [sample_long_mqar(16,  1024,   32, n_keys, n_vals, n_dist, evg, dev, "unseen") for _ in range(4)]
    val_4k = [sample_long_mqar(16,  4096,   64, n_keys, n_vals, n_dist, evg, dev, "unseen") for _ in range(4)]
    val_16k = [sample_long_mqar(4, 16384,  256, n_keys, n_vals, n_dist, evg, dev, "unseen") for _ in range(4)]
    val_64k = [sample_long_mqar(2, 65536, 1024, n_keys, n_vals, n_dist, evg, dev, "unseen") for _ in range(2)]
    val_128k = [sample_long_mqar(1, 131072, 2048, n_keys, n_vals, n_dist, evg, dev, "unseen") for _ in range(2)]

    arm_specs = {
        "pure_hlc_100_noQK":        ("hlc",   None, False),
        "pure_quiet_adapt_d2_noQK": ("hlc",    2.0, True),
        "dense_100_control":        ("dense", None, False),
    }
    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "gpu": gpu, "d": args.d, "layers": args.layers, "heads": args.heads,
        "n_keys": n_keys, "n_vals": n_vals, "n_dist": n_dist, "exact_zero_overlap": True, "arms": {},
    }

    for label in wanted:
        kind, sink_init, adapt = arm_specs[label]
        torch.manual_seed(42)
        m = FlagshipNet(n_keys, n_vals, n_dist, kind, sink_init, adapt, d=args.d, layers=args.layers, hq=args.heads).to(dev)
        n_params = sum(p.numel() for p in m.parameters())
        opt = MuonHybrid(m, lr2=1.2e-2, lr1=1.5e-3)
        tg = torch.Generator().manual_seed(42077)
        print(f"\n=== {label} (params={n_params/1e6:.1f}M, kind={kind}, sink={sink_init}, adapt={adapt}) ===", flush=True)
        arm_out = {"params_M": round(n_params / 1e6, 2), "stages": {}}
        t_arm = time.perf_counter()

        # Curriculum: 1K (warmup) -> 4K (64 pairs) -> 16K (256 pairs) -> 64K (1024 pairs, k=16 = 2.002x double cover!)
        stages = [
            ("1K",   1024,   32, 32, 1,  400,  4, val_1k,  99.80),
            ("4K",   4096,   64, 16, 1,  800,  4, val_4k,  99.90),
            ("16K", 16384,  256,  8, 1,  900,  8, val_16k, 99.60),
            ("64K", 65536, 1024,  2, 4,  800, 16, val_64k, 99.20),
        ]

        for sn, N, npa, B, ga, max_st, ks, vb, stop_acc in stages:
            if kind == "dense" and sn == "64K":
                # Measure exact dense 64K ms/step on 3 steps + zero-shot 64K eval (full 800 dense 64K steps would take hours!)
                m.use_ckpt = True
                zs64 = eval_long(m, val_64k)
                torch.cuda.synchronize(); ts0 = time.perf_counter()
                for _ in range(3):
                    opt.zero_grad()
                    ki, vi, ri, y = sample_long_mqar(B, N, npa, n_keys, n_vals, n_dist, tg, dev, "train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, yt = m.forward_queries(ki, vi, ri, y)
                        loss = F.cross_entropy(logits, yt)
                    loss.backward()
                torch.cuda.synchronize()
                ms_micro = 1000.0 * (time.perf_counter() - ts0) / 3.0
                arm_out["stages"]["64K_timing_and_zeroshot"] = {
                    "zeroshot_64K_unseen": round(zs64, 2),
                    "ms_per_microbatch_B2": round(ms_micro, 1),
                    "est_ms_per_step_B8": round(ms_micro * ga, 1),
                }
                print(f"  [{label:26s} 64K TIMING] zeroshot_64K={zs64:6.2f}% | B=2 microbatch={ms_micro:.1f}ms (B=8 step={ms_micro*ga:.1f}ms)", flush=True)
                continue

            m.use_ckpt = (N >= 16384)
            for b in m.blks:
                b.k_sh = ks
            hist = []
            acc = 0.0
            # Zero-shot transfer check at start of 4K/16K/64K
            zs = eval_long(m, vb) if sn != "1K" else 0.0
            if sn != "1K":
                print(f"  [{label:26s} {sn:3s} k={ks:2d} st=   0] zeroshot_unseen={zs:6.2f}%", flush=True)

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
                    acc = eval_long(m, vb)
                    ex = ""
                    if sink_init is not None:
                        sv = torch.cat([b.sink.detach().float().cpu() for b in m.blks])
                        ex = f" | sink={sv.mean():.2f}[{sv.min():.2f},{sv.max():.2f}]"
                    ms_step = sum(step_times) / max(1, len(step_times))
                    hist.append({"step": st, "loss": round(tot_loss, 4), "unseen": round(acc, 2)})
                    print(f"  [{label:26s} {sn:3s} k={ks:2d} st={st:4d}] loss={tot_loss:.4f} unseen={acc:6.2f}% ({ms_step:.0f}ms/st){ex}", flush=True)
                    if acc >= stop_acc and st >= 200:
                        break

            ms_avg = round(sum(step_times) / max(1, len(step_times)), 1)
            tok_s = round((B * ga * N) / max(1e-3, ms_avg / 1000.0), 0)
            arm_out["stages"][sn] = {
                "N": N, "pairs": npa, "k_shifts": ks,
                "zeroshot_unseen": round(zs, 2),
                "final_unseen": round(acc, 2),
                "final_loss": round(tot_loss, 4),
                "steps_run": st,
                "ms_per_step": ms_avg,
                "tok_per_sec": tok_s,
                "stage_s": round(time.perf_counter() - t_st, 1),
                "history": hist,
            }
            out_p.write_text(json.dumps(res, indent=2))
            if sn == "16K" and acc < 80.0 and kind != "dense":
                print(f"  [{label}] Stopping before 64K because 16K={acc:.2f}% < 80%", flush=True)
                break

        # Zero-shot 128K evaluation after 64K training!
        if kind != "dense" and "64K" in arm_out["stages"]:
            for b in m.blks:
                b.k_sh = 16
            zs128 = eval_long(m, val_128k)
            arm_out["zeroshot_128K_unseen"] = round(zs128, 2)
            print(f"  [{label:26s} 128K ZEROSHOT (k=16, 2048 pairs!)] unseen={zs128:6.2f}%", flush=True)

        arm_out["total_s"] = round(time.perf_counter() - t_arm, 1)
        res["arms"][label] = arm_out
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt
        torch.cuda.empty_cache()

    print(f"DONE_FLAGSHIP_64K -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
