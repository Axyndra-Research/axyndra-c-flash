#!/usr/bin/env python3
"""Decisive Falsification Test of the Softmax-Sum Interference Law: Quiet-HLC (`sink_logit`) vs Standard HLC!

Hypothesis:
  In standard softmax (`sum_j p_j = 1`), any sparse HLC head that does NOT contain the matching key
  (95/96 heads at 16K, 99.3% of heads at 64K) is mathematically forced to emit a full-magnitude
  distractor average into the residual stream, capping pure-HLC retrieval at ~O(k/nb) (measured:
  1K=99.90%, 4K=40.16%, 16K=9.70%!).

  Adding a zero-value attention sink (`sink_logit` tau_{l,h}: p_j = exp(s_j) / (exp(tau) + sum exp(s)),
  ZERO extra FLOPs, ZERO extra memory) silences all non-matching heads to ~0.000 so the 1 matching
  head writes pure +1.0 * V(val) into a silent residual stream!

Modes:
  --mode 4k_scratch   : Fast RTX 4090/3090 4K scratch A/B (standard vs Quiet-HLC 100% pure sparse + Quiet-Hybrid 75/25)
  --mode 16k_extend   : Exact PRO 6000 1K -> 4K -> 16K A/B vs standard HLC (which hit 99.90% -> 40.16% -> 9.70%)
  --mode 64k_extend   : PRO 6000 1K -> 4K -> 16K -> 64K Quiet-HLC (100% pure sparse, 16L x 16H x k=14)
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

from axyndra_c_flash import block_xor_cayley_attention
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, sample_1hop_distractor, select_dense_backend


class QuietHLCBlock(nn.Module):
    def __init__(
        self, d: int, hq: int, kind: str, sp_idx: int, n_sp: int, dense_bk: SDPBackend,
        local_blocks: int = 2, k_sh: int = 10, sink_init: float | None = 6.0,
    ):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.sp_idx, self.n_sp = kind, sp_idx, n_sp
        self.dense_bk = dense_bk
        self.local_blocks = local_blocks
        self.k_sh = k_sh
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn, self.kn = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.wg = nn.Linear(d, 2 * d, bias=False)
        self.wu = nn.Linear(d, 2 * d, bias=False)
        self.wd = nn.Linear(2 * d, d, bias=False)
        if sink_init is not None and kind != "dense":
            self.sink_logit = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32))
        else:
            self.register_parameter("sink_logit", None)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(dim=2)
        q, k = self.qn(q), self.kn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq

        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "hlc":
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=self.local_blocks, max_xor_blocks=self.k_sh,
                layer_idx=self.sp_idx, num_layers=self.n_sp, per_head=True,
                sink_logit=self.sink_logit,
            )
        elif self.kind == "swa":
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=self.local_blocks, max_xor_blocks=0,
                sink_logit=self.sink_logit,
            )
        else:
            raise ValueError(self.kind)
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        xn2 = self.n2(x)
        return x + self.wd(F.silu(self.wg(xn2)) * self.wu(xn2))


class QuietHLCNet(nn.Module):
    def __init__(
        self, n_keys: int, n_vals: int, n_dist: int, max_pos: int, arch: str, dense_bk: SDPBackend,
        d: int = 512, layers: int = 12, hq: int = 8, k_sh: int = 10, sink_init: float | None = 6.0,
    ):
        super().__init__()
        if arch == "dense_100":
            sched = ["dense"] * layers
        elif "hlc_100" in arch:
            sched = ["hlc"] * layers
        elif "hybrid_75_25_hlc" in arch:
            sched = ["dense" if (i + 1) % 4 == 0 else "hlc" for i in range(layers)]
        elif "hybrid_75_25_swa" in arch:
            sched = ["dense" if (i + 1) % 4 == 0 else "swa" for i in range(layers)]
        else:
            raise ValueError(arch)
        sp_idx = [i for i, k in enumerate(sched) if k == "hlc"]
        sp_map = {i: idx for idx, i in enumerate(sp_idx)}
        n_sp = max(1, len(sp_idx))

        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList([
            QuietHLCBlock(d, hq, sched[i], sp_map.get(i, 0), n_sp, dense_bk, 2, k_sh, sink_init)
            for i in range(layers)
        ])
        rs = 0.02 / math.sqrt(2.0 * layers)
        for b in self.blocks:
            for lin in (b.qkv, b.wg, b.wu):
                nn.init.normal_(lin.weight, 0.0, 0.02)
            for lin in (b.op, b.wd):
                nn.init.normal_(lin.weight, 0.0, rs)
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)

        hd = d // hq
        inv_f = 1.0 / (1000000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_f)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def set_k(self, k: int) -> None:
        for b in self.blocks:
            if b.kind == "hlc":
                b.k_sh = k

    def sink_stats(self) -> str:
        vals = [b.sink_logit.detach().float().cpu() for b in self.blocks if b.sink_logit is not None]
        if not vals:
            return ""
        c = torch.cat(vals)
        return f" | sink={c.mean():.2f} [{c.min():.2f},{c.max():.2f}]"

    def forward(self, ki, vi, ri, ckpt: bool = False):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.shape[1]
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blocks:
            if ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(b, h, c, s, use_reentrant=False)
            else:
                h = b(h, c, s)
        return self.head(self.ln(h))


@torch.no_grad()
def eval_batches(m, batches):
    m.eval(); ok = tot = 0
    for ki, vi, ri, y in batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = m(ki, vi, ri, ckpt=False).argmax(-1)
        mk = y != -100; ok += int((p[mk] == y[mk]).sum()); tot += int(mk.sum())
    return 100.0 * ok / tot


def run_stages(dev, dense_bk, label, arch, sink_init, n_keys, n_vals, n_dist, d, layers, hq, k_default, max_pos, stages, seed=42):
    torch.manual_seed(seed)
    m = QuietHLCNet(n_keys, n_vals, n_dist, max_pos, arch, dense_bk, d=d, layers=layers, hq=hq, k_sh=k_default, sink_init=sink_init).to(dev)
    opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
    tg = torch.Generator().manual_seed(seed * 1000 + 13)
    print(f"\n=== {label} (arch={arch}, sink_init={sink_init}, {layers}L d={d} H={hq}) ===", flush=True)
    hist = {}
    for sname, N, npairs, B, steps, k_stage, vb, use_ck in stages:
        m.set_k(k_stage)
        t0 = time.perf_counter()
        for st in range(1, steps + 1):
            sc = min(1.0, st / 30.0) if st <= 30 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 30) / max(1, steps - 30))))
            ki, vi, ri, y = sample_1hop_distractor(B, N, npairs, n_keys, n_vals, n_dist, tg, dev, split="train")
            m.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(ki, vi, ri, ckpt=use_ck).reshape(-1, n_vals + 1), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
            if st % 100 == 0 or st == steps:
                acc = eval_batches(m, vb)
                print(f"  [{label:26s} {sname:10s} k={k_stage:2d} st={st:3d}] loss={loss.item():.4f} unseen={acc:6.2f}%{m.sink_stats()}", flush=True)
                if acc >= 99.90 and st >= 200:
                    break
        dt = time.perf_counter() - t0
        final_acc = round(eval_batches(m, vb), 2)
        hist[sname] = {"unseen_acc": final_acc, "steps": st, "sec": round(dt, 1)}
    print(f"[DONE {label}] {hist}", flush=True)
    del m, opt
    torch.cuda.empty_cache()
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="4k_scratch", choices=["4k_scratch", "16k_extend", "64k_extend"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results_quiet_hlc.json"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    dense_bk, dense_bk_name = select_dense_backend(dev)
    res = {"gpu": gpu_name, "mode": args.mode, "dense_backend": dense_bk_name, "arms": {}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "4k_scratch":
        n_keys, n_vals, n_dist = 256, 256, 256
        ev_g = torch.Generator().manual_seed(99991)
        val_4k = [sample_1hop_distractor(16, 4096, 64, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(8)]
        stages = [("4k_scratch", 4096, 64, 16, 700, 6, val_4k, False)]
        for label, arch, sk in [
            ("quiet_hlc_100_sk6",        "hlc_100",        6.0),
            ("quiet_hlc_100_sk3",        "hlc_100",        3.0),
            ("quiet_hybrid_75_25_hlc",   "hybrid_75_25_hlc", 6.0),
            ("quiet_hybrid_75_25_swa",   "hybrid_75_25_swa", 6.0),
        ]:
            res["arms"][label] = run_stages(dev, dense_bk, label, arch, sk, n_keys, n_vals, n_dist, 512, 8, 8, 6, 8192, stages, args.seed)
            out_path.write_text(json.dumps(res, indent=2))

    elif args.mode == "16k_extend":
        n_keys, n_vals, n_dist = 512, 512, 256
        ev_g = torch.Generator().manual_seed(99991)
        val_1k  = [sample_1hop_distractor(16,  1024,  32, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
        val_4k  = [sample_1hop_distractor(16,  4096,  64, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
        val_16k = [sample_1hop_distractor( 8, 16384, 256, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(8)]
        # Stage 1 uses k=2 at 1K (so ALL 96 heads wake up with ~6x cover instead of 4 heads monopolizing 100%!)
        # Stage 2 uses k=4 at 4K (~3x cover across all 96 heads!)
        # Stage 3 uses k=10 at 16K (~1.88x cover across all 96 heads!)
        stages_pure = [
            ("stage1_1k",  1024,  32, 32, 400,  2, val_1k,  False),
            ("stage2_4k",  4096,  64, 16, 400,  4, val_4k,  False),
            ("stage3_16k",16384, 256,  8, 600, 10, val_16k, True),
        ]
        stages_hyb = [
            ("stage1_1k",  1024,  32, 32, 300, 10, val_1k,  False),
            ("stage2_4k",  4096,  64, 16, 300, 10, val_4k,  False),
            ("stage3_16k",16384, 256,  8, 600, 10, val_16k, True),
        ]
        for label, arch, sk, stg in [
            ("quiet_hlc_100_sk6",        "hlc_100",          6.0, stages_pure),
            ("quiet_hybrid_75_25_hlc",   "hybrid_75_25_hlc", 6.0, stages_hyb),
            ("quiet_hybrid_75_25_swa",   "hybrid_75_25_swa", 6.0, stages_hyb),
        ]:
            res["arms"][label] = run_stages(dev, dense_bk, label, arch, sk, n_keys, n_vals, n_dist, 512, 12, 8, 10, 32768, stg, args.seed)
            out_path.write_text(json.dumps(res, indent=2))

    elif args.mode == "64k_extend":
        n_keys, n_vals, n_dist = 2048, 2048, 256
        ev_g = torch.Generator().manual_seed(99991)
        val_1k  = [sample_1hop_distractor(16,  1024,   32, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
        val_4k  = [sample_1hop_distractor(16,  4096,   64, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
        val_16k = [sample_1hop_distractor( 4, 16384,  256, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
        val_64k = [sample_1hop_distractor( 2, 65536, 1024, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
        stages = [
            ("stage1_1k",  1024,   32, 32, 300,  1, val_1k,  False),
            ("stage2_4k",  4096,   64, 16, 300,  2, val_4k,  False),
            ("stage3_16k",16384,  256,  8, 400,  6, val_16k, True),
            ("stage4_64k",65536, 1024,  2, 600, 14, val_64k, True),
        ]
        res["arms"]["quiet_hlc_100_sk6_64k"] = run_stages(dev, dense_bk, "quiet_hlc_100_sk6_64k", "hlc_100", 6.0, n_keys, n_vals, n_dist, 1024, 16, 16, 14, 65536, stages, args.seed)
        out_path.write_text(json.dumps(res, indent=2))

    print(f"DONE_QUIET_HLC -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
