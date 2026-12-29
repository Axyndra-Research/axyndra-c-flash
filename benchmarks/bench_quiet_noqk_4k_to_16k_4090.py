#!/usr/bin/env python3
"""NO-QKNorm Quiet-HLC (Fixed vs Adaptive Sink) 1500-step 4K -> 16K Active-Distractor Push (RTX 4090).

Follows up on the 450-step RTX 4090 phase transition (`quiet_NO_QKNORM_sk6`: 19.9% @300 -> 44.3% @400 -> 57.3% @450,
beating std_NO_QKNORM 20.6%, QK-Norm SCALE3 20.9%, and even Hybrid 75/25 36.7%).
Tests 100% pure sparse HLC (ZERO dense layers, NO QK-RMSNorm, exact 0.000% unseen pools, 256 active distractors):
  - 1K (k=4, 400 st) -> 4K (k=6, 1500 st + 8K 2x extrapolation + 7-metric diagnostics) -> 16K (k=10, 1200 st)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from axyndra_c_flash import block_xor_cayley_attention
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, sample_1hop_distractor
from benchmarks.bench_quiet_adaptive_diagnostics import run_mechanistic_diagnostics


class PureQuietBlock(nn.Module):
    def __init__(self, d: int, hq: int, layer_idx: int, num_layers: int, k_sh: int, sink_init: float | None, adaptive_sink: bool):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.layer_idx, self.num_layers, self.k_sh = layer_idx, num_layers, k_sh
        self.adaptive_sink = adaptive_sink
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init))) if sink_init is not None else None
        self.beta = None
        self.temp = None
        self.qn = None
        self.kn = None

    def _qkv_rot(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        return q, k, v

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self._qkv_rot(x, cos, sin)
        y = block_xor_cayley_attention(
            q, k, v, block_size=32, local_blocks=2, max_xor_blocks=self.k_sh,
            layer_idx=self.layer_idx, num_layers=self.num_layers, per_head=True,
            sink_logit=self.sink, adaptive_sink=self.adaptive_sink,
        )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class PureQuietNet(nn.Module):
    def __init__(self, n_keys, n_vals, n_dist, sink_init, adaptive_sink, d=512, layers=8, hq=8, max_n=32768):
        super().__init__()
        self.d, self.layers, self.hq = d, layers, hq
        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([PureQuietBlock(d, hq, l, layers, 4, sink_init, adaptive_sink) for l in range(layers)])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_n, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])
        self.use_ckpt = False

    def forward(self, ki, vi, ri):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.size(1)
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blks:
            if self.use_ckpt and self.training:
                h = checkpoint(b, h, c, s, use_reentrant=False)
            else:
                h = b(h, c, s)
        return self.head(self.ln(h))


@torch.no_grad()
def eval_batches(m, vb):
    m.eval()
    ok = tot = 0
    for ki, vi, ri, y in vb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = m(ki, vi, ri).argmax(-1)
        mk = y != -100
        ok += int((p[mk] == y[mk]).sum())
        tot += int(mk.sum())
    return 100.0 * ok / tot


def main():
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    n_keys, n_vals, n_dist = 256, 256, 256
    ev_g = torch.Generator().manual_seed(99991)
    val_1k = [sample_1hop_distractor(16, 1024, 32, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
    val_4k = [sample_1hop_distractor(16, 4096, 64, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
    val_8k = [sample_1hop_distractor(8, 8192, 64, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
    val_16k = [sample_1hop_distractor(4, 16384, 128, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]

    out_p = Path("benchmarks/results_quiet_noqk_4k_16k_4090.json")
    res = {"gpu": gpu, "exact_zero_overlap": True, "active_distractors": n_dist, "arms": {}}
    print(f"=== NO-QKNORM PURE QUIET-HLC 4K->16K PUSH on {gpu} (8L x 8H, ZERO DENSE LAYERS) ===", flush=True)

    arms = [
        ("pure_noQK_fixed_sk6",  6.0, False),
        ("pure_noQK_adapt_d1.5", 1.5, True),
        ("pure_noQK_adapt_d2.5", 2.5, True),
        ("pure_noQK_adapt_d3.5", 3.5, True),
    ]

    for label, sink_init, adapt in arms:
        torch.manual_seed(42)
        m = PureQuietNet(n_keys, n_vals, n_dist, sink_init, adapt).to(dev)
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42013)
        arm_out = {}
        t0 = time.perf_counter()
        print(f"\n=== {label} (sink_init={sink_init}, adaptive={adapt}) ===", flush=True)

        # Stage 1: 1K (k=4, 400 st), Stage 2: 4K (k=6, 1500 st), Stage 3: 16K (k=10, 1200 st, only if 4K >= 80%!)
        for sn, N, npa, B, ga, steps, ks, vb in [
            ("1K",  1024,  32, 32, 1,  400,  4, val_1k),
            ("4K",  4096,  64, 16, 1, 1500,  6, val_4k),
            ("16K", 16384, 128, 4, 2, 1200, 10, val_16k),
        ]:
            if sn == "16K" and arm_out.get("4K", {}).get("final_unseen", 0.0) < 75.0:
                print(f"  [{label}] Skipping 16K stage because 4K={arm_out['4K']['final_unseen']:.2f}% < 75%", flush=True)
                continue
            m.use_ckpt = (N >= 16384)
            for b in m.blks:
                b.k_sh = ks
            hist = []
            acc = 0.0
            for st in range(1, steps + 1):
                sc = min(1.0, st / 40.0) if st <= 40 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / max(1, steps - 40))))
                opt.zero_grad()
                tot_loss = 0.0
                for _ in range(ga):
                    ki, vi, ri, y = sample_1hop_distractor(B, N, npa, n_keys, n_vals, n_dist, tg, dev, "train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(m(ki, vi, ri).reshape(-1, n_vals + 1), y.reshape(-1), ignore_index=-100) / ga
                    loss.backward()
                    tot_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(sc)
                if st % 100 == 0 or st == steps:
                    acc = eval_batches(m, vb)
                    sv = torch.cat([b.sink.detach().float().cpu() for b in m.blks])
                    hist.append({"step": st, "loss": round(tot_loss, 4), "unseen": round(acc, 2)})
                    print(f"  [{label:20s} {sn:3s} k={ks:2d} st={st:4d}] loss={tot_loss:.4f} unseen={acc:6.2f}% | sink={sv.mean():.2f}[{sv.min():.2f},{sv.max():.2f}]", flush=True)
                    if acc >= 99.90 and st >= 250:
                        break
            arm_out[sn] = {"final_unseen": round(acc, 2), "final_loss": round(tot_loss, 4), "steps_run": st, "history": hist}
            if sn == "4K":
                # Zero-shot 8K extrapolation (k=8 for 100% coverage at 8K) + 7-metric 4K diagnostics
                for b in m.blks:
                    b.k_sh = 8
                ex8 = eval_batches(m, val_8k)
                for b in m.blks:
                    b.k_sh = 6
                diag = run_mechanistic_diagnostics(m, val_4k[0])
                arm_out["4K"]["extrap_8K_zeroshot"] = round(ex8, 2)
                arm_out["4K"]["diagnostics"] = diag
                mt, nm = diag["matching"], diag["non_matching"]
                print(
                    f"  [4K DIAG {label}] extrap_8K={ex8:5.2f}% | MATCH s*={mt['correct_logit']:.2f} maxD={mt['max_dist_logit']:.2f} "
                    f"margin={mt['margin']:+.2f} p*={mt['correct_prob']:.3f} pSink={mt['sink_prob']:.3f} ||O||={mt['out_norm']:.2f} | "
                    f"NOMATCH pSink={nm['sink_prob']:.3f} ||O||={nm['out_norm']:.2f} | ||K_st||/||K_ds||={diag['k_norm_ratio_stored_over_dist']:.2f}x",
                    flush=True,
                )

        arm_out["elapsed_s"] = round(time.perf_counter() - t0, 1)
        res["arms"][label] = arm_out
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt
        torch.cuda.empty_cache()

    print(f"DONE_NOQK_4K_16K -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
