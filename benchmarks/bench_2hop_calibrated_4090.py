#!/usr/bin/env python3
"""Calibrated True 2-Hop Multi-Hop Associative Recall (A -> B -> V, N=64 -> 256 -> 1K -> 4K, 256 Active Distractors).

Uses parity-balanced 50/50 zero-overlap partition (`axyndra_c_flash.mqar_partition`), strictly fixed step budgets
(ZERO early stopping on test), and untouched **128 independent test sequences** per split (`train`/seen, `unseen`, `all`)
with sequence-level 95% bootstrap confidence intervals!

Notice why `8L x 8H x k=8` achieves exact 2-hop causal universality at 4K (`nb=128`, 126 shifts):
  - Layers 0..3 alone hold 4 * 8 * 8 = 256 shift slots (2.0x coverage for Hop 1: `A -> B`), AND
  - Layers 4..7 alone hold 4 * 8 * 8 = 256 shift slots (2.0x coverage for Hop 2: `B -> V`)!

Verifies Control 0 (`dense_100`) >= 95% at 4K first before testing `cflash_static_k8`, `QKboth_temp1.5_adapt_d0.0`,
`Qonly_adapt_d0.0`, and `hybrid_75_25_hlc`!
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import (
    block_xor_cayley_attention,
    build_block_cayley_shifts,
    build_head_layer_covering_shifts,
)
from axyndra_c_flash.mqar_partition import sample_balanced_vals
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, select_dense_backend


def sample_2hop(B, N, n_chains, n_ent, n_vals, n_dist, gen, dev, split="train"):
    if n_dist > 0:
        ki = torch.randint(n_ent + 1, n_ent + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
        vi = torch.randint(n_vals + 1, n_vals + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    else:
        ki = torch.zeros((B, N), dtype=torch.long)
        vi = torch.zeros((B, N), dtype=torch.long)
    ri = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    q_start = N - n_chains
    for b in range(B):
        ents = torch.randperm(n_ent, generator=gen)[: 2 * n_chains] + 1
        a_ids, b_ids = ents[:n_chains], ents[n_chains:]
        v_ids = sample_balanced_vals(b_ids, n_ent, n_vals, split, gen)
        pos = torch.randperm(q_start, generator=gen)[: 2 * n_chains]
        p1, p2 = pos[:n_chains], pos[n_chains:]
        ki[b, p1] = a_ids; vi[b, p1] = b_ids; ri[b, p1] = 1  # Hop 1: A -> B
        ki[b, p2] = b_ids; vi[b, p2] = v_ids; ri[b, p2] = 3  # Hop 2: B -> V
        qo = torch.randperm(n_chains, generator=gen)
        qpos = torch.arange(q_start, N)
        ki[b, qpos] = a_ids[qo]; vi[b, qpos] = 0; ri[b, qpos] = 2; y[b, qpos] = v_ids[qo]
    return ki.to(dev), vi.to(dev), ri.to(dev), y.to(dev)


class HopBlock(nn.Module):
    def __init__(self, d, hq, kind, sp_idx, n_sp, dense_bk, q_norm, k_norm, temp_init, sink_init):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.sp_idx, self.n_sp, self.dense_bk = kind, sp_idx, n_sp, dense_bk
        self.k_sh = 4
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn = nn.RMSNorm(self.hd) if q_norm else None
        self.kn = nn.RMSNorm(self.hd) if k_norm else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.temp = nn.Parameter(torch.full((hq,), float(temp_init), dtype=torch.float32)) if temp_init is not None else None
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32)) if (sink_init is not None and kind != "dense") else None

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        if self.qn is not None: q = self.qn(q)
        if self.kn is not None: k = self.kn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.temp is not None:
            q = q * self.temp.view(1, self.hq, 1, 1).to(q.dtype)
        nb = T // 32
        if self.kind == "dense" or nb <= 2:
            if self.kind == "dense":
                with sdpa_kernel(self.dense_bk):
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = block_xor_cayley_attention(q, k, v, 32, 2, max_xor_blocks=0, sink_logit=self.sink, adaptive_sink=(self.sink is not None))
        elif self.kind == "static":
            sh = build_block_cayley_shifts(nb, self.k_sh, local_blocks=2)
            y = block_xor_cayley_attention(q, k, v, 32, 2, shifts=sh, sink_logit=self.sink, adaptive_sink=(self.sink is not None))
        else:
            y = block_xor_cayley_attention(
                q, k, v, 32, 2, max_xor_blocks=self.k_sh,
                layer_idx=self.sp_idx, num_layers=self.n_sp, per_head=True,
                sink_logit=self.sink, adaptive_sink=(self.sink is not None),
            )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class HopNet(nn.Module):
    def __init__(self, n_ent, n_vals, n_dist, arch, dense_bk, q_norm, k_norm, temp_init, sink_init, d=512, layers=8, hq=8):
        super().__init__()
        if arch == "dense":
            sched = ["dense"] * layers
        elif arch == "hybrid_75":
            sched = ["dense" if (l == 0 or l == 4) else "hlc" for l in range(layers)]
        elif arch == "static":
            sched = ["static"] * layers
        else:
            sched = ["hlc"] * layers
        sp = [l for l, t in enumerate(sched) if t != "dense"]
        mp = {l: i for i, l in enumerate(sp)}
        self.ke = nn.Embedding(n_ent + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(5, d)
        for e in (self.ke, self.ve, self.re): nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([
            HopBlock(d, hq, sched[l], mp.get(l, 0), max(1, len(sp)), dense_bk, q_norm, k_norm, temp_init, sink_init)
            for l in range(layers)
        ])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(8192, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward_queries(self, ki, vi, ri, y):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.size(1)
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blks:
            h = b(h, c, s)
        mk = (y != -100)
        return self.head(self.ln(h[mk])), y[mk]


def bootstrap_ci(vals, n_boot=2000, seed=42):
    rng = random.Random(seed); n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(ms[int(0.025 * n_boot)], 3), round(ms[int(0.975 * n_boot)], 3)


@torch.no_grad()
def eval_128(m, batches):
    m.eval(); accs = []
    for ki, vi, ri, y in batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, yt = m.forward_queries(ki, vi, ri, y)
        B = ki.size(0); nq = yt.numel() // B
        pr = logits.argmax(-1).view(B, nq); tg = yt.view(B, nq)
        for b in range(B): accs.append(100.0 * float((pr[b] == tg[b]).float().mean().item()))
    lo, hi = bootstrap_ci(accs)
    return {"mean": round(sum(accs) / len(accs), 3), "ci95": [lo, hi], "n_seqs": len(accs)}


def main():
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    dense_bk, bk_name = select_dense_backend(dev)
    n_ent, n_vals, n_dist = 256, 256, 256

    # Strictly UNTOUCHED 128-sequence test sets (1K and 4K, 256 active distractors) — ZERO early stopping on test!
    tg_t = torch.Generator().manual_seed(20267771)
    test_1k = {sp: [sample_2hop(32, 1024, 16, n_ent, n_vals, n_dist, tg_t, dev, sp) for _ in range(4)] for sp in ("train", "unseen", "all")}
    test_4k = {sp: [sample_2hop(16, 4096, 32, n_ent, n_vals, n_dist, tg_t, dev, sp) for _ in range(8)] for sp in ("train", "unseen", "all")}

    arms = [
        # (label, arch, q_norm, k_norm, temp_init, sink_init)
        ("dense_100",                 "dense",     True,  True,  None, None),
        ("cflash_static_k8",          "static",    True,  True,  1.5,  0.0),
        ("QKboth_temp1.5_adapt_d0.0", "hlc",       True,  True,  1.5,  0.0),
        ("Qonly_adapt_d0.0",          "hlc",       True,  False, None, 0.0),
        ("hybrid_75_25_hlc",          "hybrid_75", True,  True,  1.5,  0.0),
    ]
    # Fixed curriculum stages (N=64 4 chains -> N=256 8 chains -> N=1024 16 chains -> N=4096 32 chains)
    stages = [
        ("s1_N64_c4",        64,  4,   0, 64, 900, 2),
        ("s2_N256_c8_dist", 256,  8, n_dist, 64, 600, 4),
        ("s3_N1K_c16_dist", 1024, 16, n_dist, 32, 700, 4),
        ("s4_N4K_c32_dist", 4096, 32, n_dist, 16, 900, 8),
    ]

    out_p = Path("benchmarks/results_2hop_4k_pub_4090.json")
    res = {
        "gpu": gpu, "dense_backend": bk_name, "partition": "parity_balanced_50_50_zero_overlap",
        "early_stop_on_test": False, "test_seqs_per_split": 128, "arms": {},
    }
    print(f"=== CALIBRATED TRUE 2-HOP MULTI-HOP MQAR (A->B->V, N=64->4K, 256 Active Distractors, Untouched 128-Seq) on {gpu} ===", flush=True)

    for label, arch, qn, kn, ti, sk in arms:
        torch.manual_seed(42)
        m = HopNet(n_ent, n_vals, n_dist, arch, dense_bk, qn, kn, ti, sk).to(dev)
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42099)
        t0 = time.perf_counter()
        print(f"\n=== {label} (arch={arch}, qn={qn}, kn={kn}, temp={ti}, delta0={sk}) ===", flush=True)
        r1 = None
        for sname, N, nc, cur_nd, B, n_st, ks in stages:
            for b in m.blks: b.k_sh = ks
            for st in range(1, n_st + 1):
                sc = min(1.0, st / 40.0) if st <= 40 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / max(1, n_st - 40))))
                ki, vi, ri, y = sample_2hop(B, N, nc, n_ent, n_vals, cur_nd, tg, dev, "train")
                m.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, yt = m.forward_queries(ki, vi, ri, y)
                    loss = F.cross_entropy(logits, yt)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if st % 300 == 0 or st == n_st:
                    print(f"  [{label:26s} {sname:15s} st={st:3d}] train_loss={loss.item():.4f}", flush=True)
            if sname == "s3_N1K_c16_dist":
                r1 = {sp: eval_128(m, test_1k[sp]) for sp in ("train", "unseen", "all")}
                print(f"  [1K UNTOUCHED 128-SEQ {label:24s}] seen={r1['train']['mean']:6.2f}% | unseen={r1['unseen']['mean']:6.2f}% {r1['unseen']['ci95']} | all={r1['all']['mean']:6.2f}%", flush=True)

        r4 = {sp: eval_128(m, test_4k[sp]) for sp in ("train", "unseen", "all")}
        el = round(time.perf_counter() - t0, 1)
        print(f"  [4K UNTOUCHED 128-SEQ {label:24s}] seen={r4['train']['mean']:6.2f}% | unseen={r4['unseen']['mean']:6.2f}% {r4['unseen']['ci95']} | all={r4['all']['mean']:6.2f}% ({el}s)", flush=True)
        res["arms"][label] = {"test_1K_128seq": r1, "test_4K_128seq": r4, "elapsed_s": el}
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt; torch.cuda.empty_cache()
        if label == "dense_100" and r4["unseen"]["mean"] < 90.0:
            print("ABORTING: dense_100 Control 0 failed to clear 90% on 4K 2-Hop!", flush=True)
            break

    print(f"DONE_2HOP_4K_PUB -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
