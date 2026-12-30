#!/usr/bin/env python3
"""Test the 3 winning Q-Norm + Adaptive Quiet-HLC recipes at full 16K (256 pairs) -> 32K zero-shot + 2-Hop Multi-Hop MQAR (RTX 4090).

Uses exact zero-overlap, 50/50 parity-balanced `3529a35` partition with 3-split reporting (`seen / unseen / all`):
  Part A — Full Reviewer Difficulty Matrix 4K (64 pairs) -> 16K (256 pairs, 512 keys/vals, 256 active distractors, k=14)
           + 32K zero-shot 2x extrapolation (100% pure sparse, ZERO dense layers):
    1. `QKboth_adapt_d0.0`         : Q=RMSNorm, K=RMSNorm, adaptive sink delta=0.0
    2. `QKboth_temp1.5_adapt_d0.0` : Q=RMSNorm, K=RMSNorm, learnable alpha_0=1.5, adaptive sink delta=0.0
    3. `Qonly_adapt_d0.0`          : Q=RMSNorm, K=Unnorm,  adaptive sink delta=0.0
  Part B — 2-Hop Multi-Hop Associative Recall (`K_a -> K_b -> V_b`, 4K, 32 chains, 256 active distractors, 0% overlap):
    Compares `dense_100` vs `QKboth_adapt_d0.0` vs `Qonly_adapt_d0.0` (100% pure sparse, ZERO dense layers)!
"""
from __future__ import annotations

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
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, sample_1hop_distractor, select_dense_backend


class WinBlock(nn.Module):
    def __init__(self, d, hq, kind, layer_idx, num_layers, dense_bk, q_norm, k_norm, temp_init, sink_init):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.layer_idx, self.num_layers, self.dense_bk = kind, layer_idx, num_layers, dense_bk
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
        if self.qn is not None:
            q = self.qn(q)
        if self.kn is not None:
            k = self.kn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.temp is not None:
            q = q * self.temp.view(1, self.hq, 1, 1).to(q.dtype)
        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=2, max_xor_blocks=self.k_sh,
                layer_idx=self.layer_idx, num_layers=self.num_layers, per_head=True,
                sink_logit=self.sink, adaptive_sink=(self.sink is not None),
            )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class WinNet(nn.Module):
    def __init__(self, n_keys, n_vals, n_dist, kind, dense_bk, q_norm, k_norm, temp_init, sink_init, d=512, layers=8, hq=8, max_n=32768):
        super().__init__()
        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(5, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([WinBlock(d, hq, kind, l, layers, dense_bk, q_norm, k_norm, temp_init, sink_init) for l in range(layers)])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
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


def sample_2hop_distractor(B, N, n_chains, n_entities, n_vals, n_dist, gen, dev, split="train"):
    """True 2-hop multi-hop associative recall (`hop1: A -> B`, `hop2: B -> V`, query `A -> predict V`!).
    Hop-1 and Hop-2 facts are randomly scattered anywhere across `[0 .. N - n_chains)` with `n_dist` active distractors!
    Requires genuine 2-step chained retrieval (`A -> B` in early/mid layers, then `B -> V` in mid/late layers)!
    """
    ki = torch.randint(n_entities + 1, n_entities + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    vi = torch.randint(n_vals + 1, n_vals + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    ri = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    q_start = N - n_chains
    for b in range(B):
        ents = torch.randperm(n_entities, generator=gen)[: 2 * n_chains] + 1
        a_ids, b_ids = ents[:n_chains], ents[n_chains:]
        v_ids = sample_balanced_vals(b_ids, n_entities, n_vals, split, gen)
        pos = torch.randperm(q_start, generator=gen)[: 2 * n_chains]
        p1, p2 = pos[:n_chains], pos[n_chains:]
        # Hop 1: key=A, val=B (role=1); Hop 2: key=B, val=V (role=3)
        ki[b, p1] = a_ids; vi[b, p1] = b_ids; ri[b, p1] = 1
        ki[b, p2] = b_ids; vi[b, p2] = v_ids; ri[b, p2] = 3
        qo = torch.randperm(n_chains, generator=gen)
        qpos = torch.arange(q_start, N)
        ki[b, qpos] = a_ids[qo]; vi[b, qpos] = 0; ri[b, qpos] = 2; y[b, qpos] = v_ids[qo]
    return ki.to(dev), vi.to(dev), ri.to(dev), y.to(dev)


@torch.no_grad()
def eval_split(m, vb):
    m.eval(); ok = tot = 0
    for ki, vi, ri, y in vb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, yt = m.forward_queries(ki, vi, ri, y)
        ok += int((logits.argmax(-1) == yt).sum()); tot += int(yt.numel())
    return 100.0 * ok / tot


@torch.no_grad()
def eval_3(m, vd):
    return {sp: round(eval_split(m, vb), 2) for sp, vb in vd.items()}


def main():
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    dense_bk, bk_name = select_dense_backend(dev)
    out_p = Path("benchmarks/results_qnorm_adaptive_16k_256pairs_and_2hop_4090.json")
    res = {"gpu": gpu, "dense_backend": bk_name, "partition": "parity_balanced_50_50_zero_overlap", "part_A_16k_256pairs": {}, "part_B_2hop_4k": {}}

    # PART A: Full Reviewer 16K (256 pairs!) -> 32K Zero-Shot with Q-Norm + Adaptive Quiet-HLC (ZERO dense layers!)
    nk, nv, nd = 512, 512, 256
    evg = torch.Generator().manual_seed(99961)
    mk3 = lambda B, N, P, nb: {sp: [sample_1hop_distractor(B, N, P, nk, nv, nd, evg, dev, sp) for _ in range(nb)] for sp in ("train", "unseen", "all")}
    v1 = mk3(16, 1024, 32, 3)
    v4 = mk3(16, 4096, 64, 4)
    v16 = mk3(4, 16384, 256, 4)
    v32 = mk3(2, 32768, 256, 3)

    print(f"=== PART A: Q-NORM + ADAPTIVE QUIET-HLC ON FULL 16K (256 PAIRS!) -> 32K ZERO-SHOT on {gpu} (0 DENSE LAYERS) ===", flush=True)
    for label, qn, kn, ti, sk in [
        ("QKboth_adapt_d0.0",         True, True,  None, 0.0),
        ("QKboth_temp1.5_adapt_d0.0", True, True,  1.5,  0.0),
        ("Qonly_adapt_d0.0",          True, False, None, 0.0),
    ]:
        torch.manual_seed(42)
        m = WinNet(nk, nv, nd, "hlc", dense_bk, qn, kn, ti, sk).to(dev)
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42061)
        arm = {}
        t0 = time.perf_counter()
        print(f"\n=== {label} (512 keys/vals, 256 active distractors, 0 dense) ===", flush=True)
        for sn, N, P, B, ga, steps, ks, vd in [
            ("1K",  1024,  32, 32, 1,  400,  4, v1),
            ("4K",  4096,  64, 16, 1,  750,  8, v4),
            ("16K", 16384, 256, 4, 2, 1200, 14, v16),
        ]:
            m.use_ckpt = (N >= 16384)
            for b in m.blks: b.k_sh = ks
            hist = []
            for st in range(1, steps + 1):
                sc = min(1.0, st / 35.0) if st <= 35 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 35) / max(1, steps - 35))))
                opt.zero_grad(); tl = 0.0
                for _ in range(ga):
                    ki, vi, ri, y = sample_1hop_distractor(B, N, P, nk, nv, nd, tg, dev, "train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, yt = m.forward_queries(ki, vi, ri, y)
                        loss = F.cross_entropy(logits, yt) / ga
                    loss.backward(); tl += loss.item()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if st % 150 == 0 or st == steps:
                    ua = eval_split(m, vd["unseen"])
                    sv = torch.cat([b.sink.detach().float().cpu() for b in m.blks])
                    ts = f" temp={torch.cat([b.temp.detach().float().cpu() for b in m.blks]).mean():.2f}" if ti is not None else ""
                    hist.append({"step": st, "loss": round(tl, 4), "unseen": round(ua, 2)})
                    print(f"  [{label:26s} {sn:3s} P={P:3d} k={ks:2d} st={st:4d}] loss={tl:.4f} unseen={ua:6.2f}% | delta={sv.mean():+.2f}{ts}", flush=True)
                    if ua >= 99.90 and st >= 300: break
            sp3 = eval_3(m, vd)
            arm[sn] = {"splits": sp3, "final_loss": round(tl, 4), "steps_run": st, "history": hist}
            print(f"  [3-SPLIT {label:26s} {sn:3s}] seen={sp3['train']:6.2f}% | unseen={sp3['unseen']:6.2f}% | all={sp3['all']:6.2f}%", flush=True)
        # Zero-shot 32K extrapolation (k=16 for full coverage at 32K!)
        for b in m.blks: b.k_sh = 16
        ex32 = eval_3(m, v32)
        arm["extrap_32K_zeroshot"] = ex32
        arm["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print(f"  [32K ZERO-SHOT {label:26s}] seen={ex32['train']:6.2f}% | unseen={ex32['unseen']:6.2f}% | all={ex32['all']:6.2f}%", flush=True)
        res["part_A_16k_256pairs"][label] = arm
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt; torch.cuda.empty_cache()

    # PART B: True 2-Hop Multi-Hop Associative Recall (A -> B -> V, N=4096, 32 chains, 256 active distractors, 0% overlap!)
    print(f"\n=== PART B: TRUE 2-HOP MULTI-HOP ASSOCIATIVE RECALL (A->B->V, 1K->4K, 256 active distractors) on {gpu} ===", flush=True)
    ne, nv2, nd2 = 256, 256, 256
    evg2 = torch.Generator().manual_seed(99962)
    v2_1k = {sp: [sample_2hop_distractor(16, 1024, 16, ne, nv2, nd2, evg2, dev, sp) for _ in range(3)] for sp in ("train", "unseen", "all")}
    v2_4k = {sp: [sample_2hop_distractor(16, 4096, 32, ne, nv2, nd2, evg2, dev, sp) for _ in range(4)] for sp in ("train", "unseen", "all")}
    for label, kind, qn, kn, ti, sk in [
        ("dense_100_2hop",         "dense", True, True,  None, None),
        ("QKboth_adapt_d0.0_2hop", "hlc",   True, True,  None, 0.0),
        ("Qonly_adapt_d0.0_2hop",  "hlc",   True, False, None, 0.0),
    ]:
        torch.manual_seed(42)
        m = WinNet(ne, nv2, nd2, kind, dense_bk, qn, kn, ti, sk).to(dev)
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42062)
        arm = {}
        t0 = time.perf_counter()
        print(f"\n=== {label} (2-hop A->B->V, 256 active distractors) ===", flush=True)
        for sn, N, nc, B, steps, ks, vd in [("1K", 1024, 16, 32, 600, 4, v2_1k), ("4K", 4096, 32, 16, 1000, 8, v2_4k)]:
            for b in m.blks: b.k_sh = ks
            hist = []
            for st in range(1, steps + 1):
                sc = min(1.0, st / 40.0) if st <= 40 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / max(1, steps - 40))))
                ki, vi, ri, y = sample_2hop_distractor(B, N, nc, ne, nv2, nd2, tg, dev, "train")
                m.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, yt = m.forward_queries(ki, vi, ri, y)
                    loss = F.cross_entropy(logits, yt)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if st % 200 == 0 or st == steps:
                    ua = eval_split(m, vd["unseen"])
                    hist.append({"step": st, "loss": round(loss.item(), 4), "unseen": round(ua, 2)})
                    print(f"  [{label:24s} 2HOP {sn:2s} st={st:4d}] loss={loss.item():.4f} unseen={ua:6.2f}%", flush=True)
                    if ua >= 99.80 and st >= 300: break
            sp3 = eval_3(m, vd)
            arm[sn] = {"splits": sp3, "final_loss": round(loss.item(), 4), "steps_run": st, "history": hist}
            print(f"  [3-SPLIT 2HOP {label:24s} {sn:2s}] seen={sp3['train']:6.2f}% | unseen={sp3['unseen']:6.2f}% | all={sp3['all']:6.2f}%", flush=True)
        arm["elapsed_s"] = round(time.perf_counter() - t0, 1)
        res["part_B_2hop_4k"][label] = arm
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt; torch.cuda.empty_cache()

    print(f"DONE_16K_256PAIRS_AND_2HOP -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
