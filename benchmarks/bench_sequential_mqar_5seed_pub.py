#!/usr/bin/env python3
"""Publication-Grade 5-Seed True Sequential MQAR Replication (Parity-Balanced 3529a35 + Untouched 128-Seq Test + Bootstrap CIs).

Addresses every methodological standard cleanly:
  - Uses `axyndra_c_flash.mqar_partition.sample_balanced_vals` (0.000% overlap, exact 50/50 parity balance)
  - ZERO early stopping on any unseen/test set (strictly fixed training budgets per stage!)
  - Evaluates final frozen checkpoints on **128 independent test sequences** per split (`train`/seen, `unseen`, `all`)
    for BOTH `N=1024` prefix AND `N=1024` scattered arbitrary even/odd + 256 active distractors, reporting
    sequence-level 95% bootstrap confidence intervals!
  - Uses the verified adaptive-sink sweet spot (`delta_0 = 0.0`) with Q-Norm for `quiet_adapt_d0_exp_D_hlc_k4_4x`.
"""
from __future__ import annotations

import argparse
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
    build_layer_complementary_shifts,
)
from axyndra_c_flash.mqar_partition import sample_balanced_vals
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid


def sample_seq_pub(
    B: int, N: int, P: int, nk: int, nv: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str, scatter: bool,
):
    voff, doff = nk + 1, nk + nv + 1
    if n_dist > 0:
        x = torch.randint(doff, doff + n_dist, (B, N), generator=gen, dtype=torch.long)
    else:
        x = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    for b in range(B):
        keys = torch.randperm(nk, generator=gen)[:P] + 1
        vals_1b = sample_balanced_vals(keys, nk, nv, split, gen)
        vals = (vals_1b - 1) + voff
        if not scatter:
            pos = torch.arange(0, 2 * P, 2)
            x[b, pos] = keys
            x[b, pos + 1] = vals
            qo = torch.randperm(P, generator=gen)
            qpos = 2 * P + torch.randperm(N - 2 * P, generator=gen)[:P]
        else:
            half = N // 2
            pos = torch.randperm(half // 3, generator=gen)[:P] * 3 + torch.randint(0, 2, (P,), generator=gen)
            x[b, pos] = keys
            x[b, pos + 1] = vals
            qo = torch.randperm(P, generator=gen)
            qpos = half + torch.randperm(N - half, generator=gen)[:P]
        x[b, qpos] = keys[qo]
        y[b, qpos] = vals[qo]
    return x.to(dev), y.to(dev)


def _shifts_for_length(arch_base: str, layer_idx: int, num_layers: int, hq: int, N: int, local_blocks: int = 2):
    nb = N // 32
    if nb <= local_blocks:
        return ()
    if arch_base == "cflash_static_k4":
        return build_block_cayley_shifts(nb, 4, local_blocks=local_blocks)
    if arch_base == "cflash_layer_comp_k4":
        return build_layer_complementary_shifts(nb, 4, num_layers=num_layers, local_blocks=local_blocks)[layer_idx]
    if arch_base.startswith("exp_") and "_hlc_k" in arch_base:
        k_sh = int(arch_base.split("_hlc_k")[1].split("_")[0])
        return build_head_layer_covering_shifts(nb, k_sh, num_layers=num_layers, num_heads=hq, local_blocks=local_blocks)[layer_idx]
    if arch_base == "hybrid_75_25_hlc":
        sp_layers = [l for l in range(num_layers) if (l + 1) % 4 != 0]
        sp_i = sp_layers.index(layer_idx)
        return build_head_layer_covering_shifts(nb, 4, num_layers=len(sp_layers), num_heads=hq, local_blocks=local_blocks)[sp_i]
    raise ValueError(arch_base)


class PubSeqBlock(nn.Module):
    def __init__(self, d: int, hq: int, arch: str, layer_idx: int, num_layers: int, dense_bk: SDPBackend):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.arch, self.layer_idx, self.num_layers, self.dense_bk = arch, layer_idx, num_layers, dense_bk
        self.use_quiet = arch.startswith("quiet_adapt_d0_")
        self.use_qnorm = self.use_quiet
        self.base = arch[len("quiet_adapt_d0_"):] if self.use_quiet else arch
        if self.base == "dense_100":
            self.kind = "dense"
        elif self.base == "hybrid_75_25_hlc" and (layer_idx + 1) % 4 == 0:
            self.kind = "dense"
        else:
            self.kind = "cflash"
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn = nn.RMSNorm(self.hd) if self.use_qnorm else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.sink = nn.Parameter(torch.zeros((hq,), dtype=torch.float32)) if (self.use_quiet and self.kind != "dense") else None
        self._shift_cache: dict[int, tuple] = {}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        if self.qn is not None:
            q = self.qn(q)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos[:, :, :T].to(q.dtype), sin[:, :, :T].to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            sh = self._shift_cache.get(T)
            if sh is None:
                sh = _shifts_for_length(self.base, self.layer_idx, self.num_layers, self.hq, T, local_blocks=2)
                self._shift_cache[T] = sh
            if len(sh) == 0:
                y = block_xor_cayley_attention(q, k, v, 32, 2, max_xor_blocks=0, sink_logit=self.sink, adaptive_sink=self.use_quiet)
            else:
                y = block_xor_cayley_attention(q, k, v, 32, 2, shifts=sh, sink_logit=self.sink, adaptive_sink=self.use_quiet)
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class PubSeqModel(nn.Module):
    def __init__(self, V: int, arch: str, dense_bk: SDPBackend, d: int = 256, layers: int = 8, hq: int = 4):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blks = nn.ModuleList([PubSeqBlock(d, hq, arch, l, layers, dense_bk) for l in range(layers)])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        hd = d // hq
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(2048, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("c", ang.cos()[None, None])
        self.register_buffer("s", ang.sin()[None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for b in self.blks:
            h = b(h, self.c, self.s)
        return self.head(self.ln(h))


def bootstrap_seq_ci(seq_accs: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(seq_accs)
    means = sorted(sum(seq_accs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot)], 3)


@torch.no_grad()
def eval_untouched_128(m: PubSeqModel, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> dict:
    """Evaluate frozen model on 128 independent sequences and compute sequence-level 95% bootstrap CI."""
    m.eval()
    seq_accs = []
    for vx, vy in batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = m(vx).argmax(-1)
        for b in range(vx.size(0)):
            mk = vy[b] != -100
            seq_accs.append(100.0 * float((p[b][mk] == vy[b][mk]).float().mean().item()))
    mean_acc = round(sum(seq_accs) / len(seq_accs), 3)
    lo, hi = bootstrap_seq_ci(seq_accs)
    return {"mean": mean_acc, "ci95": [lo, hi], "n_seqs": len(seq_accs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    dense_bk = SDPBackend.FLASH_ATTENTION
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    nk, nv, nd = 1024, 1024, 256
    V = nk + nv + nd + 2

    # Strictly UNTOUCHED 128-sequence test sets (4 batches x B=32 = 128 independent sequence layouts per split!)
    # NEVER evaluated during training — ZERO early stopping on any unseen/test data!
    tg_test = torch.Generator().manual_seed(20269991)
    test_prefix = {
        sp: [sample_seq_pub(32, 1024, 32, nk, nv, 0, tg_test, dev, sp, False) for _ in range(4)]
        for sp in ("train", "unseen", "all")
    }
    test_scat = {
        sp: [sample_seq_pub(32, 1024, 32, nk, nv, nd, tg_test, dev, sp, True) for _ in range(4)]
        for sp in ("train", "unseen", "all")
    }

    archs = [
        "dense_100",
        "cflash_static_k4",
        "cflash_layer_comp_k4",
        "exp_A_hlc_k1_1x",
        "exp_B_hlc_k2_2x",
        "exp_D_hlc_k4_4x",
        "quiet_adapt_d0_exp_D_hlc_k4_4x",
        "hybrid_75_25_hlc",
    ]
    # Strictly fixed step budgets — ZERO early stopping on test!
    stages = [
        ("s1_N64_prefix",       64,  4, 128, 900,  0, False),
        ("s2_N256_prefix",     256, 16,  64, 350,  0, False),
        ("s3_N1024_prefix",   1024, 32,  32, 500,  0, False),
        ("s4_N1024_scatDist", 1024, 32,  32, 650, nd, True),
    ]

    print(f"=== PUBLICATION-GRADE 5-SEED TRUE SEQUENTIAL MQAR (3529a35 50/50 Parity + Untouched 128-Seq Test + ZERO Early-Stop Leak) on {gpu} ===", flush=True)
    res = {
        "gpu": gpu, "partition": "parity_balanced_50_50_zero_overlap", "early_stop_on_test": False,
        "test_seqs_per_split": 128, "seeds": seeds, "arms": {},
    }
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)

    for arch in archs:
        p_un, s_un = [], []
        seed_rows = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = PubSeqModel(V, arch, dense_bk, d=256, layers=8, hq=4).to(dev)
            opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
            tg = torch.Generator().manual_seed(seed * 1000 + 89)
            t0 = time.perf_counter()
            pref_res = None
            for sname, N, P, B, n_st, cur_nd, scat in stages:
                for st in range(1, n_st + 1):
                    sc = min(1.0, st / 40.0) if st <= 40 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / max(1, n_st - 40))))
                    x, y = sample_seq_pub(B, N, P, nk, nv, cur_nd, tg, dev, "train", scat)
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if sname == "s3_N1024_prefix":
                    pref_res = {sp: eval_untouched_128(m, test_prefix[sp]) for sp in ("train", "unseen", "all")}
            scat_res = {sp: eval_untouched_128(m, test_scat[sp]) for sp in ("train", "unseen", "all")}
            el = round(time.perf_counter() - t0, 1)
            pu, su = pref_res["unseen"]["mean"], scat_res["unseen"]["mean"]
            p_un.append(pu); s_un.append(su)
            seed_rows.append({"seed": seed, "elapsed_s": el, "prefix_128seq": pref_res, "scatDist_128seq": scat_res})
            print(
                f"    seed={seed} {arch:30s} | prefix_unseen={pu:6.2f}% {pref_res['unseen']['ci95']} "
                f"(seen={pref_res['train']['mean']:6.2f}%) | scatDist_unseen={su:6.2f}% {scat_res['unseen']['ci95']} "
                f"(seen={scat_res['train']['mean']:6.2f}%) ({el}s)",
                flush=True,
            )
            del m, opt; torch.cuda.empty_cache()

        mp, ms = sum(p_un) / len(p_un), sum(s_un) / len(s_un)
        sdp = (sum((a - mp) ** 2 for a in p_un) / len(p_un)) ** 0.5
        sds = (sum((a - ms) ** 2 for a in s_un) / len(s_un)) ** 0.5
        res["arms"][arch] = {
            "prefix_unseen_mean": round(mp, 2), "prefix_unseen_std": round(sdp, 2), "prefix_unseen_seeds": p_un,
            "scatDist_unseen_mean": round(ms, 2), "scatDist_unseen_std": round(sds, 2), "scatDist_unseen_seeds": s_un,
            "seed_details": seed_rows,
        }
        print(f"  [{arch:30s}] 5-SEED UNTOUCHED 128-SEQ | prefix={mp:6.2f}% +- {sdp:4.2f}% | scatDist={ms:6.2f}% +- {sds:4.2f}%", flush=True)
        out_p.write_text(json.dumps(res, indent=2))

    print(f"DONE_PUB_SEQ_5SEED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
