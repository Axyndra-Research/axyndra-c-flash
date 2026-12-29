#!/usr/bin/env python3
"""5-Seed True Sequential MQAR Benchmark (Arora Zoology Prefix + Scattered Active-Distractor Stage, N=1024, 0.000% Unseen).

Keys and values occupy SEPARATE adjacent token positions `(pos, pos+1) = (K_i, V_i)` with pure RoPE (`theta=10,000`),
NO QK-RMSNorm, `nk = nv = 1024` (preventing pair-table memorization), exact `0.000%`-overlap unseen pools, and `MuonHybrid`.
Every architecture runs its exact native forward pass through the identical 4-stage curriculum:
  - Stage 1: `N=64,   P=4`  (Arora Zoology induction bootstrap; local_blocks=2 covers N=64 natively)
  - Stage 2: `N=256,  P=16` (prefix, 0.000% unseen — long-range sparse routing active!)
  - Stage 3: `N=1024, P=32` (prefix, 0.000% unseen — queries up to 1023 tokens from stored pairs!)
  - Stage 4: `N=1024, P=32` (SCATTERED arbitrary even/odd `(K_i, V_i)` + 256 RANDOM ACTIVE DISTRACTORS, 0.000% unseen!)

Verifies Control 0 (`dense_100`) >= 95% first, then evaluates all sparse architectures across 5 seeds!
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

from axyndra_c_flash import (
    block_xor_cayley_attention,
    build_block_cayley_shifts,
    build_head_layer_covering_shifts,
    build_layer_complementary_shifts,
)
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid


def _is_unseen(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (((k * 2654435761) ^ (v * 2246822519)) & 0xFFFFFFFF) % 10 == 0


def sample_seq(
    B: int, N: int, P: int, nk: int, nv: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str, scatter: bool,
):
    voff, doff = nk + 1, nk + nv + 1
    if n_dist > 0:
        x = torch.randint(doff, doff + n_dist, (B, N), generator=gen, dtype=torch.long)
    else:
        x = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    want = (split == "unseen")
    for b in range(B):
        keys = torch.randperm(nk, generator=gen)[:P] + 1
        vals_1b = torch.randint(1, nv + 1, (P,), generator=gen)
        for _ in range(128):
            bad = _is_unseen(keys, vals_1b) != want
            if not bad.any():
                break
            vals_1b[bad] = torch.randint(1, nv + 1, (int(bad.sum()),), generator=gen)
        assert bool((_is_unseen(keys, vals_1b) == want).all().item()), "Unseen holdout partition leak!"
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
    if arch_base == "exp_A_postbind_32slots":
        if layer_idx == 0:
            return ()
        n_bits = max(1, int(math.ceil(math.log2(nb))))
        pow2_limit = 1 << n_bits
        def _br(x):
            r = 0
            for _ in range(n_bits): r = (r << 1) | (x & 1); x >>= 1
            return r
        ordered = [v for v in (_br(i) for i in range(pow2_limit)) if local_blocks <= v < pow2_limit]
        if not ordered:
            return ()
        if layer_idx < num_layers - 1:
            base_i = (layer_idx - 1) * hq
            return tuple((ordered[(base_i + h) % len(ordered)],) for h in range(hq))
        base_i = (num_layers - 2) * hq
        return tuple(tuple(sorted({ordered[(base_i + h) % len(ordered)], ordered[(base_i + hq + h) % len(ordered)]})) for h in range(hq))
    if arch_base == "exp_B_postbind_L1_7":
        return build_head_layer_covering_shifts(nb, 2, num_layers=num_layers, num_heads=hq, local_blocks=local_blocks, start_cover_layer=1)[layer_idx]
    if arch_base == "hybrid_75_25_hlc":
        sp_layers = [l for l in range(num_layers) if (l + 1) % 4 != 0]
        sp_i = sp_layers.index(layer_idx)
        return build_head_layer_covering_shifts(nb, 4, num_layers=len(sp_layers), num_heads=hq, local_blocks=local_blocks)[sp_i]
    raise ValueError(arch_base)


class SeqBlock(nn.Module):
    def __init__(self, d: int, hq: int, arch: str, layer_idx: int, num_layers: int, dense_bk: SDPBackend):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.arch, self.layer_idx, self.num_layers, self.dense_bk = arch, layer_idx, num_layers, dense_bk
        self.adaptive_sink = arch.startswith("quiet_adapt_")
        self.base = arch[len("quiet_adapt_"):] if self.adaptive_sink else arch
        if self.base == "dense_100":
            self.kind = "dense"
        elif self.base in ("hybrid_75_25_hlc", "hybrid_75_25_swa") and (layer_idx + 1) % 4 == 0:
            self.kind = "dense"
        elif self.base == "hybrid_75_25_swa":
            self.kind = "swa"
        else:
            self.kind = "cflash"
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.sink = nn.Parameter(torch.full((hq,), 2.0, dtype=torch.float32)) if (self.adaptive_sink and self.kind != "dense") else None
        self._shift_cache: dict[int, tuple] = {}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos[:, :, :T].to(q.dtype), sin[:, :, :T].to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "swa":
            y = block_xor_cayley_attention(q, k, v, 32, 2, max_xor_blocks=0, sink_logit=self.sink, adaptive_sink=self.adaptive_sink)
        else:
            sh = self._shift_cache.get(T)
            if sh is None:
                sh = _shifts_for_length(self.base, self.layer_idx, self.num_layers, self.hq, T, local_blocks=2)
                self._shift_cache[T] = sh
            if len(sh) == 0:
                y = block_xor_cayley_attention(q, k, v, 32, 2, max_xor_blocks=0, sink_logit=self.sink, adaptive_sink=self.adaptive_sink)
            else:
                y = block_xor_cayley_attention(q, k, v, 32, 2, shifts=sh, sink_logit=self.sink, adaptive_sink=self.adaptive_sink)
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class SeqModel(nn.Module):
    def __init__(self, V: int, arch: str, dense_bk: SDPBackend, d: int = 256, layers: int = 8, hq: int = 4):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blks = nn.ModuleList([SeqBlock(d, hq, arch, l, layers, dense_bk) for l in range(layers)])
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


@torch.no_grad()
def eval_seq(m, vb) -> float:
    m.eval()
    ok = tot = 0
    for vx, vy in vb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = m(vx).argmax(-1)
        mk = vy != -100
        ok += int((p[mk] == vy[mk]).sum())
        tot += int(mk.sum())
    return 100.0 * ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--archs", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    dense_bk = SDPBackend.FLASH_ATTENTION
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    nk, nv, nd = 1024, 1024, 256
    V = nk + nv + nd + 2

    # Shared unseen validation sets for all arms & seeds (exact 0.000% overlap!)
    evg = torch.Generator().manual_seed(99981)
    val_s1 = [sample_seq(64,   64,  4, nk, nv,   0, evg, dev, "unseen", False) for _ in range(4)]
    val_s2 = [sample_seq(64,  256, 16, nk, nv,   0, evg, dev, "unseen", False) for _ in range(4)]
    val_s3 = [sample_seq(32, 1024, 32, nk, nv,   0, evg, dev, "unseen", False) for _ in range(6)]
    val_s4 = [sample_seq(32, 1024, 32, nk, nv,  nd, evg, dev, "unseen", True)  for _ in range(6)]

    archs = [a.strip() for a in args.archs.split(",") if a.strip()] if args.archs else [
        "dense_100",
        "cflash_static_k4",
        "cflash_layer_comp_k4",
        "exp_A_hlc_k1_1x",
        "exp_A_postbind_32slots",
        "exp_B_hlc_k2_2x",
        "exp_B_postbind_L1_7",
        "exp_D_hlc_k4_4x",
        "quiet_adapt_exp_D_hlc_k4_4x",
        "hybrid_75_25_hlc",
        "hybrid_75_25_swa",
    ]
    print(f"=== 5-SEED TRUE SEQUENTIAL MQAR (Pure RoPE, V=1024, 0.000% Unseen, Prefix + Scattered+256Dist at N=1024) on {gpu} | seeds={seeds} ===", flush=True)
    res = {"gpu": gpu, "nk": nk, "nv": nv, "n_dist_s4": nd, "exact_zero_overlap": True, "seeds": seeds, "arms": {}}
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)

    stages = [
        ("s1_N64_prefix",      64,  4, 128, 1200,   0, False, val_s1),
        ("s2_N256_prefix",    256, 16,  64,  500,   0, False, val_s2),
        ("s3_N1024_prefix",  1024, 32,  32,  600,   0, False, val_s3),
        ("s4_N1024_scatDist",1024, 32,  32,  700,  nd, True,  val_s4),
    ]

    for arch in archs:
        s3_accs, s4_accs = [], []
        seed_rows = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = SeqModel(V, arch, dense_bk, d=256, layers=8, hq=4).to(dev)
            opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
            tg = torch.Generator().manual_seed(seed * 1000 + 73)
            st_out = {}
            t0 = time.perf_counter()
            for sname, N, P, B, max_st, cur_nd, scat, vb in stages:
                acc = 0.0
                for st in range(1, max_st + 1):
                    sc = min(1.0, st / 40.0) if st <= 40 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / max(1, max_st - 40))))
                    x, y = sample_seq(B, N, P, nk, nv, cur_nd, tg, dev, "train", scat)
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                    if st % 150 == 0 or st == max_st:
                        acc = eval_seq(m, vb)
                        if acc >= 99.80 and st >= 200:
                            break
                st_out[sname] = {"acc": round(acc, 2), "steps": st, "loss": round(loss.item(), 4)}
            el = round(time.perf_counter() - t0, 1)
            a3, a4 = st_out["s3_N1024_prefix"]["acc"], st_out["s4_N1024_scatDist"]["acc"]
            s3_accs.append(a3); s4_accs.append(a4)
            seed_rows.append({"seed": seed, "elapsed_s": el, **st_out})
            print(
                f"    seed={seed} {arch:28s} | s1={st_out['s1_N64_prefix']['acc']:5.1f}% "
                f"s2={st_out['s2_N256_prefix']['acc']:5.1f}% | N1024_prefix={a3:6.2f}% | N1024_scatDist={a4:6.2f}% ({el}s)",
                flush=True,
            )
            del m, opt; torch.cuda.empty_cache()

        m3, m4 = sum(s3_accs) / len(s3_accs), sum(s4_accs) / len(s4_accs)
        sd3 = (sum((a - m3) ** 2 for a in s3_accs) / len(s3_accs)) ** 0.5
        sd4 = (sum((a - m4) ** 2 for a in s4_accs) / len(s4_accs)) ** 0.5
        res["arms"][arch] = {
            "N1024_prefix_mean": round(m3, 2), "N1024_prefix_std": round(sd3, 2), "N1024_prefix_seeds": s3_accs,
            "N1024_scatDist_mean": round(m4, 2), "N1024_scatDist_std": round(sd4, 2), "N1024_scatDist_seeds": s4_accs,
            "seed_details": seed_rows,
        }
        print(
            f"  [{arch:28s}] N1024_prefix={m3:6.2f}% +- {sd3:4.2f}% | N1024_scatDist={m4:6.2f}% +- {sd4:4.2f}%",
            flush=True,
        )
        out_p.write_text(json.dumps(res, indent=2))
        if arch == "dense_100" and m3 < 95.0:
            print("ABORTING: dense_100 Control 0 failed to clear 95% on N1024_prefix!", flush=True)
            break

    print(f"DONE_SEQ_MQAR_5SEED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
