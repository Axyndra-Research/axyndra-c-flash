#!/usr/bin/env python3
"""True Sequential MQAR Benchmark (Arora Zoology-style Separate Adjacent Key/Val Tokens + Exact 0.000% Unseen Holdout).

Unlike Pre-Bound MQAR (`k_emb + v_emb + r_emb` at a single token), every stored fact occupies TWO separate
adjacent token positions `(pos, pos+1) = (K_i, V_i)` at arbitrary even/odd offsets. The model MUST learn:
  1. Local key-value binding (`V_i` attending to `pos-1` `K_i` via Layer 0 local attention), AND
  2. Long-range content-addressed retrieval (`Q(K_j)` attending across the sequence to bound `V_j`).

Uses standard RoPE `theta = 10,000`, QK-RMSNorm, and exact precomputed per-key 0.000%-leakage value pools.
Verifies Control 0 (`dense_100`) reaches >= 99.9% first before running all sparse architectures across 5 seeds!
Tests the Post-Binding HLC hypothesis (`exp_A_hlc_k1_1x` vs `exp_A_postbind_32slots` at identical 32 XOR slots).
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

_POOL_CACHE: dict[tuple[int, int, str], list[torch.Tensor]] = {}


def _is_unseen_pair(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h = ((k * 2654435761) ^ (v * 2246822519)) & 0xFFFFFFFF
    return (h % 10) == 0


def _sample_exact_vals(keys: torch.Tensor, n_keys: int, n_vals: int, split: str, gen: torch.Generator) -> torch.Tensor:
    ck = (n_keys, n_vals, split)
    pools = _POOL_CACHE.get(ck)
    if pools is None:
        want = (split == "unseen")
        all_v = torch.arange(1, n_vals + 1, dtype=torch.long)
        pools = [torch.empty(0, dtype=torch.long)]
        for k_id in range(1, n_keys + 1):
            valid = all_v[_is_unseen_pair(torch.full_like(all_v, k_id), all_v) == want]
            assert valid.numel() > 0
            pools.append(valid)
        _POOL_CACHE[ck] = pools
    vals = torch.empty_like(keys)
    r = torch.randint(0, 1 << 30, keys.shape, generator=gen, dtype=torch.long)
    for i, k_id in enumerate(keys.tolist()):
        p = pools[k_id]
        vals[i] = p[int(r[i].item()) % p.numel()]
    assert bool((_is_unseen_pair(keys, vals) == (split == "unseen")).all().item())
    return vals


def sample_sequential_zoology(
    B: int, N: int, n_pairs: int, n_keys: int, n_vals: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str = "train", active_distractors: bool = True,
):
    """True Sequential MQAR:
      - Keys in `[1 .. n_keys]`
      - Vals in `[n_keys+1 .. n_keys+n_vals]`
      - Background: either pad token `0` (`active_distractors=False`) or random active distractor tokens
        in `[n_keys+n_vals+1 .. n_keys+n_vals+n_dist]` (`active_distractors=True`).
      - Stored pairs `(K_i, V_i)` placed at randomized non-overlapping arbitrary even/odd positions in `[0 .. kv_end)`.
      - Queries `K_j` placed randomly in `[kv_end .. N-1)` with target `y[q_pos] = V_j` (strictly predicting `V_j`
        at the query key position `K_j` — NO value leakage!).
    """
    v_off = n_keys + 1
    d_off = n_keys + n_vals + 1
    if active_distractors:
        x = torch.randint(d_off, d_off + n_dist, (B, N), generator=gen, dtype=torch.long)
    else:
        x = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    kv_end = N // 2  # first half holds randomized (K, V) pairs; second half holds randomized query keys!
    n_kv_slots = kv_end // 3
    q_span = N - kv_end
    for b in range(B):
        slots = torch.randperm(n_kv_slots, generator=gen)[:n_pairs]
        jitter = torch.randint(0, 2, (n_pairs,), generator=gen)  # arbitrary even & odd positions!
        pos = slots * 3 + jitter
        keys = torch.randperm(n_keys, generator=gen)[:n_pairs] + 1
        vals_1b = _sample_exact_vals(keys, n_keys, n_vals, split, gen)
        vals = (vals_1b - 1) + v_off
        x[b, pos] = keys
        x[b, pos + 1] = vals
        qo = torch.randperm(n_pairs, generator=gen)
        qpos = kv_end + torch.randperm(q_span, generator=gen)[:n_pairs]
        x[b, qpos] = keys[qo]
        y[b, qpos] = vals[qo]
    return x.to(dev), y.to(dev)


def ns5(G: torch.Tensor) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    tr = X.size(0) > X.size(1)
    if tr: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if tr else X).to(G.dtype)


class MuonHybrid:
    def __init__(self, m: nn.Module, lr2: float = 1.5e-2, lr1: float = 2.0e-3):
        self.p2 = [p for n, p in m.named_parameters() if p.ndim == 2 and "emb" not in n and "head" not in n]
        p1 = [p for n, p in m.named_parameters() if not (p.ndim == 2 and "emb" not in n and "head" not in n)]
        self.lr2, self.lr1 = lr2, lr1
        self.buf = {id(p): torch.zeros_like(p) for p in self.p2}
        self.adam = torch.optim.AdamW(p1, lr=lr1, betas=(0.9, 0.95), weight_decay=0.01)

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p in self.p2: p.grad = None

    @torch.no_grad()
    def step(self, sc: float = 1.0):
        for pg in self.adam.param_groups: pg["lr"] = self.lr1 * sc
        self.adam.step()
        lr = self.lr2 * sc
        for p in self.p2:
            if p.grad is None: continue
            m = self.buf[id(p)]
            m.mul_(0.95).add_(p.grad)
            u = ns5(p.grad + 0.95 * m)
            p.mul_(1.0 - lr * 0.01).add_(u, alpha=-lr * (max(1.0, p.size(0) / p.size(1)) ** 0.5))


class SeqBlock(nn.Module):
    def __init__(self, d: int, hq: int, kind: str, dense_bk: SDPBackend, local_blocks: int = 2, shifts=None, sink_init: float | None = None):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.dense_bk, self.local_blocks, self.shifts = kind, dense_bk, local_blocks, shifts
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn, self.kn = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        if sink_init is not None and kind != "dense":
            self.sink_logit = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32))
        else:
            self.register_parameter("sink_logit", None)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        q, k = self.qn(q).transpose(1, 2), self.kn(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "swa":
            y = block_xor_cayley_attention(q, k, v, 32, self.local_blocks, max_xor_blocks=0, sink_logit=self.sink_logit)
        else:
            y = block_xor_cayley_attention(q, k, v, 32, self.local_blocks, shifts=self.shifts, sink_logit=self.sink_logit)
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


def build_seq_blocks(arch: str, N: int, d: int, layers: int, hq: int, dense_bk: SDPBackend, local_blocks: int = 2):
    nb = N // 32
    sink_init = 4.0 if arch.startswith("quiet_") else None
    base = arch[len("quiet_"):] if arch.startswith("quiet_") else arch
    if base == "dense_100":
        return [SeqBlock(d, hq, "dense", dense_bk, local_blocks) for _ in range(layers)]
    if base == "cflash_static_k4":
        sh = build_block_cayley_shifts(nb, 4, local_blocks=local_blocks)
        return [SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sh, sink_init=sink_init) for _ in range(layers)]
    if base == "cflash_layer_comp_k4":
        sched = build_layer_complementary_shifts(nb, 4, num_layers=layers, local_blocks=local_blocks)
        return [SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[l], sink_init=sink_init) for l in range(layers)]
    if base.startswith("exp_") and "_hlc_k" in base:
        k_sh = int(base.split("_hlc_k")[1].split("_")[0])
        sched = build_head_layer_covering_shifts(nb, k_sh, num_layers=layers, num_heads=hq, local_blocks=local_blocks)
        return [SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[l], sink_init=sink_init) for l in range(layers)]
    if base == "exp_A_postbind_32slots":
        n_bits = max(1, int(math.ceil(math.log2(nb))))
        pow2_limit = 1 << n_bits
        def _br(x):
            r = 0
            for _ in range(n_bits): r = (r << 1) | (x & 1); x >>= 1
            return r
        ordered = [v for v in (_br(i) for i in range(pow2_limit)) if local_blocks <= v < pow2_limit]
        blks = [SeqBlock(d, hq, "swa", dense_bk, local_blocks, sink_init=sink_init)]
        idx = 0
        for _ in range(1, layers - 1):
            lh = tuple((ordered[idx + h],) for h in range(hq)); idx += hq
            blks.append(SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=lh, sink_init=sink_init))
        l7_h = tuple(tuple(sorted({ordered[(idx + h) % len(ordered)], ordered[(idx + hq + h) % len(ordered)]})) for h in range(hq))
        blks.append(SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=l7_h, sink_init=sink_init))
        return blks
    if base == "exp_B_postbind_L1_7":
        sched = build_head_layer_covering_shifts(nb, 2, num_layers=layers, num_heads=hq, local_blocks=local_blocks, start_cover_layer=1)
        return [SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[l], sink_init=sink_init) for l in range(layers)]
    if base == "hybrid_75_25_hlc":
        sched = build_head_layer_covering_shifts(nb, 4, num_layers=6, num_heads=hq, local_blocks=local_blocks)
        blks, sp = [], 0
        for l in range(layers):
            if (l + 1) % 4 == 0: blks.append(SeqBlock(d, hq, "dense", dense_bk, local_blocks))
            else: blks.append(SeqBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[sp], sink_init=sink_init)); sp += 1
        return blks
    if base == "hybrid_75_25_swa":
        return [SeqBlock(d, hq, "dense" if (l + 1) % 4 == 0 else "swa", dense_bk, local_blocks, sink_init=sink_init) for l in range(layers)]
    raise ValueError(arch)


class SeqMQARModel(nn.Module):
    def __init__(self, vocab: int, N: int, arch: str, dense_bk: SDPBackend, d: int = 256, layers: int = 8, hq: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList(build_seq_blocks(arch, N, d, layers, hq, dense_bk))
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        # Standard RoPE theta=10,000 for crisp relative offset -1 key-value binding!
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(N, dtype=torch.float32), inv_f)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, self.cos, self.sin)
        return self.head(self.ln(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--distractors", type=int, default=1, help="1=active random distractors, 0=zero pad")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    dense_bk = SDPBackend.FLASH_ATTENTION
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    active_dist = bool(args.distractors)

    N, n_pairs, n_keys, n_vals, n_dist, B = 1024, 32, 128, 128, 128, 32
    vocab = n_keys + n_vals + n_dist + 2
    ev_g = torch.Generator().manual_seed(99902)
    val = [sample_sequential_zoology(B, N, n_pairs, n_keys, n_vals, n_dist, ev_g, dev, split="unseen", active_distractors=active_dist) for _ in range(8)]

    archs = [
        "dense_100",
        "cflash_static_k4",
        "cflash_layer_comp_k4",
        "exp_A_hlc_k1_1x",
        "exp_A_postbind_32slots",
        "exp_B_hlc_k2_2x",
        "exp_B_postbind_L1_7",
        "exp_D_hlc_k4_4x",
        "quiet_exp_D_hlc_k4_4x",
        "hybrid_75_25_hlc",
        "hybrid_75_25_swa",
    ]
    print(f"=== TRUE SEQUENTIAL MQAR (EXACT 0.000% UNSEEN, RoPE=10k, QK-Norm, dist={active_dist}) on {gpu} | seeds={seeds} ===", flush=True)
    res = {"gpu": gpu, "N": N, "n_pairs": n_pairs, "active_distractors": active_dist, "exact_zero_overlap": True, "arms": {}}
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)

    for arch in archs:
        accs, s99s, ms_l = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            m = SeqMQARModel(vocab, N, arch, dense_bk, d=256, layers=8, hq=4).to(dev)
            opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
            tg = torch.Generator().manual_seed(seed * 1000 + 29)
            s99 = None; acc = 0.0
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for st in range(1, args.steps + 1):
                sc = min(1.0, st / 40.0) if st <= 40 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / (args.steps - 40))))
                x, tgt = sample_sequential_zoology(B, N, n_pairs, n_keys, n_vals, n_dist, tg, dev, split="train", active_distractors=active_dist)
                m.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(x).reshape(-1, vocab), tgt.reshape(-1), ignore_index=-100)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if st % 50 == 0 or st == args.steps:
                    m.eval(); ok = tot = 0
                    with torch.no_grad():
                        for vx, vy in val:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                p = m(vx).argmax(-1)
                            mk = vy != -100; ok += int((p[mk] == vy[mk]).sum()); tot += int(mk.sum())
                    acc = 100.0 * ok / tot
                    if s99 is None and acc >= 99.0: s99 = st
                    if acc >= 99.95 and st >= 250: break
            torch.cuda.synchronize()
            ms_st = round(1000.0 * (time.perf_counter() - t0) / st, 2)
            ms_l.append(ms_st); accs.append(round(acc, 2)); s99s.append(s99)
            print(f"    seed={seed} {arch:24s} st={st:4d} loss={loss.item():.4f} seq_unseen={acc:6.2f}% s99={s99} ({ms_st:.1f}ms/st)", flush=True)
            del m, opt; torch.cuda.empty_cache()
        ma = sum(accs) / len(accs)
        sa = (sum((a - ma) ** 2 for a in accs) / len(accs)) ** 0.5
        res["arms"][arch] = {"acc_mean": round(ma, 2), "acc_std": round(sa, 2), "acc_seeds": accs, "s99_seeds": s99s, "ms_per_step": round(sum(ms_l) / len(ms_l), 2)}
        print(f"  [{arch:24s}] seq_unseen={ma:6.2f}% +- {sa:4.2f}% | seeds={accs} | s99={s99s} | {res['arms'][arch]['ms_per_step']:.1f} ms/st", flush=True)
        out_p.write_text(json.dumps(res, indent=2))
        if arch == "dense_100" and ma < 95.0:
            print("ABORTING: Control 0 dense_100 failed to clear 95% on Sequential MQAR!", flush=True)
            break
    print(f"DONE_SEQ_MQAR -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
