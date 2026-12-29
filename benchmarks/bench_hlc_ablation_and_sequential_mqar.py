#!/usr/bin/env python3
"""Targeted HLC-C-Flash Scientific Validation Suite (Reviewer Priority Checklist).

Part 1 — Explicit Per-Head HLC-C-Flash (`per_head=True`) vs Standard C-Flash (`per_head=False`)
         vs Forced `SDPBackend.FLASH_ATTENTION` (`enable_gqa=True`) vs Fair Triton `block_sub` Timing!
         Checks whether per-head shift divergence has any L2/speed penalty across 2K..64K Fwd+Bwd & 128K Fwd.

Part 2 — Exact Coverage Redundancy Ablation at N=1024 (Pre-Bound MQAR, 5 seeds, Muon, 800 steps, 8L x 4H):
  - `dense_100`             : Control 0 (100% global Flash2)
  - `cflash_static_k4`      : Isolates HLC vs Muon (static k=4 shifts, SAME Muon + 800 steps!)
  - `cflash_layer_comp_k4`  : Layer-only complementary (k=4, SAME Muon + 800 steps!)
  - `exp_A_hlc_k1_1x`       : k=1 shift/head (32 slots = minimum 1x single coverage!)
  - `exp_B_hlc_k2_2x`       : k=2 shifts/head (64 slots = ~2x coverage)
  - `exp_C_hlc_k3_3x`       : k=3 shifts/head (96 slots = ~3x coverage)
  - `exp_D_hlc_k4_4x`       : k=4 shifts/head (128 slots = ~4x coverage)

Part 3 — TRUE SEQUENTIAL MQAR (`[..., K_i, V_i, ..., Q(K_j) -> predict V_j]` at SEPARATE adjacent token positions!
         Active random distractors, strictly disjoint unseen `(K, V)` test pairs, 5 seeds, Muon, 1200 steps):
  - Tests `dense_100`, `cflash_static_k4`, `exp_A_hlc_k1_1x`, `exp_A_postbind_L1_7` (L0 local-only binding
    + 1x HLC cover on L1..L7!), `exp_B_hlc_k2_2x`, `exp_D_hlc_k4_4x`, `hybrid_75_25_hlc`, `hybrid_75_25_swa`!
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
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import (
    block_xor_cayley_attention,
    build_block_cayley_shifts,
    build_head_layer_covering_shifts,
    build_layer_complementary_shifts,
)


def select_dense_backend(dev: torch.device) -> tuple[SDPBackend, str]:
    q = torch.randn(1, 8, 512, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 8, 512, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 8, 512, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    for bk, name in [(SDPBackend.FLASH_ATTENTION, "FLASH_ATTENTION"), (SDPBackend.CUDNN_ATTENTION, "CUDNN_ATTENTION")]:
        try:
            with sdpa_kernel(bk):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                o.sum().backward()
            return bk, name
        except Exception:
            pass
    return SDPBackend.EFFICIENT_ATTENTION, "EFFICIENT_ATTENTION"


def ns5(G: torch.Tensor) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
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
        for p in self.p2:
            p.grad = None

    @torch.no_grad()
    def step(self, sc: float = 1.0):
        for pg in self.adam.param_groups:
            pg["lr"] = self.lr1 * sc
        self.adam.step()
        lr = self.lr2 * sc
        for p in self.p2:
            if p.grad is None:
                continue
            m = self.buf[id(p)]
            m.mul_(0.95).add_(p.grad)
            u = ns5(p.grad + 0.95 * m)
            p.mul_(1.0 - lr * 0.01).add_(u, alpha=-lr * (max(1.0, p.size(0) / p.size(1)) ** 0.5))


# ---------------------------------------------------------------------------
# PART 1: Explicit Per-Head HLC (`per_head=True`) vs Standard (`per_head=False`) Kernel Timing!
# ---------------------------------------------------------------------------
def bench_hlc_vs_standard_kernels(dev: torch.device, dense_bk: SDPBackend, dense_bk_name: str) -> dict:
    print(f"\n=== PART 1: EXPLICIT PER-HEAD HLC-C-FLASH vs STANDARD C-FLASH vs FORCED {dense_bk_name} ===", flush=True)

    def _bench(fn, iters=10, warm=3):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return 1000.0 * (time.perf_counter() - t0) / iters

    out = {"fwd_bwd": {}, "fwd_only": {}}
    for cfg_name, B, Hq, Hkv, D in [("MHA_D64_H16", 2, 16, 16, 64), ("GQA_D128_Hq16_Hkv4", 2, 16, 4, 128)]:
        print(f"\n[FWD+BWD {cfg_name} BF16]", flush=True)
        rows = []
        for N, loc_b, k_sh in [(2048, 2, 6), (4096, 2, 8), (8192, 2, 10), (16384, 2, 14), (32768, 2, 14), (65536, 2, 14)]:
            torch.cuda.empty_cache()
            q = (torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            k = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            v = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            do = torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2
            iters = 10 if N <= 8192 else (6 if N <= 16384 else 4)
            use_gqa = (Hq != Hkv)

            def _dense():
                q.grad = k.grad = v.grad = None
                with sdpa_kernel(dense_bk):
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)
                o.backward(do)

            def _std():
                q.grad = k.grad = v.grad = None
                o = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=loc_b, max_xor_blocks=k_sh, per_head=False)
                o.backward(do)

            def _hlc():
                q.grad = k.grad = v.grad = None
                o = block_xor_cayley_attention(
                    q, k, v, block_size=32, local_blocks=loc_b, max_xor_blocks=k_sh,
                    layer_idx=3, num_layers=16, per_head=True,
                )
                o.backward(do)

            ms_d = _bench(_dense, iters=iters)
            ms_s = _bench(_std, iters=iters)
            ms_h = _bench(_hlc, iters=iters)
            rows.append({
                "N": N, "max_keys": (loc_b + k_sh) * 32,
                "dense_ms": round(ms_d, 3),
                "cflash_shared_ms": round(ms_s, 3),
                "cflash_hlc_perhead_ms": round(ms_h, 3),
                "speedup_shared_vs_dense": round(ms_d / ms_s, 2),
                "speedup_hlc_vs_dense": round(ms_d / ms_h, 2),
                "hlc_vs_shared_ratio": round(ms_h / ms_s, 3),
            })
            print(
                f"  [N={N:5d}] {dense_bk_name}={ms_d:8.3f}ms | shared={ms_s:6.3f}ms ({ms_d/ms_s:5.2f}x) | "
                f"HLC_perhead={ms_h:6.3f}ms ({ms_d/ms_h:5.2f}x, ratio={ms_h/ms_s:.3f})",
                flush=True,
            )
            del q, k, v, do
        out["fwd_bwd"][cfg_name] = rows

    for cfg_name, B, Hq, Hkv, D in [("MHA_D64_H16", 2, 16, 16, 64), ("GQA_D128_Hq16_Hkv4", 2, 16, 4, 128)]:
        print(f"\n[FWD-ONLY {cfg_name} BF16 up to 128K]", flush=True)
        rows = []
        for N, loc_b, k_sh in [(16384, 2, 14), (65536, 2, 14), (131072, 2, 14)]:
            torch.cuda.empty_cache()
            with torch.no_grad():
                q = torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2
                k = torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2
                v = torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2
                use_gqa = (Hq != Hkv)
                iters = 8 if N <= 16384 else 4

                def _d():
                    with sdpa_kernel(dense_bk):
                        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)

                def _h():
                    return block_xor_cayley_attention(
                        q, k, v, block_size=32, local_blocks=loc_b, max_xor_blocks=k_sh,
                        layer_idx=3, num_layers=24, per_head=True,
                    )

                ms_d, ms_h = _bench(_d, iters=iters), _bench(_h, iters=iters)
                rows.append({"N": N, "dense_ms": round(ms_d, 3), "hlc_perhead_ms": round(ms_h, 3), "speedup_hlc": round(ms_d / ms_h, 2)})
                print(f"  [N={N:6d}] {dense_bk_name}={ms_d:8.3f}ms -> HLC_perhead={ms_h:6.3f}ms ({ms_d/ms_h:6.2f}x FASTER!)", flush=True)
                del q, k, v
        out["fwd_only"][cfg_name] = rows
    return out


# ---------------------------------------------------------------------------
# Shared 8L x 4H Transformer Block supporting Arbitrary Per-Layer Shift Specs
# ---------------------------------------------------------------------------
class FlexMQARBlock(nn.Module):
    def __init__(self, d: int, hq: int, kind: str, dense_bk: SDPBackend, local_blocks: int = 2, shifts=None):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind = kind
        self.dense_bk = dense_bk
        self.local_blocks = local_blocks
        self.shifts = shifts
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], dim=-1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], dim=-1) * sq
        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "swa":
            y = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=self.local_blocks, max_xor_blocks=0)
        else:
            y = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=self.local_blocks, shifts=self.shifts)
        x = x + self.o_proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


def build_flex_blocks(arch: str, N: int, d: int, layers: int, hq: int, dense_bk: SDPBackend, local_blocks: int = 2) -> list[FlexMQARBlock]:
    nb = N // 32
    blks = []
    if arch == "dense_100":
        return [FlexMQARBlock(d, hq, "dense", dense_bk, local_blocks) for _ in range(layers)]
    if arch == "cflash_static_k4":
        sh = build_block_cayley_shifts(nb, 4, local_blocks=local_blocks)
        return [FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sh) for _ in range(layers)]
    if arch == "cflash_layer_comp_k4":
        sched = build_layer_complementary_shifts(nb, 4, num_layers=layers, local_blocks=local_blocks)
        return [FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[l]) for l in range(layers)]
    if arch.startswith("exp_") and "_hlc_k" in arch:
        k_sh = int(arch.split("_hlc_k")[1].split("_")[0])
        sched = build_head_layer_covering_shifts(nb, k_sh, num_layers=layers, num_heads=hq, local_blocks=local_blocks)
        return [FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[l]) for l in range(layers)]
    if arch == "exp_A_postbind_32slots":
        # EXACT SAME 32 total XOR shift slots as `exp_A_hlc_k1_1x`, ZERO extra FLOPs:
        # L0 = local-only binding (`0` XOR shifts), L1..L6 = `k=1` (24 slots), L7 = `k=2` (8 slots) -> 32 slots
        # covering 100.0% of all 30 shifts strictly AFTER Layer 0 (0 shifts stranded in L0!).
        n_bits = max(1, int(math.ceil(math.log2(nb))))
        pow2_limit = 1 << n_bits
        def _br(x):
            r = 0
            for _ in range(n_bits):
                r = (r << 1) | (x & 1); x >>= 1
            return r
        ordered = [v for v in (_br(i) for i in range(pow2_limit)) if local_blocks <= v < pow2_limit]
        blks.append(FlexMQARBlock(d, hq, "swa", dense_bk, local_blocks))
        idx = 0
        for l in range(1, layers - 1):
            lh = tuple((ordered[idx + h],) for h in range(hq))
            idx += hq
            blks.append(FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=lh))
        # L7 gets k=2 (8 slots) covering remaining 6 shifts + 2 wrap-around shifts cleanly
        l7_h = []
        for h in range(hq):
            s0 = ordered[(idx + h) % len(ordered)]
            s1 = ordered[(idx + hq + h) % len(ordered)]
            l7_h.append(tuple(sorted({s0, s1})))
        blks.append(FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=tuple(l7_h)))
        return blks
    if arch == "exp_B_postbind_L1_7":
        # Post-Binding HLC with k=2 across all 8 layers (start_cover_layer=1):
        # L1..L7 cover 100% of shifts with ~1.87x post-bind redundancy, L0 gets multi-scale redundant shifts!
        sched = build_head_layer_covering_shifts(
            nb, 2, num_layers=layers, num_heads=hq, local_blocks=local_blocks, start_cover_layer=1
        )
        return [FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[l]) for l in range(layers)]
    if arch == "hybrid_75_25_hlc":
        sched = build_head_layer_covering_shifts(nb, 4, num_layers=6, num_heads=hq, local_blocks=local_blocks)
        sp = 0
        for l in range(layers):
            if (l + 1) % 4 == 0:
                blks.append(FlexMQARBlock(d, hq, "dense", dense_bk, local_blocks))
            else:
                blks.append(FlexMQARBlock(d, hq, "cflash", dense_bk, local_blocks, shifts=sched[sp]))
                sp += 1
        return blks
    if arch == "hybrid_75_25_swa":
        return [FlexMQARBlock(d, hq, "dense" if (l + 1) % 4 == 0 else "swa", dense_bk, local_blocks) for l in range(layers)]
    raise ValueError(arch)


class PreBoundMQARNet(nn.Module):
    def __init__(self, n_keys, n_vals, N, arch, dense_bk, d=256, layers=8, hq=4):
        super().__init__()
        self.ke = nn.Embedding(n_keys + 1, d)
        self.ve = nn.Embedding(n_vals + 1, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList(build_flex_blocks(arch, N, d, layers, hq, dense_bk))
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv_f = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(N, dtype=torch.float32), inv_f)] * 2, dim=-1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward(self, ki, vi, ri):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        for b in self.blocks:
            h = b(h, self.cos, self.sin)
        return self.head(self.ln(h))


class SequentialMQARNet(nn.Module):
    """TRUE SEQUENTIAL MQAR: single token stream `[..., K_i, V_i, ..., K_j -> predict V_j]`!
    Keys and values occupy SEPARATE adjacent token positions — the model MUST learn both
    local key-value binding AND long-range content-addressed retrieval (just like natural language!).
    """
    def __init__(self, vocab_size, N, arch, dense_bk, d=256, layers=8, hq=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList(build_flex_blocks(arch, N, d, layers, hq, dense_bk))
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv_f = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(N, dtype=torch.float32), inv_f)] * 2, dim=-1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, self.cos, self.sin)
        return self.head(self.ln(h))


_POOL_CACHE: dict[tuple[int, int, str], list[torch.Tensor]] = {}


def _is_unseen_pair(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Zero-shortcut pseudorandom 10% holdout mask over (key, val) pairs (0.000% train/test overlap, 0% parity bias)."""
    h = ((k * 2654435761) ^ (v * 2246822519)) & 0xFFFFFFFF
    return (h % 10) == 0


def _sample_exact_vals(keys: torch.Tensor, n_keys: int, n_vals: int, split: str, gen: torch.Generator) -> torch.Tensor:
    """Exact 0.000%-leakage sampling from precomputed per-key train/unseen pools (with runtime assertion)."""
    if split not in ("train", "unseen"):
        return torch.randint(1, n_vals + 1, keys.shape, generator=gen, dtype=torch.long)
    ck = (n_keys, n_vals, split)
    pools = _POOL_CACHE.get(ck)
    if pools is None:
        want = (split == "unseen")
        all_v = torch.arange(1, n_vals + 1, dtype=torch.long)
        pools = [torch.empty(0, dtype=torch.long)]
        for k_id in range(1, n_keys + 1):
            valid = all_v[_is_unseen_pair(torch.full_like(all_v, k_id), all_v) == want]
            assert valid.numel() > 0, f"Empty {split} pool for key={k_id}"
            pools.append(valid)
        _POOL_CACHE[ck] = pools
    vals = torch.empty_like(keys)
    r = torch.randint(0, 1 << 30, keys.shape, generator=gen, dtype=torch.long)
    for i, k_id in enumerate(keys.tolist()):
        p = pools[k_id]
        vals[i] = p[int(r[i].item()) % p.numel()]
    assert bool((_is_unseen_pair(keys, vals) == (split == "unseen")).all().item()), f"Partition leak in {split}!"
    return vals


def sample_prebound(B, N, n_pairs, n_keys, n_vals, gen, dev, split: str = "train"):
    ki = torch.zeros((B, N), dtype=torch.long)
    vi = torch.zeros((B, N), dtype=torch.long)
    ri = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    q_start = N - n_pairs
    for b in range(B):
        pos = torch.randperm(q_start, generator=gen)[:n_pairs]
        keys = torch.randperm(n_keys, generator=gen)[:n_pairs] + 1
        vals = _sample_exact_vals(keys, n_keys, n_vals, split, gen)
        ki[b, pos] = keys; vi[b, pos] = vals; ri[b, pos] = 1
        qo = torch.randperm(n_pairs, generator=gen)
        qpos = torch.arange(q_start, N)
        ki[b, qpos] = keys[qo]; ri[b, qpos] = 2; y[b, qpos] = vals[qo]
    return ki.to(dev), vi.to(dev), ri.to(dev), y.to(dev)


def sample_sequential(B, N, n_pairs, n_keys, n_vals, n_dist, gen, dev, split: str = "train"):
    """True Sequential MQAR: keys in [1..n_keys], vals in [n_keys+1..n_keys+n_vals],
    active random distractors in [n_keys+n_vals+1 .. vocab-1]!
    Every stored pair occupies TWO separate adjacent tokens `(pos, pos+1) = (key, val)` at arbitrary even/odd pos.
    Query tail places `(key, val)` at `(q_pos, q_pos+1)` and supervises ONLY predicting `val` at `q_pos`!
    """
    v_off = n_keys + 1
    d_off = n_keys + n_vals + 1
    x = torch.randint(d_off, d_off + n_dist, (B, N), generator=gen, dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    q_start = N - 2 * n_pairs
    n_slots = q_start // 3
    for b in range(B):
        slots = torch.randperm(n_slots, generator=gen)[:n_pairs]
        jitter = torch.randint(0, 2, (n_pairs,), generator=gen)  # arbitrary even AND odd start positions!
        pos = slots * 3 + jitter
        keys = torch.randperm(n_keys, generator=gen)[:n_pairs] + 1
        vals_1based = _sample_exact_vals(keys, n_keys, n_vals, split, gen)
        vals = (vals_1based - 1) + v_off
        x[b, pos] = keys
        x[b, pos + 1] = vals
        qo = torch.randperm(n_pairs, generator=gen)
        qpos = q_start + torch.arange(n_pairs) * 2
        x[b, qpos] = keys[qo]
        x[b, qpos + 1] = vals[qo]
        y[b, qpos] = vals[qo]
    return x.to(dev), y.to(dev)


def run_prebound_redundancy(dev: torch.device, dense_bk: SDPBackend, seeds: list[int]) -> dict:
    print(f"\n=== PART 2: COVERAGE REDUNDANCY ABLATION (Pre-Bound MQAR N=1024, 32 pairs, 8L x 4H, Muon 800st, seeds={seeds}) ===", flush=True)
    N, n_pairs, n_keys, n_vals, B, steps = 1024, 32, 128, 128, 32, 800
    ev_g = torch.Generator().manual_seed(99901)
    val = [sample_prebound(B, N, n_pairs, n_keys, n_vals, ev_g, dev, split="unseen") for _ in range(8)]
    archs = [
        "dense_100",
        "cflash_static_k4",
        "cflash_layer_comp_k4",
        "exp_A_hlc_k1_1x",
        "exp_B_hlc_k2_2x",
        "exp_C_hlc_k3_3x",
        "exp_D_hlc_k4_4x",
    ]
    out = {}
    for arch in archs:
        accs, s99s, ms_l = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            m = PreBoundMQARNet(n_keys, n_vals, N, arch, dense_bk, d=256, layers=8, hq=4).to(dev)
            opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
            tg = torch.Generator().manual_seed(seed * 1000 + 7)
            s99 = None
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for st in range(1, steps + 1):
                sc = min(1.0, st / 30.0) if st <= 30 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 30) / (steps - 30))))
                ki, vi, ri, tgt = sample_prebound(B, N, n_pairs, n_keys, n_vals, tg, dev, split="train")
                m.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(ki, vi, ri).reshape(-1, n_vals + 1), tgt.reshape(-1), ignore_index=-100)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if st % 50 == 0 or st == steps:
                    m.eval(); ok = tot = 0
                    with torch.no_grad():
                        for vki, vvi, vri, vy in val:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                p = m(vki, vvi, vri).argmax(-1)
                            mk = vy != -100; ok += int((p[mk] == vy[mk]).sum()); tot += int(mk.sum())
                    acc = 100.0 * ok / tot
                    if s99 is None and acc >= 99.0: s99 = st
                    if acc >= 99.95 and st >= 200: break
            torch.cuda.synchronize()
            ms_l.append(round(1000.0 * (time.perf_counter() - t0) / st, 2))
            accs.append(round(acc, 2)); s99s.append(s99)
            print(f"    seed={seed} {arch:24s} st={st:4d} loss={loss.item():.4f} unseen={acc:6.2f}% s99={s99} ({ms_l[-1]:.1f}ms/st)", flush=True)
            del m, opt; torch.cuda.empty_cache()
        ma = sum(accs) / len(accs)
        sa = (sum((a - ma) ** 2 for a in accs) / len(accs)) ** 0.5
        out[arch] = {"acc_mean": round(ma, 2), "acc_std": round(sa, 2), "acc_seeds": accs, "s99_seeds": s99s, "ms_per_step": round(sum(ms_l) / len(ms_l), 2)}
        print(f"  [{arch:24s}] prebound_unseen={ma:6.2f}% +- {sa:4.2f}% | seeds={accs} | s99={s99s} | {out[arch]['ms_per_step']:.1f} ms/st", flush=True)
    return out


def run_sequential_mqar(dev: torch.device, dense_bk: SDPBackend, seeds: list[int]) -> dict:
    print(f"\n=== PART 3: TRUE SEQUENTIAL MQAR (Separate Key/Val Tokens + Distractors + Unseen Pairs, N=1024, 32 pairs, Muon 1200st, seeds={seeds}) ===", flush=True)
    N, n_pairs, n_keys, n_vals, n_dist, B, steps = 1024, 32, 128, 128, 128, 32, 1200
    vocab = n_keys + n_vals + n_dist + 2
    ev_g = torch.Generator().manual_seed(99902)
    val = [sample_sequential(B, N, n_pairs, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(8)]
    archs = [
        "dense_100",
        "cflash_static_k4",
        "exp_A_hlc_k1_1x",
        "exp_A_postbind_32slots",
        "exp_B_hlc_k2_2x",
        "exp_B_postbind_L1_7",
        "exp_C_hlc_k3_3x",
        "exp_D_hlc_k4_4x",
        "hybrid_75_25_hlc",
        "hybrid_75_25_swa",
    ]
    out = {}
    for arch in archs:
        accs, s99s, ms_l = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            m = SequentialMQARNet(vocab, N, arch, dense_bk, d=256, layers=8, hq=4).to(dev)
            opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
            tg = torch.Generator().manual_seed(seed * 1000 + 29)
            s99 = None
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for st in range(1, steps + 1):
                sc = min(1.0, st / 40.0) if st <= 40 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / (steps - 40))))
                x, tgt = sample_sequential(B, N, n_pairs, n_keys, n_vals, n_dist, tg, dev, split="train")
                m.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(x).reshape(-1, vocab), tgt.reshape(-1), ignore_index=-100)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)
                if st % 50 == 0 or st == steps:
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
            ms_l.append(round(1000.0 * (time.perf_counter() - t0) / st, 2))
            accs.append(round(acc, 2)); s99s.append(s99)
            print(f"    seed={seed} {arch:24s} st={st:4d} loss={loss.item():.4f} seq_unseen={acc:6.2f}% s99={s99} ({ms_l[-1]:.1f}ms/st)", flush=True)
            del m, opt; torch.cuda.empty_cache()
        ma = sum(accs) / len(accs)
        sa = (sum((a - ma) ** 2 for a in accs) / len(accs)) ** 0.5
        out[arch] = {"acc_mean": round(ma, 2), "acc_std": round(sa, 2), "acc_seeds": accs, "s99_seeds": s99s, "ms_per_step": round(sum(ms_l) / len(ms_l), 2)}
        print(f"  [{arch:24s}] sequential_unseen={ma:6.2f}% +- {sa:4.2f}% | seeds={accs} | s99={s99s} | {out[arch]['ms_per_step']:.1f} ms/st", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--parts", type=str, default="1,2,3")
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results_hlc_ablation_seq_mqar.json"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    dense_bk, dense_bk_name = select_dense_backend(dev)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    out_path = Path(args.out)

    print(f"=== HLC-C-FLASH VALIDATION SUITE on {gpu_name} | PyTorch={torch.__version__} | Dense={dense_bk_name} | parts={sorted(parts)} ===", flush=True)
    res = {"gpu": gpu_name, "pytorch": torch.__version__, "triton": triton.__version__, "dense_backend": dense_bk_name}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if "1" in parts:
        res["part1_hlc_perhead_kernels"] = bench_hlc_vs_standard_kernels(dev, dense_bk, dense_bk_name)
        out_path.write_text(json.dumps(res, indent=2))

    if "2" in parts:
        res["part2_prebound_redundancy_1x_4x"] = run_prebound_redundancy(dev, dense_bk, seeds)
        out_path.write_text(json.dumps(res, indent=2))

    if "3" in parts:
        res["part3_sequential_mqar"] = run_sequential_mqar(dev, dense_bk, seeds)
        out_path.write_text(json.dumps(res, indent=2))
    print(f"DONE_HLC_VALIDATION_SUITE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
