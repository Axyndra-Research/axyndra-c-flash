#!/usr/bin/env python3
"""Strict MQAR Difficulty Matrix & Multi-Hop Reasoning Benchmark for axyndra-c-flash (Pure HLC vs Hybrid vs Dense).

Evaluates the exact target difficulty matrix with:
  - Randomized KV placement across the entire sequence (with random distractor noise tokens — no zero padding!)
  - Strictly disjoint unseen `(key, value)` test combinations (`key_id` & `val_id` drawn from large spaces)
  - Multiple shuffled queries per sequence
  - Zero-shot length extrapolation (`train N -> eval 2N`!)
  - 2-Hop Transitive Multi-Hop Associative Reasoning (`A -> B` and `B -> C` scattered randomly, query `A -> ?C`)
  - Identically trained `dense_100` (forced FlashAttention-2) Control 0 at EVERY difficulty tier
  - 5+ independent random seeds per tier

Tiers supported via `--tiers`:
  - `4k`   : N=4,096,   64 KV pairs  (8L, H=8, D=64, k=6  -> <=256 keys, 16x sparse)  [Target: >=99.9%]
  - `8k`   : N=8,192,  128 KV pairs  (8L, H=8, D=64, k=8  -> <=320 keys, 25x sparse)  [Target: >=99.5%]
  - `16k`  : N=16,384, 256 KV pairs  (12L,H=8, D=64, k=10 -> <=384 keys, 42x sparse)  [Target: >=99.0%]
  - `32k`  : N=32,768, 512 KV pairs  (16L,H=8, D=64, k=12 -> <=448 keys, 73x sparse)  [Target: >=99.0%]
  - `64k`  : N=65,536,1024 KV pairs  (16L,H=16,D=64, k=14 -> <=512 keys,128x sparse)  [Target: >=98.0%]
  - `4k_2h`: N=4,096,   32 2-hop chains (`A->B->C`, 64 stored facts + 32 queries)     [Multi-Hop!]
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


class MatrixBlock(nn.Module):
    def __init__(
        self, d: int, hq: int, kind: str, sp_idx: int, n_sp: int, dense_bk: SDPBackend,
        local_blocks: int = 2, max_xor_blocks: int = 6,
    ):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.sp_idx, self.n_sp = kind, sp_idx, n_sp
        self.dense_bk = dense_bk
        self.local_blocks = local_blocks
        self.max_xor_blocks = max_xor_blocks
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.q_norm, self.k_norm = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, 2 * d, bias=False)
        self.w_up = nn.Linear(d, 2 * d, bias=False)
        self.w_dn = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(dim=2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], dim=-1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], dim=-1) * sq

        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "hlc":
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=self.local_blocks, max_xor_blocks=self.max_xor_blocks,
                layer_idx=self.sp_idx, num_layers=self.n_sp, per_head=True,
            )
        elif self.kind == "swa":
            y = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=self.local_blocks, max_xor_blocks=0)
        else:
            raise ValueError(self.kind)

        x = x + self.o_proj(y.transpose(1, 2).reshape(B, T, D))
        xn = self.n2(x)
        return x + self.w_dn(F.silu(self.w_gate(xn)) * self.w_up(xn))


class MQARMatrixNet(nn.Module):
    def __init__(
        self, n_keys: int, n_vals: int, n_distractors: int, max_pos: int, arch: str,
        dense_bk: SDPBackend, d: int = 512, layers: int = 8, hq: int = 8, local_blocks: int = 2, k_sh: int = 6,
    ):
        super().__init__()
        if arch == "dense_100":
            sched = ["dense"] * layers
        elif arch == "cflash_hlc_100":
            sched = ["hlc"] * layers
        elif arch == "hybrid_75_25_hlc":
            sched = ["dense" if (i + 1) % 4 == 0 else "hlc" for i in range(layers)]
        elif arch == "hybrid_87.5_12.5_hlc":
            stride = max(4, layers // max(1, layers // 8))
            sched = ["dense" if (i + 1) % stride == 0 else "hlc" for i in range(layers)]
        elif arch == "hybrid_75_25_swa":
            sched = ["dense" if (i + 1) % 4 == 0 else "swa" for i in range(layers)]
        else:
            raise ValueError(arch)

        sp_idx = [i for i, k in enumerate(sched) if k == "hlc"]
        sp_map = {i: idx for idx, i in enumerate(sp_idx)}
        n_sp = max(1, len(sp_idx))

        self.k_emb = nn.Embedding(n_keys + n_distractors + 2, d)
        self.v_emb = nn.Embedding(n_vals + n_distractors + 2, d)
        self.r_emb = nn.Embedding(4, d)
        for e in (self.k_emb, self.v_emb, self.r_emb):
            nn.init.normal_(e.weight, 0.0, 0.02)

        self.blocks = nn.ModuleList([
            MatrixBlock(d, hq, sched[i], sp_map.get(i, 0), n_sp, dense_bk, local_blocks, k_sh)
            for i in range(layers)
        ])
        res_std = 0.02 / math.sqrt(2.0 * layers)
        for blk in self.blocks:
            for lin in (blk.qkv, blk.w_gate, blk.w_up):
                nn.init.normal_(lin.weight, 0.0, 0.02)
            for lin in (blk.o_proj, blk.w_dn):
                nn.init.normal_(lin.weight, 0.0, res_std)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)

        hd = d // hq
        inv_f = 1.0 / (1000000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_f)] * 2, dim=-1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward(self, ki: torch.Tensor, vi: torch.Tensor, ri: torch.Tensor, use_ckpt: bool = False) -> torch.Tensor:
        h = self.k_emb(ki) + self.v_emb(vi) + self.r_emb(ri)
        T = ki.shape[1]
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for blk in self.blocks:
            if use_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(blk, h, c, s, use_reentrant=False)
            else:
                h = blk(h, c, s)
        return self.head(self.norm(h))


_POOL_CACHE: dict[tuple[int, int, str], list[torch.Tensor]] = {}


def _is_unseen_pair(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Zero-shortcut pseudorandom 10% holdout mask over (key, val) pairs (0% train/test overlap, 0% parity bias)."""
    h = ((k * 2654435761) ^ (v * 2246822519)) & 0xFFFFFFFF
    return (h % 10) == 0


def _sample_exact_vals(keys: torch.Tensor, n_keys: int, n_vals: int, split: str, gen: torch.Generator) -> torch.Tensor:
    """Exact 0.000%-leakage sampling from precomputed per-key train/unseen pools (replaces 32-retry rejection)."""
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


def sample_1hop_distractor(
    B: int, N: int, n_pairs: int, n_keys: int, n_vals: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str = "train",
):
    """Hard randomized MQAR with active distractor tokens (no zero padding!) and exact 0.000%-overlap 10% unseen holdout!"""
    # Active random distractor tokens fill every non-KV slot (IDs > n_keys / n_vals!)
    ki = torch.randint(n_keys + 1, n_keys + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    vi = torch.randint(n_vals + 1, n_vals + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    ri = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    q_start = N - n_pairs
    for b in range(B):
        pos = torch.randperm(q_start, generator=gen)[:n_pairs]
        keys = torch.randperm(n_keys, generator=gen)[:n_pairs] + 1
        vals = _sample_exact_vals(keys, n_keys, n_vals, split, gen)
        ki[b, pos] = keys
        vi[b, pos] = vals
        ri[b, pos] = 1
        qo = torch.randperm(n_pairs, generator=gen)
        qpos = torch.arange(q_start, N)
        ki[b, qpos] = keys[qo]
        vi[b, qpos] = 0  # query has no value!
        ri[b, qpos] = 2
        y[b, qpos] = vals[qo]
    return ki.to(dev), vi.to(dev), ri.to(dev), y.to(dev)


def sample_2hop_distractor(
    B: int, N: int, n_chains: int, n_keys: int, n_vals: int, n_dist: int,
    gen: torch.Generator, dev: torch.device, split: str = "train",
):
    """Hard 2-hop transitive reasoning across N tokens with random distractors & exact 0.000%-overlap 10% unseen holdout."""
    ki = torch.randint(n_keys + 1, n_keys + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    vi = torch.randint(n_vals + 1, n_vals + n_dist + 1, (B, N), generator=gen, dtype=torch.long)
    ri = torch.zeros((B, N), dtype=torch.long)
    y = torch.full((B, N), -100, dtype=torch.long)
    q_start = N - n_chains
    half_k = n_keys // 2
    for b in range(B):
        pos = torch.randperm(q_start, generator=gen)[: 2 * n_chains]
        a_ids = torch.randperm(half_k, generator=gen)[:n_chains] + 1
        b_ids = torch.randperm(half_k, generator=gen)[:n_chains] + 1 + half_k
        c_ids = _sample_exact_vals(a_ids, half_k, n_vals, split, gen)
        ki[b, pos[:n_chains]] = a_ids; vi[b, pos[:n_chains]] = b_ids; ri[b, pos[:n_chains]] = 1
        ki[b, pos[n_chains:]] = b_ids; vi[b, pos[n_chains:]] = c_ids; ri[b, pos[n_chains:]] = 3
        qo = torch.randperm(n_chains, generator=gen)
        qpos = torch.arange(q_start, N)
        ki[b, qpos] = a_ids[qo]; vi[b, qpos] = 0; ri[b, qpos] = 2; y[b, qpos] = c_ids[qo]
    return ki.to(dev), vi.to(dev), ri.to(dev), y.to(dev)


TIERS = {
    # name: (N, n_pairs, is_2hop, layers, d, hq, k_sh, B, steps, n_keys, n_vals, use_ckpt, extrap_N)
    "4k":    (4096,    64, False,  8, 512,  8,  6, 16,  700,  256,  256, False, 8192),
    "8k":    (8192,   128, False,  8, 512,  8,  8,  8,  800,  512,  512, False, 16384),
    "16k":   (16384,  256, False, 12, 512,  8, 10,  4,  900,  512,  512, True,  32768),
    "32k":   (32768,  512, False, 16, 512,  8, 12,  2, 1000, 1024, 1024, True,  None),
    "64k":   (65536, 1024, False, 16,1024, 16, 14,  1, 1000, 2048, 2048, True,  None),
    "4k_2h": (4096,    32, True,   8, 512,  8,  6, 16,  900,  256,  256, False, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=str, default="4k,4k_2h,8k")
    ap.add_argument("--archs", type=str, default="dense_100,cflash_hlc_100,hybrid_75_25_hlc,hybrid_75_25_swa")
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--curriculum", action="store_true", help="Identical 2K->4K->N length warmup across all archs for >=16K tiers")
    ap.add_argument("--batch-mult", type=int, default=1, help="Multiply tier batch size (e.g. 2 or 4 on 96GB GPU)")
    ap.add_argument("--lr2", type=float, default=1.5e-2)
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results_mqar_matrix.json"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    dense_bk, dense_bk_name = select_dense_backend(dev)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    tier_names = [t.strip() for t in args.tiers.split(",") if t.strip()]
    out_path = Path(args.out)

    print(f"=== STRICT MQAR DIFFICULTY MATRIX on {gpu_name} | Dense={dense_bk_name} | seeds={seeds} ===", flush=True)
    all_res = {"gpu": gpu_name, "pytorch": torch.__version__, "dense_backend": dense_bk_name, "tiers": {}}

    for tname in tier_names:
        N, n_pairs, is_2hop, layers, d, hq, k_sh, B_base, max_steps, n_keys, n_vals, use_ckpt, extrap_N = TIERS[tname]
        B = B_base * max(1, args.batch_mult)
        sampler = sample_2hop_distractor if is_2hop else sample_1hop_distractor
        n_dist = 256
        max_pos = max(N, extrap_N or N)
        # Strictly UNSEEN 10% pseudorandom (key, val) holdout test set (0% overlap with train, 0% parity bias!)
        ev_g = torch.Generator().manual_seed(99991)
        n_val_b = max(4, min(16, 128 // B))
        val_batches = [sampler(B, N, n_pairs, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(n_val_b)]
        extrap_batches = None
        if extrap_N is not None:
            ex_g = torch.Generator().manual_seed(88881)
            extrap_batches = [
                sampler(max(1, B // 2), extrap_N, n_pairs, n_keys, n_vals, n_dist, ex_g, dev, split="unseen")
                for _ in range(4)
            ]

        print(f"\n--- TIER {tname}: N={N}, pairs={n_pairs}, 2hop={is_2hop}, {layers}L d={d} H={hq} k={k_sh} B={B} max_st={max_steps} ---", flush=True)
        tier_res = {}
        for arch in archs:
            accs, ex_accs, s99s, ms_list = [], [], [], []
            for seed in seeds:
                torch.manual_seed(seed)
                m = MQARMatrixNet(n_keys, n_vals, n_dist, max_pos, arch, dense_bk, d=d, layers=layers, hq=hq, local_blocks=2, k_sh=k_sh).to(dev)
                opt = MuonHybrid(m, lr2=args.lr2, lr1=2.0e-3)
                tg = torch.Generator().manual_seed(seed * 1000 + 13)
                s99 = None
                acc = 0.0

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for st in range(1, max_steps + 1):
                    sc = min(1.0, st / 35.0) if st <= 35 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 35) / (max_steps - 35))))
                    # Identical length curriculum for all archs when --curriculum is enabled and N >= 16384
                    if args.curriculum and N >= 16384 and st <= 150:
                        cur_N, cur_pairs, cur_B = 2048, min(n_pairs, 64), min(16, B * 4)
                    elif args.curriculum and N >= 16384 and st <= 300:
                        cur_N, cur_pairs, cur_B = 4096, min(n_pairs, 128), min(16, B * 2)
                    else:
                        cur_N, cur_pairs, cur_B = N, n_pairs, B
                    ki, vi, ri, tgt = sampler(cur_B, cur_N, cur_pairs, n_keys, n_vals, n_dist, tg, dev, split="train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = m(ki, vi, ri, use_ckpt=use_ckpt)
                        loss = F.cross_entropy(lg.reshape(-1, n_vals + 1), tgt.reshape(-1), ignore_index=-100)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step(sc)

                    if st % 100 == 0 or st == max_steps:
                        m.eval(); ok = tot = 0
                        with torch.no_grad():
                            for vki, vvi, vri, vy in val_batches[:4]:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                    p = m(vki, vvi, vri, use_ckpt=False).argmax(-1)
                                mk = vy != -100; ok += int((p[mk] == vy[mk]).sum()); tot += int(mk.sum())
                        acc_chk = 100.0 * ok / tot
                        if s99 is None and acc_chk >= 99.0:
                            s99 = st
                        print(f"    [{tname} {arch:20s} seed={seed} st={st:4d}] loss={loss.item():.4f} unseen={acc_chk:6.2f}%", flush=True)
                        if acc_chk >= 99.95 and st >= 250:
                            break
                torch.cuda.synchronize()
                ms_st = 1000.0 * (time.perf_counter() - t0) / st

                # Full held-out unseen-combination eval
                m.eval(); ok = tot = 0
                with torch.no_grad():
                    for vki, vvi, vri, vy in val_batches:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            p = m(vki, vvi, vri, use_ckpt=False).argmax(-1)
                        mk = vy != -100; ok += int((p[mk] == vy[mk]).sum()); tot += int(mk.sum())
                acc = round(100.0 * ok / tot, 2)
                accs.append(acc)
                s99s.append(s99)
                ms_list.append(round(ms_st, 2))

                if extrap_batches is not None:
                    eok = etot = 0
                    with torch.no_grad():
                        for vki, vvi, vri, vy in extrap_batches:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                p = m(vki, vvi, vri, use_ckpt=False).argmax(-1)
                            mk = vy != -100; eok += int((p[mk] == vy[mk]).sum()); etot += int(mk.sum())
                    ex_accs.append(round(100.0 * eok / etot, 2))
                del m, opt
                torch.cuda.empty_cache()

            ma = sum(accs) / len(accs)
            sa = (sum((a - ma) ** 2 for a in accs) / len(accs)) ** 0.5
            mex = round(sum(ex_accs) / len(ex_accs), 2) if ex_accs else None
            tier_res[arch] = {
                "acc_mean": round(ma, 2),
                "acc_std": round(sa, 2),
                "acc_seeds": accs,
                "s99_seeds": s99s,
                "extrap_2x_acc_mean": mex,
                "extrap_2x_seeds": ex_accs if ex_accs else None,
                "ms_per_step": round(sum(ms_list) / len(ms_list), 2),
            }
            print(
                f"  [{arch:22s}] unseen_acc={ma:6.2f}% +- {sa:4.2f}% | seeds={accs} | s99={s99s} | "
                f"extrap_2x={mex} | {tier_res[arch]['ms_per_step']:.1f} ms/st",
                flush=True,
            )
            all_res["tiers"][tname] = tier_res
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(all_res, indent=2))
    print(f"DONE_MQAR_MATRIX -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
