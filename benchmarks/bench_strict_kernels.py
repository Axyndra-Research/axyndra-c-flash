#!/usr/bin/env python3
"""Strict v0.2.0 Kernel Benchmark Suite for axyndra-c-flash.

Addresses all kernel-benchmark rigor requirements:
  1. Explicitly forces `SDPBackend.FLASH_ATTENTION` on dense PyTorch SDPA (zero auto-dispatch ambiguity).
  2. Uses native `enable_gqa=True` on dense FlashAttention-2 GQA (zero `repeat_interleave` KV-copy penalty).
  3. Compares against a fair, GPU-optimized Triton Tensor-Core `block_sub` (`bk = bq - s`) sparse kernel
     (exact same `BLOCK=32` `tl.dot`, `num_warps=4`, `num_stages=2` — NO dense-masked SDPA handicap!).
  4. Benchmarks both Fwd+Bwd (`2K..64K`) and Forward-only (`1K..128K`) for MHA `D=64` and GQA `D=128`.
  5. Archives the exact deployed-graph spectral gap & multi-layer causal reachability audit alongside timings.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import (
    audit_deployed_shift_graph,
    block_xor_cayley_attention,
    build_block_cayley_shifts,
    build_layer_complementary_shifts,
)

OUT_PATH = Path(__file__).resolve().parent / "results_strict_kernels.json"


# ---------------------------------------------------------------------------
# Fair GPU-Optimized Triton Block-Subtraction (`bk = bq - s`) Baseline Kernel
# (Identical tile size, precision, warp/stage config to axyndra-c-flash!)
# ---------------------------------------------------------------------------
@triton.jit
def _bsub_fwd_kernel(
    Q, K, V, SHIFTS, O, LSE,
    s_qb, s_qh, s_qn, s_qd,
    s_kb, s_kh, s_kn, s_kd,
    s_vb, s_vh, s_vn, s_vd,
    s_ob, s_oh, s_on, s_od,
    s_lbh, s_ln,
    H_Q, G_SIZE, N, sm_scale,
    N_SHIFTS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    bq = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H_Q
    hq = bh % H_Q
    hkv = hq // G_SIZE

    offs_m = bq * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n0 = tl.arange(0, BLOCK)

    q_base = Q + b_idx * s_qb + hq * s_qh
    k_base = K + b_idx * s_kb + hkv * s_kh
    v_base = V + b_idx * s_vb + hkv * s_vh

    q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
    m_i = tl.full([BLOCK], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK], dtype=tl.float32)
    acc = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)

    loc_start = tl.maximum(0, bq - LOCAL_BLOCKS + 1)
    for bk in range(loc_start, bq + 1):
        offs_n = bk * BLOCK + offs_n0
        k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
        v = tl.load(v_base + offs_n[:, None] * s_vn + offs_d[None, :] * s_vd)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if bk == bq:
            qk = tl.where(offs_n[None, :] <= offs_m[:, None], qk, -1e30)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        m_i = m_ij

    for p_idx in range(N_SHIFTS):
        s = tl.load(SHIFTS + p_idx)
        bk = bq - s
        if bk >= 0 and bk < loc_start:
            offs_n = bk * BLOCK + offs_n0
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            v = tl.load(v_base + offs_n[:, None] * s_vn + offs_d[None, :] * s_vd)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            m_i = m_ij

    lse = m_i + tl.log(tl.maximum(l_i, 1e-30))
    o = (acc / tl.maximum(l_i[:, None], 1e-30)).to(q.dtype)
    tl.store(O + b_idx * s_ob + hq * s_oh + offs_m[:, None] * s_on + offs_d[None, :] * s_od, o)
    tl.store(LSE + bh * s_lbh + offs_m * s_ln, lse)


@triton.jit
def _bsub_bwd_dq_kernel(
    Q, K, V, DO, LSE, DELTA, SHIFTS, DQ,
    s_qb, s_qh, s_qn, s_qd,
    s_kb, s_kh, s_kn, s_kd,
    s_lbh, s_ln,
    H_Q, G_SIZE, N, sm_scale,
    N_SHIFTS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    bq = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H_Q
    hq = bh % H_Q
    hkv = hq // G_SIZE

    offs_m = bq * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n0 = tl.arange(0, BLOCK)
    q_base = Q + b_idx * s_qb + hq * s_qh
    do_base = DO + b_idx * s_qb + hq * s_qh
    k_base = K + b_idx * s_kb + hkv * s_kh
    v_base = V + b_idx * s_kb + hkv * s_kh

    q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
    do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
    lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln)
    delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln)
    dq = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)

    loc_start = tl.maximum(0, bq - LOCAL_BLOCKS + 1)
    for bk in range(loc_start, bq + 1):
        offs_n = bk * BLOCK + offs_n0
        k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
        v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if bk == bq:
            qk = tl.where(offs_n[None, :] <= offs_m[:, None], qk, -1e30)
        p = tl.exp(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None]) * sm_scale).to(q.dtype)
        dq += tl.dot(ds, k)

    for p_idx in range(N_SHIFTS):
        s = tl.load(SHIFTS + p_idx)
        bk = bq - s
        if bk >= 0 and bk < loc_start:
            offs_n = bk * BLOCK + offs_n0
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            p = tl.exp(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * sm_scale).to(q.dtype)
            dq += tl.dot(ds, k)

    tl.store(DQ + b_idx * s_qb + hq * s_qh + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, dq.to(q.dtype))


@triton.jit
def _bsub_bwd_dkv_kernel(
    Q, K, V, DO, LSE, DELTA, SHIFTS, DK, DV,
    s_qb, s_qh, s_qn, s_qd,
    s_kb, s_kh, s_kn, s_kd,
    s_lbh, s_ln,
    H_Q, H_KV, G_SIZE, N, NUM_BLOCKS, sm_scale,
    N_SHIFTS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    bk = tl.program_id(0)
    bh_kv = tl.program_id(1)
    b_idx = bh_kv // H_KV
    hkv = bh_kv % H_KV

    offs_n = bk * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m0 = tl.arange(0, BLOCK)
    k = tl.load(K + b_idx * s_kb + hkv * s_kh + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
    v = tl.load(V + b_idx * s_kb + hkv * s_kh + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
    dk = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)

    loc_q_end = tl.minimum(NUM_BLOCKS - 1, bk + LOCAL_BLOCKS - 1)
    for g in range(G_SIZE):
        hq = hkv * G_SIZE + g
        bh = b_idx * H_Q + hq
        q_base = Q + b_idx * s_qb + hq * s_qh
        do_base = DO + b_idx * s_qb + hq * s_qh
        for bq in range(bk, loc_q_end + 1):
            offs_m = bq * BLOCK + offs_m0
            q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
            do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
            lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln)
            delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if bq == bk:
                qk = tl.where(offs_n[None, :] <= offs_m[:, None], qk, -1e30)
            p = tl.exp(qk - lse[:, None])
            dv += tl.dot(tl.trans(p.to(k.dtype)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * sm_scale).to(k.dtype)
            dk += tl.dot(tl.trans(ds), q)

        # Transpose of bk = bq - s is bq = bk + s!
        for p_idx in range(N_SHIFTS):
            s = tl.load(SHIFTS + p_idx)
            bq = bk + s
            loc_start_bq = tl.maximum(0, bq - LOCAL_BLOCKS + 1)
            if bq < NUM_BLOCKS and bk < loc_start_bq:
                offs_m = bq * BLOCK + offs_m0
                q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
                do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
                lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln)
                delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                p = tl.exp(qk - lse[:, None])
                dv += tl.dot(tl.trans(p.to(k.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = (p * (dp - delta[:, None]) * sm_scale).to(k.dtype)
                dk += tl.dot(tl.trans(ds), q)

    tl.store(DK + b_idx * s_kb + hkv * s_kh + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, dk.to(k.dtype))
    tl.store(DV + b_idx * s_kb + hkv * s_kh + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, dv.to(k.dtype))


class TritonBlockSubAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, shifts_t, block_size=32, local_blocks=2):
        B, H_q, N, D = q.shape
        H_kv = k.shape[1]
        g_size = H_q // H_kv
        nb = N // block_size
        scale = 1.0 / math.sqrt(D)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        o = torch.empty_like(q)
        lse = torch.empty((B * H_q, N), dtype=torch.float32, device=q.device)
        n_sh = int(shifts_t.numel())
        _bsub_fwd_kernel[(nb, B * H_q)](
            q, k, v, shifts_t, o, lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            lse.stride(0), lse.stride(1),
            H_q, g_size, N, scale,
            N_SHIFTS=n_sh, BLOCK=block_size, HEAD_DIM=D, LOCAL_BLOCKS=local_blocks,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q, k, v, o, lse, shifts_t)
        ctx.meta = (B, H_q, H_kv, g_size, N, nb, D, block_size, local_blocks, n_sh, scale)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, shifts_t = ctx.saved_tensors
        B, H_q, H_kv, g_size, N, nb, D, block_size, local_blocks, n_sh, scale = ctx.meta
        do = do.to(q.dtype).contiguous()
        delta = (o.float() * do.float()).sum(dim=-1).view(B * H_q, N).contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _bsub_bwd_dq_kernel[(nb, B * H_q)](
            q, k, v, do, lse, delta, shifts_t, dq,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            lse.stride(0), lse.stride(1),
            H_q, g_size, N, scale,
            N_SHIFTS=n_sh, BLOCK=block_size, HEAD_DIM=D, LOCAL_BLOCKS=local_blocks,
            num_warps=4, num_stages=2,
        )
        _bsub_bwd_dkv_kernel[(nb, B * H_kv)](
            q, k, v, do, lse, delta, shifts_t, dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            lse.stride(0), lse.stride(1),
            H_q, H_kv, g_size, N, nb, scale,
            N_SHIFTS=n_sh, BLOCK=block_size, HEAD_DIM=D, LOCAL_BLOCKS=local_blocks,
            num_warps=4, num_stages=2,
        )
        return dq, dk, dv, None, None, None


def triton_block_sub_attention(q, k, v, shifts_t, block_size=32, local_blocks=2):
    if q.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        if dt in (torch.bfloat16, torch.float16):
            q, k, v = q.to(dt), k.to(dt), v.to(dt)
    return TritonBlockSubAttn.apply(q, k, v, shifts_t, block_size, local_blocks)


def bench(fn, iters=12, warm=4):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


def main():
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== STRICT v0.2.0 KERNEL BENCHMARK on {gpu_name} (PyTorch {torch.__version__}) ===", flush=True)
    print("  Dense baseline: FORCED SDPBackend.FLASH_ATTENTION + NATIVE enable_gqa=True (zero KV copy!)", flush=True)
    print("  Sparse competitor: Optimized Triton Tensor-Core block_sub (bk = bq - s, same BLOCK=32)", flush=True)

    # 1) Exact Deployed Graph Audit across key configs
    graph_audit = {}
    for N, k_sh in [(4096, 6), (4096, 8), (16384, 14), (65536, 14)]:
        nb = N // 32
        leg = build_block_cayley_shifts(nb, k_sh, local_blocks=2, mode="legacy")
        opt = build_block_cayley_shifts(nb, k_sh, local_blocks=2, mode="fwht_opt")
        cmp = build_layer_complementary_shifts(nb, k_sh, num_layers=8, local_blocks=2)
        graph_audit[f"N{N}_k{k_sh}"] = {
            "v010_legacy": audit_deployed_shift_graph(nb, [leg], local_blocks=2, num_layers=8),
            "static_fwht_opt": audit_deployed_shift_graph(nb, [opt], local_blocks=2, num_layers=8),
            "layer_complementary_8L": audit_deployed_shift_graph(nb, cmp, local_blocks=2, num_layers=8),
        }

    # 2) Fwd+Bwd Strict Kernel Benchmarks (MHA D=64 & GQA D=128)
    fwd_bwd = {}
    for cfg_name, B, Hq, Hkv, D in [
        ("MHA_D64_H16", 2, 16, 16, 64),
        ("GQA_D128_Hq16_Hkv4", 2, 16, 4, 128),
    ]:
        print(f"\n[FWD+BWD {cfg_name} BF16]", flush=True)
        rows = []
        for N, loc_b, n_sh in [(2048, 2, 6), (4096, 2, 8), (8192, 2, 10), (16384, 2, 14), (32768, 2, 14), (65536, 2, 14)]:
            torch.cuda.empty_cache()
            q = (torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            k = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            v = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            do = torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2
            sh_t = torch.tensor(build_block_cayley_shifts(N // 32, n_sh, local_blocks=loc_b), dtype=torch.int32, device=dev)
            iters = 12 if N <= 8192 else (6 if N <= 16384 else 4)
            use_gqa = (Hq != Hkv)

            def _flash2():
                q.grad = k.grad = v.grad = None
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)
                o.backward(do)

            def _cflash():
                q.grad = k.grad = v.grad = None
                o = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=loc_b, max_xor_blocks=n_sh)
                o.backward(do)

            def _bsub():
                q.grad = k.grad = v.grad = None
                o = triton_block_sub_attention(q, k, v, sh_t, block_size=32, local_blocks=loc_b)
                o.backward(do)

            def _swa():
                q.grad = k.grad = v.grad = None
                o = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=loc_b, max_xor_blocks=0)
                o.backward(do)

            ms_f2 = bench(_flash2, iters=iters, warm=3)
            ms_cf = bench(_cflash, iters=iters, warm=3)
            ms_bs = bench(_bsub, iters=iters, warm=3)
            ms_sw = bench(_swa, iters=iters, warm=3)
            sp = ms_f2 / max(ms_cf, 1e-6)
            rows.append({
                "N": N, "max_keys": (loc_b + n_sh) * 32,
                "flash2_forced_ms": round(ms_f2, 3),
                "cflash_ms": round(ms_cf, 3),
                "triton_bsub_ms": round(ms_bs, 3),
                "triton_swa_ms": round(ms_sw, 3),
                "speedup_vs_flash2": round(sp, 2),
            })
            print(
                f"  [N={N:5d} keys<={(loc_b+n_sh)*32:3d}] Flash2(forced,nativeGQA)={ms_f2:8.3f}ms | "
                f"c-flash={ms_cf:6.3f}ms ({sp:5.2f}x) | triton_bsub={ms_bs:6.3f}ms | triton_swa={ms_sw:6.3f}ms",
                flush=True,
            )
            del q, k, v, do
        fwd_bwd[cfg_name] = rows

    # 3) Forward-Only up to 128K (MHA D=64 & GQA D=128) — archived cleanly!
    fwd_only = {}
    for cfg_name, B, Hq, Hkv, D in [("MHA_D64_H16", 2, 16, 16, 64), ("GQA_D128_Hq16_Hkv4", 2, 16, 4, 128)]:
        print(f"\n[FWD-ONLY {cfg_name} BF16 up to 128K]", flush=True)
        rows = []
        for N, loc_b, n_sh in [(4096, 2, 8), (16384, 2, 14), (65536, 2, 14), (131072, 2, 14)]:
            torch.cuda.empty_cache()
            with torch.no_grad():
                q = torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2
                k = torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2
                v = torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2
                use_gqa = (Hq != Hkv)
                iters = 10 if N <= 16384 else 4

                def _f2():
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)

                def _cf():
                    return block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=loc_b, max_xor_blocks=n_sh)

                ms_f2 = bench(_f2, iters=iters, warm=3)
                ms_cf = bench(_cf, iters=iters, warm=3)
                sp = ms_f2 / max(ms_cf, 1e-6)
                rows.append({"N": N, "max_keys": (loc_b + n_sh) * 32, "flash2_forced_ms": round(ms_f2, 3), "cflash_ms": round(ms_cf, 3), "speedup_vs_flash2": round(sp, 2)})
                print(f"  [N={N:6d}] Flash2={ms_f2:8.3f}ms -> c-flash={ms_cf:6.3f}ms ({sp:6.2f}x FASTER!)", flush=True)
                del q, k, v
        fwd_only[cfg_name] = rows

    OUT_PATH.write_text(json.dumps({
        "run_id": "AXYNDRA-C-FLASH-STRICT-KERNELS-v020",
        "gpu": gpu_name,
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "deployed_graph_audit": graph_audit,
        "kernel_fwd_bwd": fwd_bwd,
        "kernel_fwd_only": fwd_only,
    }, indent=2))
    print(f"DONE_STRICT_KERNELS -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
