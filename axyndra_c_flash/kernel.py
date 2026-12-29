"""Production Triton Tensor-Core Block-XOR-Cayley FlashAttention (Forward + Self-Transpose Backward).

Features:
  - Zero index table (`0 MB`) and zero CSC transpose table (`0 MB`) via XOR group automorphism & involution.
  - Supports `head_dim in {64, 128}`, arbitrary sequence length `N` (non-multiples of `BLOCK` masked cleanly),
    native Grouped-Query Attention (GQA: `H_q >= H_kv`, `H_q % H_kv == 0`, zero KV repeat copies),
    and both `torch.bfloat16` and `torch.float16`.
  - Exact FP32 online softmax & exact self-transpose `dQ / dK / dV` backward pass with zero atomic writes
    for MHA (`H_q == H_kv`) and lock-free head-group reduction for GQA (`H_q > H_kv`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from .generators import (
    build_block_cayley_shifts,
    build_head_layer_covering_shifts,
    build_layer_complementary_shifts,
)

_SHIFT_TENSOR_CACHE: dict[tuple[object, torch.device], tuple[torch.Tensor, int, int]] = {}


def _resolve_shifts(
    num_blocks: int,
    max_shifts: int,
    local_blocks: int,
    num_heads: int,
    shifts: tuple | list | None,
    layer_idx: int | None,
    num_layers: int | None,
    per_head: bool = False,
    start_cover_layer: int = 0,
) -> tuple:
    """Resolve either 1D shared `(s0, ...)` or 2D per-head `((s00, ...), ...)` shift schedule."""
    pow2_limit = 1 << max(1, int(math.ceil(math.log2(max(2, num_blocks)))))
    if shifts is not None:
        if len(shifts) > 0 and isinstance(shifts[0], (tuple, list)):
            # 2D per-head shifts: [H_q][k] (must have uniform length k)
            rows = tuple(tuple(int(s) for s in row if 0 < int(s) < pow2_limit) for row in shifts)
            assert len(rows) == num_heads, f"Per-head shifts must have length H_q={num_heads}, got {len(rows)}"
            k_min = min(len(r) for r in rows)
            return tuple(r[:k_min] for r in rows)
        return tuple(int(s) for s in shifts if 0 < int(s) < pow2_limit)
    if max_shifts <= 0:
        return ()
    if per_head and layer_idx is not None and num_layers is not None:
        sched = build_head_layer_covering_shifts(
            num_blocks,
            max_shifts,
            num_layers=num_layers,
            num_heads=num_heads,
            local_blocks=local_blocks,
            start_cover_layer=start_cover_layer,
        )
        return sched[layer_idx % len(sched)]
    if layer_idx is not None and num_layers is not None and num_layers > 1:
        sched = build_layer_complementary_shifts(num_blocks, max_shifts, num_layers=num_layers, local_blocks=local_blocks)
        return sched[layer_idx % len(sched)]
    return build_block_cayley_shifts(num_blocks, max_shifts, local_blocks=local_blocks)


def _get_shifts_tensor(shifts_spec: tuple, device: torch.device) -> tuple[torch.Tensor, int, int]:
    """Return `(shifts_tensor_int32, n_shifts, head_stride)` (`head_stride=0` for shared, `n_shifts` for per-head)."""
    key = (shifts_spec, device)
    cached = _SHIFT_TENSOR_CACHE.get(key)
    if cached is None:
        if len(shifts_spec) > 0 and isinstance(shifts_spec[0], tuple):
            n_sh = len(shifts_spec[0])
            if n_sh == 0:
                t = torch.zeros(1, dtype=torch.int32, device=device)
                cached = (t, 0, 0)
            else:
                t = torch.tensor(shifts_spec, dtype=torch.int32, device=device).contiguous()  # [H_q, n_sh]
                cached = (t, n_sh, n_sh)
        else:
            n_sh = len(shifts_spec)
            t = torch.tensor(shifts_spec if n_sh > 0 else (0,), dtype=torch.int32, device=device)
            cached = (t, n_sh, 0)
        _SHIFT_TENSOR_CACHE[key] = cached
    return cached


@triton.jit
def _bxor_fwd_kernel(
    Q, K, V, SHIFTS, XOR_BIAS, SINK_LOGIT, O, LSE,
    s_qb, s_qh, s_qn, s_qd,
    s_kb, s_kh, s_kn, s_kd,
    s_vb, s_vh, s_vn, s_vd,
    s_ob, s_oh, s_on, s_od,
    s_lbh, s_ln,
    H_Q, G_SIZE, N, sm_scale, s_sh_h,
    N_SHIFTS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_XOR_BIAS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    ADAPTIVE_SINK: tl.constexpr,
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

    if EVEN_N:
        q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
    else:
        q_mask = offs_m[:, None] < N
        q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=q_mask, other=0.0)

    m_i = tl.full([BLOCK], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK], dtype=tl.float32)
    acc = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)

    loc_start = tl.maximum(0, bq - LOCAL_BLOCKS + 1)

    # 1) Local causal blocks [loc_start .. bq]
    for bk in range(loc_start, bq + 1):
        offs_n = bk * BLOCK + offs_n0
        if EVEN_N:
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            v = tl.load(v_base + offs_n[:, None] * s_vn + offs_d[None, :] * s_vd)
        else:
            k_mask = offs_n[:, None] < N
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, mask=k_mask, other=0.0)
            v = tl.load(v_base + offs_n[:, None] * s_vn + offs_d[None, :] * s_vd, mask=k_mask, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if bk == bq:
            causal_ok = offs_n[None, :] <= offs_m[:, None]
            if not EVEN_N:
                causal_ok = causal_ok & (offs_n[None, :] < N)
            qk = tl.where(causal_ok, qk, -1e30)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        m_i = m_ij

    # 2) Zero-table causal Block-XOR-Cayley jumps: bk = bq ^ shift[p] (`bk < loc_start`)
    if HAS_XOR_BIAS:
        xb = tl.load(XOR_BIAS + hq).to(tl.float32)
    n_xor_vis = tl.zeros([], dtype=tl.int32)
    for p_idx in range(N_SHIFTS):
        s = tl.load(SHIFTS + hq * s_sh_h + p_idx)
        bk = bq ^ s
        if HAS_SINK and ADAPTIVE_SINK:
            n_xor_vis += (bk < loc_start).to(tl.int32)
        if bk < loc_start:
            offs_n = bk * BLOCK + offs_n0
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            v = tl.load(v_base + offs_n[:, None] * s_vn + offs_d[None, :] * s_vd)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if HAS_XOR_BIAS:
                qk = qk + xb
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            m_i = m_ij

    if HAS_SINK:
        sink_v = tl.load(SINK_LOGIT + hq).to(tl.float32)
        if ADAPTIVE_SINK:
            n_vis = (offs_m - loc_start * BLOCK + 1 + n_xor_vis * BLOCK).to(tl.float32)
            sink_row = sink_v + tl.log(tl.maximum(n_vis, 1.0))
        else:
            sink_row = tl.full([BLOCK], sink_v, dtype=tl.float32)
        m_new = tl.maximum(m_i, sink_row)
        alpha_prev = tl.exp(m_i - m_new)
        alpha_sink = tl.exp(sink_row - m_new)
        l_i = l_i * alpha_prev + alpha_sink
        acc = acc * alpha_prev[:, None]
        m_i = m_new

    lse = m_i + tl.log(tl.maximum(l_i, 1e-30))
    o = (acc / tl.maximum(l_i[:, None], 1e-30)).to(q.dtype)
    o_base = O + b_idx * s_ob + hq * s_oh
    if EVEN_N:
        tl.store(o_base + offs_m[:, None] * s_on + offs_d[None, :] * s_od, o)
        tl.store(LSE + bh * s_lbh + offs_m * s_ln, lse)
    else:
        m_ok = offs_m < N
        tl.store(o_base + offs_m[:, None] * s_on + offs_d[None, :] * s_od, o, mask=m_ok[:, None])
        tl.store(LSE + bh * s_lbh + offs_m * s_ln, lse, mask=m_ok)


@triton.jit
def _bxor_bwd_dq_kernel(
    Q, K, V, DO, LSE, DELTA, SHIFTS, XOR_BIAS, SINK_LOGIT, DQ, DB_PART, DSK_PART,
    s_qb, s_qh, s_qn, s_qd,
    s_kb, s_kh, s_kn, s_kd,
    s_lbh, s_ln,
    H_Q, G_SIZE, N, NB, sm_scale, s_sh_h,
    N_SHIFTS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_XOR_BIAS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    ADAPTIVE_SINK: tl.constexpr,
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

    if EVEN_N:
        q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
        do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
        lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln)
        delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln)
    else:
        m_ok = offs_m < N
        q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=m_ok[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=m_ok[:, None], other=0.0)
        lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln, mask=m_ok, other=0.0)
        delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln, mask=m_ok, other=0.0)

    dq = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)
    loc_start = tl.maximum(0, bq - LOCAL_BLOCKS + 1)

    for bk in range(loc_start, bq + 1):
        offs_n = bk * BLOCK + offs_n0
        if EVEN_N:
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
        else:
            n_ok = offs_n[:, None] < N
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, mask=n_ok, other=0.0)
            v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, mask=n_ok, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if bk == bq:
            ok = offs_n[None, :] <= offs_m[:, None]
            if not EVEN_N:
                ok = ok & (offs_n[None, :] < N) & (offs_m[:, None] < N)
            qk = tl.where(ok, qk, -1e30)
        p = tl.exp(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None]) * sm_scale).to(q.dtype)
        dq += tl.dot(ds, k)

    if HAS_XOR_BIAS:
        xb = tl.load(XOR_BIAS + hq).to(tl.float32)
        db_acc = tl.zeros([], dtype=tl.float32)
    n_xor_vis = tl.zeros([], dtype=tl.int32)
    for p_idx in range(N_SHIFTS):
        s = tl.load(SHIFTS + hq * s_sh_h + p_idx)
        bk = bq ^ s
        if HAS_SINK and ADAPTIVE_SINK:
            n_xor_vis += (bk < loc_start).to(tl.int32)
        if bk < loc_start:
            offs_n = bk * BLOCK + offs_n0
            k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if HAS_XOR_BIAS:
                qk = qk + xb
            if not EVEN_N:
                qk = tl.where(offs_m[:, None] < N, qk, -1e30)
            p = tl.exp(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v))
            ds_raw = p * (dp - delta[:, None])
            if HAS_XOR_BIAS:
                if not EVEN_N:
                    ds_raw = tl.where(offs_m[:, None] < N, ds_raw, 0.0)
                db_acc += tl.sum(ds_raw)
            ds = (ds_raw * sm_scale).to(q.dtype)
            dq += tl.dot(ds, k)

    dq_base = DQ + b_idx * s_qb + hq * s_qh
    if EVEN_N:
        tl.store(dq_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, dq.to(q.dtype))
    else:
        tl.store(dq_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, dq.to(q.dtype), mask=offs_m[:, None] < N)
    if HAS_XOR_BIAS:
        tl.store(DB_PART + bh * NB + bq, db_acc)
    if HAS_SINK:
        sink_v = tl.load(SINK_LOGIT + hq).to(tl.float32)
        if ADAPTIVE_SINK:
            n_vis = (offs_m - loc_start * BLOCK + 1 + n_xor_vis * BLOCK).to(tl.float32)
            sink_row = sink_v + tl.log(tl.maximum(n_vis, 1.0))
        else:
            sink_row = tl.full([BLOCK], sink_v, dtype=tl.float32)
        dsk_vec = -(tl.exp(sink_row - lse) * delta)
        if not EVEN_N:
            dsk_vec = tl.where(offs_m < N, dsk_vec, 0.0)
        tl.store(DSK_PART + bh * NB + bq, tl.sum(dsk_vec))


@triton.jit
def _bxor_bwd_dkv_kernel(
    Q, K, V, DO, LSE, DELTA, SHIFTS, XOR_BIAS, DK, DV,
    s_qb, s_qh, s_qn, s_qd,
    s_kb, s_kh, s_kn, s_kd,
    s_lbh, s_ln,
    H_Q, H_KV, G_SIZE, N, NB, sm_scale, s_sh_h,
    N_SHIFTS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_XOR_BIAS: tl.constexpr,
):
    # SELF-TRANSPOSE + LOCK-FREE GQA REDUCTION:
    # One program per `(key_block bk, batch b, kv_head hkv)` accumulates over all `G_SIZE` query heads in group!
    # ZERO CSC transpose table, ZERO atomic adds!
    bk = tl.program_id(0)
    bkv = tl.program_id(1)
    b_idx = bkv // H_KV
    hkv = bkv % H_KV

    offs_n = bk * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m0 = tl.arange(0, BLOCK)

    k_base = K + b_idx * s_kb + hkv * s_kh
    v_base = V + b_idx * s_kb + hkv * s_kh
    if EVEN_N:
        k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
        v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd)
    else:
        n_ok = offs_n[:, None] < N
        k = tl.load(k_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, mask=n_ok, other=0.0)
        v = tl.load(v_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, mask=n_ok, other=0.0)

    dk = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK, HEAD_DIM], dtype=tl.float32)

    loc_end = tl.minimum(NB, bk + LOCAL_BLOCKS)
    min_bq = bk + LOCAL_BLOCKS
    hq_start = hkv * G_SIZE

    for g in range(0, G_SIZE):
        hq = hq_start + g
        bh = b_idx * H_Q + hq
        q_base = Q + b_idx * s_qb + hq * s_qh
        do_base = DO + b_idx * s_qb + hq * s_qh

        # 1) Local query blocks [bk .. loc_end - 1]
        for bq in range(bk, loc_end):
            offs_m = bq * BLOCK + offs_m0
            if EVEN_N:
                q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
                do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
                lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln)
                delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln)
            else:
                m_ok = offs_m < N
                q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=m_ok[:, None], other=0.0)
                do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=m_ok[:, None], other=0.0)
                lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln, mask=m_ok, other=0.0)
                delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln, mask=m_ok, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if bq == bk:
                ok = offs_n[None, :] <= offs_m[:, None]
                if not EVEN_N:
                    ok = ok & (offs_m[:, None] < N) & (offs_n[None, :] < N)
                qk = tl.where(ok, qk, -1e30)
            elif not EVEN_N:
                qk = tl.where((offs_m[:, None] < N) & (offs_n[None, :] < N), qk, -1e30)
            p = tl.exp(qk - lse[:, None])
            dv += tl.dot(tl.trans(p.to(k.dtype)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * sm_scale).to(k.dtype)
            dk += tl.dot(tl.trans(ds), q)

        # 2) Self-transpose XOR-Cayley query blocks `bq = bk ^ shift[p]` with `bk + LOCAL_BLOCKS <= bq < NB`
        if HAS_XOR_BIAS:
            xb = tl.load(XOR_BIAS + hq).to(tl.float32)
        for p_idx in range(N_SHIFTS):
            s = tl.load(SHIFTS + hq * s_sh_h + p_idx)
            bq = bk ^ s
            if (bq >= min_bq) and (bq < NB):
                offs_m = bq * BLOCK + offs_m0
                if EVEN_N:
                    q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
                    do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd)
                    lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln)
                    delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln)
                else:
                    m_ok = offs_m < N
                    q = tl.load(q_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=m_ok[:, None], other=0.0)
                    do = tl.load(do_base + offs_m[:, None] * s_qn + offs_d[None, :] * s_qd, mask=m_ok[:, None], other=0.0)
                    lse = tl.load(LSE + bh * s_lbh + offs_m * s_ln, mask=m_ok, other=0.0)
                    delta = tl.load(DELTA + bh * s_lbh + offs_m * s_ln, mask=m_ok, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if HAS_XOR_BIAS:
                    qk = qk + xb
                if not EVEN_N:
                    qk = tl.where(offs_m[:, None] < N, qk, -1e30)
                p = tl.exp(qk - lse[:, None])
                dv += tl.dot(tl.trans(p.to(k.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = (p * (dp - delta[:, None]) * sm_scale).to(k.dtype)
                dk += tl.dot(tl.trans(ds), q)

    dk_base = DK + b_idx * s_kb + hkv * s_kh
    dv_base = DV + b_idx * s_kb + hkv * s_kh
    if EVEN_N:
        tl.store(dk_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, dk.to(k.dtype))
        tl.store(dv_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, dv.to(k.dtype))
    else:
        n_ok = offs_n[:, None] < N
        tl.store(dk_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, dk.to(k.dtype), mask=n_ok)
        tl.store(dv_base + offs_n[:, None] * s_kn + offs_d[None, :] * s_kd, dv.to(k.dtype), mask=n_ok)


class BlockXORCayleyFlashAttn(torch.autograd.Function):
    """Autograd-enabled Zero-Table Tensor-Core Block-XOR-Cayley FlashAttention."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_size: int = 32,
        local_blocks: int = 2,
        max_xor_blocks: int = 14,
        sm_scale: float | None = None,
        shifts_tuple: tuple[int, ...] | None = None,
        xor_bias: torch.Tensor | None = None,
        sink_logit: torch.Tensor | None = None,
        adaptive_sink: bool = False,
    ) -> torch.Tensor:
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected [B, H, N, D]"
        B, H_q, N, D = q.shape
        Bk, H_kv, Nk, Dk = k.shape
        assert B == Bk and N == Nk and D == Dk and v.shape == k.shape
        assert D in (64, 128), f"Supported head_dim in (64, 128), got {D}"
        assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
        assert q.dtype in (torch.bfloat16, torch.float16), f"Expected bf16/fp16, got {q.dtype}"

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g_size = H_q // H_kv
        nb = (N + block_size - 1) // block_size
        even_n = (N % block_size) == 0
        scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
        resolved = shifts_tuple if shifts_tuple is not None else build_block_cayley_shifts(nb, max_xor_blocks, local_blocks=local_blocks)
        shifts_t, n_shifts, s_sh_h = _get_shifts_tensor(resolved, q.device)

        has_xb = xor_bias is not None
        if has_xb:
            assert xor_bias.ndim == 1 and xor_bias.shape[0] == H_q, f"xor_bias must be [H_q={H_q}], got {tuple(xor_bias.shape)}"
            xb_f32 = xor_bias.float().contiguous()
            xb_dtype = xor_bias.dtype
        else:
            xb_f32 = shifts_t  # unused dummy pointer when HAS_XOR_BIAS=False
            xb_dtype = None

        has_sink = sink_logit is not None
        if has_sink:
            assert sink_logit.ndim == 1 and sink_logit.shape[0] == H_q, f"sink_logit must be [H_q={H_q}], got {tuple(sink_logit.shape)}"
            sk_f32 = sink_logit.float().contiguous()
            sk_dtype = sink_logit.dtype
        else:
            sk_f32 = shifts_t  # unused dummy pointer when HAS_SINK=False
            sk_dtype = None

        o = torch.empty_like(q)
        lse = torch.empty((B * H_q, N), dtype=torch.float32, device=q.device)
        grid = (nb, B * H_q)
        _bxor_fwd_kernel[grid](
            q, k, v, shifts_t, xb_f32, sk_f32, o, lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            lse.stride(0), lse.stride(1),
            H_q, g_size, N, scale, s_sh_h,
            N_SHIFTS=n_shifts,
            BLOCK=block_size, HEAD_DIM=D, LOCAL_BLOCKS=local_blocks, EVEN_N=even_n,
            HAS_XOR_BIAS=has_xb, HAS_SINK=has_sink, ADAPTIVE_SINK=bool(adaptive_sink and has_sink),
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q, k, v, o, lse, shifts_t, xb_f32, sk_f32)
        ctx.meta = (B, H_q, H_kv, g_size, N, nb, D, block_size, local_blocks, n_shifts, s_sh_h, even_n, scale, has_xb, xb_dtype, has_sink, sk_dtype, bool(adaptive_sink and has_sink))
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, o, lse, shifts_t, xb_f32, sk_f32 = ctx.saved_tensors
        B, H_q, H_kv, g_size, N, nb, D, block_size, local_blocks, n_shifts, s_sh_h, even_n, scale, has_xb, xb_dtype, has_sink, sk_dtype, adaptive_sink = ctx.meta
        do = do.to(q.dtype).contiguous()
        delta = (o.float() * do.float()).sum(dim=-1).view(B * H_q, N).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        db_part = torch.empty((B * H_q, nb), dtype=torch.float32, device=q.device) if has_xb else lse
        dsk_part = torch.empty((B * H_q, nb), dtype=torch.float32, device=q.device) if has_sink else lse

        _bxor_bwd_dq_kernel[(nb, B * H_q)](
            q, k, v, do, lse, delta, shifts_t, xb_f32, sk_f32, dq, db_part, dsk_part,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            lse.stride(0), lse.stride(1),
            H_q, g_size, N, nb, scale, s_sh_h,
            N_SHIFTS=n_shifts,
            BLOCK=block_size, HEAD_DIM=D, LOCAL_BLOCKS=local_blocks, EVEN_N=even_n,
            HAS_XOR_BIAS=has_xb, HAS_SINK=has_sink, ADAPTIVE_SINK=adaptive_sink,
            num_warps=4, num_stages=2,
        )
        _bxor_bwd_dkv_kernel[(nb, B * H_kv)](
            q, k, v, do, lse, delta, shifts_t, xb_f32, dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            lse.stride(0), lse.stride(1),
            H_q, H_kv, g_size, N, nb, scale, s_sh_h,
            N_SHIFTS=n_shifts,
            BLOCK=block_size, HEAD_DIM=D, LOCAL_BLOCKS=local_blocks, EVEN_N=even_n,
            HAS_XOR_BIAS=has_xb,
            num_warps=4, num_stages=2,
        )
        d_xb = db_part.view(B, H_q, nb).sum(dim=(0, 2)).to(xb_dtype) if has_xb else None
        d_sk = dsk_part.view(B, H_q, nb).sum(dim=(0, 2)).to(sk_dtype) if has_sink else None
        return dq, dk, dv, None, None, None, None, None, d_xb, d_sk, None


def block_xor_cayley_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 32,
    local_blocks: int = 2,
    max_xor_blocks: int = 14,
    sm_scale: float | None = None,
    shifts: tuple | list | None = None,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    per_head: bool = False,
    start_cover_layer: int = 0,
    xor_bias: torch.Tensor | None = None,
    sink_logit: torch.Tensor | None = None,
    adaptive_sink: bool = False,
) -> torch.Tensor:
    """Drop-in Zero-Table Tensor-Core Block-XOR-Cayley FlashAttention (`[B, H, N, D]`).

    Pass `layer_idx` and `num_layers` (with `per_head=True` for Head x Layer Covering HLC-C-Flash!)
    to achieve 100% direct 1-hop causal coverage across the stack at zero extra FLOPs and 0 MB tables.
    Pass optional `xor_bias` (`[H_q]`) for a per-head distant logit bias `beta_{l,h}`, and/or optional
    `sink_logit` (`[H_q]`) for **Quiet-HLC** (zero-value attention sink `p_j = exp(s_j) / (exp(tau) + sum exp(s))`).
    Set `adaptive_sink=True` to use scale-invariant adaptive calibration `tau_{i,l,h} = log(n_i) + sink_logit[h]`,
    where `n_i` is the exact number of visible causal keys for query token `i`.
    """
    if q.is_cuda and torch.is_autocast_enabled("cuda"):
        amp_dt = torch.get_autocast_dtype("cuda")
        if amp_dt in (torch.bfloat16, torch.float16):
            if q.dtype != amp_dt:
                q = q.to(amp_dt)
            if k.dtype != amp_dt:
                k = k.to(amp_dt)
            if v.dtype != amp_dt:
                v = v.to(amp_dt)
    nb = (q.shape[2] + block_size - 1) // block_size
    resolved = _resolve_shifts(
        nb, max_xor_blocks, local_blocks, q.shape[1], shifts, layer_idx, num_layers,
        per_head=per_head, start_cover_layer=start_cover_layer,
    )
    return BlockXORCayleyFlashAttn.apply(
        q, k, v, block_size, local_blocks, max_xor_blocks, sm_scale, resolved, xor_bias, sink_logit, adaptive_sink
    )


def reference_block_xor_cayley_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 32,
    local_blocks: int = 2,
    max_xor_blocks: int = 14,
    sm_scale: float | None = None,
    shifts: tuple | list | None = None,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    per_head: bool = False,
    start_cover_layer: int = 0,
    xor_bias: torch.Tensor | None = None,
    sink_logit: torch.Tensor | None = None,
    adaptive_sink: bool = False,
) -> torch.Tensor:
    """Exact PyTorch reference implementation for unit testing and parity verification (supports GQA, per-head, xor_bias, sink_logit & arbitrary N)."""
    B, H_q, N, D = q.shape
    H_kv = k.shape[1]
    g_size = H_q // H_kv
    if g_size > 1:
        k_exp = k.repeat_interleave(g_size, dim=1)
        v_exp = v.repeat_interleave(g_size, dim=1)
    else:
        k_exp, v_exp = k, v
    nb = (N + block_size - 1) // block_size
    resolved = _resolve_shifts(
        nb, max_xor_blocks, local_blocks, H_q, shifts, layer_idx, num_layers,
        per_head=per_head, start_cover_layer=start_cover_layer,
    )
    is_per_head = len(resolved) > 0 and isinstance(resolved[0], tuple)
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale
    if not is_per_head:
        loc_mask = torch.zeros((N, N), dtype=torch.bool, device=q.device)
        xor_mask = torch.zeros((N, N), dtype=torch.bool, device=q.device)
        for bq in range(nb):
            q0, q1 = bq * block_size, min(N, (bq + 1) * block_size)
            ls = max(0, bq - local_blocks + 1)
            for bk in range(ls, bq + 1):
                k0, k1 = bk * block_size, min(N, (bk + 1) * block_size)
                if bk == bq:
                    sz = q1 - q0
                    loc_mask[q0:q1, k0:k1] = torch.tril(torch.ones((sz, sz), dtype=torch.bool, device=q.device))
                else:
                    loc_mask[q0:q1, k0:k1] = True
            for s in resolved:
                bk = bq ^ s
                if bk < ls:
                    k0, k1 = bk * block_size, min(N, (bk + 1) * block_size)
                    xor_mask[q0:q1, k0:k1] = True
        if xor_bias is not None:
            scores = scores + xor_mask.view(1, 1, N, N).float() * xor_bias.float().view(1, H_q, 1, 1)
        valid_mask = (loc_mask | xor_mask).view(1, 1, N, N)
        scores = scores.masked_fill(~valid_mask, float("-inf"))
    else:
        loc_mask = torch.zeros((H_q, N, N), dtype=torch.bool, device=q.device)
        xor_mask = torch.zeros((H_q, N, N), dtype=torch.bool, device=q.device)
        for h in range(H_q):
            for bq in range(nb):
                q0, q1 = bq * block_size, min(N, (bq + 1) * block_size)
                ls = max(0, bq - local_blocks + 1)
                for bk in range(ls, bq + 1):
                    k0, k1 = bk * block_size, min(N, (bk + 1) * block_size)
                    if bk == bq:
                        sz = q1 - q0
                        loc_mask[h, q0:q1, k0:k1] = torch.tril(torch.ones((sz, sz), dtype=torch.bool, device=q.device))
                    else:
                        loc_mask[h, q0:q1, k0:k1] = True
                for s in resolved[h]:
                    bk = bq ^ s
                    if bk < ls:
                        k0, k1 = bk * block_size, min(N, (bk + 1) * block_size)
                        xor_mask[h, q0:q1, k0:k1] = True
        if xor_bias is not None:
            scores = scores + xor_mask.unsqueeze(0).float() * xor_bias.float().view(1, H_q, 1, 1)
        valid_mask = (loc_mask | xor_mask).unsqueeze(0)
        scores = scores.masked_fill(~valid_mask, float("-inf"))
    if sink_logit is not None:
        if adaptive_sink:
            n_vis = valid_mask.sum(dim=-1, keepdim=True).float().clamp(min=1.0)
            sk = (sink_logit.float().view(1, H_q, 1, 1) + torch.log(n_vis)).expand(B, H_q, N, 1)
        else:
            sk = sink_logit.float().view(1, H_q, 1, 1).expand(B, H_q, N, 1)
        probs = F.softmax(torch.cat([scores, sk], dim=-1), dim=-1)[..., :-1].to(v.dtype)
    else:
        probs = F.softmax(scores, dim=-1).to(v.dtype)
    return torch.matmul(probs, v_exp)


class BlockXORCayleyAttention(nn.Module):
    """Convenient `nn.Module` wrapper for Block-XOR-Cayley FlashAttention."""

    def __init__(
        self,
        block_size: int = 32,
        local_blocks: int = 2,
        max_xor_blocks: int = 14,
        layer_idx: int | None = None,
        num_layers: int | None = None,
        per_head: bool = False,
        start_cover_layer: int = 0,
        shifts: tuple | list | None = None,
        num_heads: int | None = None,
        learnable_xor_bias_init: float | None = None,
        learnable_sink_init: float | None = None,
        adaptive_sink: bool = False,
    ):
        super().__init__()
        self.block_size = block_size
        self.local_blocks = local_blocks
        self.max_xor_blocks = max_xor_blocks
        self.layer_idx = layer_idx
        self.num_layers = num_layers
        self.per_head = per_head
        self.start_cover_layer = start_cover_layer
        self.shifts = shifts
        self.adaptive_sink = adaptive_sink
        if learnable_xor_bias_init is not None:
            assert num_heads is not None and num_heads > 0, "num_heads required when learnable_xor_bias_init is set"
            self.xor_bias = nn.Parameter(torch.full((num_heads,), float(learnable_xor_bias_init), dtype=torch.float32))
        else:
            self.register_parameter("xor_bias", None)
        if learnable_sink_init is not None:
            assert num_heads is not None and num_heads > 0, "num_heads required when learnable_sink_init is set"
            self.sink_logit = nn.Parameter(torch.full((num_heads,), float(learnable_sink_init), dtype=torch.float32))
        else:
            self.register_parameter("sink_logit", None)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return block_xor_cayley_attention(
            q, k, v,
            block_size=self.block_size,
            local_blocks=self.local_blocks,
            max_xor_blocks=self.max_xor_blocks,
            shifts=self.shifts,
            layer_idx=self.layer_idx,
            num_layers=self.num_layers,
            per_head=self.per_head,
            start_cover_layer=self.start_cover_layer,
            xor_bias=self.xor_bias,
            sink_logit=self.sink_logit,
            adaptive_sink=self.adaptive_sink,
        )
