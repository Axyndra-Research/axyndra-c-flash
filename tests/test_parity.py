"""Unit tests for axyndra-c-flash: exact FWHT spectral gap + Triton fwd/bwd parity across D={64,128}, GQA, arbitrary N, BF16/FP16."""
from __future__ import annotations

import torch
from axyndra_c_flash import (
    block_xor_cayley_attention,
    reference_block_xor_cayley_attention,
    verify_fwht_spectral_gap,
)


def test_fwht_spectral_gap() -> None:
    for m in (6, 8, 10, 12, 16):
        res = verify_fwht_spectral_gap(m)
        assert res["spectral_gap"] >= 0.500000, f"Spectral gap failed for m={m}: {res}"
        print(f"  [FWHT m={m:2d} N={res['N']:5d}] uniq_gens={res['unique_nonzero_generators']:3d} | lambda_2={res['lambda_2']:.6f} | gap={res['spectral_gap']:.6f}")


def test_autograd_parity() -> None:
    dev = torch.device("cuda:0")
    cases = [
        ("MHA D=64  N=1024 BF16", 2, 8, 8, 1024, 64, torch.bfloat16, 4),
        ("MHA D=128 N=1024 BF16", 2, 8, 8, 1024, 128, torch.bfloat16, 4),
        ("GQA D=128 N=1024 BF16", 2, 8, 2, 1024, 128, torch.bfloat16, 4),
        ("GQA D=64  N=1000 BF16 (non-32!)", 2, 8, 2, 1000, 64, torch.bfloat16, 4),
        ("GQA D=128 N=1037 FP16 (non-32!)", 2, 8, 4, 1037, 128, torch.float16, 4),
    ]
    for label, B, Hq, Hkv, N, D, dt, mx in cases:
        torch.manual_seed(42)
        q_r = (torch.randn(B, Hq, N, D, dtype=dt, device=dev) * 0.25).requires_grad_(True)
        k_r = (torch.randn(B, Hkv, N, D, dtype=dt, device=dev) * 0.25).requires_grad_(True)
        v_r = (torch.randn(B, Hkv, N, D, dtype=dt, device=dev) * 0.25).requires_grad_(True)
        do = torch.randn(B, Hq, N, D, dtype=dt, device=dev) * 0.25

        o_ref = reference_block_xor_cayley_attention(q_r, k_r, v_r, block_size=32, local_blocks=2, max_xor_blocks=mx)
        o_ref.backward(do)

        q_t = q_r.detach().clone().requires_grad_(True)
        k_t = k_r.detach().clone().requires_grad_(True)
        v_t = v_r.detach().clone().requires_grad_(True)
        o_got = block_xor_cayley_attention(q_t, k_t, v_t, block_size=32, local_blocks=2, max_xor_blocks=mx)
        o_got.backward(do)

        e_o = (o_ref.float() - o_got.float()).abs().max().item()
        e_dq = (q_r.grad.float() - q_t.grad.float()).abs().max().item()
        e_dk = (k_r.grad.float() - k_t.grad.float()).abs().max().item()
        e_dv = (v_r.grad.float() - v_t.grad.float()).abs().max().item()
        tol = 0.025 if dt == torch.bfloat16 else 0.01
        assert max(e_o, e_dq, e_dk, e_dv) < tol, f"FAIL {label}: {(e_o, e_dq, e_dk, e_dv)}"
        print(f"  [PASS {label:32s}] O={e_o:.5f} | dQ={e_dq:.5f} | dK={e_dk:.5f} | dV={e_dv:.5f}")

    # Test autocast (FP32 inputs under BF16 autocast) + max_xor_blocks=0 (pure local window mode)
    q_f32 = (torch.randn(1, 4, 256, 128, dtype=torch.float32, device=dev) * 0.2).requires_grad_(True)
    k_f32 = (torch.randn(1, 2, 256, 128, dtype=torch.float32, device=dev) * 0.2).requires_grad_(True)
    v_f32 = (torch.randn(1, 2, 256, 128, dtype=torch.float32, device=dev) * 0.2).requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ac = block_xor_cayley_attention(q_f32, k_f32, v_f32, block_size=32, local_blocks=2, max_xor_blocks=0)
    assert o_ac.dtype == torch.bfloat16
    o_ac.sum().backward()
    assert q_f32.grad is not None and k_f32.grad is not None and v_f32.grad is not None
    print("  [PASS GQA_D128_autocast_max_xor_0     ] dtype=bf16 | grads=OK")


if __name__ == "__main__":
    print("=== Axyndra-C-Flash Unit Test Suite ===")
    test_fwht_spectral_gap()
    test_autograd_parity()
    print("ALL_AXYNDRA_C_FLASH_TESTS_PASSED")
