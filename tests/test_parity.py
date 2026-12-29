"""Unit tests for axyndra-c-flash: deployed graph audit + extended autograd parity (up to max_xor_blocks=14)."""
from __future__ import annotations

import torch

from axyndra_c_flash import (
    audit_deployed_shift_graph,
    block_xor_cayley_attention,
    build_block_cayley_shifts,
    build_head_layer_covering_shifts,
    build_layer_complementary_shifts,
    reference_block_xor_cayley_attention,
    verify_fwht_spectral_gap,
)
from axyndra_c_flash.mqar_partition import get_balanced_kv_partition, sample_balanced_vals


def test_mqar_partition_zero_overlap_and_zero_parity_bias() -> None:
    for V in (128, 256, 512, 1024, 2048):
        tr_p, un_p, um = get_balanced_kv_partition(V, V)
        g = torch.Generator().manual_seed(12345 + V)
        ks = torch.randint(1, V + 1, (4096,), generator=g)
        vt = sample_balanced_vals(ks, V, V, "train", g)
        vu = sample_balanced_vals(ks, V, V, "unseen", g)
        assert not bool(um[ks, vt].any().item()), "Train sample leaked into unseen!"
        assert bool(um[ks, vu].all().item()), "Unseen sample leaked into train!"
        par_t = float(((ks & 1) == (vt & 1)).float().mean().item())
        par_u = float(((ks & 1) == (vu & 1)).float().mean().item())
        assert abs(par_t - 0.5) < 0.03 and abs(par_u - 0.5) < 0.03, f"Parity skew for V={V}: {par_t}, {par_u}"
        print(f"  [PASS MQAR-PARTITION V={V:4d}] overlap=0.000% | same_parity(train)={par_t:.3f} | same_parity(unseen)={par_u:.3f}")


def test_full_multiset_and_deployed_graph_audit() -> None:
    # 1) Full un-truncated theoretical rank-1 multiset (NEVER conflated with truncated schedules!)
    for m in (6, 8, 10, 12, 16):
        res = verify_fwht_spectral_gap(m)
        assert res["spectral_gap"] >= 0.499999, f"Unexpected full-multiset gap: {res}"
        print(
            f"  [FULL-MULTISET m={m:2d} N={res['N']:5d}] size={res['full_multiset_size']:4d} "
            f"uniq={res['unique_nonzero_generators']:3d} | gap={res['spectral_gap']:.6f}"
        )

    # 2) Exact deployed-graph audit on actual kernel schedules (static FullRank-FWHT vs Layer-Complementary)
    for N, k_sh, exp_min_8l in [(4096, 6, 99.9), (4096, 8, 99.9), (16384, 14, 99.5), (65536, 14, 98.0)]:
        nb = N // 32
        st = build_block_cayley_shifts(nb, k_sh, local_blocks=2, mode="fwht_opt")
        cp = build_layer_complementary_shifts(nb, k_sh, num_layers=8, local_blocks=2)
        a_st = audit_deployed_shift_graph(nb, [st], local_blocks=2, num_layers=8)
        a_cp = audit_deployed_shift_graph(nb, cp, local_blocks=2, num_layers=8)
        if k_sh >= a_st["n_bits"]:
            assert a_st["per_layer_xor_gap_min"] > 0.0, f"Full-rank static schedule disconnected: {a_st}"
        assert a_cp["reachability_pct"][8] >= exp_min_8l, f"Layer-comp 8L reach below target: {a_cp}"
        print(
            f"  [DEPLOYED N={N:5d} k={k_sh:2d}] static_gap={a_st['per_layer_xor_gap_min']:.3f} "
            f"(8L={a_st['reachability_pct'][8]:6.2f}%) | layer_comp union_gap={a_cp['union_xor_gap']:.3f} "
            f"(4L={a_cp['reachability_pct'][4]:6.2f}%, 8L={a_cp['reachability_pct'][8]:6.2f}%)"
        )

    # 3) Exact 1-Hop Causal Universality verification for BOTH power-of-2 AND non-power-of-2 block counts + Post-Binding HLC
    for nb, L, H, k_sh, sl in [
        (32, 8, 4, 1, 0),
        (33, 8, 4, 2, 0),
        (50, 8, 4, 2, 0),
        (100, 8, 8, 2, 0),
        (2048, 16, 16, 14, 1),
        (3000, 24, 16, 14, 1),
        (4096, 24, 16, 14, 2),
    ]:
        hlc = build_head_layer_covering_shifts(nb, k_sh, num_layers=L, num_heads=H, local_blocks=2, start_cover_layer=sl)
        req = {bq ^ bk for bq in range(nb) for bk in range(max(0, bq - 1))}
        cov = {s for l in range(sl, L) for h in range(H) for s in hlc[l][h]}
        assert not (req - cov), f"Missing HLC shifts for nb={nb}, start_l={sl}: {len(req - cov)}"
        print(f"  [HLC-UNIVERSAL nb={nb:4d} {L:2d}Lx{H:2d}Hx{k_sh:2d} start_l={sl}] req={len(req):4d} covered={len(req):4d} (100.00%)")


def test_autograd_parity() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    configs = [
        # (label, B, Hq, Hkv, N, D, dtype, max_xor, layer_idx, num_layers, per_head)
        ("MHA D=64  N=1024 k=6  BF16",        1, 4, 4, 1024,  64, torch.bfloat16,  6, None, None, False),
        ("MHA D=128 N=1024 k=6  BF16",        1, 4, 4, 1024, 128, torch.bfloat16,  6, None, None, False),
        ("GQA D=128 N=1024 k=6  BF16",        1, 8, 2, 1024, 128, torch.bfloat16,  6, None, None, False),
        ("GQA D=64  N=1000 k=6  BF16 non-32", 1, 8, 2, 1000,  64, torch.bfloat16,  6, None, None, False),
        ("GQA D=128 N=1037 k=6  FP16 non-32", 1, 8, 2, 1037, 128, torch.float16,   6, None, None, False),
        # Headline-budget parity: max_xor_blocks = 14 at N = 4096 (MHA D=64 + GQA D=128 + Layer-Complementary!)
        ("MHA D=64  N=4096 k=14 BF16",        1, 2, 2, 4096,  64, torch.bfloat16, 14, None, None, False),
        ("GQA D=128 N=4096 k=14 BF16",        1, 4, 2, 4096, 128, torch.bfloat16, 14, None, None, False),
        ("GQA D=128 N=4096 k=14 LayerComp L3",1, 4, 2, 4096, 128, torch.bfloat16, 14,    3,    8, False),
        ("GQA D=128 N=4096 k=14 HLC PerHead", 1, 8, 2, 4096, 128, torch.bfloat16, 14,    3,    8, True),
        ("GQA D=128 N=1056 nb=33 HLC non-pow2",1, 8, 2, 1056, 128, torch.bfloat16,  6,    3,    8, True),
    ]
    for label, B, Hq, Hkv, N, D, dt, mx, l_idx, n_l, ph in configs:
        torch.manual_seed(42)
        q_r = (torch.randn(B, Hq, N, D, dtype=dt, device=dev) * 0.2).requires_grad_(True)
        k_r = (torch.randn(B, Hkv, N, D, dtype=dt, device=dev) * 0.2).requires_grad_(True)
        v_r = (torch.randn(B, Hkv, N, D, dtype=dt, device=dev) * 0.2).requires_grad_(True)
        do = torch.randn(B, Hq, N, D, dtype=dt, device=dev) * 0.2

        o_ref = reference_block_xor_cayley_attention(
            q_r, k_r, v_r, block_size=32, local_blocks=2, max_xor_blocks=mx, layer_idx=l_idx, num_layers=n_l, per_head=ph
        )
        o_ref.backward(do)

        q_t = q_r.detach().clone().requires_grad_(True)
        k_t = k_r.detach().clone().requires_grad_(True)
        v_t = v_r.detach().clone().requires_grad_(True)
        o_got = block_xor_cayley_attention(
            q_t, k_t, v_t, block_size=32, local_blocks=2, max_xor_blocks=mx, layer_idx=l_idx, num_layers=n_l, per_head=ph
        )
        o_got.backward(do)

        e_o = (o_ref.float() - o_got.float()).abs().max().item()
        e_dq = (q_r.grad.float() - q_t.grad.float()).abs().max().item()
        e_dk = (k_r.grad.float() - k_t.grad.float()).abs().max().item()
        e_dv = (v_r.grad.float() - v_t.grad.float()).abs().max().item()
        tol = 0.025 if dt == torch.bfloat16 else 0.01
        assert max(e_o, e_dq, e_dk, e_dv) < tol, f"FAIL {label}: {(e_o, e_dq, e_dk, e_dv)}"
        print(f"  [PASS {label:34s}] O={e_o:.5f} | dQ={e_dq:.5f} | dK={e_dk:.5f} | dV={e_dv:.5f}")

    # Test autocast (FP32 inputs under BF16 autocast) + max_xor_blocks=0 (pure local window mode)
    q_f32 = (torch.randn(1, 4, 256, 128, dtype=torch.float32, device=dev) * 0.2).requires_grad_(True)
    k_f32 = (torch.randn(1, 2, 256, 128, dtype=torch.float32, device=dev) * 0.2).requires_grad_(True)
    v_f32 = (torch.randn(1, 2, 256, 128, dtype=torch.float32, device=dev) * 0.2).requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ac = block_xor_cayley_attention(q_f32, k_f32, v_f32, block_size=32, local_blocks=2, max_xor_blocks=0)
    assert o_ac.dtype == torch.bfloat16
    o_ac.sum().backward()
    assert q_f32.grad is not None and k_f32.grad is not None and v_f32.grad is not None
    print("  [PASS GQA_D128_autocast_max_xor_0       ] dtype=bf16 | grads=OK")

    # Test learnable per-head distant logit bias `xor_bias` (exact O, dQ, dK, dV, d_xor_bias parity — even & non-32!)
    for label, N in [("GQA D=128 N=1024 HLC xor_bias", 1024), ("GQA D=128 N=1037 HLC xor_bias non-32", 1037)]:
        torch.manual_seed(77)
        q_r = (torch.randn(2, 8, N, 128, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        k_r = (torch.randn(2, 2, N, 128, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        v_r = (torch.randn(2, 2, N, 128, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        xb_r = torch.linspace(-4.0, -0.5, 8, dtype=torch.float32, device=dev).requires_grad_(True)
        do = torch.randn(2, 8, N, 128, dtype=torch.bfloat16, device=dev) * 0.2
        o_ref = reference_block_xor_cayley_attention(
            q_r, k_r, v_r, block_size=32, local_blocks=2, max_xor_blocks=6, layer_idx=3, num_layers=8, per_head=True, xor_bias=xb_r
        )
        o_ref.backward(do)

        q_t = q_r.detach().clone().requires_grad_(True)
        k_t = k_r.detach().clone().requires_grad_(True)
        v_t = v_r.detach().clone().requires_grad_(True)
        xb_t = xb_r.detach().clone().requires_grad_(True)
        o_got = block_xor_cayley_attention(
            q_t, k_t, v_t, block_size=32, local_blocks=2, max_xor_blocks=6, layer_idx=3, num_layers=8, per_head=True, xor_bias=xb_t
        )
        o_got.backward(do)

        e_o = (o_ref.float() - o_got.float()).abs().max().item()
        e_dq = (q_r.grad.float() - q_t.grad.float()).abs().max().item()
        e_dk = (k_r.grad.float() - k_t.grad.float()).abs().max().item()
        e_dv = (v_r.grad.float() - v_t.grad.float()).abs().max().item()
        e_xb = (xb_r.grad.float() - xb_t.grad.float()).abs().max().item()
        rel_xb = e_xb / max(1e-6, xb_r.grad.float().abs().max().item())
        assert max(e_o, e_dq, e_dk, e_dv) < 0.025 and rel_xb < 0.02, f"FAIL {label}: {(e_o, e_dq, e_dk, e_dv, e_xb, rel_xb)}"
        print(f"  [PASS {label:38s}] O={e_o:.5f} | dQ={e_dq:.5f} | dK={e_dk:.5f} | dV={e_dv:.5f} | dBeta_rel={rel_xb:.5f}")

    # Test Quiet-HLC zero-value attention sink `sink_logit` (fixed AND adaptive `tau = log(n_i) + delta`, even & non-32!)
    for label, N, adapt in [
        ("GQA D=128 N=1024 Quiet-HLC fixed",       1024, False),
        ("GQA D=128 N=1037 Quiet-HLC fixed non32", 1037, False),
        ("GQA D=128 N=1024 Quiet-HLC ADAPTIVE",    1024, True),
        ("GQA D=128 N=1037 Quiet-HLC ADAPT non32", 1037, True),
    ]:
        torch.manual_seed(88 if not adapt else 99)
        q_r = (torch.randn(2, 8, N, 128, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        k_r = (torch.randn(2, 2, N, 128, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        v_r = (torch.randn(2, 2, N, 128, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        xb_r = torch.linspace(-3.0, 0.5, 8, dtype=torch.float32, device=dev).requires_grad_(True)
        sk_r = torch.linspace(-1.5, 2.5, 8, dtype=torch.float32, device=dev).requires_grad_(True)
        do = torch.randn(2, 8, N, 128, dtype=torch.bfloat16, device=dev) * 0.2
        o_ref = reference_block_xor_cayley_attention(
            q_r, k_r, v_r, block_size=32, local_blocks=2, max_xor_blocks=6, layer_idx=3, num_layers=8, per_head=True,
            xor_bias=xb_r, sink_logit=sk_r, adaptive_sink=adapt,
        )
        o_ref.backward(do)

        q_t = q_r.detach().clone().requires_grad_(True)
        k_t = k_r.detach().clone().requires_grad_(True)
        v_t = v_r.detach().clone().requires_grad_(True)
        xb_t = xb_r.detach().clone().requires_grad_(True)
        sk_t = sk_r.detach().clone().requires_grad_(True)
        o_got = block_xor_cayley_attention(
            q_t, k_t, v_t, block_size=32, local_blocks=2, max_xor_blocks=6, layer_idx=3, num_layers=8, per_head=True,
            xor_bias=xb_t, sink_logit=sk_t, adaptive_sink=adapt,
        )
        o_got.backward(do)

        e_o = (o_ref.float() - o_got.float()).abs().max().item()
        e_dq = (q_r.grad.float() - q_t.grad.float()).abs().max().item()
        e_dk = (k_r.grad.float() - k_t.grad.float()).abs().max().item()
        e_dv = (v_r.grad.float() - v_t.grad.float()).abs().max().item()
        rel_xb = (xb_r.grad.float() - xb_t.grad.float()).abs().max().item() / max(1e-6, xb_r.grad.float().abs().max().item())
        rel_sk = (sk_r.grad.float() - sk_t.grad.float()).abs().max().item() / max(1e-6, sk_r.grad.float().abs().max().item())
        assert max(e_o, e_dq, e_dk, e_dv) < 0.025 and rel_xb < 0.02 and rel_sk < 0.02, f"FAIL {label}: {(e_o, e_dq, e_dk, e_dv, rel_xb, rel_sk)}"
        print(f"  [PASS {label:38s}] O={e_o:.5f} | dQ={e_dq:.5f} | dK={e_dk:.5f} | dV={e_dv:.5f} | dBeta={rel_xb:.5f} | dSink={rel_sk:.5f}")


if __name__ == "__main__":
    print("=== Axyndra-C-Flash Unit Test Suite (v0.2) ===")
    test_mqar_partition_zero_overlap_and_zero_parity_bias()
    test_full_multiset_and_deployed_graph_audit()
    test_autograd_parity()
    print("ALL_AXYNDRA_C_FLASH_TESTS_PASSED")
