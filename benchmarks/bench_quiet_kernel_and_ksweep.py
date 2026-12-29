#!/usr/bin/env python3
"""Explicit Fwd+Bwd Kernel Overhead Benchmark for Quiet-HLC (`sink_logit` + `xor_bias` incl. d_sink/d_beta backward)
and `64K` Shift-Budget Sweep (`k = 6, 8, 10, 12, 14`) vs Forced `SDPBackend.FLASH_ATTENTION` (`enable_gqa=True`).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import block_xor_cayley_attention


def bench(fn, iters=6, warm=2) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    res = {"gpu": gpu, "pytorch": torch.__version__, "quiet_overhead": {}, "k_sweep_64k": {}}
    print(f"=== QUIET-HLC OVERHEAD & 64K K-SWEEP on {gpu} ===", flush=True)

    for label, B, Hq, Hkv, D in [("MHA_D64_H16", 2, 16, 16, 64), ("GQA_D128_Hq16_Hkv4", 2, 16, 4, 128)]:
        rows_oh = []
        print(f"\n[QUIET-HLC FWD+BWD OVERHEAD {label}]", flush=True)
        for N, ks in [(16384, 14), (32768, 14), (65536, 14)]:
            torch.cuda.empty_cache()
            q = (torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            k = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            v = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
            do = torch.randn_like(q) * 0.2
            sk = torch.full((Hq,), 6.0, dtype=torch.float32, device=dev, requires_grad=True)
            xb = torch.full((Hq,), -4.0, dtype=torch.float32, device=dev, requires_grad=True)
            iters = 6 if N <= 16384 else 4

            def _dense():
                q.grad = k.grad = v.grad = None
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(Hq != Hkv))
                o.backward(do)

            def _hlc():
                q.grad = k.grad = v.grad = None
                o = block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=3, num_layers=16, per_head=True)
                o.backward(do)

            def _quiet():
                q.grad = k.grad = v.grad = sk.grad = None
                o = block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=3, num_layers=16, per_head=True, sink_logit=sk)
                o.backward(do)

            def _quiet_beta():
                q.grad = k.grad = v.grad = sk.grad = xb.grad = None
                o = block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=3, num_layers=16, per_head=True, xor_bias=xb, sink_logit=sk)
                o.backward(do)

            td, th, tq, tqb = bench(_dense, iters), bench(_hlc, iters), bench(_quiet, iters), bench(_quiet_beta, iters)
            rows_oh.append({
                "N": N, "k": ks,
                "flash2_ms": round(td, 3), "hlc_ms": round(th, 3),
                "quiet_hlc_ms": round(tq, 3), "quiet_beta_hlc_ms": round(tqb, 3),
                "speedup_quiet_vs_flash2": round(td / tq, 2),
                "quiet_vs_hlc_pct": round(100.0 * (tq / th - 1.0), 2),
                "quiet_beta_vs_hlc_pct": round(100.0 * (tqb / th - 1.0), 2),
            })
            print(
                f"  [N={N:5d}] Flash2={td:8.2f}ms | HLC={th:6.2f}ms | Quiet={tq:6.2f}ms ({td/tq:5.2f}x, {100*(tq/th-1):+5.2f}%) | "
                f"Quiet+Beta={tqb:6.2f}ms ({td/tqb:5.2f}x, {100*(tqb/th-1):+5.2f}%)",
                flush=True,
            )
            if N == 65536:
                print(f"\n[64K K-SWEEP {label} (Quiet-HLC)] Flash2={td:.2f}ms", flush=True)
                ks_rows = []
                for kk in (6, 8, 10, 12, 14):
                    def _hk(kk=kk):
                        q.grad = k.grad = v.grad = sk.grad = None
                        o = block_xor_cayley_attention(q, k, v, 32, 2, kk, layer_idx=3, num_layers=16, per_head=True, sink_logit=sk)
                        o.backward(do)
                    tk = bench(_hk, iters=4)
                    ks_rows.append({"k": kk, "quiet_hlc_ms": round(tk, 3), "speedup_vs_flash2": round(td / tk, 2)})
                    print(f"  k={kk:2d} -> Quiet-HLC={tk:6.2f}ms ({td/tk:5.2f}x vs Flash2)", flush=True)
                res["k_sweep_64k"][label] = {"flash2_ms": round(td, 3), "rows": ks_rows}
            del q, k, v, do, sk, xb
        res["quiet_overhead"][label] = rows_oh

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"DONE_QUIET_OVERHEAD_KSWEEP -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
