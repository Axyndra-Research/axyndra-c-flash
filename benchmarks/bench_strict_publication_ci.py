#!/usr/bin/env python3
"""Publication-Grade Kernel Timing Benchmark (Reviewer Section 3 & Section 4 Protocol).

Measures ALL 16 layer schedules (`layer_idx = 0..15`, `num_layers = 16`) across `30` paired timing rounds
at `N = 65,536` (Fwd+Bwd BF16, forced `SDPBackend.FLASH_ATTENTION` with native `enable_gqa=True`), reporting:
  - Median, mean, p5/p95, and 95% bootstrap confidence intervals of speedup & Quiet-HLC overhead
  - Explicit `k = 8` (1.001x cover), `k = 12` (1.501x), `k = 14` (1.752x), and `k = 16` (2.002x double cover!)
  - Explicit Quiet-HLC (`sink_logit`, incl. `d_sink` backward) vs non-Quiet HLC overhead at `k = 8, 14, 16`
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import block_xor_cayley_attention


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    meds = sorted(statistics.median([vals[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return round(meds[int(0.025 * n_boot)], 4), round(meds[int(0.975 * n_boot)], 4)


def summarize_ms(samples: list[float]) -> dict:
    s = sorted(samples)
    lo, hi = bootstrap_ci(s)
    return {
        "n": len(s),
        "median_ms": round(statistics.median(s), 3),
        "mean_ms": round(statistics.mean(s), 3),
        "min_ms": round(s[0], 3),
        "p95_ms": round(s[int(0.95 * (len(s) - 1))], 3),
        "ci95_median_ms": [lo, hi],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    N = 65536
    num_layers = 16
    print(f"=== PUBLICATION-GRADE 64K ALL-16-LAYER 30-ROUND CI BENCHMARK on {gpu} (rounds={args.rounds}) ===", flush=True)
    res = {"gpu": gpu, "pytorch": torch.__version__, "N": N, "num_layers": num_layers, "rounds": args.rounds, "configs": {}}

    for cfg_name, B, Hq, Hkv, D in [("MHA_D64_H16", 2, 16, 16, 64), ("GQA_D128_Hq16_Hkv4", 2, 16, 4, 128)]:
        torch.cuda.empty_cache()
        q = (torch.randn(B, Hq, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        k = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        v = (torch.randn(B, Hkv, N, D, dtype=torch.bfloat16, device=dev) * 0.2).requires_grad_(True)
        do = torch.randn_like(q) * 0.2
        sk = torch.full((Hq,), 6.0, dtype=torch.float32, device=dev, requires_grad=True)

        def _time_once(fn) -> float:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            return 1000.0 * (time.perf_counter() - t0)

        def _dense():
            q.grad = k.grad = v.grad = None
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(Hq != Hkv))
            o.backward(do)

        # Warmup all kernels & all 16 layers cleanly
        for _ in range(2):
            _dense()
        for ks in (8, 12, 14, 16):
            for l_idx in range(num_layers):
                q.grad = k.grad = v.grad = None
                block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=l_idx, num_layers=num_layers, per_head=True).backward(do)
                q.grad = k.grad = v.grad = sk.grad = None
                block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=l_idx, num_layers=num_layers, per_head=True, sink_logit=sk).backward(do)
        torch.cuda.synchronize()

        # Paired rounds cycling across all 16 layer schedules (`l_idx = r % 16`, so all 16 layers are measured!)
        dense_ms = []
        hlc_ms = {ks: [] for ks in (8, 12, 14, 16)}
        quiet_ms = {ks: [] for ks in (8, 12, 14, 16)}
        for r in range(args.rounds):
            l_idx = r % num_layers
            dense_ms.append(_time_once(_dense))
            for ks in (8, 12, 14, 16):
                def _h(ks=ks, l_idx=l_idx):
                    q.grad = k.grad = v.grad = None
                    block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=l_idx, num_layers=num_layers, per_head=True).backward(do)
                def _q(ks=ks, l_idx=l_idx):
                    q.grad = k.grad = v.grad = sk.grad = None
                    block_xor_cayley_attention(q, k, v, 32, 2, ks, layer_idx=l_idx, num_layers=num_layers, per_head=True, sink_logit=sk).backward(do)
                hlc_ms[ks].append(_time_once(_h))
                quiet_ms[ks].append(_time_once(_q))

        d_sum = summarize_ms(dense_ms)
        cfg_out = {"flash2_dense": d_sum, "k_results": {}}
        print(f"\n[{cfg_name} N=65536 | Flash2 median={d_sum['median_ms']:.2f}ms CI={d_sum['ci95_median_ms']}]", flush=True)
        for ks in (8, 12, 14, 16):
            hs = summarize_ms(hlc_ms[ks])
            qs = summarize_ms(quiet_ms[ks])
            spd_h = [d / h for d, h in zip(dense_ms, hlc_ms[ks])]
            spd_q = [d / qv for d, qv in zip(dense_ms, quiet_ms[ks])]
            oh_pct = [100.0 * (qv / h - 1.0) for h, qv in zip(hlc_ms[ks], quiet_ms[ks])]
            cfg_out["k_results"][str(ks)] = {
                "hlc": hs,
                "quiet_hlc": qs,
                "speedup_hlc_median": round(statistics.median(spd_h), 2),
                "speedup_hlc_ci95": list(bootstrap_ci(spd_h)),
                "speedup_quiet_median": round(statistics.median(spd_q), 2),
                "speedup_quiet_ci95": list(bootstrap_ci(spd_q)),
                "quiet_overhead_pct_median": round(statistics.median(oh_pct), 2),
                "quiet_overhead_pct_ci95": list(bootstrap_ci(oh_pct)),
            }
            kr = cfg_out["k_results"][str(ks)]
            print(
                f"  k={ks:2d} | HLC={hs['median_ms']:6.2f}ms ({kr['speedup_hlc_median']:5.2f}x CI={kr['speedup_hlc_ci95']}) | "
                f"Quiet={qs['median_ms']:6.2f}ms ({kr['speedup_quiet_median']:5.2f}x CI={kr['speedup_quiet_ci95']}) | "
                f"Quiet_OH={kr['quiet_overhead_pct_median']:+5.2f}% CI={kr['quiet_overhead_pct_ci95']}",
                flush=True,
            )
        res["configs"][cfg_name] = cfg_out
        del q, k, v, do, sk
        torch.cuda.empty_cache()

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"DONE_PUBLICATION_CI -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
