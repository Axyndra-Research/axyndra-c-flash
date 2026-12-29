# axyndra-c-flash

**Zero-Table Tensor-Core Block-XOR-Cayley FlashAttention** — deterministic, self-transpose sparse attention in Triton with **0 MB index tables**, **0 MB backward CSC transpose tables**, and **zero atomic writes**.

Delivers **+59.2% end-to-end training throughput** at `16K` context (`90.1K` vs `56.6K tok/s`, within `2.4%` of pure sliding-window speed while providing global multi-hop connectivity) and up to **51.6×–52.5× kernel-level attention speedup** (sparse vs. dense attention Fwd+Bwd at `64K` on RTX 3090), with native **GQA**, `head_dim ∈ {64, 128}`, arbitrary non-32 `N`, `BF16`/`FP16`, `torch.amp.autocast`, and **layer-dependent complementary Cayley generators**.

> **Correction Notice (Spectral Gap — Thank You to Independent Review):**
> Our initial `v0.1.0` README mistakenly attributed the `0.500` Walsh-Hadamard spectral gap of the *full un-truncated* rank-1 outer-product multiset (`verify_fwht_spectral_gap`) to the *truncated* 6- and 14-shift budgets deployed in the kernel. In reality, an undirected pure-XOR Cayley graph over $\mathbb{F}_2^m$ requires at least $m = \lceil\log_2(N/32)\rceil$ linearly independent shifts to even be connected (`gap > 0`), so the `v0.1.0` truncated `4K (k=6)` schedule had `gap = 0.000` (bridged by local attention) and `16K/64K (k=14)` had `gap = 0.143`.
>
> We have corrected this immediately below with an **exact deployed-graph audit** (`audit_deployed_shift_graph`) and upgraded the generator to **Full-$\mathbb{F}_2$-Rank FWHT Minimax** + **Layer-Dependent Complementary Cayley Schedules** (zero extra FLOPs, `0 MB` tables), lifting `64K` 8-layer causal reachability from `69.47%` → **`98.62%`** and `4K (k=6)` 8-layer reachability from `90.36%` → **`100.00%`**. Strict baseline re-benchmarks (forced `SDPBackend.FLASH_ATTENTION`, native `enable_gqa=True`, fair Triton `block_sub` competitor) and 5-seed Hybrid/Layer-Complementary MQAR + converged BPE intelligence-per-compute studies are actively running for `v0.2.0`.

---

## Core Algebraic Idea (Why 0 MB Tables & 0 Atomics?)

Standard block-sparse FlashAttention kernels store a CSR forward index table and build a separate CSC transpose table (or incur `atomicAdd` contention) for `dK`/`dV` in backward.

`axyndra-c-flash` replaces arbitrary sparse index tables with deterministic **Block-XOR Cayley jumps over $\mathbb{F}_2^m$** (`BLOCK = 32`):

1. **Block-XOR Group Automorphism (Forward — `0 MB` block table):**
   For any block index `bq` and shift `s`,
   $$(b_q \cdot B + r) \oplus (s \cdot B) = (b_q \oplus s) \cdot B + r.$$
   Every query block `bq` computes its causal long-range key blocks on the fly in registers via `bk = bq ^ s` (for `bk < loc_start`), loading dense contiguous `32 × D` Tensor-Core tiles directly into `tl.dot`.

2. **XOR Involution (Backward — `0 MB` CSC transpose table, `0` atomics):**
   Because XOR is its own inverse,
   $$(b_q \oplus s) \oplus s = b_q.$$
   In the backward `dK`/`dV` pass, each key-block threadblock `bk` computes every query block `bq` that attended to it **directly in registers** via `bq = bk ^ s` (keeping `bq > bk` and `bk < max(0, bq - LOCAL_BLOCKS + 1)`). Zero transpose tables, zero scatter, zero atomics — and for GQA (`H_q > H_kv`), each threadblock loops cleanly over its `H_q / H_kv` query heads lock-free.

3. **Exact Deployed Graph Audit & Layer-Dependent Complementary Generators (`0` Extra FLOPs):**
   While the full theoretical rank-1 outer-product multiset (`2^{2\lceil\sqrt{m}\rceil}` elements) has exact FWHT spectral gap `0.500`, a practical kernel uses a fixed small budget of `k` shifts per layer (`k = 6..14`). Instead of naive power-of-two truncation, `axyndra-c-flash` now uses:
   - **Full-$\mathbb{F}_2$-Rank FWHT Minimax (`mode="fwht_opt"`):** Guarantees `rank(S) = m` and `gap > 0` whenever `k >= m`, doubling the deployed per-layer XOR gap at `16K` and `64K` (`0.143 → 0.286`).
   - **Layer-Dependent Complementary Schedules (`layer_idx`, `num_layers`):** Assigns complementary shift subsets $S_0, \dots, S_{L-1}$ across layers that jointly cancel residual Walsh modes — same `k` shifts/layer, `0 MB` tables, `0` extra FLOPs:

| Context `N` (`nb`, `m`, `k`) | Schedule | Per-Layer Deployed XOR Gap | Union XOR Gap (`8L`) | 4-Layer Causal Reach | **8-Layer Causal Reach** | Layers for 100% Reach |
|---|---|---:|---:|---:|---:|---:|
| **`4,096`** (`128`, `m=7`, `k=6`) | `v0.1.0` Legacy | `0.000`* | `0.000` | `40.32%` | `90.36%` | `13` |
| **`4,096`** (`128`, `m=7`, `k=6`) | Static FullRank-FWHT | `0.000`* | `0.000` | `45.18%` | `95.30%` | `11` |
| **`4,096`** (`128`, `m=7`, `k=6`) | **Layer-Complementary (`8L`)** | `0.000`* | **`0.792`** | **`94.10%`** | **`100.00%`** | **`7`** |
| **`4,096`** (`128`, `m=7`, `k=8`) | Static FullRank-FWHT | **`0.250`** | `0.250` | `63.60%` | `99.95%` | `9` |
| **`16,384`** (`512`, `m=9`, `k=14`) | `v0.1.0` Legacy | `0.143` | `0.143` | `37.80%` | `99.66%` | `9` |
| **`16,384`** (`512`, `m=9`, `k=14`) | Static FullRank-FWHT | **`0.286`** | `0.286` | `59.06%` | **`100.00%`** | **`8`** |
| **`16,384`** (`512`, `m=9`, `k=14`) | **Layer-Complementary (`8L`)** | **`0.286`** | **`0.857`** | **`93.77%`** | **`99.91%`** | `9` |
| **`65,536`** (`2048`, `m=11`, `k=14`) | `v0.1.0` Legacy | `0.143` | `0.143` | `13.64%` | `69.47%` | `17` |
| **`65,536`** (`2048`, `m=11`, `k=14`) | Static FullRank-FWHT | **`0.286`** | `0.286` | `21.90%` | `92.70%` | `13` |
| **`65,536`** (`2048`, `m=11`, `k=14`) | **Layer-Complementary (`8L`)** | `0.143..0.286` | **`0.793`** | **`75.42%`** | **`98.62%`** | `16` |

*\*Linear algebra lower bound: any single-layer pure-XOR graph over $\mathbb{F}_2^m$ with $k < m$ shifts spans at most a $k$-dimensional subspace (`gap = 0.000`); local causal blocks and complementary shifts across layers bridge the full space.*

---

## Installation

```bash
pip install git+https://github.com/Axyndra-Research/axyndra-c-flash.git
# or locally:
git clone https://github.com/Axyndra-Research/axyndra-c-flash.git
cd axyndra-c-flash && pip install -e .
```

Requirements: Python `>= 3.10`, PyTorch `>= 2.2`, Triton `>= 2.2`, CUDA GPU with BF16/FP16 Tensor Cores.

---

## Quickstart

```python
import torch
from axyndra_c_flash import (
    block_xor_cayley_attention,
    BlockXORCayleyAttention,
    build_layer_complementary_shifts,
    audit_deployed_shift_graph,
)

# Native GQA: B=2, H_q=16, H_kv=4, N=16384, D=128 (BF16 or FP16; non-32 N supported!)
q = torch.randn(2, 16, 16384, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(2, 4, 16384, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(2, 4, 16384, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

# Layer-dependent complementary Cayley schedule (layer 3 of 8; 0 MB tables, 0 extra FLOPs)
out = block_xor_cayley_attention(
    q, k, v, block_size=32, local_blocks=2, max_xor_blocks=14, layer_idx=3, num_layers=8
)
out.sum().backward()

# Audit the exact deployed graph's spectral gap and causal reachability
sched = build_layer_complementary_shifts(num_blocks=16384 // 32, max_shifts=14, num_layers=8)
print(audit_deployed_shift_graph(16384 // 32, sched, local_blocks=2, num_layers=8))
```

---

## Benchmarks (NVIDIA GeForce RTX 3090, BF16)

All `v0.1.0` numbers below are archived verbatim in [`benchmarks/results_rtx3090.json`](benchmarks/results_rtx3090.json). *(Note: `v0.1.0` dense SDPA baselines used PyTorch auto-dispatch and `repeat_interleave` for GQA, and `block_sub_same` used dense-masked SDPA. Strict `v0.2.0` re-benchmarks forcing `SDPBackend.FLASH_ATTENTION`, native `enable_gqa=True`, and a fair Triton `block_sub` sparse kernel are currently running and will replace this section once archived.)*

### 1. End-to-End Real BPE Training Throughput (`FineWeb-Edu`, `49.3M` `D_head=128` GQA + `Muon`)

The most practically meaningful systems metric is **full end-to-end model throughput** (including 50,257-vocab tied LM head, SwiGLU MLP, and Muon optimizer step):

| Context `N` | Attention Topology | Step Time | Full Model Throughput | Val Loss (`200–400` st)* | Val PPL* |
|---|---|---:|---:|---:|---:|
| **`16,384`** (`B=1`, `200` st) | Dense SDPA | `289.51 ms` | `56,593 tok/s` | `6.3795` | `589.64` |
| **`16,384`** (`B=1`, `200` st) | **`axyndra-c-flash` (`<=512` keys)** | **`181.85 ms`** | **`90,098 tok/s` (+59.2% E2E)** | `6.0631` | `429.70` |
| **`16,384`** (`B=1`, `200` st) | Sliding Window (`local=64`, `0` global reach) | `177.50 ms` | `92,305 tok/s` | `5.8267` | `339.25` |
| **`4,096`** (`B=4`, `400` st) | Dense SDPA | `203.35 ms` | `80,569 tok/s` | `5.7646` | `318.81` |
| **`4,096`** (`B=4`, `400` st) | **`axyndra-c-flash` (`<=256` keys)** | **`178.62 ms`** | **`91,725 tok/s` (+13.8% E2E)** | `5.4321` | `228.63` |
| **`4,096`** (`B=4`, `400` st) | Sliding Window (`local=64`, `0` global reach) | `176.71 ms` | `92,719 tok/s` | `5.3720` | `215.29` |

*\*Honest caveat on early-step PPL:* 200–400 steps from random initialization is far from convergence — pure sliding window achieves lower early PPL because local syntax dominates early gradients. Converged multi-seed intelligence-per-compute experiments (equal wall-clock time to target loss) are in progress for `v0.2.0`.

### 2. Kernel-Level Attention Speedup (Sparse Attention vs. Dense SDPA, Fwd+Bwd)

*(Measures the isolated attention operator only — do NOT interpret kernel attention speedup as end-to-end model speedup!)*

| Sequence `N` | Max Keys / Query | MHA `D=64` (`H=16`, `B=2`) SDPA → **c-flash** | Kernel Speedup | GQA `D=128` (`16:4`, `B=2`) SDPA → **c-flash** | Kernel Speedup |
|---:|---:|---:|---:|---:|---:|
| `2,048` | `256` | `1.532 ms` → **`0.584 ms`** | `2.63×` | `2.313 ms` → **`0.746 ms`** | `3.10×` |
| `4,096` | `256` | `4.506 ms` → **`1.494 ms`** | `3.02×` | `7.993 ms` → **`1.706 ms`** | `4.68×` |
| `8,192` | `384` | `15.002 ms` → **`1.691 ms`** | `8.87×` | `29.569 ms` → **`3.447 ms`** | `8.58×` |
| `16,384` | `512` | `57.818 ms` → **`4.153 ms`** | `13.92×` | `115.741 ms` → **`8.468 ms`** | `13.67×` |
| `32,768` | `512` | `228.859 ms` → **`8.616 ms`** | `26.56×` | `455.927 ms` → **`17.189 ms`** | `26.52×` |
| `65,536` | `512` | `932.959 ms` → **`17.778 ms`** | `52.48×` | `1,821.494 ms` → **`35.309 ms`** | `51.59×` |

---

## Honest Limitations & Open Scientific Questions

1. **Associative Recall Bottleneck on 100% Static Sparse Stacks:**
   In earlier internal testing (`N=512`, scattered key-value MQAR), **all** 100% static oblivious sparse topologies collapsed (`~4–6%` accuracy vs `100%` dense). Recovering associative recall via **Hybrid stacks (`50% / 75% / 87.5%` C-Flash + global layers)** and **Layer-Dependent Complementary Cayley shifts** is our #1 active experiment for `v0.2.0`.
2. **Pretraining / Context Extension Only (Not a Zero-Shot Frozen Drop-In):**
   Switching a frozen dense checkpoint directly to sparse attention degrades quality without continual pretraining or context extension.
3. **Attention vs. MLP Scaling Crossover:**
   Because attention scales as $O(N^2 d)$ while FFN scales as $O(N d^2)$, end-to-end training savings are largest at long context (`16K–1M` tokens), on sparse MoE architectures, and in cluster-scale Context Parallelism (where `bk = bq ^ s` also turns $O(P)$ Ring Attention passes into $O(\log P)$ symmetric XOR peer swaps).

---

## Verification & Reproducibility

```bash
# Exact deployed-graph spectral/reachability audit + extended autograd parity (up to max_xor_blocks=14 at N=4096)
python tests/test_parity.py

# Kernel + E2E BPE benchmark suite
python benchmarks/bench_e2e_bpe.py
```

---

## Acknowledgments & License

- The rank-1 binary outer-product Cayley expander motivation comes from the Lean 4 formalizations in [`constantterm/gln`](https://github.com/constantterm/gln) (`CayleyExpander.lean`, `RoutingNetwork.lean`, `WalshHadamard.lean`).
- We gratefully acknowledge the independent technical review that identified the full-multiset vs. truncated-shift spectral gap discrepancy and inspired the deployed-graph auditor and layer-dependent complementary generator design.
- Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
