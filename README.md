# axyndra-c-flash

**Zero-Table Tensor-Core Block-XOR-Cayley FlashAttention** — deterministic, self-transpose sparse attention in Triton with **0 MB index tables**, **0 MB backward CSC transpose tables**, and **zero atomic writes**.

Up to **51.6×–52.5× faster** full Forward+Backward training than PyTorch FlashAttention-2 at `64K` (`130.8×` forward at `128K`), with native **GQA**, `head_dim ∈ {64, 128}`, arbitrary sequence lengths `N` (including non-multiples of 32), `BF16`/`FP16`, and `torch.amp.autocast` support.

---

## Core Algebraic Idea (Why 0 MB Tables & 0 Atomics?)

Standard block-sparse FlashAttention kernels store a CSR forward index table and build a separate CSC transpose table (or use slow `atomicAdd` contention) for `dK`/`dV` in backward.

`axyndra-c-flash` replaces arbitrary sparse tables with a **deterministic Cayley graph over $\mathbb{F}_2^m$** shifted at block granularity (`BLOCK = 32`):

1. **Block-XOR Group Automorphism (Forward — `0 MB` block table):**
   For any block index `bq` and shift `s`,
   $$(b_q \cdot B + r) \oplus (s \cdot B) = (b_q \oplus s) \cdot B + r.$$
   Every query block `bq` simply computes its causal long-range key blocks on the fly in registers via `bk = bq ^ s` (for `bk < loc_start`), loading dense contiguous `32 × D` Tensor-Core tiles directly into `tl.dot`.

2. **XOR Involution (Backward — `0 MB` CSC transpose table, `0` atomics):**
   Because XOR is its own inverse,
   $$(b_q \oplus s) \oplus s = b_q.$$
   In the backward `dK`/`dV` pass, each key-block threadblock `bk` finds every query block `bq` that attended to it **directly in registers** via `bq = bk ^ s` (keeping `bq > bk` and `bk < max(0, bq - LOCAL_BLOCKS + 1)`). No transpose table, no scatter, no atomics — and for GQA (`H_q > H_kv`), each threadblock loops cleanly over its `H_q / H_kv` query heads lock-free.

3. **Deterministic Expander Spectral Gap ($\ge 0.50$, Zero RNG):**
   The block shift schedule combines multi-scale dyadic powers of two with rank-1 binary outer-product Cayley generators over $\mathbb{F}_2^m$ (verified via exact Fast Walsh-Hadamard Transform to achieve exact spectral gap $\lambda_1 - \lambda_2 = 0.500000$ across $N \in \{64 \dots 65536\}$ with $O(\log N)$ diameter and zero random seeds).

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
from axyndra_c_flash import block_xor_cayley_attention, BlockXORCayleyAttention

# Native GQA: B=2, H_q=16, H_kv=4, N=16384, D=128 (BF16 or FP16; non-32 N supported!)
q = torch.randn(2, 16, 16384, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(2, 4, 16384, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(2, 4, 16384, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

# Functional API (full autograd Forward + Self-Transpose Backward, 0 MB tables)
out = block_xor_cayley_attention(q, k, v, block_size=32, local_blocks=2, max_xor_blocks=14)
out.sum().backward()

# Or drop-in nn.Module (also respects torch.amp.autocast("cuda", dtype=torch.bfloat16))
attn = BlockXORCayleyAttention(block_size=32, local_blocks=2, max_xor_blocks=14)
out = attn(q, k, v)
```

---

## Benchmarks (NVIDIA GeForce RTX 3090, BF16)

All numbers below are archived verbatim in [`benchmarks/results_rtx3090.json`](benchmarks/results_rtx3090.json) and reproducible via `python tests/test_parity.py` and `python benchmarks/bench_e2e_bpe.py`.

### 1. Kernel Forward + Backward vs. PyTorch FlashAttention-2 (`SDPA`)

| Sequence `N` | Max Keys / Query | MHA `D=64` (`H=16`, `B=2`) Flash2 → **c-flash** | Speedup | GQA `D=128` (`16:4`, `B=2`) Flash2 → **c-flash** | Speedup |
|---:|---:|---:|---:|---:|---:|
| `2,048` | `256` | `1.532 ms` → **`0.584 ms`** | **2.63×** | `2.313 ms` → **`0.746 ms`** | **3.10×** |
| `4,096` | `256` | `4.506 ms` → **`1.494 ms`** | **3.02×** | `7.993 ms` → **`1.706 ms`** | **4.68×** |
| `8,192` | `384` | `15.002 ms` → **`1.691 ms`** | **8.87×** | `29.569 ms` → **`3.447 ms`** | **8.58×** |
| `16,384` | `512` | `57.818 ms` → **`4.153 ms`** | **13.92×** | `115.741 ms` → **`8.468 ms`** | **13.67×** |
| `32,768` | `512` | `228.859 ms` → **`8.616 ms`** | **26.56×** | `455.927 ms` → **`17.189 ms`** | **26.52×** |
| **`65,536`** | **`512`** | `932.959 ms` → **`17.778 ms`** | **52.48×** | `1,821.494 ms` → **`35.309 ms`** | **51.59×** |

*(Forward-only MHA `D=64` reaches **`77.40×`** at `64K` [`260.55 → 3.37 ms`] and **`130.83×`** at `128K` [`1,052.51 → 8.05 ms`].)*

### 2. End-to-End Real BPE Long-Context Transformer Training (`FineWeb-Edu`, `D_head=128` GQA, `Muon`)

8-layer RoPE SwiGLU GQA Transformer (`d=512, H_q=4, H_kv=2, D_head=128`, `50,257` GPT-2 BPE vocab, `49.3M` params, including full 50K-vocab tied LM head + SwiGLU + Muon optimizer step):

| Context `N` (Tokens/Step) | Attention Topology | Step Time | Full Model Throughput | Val Loss | Val PPL |
|---|---|---:|---:|---:|---:|
| **`4,096`** (`B=4`, `400` steps) | `flash_dense` (FlashAttention-2) | `203.35 ms` | `80,569 tok/s` | `5.7646` | `318.81` |
| **`4,096`** (`B=4`, `400` steps) | `block_sub_same` (`bk = bq - s`, dense mask) | `421.50 ms` | `38,871 tok/s` | `5.5017` | `245.11` |
| **`4,096`** (`B=4`, `400` steps) | **`block_xor_cayley` (`axyndra-c-flash`, `<=256` keys)** | **`178.62 ms`** | **`91,725 tok/s` (+13.8%)** | **`5.4321`** | **`228.63`** |
| **`4,096`** (`B=4`, `400` steps) | `sliding_window` (`local=64`, `0` global reach)* | `176.71 ms` | `92,719 tok/s` | `5.3720` | `215.29` |
| **`16,384`** (`B=1`, `200` steps) | `flash_dense` (FlashAttention-2) | `289.51 ms` | `56,593 tok/s` | `6.3795` | `589.64` |
| **`16,384`** (`B=1`, `200` steps) | **`block_xor_cayley` (`axyndra-c-flash`, `<=512` keys)** | **`181.85 ms`** | **`90,098 tok/s` (+59.2%)** | **`6.0631`** | **`429.70`** |
| **`16,384`** (`B=1`, `200` steps) | `sliding_window` (`local=64`, `0` global reach)* | `177.50 ms` | `92,305 tok/s` | `5.8267` | `339.25` |

*\*Honest note on early-step local bias:* At only 200–400 steps from random initialization (`PPL ~ 215–430`), a model is still fitting local syntax, so attending to fewer keys (`64` vs `256` vs `4,096`) yields sharper early gradients (which is why `sliding_window` beats `flash_dense` by `100–250 PPL` here too). However, `sliding_window` has **zero receptive field** beyond 64 tokens/layer (512 tokens across 8 layers), whereas `block_xor_cayley` adds only **`+1.1%` to `+2.4%`** total step time over pure sliding window while providing **$O(\log N)$ global mixing across all 16,384 tokens** and beating both `block_sub_same` (`−16.5 PPL`) and `flash_dense` (`−90.2` / `−159.9 PPL`).

### 3. Converged Language Modeling Quality (`WikiText-2`, `N=1024`, `BLOCK=32`, `Muon`, 2 Seeds)

In converged training (`1,000` steps, 6L RoPE Transformer, identical `Muon` optimizer & batches):

| Topology | Mean Unique Keys / Query | Held-Out `WT2-test` BPB (2-Seed Mean) |
|---|---:|---:|
| `dense` (causal full) | `512.5` (`1.0×`) | `1.7670` |
| `block_sub_same` (`bk = bq - s`, identical shifts) | `129.5` (`4.0×` sparse) | `1.7599` |
| **`block_xor_cayley` (`bk = bq ^ s`, `0 MB` table)** | **`95.5` (`5.4×` sparse)** | **`1.7570` (#1)** |

---

## Honest Limitations & Recommended Architecture

We verified our negative results as carefully as our wins:

1. **Use a Hybrid Stack (~75–85% `axyndra-c-flash` + ~15–25% Global / MLA Layers):**
   Static oblivious sparse masks (including Cayley expanders, BigBird, Longformer, and sliding window) cannot perform exact 1-hop arbitrary needle-in-a-haystack associative recall (`MQAR` drops to `~4–6%` vs `100%` dense when *every* layer is static sparse). The right frontier architecture replaces blind sliding-window layers (`~75–85%` of layers) with `axyndra-c-flash` while retaining `~15–25%` global or compressed-latent (MLA) layers for content-addressed retrieval.
2. **Pretraining, Continual Pretraining, or Context Extension — Not Zero-Shot Frozen Drop-In:**
   Like sliding-window or dilated attention, swapping `axyndra-c-flash` cold onto a frozen dense checkpoint without adaptation will degrade quality. Train with it from scratch or during long-context extension (`32K → 128K → 1M`) / long-trace RLVR post-training.
3. **Attention vs. MLP Crossover at 70B+ Scale:**
   Because attention scales as $O(N^2 d)$ and dense FFN scales as $O(N d^2)$, end-to-end speedup is largest at long context (`16K–1M` tokens), on sparse MoE architectures (smaller active FFN), and in cluster-scale Context Parallelism (where `bk = bq ^ s` also turns $O(P)$ Ring Attention peer passes into $O(\log P)$ symmetric XOR peer swaps).

---

## Verification & Reproducibility

```bash
# 1. Exact FWHT spectral-gap proof (m=6..16) + 6-config autograd parity suite
#    (MHA D=64/128, GQA D=128, non-32 N=1000 BF16 & N=1037 FP16, autocast + max_xor_blocks=0)
python tests/test_parity.py

# 2. Full kernel Fwd+Bwd benchmark + FineWeb-Edu GPT-2 BPE GQA E2E training benchmark
python benchmarks/bench_e2e_bpe.py
```

---

## Acknowledgments & License

- The deterministic rank-1 binary outer-product Cayley expander generator and exact Walsh-Hadamard spectral-gap formulation (`gap >= 0.50`) were inspired by the Lean 4 formalizations in [`constantterm/gln`](https://github.com/constantterm/gln) (`CayleyExpander.lean`, `RoutingNetwork.lean`, `WalshHadamard.lean`).
- Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
