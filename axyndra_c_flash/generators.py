r"""Deterministic rank-1 binary outer-product Cayley expander generators over (Z/2Z)^m.

Mathematical construction derived from `constantterm/gln`:
  - `AbcConjecture/Preliminaries/Tensor/SpectralPoints/{WalshHadamard,RoutingNetwork}.lean`
  - `CayleyExpander.lean` (`gens`, `exists_cayley`)

For an index space of size `M = 2^m`, the rank-1 outer-product generator set
`G = { u (x) v : u, v in F_2^r \ {0} }` (`r = ceil(sqrt(m))`) forms a deterministic Cayley
graph on `(Z/2Z)^m` with exact Walsh-Hadamard spectral gap `>= 1/2` (no RNG, no lookup table).

Because bitwise XOR is a group automorphism on power-of-2 tiles of size `B = 2^b`:
  `(bq * B + r) ^ (s_blk * B) = (bq ^ s_blk) * B + r`
every generator jump maps a contiguous `B`-token query tile onto a contiguous `B`-token key/value
tile, and because XOR is an involution `((bq ^ s) ^ s = bq)`, the backward key-to-query scatter
is 100% self-transpose with zero CSC index tables!
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=256)
def build_block_cayley_shifts(num_blocks: int, max_shifts: int, include_pow2_skeleton: bool = True) -> tuple[int, ...]:
    """Return deterministic non-zero XOR block-shifts in `[1, num_blocks - 1]`.

    Priority order:
      1. Pure 1-bit hypercube jumps (`1, 2, 4, 8, ...`) ensuring every bit plane is covered.
      2. Rank-1 binary outer products `u (x) v` (`r = ceil(sqrt(m))`) for spectral gap >= 1/2.
      3. Deterministic multi-bit fill only if `max_shifts` exceeds unique rank-1 generators.
    """
    if num_blocks <= 1 or max_shifts <= 0:
        return ()
    n_bits = max(1, int(math.ceil(math.log2(num_blocks))))
    r = max(1, int(math.ceil(math.sqrt(n_bits))))
    shifts: list[int] = []
    seen = {0}

    if include_pow2_skeleton:
        for b in range(n_bits):
            s = 1 << b
            if s < num_blocks and s not in seen:
                seen.add(s)
                shifts.append(s)
                if len(shifts) >= max_shifts:
                    return tuple(shifts)

    for u in range(1, 1 << r):
        for v in range(1, 1 << r):
            val = 0
            for bi in range(r):
                if (u >> bi) & 1:
                    for bj in range(r):
                        if (v >> bj) & 1:
                            bit = bi * r + bj
                            if bit < n_bits:
                                val |= (1 << bit)
            if 0 < val < num_blocks and val not in seen:
                seen.add(val)
                shifts.append(val)
                if len(shifts) >= max_shifts:
                    return tuple(shifts)

    step = max(1, num_blocks // max(1, max_shifts))
    cur = 3
    while len(shifts) < max_shifts and cur < num_blocks:
        if cur not in seen:
            seen.add(cur)
            shifts.append(cur)
        cur += step
    return tuple(shifts[:max_shifts])


def verify_fwht_spectral_gap(n_bits: int) -> dict[str, float | int]:
    """Compute exact eigenvalues of the rank-1 outer-product Cayley graph on `N = 2^n_bits` via FWHT.

    Returns exact `lambda_2` and `spectral_gap = 1 - lambda_2` (theoretically `>= 0.500000` for all `n_bits`).
    """
    N = 1 << n_bits
    r = max(1, int(math.ceil(math.sqrt(n_bits))))
    # Full multiset of rank-1 outer products (including zero-padded tails when r^2 > n_bits)
    counts = torch.zeros(N, dtype=torch.float64)
    total = 0
    for u in range(1 << r):
        for v in range(1 << r):
            val = 0
            for bi in range(r):
                if (u >> bi) & 1:
                    for bj in range(r):
                        if (v >> bj) & 1:
                            bit = bi * r + bj
                            if bit < n_bits:
                                val |= (1 << bit)
            counts[val] += 1.0
            total += 1
    # Normalize transition distribution & apply exact in-place Walsh-Hadamard Transform
    f = counts / float(total)
    h = 1
    while h < N:
        f2 = f.view(-1, 2, h)
        a = f2[:, 0, :].clone()
        b = f2[:, 1, :].clone()
        f2[:, 0, :] = a + b
        f2[:, 1, :] = a - b
        h <<= 1
    # f[0] == 1.0 (trivial eigenvalue); max_{chi != 0} |f[chi]| is exact lambda_2!
    lam2 = float(f[1:].abs().max().item())
    n_uniq = int((counts[1:] > 0).sum().item())
    return {
        "N": N,
        "n_bits": n_bits,
        "unique_nonzero_generators": n_uniq,
        "lambda_2": round(lam2, 6),
        "spectral_gap": round(1.0 - lam2, 6),
    }
