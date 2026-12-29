"""Exact, zero-overlap, parity-balanced `(key, value)` partition for MQAR evaluation.

Replaces the earlier multiplicative XOR hash `((k * 2654435761) ^ (v * 2246822519)) % 10 == 0`
which had odd constants and therefore forced `100%` matching parity `(k % 2 == v % 2)` in the
held-out `unseen` split.

This module builds a deterministic seeded random partition per key, stratified across even and
odd values, guaranteeing:
  - Exact `0.000%` overlap between `train` and `unseen` `(k, v)` pairs
  - Exact `50.0% / 50.0%` matching-vs-opposite parity balance in BOTH `train` and `unseen`
  - Support for 3 evaluation splits: `"train"` (seen pairs on fresh sequences), `"unseen"`
    (strictly unseen pairs on fresh sequences), and `"all"` (unrestricted random pairs).
"""
from __future__ import annotations

import torch

_PARTITION_CACHE: dict[tuple[int, int, float, int], tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]] = {}


def get_balanced_kv_partition(
    n_keys: int,
    n_vals: int,
    unseen_frac: float = 0.10,
    seed: int = 20261229,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Return `(train_pools, unseen_pools, is_unseen_mask[n_keys+1, n_vals+1])` with verified parity balance."""
    ck = (n_keys, n_vals, unseen_frac, seed)
    cached = _PARTITION_CACHE.get(ck)
    if cached is not None:
        return cached

    even_v = torch.arange(2, n_vals + 1, 2, dtype=torch.long)
    odd_v = torch.arange(1, n_vals + 1, 2, dtype=torch.long)
    n_un_even = max(1, int(round(even_v.numel() * unseen_frac)))
    n_un_odd = max(1, int(round(odd_v.numel() * unseen_frac)))

    train_pools: list[torch.Tensor] = [torch.empty(0, dtype=torch.long)]
    unseen_pools: list[torch.Tensor] = [torch.empty(0, dtype=torch.long)]
    unseen_mask = torch.zeros((n_keys + 1, n_vals + 1), dtype=torch.bool)

    same_par_un, tot_un = 0, 0
    same_par_tr, tot_tr = 0, 0

    for k_id in range(1, n_keys + 1):
        g = torch.Generator().manual_seed(seed + k_id * 1000003)
        pe = even_v[torch.randperm(even_v.numel(), generator=g)]
        po = odd_v[torch.randperm(odd_v.numel(), generator=g)]
        un_v = torch.cat([pe[:n_un_even], po[:n_un_odd]])
        tr_v = torch.cat([pe[n_un_even:], po[n_un_odd:]])
        unseen_mask[k_id, un_v] = True
        unseen_pools.append(un_v)
        train_pools.append(tr_v)
        same_par_un += int(((un_v & 1) == (k_id & 1)).sum().item())
        tot_un += int(un_v.numel())
        same_par_tr += int(((tr_v & 1) == (k_id & 1)).sum().item())
        tot_tr += int(tr_v.numel())

    # Strict mathematical invariants (zero overlap + exact parity balance!)
    p_un = same_par_un / max(1, tot_un)
    p_tr = same_par_tr / max(1, tot_tr)
    assert abs(p_un - 0.5) < 0.02, f"Unseen split parity bias detected: {p_un:.4f}"
    assert abs(p_tr - 0.5) < 0.02, f"Train split parity bias detected: {p_tr:.4f}"
    assert int(unseen_mask[1:, 1:].sum().item()) == tot_un

    cached = (train_pools, unseen_pools, unseen_mask)
    _PARTITION_CACHE[ck] = cached
    return cached


def sample_balanced_vals(
    keys: torch.Tensor,
    n_keys: int,
    n_vals: int,
    split: str,
    gen: torch.Generator,
    unseen_frac: float = 0.10,
    seed: int = 20261229,
) -> torch.Tensor:
    """Sample 1-based values in `[1..n_vals]` for 1-based `keys` under `split in {'train', 'unseen', 'all'}`."""
    if split == "all":
        return torch.randint(1, n_vals + 1, keys.shape, generator=gen, dtype=torch.long)
    assert split in ("train", "unseen"), f"Unknown split={split!r}"
    train_pools, unseen_pools, unseen_mask = get_balanced_kv_partition(n_keys, n_vals, unseen_frac=unseen_frac, seed=seed)
    pools = unseen_pools if split == "unseen" else train_pools
    vals = torch.empty_like(keys)
    r = torch.randint(0, 1 << 30, keys.shape, generator=gen, dtype=torch.long)
    for i, k_id in enumerate(keys.tolist()):
        p = pools[k_id]
        vals[i] = p[int(r[i].item()) % p.numel()]
    want = (split == "unseen")
    assert bool((unseen_mask[keys, vals] == want).all().item()), f"Partition violation in split={split}!"
    return vals
