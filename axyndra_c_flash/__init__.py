"""Axyndra Block-XOR-Cayley FlashAttention — zero-table, self-transpose Tensor-Core sparse attention."""
from .generators import build_block_cayley_shifts, verify_fwht_spectral_gap
from .kernel import (
    BlockXORCayleyAttention,
    BlockXORCayleyFlashAttn,
    block_xor_cayley_attention,
    reference_block_xor_cayley_attention,
)

__all__ = [
    "block_xor_cayley_attention",
    "reference_block_xor_cayley_attention",
    "build_block_cayley_shifts",
    "verify_fwht_spectral_gap",
    "BlockXORCayleyFlashAttn",
    "BlockXORCayleyAttention",
]
__version__ = "0.1.0"
