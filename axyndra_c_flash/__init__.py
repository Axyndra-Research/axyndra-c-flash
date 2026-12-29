"""Axyndra Block-XOR-Cayley FlashAttention — zero-table, self-transpose Tensor-Core sparse attention."""
from .generators import (
    audit_deployed_shift_graph,
    build_block_cayley_shifts,
    build_head_layer_covering_shifts,
    build_layer_complementary_shifts,
    deployed_xor_spectral_gap,
    verify_fwht_spectral_gap,
)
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
    "build_layer_complementary_shifts",
    "build_head_layer_covering_shifts",
    "deployed_xor_spectral_gap",
    "audit_deployed_shift_graph",
    "verify_fwht_spectral_gap",
    "BlockXORCayleyFlashAttn",
    "BlockXORCayleyAttention",
]
__version__ = "0.2.0-dev"
