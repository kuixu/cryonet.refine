import os
from typing import Optional

import torch
from torch import Tensor, nn

from CryoNetRefine.data import const
from CryoNetRefine.model.layers.attention import AttentionPairBias
from CryoNetRefine.model.layers.dropout import get_dropout_mask
from CryoNetRefine.model.layers.transition import (
    Transition,
    add_pair_transition_residual,
    transition_row_chunk_size,
)
from CryoNetRefine.model.layers.triangular_attention.attention import (
    TriangleAttentionEndingNode,
    TriangleAttentionStartingNode,
)
from CryoNetRefine.model.layers.triangular_mult import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)


def _triangle_attention_chunk_size(z: Tensor, training: bool) -> Optional[int]:
    """Return the eval-time triangle-attention chunk size.

    Large full-complex crops can sit very close to an 80 GB GPU's memory limit.
    A smaller chunk performs the same attention calculation in more pieces and
    lowers peak memory without changing the model's crop size.
    """
    if training:
        return None

    configured = os.environ.get("CRYONET_REFINE_TRI_ATTN_CHUNK_SIZE", "").strip()
    if configured:
        try:
            chunk_size = int(configured)
        except ValueError as exc:
            raise ValueError(
                "CRYONET_REFINE_TRI_ATTN_CHUNK_SIZE must be a positive integer"
            ) from exc
        if chunk_size <= 0:
            raise ValueError(
                "CRYONET_REFINE_TRI_ATTN_CHUNK_SIZE must be a positive integer"
            )
        return chunk_size

    if z.shape[1] > const.chunk_size_threshold:
        return 128
    return 512


def _transition_chunk_size(training: bool) -> Optional[int]:
    return transition_row_chunk_size(training)


def _add_pair_transition(
    z: Tensor,
    transition: Transition,
    training: bool,
) -> Tensor:
    return add_pair_transition_residual(z, transition, training)


def _triangle_multiplication_chunk_size(training: bool) -> Optional[int]:
    """Return an optional eval-time triangle-multiplication row chunk size."""
    if training:
        return None

    configured = os.environ.get("CRYONET_REFINE_TRI_MUL_CHUNK_SIZE", "").strip()
    if not configured:
        return None
    try:
        chunk_size = int(configured)
    except ValueError as exc:
        raise ValueError(
            "CRYONET_REFINE_TRI_MUL_CHUNK_SIZE must be a positive integer"
        ) from exc
    if chunk_size <= 0:
        raise ValueError(
            "CRYONET_REFINE_TRI_MUL_CHUNK_SIZE must be a positive integer"
        )
    return chunk_size

def log_cuda_mem(tag: str):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        cur = torch.cuda.memory_allocated() / 1024**2
        res = torch.cuda.memory_reserved() / 1024**2
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"[MEM][Protenix] {tag} | alloc={cur:.1f}MB reserved={res:.1f}MB peak={peak:.1f}MB")
    else:
        print(f"[MEM][Protenix] {tag} | CUDA not available")

class PairformerLayer(nn.Module):
    """Pairformer module."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_heads: int = 16,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,

    ) -> None:
        super().__init__()

        self.token_z = token_z
        self.dropout = dropout
        self.num_heads = num_heads
        self.post_layer_norm = post_layer_norm

        self.pre_norm_s = nn.LayerNorm(token_s)
        self.attention = AttentionPairBias(token_s, token_z, num_heads)

        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)

        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )

        self.transition_s = Transition(token_s, token_s * 4)
        self.transition_z = Transition(token_z, token_z * 4)

        self.s_post_norm = (
            nn.LayerNorm(token_s) if self.post_layer_norm else nn.Identity()
        )

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: Optional[int] = None,
        use_kernels: bool = False,
        use_cuequiv_mul: bool = False,
        use_cuequiv_attn: bool = False,
    ) -> tuple[Tensor, Tensor]:
        # Compute pairwise stack
        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_out(
            z,
            mask=pair_mask,
            use_kernels=use_cuequiv_mul or use_kernels,
            chunk_size=_triangle_multiplication_chunk_size(self.training),
        )

        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_in(
            z,
            mask=pair_mask,
            use_kernels=use_cuequiv_mul or use_kernels,
            chunk_size=_triangle_multiplication_chunk_size(self.training),
        )

        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_att_start(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
        )

        dropout = get_dropout_mask(self.dropout, z, self.training, columnwise=True)
        z = z + dropout * self.tri_att_end(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
        )

        z = _add_pair_transition(z, self.transition_z, self.training)

        # Compute sequence stack
        with torch.autocast("cuda", enabled=False):
            s_normed = self.pre_norm_s(s.float())
            s = s.float() + self.attention(
                s=s_normed, z=z.float(), mask=mask.float(), k_in=s_normed
            )
            s = s + self.transition_s(s)
            s = self.s_post_norm(s)
        return s, z


class PairformerModule(nn.Module):
    """Pairformer module."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_blocks: int,
        num_heads: int = 16,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,

        **kwargs,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.num_heads = num_heads
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers = nn.ModuleList()
        for _ in range(num_blocks):
            self.layers.append(
                PairformerLayer(
                    token_s,
                    token_z,
                    num_heads,
                    dropout,
                    pairwise_head_width,
                    pairwise_num_heads,
                    post_layer_norm,

                ),
            )

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        use_kernels: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Perform the forward pass.

        Parameters
        ----------
        s : Tensor
            The sequence stack.
        z : Tensor
            The pairwise stack.
        mask : Tensor
            The mask.
        pair_mask : Tensor
            The pairwise mask.
        use_kernels : bool
            Whether to use kernels.

        """
        chunk_size_tri_attn = _triangle_attention_chunk_size(z, self.training)

        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                s, z = torch.utils.checkpoint.checkpoint(
                    layer,
                    s,
                    z,
                    mask,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels,
                    use_reentrant=False,
                )
            else:
                s, z = layer(s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels)
        return s, z


class PairformerNoSeqLayer(nn.Module):
    """Pairformer module without sequence track."""

    def __init__(
        self,
        token_z: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm

        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)

        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )

        self.transition_z = Transition(token_z, token_z * 4)

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: Optional[int] = None,
        use_kernels: bool = False,
        use_cuequiv_mul: bool = False,
        use_cuequiv_attn: bool = False,
    ) -> Tensor:
    
        
        # Record initial memory usage
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        else: print(f"[MEM][Protenix] CUDA not available")
        # tri_mul_out
        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_out(
            z,
            mask=pair_mask,
            use_kernels=use_cuequiv_mul or use_kernels,
            chunk_size=_triangle_multiplication_chunk_size(self.training),
        )

        # tri_mul_in
        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_in(
            z,
            mask=pair_mask,
            use_kernels=use_cuequiv_mul or use_kernels,
            chunk_size=_triangle_multiplication_chunk_size(self.training),
        )

        # tri_att_start
        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_att_start(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
        )

        # tri_att_end
        dropout = get_dropout_mask(self.dropout, z, self.training, columnwise=True)
        z = z + dropout * self.tri_att_end(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
        )

        # transition
        z = _add_pair_transition(z, self.transition_z, self.training)
        return z


class PairformerNoSeqModule(nn.Module):
    """Pairformer module without sequence track."""

    def __init__(
        self,
        token_z: int,
        num_blocks: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers = nn.ModuleList()
        for i in range(num_blocks):
            self.layers.append(
                PairformerNoSeqLayer(
                    token_z,
                    dropout,
                    pairwise_head_width,
                    pairwise_num_heads,
                    post_layer_norm,
                ),
            )

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor,
        use_kernels: bool = False,
    ) -> Tensor:
        chunk_size_tri_attn = _triangle_attention_chunk_size(z, self.training)
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                z = torch.utils.checkpoint.checkpoint(
                    layer,
                    z,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels,
                    use_reentrant=False,
                )
            else:
                z = layer(
                    z,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels,
                )
        return z
