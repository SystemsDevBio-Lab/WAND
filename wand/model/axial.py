"""Axial self-attention over niche scales and Correlation/Contrast context genes."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import CONTEXT_ROLE_CONTRAST, CONTEXT_ROLE_CORRELATION

_SEQUENCE_CHUNK_SIZE = 32768


def compact_positions(
    valid_mask: torch.Tensor,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack True positions in each row to the left up to `capacity`."""
    batch_size, source_width = valid_mask.shape
    width = min(int(capacity), int(source_width))
    source_positions = torch.arange(
        source_width, device=valid_mask.device, dtype=torch.long
    ).view(1, source_width)
    candidates = torch.where(
        valid_mask,
        source_positions.expand(batch_size, -1),
        torch.full_like(source_positions, source_width).expand(batch_size, -1),
    )
    selected = torch.sort(candidates, dim=1).values[:, :width]
    selected_mask = selected.lt(source_width)
    return selected.clamp_max(source_width - 1), selected_mask


def compact_role_positions(
    context_mask: torch.Tensor,
    context_role_ids: torch.Tensor,
    *,
    role_id: int,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack valid token positions belonging to `role_id` up to `capacity`."""
    valid = context_mask.bool() & context_role_ids.eq(int(role_id))
    return compact_positions(valid, capacity)


def gather_role_tokens(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    selected_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather (B, S, W, D) tokens along the context-gene dimension using `positions`."""
    index = positions[:, None, :, None].expand(
        -1, int(tokens.shape[1]), -1, int(tokens.shape[3])
    )
    compact = tokens.gather(2, index)
    if selected_mask is not None:
        compact = compact.masked_fill(~selected_mask[:, None, :, None], 0.0)
    return compact


class PreNormAxisBlock(nn.Module):
    """Pre-norm multi-head self-attention + GELU FFN block along one tensor axis."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        attention_dropout: float,
        ffn_dropout: float,
    ) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(int(hidden_dim))
        self.attention = nn.MultiheadAttention(
            embed_dim=int(hidden_dim),
            num_heads=int(num_heads),
            dropout=float(attention_dropout),
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(int(hidden_dim))
        self.ffn = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim) * 4),
            nn.GELU(),
            nn.Dropout(float(ffn_dropout)),
            nn.Linear(int(hidden_dim) * 4, int(hidden_dim)),
            nn.Dropout(float(ffn_dropout)),
        )

    def _forward_chunk(
        self,
        value: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.norm_attention(value)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        value = value + attended
        return value + self.ffn(self.norm_ffn(value))

    def forward(
        self,
        value: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply attention and feed-forward refinement in bounded sequence batches."""
        total = int(value.shape[0])
        if total <= _SEQUENCE_CHUNK_SIZE:
            return self._forward_chunk(value, key_padding_mask=key_padding_mask)
        outputs = [
            self._forward_chunk(
                value[start : start + _SEQUENCE_CHUNK_SIZE],
                key_padding_mask=(
                    key_padding_mask[start : start + _SEQUENCE_CHUNK_SIZE]
                    if key_padding_mask is not None
                    else None
                ),
            )
            for start in range(0, total, _SEQUENCE_CHUNK_SIZE)
        ]
        return torch.cat(outputs, dim=0)


class RoleContextScaleAxialBlock(nn.Module):
    """Refine niche scales and context genes separately for Correlation and Contrast."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        axial_hidden_dim: int = 64,
        num_heads: int = 4,
        role_capacity: int = 32,
        attention_dropout: float = 0.0,
        ffn_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.role_capacity = int(role_capacity)
        self.input_norm = nn.LayerNorm(int(hidden_dim))
        self.down_projection = nn.Linear(int(hidden_dim), int(axial_hidden_dim))
        self.context_scale_axis = PreNormAxisBlock(
            hidden_dim=int(axial_hidden_dim),
            num_heads=int(num_heads),
            attention_dropout=float(attention_dropout),
            ffn_dropout=float(ffn_dropout),
        )
        self.gene_axis = PreNormAxisBlock(
            hidden_dim=int(axial_hidden_dim),
            num_heads=int(num_heads),
            attention_dropout=float(attention_dropout),
            ffn_dropout=float(ffn_dropout),
        )
        self.up_projection = nn.Linear(
            int(axial_hidden_dim), int(hidden_dim), bias=False
        )
        self.context_scale_gate = nn.Parameter(torch.zeros(()))
        self.gene_gate = nn.Parameter(torch.zeros(()))

    def _role_delta(
        self,
        compact_tokens: torch.Tensor,
        selected_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_scales, role_width, _ = compact_tokens.shape
        base = self.down_projection(self.input_norm(compact_tokens))

        scale_input = base.permute(0, 2, 1, 3).reshape(
            batch_size * role_width, n_scales, -1
        )
        scale_output = (
            self.context_scale_axis(scale_input)
            .reshape(batch_size, role_width, n_scales, -1)
            .permute(0, 2, 1, 3)
        )
        after_scale = base + self.context_scale_gate * (scale_output - base)

        gene_input = after_scale.reshape(batch_size * n_scales, role_width, -1)
        gene_padding = (
            (~selected_mask)
            .unsqueeze(1)
            .expand(-1, n_scales, -1)
            .reshape(batch_size * n_scales, role_width)
        )
        empty = gene_padding.all(dim=1)
        safe_padding = gene_padding.clone()
        if bool(empty.any()):
            safe_padding[empty, 0] = False
        gene_output = self.gene_axis(
            gene_input, key_padding_mask=safe_padding
        ).reshape(batch_size, n_scales, role_width, -1)
        enriched = after_scale + self.gene_gate * (gene_output - after_scale)

        delta = self.up_projection(enriched - base)
        return delta.masked_fill(~selected_mask[:, None, :, None], 0.0)

    def forward(
        self,
        tokens: torch.Tensor,
        context_mask: torch.Tensor,
        context_role_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Refine scale and gene axes separately within each valid context role."""
        result = tokens
        for role_id in (CONTEXT_ROLE_CORRELATION, CONTEXT_ROLE_CONTRAST):
            positions, selected_mask = compact_role_positions(
                context_mask,
                context_role_ids,
                role_id=role_id,
                capacity=self.role_capacity,
            )
            compact = gather_role_tokens(tokens, positions, selected_mask)
            compact_delta = self._role_delta(compact, selected_mask).to(
                dtype=tokens.dtype
            )
            scatter_index = positions[:, None, :, None].expand_as(compact_delta)
            full_delta = torch.zeros_like(tokens)
            full_delta.scatter_add_(2, scatter_index, compact_delta)
            result = result + full_delta
        return result
