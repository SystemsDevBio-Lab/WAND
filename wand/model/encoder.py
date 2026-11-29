"""WAND multi-scale axial niche encoder with Correlation and Contrast context genes."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import CONTEXT_ROLE_CONTRAST, CONTEXT_ROLE_CORRELATION
from .axial import RoleContextScaleAxialBlock, compact_positions, gather_role_tokens


class WANDModel(nn.Module):
    """Encode Correlation and Contrast context genes with per-role axial refinement."""

    def __init__(
        self,
        *,
        feature_dim: int = 7,
        num_scales: int = 5,
        gene_embedding_size: int = 8192,
        hidden_dim: int = 128,
        gene_dim: int = 64,
        num_heads: int = 4,
        transformer_layers: int = 4,
        dropout: float = 0.1,
        n_classes: int = 4,
        axial_hidden_dim: int = 64,
        axial_heads: int = 4,
        role_capacity: int = 32,
        axial_attention_dropout: float = 0.0,
        axial_ffn_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_scales = int(num_scales)
        self.role_capacity = int(role_capacity)

        self.gene_embedding = nn.Embedding(int(gene_embedding_size), int(gene_dim))
        self.gene_proj = nn.Linear(int(gene_dim), int(hidden_dim))
        self.feature_proj = nn.Sequential(
            nn.Linear(int(feature_dim), int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
        )
        self.scale_embedding = nn.Embedding(int(num_scales), int(hidden_dim))
        self.role_context_scale_axial = RoleContextScaleAxialBlock(
            hidden_dim=int(hidden_dim),
            axial_hidden_dim=int(axial_hidden_dim),
            num_heads=int(axial_heads),
            role_capacity=int(role_capacity),
            attention_dropout=float(axial_attention_dropout),
            ffn_dropout=float(axial_ffn_dropout),
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=int(hidden_dim),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.role_fuse = nn.Sequential(
            nn.Linear(int(hidden_dim) * 2 + 2, int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=int(hidden_dim),
            nhead=int(num_heads),
            dim_feedforward=int(hidden_dim) * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.scale_mixer = nn.TransformerEncoder(
            enc_layer,
            num_layers=int(transformer_layers),
            enable_nested_tensor=False,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, int(hidden_dim)))
        self.class_head = nn.Linear(int(hidden_dim), int(n_classes))
        self.exist_head = nn.Linear(int(hidden_dim), 1)
        self.hard_head = nn.Linear(int(hidden_dim), 1)
        self.uncertainty_head = nn.Linear(int(hidden_dim), 1)
        self.local_head = nn.Linear(int(hidden_dim), 1)
        self.meso_head = nn.Linear(int(hidden_dim), 1)

    def _attend_role_branch(
        self,
        *,
        query: torch.Tensor,
        tokens: torch.Tensor,
        branch_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, n_scales, _, hidden_dim = tokens.shape
        positions, selected_mask = compact_positions(branch_valid, self.role_capacity)
        compact_kv = gather_role_tokens(tokens, positions).reshape(
            batch_size * n_scales, positions.shape[1], hidden_dim
        )
        has_branch = branch_valid.any(dim=1)
        safe_valid = selected_mask.clone()
        if bool((~has_branch).any()):
            safe_valid[~has_branch, 0] = True
        key_padding = (~safe_valid).repeat_interleave(n_scales, dim=0)
        branch_out, _ = self.cross_attention(
            query,
            compact_kv,
            compact_kv,
            key_padding_mask=key_padding,
            need_weights=False,
        )
        branch_out = branch_out.reshape(batch_size, n_scales, hidden_dim)
        branch_out = branch_out * has_branch.to(branch_out.dtype).view(batch_size, 1, 1)
        return branch_out, has_branch

    def forward(
        self,
        context_features: torch.Tensor,
        context_gene_ids: torch.Tensor,
        target_gene_id: torch.Tensor,
        context_mask: torch.Tensor,
        context_role_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode Correlation/Contrast context tokens into class logits and niche support scores."""
        # Features: (B, S, K, F); gene IDs, roles, and masks: (B, K).
        batch_size, n_scales, _, _ = context_features.shape
        valid = context_mask.bool()
        role_ids = context_role_ids.to(device=valid.device, dtype=torch.long)

        scale_ids = torch.arange(n_scales, device=context_features.device)
        scale_tok = self.scale_embedding(scale_ids).view(1, n_scales, 1, -1)
        gene_tok = self.gene_proj(self.gene_embedding(context_gene_ids))
        # Projected context tokens: (B, S, K, H).
        tokens = self.feature_proj(context_features) + gene_tok[:, None, :, :] + scale_tok
        tokens = self.role_context_scale_axial(tokens, valid, role_ids)

        target = self.gene_proj(self.gene_embedding(target_gene_id))
        target = target[:, None, :].expand(-1, n_scales, -1)
        target = target + self.scale_embedding(scale_ids).view(1, n_scales, -1)
        # One target query per spot and scale: (B*S, 1, H).
        query = target.reshape(batch_size * n_scales, 1, -1)

        correlation_out, has_correlation = self._attend_role_branch(
            query=query,
            tokens=tokens,
            branch_valid=valid & role_ids.eq(CONTEXT_ROLE_CORRELATION),
        )
        contrast_out, has_contrast = self._attend_role_branch(
            query=query,
            tokens=tokens,
            branch_valid=valid & role_ids.eq(CONTEXT_ROLE_CONTRAST),
        )
        correlation_avail = has_correlation.to(context_features.dtype).view(batch_size, 1, 1).expand(-1, n_scales, -1)
        contrast_avail = has_contrast.to(context_features.dtype).view(batch_size, 1, 1).expand(-1, n_scales, -1)

        scale_out = self.role_fuse(
            torch.cat([correlation_out, contrast_out, correlation_avail, contrast_avail], dim=-1)
        )
        cls = self.cls_token.expand(batch_size, -1, -1)
        # Mixed sequence: (B, 1+S, H), with CLS before the five scale tokens.
        mixed = self.scale_mixer(torch.cat([cls, scale_out], dim=1))
        pooled = mixed[:, 0]

        head_dtype = self.class_head.weight.dtype
        with torch.amp.autocast(device_type=pooled.device.type, enabled=False):
            pooled_head = pooled.to(dtype=head_dtype)
            local_head_in = mixed[:, 1].to(dtype=head_dtype)
            meso_head_in = mixed[:, 3].to(dtype=head_dtype)
            return {
                "class_logits": self.class_head(pooled_head).float(),
                "C_exist": torch.sigmoid(self.exist_head(pooled_head).squeeze(-1).float()),
                "P_hard_negative": torch.sigmoid(self.hard_head(pooled_head).squeeze(-1).float()),
                "uncertainty": torch.sigmoid(self.uncertainty_head(pooled_head).squeeze(-1).float()),
                "C_local": torch.sigmoid(self.local_head(local_head_in).squeeze(-1).float()),
                "C_meso": torch.sigmoid(self.meso_head(meso_head_in).squeeze(-1).float()),
            }
