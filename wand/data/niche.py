"""Five-scale per-slide niche cache, builder, and spot-batch sampler."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse

from ..config import ContextConfig
from ..constants import CONTEXT_ROLE_PADDING, SCALE_NAMES
from .geometry import (
    log_cpm_columns,
    precompute_ring_moments,
    ring_indices,
    spot_library_size,
)
from .identity import GeneIdentityStore, canonical_symbol, strip_species_prefix
from .io import validate_coordinates


def _resolve_gene_key(gene: str, mapping: Mapping[str, int], *, strip_prefix: bool) -> int | None:
    key = canonical_symbol(gene)
    index = mapping.get(key)
    if index is None and (strip_prefix or strip_species_prefix(key) == key):
        index = mapping.get(strip_species_prefix(key))
    return index


@dataclass
class SlideNicheCache:
    """Store niche ring moments and sample padded Correlation/Contrast context inputs."""

    gene_to_index: dict[str, int]
    gene_identity_store: GeneIdentityStore
    context_gene_canonical: np.ndarray
    context_gene_index: np.ndarray
    context_scale_mean: np.ndarray
    context_scale_detect: np.ndarray
    context_scale_std: np.ndarray
    context_gene_count: int

    def _target_context(
        self,
        target_gene: str,
        context_genes: Sequence[str],
        context_roles: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        if len(context_genes) != len(context_roles):
            raise ValueError("context_genes and context_roles must have equal length.")
        target_key = canonical_symbol(target_gene)
        strip_prefix = self.gene_identity_store.strip_prefix
        target_idx = _resolve_gene_key(target_key, self.gene_to_index, strip_prefix=strip_prefix)
        canonical_genes = self.context_gene_canonical.tolist()
        stripped_counts = Counter(strip_species_prefix(gene) for gene in set(canonical_genes))
        positions = [
            pos for pos in range(len(canonical_genes))
            if int(self.context_gene_index[pos]) != target_idx
        ]
        position_by_gene: dict[str, int] = {}
        for pos in positions:
            position_by_gene.setdefault(canonical_genes[pos], pos)
        for pos in positions:
            stripped = strip_species_prefix(canonical_genes[pos])
            if strip_prefix or stripped_counts[stripped] == 1:
                position_by_gene.setdefault(stripped, pos)
        selected_positions: list[int] = []
        selected_keys: list[str] = []
        selected_roles: list[int] = []
        seen_positions: set[int] = set()
        for gene, role_id in zip(context_genes, context_roles):
            position = _resolve_gene_key(gene, position_by_gene, strip_prefix=strip_prefix)
            if position is not None and position not in seen_positions:
                selected_positions.append(position)
                selected_keys.append(str(self.context_gene_canonical[position]))
                selected_roles.append(int(role_id))
                seen_positions.add(position)

        keep_pos = np.asarray(selected_positions[: self.context_gene_count], dtype=np.int64)
        selected_keys = selected_keys[: self.context_gene_count]
        selected_roles = selected_roles[: self.context_gene_count]

        context_mask = np.zeros((self.context_gene_count,), dtype=bool)
        context_gene_ids = np.zeros((self.context_gene_count,), dtype=np.int64)
        context_role_ids = np.full(
            (self.context_gene_count,), CONTEXT_ROLE_PADDING, dtype=np.int64
        )
        if keep_pos.size:
            context_mask[: keep_pos.size] = True
            context_gene_ids[: keep_pos.size] = np.asarray(
                [self.gene_identity_store.encode(gene) for gene in selected_keys],
                dtype=np.int64,
            )
            context_role_ids[: keep_pos.size] = np.asarray(selected_roles, dtype=np.int64)

        target_gene_id = self.gene_identity_store.encode(target_key)
        target_equivalent = (context_gene_ids == target_gene_id) & (target_gene_id > 0)
        context_mask[target_equivalent] = False
        context_gene_ids[target_equivalent] = 0
        context_role_ids[target_equivalent] = CONTEXT_ROLE_PADDING
        return keep_pos, context_gene_ids, context_role_ids, context_mask, target_gene_id

    def batch_sample(
        self,
        spot_indices: Sequence[int] | np.ndarray,
        target_gene: str,
        *,
        context_genes: Sequence[str],
        context_roles: Sequence[int],
    ) -> dict[str, np.ndarray]:
        """Sample model inputs for a batch of spots and one target gene."""
        indices = np.asarray(spot_indices, dtype=np.int64)
        keep_pos, gene_ids, role_ids, mask, target_gene_id = self._target_context(
            target_gene, context_genes, context_roles
        )
        batch_size = int(indices.size)
        width = self.context_gene_count
        return {
            "context_features": self._context_features(indices, keep_pos, mask),
            "context_gene_ids": np.broadcast_to(gene_ids, (batch_size, width)).copy(),
            "context_role_ids": np.broadcast_to(role_ids, (batch_size, width)).copy(),
            "context_mask": np.broadcast_to(mask, (batch_size, width)).copy(),
            "target_gene_id": np.full((batch_size,), target_gene_id, dtype=np.int64),
        }

    def sample(
        self,
        spot_index: int,
        target_gene: str,
        *,
        context_genes: Sequence[str],
        context_roles: Sequence[int],
    ) -> dict[str, np.ndarray | int]:
        """Sample model inputs for one spot and target gene."""
        keep_pos, gene_ids, role_ids, mask, target_gene_id = self._target_context(
            target_gene, context_genes, context_roles
        )
        return {
            "context_features": self._context_features([int(spot_index)], keep_pos, mask)[0],
            "context_gene_ids": gene_ids,
            "context_role_ids": role_ids,
            "context_mask": mask,
            "target_gene_id": int(target_gene_id),
        }

    def _context_features(
        self,
        indices: Sequence[int] | np.ndarray,
        keep_pos: np.ndarray,
        context_mask: np.ndarray,
    ) -> np.ndarray:
        # (B, S, K, F): spots, spatial scales, padded context genes, features.
        features = np.zeros(
            (len(indices), len(SCALE_NAMES), self.context_gene_count, 7),
            dtype=np.float32,
        )
        if keep_pos.size:
            spot_ids = np.asarray(indices, dtype=np.int64)
            gather = np.ix_(spot_ids, np.arange(len(SCALE_NAMES)), keep_pos)
            scale_mean = self.context_scale_mean[gather]
            scale_detect = self.context_scale_detect[gather]
            scale_std = self.context_scale_std[gather]
            width = int(keep_pos.size)
            features[:, :, :width, 0] = scale_mean
            features[:, :, :width, 1] = scale_detect
            features[:, :, :width, 2] = scale_std
            features[:, :, :width, 3] = (scale_mean[:, 1] - scale_mean[:, 3])[:, None, :]
            features[:, :, :width, 4] = (scale_mean[:, 2] - scale_mean[:, 4])[:, None, :]
            features[:, :, :width, 5] = scale_mean[:, 0][:, None, :] - scale_mean
            features[:, :, :width, 6] = scale_mean - scale_mean[:, 4][:, None, :]
        features[:, :, ~context_mask, :] = 0.0
        return features


def build_niche_cache(
    counts,
    gene_names: Sequence[str],
    coordinates: np.ndarray,
    *,
    context_gene_count: int | None = None,
    ring_ks: Sequence[int] | None = None,
    distance_multiplier: float | None = None,
    gene_identity_store: GeneIdentityStore | None = None,
    candidate_genes: Sequence[str] | None = None,
    config: ContextConfig | None = None,
) -> SlideNicheCache:
    """Build a five-scale spatial niche cache from observed counts and coordinates."""
    settings = config or ContextConfig()
    context_gene_count = settings.context_gene_count if context_gene_count is None else context_gene_count
    ring_ks = settings.ring_ks if ring_ks is None else ring_ks
    distance_multiplier = settings.distance_multiplier if distance_multiplier is None else distance_multiplier
    mat = counts.tocsr() if sparse.issparse(counts) else np.asarray(counts)
    genes_raw = [str(gene) for gene in gene_names]
    genes_canonical = [canonical_symbol(gene) for gene in genes_raw]
    identity_store = gene_identity_store or GeneIdentityStore.canonical_index(genes_raw)
    coords = validate_coordinates(coordinates, n_obs=mat.shape[0])

    gene_to_index: dict[str, int] = {}
    for index, gene in enumerate(genes_canonical):
        gene_to_index.setdefault(gene, index)
    stripped_counts = Counter(strip_species_prefix(gene) for gene in set(genes_canonical))
    for index, gene in enumerate(genes_canonical):
        stripped = strip_species_prefix(gene)
        if identity_store.strip_prefix or stripped_counts[stripped] == 1:
            gene_to_index.setdefault(stripped, index)

    totals = (
        np.asarray(mat.sum(axis=0)).ravel()
        if sparse.issparse(mat)
        else np.asarray(mat, dtype=np.float32).sum(axis=0)
    )
    expressed = np.flatnonzero(totals > 0).astype(np.int64)
    if candidate_genes is not None:
        valid_candidates = set(expressed.tolist())
        rank: list[int] = []
        selected: set[int] = set()
        for gene in candidate_genes:
            candidate_index = _resolve_gene_key(gene, gene_to_index, strip_prefix=identity_store.strip_prefix)
            if candidate_index is not None and candidate_index in valid_candidates and candidate_index not in selected:
                rank.append(int(candidate_index))
                selected.add(int(candidate_index))
    else:
        rank = expressed.tolist()

    libsize = spot_library_size(mat)
    expr = log_cpm_columns(mat, rank, libsize)
    rings = ring_indices(coords, tuple(map(int, ring_ks)), float(distance_multiplier))
    # Each moment array has shape (N, S, G): spots, scales, candidate genes.
    scale_mean, scale_detect, scale_std = precompute_ring_moments(expr, rings)
    return SlideNicheCache(
        gene_to_index=gene_to_index,
        gene_identity_store=identity_store,
        context_gene_canonical=np.asarray([genes_canonical[i] for i in rank], dtype=object),
        context_gene_index=np.asarray(rank, dtype=np.int64),
        context_scale_mean=scale_mean,
        context_scale_detect=scale_detect,
        context_scale_std=scale_std,
        context_gene_count=int(context_gene_count),
    )
