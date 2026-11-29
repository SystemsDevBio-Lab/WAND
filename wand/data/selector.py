"""Correlation and Contrast context gene selection from observed spatial counts."""

from __future__ import annotations

from typing import Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from ..config import ContextConfig
from ..constants import CONTEXT_ROLE_CONTRAST, CONTEXT_ROLE_CORRELATION
from .geometry import deterministic_knn_indices
from .identity import canonical_symbol
from .io import coordinates, gene_names, matrix_from_layer, validate_coordinates

_MAD_NORMAL_SCALE = 1.4826
_ROBUST_SCALE_EPSILON = 1e-6
_COLUMN_NORM_EPSILON = 1e-12
_CPM_LIBRARY_SIZE = 1.0e4


def _in_tissue_mask(values: pd.Series) -> np.ndarray | None:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool, na_value=False)
    if pd.api.types.is_numeric_dtype(values.dtype):
        return values.to_numpy(dtype=np.float64, na_value=np.nan) > 0.0
    normalized = values.astype("string").fillna("").str.strip().str.casefold()
    true_values = {"1", "1.0", "true", "t", "yes", "y", "in", "in_tissue"}
    false_values = {"0", "0.0", "false", "f", "no", "n", "out", "out_of_tissue", "", "nan", "none", "<na>"}
    unknown = normalized[~normalized.isin(true_values | false_values)].unique().tolist()
    if unknown:
        warnings.warn(
            f"Unrecognized adata.obs['in_tissue'] values: {unknown[:10]}; "
            "skipping the in_tissue filter.",
            UserWarning,
            stacklevel=2,
        )
        return None
    return normalized.isin(true_values).to_numpy(dtype=bool)


def _robust_z(values: np.ndarray, excluded: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr) & ~excluded
    result = np.full(arr.shape, np.nan, dtype=np.float64)
    if not finite.any():
        return result
    center = float(np.median(arr[finite]))
    scale = _MAD_NORMAL_SCALE * float(np.median(np.abs(arr[finite] - center)))
    if not np.isfinite(scale) or scale <= _ROBUST_SCALE_EPSILON:
        return result
    result[finite] = (arr[finite] - center) / scale
    return result


def _standardized_columns(matrix: sparse.csr_matrix, columns: Sequence[int]) -> np.ndarray:
    values = matrix[:, list(columns)].toarray().astype(np.float64, copy=False)
    values -= values.mean(axis=0, keepdims=True)
    norm = np.sqrt(np.square(values).sum(axis=0))
    valid = norm > _COLUMN_NORM_EPSILON
    values[:, valid] /= norm[valid]
    values[:, ~valid] = 0.0
    return values


def _row_normalized_knn(
    coords: np.ndarray,
    *,
    neighbors: int,
    spot_ids: Sequence[object] | None = None,
) -> sparse.csr_matrix:
    indices = deterministic_knn_indices(coords, neighbors, spot_ids=spot_ids)
    k = indices.shape[1]
    if k == 0:
        return sparse.csr_matrix((len(coords), len(coords)), dtype=np.float64)
    rows = np.repeat(np.arange(len(coords), dtype=np.int64), k)
    cols = indices.reshape(-1).astype(np.int64)
    values = np.full(rows.size, 1.0 / float(k), dtype=np.float64)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(coords), len(coords)))


def _select_candidate_columns(
    matrix: sparse.csr_matrix,
    *,
    min_detection: float,
    max_candidates: int,
) -> np.ndarray:
    n_spots = max(int(matrix.shape[0]), 1)
    csc = matrix.tocsc().astype(np.float64)
    csc.eliminate_zeros()
    detected = np.diff(csc.indptr).astype(np.float64) / float(n_spots)
    total = np.asarray(csc.sum(axis=0)).reshape(-1).astype(np.float64)
    mean = total / float(n_spots)
    sq_mean = np.asarray(csc.power(2).mean(axis=0)).reshape(-1).astype(np.float64)
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    eligible = (detected >= float(min_detection)) & np.isfinite(variance) & (variance > 0.0) & (total > 0.0)
    candidates = np.flatnonzero(eligible)
    if int(max_candidates) > 0 and candidates.size > int(max_candidates):
        score = variance * np.log1p(total)
        order = candidates[np.argsort(-score[candidates], kind="stable")]
        candidates = np.asarray(order[: int(max_candidates)], dtype=np.int64)
    return candidates


def rank_context_genes(
    target_gene: str,
    candidate_genes: Sequence[str],
    local_corr: np.ndarray,
    near_corr: np.ndarray,
    *,
    per_role: int | None = None,
    tau: float | None = None,
    config: ContextConfig | None = None,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Classify and rank correlation (role=1) and contrast (role=2) context genes for one target."""
    settings = config or ContextConfig()
    per_role = settings.per_role if per_role is None else per_role
    tau = settings.tau if tau is None else tau
    genes = np.asarray([canonical_symbol(g) for g in candidate_genes], dtype=object)
    target_key = canonical_symbol(target_gene)
    excluded = genes == target_key

    z_local = _robust_z(local_corr, excluded)
    z_near = _robust_z(near_corr, excluded)
    stacked = np.stack([z_local, z_near])
    finite = np.isfinite(stacked)
    safe = np.where(finite, stacked, 0.0)
    pos = np.maximum(safe, 0.0)
    neg = np.maximum(-safe, 0.0)

    strongest_pos = pos.max(axis=0, initial=0.0)
    strongest_neg = neg.max(axis=0, initial=0.0)
    correlation_hits = ((pos >= float(tau)) & finite).sum(axis=0)
    contrast_hits = ((neg >= float(tau)) & finite).sum(axis=0)

    mixed = (strongest_pos >= float(tau)) & (strongest_neg >= float(tau)) & ~excluded
    correlation = (strongest_pos > strongest_neg) & ~mixed & ~excluded
    contrast = (strongest_neg > strongest_pos) & ~mixed & ~excluded

    strength = np.maximum(strongest_pos, strongest_neg)
    selected_genes: list[str] = []
    selected_roles: list[int] = []
    for mask, hits, role_id in (
        (correlation, correlation_hits, CONTEXT_ROLE_CORRELATION),
        (contrast, contrast_hits, CONTEXT_ROLE_CONTRAST),
    ):
        indices = np.flatnonzero(mask)
        ranked = sorted(
            indices.tolist(),
            key=lambda i: (
                0 if hits[i] >= 2 else (1 if hits[i] == 1 else 2),
                -float(strength[i]),
                str(genes[i]),
            ),
        )[: int(per_role)]
        for idx in ranked:
            selected_genes.append(str(genes[idx]))
            selected_roles.append(role_id)
    return tuple(selected_genes), tuple(selected_roles)


def select_context_genes(
    adata,
    targets: Sequence[str],
    *,
    matrix_layer: str = "X",
    symbol_column: str | None = None,
    per_role: int | None = None,
    neighbors: int | None = None,
    tau: float | None = None,
    min_detection: float | None = None,
    max_candidates: int | None = None,
    chunk_size: int | None = None,
    config: ContextConfig | None = None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[int, ...]]]:
    """Select per-target correlation and contrast context genes directly from a spatial AnnData.

    Uses zero-lag (`local`) and symmetric k-NN spatial-lag (`near`) correlations on
    log-CPM counts, followed by MAD robust z-score classification into mutually
    exclusive correlation (role=1) and contrast (role=2) sets.
    """
    settings = config or ContextConfig()
    per_role = settings.per_role if per_role is None else per_role
    neighbors = settings.neighbors if neighbors is None else neighbors
    tau = settings.tau if tau is None else tau
    min_detection = settings.min_detection if min_detection is None else min_detection
    max_candidates = settings.max_candidates if max_candidates is None else max_candidates
    chunk_size = settings.chunk_size if chunk_size is None else chunk_size
    raw_names = [canonical_symbol(g) for g in gene_names(adata, symbol_column=symbol_column)]
    first_col: dict[str, int] = {}
    for idx, name in enumerate(raw_names):
        if name:
            first_col.setdefault(name, idx)

    unique_genes = list(first_col.keys())
    unique_cols = np.asarray([first_col[g] for g in unique_genes], dtype=np.int64)
    raw_matrix = sparse.csr_matrix(matrix_from_layer(adata, matrix_layer), dtype=np.float64)
    all_coords = validate_coordinates(coordinates(adata), n_obs=raw_matrix.shape[0])
    unique_matrix = raw_matrix[:, unique_cols]

    candidate_pos = _select_candidate_columns(
        unique_matrix, min_detection=min_detection, max_candidates=max_candidates
    )
    candidate_genes = sorted(unique_genes[int(pos)] for pos in candidate_pos)
    gene_to_col = {gene: first_col[gene] for gene in unique_genes}

    target_keys = sorted({canonical_symbol(g) for g in targets})
    missing = [g for g in target_keys if g not in gene_to_col]
    if missing:
        raise KeyError(f"Target genes absent from AnnData: {missing[:10]}")

    valid = np.asarray(raw_matrix.sum(axis=1)).ravel() > 0.0
    if "in_tissue" in adata.obs:
        in_tissue = _in_tissue_mask(adata.obs["in_tissue"])
        if in_tissue is not None:
            valid &= in_tissue
    if not valid.any():
        return {target: () for target in target_keys}, {target: () for target in target_keys}

    counts_valid = raw_matrix[valid].tocsr()
    lib = np.maximum(np.asarray(counts_valid.sum(axis=1)).ravel(), 1.0)
    log_cpm = counts_valid.multiply((_CPM_LIBRARY_SIZE / lib)[:, None]).tocsr()
    log_cpm.data = np.log1p(np.maximum(log_cpm.data, 0.0))

    coords = all_coords[valid]
    spot_ids = adata.obs_names.astype(str).to_numpy()[valid]
    weights = _row_normalized_knn(coords, neighbors=neighbors, spot_ids=spot_ids)

    context_cols = [gene_to_col[g] for g in candidate_genes]
    context_vals = _standardized_columns(log_cpm, context_cols)
    context_lag = weights @ context_vals

    contexts: dict[str, tuple[str, ...]] = {}
    roles: dict[str, tuple[int, ...]] = {}
    for start in range(0, len(target_keys), int(chunk_size)):
        chunk = target_keys[start : start + int(chunk_size)]
        target_vals = _standardized_columns(log_cpm, [gene_to_col[g] for g in chunk])
        local = np.clip(target_vals.T @ context_vals, -1.0, 1.0)
        target_lag = weights @ target_vals
        near = np.clip(0.5 * ((target_vals.T @ context_lag) + (target_lag.T @ context_vals)), -1.0, 1.0)
        for offset, target in enumerate(chunk):
            c_genes, c_roles = rank_context_genes(
                target,
                candidate_genes,
                local[offset],
                near[offset],
                per_role=per_role,
                tau=tau,
                config=settings,
            )
            contexts[target] = c_genes
            roles[target] = c_roles
    return contexts, roles
