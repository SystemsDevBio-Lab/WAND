"""Gene-level and gene-set spatial fidelity metrics used in WAND evaluation.

Implements the four individual-gene / gene-set evaluation dimensions:
1. Spatial correlation (`spatial_pearson`) against a registered reference.
2. Regional expression contrast (`regional_log_contrast`, ln(mean_A / mean_B)).
3. Anatomical concordance (`anatomical_iou`) and chimeric retention vs uniform
   scaling (`chimeric_retention_summary`).
4. Tissue-region discrimination (`region_auroc`, `add_module_score`, and
   `calibrated_threshold_f1`).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from ..data.io import to_dense


def _is_constant(value: np.ndarray) -> bool:
    return bool(value.size == 0 or (np.max(value) - np.min(value) <= 1.0e-12))


def spatial_pearson(
    reference_spot_gene: sp.spmatrix | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    estimate_spot_gene: sp.spmatrix | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    *,
    gene_names: Sequence[object] | None = None,
) -> list[dict[str, object]]:
    """Compute per-gene Pearson correlation between reference and estimated spatial maps."""
    reference = to_dense(reference_spot_gene, np.float64)
    estimate = to_dense(estimate_spot_gene, np.float64)
    if reference.ndim == 1:
        reference = reference.reshape(-1, 1)
    if estimate.ndim == 1:
        estimate = estimate.reshape(-1, 1)
    if reference.shape != estimate.shape:
        raise ValueError("Reference and estimate must have matching shapes.")
    if gene_names is not None and len(gene_names) != reference.shape[1]:
        raise ValueError("gene_names must match the number of expression columns.")
    rows: list[dict[str, object]] = []
    for idx in range(reference.shape[1]):
        ref_vec = reference[:, idx]
        est_vec = estimate[:, idx]
        corr = (
            float("nan")
            if _is_constant(ref_vec) or _is_constant(est_vec)
            else float(np.corrcoef(ref_vec, est_vec)[0, 1])
        )
        rows.append(
            {
                "gene_index": idx,
                "gene_name": None if gene_names is None else str(gene_names[idx]),
                "n_spots": int(reference.shape[0]),
                "reference_sum": float(np.sum(ref_vec)),
                "estimate_sum": float(np.sum(est_vec)),
                "pearson": corr,
            }
        )
    return rows


def regional_log_contrast(
    expression: sp.spmatrix | np.ndarray | Sequence[Sequence[float]],
    region_a_mask: np.ndarray,
    region_b_mask: np.ndarray,
    *,
    gene_names: Sequence[object] | None = None,
    eps: float = 1.0e-8,
) -> list[dict[str, object]]:
    """Compute per-gene regional log expression ratio `ln((mean_A + eps) / (mean_B + eps))`."""
    mat = to_dense(expression, np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    mask_a = np.asarray(region_a_mask, dtype=bool)
    mask_b = np.asarray(region_b_mask, dtype=bool)
    if mask_a.shape != (mat.shape[0],) or mask_b.shape != (mat.shape[0],):
        raise ValueError("Region masks must have shape (n_spots,).")
    if gene_names is not None and len(gene_names) != mat.shape[1]:
        raise ValueError("gene_names must match the number of expression columns.")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive.")
    has_a = bool(np.any(mask_a))
    has_b = bool(np.any(mask_b))
    rows: list[dict[str, object]] = []
    for idx in range(mat.shape[1]):
        mean_a = float(np.mean(mat[mask_a, idx])) if has_a else float("nan")
        mean_b = float(np.mean(mat[mask_b, idx])) if has_b else float("nan")
        rows.append(
            {
                "gene_index": idx,
                "gene_name": None if gene_names is None else str(gene_names[idx]),
                "region_a_mean": mean_a,
                "region_b_mean": mean_b,
                "log_ratio": (
                    float(np.log((mean_a + float(eps)) / (mean_b + float(eps))))
                    if has_a and has_b else float("nan")
                ),
            }
        )
    return rows


def anatomical_iou(
    expression: sp.spmatrix | np.ndarray | Sequence[float],
    reference_mask: np.ndarray | Sequence[bool],
    *,
    expression_threshold: float = 0.0,
) -> dict[str, float | int]:
    """Compute IoU between spots with expression > threshold and a target anatomical mask."""
    expr = to_dense(expression, np.float64).ravel()
    ref = np.asarray(reference_mask, dtype=bool).ravel()
    if expr.shape != ref.shape:
        raise ValueError("Expression and reference_mask must have matching shapes after flattening.")
    pred = expr > float(expression_threshold)
    intersection = int(np.count_nonzero(pred & ref))
    union = int(np.count_nonzero(pred | ref))
    return {
        "iou": float(intersection / union) if union > 0 else float("nan"),
        "intersection": intersection,
        "union": union,
        "expression_positive_spots": int(np.count_nonzero(pred)),
        "reference_spots": int(np.count_nonzero(ref)),
    }


def chimeric_retention_summary(
    raw_counts: sp.spmatrix | np.ndarray,
    denoised_counts: sp.spmatrix | np.ndarray,
    *,
    matched_tissue_mask: np.ndarray,
    other_species_mask: np.ndarray,
    background_mask: np.ndarray | Sequence[bool] | None = None,
) -> dict[str, float | int]:
    """Evaluate same-species vs other-species count retention against uniform scaling.

    The `Simple reduction` control scales each gene's observed counts uniformly across
    all non-mixed spots (`matched | other`, plus background when supplied) so total
    retained mass matches WAND.
    """
    raw = to_dense(raw_counts, np.float64)
    den = to_dense(denoised_counts, np.float64)
    if raw.ndim == 1:
        raw = raw[:, None]
    if den.ndim == 1:
        den = den[:, None]
    if raw.shape != den.shape:
        raise ValueError("Raw and denoised counts must have matching shapes.")
    matched = np.asarray(matched_tissue_mask, dtype=bool)
    other = np.asarray(other_species_mask, dtype=bool)
    if matched.shape != (raw.shape[0],) or other.shape != (raw.shape[0],):
        raise ValueError("Tissue masks must have shape (n_spots,).")
    non_mixed = matched | other
    if background_mask is not None:
        background = np.asarray(background_mask, dtype=bool)
        if background.shape != (raw.shape[0],):
            raise ValueError("background_mask must have shape (n_spots,).")
        non_mixed |= background

    raw_total = raw[non_mixed].sum(axis=0)
    den_total = den[non_mixed].sum(axis=0)
    scale = np.divide(den_total, raw_total, out=np.zeros_like(raw_total), where=raw_total > 0.0)

    raw_matched = raw[matched].sum(axis=0)
    raw_other = raw[other].sum(axis=0)
    den_matched = den[matched].sum(axis=0)
    den_other = den[other].sum(axis=0)
    simple_matched = raw_matched * scale
    simple_other = raw_other * scale

    both_detected = (raw_matched > 0.0) & (raw_other > 0.0)
    better_selective = both_detected & (den_matched > simple_matched) & (den_other < simple_other)

    denom_matched = float(raw_matched.sum())
    denom_other = float(raw_other.sum())
    return {
        "n_genes": int(raw.shape[1]),
        "n_genes_detected_both": int(both_detected.sum()),
        "n_genes_outperforming_simple_reduction": int(better_selective.sum()),
        "wand_matched_retention": float(den_matched.sum() / denom_matched) if denom_matched > 0 else float("nan"),
        "wand_other_retention": float(den_other.sum() / denom_other) if denom_other > 0 else float("nan"),
        "simple_matched_retention": float(simple_matched.sum() / denom_matched) if denom_matched > 0 else float("nan"),
        "simple_other_retention": float(simple_other.sum() / denom_other) if denom_other > 0 else float("nan"),
    }


def region_auroc(
    score: sp.spmatrix | np.ndarray | Sequence[float],
    target_mask: np.ndarray | Sequence[bool],
    *,
    background_mask: np.ndarray | Sequence[bool] | None = None,
) -> float:
    """Compute AUROC for distinguishing `target_mask` from `background_mask` (or its complement)."""
    values = to_dense(score, np.float64).ravel()
    target = np.asarray(target_mask, dtype=bool).ravel()
    if values.shape != target.shape:
        raise ValueError("Score and target_mask must have matching shapes after flattening.")
    if background_mask is None:
        selected = np.ones(target.shape, dtype=bool)
    else:
        bg = np.asarray(background_mask, dtype=bool).ravel()
        if bg.shape != target.shape:
            raise ValueError("background_mask and target_mask must have matching shapes after flattening.")
        selected = target | bg
    y_true = target[selected].astype(np.int8)
    y_score = values[selected]
    if y_true.size < 2 or np.all(y_true == y_true[0]):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def add_module_score(
    expression: sp.spmatrix | np.ndarray,
    gene_names: Sequence[str],
    gene_set: Sequence[str],
    *,
    n_bins: int = 25,
    ctrl_size: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """Compute Seurat/Scanpy-style background-adjusted gene-set module scores."""
    mat = to_dense(expression, np.float64)
    if len(gene_names) != mat.shape[1]:
        raise ValueError("gene_names must match the number of expression columns.")
    exact: dict[str, int] = {}
    uppercase: dict[str, int] = {}
    for column, gene in enumerate(gene_names):
        exact.setdefault(str(gene), column)
        uppercase.setdefault(str(gene).upper(), column)
    sig_idx: list[int] = []
    for gene in gene_set:
        index = exact.get(str(gene))
        if index is None:
            index = uppercase.get(str(gene).upper())
        if index is not None:
            sig_idx.append(index)
    if not sig_idx:
        raise ValueError("None of `gene_set` are present in `gene_names`.")

    n_genes = mat.shape[1]
    gene_means = mat.mean(axis=0)
    ranks = pd.Series(gene_means).rank(method="first").to_numpy()
    bins = pd.qcut(ranks, q=min(int(n_bins), n_genes), labels=False, duplicates="drop")

    rng = np.random.default_rng(seed)
    sig_set = set(sig_idx)
    ctrl_indices: list[int] = []
    for idx in sig_idx:
        pool = np.flatnonzero(bins == bins[idx])
        pool = np.asarray([g for g in pool if int(g) not in sig_set], dtype=np.int64)
        if pool.size == 0:
            pool = np.asarray([g for g in range(n_genes) if g not in sig_set], dtype=np.int64)
        if pool.size == 0:
            continue
        take = min(int(ctrl_size), pool.size)
        ctrl_indices.extend(rng.choice(pool, size=take, replace=False).tolist())

    sig_mean = mat[:, sig_idx].mean(axis=1)
    if not ctrl_indices:
        return sig_mean.astype(np.float64)
    ctrl_mean = mat[:, ctrl_indices].mean(axis=1)
    return (sig_mean - ctrl_mean).astype(np.float64)


def calibrated_threshold_f1(
    score: sp.spmatrix | np.ndarray | Sequence[float],
    target_mask: np.ndarray | Sequence[bool],
) -> tuple[float, float]:
    """Find the score threshold maximizing binary F1 against `target_mask`."""
    values = to_dense(score, np.float64).ravel()
    truth = np.asarray(target_mask, dtype=bool).ravel()
    if values.shape != truth.shape:
        raise ValueError("Score and target_mask must have matching shapes after flattening.")
    total_pos = int(np.count_nonzero(truth))
    if total_pos == 0 or values.size == 0:
        return 0.0, float("nan")

    order = np.argsort(-values, kind="mergesort")
    sorted_vals = values[order]
    sorted_truth = truth[order].astype(np.int64)
    tp = np.cumsum(sorted_truth)
    predicted = np.arange(1, values.size + 1, dtype=np.int64)

    # Evaluate only at threshold boundaries where score changes
    distinct = np.r_[sorted_vals[:-1] != sorted_vals[1:], True]
    tp_cut = tp[distinct]
    pred_cut = predicted[distinct]
    thresh_cut = sorted_vals[distinct]

    f1 = (2.0 * tp_cut) / (pred_cut + total_pos)
    best_idx = int(np.argmax(f1))
    return float(f1[best_idx]), float(thresh_cut[best_idx])
