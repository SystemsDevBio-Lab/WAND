"""Registered single-cell reference aggregation and CP10K spatial evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from ..data.io import matrix_from_layer, to_dense
from .gene_metrics import spatial_pearson


def _validated_coords(coords: Any, name: str) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 1 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite two-dimensional coordinate array.")
    return arr


def assign_cells_to_spots(
    cell_coords: np.ndarray,
    spot_coords: np.ndarray,
    spot_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each registered cell to its unique nearest spot within `spot_radius`."""
    cells = _validated_coords(cell_coords, "cell_coords")
    spots = _validated_coords(spot_coords, "spot_coords")
    if spots.shape[0] == 0:
        raise ValueError("spot_coords must contain at least one spot.")
    if cells.shape[1] != spots.shape[1]:
        raise ValueError("cell_coords and spot_coords must have the same dimensionality.")
    radius = float(spot_radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("spot_radius must be a finite positive value.")
    if cells.shape[0] == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    distances, spot_index = cKDTree(spots).query(cells, k=1, distance_upper_bound=radius)
    assigned = np.isfinite(distances) & (spot_index < spots.shape[0])
    return (
        np.flatnonzero(assigned).astype(np.int64, copy=False),
        spot_index[assigned].astype(np.int64, copy=False),
        distances[assigned].astype(np.float64, copy=False),
    )


def aggregate_cells_to_spots(
    cell_coords: np.ndarray,
    cell_counts: Any,
    spot_coords: np.ndarray,
    *,
    spot_radius: float,
    gene_names: Sequence[str],
    spot_ids: Sequence[str] | None = None,
    min_reference_cells: int = 5,
) -> ad.AnnData:
    """Aggregate registered single-cell counts into a spot-aligned reference AnnData.

    Produces `layers["aggregated_counts"]`, `layers["mean_count_per_cell"]`,
    `obs["reference_cell_count"]`, and `obs["reference_valid"]` ready for
    `evaluate_registered`.
    """
    cells = _validated_coords(cell_coords, "cell_coords")
    spots = _validated_coords(spot_coords, "spot_coords")
    n_cells = cells.shape[0]
    n_spots = spots.shape[0]
    n_genes = len(gene_names)
    if sparse.issparse(cell_counts):
        counts_mat = cell_counts.tocsr()
    else:
        counts_mat = np.asarray(cell_counts, dtype=np.float32)
    if counts_mat.shape != (n_cells, n_genes):
        raise ValueError("cell_counts shape must match (len(cell_coords), len(gene_names)).")
    if spot_ids is not None and len(spot_ids) != n_spots:
        raise ValueError("spot_ids must align with spot_coords.")
    if int(min_reference_cells) < 1:
        raise ValueError("min_reference_cells must be at least one.")

    assigned_cells, assigned_spots, _ = assign_cells_to_spots(cells, spots, spot_radius)
    cell_count = np.bincount(assigned_spots, minlength=n_spots).astype(np.int64)
    if assigned_cells.size:
        indicator = sparse.csr_matrix(
            (np.ones(assigned_cells.size, dtype=np.float32), (assigned_spots, assigned_cells)),
            shape=(n_spots, n_cells),
            dtype=np.float32,
        )
        aggregated = to_dense(indicator @ counts_mat, np.float32)
    else:
        aggregated = np.zeros((n_spots, n_genes), dtype=np.float32)

    mean_per_cell = np.zeros_like(aggregated, dtype=np.float32)
    np.divide(
        aggregated,
        np.maximum(cell_count[:, None], 1),
        out=mean_per_cell,
        where=cell_count[:, None] > 0,
    )
    index = list(map(str, spot_ids)) if spot_ids is not None else [f"spot_{i}" for i in range(n_spots)]
    reference = ad.AnnData(
        X=aggregated.copy(),
        obs=pd.DataFrame(
            {
                "reference_cell_count": cell_count,
                "reference_valid": cell_count >= int(min_reference_cells),
            },
            index=index,
        ),
        var=pd.DataFrame(index=list(map(str, gene_names))),
    )
    reference.obsm["spatial"] = spots.astype(np.float32)
    reference.layers["aggregated_counts"] = aggregated
    reference.layers["mean_count_per_cell"] = mean_per_cell
    return reference


def _resolve_gene_indices(adata: ad.AnnData, genes: Sequence[str], label: str) -> list[int]:
    exact: dict[str, int] = {}
    uppercase: dict[str, int] = {}
    for column, gene in enumerate(adata.var_names):
        exact.setdefault(str(gene), column)
        uppercase.setdefault(str(gene).upper(), column)
    indices: list[int] = []
    missing: list[str] = []
    for gene in genes:
        index = exact.get(gene)
        if index is None:
            index = uppercase.get(gene.upper())
        if index is None:
            missing.append(gene)
        else:
            indices.append(index)
    if missing:
        raise KeyError(f"Missing genes in {label}: {', '.join(missing)}.")
    return indices


def evaluate_registered(
    *,
    raw_path: str | Path | ad.AnnData,
    estimate_path: str | Path | ad.AnnData,
    reference_path: str | Path | ad.AnnData,
    genes: Sequence[str],
    output_dir: str | Path | None = None,
    raw_layer: str = "X",
    estimate_layer: str = "denoised_counts",
    reference_layer: str = "mean_count_per_cell",
    valid_column: str | None = "reference_valid",
) -> pd.DataFrame:
    """Compare Raw and WAND CP10K values against aligned reference expression."""
    raw = raw_path if isinstance(raw_path, ad.AnnData) else ad.read_h5ad(raw_path)
    estimate = estimate_path if isinstance(estimate_path, ad.AnnData) else ad.read_h5ad(estimate_path)
    reference = reference_path if isinstance(reference_path, ad.AnnData) else ad.read_h5ad(reference_path)

    if valid_column is not None and valid_column not in reference.obs:
        available = list(map(str, reference.obs.columns))
        raise KeyError(
            f"Validity column {valid_column!r} is missing from reference.obs. "
            f"Available columns: {available}."
        )
    expected = reference.obs_names.astype(str)
    for label, source in (("raw", raw), ("estimate", estimate)):
        missing_spots = expected.difference(source.obs_names)
        if len(missing_spots):
            raise KeyError(
                f"Missing {len(missing_spots)} reference spots in {label}.obs_names: "
                f"{list(map(str, missing_spots[:10]))}."
            )
    raw = raw[expected]
    raw_mat = matrix_from_layer(raw, raw_layer)
    depth = np.maximum(np.asarray(raw_mat.sum(axis=1)).ravel().astype(np.float32), 1.0)
    requested_genes = list(genes)
    raw_indices = _resolve_gene_indices(raw, requested_genes, "raw")
    est_indices = _resolve_gene_indices(estimate, requested_genes, "estimate")
    ref_indices = _resolve_gene_indices(reference, requested_genes, "reference")
    estimate = estimate[expected, est_indices]
    reference = reference[:, ref_indices]
    valid = (
        np.ones(reference.n_obs, dtype=bool)
        if valid_column is None else reference.obs[valid_column].to_numpy(dtype=bool)
    )
    reference_mean = to_dense(matrix_from_layer(reference, reference_layer), np.float32)

    methods = {
        "Raw": to_dense(matrix_from_layer(raw[:, raw_indices], raw_layer), np.float32),
        "WAND": to_dense(matrix_from_layer(estimate, estimate_layer), np.float32),
    }
    rows = []
    for method, counts in methods.items():
        cp10k = (counts / depth[:, None] * 1.0e4).astype(np.float32)
        for row in spatial_pearson(reference_mean[valid], cp10k[valid], gene_names=requested_genes):
            row["method"] = method
            rows.append(row)

    frame = pd.DataFrame(rows)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output / "metrics.csv", index=False)
    return frame
