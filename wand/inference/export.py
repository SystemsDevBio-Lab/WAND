"""Export WAND-adjusted count matrices as AnnData."""

from __future__ import annotations

from copy import deepcopy
from typing import Mapping, Sequence

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from ..config import AdjustmentConfig
from ..data.identity import canonical_symbol
from ..data.io import gene_names, matrix_from_layer, to_dense
from .adjustment import adjust_counts


def build_adjusted_adata(
    source: ad.AnnData,
    *,
    genes: Sequence[str],
    niche_outputs: Mapping[str, np.ndarray],
    matrix_layer: str = "X",
    adjustment_config: AdjustmentConfig | None = None,
    symbol_column: str | None = None,
) -> ad.AnnData:
    """Export observed and adjusted counts for selected genes using full-library depths."""
    lookup: dict[str, int] = {}
    for index, gene in enumerate(gene_names(source, symbol_column=symbol_column)):
        lookup.setdefault(canonical_symbol(gene), index)
    missing = [str(gene) for gene in genes if canonical_symbol(gene) not in lookup]
    if missing:
        raise KeyError(f"Missing target genes in source: {missing[:10]}.")
    indices = [lookup[canonical_symbol(gene)] for gene in genes]

    raw_matrix = matrix_from_layer(source, matrix_layer)
    if sparse.issparse(raw_matrix):
        raw_nonneg = raw_matrix.astype(np.float32).maximum(0.0)
        depth = np.maximum(np.asarray(raw_nonneg.sum(axis=1)).ravel().astype(np.float32), 1.0)
        raw_counts = np.asarray(raw_nonneg[:, indices].toarray(), dtype=np.float32)
    else:
        raw_all = np.maximum(to_dense(raw_matrix, np.float32), 0.0)
        depth = np.maximum(raw_all.sum(axis=1).astype(np.float32), 1.0)
        raw_counts = raw_all[:, indices].astype(np.float32)
    fields = {
        key: to_dense(niche_outputs[key], np.float32)
        for key in ("C_exist", "C_local", "C_meso", "P_hard_negative", "P_negative")
    }
    normalized_counts = raw_counts / depth[:, None]

    adjusted = (
        adjust_counts(
            raw_counts=torch.as_tensor(normalized_counts, dtype=torch.float32),
            c_exist=torch.as_tensor(fields["C_exist"], dtype=torch.float32),
            c_local=torch.as_tensor(fields["C_local"], dtype=torch.float32),
            c_meso=torch.as_tensor(fields["C_meso"], dtype=torch.float32),
            p_hard_negative=torch.as_tensor(fields["P_hard_negative"], dtype=torch.float32),
            p_negative=torch.as_tensor(fields["P_negative"], dtype=torch.float32),
            config=adjustment_config,
        )
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
        * depth[:, None]
    )
    adjusted = np.clip(adjusted, 0.0, raw_counts).astype(np.float32)

    var = source.var.iloc[indices].copy()
    var["source_gene"] = [str(source.var_names[index]) for index in indices]
    result = ad.AnnData(X=sparse.csr_matrix(raw_counts), obs=source.obs.copy(), var=var)
    result.obs_names = source.obs_names.astype(str)
    result.var_names = [str(gene) for gene in genes]
    for name, values in source.obsm.items():
        result.obsm[name] = values.copy()
    if "spatial" in source.uns:
        result.uns["spatial"] = deepcopy(source.uns["spatial"])
    result.layers["raw_counts"] = sparse.csr_matrix(raw_counts)
    result.layers["denoised_counts"] = sparse.csr_matrix(adjusted)
    result.layers["raw_log1p"] = sparse.csr_matrix(np.log1p(raw_counts).astype(np.float32))
    result.layers["denoised_log1p"] = sparse.csr_matrix(np.log1p(adjusted).astype(np.float32))
    result.layers["raw_minus_clean_counts"] = sparse.csr_matrix(
        (raw_counts - adjusted).astype(np.float32)
    )
    return result
