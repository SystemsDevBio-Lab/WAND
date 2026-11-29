"""Spatial-domain clustering evaluation: ARI and optimal-matched per-region F1."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from ..data.io import matrix_from_layer
from .clustering import EmbeddingConfig, LeidenConfig, leiden_cluster_matrix

GenePolicyMode = Literal["exact", "intersection", "top_by_reference_sum"]


@dataclass
class MethodSpec:
    """Expression matrix source and optional layer for one evaluated method."""

    adata: Any
    layer: str | None = None


@dataclass
class LabelConfig:
    """Manual-label column, accepted regions, and aliases."""

    label_key: str
    valid_labels: tuple[str, ...] | None = None
    label_aliases: dict[str, str] = field(default_factory=dict)
    missing_label: str = "NA"


@dataclass
class GenePolicy:
    """Shared gene-selection policy for cross-method comparisons."""

    mode: GenePolicyMode = "intersection"
    genes: tuple[str, ...] = ()
    max_genes: int = 0
    reference_method: str | None = None


@dataclass
class SpatialDomainEvalResult:
    """Clustering metrics, matched region scores, genes, and spot labels."""

    metrics: pd.DataFrame
    region_f1: pd.DataFrame
    selected_genes: list[str]
    cluster_labels: pd.DataFrame


def region_f1_scores(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    regions: Sequence[str],
) -> dict[str, float]:
    """Compute per-region F1 using optimal 1-to-1 cluster-to-region Hungarian matching."""
    true_arr = np.asarray(y_true, dtype=object)
    pred_arr = np.asarray(y_pred)
    clusters = np.unique(pred_arr)
    region_list = [str(r) for r in regions]
    f1_matrix = np.zeros((len(region_list), len(clusters)), dtype=np.float64)

    for r_idx, region in enumerate(region_list):
        r_mask = true_arr == region
        r_count = int(np.count_nonzero(r_mask))
        if r_count == 0:
            continue
        for c_idx, cluster in enumerate(clusters):
            c_mask = pred_arr == cluster
            c_count = int(np.count_nonzero(c_mask))
            tp = int(np.count_nonzero(r_mask & c_mask))
            if tp > 0:
                f1_matrix[r_idx, c_idx] = (2.0 * tp) / (r_count + c_count)

    scores = {region: 0.0 for region in region_list}
    if f1_matrix.size > 0:
        row_ind, col_ind = linear_sum_assignment(-f1_matrix)
        for r_idx, c_idx in zip(row_ind, col_ind):
            scores[region_list[int(r_idx)]] = float(f1_matrix[int(r_idx), int(c_idx)])
    return scores


def normalize_manual_labels(values: Any, config: LabelConfig) -> np.ndarray:
    """Apply label aliases and replace missing annotations."""
    aliases = config.label_aliases
    out: list[str] = []
    for value in np.asarray(values, dtype=object):
        if pd.isna(value):
            out.append(config.missing_label)
            continue
        label = str(value)
        out.append(aliases.get(label, label))
    return np.asarray(out, dtype=object)


def align_method_specs(
    methods: dict[str, MethodSpec],
    reference_method: str | None = None,
) -> dict[str, MethodSpec]:
    """Align each method's observations to the reference method's order."""
    ref_name = reference_method or next(iter(methods))
    ref_obs = methods[ref_name].adata.obs_names.astype(str).tolist()
    aligned: dict[str, MethodSpec] = {}
    for name, spec in methods.items():
        if spec.adata.obs_names.astype(str).tolist() == ref_obs:
            aligned[name] = spec
        else:
            aligned[name] = MethodSpec(adata=spec.adata[ref_obs, :].copy(), layer=spec.layer)
    return aligned


def resolve_gene_list(methods: dict[str, MethodSpec], policy: GenePolicy) -> list[str]:
    """Select shared genes according to the requested reference-aware policy."""
    ref_name = policy.reference_method or next(iter(methods))
    ref = methods[ref_name]
    lookups = {
        name: {g.upper(): g for g in spec.adata.var_names.astype(str).tolist()}
        for name, spec in methods.items()
    }
    ref_order = ref.adata.var_names.astype(str).tolist()
    iterator = iter(lookups.values())
    common_upper = set(next(iterator))
    for lookup in iterator:
        common_upper &= set(lookup)

    if policy.mode == "exact":
        selected = [str(g) for g in policy.genes if str(g).upper() in common_upper]
    elif policy.mode == "intersection":
        selected = [g for g in ref_order if g.upper() in common_upper]
    elif policy.mode == "top_by_reference_sum":
        candidates = [g for g in ref_order if g.upper() in common_upper]
        if policy.max_genes <= 0 or len(candidates) <= policy.max_genes:
            selected = candidates
        else:
            x = extract_matrix_by_genes(ref.adata, ref.layer, candidates)
            sums = np.asarray(x.sum(axis=0)).ravel()
            order = np.argsort(sums)[::-1][: policy.max_genes]
            selected = [candidates[int(i)] for i in order]
    else:
        raise ValueError(f"Unsupported gene policy mode: {policy.mode}")

    if policy.max_genes > 0 and policy.mode != "top_by_reference_sum":
        selected = selected[: policy.max_genes]
    return selected


def extract_matrix_by_genes(adata: Any, layer: str | None, genes: list[str]) -> Any:
    """Extract float32 expression columns using case-insensitive gene matching."""
    exact: dict[str, int] = {}
    uppercase: dict[str, int] = {}
    for column, gene in enumerate(adata.var_names.astype(str).tolist()):
        exact.setdefault(gene, column)
        uppercase.setdefault(gene.upper(), column)
    idx = [exact[gene] if gene in exact else uppercase[gene.upper()] for gene in genes]
    x = matrix_from_layer(adata, layer)[:, idx]
    if sp.issparse(x):
        return x.tocsr().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def run_spatial_domain_eval(
    methods: dict[str, MethodSpec],
    label_config: LabelConfig,
    gene_policy: GenePolicy | None = None,
    leiden_config: LeidenConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    output_dir: str | Path | None = None,
    reference_method: str | None = None,
) -> SpatialDomainEvalResult:
    """Run Leiden clustering across methods and report ARI and per-region F1."""
    gene_policy = GenePolicy() if gene_policy is None else gene_policy
    leiden_config = LeidenConfig() if leiden_config is None else leiden_config
    ref_name = reference_method or next(iter(methods))
    methods = align_method_specs(methods, reference_method=ref_name)
    ref = methods[ref_name].adata
    truth = normalize_manual_labels(ref.obs[label_config.label_key].to_numpy(), label_config)
    valid_labels = label_config.valid_labels
    if valid_labels is None:
        valid_labels = tuple(sorted({str(x) for x in truth if str(x) != label_config.missing_label}))
    valid = np.asarray([x in valid_labels for x in truth], dtype=bool)
    if not np.any(valid):
        raise ValueError("No observations match `label_config.valid_labels`.")
    y_true_codes = pd.Categorical(truth[valid], categories=list(valid_labels)).codes

    genes = resolve_gene_list(methods, gene_policy)
    metric_rows: list[dict[str, Any]] = []
    f1_rows: list[dict[str, Any]] = []
    labels_df = pd.DataFrame(
        {
            "obs_name": ref.obs_names.astype(str).tolist(),
            "manual_label": truth,
            "valid_manual_label": valid,
        }
    )

    for name, spec in methods.items():
        mat = extract_matrix_by_genes(spec.adata, spec.layer, genes)
        pred, meta = leiden_cluster_matrix(mat, leiden_config, embedding_config)
        labels_df[name] = pred
        per_region = region_f1_scores(truth[valid], pred[valid], regions=valid_labels)
        for region, score in per_region.items():
            f1_rows.append({"method": name, "region": region, "f1": score})
        row: dict[str, Any] = {
            "method": name,
            "ari": float(adjusted_rand_score(y_true_codes, pred[valid])),
            "macro_f1": float(np.mean(list(per_region.values()))),
            "n_genes": len(genes),
            "n_clusters": int(len(np.unique(pred))),
        }
        row.update(meta)
        metric_rows.append(row)

    result = SpatialDomainEvalResult(
        metrics=pd.DataFrame(metric_rows),
        region_f1=pd.DataFrame(f1_rows),
        selected_genes=genes,
        cluster_labels=labels_df,
    )
    if output_dir is not None:
        write_eval_outputs(result, output_dir)
    return result


def write_eval_outputs(result: SpatialDomainEvalResult, output_dir: str | Path) -> None:
    """Write clustering metrics, spot labels, and selected genes."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(out / "spatial_domain_metrics.csv", index=False)
    result.region_f1.to_csv(out / "region_f1.csv", index=False)
    result.cluster_labels.to_csv(out / "cluster_labels.csv", index=False)
    (out / "selected_genes.txt").write_text("\n".join(result.selected_genes) + "\n", encoding="utf-8")
