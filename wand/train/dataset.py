"""Prepare spatial weak supervision and sample reusable, lazy training batches."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import logging
from numbers import Integral, Real
from typing import Iterator, Mapping, Sequence
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..config import ContextConfig, SupervisionConfig
from ..constants import CONTEXT_ROLE_CONTRAST, CONTEXT_ROLE_CORRELATION, LABEL_TO_CLASS
from ..data import (
    GeneIdentityStore,
    SlideNicheCache,
    build_niche_cache,
    canonical_symbol,
    coordinates,
    gene_names,
    matrix_from_layer,
    select_context_genes,
)
from ..data.geometry import deterministic_knn_indices, log_cpm_columns, spot_library_size
from ..data.identity import strip_species_prefix
from ..data.io import validate_coordinates, validate_count_matrix
from .evidence import (
    SlidePermutationContext,
    build_multi_k_domains,
    build_slide_permutation_context,
    build_spatial_edges,
    compute_local_ring_evidence,
    compute_primary_source_evidence,
)
from .labeling import (
    assign_spot_labels,
    certify_primary_source_evidence,
    conditional_source_evidence,
    source_spot_maps,
)

logger = logging.getLogger("wand.train")


@dataclass
class SlideSupervisionData:
    """Keep a slide's niche cache, Correlation/Contrast contexts, spatial domains, and weak labels."""

    slide_id: str
    cache: SlideNicheCache
    target_genes: tuple[str, ...]
    contexts: dict[str, tuple[str, ...]]
    roles: dict[str, tuple[int, ...]]
    spot_labels: dict[str, pd.DataFrame]
    labels_by_k: dict[int, np.ndarray]


def sample_epoch_context(
    slide_id: str,
    target_gene: str,
    context_genes: Sequence[str],
    context_roles: Sequence[int],
    *,
    per_role: int,
    stable_per_role: int,
    epoch: int,
    seed: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Retain each role's ranked prefix and deterministically sample its remainder."""
    selected_genes: list[str] = []
    selected_roles: list[int] = []
    for role_id in (CONTEXT_ROLE_CORRELATION, CONTEXT_ROLE_CONTRAST):
        ordered = [gene for gene, role in zip(context_genes, context_roles) if role == role_id]
        effective_stable = min(len(ordered), min(stable_per_role, per_role))
        dynamic_budget = max(per_role - effective_stable, 0)
        if len(ordered) <= per_role or dynamic_budget == 0:
            selected = ordered[:per_role]
        else:
            dynamic = sorted(
                ordered[effective_stable:],
                key=lambda gene: (
                    int.from_bytes(sha256(
                        f"{seed}||{epoch}||{slide_id}||{target_gene}||{role_id}||{gene}".encode("utf-8")
                    ).digest()[:8], "big"),
                    gene,
                ),
            )
            selected = ordered[:effective_stable] + dynamic[:dynamic_budget]
        selected_genes.extend(selected)
        selected_roles.extend([role_id] * len(selected))
    return tuple(selected_genes), tuple(selected_roles)


def _cap_context_per_role(
    context_genes: Sequence[str], context_roles: Sequence[int], per_role: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    selected_genes: list[str] = []
    selected_roles: list[int] = []
    for role_id in (CONTEXT_ROLE_CORRELATION, CONTEXT_ROLE_CONTRAST):
        selected = [gene for gene, role in zip(context_genes, context_roles) if role == role_id][:per_role]
        selected_genes.extend(selected)
        selected_roles.extend([role_id] * len(selected))
    return tuple(selected_genes), tuple(selected_roles)


def _count_matrix(adata: ad.AnnData, layer: str) -> sparse.csr_matrix:
    observed = matrix_from_layer(adata, layer)
    validate_count_matrix(observed, label="Training matrix")
    matrix = sparse.csr_matrix(observed, dtype=np.float64)
    matrix.eliminate_zeros()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Training matrix contains small fractional values.*", category=UserWarning)
        validate_count_matrix(matrix, label="Training matrix")
    return matrix


def select_training_genes(
    adata: ad.AnnData,
    *,
    matrix_layer: str = "X",
    symbol_column: str | None = None,
    max_genes: int = 256,
    min_prevalence: float = 0.02,
    max_prevalence: float = 0.95,
) -> list[str]:
    """Rank expressed targets by log-CPM variance within a prevalence interval."""
    if max_genes < 1:
        raise ValueError("max_genes must be positive.")
    if not 0 <= min_prevalence <= max_prevalence <= 1:
        raise ValueError("Prevalence bounds must satisfy 0 <= min <= max <= 1.")
    matrix = _count_matrix(adata, matrix_layer)
    if adata.n_obs == 0 or adata.n_vars == 0:
        return []
    prevalence = np.asarray((matrix > 0).sum(axis=0)).ravel() / adata.n_obs
    normalized = matrix.multiply((1.0e4 / spot_library_size(matrix))[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.maximum(np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean**2, 0)
    eligible = np.flatnonzero(
        (prevalence > 0) & (prevalence >= min_prevalence)
        & (prevalence <= max_prevalence) & (variance > 0)
    )
    ranked = eligible[np.argsort(-variance[eligible], kind="stable")]
    names = gene_names(adata, symbol_column=symbol_column)
    return list(dict.fromkeys(canonical_symbol(names[i]) for i in ranked))[:max_genes]


def _validate_supervision_options(
    context: ContextConfig, supervision: SupervisionConfig, *,
    domain_column: str | Sequence[str] | None = None,
    labels_by_k: Mapping[int, np.ndarray] | None = None,
) -> None:
    if domain_column is not None and labels_by_k is not None:
        raise ValueError("Provide either domain_column or labels_by_k, not both.")
    if supervision.domain_method not in {"multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"}:
        raise ValueError(f"Unsupported domain_method: {supervision.domain_method!r}.")
    try:
        banksy_lambda = float(supervision.banksy_lambda)
    except (TypeError, ValueError) as error:
        raise ValueError("banksy_lambda must be finite and in [0, 1].") from error
    if not np.isfinite(banksy_lambda) or not 0 <= banksy_lambda <= 1:
        raise ValueError("banksy_lambda must be finite and in [0, 1].")
    resolutions = supervision.domain_resolutions
    if resolutions is not None:
        if supervision.domain_method != "spatial_leiden":
            raise ValueError("domain_resolutions is only supported when domain_method='spatial_leiden'.")
        resolution_values = (resolutions,) if isinstance(resolutions, Real) else resolutions
        try:
            resolution_values = tuple(resolution_values)
        except TypeError as error:
            raise ValueError("domain_resolutions must contain finite positive numbers.") from error
        if not resolution_values or any(
            isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0 for value in resolution_values
        ):
            raise ValueError("domain_resolutions must contain finite positive numbers.")
    k_values = supervision.k_values
    counts = (k_values,) if isinstance(k_values, Integral) else k_values
    try:
        counts = tuple(counts)
    except TypeError as error:
        raise ValueError("k_values must contain positive integers.") from error
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in counts):
        raise ValueError("k_values must contain positive integers.")
    if not counts and resolutions is None and domain_column is None and labels_by_k is None:
        raise ValueError("k_values must contain at least one positive integer.")
    if len(context.ring_ks) != 4 or any(k < 1 for k in context.ring_ks):
        raise ValueError("ring_ks must contain four positive neighborhood sizes.")
    if not 0 <= supervision.active_tissue_quantile <= 1:
        raise ValueError("active_tissue_quantile must be in [0, 1].")
    if not 0 <= supervision.q_low <= supervision.q_mid <= supervision.q_hi <= 1:
        raise ValueError("Expression quantiles must satisfy 0 <= low <= mid <= hi <= 1.")


def _resolve_target_genes(
    adata: ad.AnnData, names: Sequence[str], genes: Sequence[str] | None,
    *, max_genes: int, matrix_layer: str, symbol_column: str | None,
) -> tuple[tuple[str, ...], dict[str, int]]:
    name_to_index: dict[str, int] = {}
    for index, name in enumerate(names):
        name_to_index.setdefault(canonical_symbol(name), index)
    for index, name in enumerate(names):
        name_to_index.setdefault(strip_species_prefix(name), index)
    requested = list(genes) if genes is not None else select_training_genes(
        adata, matrix_layer=matrix_layer, symbol_column=symbol_column, max_genes=max_genes
    )
    targets = []
    missing = []
    for gene in requested:
        target_index = name_to_index.get(canonical_symbol(gene))
        if target_index is None:
            target_index = name_to_index.get(strip_species_prefix(gene))
        if target_index is not None:
            targets.append(canonical_symbol(names[target_index]))
        else:
            missing.append(str(gene))
    if genes is not None and missing:
        logger.warning(
            "Skipping %d requested target genes absent from the slide: %s",
            len(missing), ", ".join(missing[:10]),
        )
    return tuple(dict.fromkeys(targets)), name_to_index


def _resolve_target_contexts(
    adata: ad.AnnData, targets: Sequence[str], names: Sequence[str],
    name_to_index: Mapping[str, int], *, contexts: Mapping[str, Sequence[str]] | None,
    roles: Mapping[str, Sequence[int]] | None, matrix_layer: str,
    symbol_column: str | None, context: ContextConfig, context_pool_per_role: int | None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[int, ...]]]:
    if (contexts is None) != (roles is None):
        raise ValueError("Provide contexts and roles together.")
    if contexts is None or roles is None:
        selected_contexts, selected_roles = select_context_genes(
            adata, targets, matrix_layer=matrix_layer, symbol_column=symbol_column,
            per_role=max(context.per_role, int(context_pool_per_role)) if context_pool_per_role is not None else context.per_role,
            config=context,
        ) if adata.n_obs else ({}, {})
    else:
        def resolve_name(gene: str) -> str:
            """Resolve a context gene to its canonical slide vocabulary entry."""
            index = name_to_index.get(canonical_symbol(gene), name_to_index.get(strip_species_prefix(gene)))
            return canonical_symbol(names[index] if index is not None else gene)

        selected_contexts = {
            resolve_name(gene): tuple(resolve_name(value) for value in values)
            for gene, values in contexts.items()
        }
        selected_roles = {
            resolve_name(gene): tuple(map(int, values)) for gene, values in roles.items()
        }
    for gene in targets:
        selected_contexts.setdefault(gene, ())
        selected_roles.setdefault(gene, ())
        if len(selected_contexts[gene]) != len(selected_roles[gene]):
            raise ValueError("Context genes and roles must have equal lengths for each target.")
        if any(role not in (CONTEXT_ROLE_CORRELATION, CONTEXT_ROLE_CONTRAST) for role in selected_roles[gene]):
            raise ValueError("Context roles must be correlation (1) or contrast (2).")
    return selected_contexts, selected_roles


def _resolve_domain_partitions(
    adata: ad.AnnData, matrix: sparse.csr_matrix, coords: np.ndarray,
    *, domain_column: str | Sequence[str] | None, labels_by_k: Mapping[int, np.ndarray] | None,
    context: ContextConfig, supervision: SupervisionConfig, random_state: int,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    valid = np.ones(adata.n_obs, dtype=bool)
    if domain_column is not None and labels_by_k is not None:
        raise ValueError("Provide either domain_column or labels_by_k, not both.")
    if domain_column is not None:
        columns = [domain_column] if isinstance(domain_column, str) else list(domain_column)
        if not columns or any(not isinstance(column, str) for column in columns):
            raise ValueError("domain_column must be a column name or a non-empty sequence of column names.")
        missing = [column for column in columns if column not in adata.obs]
        if missing:
            raise KeyError(
                f"Missing domain column(s): {missing!r}. "
                f"Available adata.obs columns: {list(adata.obs.columns[:20])!r}."
            )
        normalized = []
        for column in columns:
            domains = adata.obs[column]
            stripped = domains.astype(str).str.strip()
            valid &= domains.notna().to_numpy() & stripped.ne("").to_numpy()
            normalized.append(stripped.to_numpy())
        partitions = {}
        for column, domains in zip(columns, normalized):
            n_unique = len(np.unique(domains[valid]))
            if n_unique < 2:
                raise ValueError(
                    f"Domain column {column!r} must contain at least two non-missing domains (found {n_unique})."
                )
            key = n_unique
            while key in partitions:
                key += 1
            labels = np.full(adata.n_obs, "__unassigned__", dtype=object)
            labels[valid] = domains[valid]
            partitions[key] = labels
    elif labels_by_k is not None:
        partitions = {int(k): np.asarray(values) for k, values in labels_by_k.items()}
        for labels in partitions.values():
            if labels.shape != (adata.n_obs,):
                raise ValueError("Each domain partition must contain one label per spot.")
            valid &= pd.notna(labels) & (np.char.str_len(labels.astype(str)) > 0)
    else:
        partitions = build_multi_k_domains(
            matrix, coords, k_values=supervision.k_values,
            ring_ks=context.ring_ks, random_state=random_state,
            method=supervision.domain_method, resolutions=supervision.domain_resolutions,
            banksy_lambda=supervision.banksy_lambda,
        )
    if not partitions:
        raise ValueError("At least one domain partition is required.")
    return partitions, valid


def _label_target_gene(
    expression: np.ndarray, *, gene: str, partitions: dict[int, np.ndarray],
    permutation: SlidePermutationContext, edges: np.ndarray,
    local_neighbors: np.ndarray, meso_neighbors: np.ndarray, active: np.ndarray,
    valid: np.ndarray, supervision: SupervisionConfig, slide_id: str,
    random_state: int, allow_uncertified: bool,
) -> pd.DataFrame | None:
    nonzero = expression[valid & (expression > 0)]
    if not nonzero.size:
        return None
    primary = certify_primary_source_evidence(compute_primary_source_evidence(
        expression, partitions, permutation, edges, slide_id=slide_id,
        gene_id=gene, min_domain_spots=supervision.min_domain_spots,
        random_state=random_state, domain_valid_mask=valid,
    ), config=supervision)
    conditional = conditional_source_evidence(
        expression, partitions, permutation, primary, slide_id=slide_id,
        gene_id=gene, domain_valid_mask=valid, config=supervision,
    )
    local_ring = compute_local_ring_evidence(
        expression, partitions, permutation, edges, local_neighbors,
        slide_id=slide_id, gene_id=gene, min_domain_spots=supervision.min_domain_spots,
        min_lcf=supervision.min_lcf, random_state=random_state, domain_valid_mask=valid,
    )
    routes = source_spot_maps(primary, conditional, local_ring, partitions, len(expression), config=supervision)
    routes = {key: values & valid for key, values in routes.items()}
    if not allow_uncertified and not any(values.any() for values in routes.values()):
        return None
    low, mid, high = np.quantile(nonzero, (supervision.q_low, supervision.q_mid, supervision.q_hi))
    frame = assign_spot_labels(
        routes=routes, expression=expression,
        local_expression=expression[local_neighbors].mean(axis=1) if local_neighbors.shape[1] else np.zeros_like(expression),
        meso_expression=expression[meso_neighbors].mean(axis=1) if meso_neighbors.shape[1] else np.zeros_like(expression),
        active_tissue=active, edges=edges, q_low=float(low), q_mid=float(mid),
        q_hi=float(high), config=supervision,
    )
    frame.loc[~valid, "label"] = "candidate"
    frame.loc[~valid, frame.columns != "label"] = 0
    frame["class_mask"] = valid.astype(np.float32)
    frame["hard_supervision_mask"] = valid.astype(np.float32)
    frame["uncertainty_mask"] = valid.astype(np.float32)
    return frame


def _prepare_target_labels(
    matrix: sparse.csr_matrix, coords: np.ndarray, targets: Sequence[str],
    name_to_index: Mapping[str, int], partitions: dict[int, np.ndarray], valid: np.ndarray,
    *, slide_id: str, context: ContextConfig, supervision: SupervisionConfig,
    random_state: int, allow_uncertified: bool,
) -> dict[str, pd.DataFrame]:
    edges = build_spatial_edges(coords, k=context.neighbors)
    permutation = build_slide_permutation_context(
        coords, block_size=supervision.block_size,
        n_permutations=supervision.n_permutations,
        n_bootstrap=supervision.n_bootstrap, random_state=random_state,
    )
    detected_genes = np.asarray((matrix > 0).sum(axis=1)).ravel()
    active = detected_genes >= np.quantile(detected_genes, supervision.active_tissue_quantile) if matrix.shape[0] else valid.copy()
    active &= valid
    local_neighbors = deterministic_knn_indices(coords, context.ring_ks[0])
    meso_neighbors = deterministic_knn_indices(coords, context.ring_ks[2])
    spot_labels: dict[str, pd.DataFrame] = {}
    libsize = spot_library_size(matrix)
    for gene in targets:
        index = name_to_index.get(canonical_symbol(gene))
        if index is None:
            index = name_to_index[strip_species_prefix(gene)]
        expression = log_cpm_columns(matrix, [index], libsize).ravel()
        frame = _label_target_gene(
            expression, gene=gene, partitions=partitions, permutation=permutation,
            edges=edges, local_neighbors=local_neighbors, meso_neighbors=meso_neighbors,
            active=active, valid=valid, supervision=supervision, slide_id=slide_id,
            random_state=random_state, allow_uncertified=allow_uncertified,
        )
        if frame is not None:
            spot_labels[gene] = frame
    return spot_labels


def prepare_slide_supervision(
    adata: ad.AnnData,
    *,
    slide_id: str = "slide",
    genes: Sequence[str] | None = None,
    max_genes: int = 128,
    matrix_layer: str = "X",
    symbol_column: str | None = None,
    domain_column: str | Sequence[str] | None = None,
    labels_by_k: Mapping[int, np.ndarray] | None = None,
    contexts: Mapping[str, Sequence[str]] | None = None,
    roles: Mapping[str, Sequence[int]] | None = None,
    gene_identity_store: GeneIdentityStore | None = None,
    context_config: ContextConfig | None = None,
    context_pool_per_role: int | None = None,
    supervision_config: SupervisionConfig | None = None,
    random_state: int = 42,
    allow_uncertified: bool = False,
) -> SlideSupervisionData:
    """Generate source evidence and spot labels from a raw spatial AnnData slide.

    Domain-column missing values abstain from all supervision. Targets without valid
    context genes are excluded. Candidates remain uncertainty-class examples;
    allowing uncertified genes does not create sources.
    """
    context = context_config or ContextConfig()
    supervision = supervision_config or SupervisionConfig()
    _validate_supervision_options(context, supervision, domain_column=domain_column, labels_by_k=labels_by_k)
    matrix = _count_matrix(adata, matrix_layer)
    coords = validate_coordinates(coordinates(adata), n_obs=adata.n_obs)
    names = gene_names(adata, symbol_column=symbol_column)
    canonical_names = pd.Index([canonical_symbol(name) for name in names])
    duplicate_count = int(canonical_names.duplicated().sum())
    if duplicate_count:
        duplicates = canonical_names[canonical_names.duplicated()].unique().tolist()[:10]
        message = (
            f"Found {duplicate_count} duplicate canonical gene names (examples: {duplicates!r}). "
            "The first occurrence is used. Consider var_names_make_unique()."
        )
        logger.warning(message)
        warnings.warn(message, UserWarning, stacklevel=2)
    partitions, valid = _resolve_domain_partitions(
        adata, matrix, coords, domain_column=domain_column, labels_by_k=labels_by_k,
        context=context, supervision=supervision, random_state=random_state,
    )
    targets, name_to_index = _resolve_target_genes(
        adata, names, genes, max_genes=max_genes, matrix_layer=matrix_layer, symbol_column=symbol_column,
    )
    selected_contexts, selected_roles = _resolve_target_contexts(
        adata, targets, names, name_to_index, contexts=contexts, roles=roles,
        matrix_layer=matrix_layer, symbol_column=symbol_column, context=context,
        context_pool_per_role=context_pool_per_role,
    )
    candidates = tuple(dict.fromkeys(value for gene in targets for value in selected_contexts[gene]))
    cache = build_niche_cache(
        matrix, names, coords, gene_identity_store=gene_identity_store,
        candidate_genes=candidates, config=context,
    )
    eligible_targets = tuple(
        gene for gene in targets
        if bool(cache._target_context(
            gene, *_cap_context_per_role(selected_contexts[gene], selected_roles[gene], context.per_role)
        )[3].any())
    )
    spot_labels = _prepare_target_labels(
        matrix, coords, eligible_targets, name_to_index, partitions, valid, slide_id=slide_id,
        context=context, supervision=supervision, random_state=random_state,
        allow_uncertified=allow_uncertified,
    )
    trained = tuple(spot_labels)
    return SlideSupervisionData(
        str(slide_id), cache, trained,
        {gene: selected_contexts[gene] for gene in trained},
        {gene: selected_roles[gene] for gene in trained}, spot_labels, partitions,
    )


class SupervisionBatchLoader:
    """Sample cached inputs lazily, reshuffling reproducibly for each epoch.

    Batches contain one slide and target at a time, avoiding materialized niche
    features for every spot-gene pair. Missing domain annotations are excluded.
    """

    def __init__(
        self, slides: Sequence[SlideSupervisionData], *, batch_size: int = 256,
        shuffle: bool = True, seed: int | None = None,
        per_role: int | None = None, context_resampling: bool = False,
        context_stable_per_role: int = 16, resampling_seed: int | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        self.per_role = per_role
        self.context_resampling = context_resampling
        self.context_stable_per_role = context_stable_per_role
        self.resampling_seed = 0 if resampling_seed is None else int(resampling_seed)
        self._epoch = 0
        self._groups: list[tuple[SlideSupervisionData, str, np.ndarray]] = []
        for slide in slides:
            for gene in slide.target_genes:
                frame = slide.spot_labels[gene]
                indices = np.flatnonzero(frame["class_mask"].to_numpy() > 0) if "class_mask" in frame else np.arange(len(frame))
                if indices.size:
                    self._groups.append((slide, gene, indices))
        self.n_samples = sum(len(indices) for _, _, indices in self._groups)

    def __len__(self) -> int:
        return sum((len(indices) + self.batch_size - 1) // self.batch_size for _, _, indices in self._groups)

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        epoch = self._epoch
        self._epoch += 1
        return self._iter_epoch(epoch)

    def _iter_epoch(self, epoch: int) -> Iterator[dict[str, np.ndarray]]:
        group_order = np.arange(len(self._groups))
        if self.shuffle:
            self._rng.shuffle(group_order)
        for group_index in group_order:
            slide, gene, indices = self._groups[group_index]
            order = self._rng.permutation(indices) if self.shuffle else indices
            frame = slide.spot_labels[gene]
            active_genes, active_roles = slide.contexts[gene], slide.roles[gene]
            if self.context_resampling:
                active_genes, active_roles = sample_epoch_context(
                    slide.slide_id, gene, active_genes, active_roles,
                    per_role=self.per_role if self.per_role is not None else slide.cache.context_gene_count // 2,
                    stable_per_role=self.context_stable_per_role, epoch=epoch,
                    seed=self.resampling_seed,
                )
            elif self.per_role is not None:
                active_genes, active_roles = _cap_context_per_role(active_genes, active_roles, self.per_role)
            for start in range(0, len(order), self.batch_size):
                selected = order[start : start + self.batch_size]
                batch = slide.cache.batch_sample(
                    selected, gene, context_genes=active_genes, context_roles=active_roles
                )
                labels = frame.iloc[selected]
                batch.update({column: labels[column].to_numpy(dtype=np.float32) for column in labels if column != "label"})
                batch["label_class"] = np.asarray([
                    LABEL_TO_CLASS["uncertain" if value == "candidate" else value]
                    for value in labels["label"]
                ], dtype=np.int64)
                batch["sample_weight"] = np.ones(len(selected), dtype=np.float32)
                yield batch


def iter_supervision_batches(
    slides: Sequence[SlideSupervisionData], *, batch_size: int = 256,
    shuffle: bool = True, seed: int | None = None,
    per_role: int | None = None, context_resampling: bool = False,
    context_stable_per_role: int = 16, resampling_seed: int | None = None,
) -> SupervisionBatchLoader:
    """Return a reusable loader for prepared slides without expanding niche tensors."""
    return SupervisionBatchLoader(
        slides, batch_size=batch_size, shuffle=shuffle, seed=seed,
        per_role=per_role, context_resampling=context_resampling,
        context_stable_per_role=context_stable_per_role, resampling_seed=resampling_seed,
    )
