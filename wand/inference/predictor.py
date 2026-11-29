"""Frozen-checkpoint inference with Correlation and Contrast context genes."""

from __future__ import annotations

import csv
from collections import Counter
import logging
from pathlib import Path
import time
from typing import Mapping, Sequence
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from ..config import AdjustmentConfig, ContextConfig
from ..constants import CONTEXT_ROLE_CONTRAST, CONTEXT_ROLE_CORRELATION
from ..data import (
    GeneIdentityStore,
    SlideNicheCache,
    build_niche_cache,
    canonical_symbol,
    coordinates,
    gene_names,
    matrix_from_layer,
    resolve_path,
    select_context_genes,
)
from ..model import load_model_checkpoint, resolve_device
from ..data.io import validate_count_matrix
from .export import build_adjusted_adata

logger = logging.getLogger("wand.inference")

_SCORE_KEYS = (
    "C_exist",
    "C_local",
    "C_meso",
    "P_hard_negative",
    "P_negative",
    "uncertainty",
)

_NEUTRAL_SCORES: dict[str, float] = {
    "C_exist": 1.0,
    "C_local": 1.0,
    "C_meso": 1.0,
    "P_hard_negative": 0.0,
    "P_negative": 0.0,
    "uncertainty": 1.0,
}


def _validate_inference_matrix(matrix, *, label: str) -> None:
    validate_count_matrix(matrix, label=label)


def _target_gene_totals(
    adata: ad.AnnData, genes: Sequence[str], matrix_layer: str,
    symbol_column: str | None = None,
) -> np.ndarray:
    lookup: dict[str, int] = {}
    for index, gene in enumerate(gene_names(adata, symbol_column=symbol_column)):
        lookup.setdefault(canonical_symbol(gene), index)
    missing = [str(gene) for gene in genes if canonical_symbol(gene) not in lookup]
    if missing:
        raise KeyError(f"Missing target genes in adata: {missing[:10]}.")
    indices = [lookup[canonical_symbol(gene)] for gene in genes]
    matrix = matrix_from_layer(adata, matrix_layer)
    return np.asarray(matrix[:, indices].sum(axis=0)).ravel()


def _align_context_adata(adata: ad.AnnData, context_adata: ad.AnnData) -> ad.AnnData:
    """Validate context spot identities and align them to the target spot order."""
    if not adata.obs_names.is_unique or not context_adata.obs_names.is_unique:
        raise ValueError(
            "adata.obs_names and context_adata.obs_names must be unique for unambiguous spot alignment."
        )
    missing = adata.obs_names.difference(context_adata.obs_names)
    if len(missing):
        raise ValueError(f"context_adata is missing {len(missing)} spots from adata.obs_names.")
    if not context_adata.obs_names.equals(adata.obs_names):
        return context_adata[adata.obs_names]
    return context_adata


def load_context_map(
    path: str | Path,
    slide_id: str,
    genes: Sequence[str] | set[str],
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[int, ...]]]:
    """Read contexts and roles, returning empty tuples for targets without rows.

    A header-only CSV represents empty contexts for every requested target.
    A nonempty CSV must contain the requested slide ID.
    Role names are case-insensitive: correlation or contrast.
    """
    target_set = {canonical_symbol(gene) for gene in genes}
    role_lookup = {
        "correlation": CONTEXT_ROLE_CORRELATION,
        "contrast": CONTEXT_ROLE_CONTRAST,
    }
    contexts: dict[str, list[str]] = {gene: [] for gene in target_set}
    roles: dict[str, list[int]] = {gene: [] for gene in target_set}
    has_rows = False
    has_slide = False
    for chunk in pd.read_csv(
        path,
        usecols=["slide_id", "target_gene", "context_gene", "context_role"],
        dtype="string",
        chunksize=250000,
    ):
        has_rows |= not chunk.empty
        slide_matches = chunk.slide_id.eq(str(slide_id))
        has_slide |= bool(slide_matches.any())
        selected = chunk.loc[slide_matches & chunk.target_gene.map(canonical_symbol).isin(target_set)]
        for row in selected.itertuples(index=False):
            gene = canonical_symbol(row.target_gene)
            role_id = role_lookup[str(row.context_role).casefold()]
            contexts.setdefault(gene, []).append(canonical_symbol(row.context_gene))
            roles.setdefault(gene, []).append(role_id)
    if has_rows and not has_slide:
        raise KeyError(f"No context rows found for slide_id={slide_id!r}.")
    return (
        {key: tuple(value) for key, value in contexts.items()},
        {key: tuple(value) for key, value in roles.items()},
    )


def save_context_map(
    path: str | Path,
    slide_id: str,
    contexts: Mapping[str, Sequence[str]],
    roles: Mapping[str, Sequence[int]],
) -> Path:
    """Write ordered context genes with correlation/contrast role names to CSV."""
    role_names = {CONTEXT_ROLE_CORRELATION: "correlation", CONTEXT_ROLE_CONTRAST: "contrast"}
    rows: list[tuple[str, str, str, str]] = []
    for target_gene, context_genes in contexts.items():
        context_roles = roles[target_gene]
        if len(context_genes) != len(context_roles):
            raise ValueError("Context genes and roles must have equal lengths for each target.")
        for context_gene, role_id in zip(context_genes, context_roles):
            if int(role_id) not in role_names:
                raise ValueError(f"Unsupported context role: {role_id}")
            rows.append(
                (
                    str(slide_id),
                    canonical_symbol(target_gene),
                    canonical_symbol(context_gene),
                    role_names[int(role_id)],
                )
            )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("slide_id", "target_gene", "context_gene", "context_role"))
        writer.writerows(rows)
    return destination


class WANDPredictor:
    """High-level inference interface for WAND denoising."""

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        vocabulary: str | Path | None = None,
        species: str | None = None,
        device: str = "auto",
    ) -> None:
        checkpoint_path = Path(checkpoint)
        self.device = resolve_device(device)
        self.model, payload = load_model_checkpoint(checkpoint_path, device=self.device)
        self.model.eval()
        self.config = payload["config"]
        if vocabulary is None:
            vocabulary = resolve_path(self.config["gene_vocabulary"], checkpoint_path.parent)
        self.identity = GeneIdentityStore.from_json(vocabulary, species=species)
        self.context_gene_count = int(self.config["context_gene_count"])

    def build_niche_cache(
        self,
        *,
        h5ad_path: str | Path | None = None,
        adata: ad.AnnData | None = None,
        contexts: Mapping[str, Sequence[str]],
        matrix_layer: str = "X",
        symbol_column: str | None = None,
        context_config: ContextConfig | None = None,
    ) -> SlideNicheCache:
        """Build a five-scale cache using the checkpoint's context width."""
        if (h5ad_path is None) == (adata is None):
            raise ValueError("Provide exactly one of `h5ad_path` or `adata`.")
        close_after = adata is None
        source = ad.read_h5ad(h5ad_path, backed="r") if adata is None else adata
        try:
            raw_mat = matrix_from_layer(source, matrix_layer)
            raw_mat = raw_mat[:] if close_after else raw_mat
            _validate_inference_matrix(raw_mat, label="Context matrix")
            matrix = sparse.csr_matrix(raw_mat, dtype=np.float32)
            candidates = tuple(
                dict.fromkeys(gene for values in contexts.values() for gene in values)
            )
            return build_niche_cache(
                matrix,
                gene_names(source, symbol_column=symbol_column),
                coordinates(source),
                context_gene_count=self.context_gene_count,
                gene_identity_store=self.identity,
                candidate_genes=candidates,
                config=context_config,
            )
        finally:
            if close_after:
                source.file.close()

    @torch.no_grad()
    def predict_gene(
        self,
        *,
        cache: SlideNicheCache,
        gene: str,
        context_genes: Sequence[str],
        context_roles: Sequence[int],
        spots: Sequence[int] | np.ndarray,
        batch_size: int = 1024,
    ) -> dict[str, np.ndarray]:
        """Predict the six score heads for one gene over the requested spot batches.

        Returns neutral passthrough scores (zero count attenuation) without running
        model inference when no valid context genes remain for the target gene.
        """
        selected = np.asarray(spots, dtype=np.int64)
        _, _, _, context_mask, _ = cache._target_context(gene, context_genes, context_roles)
        if not bool(context_mask.any()):
            return {
                key: np.full((len(selected),), _NEUTRAL_SCORES[key], dtype=np.float32)
                for key in _SCORE_KEYS
            }
        outputs: dict[str, list[torch.Tensor]] = {key: [] for key in _SCORE_KEYS}
        for start in range(0, len(selected), int(batch_size)):
            stop = min(start + int(batch_size), len(selected))
            sampled = cache.batch_sample(
                selected[start:stop],
                gene,
                context_genes=context_genes,
                context_roles=context_roles,
            )
            tensors = {key: torch.as_tensor(value, device=self.device) for key, value in sampled.items()}
            result = self.model(
                tensors["context_features"],
                tensors["context_gene_ids"],
                tensors["target_gene_id"],
                tensors["context_mask"],
                tensors["context_role_ids"],
            )
            values = {
                "C_exist": result["C_exist"],
                "C_local": result["C_local"],
                "C_meso": result["C_meso"],
                "P_hard_negative": result["P_hard_negative"],
                "P_negative": torch.softmax(result["class_logits"], dim=-1)[:, 1],
                "uncertainty": result["uncertainty"],
            }
            for key, value in values.items():
                outputs[key].append(value.detach().float().cpu())
        return {
            key: (torch.cat(parts).numpy() if parts else np.empty((0,), dtype=np.float32))
            for key, parts in outputs.items()
        }

    def denoise_adata(
        self,
        adata: ad.AnnData,
        *,
        genes: Sequence[str],
        matrix_layer: str = "X",
        context_adata: ad.AnnData | None = None,
        context_layer: str | None = None,
        contexts: Mapping[str, Sequence[str]] | None = None,
        roles: Mapping[str, Sequence[int]] | None = None,
        per_role: int | None = None,
        batch_size: int = 256,
        context_config: ContextConfig | None = None,
        adjustment_config: AdjustmentConfig | None = None,
        skip_zero_genes: bool = True,
        symbol_column: str | None = None,
    ) -> tuple[ad.AnnData, dict[str, np.ndarray]]:
        """Denoise requested genes, optionally skipping targets with zero raw totals."""
        started = time.perf_counter()
        if (contexts is None) != (roles is None):
            raise ValueError("Provide contexts and roles together.")
        feature_adata = _align_context_adata(adata, context_adata) if context_adata is not None else adata
        feature_layer = context_layer or matrix_layer
        target_matrix = matrix_from_layer(adata, matrix_layer)
        _validate_inference_matrix(target_matrix, label="Target matrix")
        if context_adata is not None or feature_layer != matrix_layer:
            _validate_inference_matrix(
                matrix_from_layer(feature_adata, feature_layer), label="Context matrix"
            )
        sources = (adata,) if feature_adata is adata else (adata, feature_adata)
        duplicates: Counter[str] = Counter()
        for source in sources:
            frequencies = Counter(map(canonical_symbol, gene_names(source, symbol_column=symbol_column)))
            duplicates.update({gene: count - 1 for gene, count in frequencies.items() if count > 1})
        if duplicates:
            message = (
                f"Found {sum(duplicates.values())} duplicate canonical gene names "
                f"(examples: {list(duplicates)[:10]}); the first occurrence is used. "
                "Consider var_names_make_unique() and unique symbols in the symbol column."
            )
            logger.warning(message)
            warnings.warn(message, UserWarning, stacklevel=2)
        totals = _target_gene_totals(adata, genes, matrix_layer, symbol_column=symbol_column)
        zero_genes = totals == 0.0 if skip_zero_genes else np.zeros(len(genes), dtype=bool)
        expressed_genes = [gene for gene, skip in zip(genes, zero_genes) if not skip]
        if expressed_genes:
            feature_matrix = matrix_from_layer(feature_adata, feature_layer)
            feature_totals = np.asarray(feature_matrix.sum(axis=0)).ravel()
            feature_names = gene_names(feature_adata, symbol_column=symbol_column)
            if not any(
                self.identity.encode(gene) != 0
                for gene, total in zip(feature_names, feature_totals) if total > 0
            ):
                message = (
                    "No expressed slide genes match the checkpoint vocabulary. Check gene naming, "
                    "--symbol-column, --species, or --adapt-vocabulary."
                )
                logger.warning(message)
                warnings.warn(message, UserWarning, stacklevel=2)
        logger.info("Starting inference for %d genes across %d spots.", len(genes), adata.n_obs)
        if zero_genes.any():
            logger.info("Skipping %d all-zero genes.", int(zero_genes.sum()))
        if expressed_genes and (contexts is None or roles is None):
            contexts, roles = select_context_genes(
                feature_adata,
                expressed_genes,
                matrix_layer=feature_layer,
                per_role=per_role,
                config=context_config,
                symbol_column=symbol_column,
            )
        contexts = {} if contexts is None else contexts
        roles = {} if roles is None else roles
        cache = self.build_niche_cache(
            adata=feature_adata,
            contexts=contexts,
            matrix_layer=feature_layer,
            context_config=context_config,
            symbol_column=symbol_column,
        ) if expressed_genes else None
        columns: dict[str, list[np.ndarray]] = {key: [] for key in _SCORE_KEYS}
        spots = np.arange(adata.n_obs)
        completed = 0
        passthrough_genes = 0
        for display, skip in zip(genes, zero_genes):
            if skip:
                encoded = {key: np.zeros((adata.n_obs,), dtype=np.float32) for key in _SCORE_KEYS}
            else:
                assert cache is not None
                gene = canonical_symbol(display)
                gene_contexts = contexts.get(gene, ())
                gene_roles = roles.get(gene, ())
                _, _, _, context_mask, _ = cache._target_context(gene, gene_contexts, gene_roles)
                if not bool(context_mask.any()):
                    passthrough_genes += 1
                encoded = self.predict_gene(
                    cache=cache,
                    gene=gene,
                    context_genes=gene_contexts,
                    context_roles=gene_roles,
                    spots=spots,
                    batch_size=batch_size,
                )
                completed += 1
                if len(expressed_genes) >= 10 and completed % 10 == 0:
                    logger.info("Inference progress: %d/%d expressed genes.", completed, len(expressed_genes))
            for key in _SCORE_KEYS:
                columns[key].append(encoded[key])
        if passthrough_genes:
            logger.warning(
                "Retained raw counts without attenuation for %d expressed genes with no valid context genes.",
                passthrough_genes,
            )
        scores = {
            key: np.stack(values, axis=1) if values else np.zeros((adata.n_obs, 0), dtype=np.float32)
            for key, values in columns.items()
        }
        adjusted = build_adjusted_adata(
            adata,
            genes=genes,
            niche_outputs=scores,
            matrix_layer=matrix_layer,
            adjustment_config=adjustment_config,
            symbol_column=symbol_column,
        )
        logger.info("Completed inference for %d genes in %.2f seconds.", len(genes), time.perf_counter() - started)
        return adjusted, scores
