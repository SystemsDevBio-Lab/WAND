"""Source-domain certification and spot-level weak-supervision label assignment."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from ..config import SupervisionConfig
from .evidence import (
    SlidePermutationContext,
    _grouped_bh,
    _route_matrix,
    _single_round_conditional_source_evidence,
)
from .topology import _graph_distance_to_mask, _structured_join_membership


def certify_source_evidence(
    evidence: pd.DataFrame,
    *,
    alpha: float,
    route: str,
) -> pd.DataFrame:
    """Certify amount or structured enrichment after grouped BH correction."""
    result = evidence.copy().reset_index(drop=True)
    for family in ("amount", "prevalence", "join"):
        result[f"q_{family}_bh_{route}"] = _grouped_bh(result, f"p_{family}")

    delta_mean = result["delta_mean"].to_numpy(dtype=np.float64)
    delta_prevalence = result["delta_prevalence"].to_numpy(dtype=np.float64)
    amount = (delta_mean > 0.0) & (result[f"q_amount_bh_{route}"].to_numpy() <= float(alpha))
    structured = (
        (delta_prevalence > 0.0)
        & (result[f"q_prevalence_bh_{route}"].to_numpy() <= float(alpha))
        & (result[f"q_join_bh_{route}"].to_numpy() <= float(alpha))
    )
    result[f"source_amount_{route}"] = amount.astype(bool)
    result[f"source_structure_{route}"] = structured.astype(bool)
    result[f"source_certified_{route}"] = (amount | structured).astype(bool)
    return result


def certify_primary_source_evidence(
    evidence: pd.DataFrame,
    *,
    alpha: float | None = None,
    config: SupervisionConfig | None = None,
) -> pd.DataFrame:
    """Certify primary source domains at the configured significance threshold."""
    config = config or SupervisionConfig()
    alpha = config.alpha if alpha is None else alpha
    return certify_source_evidence(evidence, alpha=alpha, route="primary")


def conditional_source_evidence(
    expression: np.ndarray,
    labels_by_k: Mapping[int, np.ndarray],
    permutation_context: SlidePermutationContext,
    primary_evidence: pd.DataFrame,
    *,
    slide_id: str,
    gene_id: str,
    alpha: float | None = None,
    min_domain_spots: int | None = None,
    domain_valid_mask: np.ndarray | None = None,
    config: SupervisionConfig | None = None,
) -> pd.DataFrame:
    """Test remaining domains after removing certified primary sources once."""
    config = config or SupervisionConfig()
    alpha = config.alpha if alpha is None else alpha
    min_domain_spots = config.min_domain_spots if min_domain_spots is None else min_domain_spots
    conditional = _single_round_conditional_source_evidence(
        expression,
        labels_by_k,
        permutation_context,
        primary_evidence,
        slide_id=slide_id,
        gene_id=gene_id,
        min_domain_spots=min_domain_spots,
        domain_valid_mask=domain_valid_mask,
    )
    if conditional.empty:
        return conditional
    return certify_source_evidence(conditional, alpha=alpha, route="conditional")


def _consensus(matrix: np.ndarray, *, fraction: float) -> np.ndarray:
    values = np.asarray(matrix, dtype=bool)
    vote = values.sum(axis=0).astype(np.float32) / max(int(values.shape[0]), 1)
    return vote + np.finfo(np.float32).eps >= float(fraction)


def source_spot_maps(
    primary_evidence: pd.DataFrame,
    conditional_evidence: pd.DataFrame,
    local_ring_evidence: pd.DataFrame,
    labels_by_k: Mapping[int, np.ndarray],
    n_spots: int,
    *,
    global_source_fraction: float | None = None,
    local_structure_fraction: float | None = None,
    config: SupervisionConfig | None = None,
) -> dict[str, np.ndarray]:
    """Project certified domains to spots using single-K support or consensus."""
    config = config or SupervisionConfig()
    if global_source_fraction is None:
        global_source_fraction = config.global_source_fraction
    if local_structure_fraction is None:
        local_structure_fraction = config.local_structure_fraction
    primary = _route_matrix(primary_evidence, "source_certified_primary", labels_by_k, n_spots)
    conditional = _route_matrix(
        conditional_evidence, "source_certified_conditional", labels_by_k, n_spots
    )
    local_ring = _route_matrix(
        local_ring_evidence, "local_ring_source_certified", labels_by_k, n_spots
    )

    if len(labels_by_k) == 1:
        return {
            "global_source": primary[0] | conditional[0],
            "local_structure": local_ring[0],
        }

    return {
        "global_source": _consensus(primary | conditional, fraction=global_source_fraction),
        "local_structure": _consensus(local_ring, fraction=local_structure_fraction),
    }


def assign_spot_labels(
    *,
    routes: Mapping[str, np.ndarray],
    expression: np.ndarray,
    local_expression: np.ndarray,
    meso_expression: np.ndarray,
    active_tissue: np.ndarray,
    edges: np.ndarray,
    q_low: float,
    q_mid: float,
    q_hi: float,
    min_component_size: int | None = None,
    max_halo_graph_distance: int | None = None,
    config: SupervisionConfig | None = None,
) -> pd.DataFrame:
    """Assign spot classes while retaining independent existence and hard targets."""
    config = config or SupervisionConfig()
    min_component_size = config.min_component_size if min_component_size is None else min_component_size
    if max_halo_graph_distance is None:
        max_halo_graph_distance = config.max_halo_graph_distance
    center = np.asarray(expression, dtype=np.float32)
    local = np.asarray(local_expression, dtype=np.float32)
    meso = np.asarray(meso_expression, dtype=np.float32)
    active = np.asarray(active_tissue, dtype=bool)
    global_source = np.asarray(routes["global_source"], dtype=bool)
    local_structure = np.asarray(routes["local_structure"], dtype=bool)
    positive = _positive_mask(
        center, active, global_source, local_structure, edges,
        q_low=q_low, q_mid=q_mid, min_component_size=min_component_size,
    )
    ordinary_negative = (
        active
        & ~global_source
        & (center <= float(q_low))
        & (local <= float(q_low))
        & (meso <= float(q_low))
    )
    hard = _hard_negative_mask(
        center, local, meso, active, global_source, edges,
        q_low=q_low, q_mid=q_mid, q_hi=q_hi,
        max_halo_graph_distance=max_halo_graph_distance,
    )
    local_support_target = ((global_source | local_structure) & (local >= float(q_low))).astype(np.int8)
    meso_support_target = (global_source & (meso >= float(q_low))).astype(np.int8)
    return _spot_label_frame(
        positive, ordinary_negative, hard, local_support_target, meso_support_target
    )


def _positive_mask(
    center: np.ndarray,
    active: np.ndarray,
    global_source: np.ndarray,
    local_structure: np.ndarray,
    edges: np.ndarray,
    *,
    q_low: float,
    q_mid: float,
    min_component_size: int,
) -> np.ndarray:
    detected = center >= float(q_low)
    observed_join = _structured_join_membership(
        detected, edges, min_component_size=min_component_size
    )
    strong_core = active & global_source & (center >= float(q_mid))
    structured_core = active & (global_source | local_structure) & detected & observed_join
    return strong_core | structured_core


def _hard_negative_mask(
    center: np.ndarray,
    local: np.ndarray,
    meso: np.ndarray,
    active: np.ndarray,
    global_source: np.ndarray,
    edges: np.ndarray,
    *,
    q_low: float,
    q_mid: float,
    q_hi: float,
    max_halo_graph_distance: int,
) -> np.ndarray:
    strong_source_core = active & global_source & (center >= float(q_hi))
    graph_distance = _graph_distance_to_mask(
        center.size, edges, strong_source_core, max_depth=max_halo_graph_distance
    )
    hard_speckle = (
        (center >= float(q_hi)) & (local <= float(q_low)) & (meso <= float(q_low))
    )
    hard_source_halo = (
        (graph_distance >= 1.0)
        & (graph_distance <= float(max_halo_graph_distance))
        & (center >= float(q_low))
        & (local <= float(q_mid))
        & (meso >= float(q_mid))
    )
    return hard_speckle | hard_source_halo


def _spot_label_frame(
    positive: np.ndarray,
    ordinary_negative: np.ndarray,
    hard: np.ndarray,
    local_support_target: np.ndarray,
    meso_support_target: np.ndarray,
) -> pd.DataFrame:
    exist_target = positive.astype(np.int8)
    exist_mask = (positive | ordinary_negative).astype(np.int8)
    hard_target = hard.astype(np.int8)
    hard_mask = (positive | ordinary_negative | hard).astype(np.int8)
    label = np.full(positive.size, "candidate", dtype=object)
    label[ordinary_negative] = "negative"
    label[hard & ~positive] = "hard_negative"
    label[positive] = "positive"

    return pd.DataFrame(
        {
            "label": label.astype(str),
            "exist_target": exist_target,
            "exist_mask": exist_mask,
            "hard_target": hard_target,
            "hard_mask": hard_mask,
            "binary_mask": exist_mask,
            "support_mask": exist_mask,
            "local_support_target": local_support_target,
            "meso_support_target": meso_support_target,
        }
    )
