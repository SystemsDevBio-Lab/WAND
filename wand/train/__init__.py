"""Weak-supervision certification, labeling, multi-task loss, and optimization."""

from .dataset import (
    SlideSupervisionData,
    SupervisionBatchLoader,
    iter_supervision_batches,
    prepare_slide_supervision,
    sample_epoch_context,
    select_training_genes,
)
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
    certify_source_evidence,
    conditional_source_evidence,
    source_spot_maps,
)
from .losses import compute_multitask_loss
from .trainer import fit_batches, train_from_anndata

__all__ = [
    "SlidePermutationContext",
    "SlideSupervisionData",
    "SupervisionBatchLoader",
    "assign_spot_labels",
    "build_multi_k_domains",
    "build_slide_permutation_context",
    "build_spatial_edges",
    "certify_primary_source_evidence",
    "certify_source_evidence",
    "conditional_source_evidence",
    "compute_local_ring_evidence",
    "compute_primary_source_evidence",
    "fit_batches",
    "iter_supervision_batches",
    "compute_multitask_loss",
    "prepare_slide_supervision",
    "sample_epoch_context",
    "select_training_genes",
    "source_spot_maps",
    "train_from_anndata",
]
