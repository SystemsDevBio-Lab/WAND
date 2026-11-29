"""Manuscript-aligned gene-level and spatial-domain evaluation metrics."""

from .domains import (
    GenePolicy,
    LabelConfig,
    MethodSpec,
    SpatialDomainEvalResult,
    region_f1_scores,
    run_spatial_domain_eval,
    write_eval_outputs,
)
from .clustering import (
    EmbeddingConfig,
    LeidenConfig,
    embed_matrix,
    leiden_cluster_matrix,
    leiden_on_embedding,
    run_leiden_sweep,
)
from .gene_metrics import (
    add_module_score,
    anatomical_iou,
    calibrated_threshold_f1,
    chimeric_retention_summary,
    region_auroc,
    regional_log_contrast,
    spatial_pearson,
)
from .registered import (
    aggregate_cells_to_spots,
    assign_cells_to_spots,
    evaluate_registered,
)

__all__ = [
    "EmbeddingConfig",
    "GenePolicy",
    "LabelConfig",
    "LeidenConfig",
    "MethodSpec",
    "SpatialDomainEvalResult",
    "add_module_score",
    "aggregate_cells_to_spots",
    "anatomical_iou",
    "assign_cells_to_spots",
    "calibrated_threshold_f1",
    "chimeric_retention_summary",
    "embed_matrix",
    "evaluate_registered",
    "leiden_cluster_matrix",
    "leiden_on_embedding",
    "region_auroc",
    "region_f1_scores",
    "regional_log_contrast",
    "run_leiden_sweep",
    "run_spatial_domain_eval",
    "spatial_pearson",
    "write_eval_outputs",
]
