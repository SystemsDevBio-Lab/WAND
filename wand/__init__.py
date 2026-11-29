"""WAND: Weakly supervised And Niche-informed Denoiser for spatial transcriptomics."""

from .config import (
    AdjustmentConfig,
    ContextConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    SupervisionConfig,
    TrainConfig,
)
from .data import (
    GeneIdentityStore,
    SlideNicheCache,
    build_niche_cache,
    build_ortholog_vocabulary,
    select_context_genes,
)
from .inference import (
    WANDPredictor,
    adjust_counts,
    build_adjusted_adata,
    combine_niche_support,
    load_context_map,
    save_context_map,
)
from .model import (
    WANDModel,
    build_model,
    load_model_checkpoint,
    save_model_checkpoint,
)
from .train import fit_batches, compute_multitask_loss, prepare_slide_supervision, train_from_anndata

__version__ = "0.1.0"

__all__ = [
    "GeneIdentityStore",
    "AdjustmentConfig",
    "ContextConfig",
    "InferenceConfig",
    "LossConfig",
    "ModelConfig",
    "SupervisionConfig",
    "TrainConfig",
    "SlideNicheCache",
    "WANDModel",
    "WANDPredictor",
    "__version__",
    "adjust_counts",
    "build_adjusted_adata",
    "build_niche_cache",
    "build_ortholog_vocabulary",
    "build_model",
    "combine_niche_support",
    "fit_batches",
    "load_context_map",
    "load_model_checkpoint",
    "compute_multitask_loss",
    "prepare_slide_supervision",
    "save_model_checkpoint",
    "save_context_map",
    "select_context_genes",
    "train_from_anndata",
]
