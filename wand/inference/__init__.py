"""Inference, bounded count adjustment, and AnnData export."""

from .adjustment import adjust_counts, combine_niche_support
from .export import build_adjusted_adata
from .predictor import WANDPredictor, load_context_map, save_context_map

__all__ = [
    "WANDPredictor",
    "adjust_counts",
    "build_adjusted_adata",
    "combine_niche_support",
    "load_context_map",
    "save_context_map",
]
