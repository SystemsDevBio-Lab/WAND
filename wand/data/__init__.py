"""Data I/O, gene identity encoding, spatial context selection, and caching."""

from .niche import SlideNicheCache, build_niche_cache
from .geometry import (
    deterministic_knn_indices,
    log_cpm_columns,
    precompute_ring_moments,
    ring_indices,
    spot_library_size,
)
from .identity import GeneIdentityStore, canonical_symbol, strip_species_prefix
from .io import coordinates, gene_names, matrix_from_layer, resolve_path, to_dense
from .ortholog import build_ortholog_vocabulary, collect_species_genes, load_ortholog_map, write_ortholog_vocabulary
from .selector import rank_context_genes, select_context_genes

__all__ = [
    "GeneIdentityStore",
    "SlideNicheCache",
    "build_niche_cache",
    "build_ortholog_vocabulary",
    "canonical_symbol",
    "coordinates",
    "collect_species_genes",
    "deterministic_knn_indices",
    "gene_names",
    "log_cpm_columns",
    "load_ortholog_map",
    "matrix_from_layer",
    "precompute_ring_moments",
    "rank_context_genes",
    "resolve_path",
    "ring_indices",
    "spot_library_size",
    "select_context_genes",
    "strip_species_prefix",
    "to_dense",
    "write_ortholog_vocabulary",
]
