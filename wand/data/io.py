"""Layer-0 AnnData matrix, coordinate, and path utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import numpy as np
from scipy import sparse


def validate_count_matrix(matrix: Any, *, label: str) -> None:
    """Validate stored counts without densifying or summing sparse duplicates."""
    if sparse.issparse(matrix):
        values = matrix.tocoo(copy=False).data if matrix.format in {"lil", "dok"} else matrix.data
    else:
        values = np.asarray(matrix)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{label} must contain finite, nonnegative counts.")
    if np.issubdtype(values.dtype, np.floating):
        nonzero = values[values != 0]
        if nonzero.size and nonzero.max() <= 20.0 and np.any(
            np.abs(nonzero - np.round(nonzero)) > 1e-4
        ):
            warnings.warn(
                f"{label} contains small fractional values and may already be log-normalized; "
                "WAND expects observed nonnegative counts.",
                UserWarning,
                stacklevel=2,
            )


def validate_coordinates(
    coords: Any, *, n_obs: int | None = None, label: str = "Spatial coordinates"
) -> np.ndarray:
    """Return finite two-dimensional coordinates with one row per observation."""
    try:
        arr = np.asarray(coords, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a two-dimensional numeric array.") from error
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"{label} must be a two-dimensional array with at least one coordinate column.")
    if n_obs is not None and len(arr) != n_obs:
        raise ValueError(
            f"{label} must contain one row per observation (expected {n_obs}, found {len(arr)})."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain only finite values.")
    return arr


def to_dense(matrix: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert a sparse or array-like matrix to a dense NumPy array."""
    if sparse.issparse(matrix):
        return np.asarray(matrix.toarray(), dtype=dtype)
    return np.asarray(matrix, dtype=dtype)


def matrix_from_layer(adata: Any, layer: str | None = "X") -> Any:
    """Read an expression matrix from `adata.X` or a named `adata.layers` entry."""
    if layer is None or layer == "X":
        return adata.X
    if layer not in adata.layers:
        available = [key for key in adata.layers.keys() if key is not None]
        raise KeyError(f"Layer {layer!r} is absent from adata.layers. Available layers: {available}.")
    return adata.layers[layer]


def gene_names(adata: Any, *, symbol_column: str | None = None) -> list[str]:
    """Return gene names from `adata.var_names` or an explicit `adata.var` column."""
    if symbol_column is not None:
        if symbol_column not in adata.var:
            raise KeyError(
                f"Symbol column {symbol_column!r} is absent from adata.var. "
                f"Available columns: {list(adata.var.columns)}."
            )
        return [str(value) for value in adata.var[symbol_column].tolist()]
    return [str(value) for value in adata.var_names.tolist()]


def coordinates(adata: Any) -> np.ndarray:
    """Read spatial coordinates as a float32 array."""
    if "spatial" not in adata.obsm:
        raise KeyError(
            "Spatial coordinates are absent from adata.obsm['spatial']. "
            f"Available obsm keys: {list(adata.obsm.keys())}."
        )
    return np.asarray(adata.obsm["spatial"], dtype=np.float32)


def resolve_path(value: str | Path, base_dir: str | Path) -> Path:
    """Expand a user path and resolve relative paths against a base directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(base_dir) / path
