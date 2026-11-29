"""Dimensionality reduction and Leiden clustering with exact-K resolution sweep."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

LeidenExactSelector = Literal["first_exact", "widest_exact_plateau_midpoint"]


@dataclass
class EmbeddingConfig:
    """PCA/SVD embedding size and random seed."""

    n_components: int = 30
    seed: int = 42


@dataclass
class LeidenConfig:
    """Leiden backend, graph, and resolution-selection settings."""

    target_clusters: int | None = None
    seed: int = 42
    n_neighbors: int = 10
    resolution: float = 0.6
    sweep: bool = False
    sweep_min: float = 0.2
    sweep_max: float = 2.2
    sweep_steps: int = 21
    exact_selector: LeidenExactSelector = "first_exact"
    require_exact: bool = False
    flavor: Literal["leidenalg", "igraph"] = "leidenalg"


def embed_matrix(mat: Any, config: EmbeddingConfig) -> np.ndarray:
    """Compute standardized PCA (dense / single-gene) or TruncatedSVD (multi-gene sparse) embedding."""
    if mat.shape[0] < 2:
        raise ValueError("Embedding requires at least 2 spots.")
    if mat.shape[1] < 1:
        raise ValueError("Embedding requires at least 1 gene.")
    if sp.issparse(mat) and mat.shape[1] == 1:
        mat = mat.toarray()
    n_comp = max(1, min(int(config.n_components), mat.shape[1], mat.shape[0] - 1))
    if sp.issparse(mat):
        xs = StandardScaler(with_mean=False, with_std=True).fit_transform(mat)
        z = TruncatedSVD(n_components=n_comp, random_state=config.seed).fit_transform(xs)
    else:
        xs = StandardScaler(with_mean=True, with_std=True).fit_transform(mat)
        z = PCA(n_components=n_comp, svd_solver="randomized", random_state=config.seed).fit_transform(xs)
    return z.astype(np.float32)


def leiden_cluster_matrix(
    mat: Any,
    config: LeidenConfig,
    embedding_config: EmbeddingConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed `mat` and run Leiden clustering (fixed resolution or exact-K sweep)."""
    embedding_config = embedding_config or EmbeddingConfig(seed=config.seed)
    z = embed_matrix(mat, embedding_config)
    return leiden_on_embedding(z, config)


def leiden_on_embedding(z: np.ndarray, config: LeidenConfig) -> tuple[np.ndarray, dict[str, Any]]:
    """Cluster an existing embedding with the configured Leiden backend."""
    import anndata as ad
    import scanpy as sc

    tmp = ad.AnnData(X=np.zeros((z.shape[0], 1), dtype=np.float32))
    tmp.obsm["X_pca"] = z
    sc.pp.neighbors(tmp, n_neighbors=config.n_neighbors, use_rep="X_pca", random_state=config.seed)

    def run_one(resolution: float) -> np.ndarray:
        """Return spatial domain labels for one Leiden resolution."""
        with warnings.catch_warnings():
            # Scanpy 1.11.5 still warns about backend migration even when flavor="leidenalg" is explicit.
            warnings.filterwarnings(
                "ignore",
                message=r"^In the future, the default backend for leiden will be igraph instead of leidenalg\.",
                category=FutureWarning,
            )
            sc.tl.leiden(
                tmp,
                resolution=float(resolution),
                random_state=config.seed,
                key_added="leiden",
                flavor=config.flavor,
            )
        return tmp.obs["leiden"].astype(str).astype(int).to_numpy()

    if not config.sweep:
        labels = run_one(config.resolution)
        return labels, {"algorithm": "leiden", "leiden_resolution": float(config.resolution)}

    candidates = np.linspace(config.sweep_min, config.sweep_max, config.sweep_steps)
    labels, selection = run_leiden_sweep(
        candidates=candidates, run_one=run_one, config=config
    )
    selection.update({"algorithm": "leiden", "leiden_sweep": True})
    return labels, selection


def run_leiden_sweep(
    *,
    candidates: Iterable[float],
    run_one: Callable[[float], np.ndarray],
    config: LeidenConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select an exact or closest cluster count using a resolution runner."""
    if config.target_clusters is None:
        raise ValueError("`target_clusters` is required when `sweep=True`.")
    target = int(config.target_clusters)
    candidate_list = [float(x) for x in candidates]

    if config.exact_selector == "widest_exact_plateau_midpoint":
        return _run_widest_exact_sweep(candidate_list, run_one, target, config)
    if config.exact_selector != "first_exact":
        raise ValueError(f"Unsupported leiden exact selector: {config.exact_selector}")
    return _run_first_exact_sweep(candidate_list, run_one, target, config)


def _run_widest_exact_sweep(
    candidates: list[float],
    run_one: Callable[[float], np.ndarray],
    target: int,
    config: LeidenConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    evaluated: list[tuple[float, int]] = []
    label_bank: list[np.ndarray] = []
    for resolution in candidates:
        labels = run_one(float(resolution))
        evaluated.append((float(resolution), int(len(np.unique(labels)))))
        label_bank.append(labels)
    selection = _select_widest_exact_plateau(
        evaluated, target_clusters=target, require_exact=config.require_exact
    )
    return label_bank[int(selection["leiden_selected_trace_index"])], selection


def _run_first_exact_sweep(
    candidates: list[float],
    run_one: Callable[[float], np.ndarray],
    target: int,
    config: LeidenConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    evaluated: list[tuple[float, int]] = []
    label_bank: list[np.ndarray] = []
    for index, resolution in enumerate(candidates):
        labels = run_one(float(resolution))
        n_found = int(len(np.unique(labels)))
        evaluated.append((float(resolution), n_found))
        label_bank.append(labels)
        if n_found == target:
            return labels, _build_selection_metadata(
                selector=config.exact_selector,
                require_exact=config.require_exact,
                target_clusters=target,
                selection_mode="first_exact",
                selected_resolution=float(resolution),
                selected_n_clusters=n_found,
                selected_trace_index=index,
                refined=False,
            )
    return _finish_first_exact_sweep(evaluated, label_bank, run_one, target, config)


def _finish_first_exact_sweep(
    evaluated: list[tuple[float, int]],
    label_bank: list[np.ndarray],
    run_one: Callable[[float], np.ndarray],
    target: int,
    config: LeidenConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    refinement = _refine_first_exact_crossing(trace=evaluated, run_one=run_one, target_clusters=target)
    if refinement is not None:
        return refinement["labels"], _build_selection_metadata(
            selector=config.exact_selector,
            require_exact=config.require_exact,
            target_clusters=target,
            selection_mode="refined_exact",
            selected_resolution=float(refinement["resolution"]),
            selected_n_clusters=int(refinement["n_clusters"]),
            selected_trace_index=None,
            refined=True,
        )

    if config.require_exact:
        raise ValueError(
            f"Leiden sweep did not find any exact target_clusters={target} "
            f"across {len(evaluated)} grid points or 24-step refinement."
        )

    selected_index = _select_best_trace_index(evaluated, target)
    selected_resolution, selected_k = evaluated[selected_index]
    return label_bank[selected_index], _build_selection_metadata(
        selector=config.exact_selector,
        require_exact=config.require_exact,
        target_clusters=target,
        selection_mode="approximate_fallback",
        selected_resolution=float(selected_resolution),
        selected_n_clusters=int(selected_k),
        selected_trace_index=int(selected_index),
        refined=False,
    )


def _select_widest_exact_plateau(
    trace: list[tuple[float, int]],
    *,
    target_clusters: int,
    require_exact: bool,
) -> dict[str, Any]:
    plateaus = _find_exact_plateaus(trace, target_clusters)
    selection_mode = "approximate_fallback"
    if plateaus:
        selection_mode = "exact_plateau"
        selected_plateau = max(plateaus, key=lambda p: (p["step_count"], -p["start_index"]))
        selected_index = selected_plateau["start_index"] + (selected_plateau["step_count"] - 1) // 2
    else:
        if require_exact:
            raise ValueError(
                f"Leiden sweep did not find any exact target_clusters={target_clusters} "
                f"across {len(trace)} grid points using selector=widest_exact_plateau_midpoint."
            )
        selected_index = _select_best_trace_index(trace, target_clusters)

    selected_resolution, selected_k = trace[selected_index]
    return _build_selection_metadata(
        selector="widest_exact_plateau_midpoint",
        require_exact=require_exact,
        target_clusters=target_clusters,
        selection_mode=selection_mode,
        selected_resolution=float(selected_resolution),
        selected_n_clusters=int(selected_k),
        selected_trace_index=int(selected_index),
        refined=False,
    )


def _find_exact_plateaus(trace: list[tuple[float, int]], target: int) -> list[dict[str, int]]:
    plateaus: list[dict[str, int]] = []
    start_index: int | None = None
    for index, (_res, n_clusters) in enumerate(trace):
        is_exact = int(n_clusters) == int(target)
        if is_exact and start_index is None:
            start_index = index
        elif not is_exact and start_index is not None:
            plateaus.append({"start_index": start_index, "step_count": index - start_index})
            start_index = None
    if start_index is not None:
        plateaus.append({"start_index": start_index, "step_count": len(trace) - start_index})
    return plateaus


def _build_selection_metadata(
    *,
    selector: LeidenExactSelector,
    require_exact: bool,
    target_clusters: int,
    selection_mode: str,
    selected_resolution: float,
    selected_n_clusters: int,
    selected_trace_index: int | None,
    refined: bool,
) -> dict[str, Any]:
    return {
        "leiden_exact_selector": str(selector),
        "leiden_require_exact": bool(require_exact),
        "leiden_target_clusters": int(target_clusters),
        "leiden_selection_mode": str(selection_mode),
        "leiden_resolution": float(selected_resolution),
        "leiden_selected_trace_index": None if selected_trace_index is None else int(selected_trace_index),
        "leiden_selected_n_clusters": int(selected_n_clusters),
        "leiden_refined": bool(refined),
    }


def _refine_first_exact_crossing(
    *,
    trace: list[tuple[float, int]],
    run_one: Callable[[float], np.ndarray],
    target_clusters: int,
) -> dict[str, Any] | None:
    for (low_res, low_k), (high_res, high_k) in zip(trace, trace[1:]):
        if not (int(low_k) < target_clusters < int(high_k)):
            continue
        low, high = float(low_res), float(high_res)
        for _ in range(24):
            middle = 0.5 * (low + high)
            labels = run_one(float(middle))
            n_found = int(len(np.unique(labels)))
            if n_found == target_clusters:
                return {"resolution": float(middle), "n_clusters": n_found, "labels": labels}
            if n_found < target_clusters:
                low = middle
            else:
                high = middle
        break
    return None


def _select_best_trace_index(trace: list[tuple[float, int]], target: int) -> int:
    best_index = 0
    best_score: tuple[int, int] | None = None
    for index, (_res, n_clusters) in enumerate(trace):
        score = (abs(int(n_clusters) - int(target)), -int(n_clusters))
        if best_score is None or score < best_score:
            best_score = score
            best_index = index
    return int(best_index)
