"""Block-permutation spatial enrichment statistics for weak-label generation."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from ..data.geometry import deterministic_knn_indices


@dataclass
class SlidePermutationContext:
    """Spatial block assignments and reusable block-permutation indices."""

    blocks: np.ndarray
    permutation_indices: np.ndarray
    bootstrap_indices: np.ndarray | None = None


def _validated_coordinates(coords: np.ndarray) -> np.ndarray:
    points = np.asarray(coords, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 1 or not np.isfinite(points).all():
        raise ValueError("Coordinates must be a finite two-dimensional array.")
    return points


def _standardize(values: np.ndarray) -> np.ndarray:
    if not len(values):
        return values.copy()
    scale = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(scale > 0, scale, 1.0)


def build_spatial_edges(coords: np.ndarray, k: int = 6) -> np.ndarray:
    """Return unique, sorted undirected edges of the deterministic k-NN graph."""
    points = _validated_coordinates(coords)
    if int(k) < 0:
        raise ValueError("k must be nonnegative.")
    neighbors = deterministic_knn_indices(points, int(k))
    if not neighbors.size:
        return np.empty((0, 2), dtype=np.int64)
    edges = np.column_stack((np.repeat(np.arange(len(points)), neighbors.shape[1]), neighbors.ravel()))
    return np.unique(np.sort(edges, axis=1), axis=0).astype(np.int64)


def build_slide_permutation_context(
    coords: np.ndarray,
    *,
    block_size: int = 32,
    n_permutations: int = 200,
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> SlidePermutationContext:
    """Partition standardized coordinates and reuse block permutations/resamples.

    Permutations reorder spatial blocks without replacement. Bootstrap rows
    draw the same number of blocks with replacement for paired ring contrasts.
    """
    points = _validated_coordinates(coords)
    if int(n_permutations) < 0 or int(n_bootstrap) < 0:
        raise ValueError("Permutation and bootstrap counts must be nonnegative.")
    n_spots = len(points)
    n_blocks = int(np.clip(round(n_spots / max(int(block_size), 1)), min(8, n_spots), n_spots))
    blocks = np.zeros(n_spots, dtype=np.int64)
    if n_spots >= 2:
        blocks = KMeans(n_clusters=n_blocks, n_init=10, random_state=random_state).fit_predict(
            _standardize(points)
        ).astype(np.int64)
    rng = np.random.default_rng(random_state)
    permutations = np.empty((int(n_permutations), n_blocks), dtype=np.int64)
    for row in range(len(permutations)):
        permutations[row] = rng.permutation(n_blocks)
    bootstrap = (
        rng.integers(0, n_blocks, size=(int(n_bootstrap), n_blocks), dtype=np.int64)
        if n_blocks else np.empty((int(n_bootstrap), 0), dtype=np.int64)
    )
    return SlidePermutationContext(blocks, permutations, bootstrap)


def _reduce_domain_view(view: Any, random_state: int) -> np.ndarray:
    n_spots, n_genes = view.shape
    components = min(16, n_spots - 1, n_genes - 1)
    if components < 1:
        return np.asarray(view.toarray() if sparse.issparse(view) else view, dtype=np.float64)
    mean = np.asarray(view.mean(axis=0)).ravel()
    second = np.asarray(view.power(2).mean(axis=0)).ravel()
    if np.all(np.maximum(second - mean * mean, 0.0) <= 1.0e-12 * np.maximum(second, 1.0)):
        return np.zeros((n_spots, components), dtype=np.float64)
    return np.asarray(
        TruncatedSVD(n_components=components, random_state=random_state).fit_transform(view),
        dtype=np.float64,
    )


def _multiscale_domain_features(
    log_cpm: sparse.csr_matrix,
    selected: np.ndarray,
    points: np.ndarray,
    ring_ks: Sequence[int],
    random_state: int,
) -> np.ndarray:
    n_spots = len(points)
    reduced: list[np.ndarray] = []
    if selected.size:
        expression = log_cpm[:, selected].tocsr()
        means = []
        for ring_k in ring_ks:
            neighbors = deterministic_knn_indices(points, int(ring_k))
            width = neighbors.shape[1]
            aggregate = sparse.csr_matrix(
                (np.full(neighbors.size, 1.0 / width),
                 (np.repeat(np.arange(n_spots), width), neighbors.ravel())),
                shape=(n_spots, n_spots),
            )
            means.append((aggregate @ expression).tocsr())
        local, near, meso, outer = means
        absolute = (local - meso).tocsr()
        absolute.data = np.abs(absolute.data)
        views = [expression, local, near, meso, outer, near - local, meso - near, outer - meso, absolute]
        reduced = [_reduce_domain_view(view, random_state) for view in views]
    return _standardize(np.concatenate([*reduced, 0.30 * _standardize(points)], axis=1))


def _banksy_domain_features(
    log_cpm: sparse.csr_matrix,
    selected: np.ndarray,
    points: np.ndarray,
    ring_ks: Sequence[int],
    lam: float,
    random_state: int,
) -> np.ndarray:
    n_spots = len(points)
    expression = (
        _standardize(log_cpm[:, selected].toarray())
        if selected.size else _standardize(points)
    )
    neighbors = deterministic_knn_indices(points, min(int(ring_ks[1]), n_spots - 1))
    offsets = points[neighbors] - points[:, None, :]
    distances = np.linalg.norm(offsets, axis=2)
    weights = np.ones_like(distances)
    for index, row in enumerate(distances):
        positive = row[row > 0]
        if positive.size:
            weights[index] = np.exp(-0.5 * np.square(row / np.median(positive)))
    weights /= weights.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(n_spots), neighbors.shape[1])

    def weighted_graph(values: np.ndarray) -> sparse.csr_matrix:
        return sparse.csr_matrix(
            (values.ravel(), (rows, neighbors.ravel())), shape=(n_spots, n_spots)
        )

    mean = _standardize(weighted_graph(weights) @ expression)
    if points.shape[1] >= 2:
        theta = np.arctan2(offsets[:, :, 1], offsets[:, :, 0])
        cosine = weighted_graph(weights * np.cos(theta)) @ expression
        sine = weighted_graph(weights * np.sin(theta)) @ expression
        gradient = _standardize(np.hypot(cosine, sine))
        combined = np.concatenate(
            [np.sqrt(1.0 - lam) * expression, np.sqrt(lam / 2.0) * mean,
             np.sqrt(lam / 2.0) * gradient], axis=1,
        )
    else:
        combined = np.concatenate(
            [np.sqrt(1.0 - lam) * expression, np.sqrt(lam) * mean], axis=1
        )
    components = min(20, n_spots - 1, combined.shape[1] - 1)
    if components >= 1:
        combined = TruncatedSVD(n_components=components, random_state=random_state).fit_transform(combined)
    return _standardize(combined)


def _cut_domain_tree(children: np.ndarray, n_spots: int, k: int) -> np.ndarray:
    """Cut the public merge-order tree after the first n_spots - k unions."""
    parents = np.arange(2 * n_spots - 1)
    for index, (left, right) in enumerate(children[: n_spots - k]):
        parents[left] = parents[right] = n_spots + index

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = int(parents[index])
        return index

    return np.unique([root(index) for index in range(n_spots)], return_inverse=True)[1].astype(np.int64)


def _spatial_partition_fallback(labels: np.ndarray, points: np.ndarray, k: int) -> np.ndarray:
    if len(points) >= 4 and np.unique(labels).size < 2:
        labels = labels.copy()
        order = np.lexsort(points.T[::-1])
        labels[order] = np.arange(len(points)) * k // len(points)
    return labels.astype(np.int64)


def _leiden_domain_partitions(
    features: np.ndarray,
    points: np.ndarray,
    effective_ks: Sequence[int],
    resolutions: tuple[float, ...] | None,
    random_state: int,
) -> dict[int, np.ndarray]:
    try:
        import igraph
        import leidenalg
    except ImportError as exc:
        raise ImportError(
            "domain_method='spatial_leiden' requires optional clustering dependencies "
            "(`python-igraph` and `leidenalg`). Install them with "
            "`pip install 'wand-spatial[clustering]'` or `pip install python-igraph leidenalg`."
        ) from exc
    n_spots = len(points)
    width = min(15, n_spots - 1)
    distances, indices = NearestNeighbors(n_neighbors=width + 1).fit(features).kneighbors(features)
    neighbors = np.empty((n_spots, width), dtype=np.int64)
    neighbor_distances = np.empty((n_spots, width), dtype=np.float64)
    for index in range(n_spots):
        not_self = indices[index] != index
        neighbors[index] = indices[index][not_self][:width]
        neighbor_distances[index] = distances[index][not_self][:width]
    positive = neighbor_distances[neighbor_distances > 0]
    bandwidth = max(float(np.median(positive)) if positive.size else 0.0, 1.0e-8)
    directed = sparse.csr_matrix(
        (np.exp(-neighbor_distances.ravel() / bandwidth),
         (np.repeat(np.arange(n_spots), width), neighbors.ravel())),
        shape=(n_spots, n_spots),
    )
    edges = sparse.triu(0.5 * (directed + directed.T), k=1).tocoo()
    graph = igraph.Graph(n=n_spots, edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False)
    graph.es["weight"] = edges.data.tolist()
    cache: dict[float, np.ndarray] = {}

    def partition(resolution: float) -> np.ndarray:
        resolution = float(resolution)
        if resolution not in cache:
            result = leidenalg.find_partition(
                graph, leidenalg.RBConfigurationVertexPartition, weights="weight",
                resolution_parameter=resolution, seed=int(random_state),
            )
            cache[resolution] = np.asarray(result.membership, dtype=np.int64)
        return cache[resolution]

    partitions: dict[int, np.ndarray] = {}
    if resolutions is not None:
        for resolution in resolutions:
            labels = partition(resolution)
            key = max(int(np.unique(labels).size), 1)
            while key in partitions:
                key += 1
            partitions[key] = labels.copy()
        return partitions
    for resolution in np.geomspace(0.05, 3.0, 14):
        partition(float(resolution))
    for k in effective_ks:
        if not any(np.unique(labels).size == k for labels in cache.values()):
            ordered = sorted(cache)
            brackets = [
                (lower, upper) for lower, upper in zip(ordered, ordered[1:])
                if np.unique(cache[lower]).size < k < np.unique(cache[upper]).size
            ]
            if brackets:
                lower, upper = min(brackets, key=lambda pair: pair[1] - pair[0])
                for _ in range(6):
                    middle = 0.5 * (lower + upper)
                    count = np.unique(partition(middle)).size
                    if count == k:
                        break
                    if count < k:
                        lower = middle
                    else:
                        upper = middle
        candidates = list(cache.values())
        if n_spots >= 4:
            nontrivial = [labels for labels in candidates if np.unique(labels).size >= 2]
            if nontrivial:
                candidates = nontrivial
        labels = min(candidates, key=lambda value: abs(int(np.unique(value).size) - k))
        partitions[k] = _spatial_partition_fallback(labels, points, k)
    return partitions


def build_multi_k_domains(
    counts: Any,
    coords: np.ndarray,
    *,
    k_values: int | Sequence[int] = (6, 8, 10, 12, 15, 18),
    ring_ks: Sequence[int] = (8, 16, 32, 64),
    max_domain_genes: int = 2000,
    random_state: int = 42,
    method: str = "multiscale_kmeans",
    resolutions: float | Sequence[float] | None = None,
    banksy_lambda: float = 0.8,
) -> dict[int, np.ndarray]:
    """Build spatial domains at requested cluster counts or Leiden resolutions.

    Requested K values remain keys and share small-slide clamping across
    methods. Resolution mode preserves every partition with distinct keys.
    """
    methods = {"multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"}
    if method not in methods:
        raise ValueError(f"Unsupported domain method {method!r}; choose from {sorted(methods)}.")
    try:
        lam = float(banksy_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError("banksy_lambda must be finite and between 0 and 1.") from exc
    if not np.isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("banksy_lambda must be finite and between 0 and 1.")
    if isinstance(k_values, Integral) and not isinstance(k_values, bool):
        requested_ks = (int(k_values),)
    else:
        try:
            raw_ks = tuple(k_values)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValueError("k_values must be an integer or a sequence of integers.") from exc
        if any(not isinstance(k, Integral) or isinstance(k, bool) for k in raw_ks):
            raise ValueError("k_values must be an integer or a sequence of integers.")
        requested_ks = tuple(int(k) for k in raw_ks)
    requested_resolutions: tuple[float, ...] | None = None
    if resolutions is not None:
        if method != "spatial_leiden":
            raise ValueError("resolutions is only supported when method='spatial_leiden'.")
        if isinstance(resolutions, Real) and not isinstance(resolutions, bool):
            requested_resolutions = (float(resolutions),)
        else:
            try:
                raw_resolutions = tuple(resolutions)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError("resolutions must contain finite, positive numbers.") from exc
            if any(not isinstance(value, Real) or isinstance(value, bool) for value in raw_resolutions):
                raise ValueError("resolutions must contain finite, positive numbers.")
            requested_resolutions = tuple(float(value) for value in raw_resolutions)
        if not requested_resolutions or any(not np.isfinite(value) or value <= 0 for value in requested_resolutions):
            raise ValueError("resolutions must contain finite, positive numbers.")
    elif not requested_ks or any(k < 1 for k in requested_ks):
        raise ValueError("k_values must contain at least one positive integer.")
    points = _validated_coordinates(coords)
    matrix = sparse.csr_matrix(counts, dtype=np.float64)
    if matrix.shape[0] != len(points):
        raise ValueError("Counts and coordinates must have the same number of spots.")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("Counts must be finite and nonnegative.")
    if len(ring_ks) != 4 or any(int(k) < 1 for k in ring_ks):
        raise ValueError("ring_ks must contain four positive neighborhood sizes.")
    if int(max_domain_genes) < 1:
        raise ValueError("max_domain_genes must be positive.")
    n_spots = len(points)
    if n_spots < 2:
        keys = range(1, len(requested_resolutions) + 1) if requested_resolutions is not None else requested_ks
        return {int(k): np.zeros(n_spots, dtype=np.int64) for k in keys}
    depth = np.maximum(np.asarray(matrix.sum(axis=1)).ravel(), 1.0)
    log_cpm = matrix.multiply((1.0e4 / depth)[:, None]).tocsr()
    log_cpm.data = np.log1p(log_cpm.data)
    mean = np.asarray(log_cpm.mean(axis=0)).ravel()
    variance = np.asarray(log_cpm.power(2).mean(axis=0)).ravel() - mean * mean
    expressed = np.flatnonzero(mean > 0)
    selected = expressed[np.argsort(-variance[expressed], kind="stable")[: int(max_domain_genes)]]
    features = (
        _banksy_domain_features(log_cpm, selected, points, ring_ks, lam, random_state)
        if method == "banksy_kmeans" else
        _multiscale_domain_features(log_cpm, selected, points, ring_ks, random_state)
    )
    effective_ks = tuple(dict.fromkeys(min(max(k, 2), max(2, n_spots // 4), n_spots) for k in requested_ks))
    if method == "spatial_leiden":
        effective = _leiden_domain_partitions(features, points, effective_ks, requested_resolutions, random_state)
        if requested_resolutions is not None:
            return effective
    elif method == "spatial_ward":
        neighbors = deterministic_knn_indices(points, min(int(ring_ks[0]), n_spots - 1))
        directed = sparse.csr_matrix(
            (np.ones(neighbors.size), (np.repeat(np.arange(n_spots), neighbors.shape[1]), neighbors.ravel())),
            shape=(n_spots, n_spots),
        )
        connectivity = ((directed + directed.T) > 0).astype(np.float64).tocsr()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*number of connected components.*", category=UserWarning)
            model = AgglomerativeClustering(
                n_clusters=2, linkage="ward", connectivity=connectivity, compute_full_tree=True
            ).fit(features)
        effective = {
            k: _spatial_partition_fallback(_cut_domain_tree(model.children_, n_spots, k), points, k)
            for k in effective_ks
        }
    else:
        effective = {
            k: _spatial_partition_fallback(
                KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(features), points, k
            )
            for k in effective_ks
        }
    return {
        k: effective[min(max(k, 2), max(2, n_spots // 4), n_spots)].copy()
        for k in requested_ks
    }


_PRIMARY_COLUMNS = (
    "slide_id", "gene_id", "K", "domain", "n_spots", "delta_mean", "delta_prevalence",
    "join_rate", "largest_component_fraction", "p_amount", "p_prevalence", "p_join",
)
_RING_COLUMNS = (
    "slide_id", "gene_id", "K", "domain", "n_spots", "n_ring_spots",
    "ring_lcb95_mean", "largest_component_fraction", "local_ring_source_certified",
)


def _evidence_population(
    expression: np.ndarray,
    labels_by_k: Mapping[int, np.ndarray],
    context: SlidePermutationContext,
    domain_valid_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    center = np.asarray(expression, dtype=np.float64)
    blocks = np.asarray(context.blocks, dtype=np.int64)
    if center.ndim != 1 or blocks.shape != center.shape:
        raise ValueError("Expression and spatial blocks must be aligned one-dimensional arrays.")
    if not np.isfinite(center).all() or np.any(center < 0) or np.any(blocks < 0):
        raise ValueError("Expression must be finite and nonnegative, and blocks must be nonnegative.")
    valid = np.ones(center.size, dtype=bool) if domain_valid_mask is None else np.asarray(domain_valid_mask, dtype=bool)
    if valid.shape != center.shape or any(np.asarray(labels).shape != center.shape for labels in labels_by_k.values()):
        raise ValueError("Domain labels and validity mask must align with expression.")
    permutation = np.asarray(context.permutation_indices)
    if permutation.ndim != 2:
        raise ValueError("Block permutation indices must be a two-dimensional array.")
    n_blocks = max(int(blocks.max()) + 1 if blocks.size else 0, permutation.shape[1])
    return center, blocks, valid, n_blocks


def _domain_graph(
    detected: np.ndarray, domain_mask: np.ndarray, edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return local edges, detection vector, join rate, and detected-component fraction."""
    positions = np.flatnonzero(domain_mask)
    mapping = np.full(domain_mask.size, -1, dtype=np.int64)
    mapping[positions] = np.arange(positions.size)
    graph_edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    local_edges = mapping[graph_edges[domain_mask[graph_edges].all(axis=1)]]
    active = detected[positions]
    joins = active[local_edges].all(axis=1)
    join_rate = float(joins.mean()) if joins.size else 0.0
    positive = np.flatnonzero(active)
    if not positive.size:
        return local_edges, active, join_rate, 0.0
    positive_mapping = np.full(positions.size, -1, dtype=np.int64)
    positive_mapping[positive] = np.arange(positive.size)
    positive_edges = positive_mapping[local_edges[joins]]
    graph = sparse.csr_matrix(
        (np.ones(len(positive_edges)), (positive_edges[:, 0], positive_edges[:, 1])),
        shape=(positive.size, positive.size),
    )
    _, membership = connected_components(graph, directed=False)
    lcf = float(np.bincount(membership).max() / positive.size)
    return local_edges, active, join_rate, lcf


def _join_null_p(
    local_edges: np.ndarray,
    detected: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """Test detected-detected joins against fixed-size random subsets of a domain."""
    n_spots = detected.size
    n_detected = int(detected.sum())
    if not local_edges.size or n_detected < 2 or n_detected == n_spots or n_permutations == 0:
        return 1.0
    observed = int(detected[local_edges].all(axis=1).sum())
    exceedances = 0
    chunk_size = max(1, min(128, 2_000_000 // max(n_spots, len(local_edges), 1)))
    for start in range(0, n_permutations, chunk_size):
        size = min(chunk_size, n_permutations - start)
        selection = np.argpartition(rng.random((size, n_spots)), n_detected - 1, axis=1)[:, :n_detected]
        subsets = np.zeros((size, n_spots), dtype=bool)
        np.put_along_axis(subsets, selection, True, axis=1)
        null = (subsets[:, local_edges[:, 0]] & subsets[:, local_edges[:, 1]]).sum(axis=1)
        exceedances += int((null >= observed).sum())
    return float((1 + exceedances) / (1 + n_permutations))


def compute_primary_source_evidence(
    expression: np.ndarray,
    labels_by_k: Mapping[int, np.ndarray],
    permutation_context: SlidePermutationContext,
    edges: np.ndarray,
    *,
    slide_id: str,
    gene_id: str,
    min_domain_spots: int = 12,
    random_state: int = 42,
    domain_valid_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Test domain enrichment using weighted block deltas and within-domain joins.

    Domain and background each require ``min_domain_spots`` valid observations.
    Join-count randomization preserves the observed domain detection count.
    The largest component fraction is relative to detected domain spots.
    """
    center, blocks, valid, n_blocks = _evidence_population(
        expression, labels_by_k, permutation_context, domain_valid_mask
    )
    if not center.size:
        return pd.DataFrame(columns=list(_PRIMARY_COLUMNS))
    detected = center > 0
    block_null = _remaining_block_null(
        center, detected, blocks, valid, permutation_context.permutation_indices, n_blocks
    )
    rng = np.random.default_rng(random_state)
    rows: list[dict[str, object]] = []
    for k, raw_labels in labels_by_k.items():
        labels = np.asarray(raw_labels).astype(str)
        for domain in sorted(set(labels[valid].tolist())):
            domain_mask = valid & (labels == domain)
            background = valid & ~domain_mask
            if min(int(domain_mask.sum()), int(background.sum())) < int(min_domain_spots):
                continue
            statistics = {
                "delta_mean": float(center[domain_mask].mean() - center[background].mean()),
                "delta_prevalence": float(detected[domain_mask].mean() - detected[background].mean()),
                "p_amount": 1.0, "p_prevalence": 1.0,
            }
            if block_null is not None:
                active_blocks, perm_mean, perm_prevalence = block_null
                statistics = _conditional_domain_statistics(
                    center, detected, blocks, domain_mask, background,
                    active_blocks, perm_mean, perm_prevalence, n_blocks,
                )
            local_edges, active, join_rate, lcf = _domain_graph(detected, domain_mask, edges)
            rows.append({
                "slide_id": str(slide_id), "gene_id": str(gene_id), "K": int(k),
                "domain": str(domain), "n_spots": int(domain_mask.sum()), **statistics,
                "join_rate": join_rate, "largest_component_fraction": lcf,
                "p_join": _join_null_p(local_edges, active, len(permutation_context.permutation_indices), rng),
            })
    return pd.DataFrame(rows, columns=list(_PRIMARY_COLUMNS))


def compute_local_ring_evidence(
    expression: np.ndarray,
    labels_by_k: Mapping[int, np.ndarray],
    permutation_context: SlidePermutationContext,
    edges: np.ndarray,
    ring_neighbors: np.ndarray,
    *,
    slide_id: str,
    gene_id: str,
    min_domain_spots: int = 12,
    min_lcf: float = 0.35,
    random_state: int = 42,
    domain_valid_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Certify positive domain-versus-ring contrasts by paired block bootstrap.

    Each ring is the union of supplied neighbors outside its domain, restricted
    to valid spots. The 5th percentile is a one-sided 95% lower confidence bound.
    Bootstrap replicates lacking either population are excluded; absent valid
    replicates or an empty ring yield a NaN bound and no certification.
    """
    center, blocks, valid, n_blocks = _evidence_population(
        expression, labels_by_k, permutation_context, domain_valid_mask
    )
    neighbors = np.asarray(ring_neighbors, dtype=np.int64)
    if neighbors.ndim != 2 or neighbors.shape[0] != center.size:
        raise ValueError("Ring neighbors must have one row per spot.")
    if neighbors.size and (neighbors.min() < 0 or neighbors.max() >= center.size):
        raise ValueError("Ring neighbor indices must refer to valid spots.")
    if not center.size:
        return pd.DataFrame(columns=list(_RING_COLUMNS))
    bootstrap = permutation_context.bootstrap_indices
    if bootstrap is None:
        bootstrap = np.random.default_rng(random_state).integers(
            0, n_blocks, size=(max(len(permutation_context.permutation_indices), 1), n_blocks)
        )
    bootstrap = np.asarray(bootstrap, dtype=np.int64)
    if bootstrap.ndim != 2 or (bootstrap.size and (bootstrap.min() < 0 or bootstrap.max() >= n_blocks)):
        raise ValueError("Bootstrap indices must contain valid spatial block indices.")
    detected = center > 0
    rows: list[dict[str, object]] = []
    for k, raw_labels in labels_by_k.items():
        labels = np.asarray(raw_labels).astype(str)
        for domain in sorted(set(labels[valid].tolist())):
            domain_mask = valid & (labels == domain)
            if int(domain_mask.sum()) < int(min_domain_spots):
                continue
            ring_mask = np.zeros(center.size, dtype=bool)
            ring_mask[np.unique(neighbors[domain_mask])] = True
            ring_mask &= valid & ~domain_mask
            lcb = float("nan")
            if ring_mask.any() and len(bootstrap):
                domain_count = np.bincount(blocks[domain_mask], minlength=n_blocks)[bootstrap].sum(axis=1)
                ring_count = np.bincount(blocks[ring_mask], minlength=n_blocks)[bootstrap].sum(axis=1)
                domain_sum = np.bincount(blocks[domain_mask], weights=center[domain_mask], minlength=n_blocks)[bootstrap].sum(axis=1)
                ring_sum = np.bincount(blocks[ring_mask], weights=center[ring_mask], minlength=n_blocks)[bootstrap].sum(axis=1)
                usable = (domain_count > 0) & (ring_count > 0)
                if usable.any():
                    contrasts = domain_sum[usable] / domain_count[usable] - ring_sum[usable] / ring_count[usable]
                    lcb = float(np.quantile(contrasts, 0.05))
            _, _, _, lcf = _domain_graph(detected, domain_mask, edges)
            rows.append({
                "slide_id": str(slide_id), "gene_id": str(gene_id), "K": int(k),
                "domain": str(domain), "n_spots": int(domain_mask.sum()),
                "n_ring_spots": int(ring_mask.sum()), "ring_lcb95_mean": lcb,
                "largest_component_fraction": lcf,
                "local_ring_source_certified": bool(lcb > 0 and lcf >= float(min_lcf)),
            })
    return pd.DataFrame(rows, columns=list(_RING_COLUMNS))


def _domain_valid_population(mask: np.ndarray | None) -> np.ndarray | None:
    if mask is None:
        return None
    valid = np.asarray(mask, dtype=bool)
    return None if valid.all() else valid


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    out = np.ones(p.shape, dtype=np.float64)
    valid = np.isfinite(p)
    values = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * ranked.size / np.arange(1, ranked.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    out[valid] = restored
    return out


def _grouped_bh(frame: pd.DataFrame, p_column: str) -> np.ndarray:
    q_values = np.ones(len(frame), dtype=np.float64)
    columns = [column for column in ("slide_id", "gene_id") if column in frame.columns]
    groups = frame.groupby(columns, sort=False).groups.values() if columns else [frame.index]
    for indices in groups:
        positions = frame.index.get_indexer(indices)
        p_values = frame.loc[indices, p_column].to_numpy(dtype=np.float64)
        q_values[positions] = _benjamini_hochberg(p_values)
    return q_values


def _empirical_upper_p(observed: float, null: np.ndarray) -> float:
    values = np.asarray(null, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float((1 + np.sum(values >= float(observed))) / (values.size + 1))


def _active_block_permutations(
    permutation_indices: np.ndarray,
    active_blocks: np.ndarray,
) -> np.ndarray:
    permutation = np.asarray(permutation_indices, dtype=np.int64)
    active = np.asarray(active_blocks, dtype=np.int64)
    if not len(permutation):
        return np.empty((0, active.size), dtype=np.int64)
    active_set = np.zeros(max(int(permutation.max()) + 1, int(active.max()) + 1), dtype=bool)
    active_set[active] = True
    return np.asarray([row[active_set[row]] for row in permutation], dtype=np.int64)


def _single_round_conditional_source_evidence(
    expression: np.ndarray,
    labels_by_k: Mapping[int, np.ndarray],
    permutation_context: SlidePermutationContext,
    primary_evidence: pd.DataFrame,
    *,
    slide_id: str,
    gene_id: str,
    min_domain_spots: int = 12,
    domain_valid_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    primary_lookup, removed_by_k = _primary_source_lookup(
        primary_evidence, labels_by_k, slide_id=slide_id, gene_id=gene_id
    )
    center = np.asarray(expression, dtype=np.float64)
    detected = center > 0
    blocks = np.asarray(permutation_context.blocks, dtype=np.int64)
    if not center.size:
        return pd.DataFrame()
    n_blocks = max(int(blocks.max()) + 1, permutation_context.permutation_indices.shape[1])
    valid = _domain_valid_population(domain_valid_mask)
    rows: list[dict[str, object]] = []

    for k, raw_labels in labels_by_k.items():
        labels = np.asarray(raw_labels).astype(str)
        removed = removed_by_k.get(int(k), set())
        remaining = ~np.isin(labels, list(removed)) if removed else np.ones(labels.size, dtype=bool)
        if valid is not None:
            remaining &= valid
        block_null = _remaining_block_null(
            center, detected, blocks, remaining,
            permutation_context.permutation_indices, n_blocks,
        )
        if block_null is None:
            continue
        active_blocks, perm_mean, perm_prevalence = block_null

        for domain in sorted(set(labels[remaining].tolist())):
            domain_mask = remaining & (labels == domain)
            background_mask = remaining & ~domain_mask
            if (
                int(domain_mask.sum()) < int(min_domain_spots)
                or int(background_mask.sum()) < int(min_domain_spots)
            ):
                continue
            statistics = _conditional_domain_statistics(
                center, detected, blocks, domain_mask, background_mask,
                active_blocks, perm_mean, perm_prevalence, n_blocks,
            )
            primary_row = primary_lookup.get((int(k), str(domain)), {})
            rows.append(
                {
                    "slide_id": str(slide_id),
                    "gene_id": str(gene_id),
                    "K": int(k),
                    "domain": str(domain),
                    "n_spots": int(domain_mask.sum()),
                    "n_background_spots": int(background_mask.sum()),
                    **statistics,
                    "p_join": float(primary_row.get("p_join", 1.0)),
                }
            )
    return pd.DataFrame(rows)


def _primary_source_lookup(
    primary_evidence: pd.DataFrame,
    labels_by_k: Mapping[int, np.ndarray],
    *,
    slide_id: str,
    gene_id: str,
) -> tuple[dict[tuple[int, str], Mapping[str, Any]], dict[int, set[str]]]:
    filtered_primary = primary_evidence
    if "slide_id" in filtered_primary.columns:
        filtered_primary = filtered_primary[filtered_primary["slide_id"].astype(str).eq(str(slide_id))]
    if "gene_id" in filtered_primary.columns:
        filtered_primary = filtered_primary[filtered_primary["gene_id"].astype(str).eq(str(gene_id))]
    primary_lookup: dict[tuple[int, str], Mapping[str, Any]] = {}
    removed_by_k: dict[int, set[str]] = {int(k): set() for k in labels_by_k}
    for row in filtered_primary.to_dict("records"):
        primary_lookup[(int(row["K"]), str(row["domain"]))] = row
        if bool(row["source_certified_primary"]):
            removed_by_k.setdefault(int(row["K"]), set()).add(str(row["domain"]))
    return primary_lookup, removed_by_k


def _remaining_block_null(
    center: np.ndarray,
    detected: np.ndarray,
    blocks: np.ndarray,
    remaining: np.ndarray,
    permutation_indices: np.ndarray,
    n_blocks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    block_count = np.bincount(blocks[remaining], minlength=n_blocks).astype(np.float64)
    active_blocks = np.flatnonzero(block_count > 0)
    if active_blocks.size < 2:
        return None
    permutation = _active_block_permutations(permutation_indices, active_blocks)
    block_sum = np.bincount(
        blocks[remaining], weights=center[remaining], minlength=n_blocks
    ).astype(np.float64)
    block_detected = np.bincount(
        blocks[remaining], weights=detected[remaining], minlength=n_blocks
    ).astype(np.float64)
    block_mean = np.divide(
        block_sum, block_count, out=np.zeros(n_blocks, dtype=np.float64), where=block_count > 0
    )
    block_prevalence = np.divide(
        block_detected, block_count, out=np.zeros(n_blocks, dtype=np.float64), where=block_count > 0
    )
    return active_blocks, block_mean[permutation], block_prevalence[permutation]


def _conditional_domain_statistics(
    center: np.ndarray,
    detected: np.ndarray,
    blocks: np.ndarray,
    domain_mask: np.ndarray,
    background_mask: np.ndarray,
    active_blocks: np.ndarray,
    perm_mean: np.ndarray,
    perm_prevalence: np.ndarray,
    n_blocks: int,
) -> dict[str, float]:
    weights_in = np.bincount(blocks[domain_mask], minlength=n_blocks).astype(np.float64)[active_blocks]
    weights_out = np.bincount(blocks[background_mask], minlength=n_blocks).astype(np.float64)[active_blocks]
    in_den = max(float(weights_in.sum()), 1.0)
    out_den = max(float(weights_out.sum()), 1.0)
    null_mean = (
        np.einsum("b,pb->p", weights_in, perm_mean, optimize=True) / in_den
        - np.einsum("b,pb->p", weights_out, perm_mean, optimize=True) / out_den
    )
    null_prevalence = (
        np.einsum("b,pb->p", weights_in, perm_prevalence, optimize=True) / in_den
        - np.einsum("b,pb->p", weights_out, perm_prevalence, optimize=True) / out_den
    )
    delta_mean = float(center[domain_mask].mean() - center[background_mask].mean())
    delta_prevalence = float(detected[domain_mask].mean() - detected[background_mask].mean())
    return {
        "delta_mean": delta_mean,
        "delta_prevalence": delta_prevalence,
        "p_amount": _empirical_upper_p(delta_mean, null_mean),
        "p_prevalence": _empirical_upper_p(delta_prevalence, null_prevalence),
    }


def _route_matrix(
    evidence: pd.DataFrame,
    flag_column: str,
    labels_by_k: Mapping[int, np.ndarray],
    n_spots: int,
) -> np.ndarray:
    k_values = [int(k) for k in labels_by_k]
    matrix = np.zeros((len(k_values), int(n_spots)), dtype=bool)
    k_to_row = {k: index for index, k in enumerate(k_values)}
    if evidence.empty or flag_column not in evidence.columns:
        return matrix
    for row in evidence.to_dict("records"):
        k = int(row["K"])
        if k not in k_to_row or not bool(row[flag_column]):
            continue
        matrix[k_to_row[k], np.asarray(labels_by_k[k]).astype(str) == str(row["domain"])] = True
    return matrix
