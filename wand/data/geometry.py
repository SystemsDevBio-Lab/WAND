"""Spatial neighborhood graphs, five-scale ring geometry, and log-CPM moments."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from ..constants import SCALE_NAMES


def spot_library_size(mat) -> np.ndarray:
    """Return per-spot library sizes, bounded below by one."""
    if sparse.issparse(mat):
        lib = np.asarray(mat.sum(axis=1)).ravel()
    else:
        lib = np.asarray(mat, dtype=np.float32).sum(axis=1)
    return np.maximum(lib.astype(np.float32), 1.0)


def log_cpm_columns(mat, indices: Sequence[int], libsize: np.ndarray) -> np.ndarray:
    """Extract selected columns as nonnegative log1p counts per ten thousand."""
    if not indices:
        return np.zeros((mat.shape[0], 0), dtype=np.float32)
    if sparse.issparse(mat):
        sub = mat[:, list(indices)].astype(np.float32).tocsr()
        sub = sub.multiply((1.0e4 / libsize)[:, None])
        out = sub.toarray().astype(np.float32)
    else:
        out = np.asarray(mat[:, list(indices)], dtype=np.float32) * (1.0e4 / libsize)[:, None]
    return np.log1p(np.maximum(out, 0.0)).astype(np.float32)


_TIE_RTOL = 1e-12
_FAST_PATH_MARGIN = 1e-9


def _sort_tie_broken_candidates(
    candidates: np.ndarray,
    squared: np.ndarray,
    ranks: np.ndarray,
) -> np.ndarray:
    """Order candidate indices by squared distance with deterministic rank tie-breaking."""
    order = np.argsort(squared, kind="stable")
    ordered_candidates = candidates[order]
    ordered_squared = squared[order]
    start = 0
    count = len(ordered_candidates)
    while start < count:
        end = start + 1
        while end < count and np.isclose(
            ordered_squared[end], ordered_squared[start], rtol=_TIE_RTOL, atol=0.0
        ):
            end += 1
        if end - start > 1:
            segment = ordered_candidates[start:end]
            ordered_candidates[start:end] = segment[np.argsort(ranks[segment], kind="stable")]
        start = end
    return ordered_candidates


def deterministic_knn_indices(
    coords: np.ndarray,
    n_neighbors: int,
    *,
    spot_ids: Sequence[object] | None = None,
) -> np.ndarray:
    """Compute deterministic k-NN indices with tie-breaking by spot ID rank."""
    points = np.asarray(coords, dtype=np.float64)
    n_spots = len(points)
    k = min(int(n_neighbors), max(n_spots - 1, 0))
    result = np.empty((n_spots, k), dtype=np.int64)
    if k == 0:
        return result
    if spot_ids is None:
        ranks = np.arange(n_spots, dtype=np.int64)
    else:
        ids = np.asarray(spot_ids, dtype=object).astype(str)
        ranks = np.argsort(np.argsort(ids, kind="stable"), kind="stable")

    tree = cKDTree(points)
    k_query = min(k + 2, n_spots)
    dists, idxs = tree.query(points, k=k_query)

    # A row is window-exact when self is uniquely at distance 0 and the (k+1)-th
    # neighbor lies safely outside the tie-breaking ball radius.
    self_at_zero = idxs[:, 0] == np.arange(n_spots, dtype=np.int64)
    no_zero_tie = dists[:, 1] > 0.0
    if k_query == k + 2:
        no_boundary_tie = dists[:, k + 1] > dists[:, k] * (1.0 + _FAST_PATH_MARGIN)
    else:
        no_boundary_tie = np.ones(n_spots, dtype=bool)
    in_window = self_at_zero & no_zero_tie & no_boundary_tie

    if np.any(in_window):
        window_rows = np.flatnonzero(in_window)
        cand = idxs[window_rows, 1 : k + 1].astype(np.int64, copy=False)
        diff = points[cand] - points[window_rows, None, :]
        sq = np.square(diff).sum(axis=2)

        if k == 1:
            result[window_rows] = cand
        else:
            strictly_ordered = np.all(sq[:, 1:] > sq[:, :-1] * (1.0 + _FAST_PATH_MARGIN), axis=1)
            if np.any(strictly_ordered):
                result[window_rows[strictly_ordered]] = cand[strictly_ordered]

            internal_tie_mask = ~strictly_ordered
            if np.any(internal_tie_mask):
                tie_rows = window_rows[internal_tie_mask]
                tie_cand = cand[internal_tie_mask]
                tie_sq = sq[internal_tie_mask]
                sq_min = tie_sq.min(axis=1)
                sq_max = tie_sq.max(axis=1)
                all_tied = np.isclose(sq_max, sq_min, rtol=_TIE_RTOL, atol=0.0)
                if np.any(all_tied):
                    all_tied_cand = tie_cand[all_tied]
                    rank_order = np.argsort(ranks[all_tied_cand], axis=1, kind="stable")
                    result[tie_rows[all_tied]] = np.take_along_axis(all_tied_cand, rank_order, axis=1)
                for idx in np.flatnonzero(~all_tied):
                    result[tie_rows[idx]] = _sort_tie_broken_candidates(
                        tie_cand[idx], tie_sq[idx], ranks
                    )

    fallback_rows = np.flatnonzero(~in_window)
    if fallback_rows.size:
        radii = np.nextafter(dists[fallback_rows, k] * (1.0 + _TIE_RTOL), np.inf)
        balls = tree.query_ball_point(points[fallback_rows], r=radii)
        for row, raw_candidates in zip(fallback_rows.tolist(), balls):
            candidates = np.asarray(raw_candidates, dtype=np.int64)
            candidates = candidates[candidates != row]
            squared = np.square(points[candidates] - points[row]).sum(axis=1)
            result[row] = _sort_tie_broken_candidates(candidates, squared, ranks)[:k]
    return result


def ring_indices(
    coords: np.ndarray,
    ks: Sequence[int],
    distance_multiplier: float,
) -> list[list[np.ndarray]]:
    """Return center and four disjoint spatial rings for each spot."""
    coords = np.asarray(coords, dtype=np.float32)
    n = coords.shape[0]
    if n == 0:
        return []
    if n == 1:
        empty = np.empty((0,), dtype=np.int64)
        return [[np.asarray([0], dtype=np.int64), empty, empty, empty, empty]]
    max_k = min(max(int(k) for k in ks), n - 1)
    nbrs = NearestNeighbors(n_neighbors=max_k + 1).fit(coords)
    raw_distances, raw_indices = nbrs.kneighbors(coords)
    distances = np.empty((n, max_k), dtype=raw_distances.dtype)
    indices = np.empty((n, max_k), dtype=np.int64)
    for i in range(n):
        row_idx = raw_indices[i]
        row_dist = raw_distances[i]
        not_self = row_idx != i
        if np.all(not_self):
            indices[i] = row_idx[:max_k]
            distances[i] = row_dist[:max_k]
        else:
            indices[i] = row_idx[not_self][:max_k]
            distances[i] = row_dist[not_self][:max_k]
    positive = distances[distances > 0]
    median_spacing = float(np.median(positive)) if positive.size else 1.0
    cutoff = median_spacing * float(distance_multiplier)
    local_k, near_k, meso_k, outer_k = [min(int(k), max_k) for k in ks]
    bounds = [(0, 0), (0, local_k), (local_k, near_k), (near_k, meso_k), (meso_k, outer_k)]
    rings: list[list[np.ndarray]] = []
    for i in range(n):
        per_spot = [np.asarray([i], dtype=np.int64)]
        for start, stop in bounds[1:]:
            idx = indices[i, start:stop]
            dist = distances[i, start:stop]
            per_spot.append(idx[dist <= cutoff].astype(np.int64))
        rings.append(per_spot)
    return rings


def precompute_ring_moments(
    expr: np.ndarray,
    rings: list[list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate expression mean, detection fraction, and standard deviation by ring."""
    expr = np.asarray(expr, dtype=np.float32)
    n_spots, n_genes = expr.shape
    n_scales = len(SCALE_NAMES)
    mean = np.zeros((n_spots, n_scales, n_genes), dtype=np.float32)
    detect = np.zeros_like(mean)
    std = np.zeros_like(mean)
    detected = (expr > 0).astype(np.float32)
    squared = expr * expr
    row_ids = np.arange(n_spots, dtype=np.int64)
    for scale_idx in range(n_scales):
        scale_neighbors = [spot_rings[scale_idx] for spot_rings in rings]
        lengths = np.asarray([len(x) for x in scale_neighbors], dtype=np.int64)
        nonempty = lengths > 0
        if not np.any(nonempty):
            continue
        rows = np.repeat(row_ids, lengths)
        cols = np.concatenate([x for x in scale_neighbors if len(x) > 0]).astype(np.int64, copy=False)
        weights = np.repeat(
            np.divide(
                1.0,
                lengths,
                out=np.zeros_like(lengths, dtype=np.float32),
                where=nonempty,
            ),
            lengths,
        )
        aggregate = sparse.csr_matrix(
            (weights, (rows, cols)), shape=(n_spots, n_spots), dtype=np.float32
        )
        scale_mean = np.asarray(aggregate @ expr, dtype=np.float32)
        scale_detect = np.asarray(aggregate @ detected, dtype=np.float32)
        second_moment = np.asarray(aggregate @ squared, dtype=np.float32)
        mean[:, scale_idx, :] = scale_mean
        detect[:, scale_idx, :] = scale_detect
        std[:, scale_idx, :] = np.sqrt(
            np.maximum(second_moment - scale_mean * scale_mean, 0.0)
        ).astype(np.float32)
    return mean, detect, std
