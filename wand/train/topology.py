"""Connected-component and graph-distance helpers for spatial weak labels."""

from __future__ import annotations

from collections import deque

import numpy as np


def _structured_join_membership(
    detected: np.ndarray,
    edges: np.ndarray,
    *,
    min_component_size: int = 3,
) -> np.ndarray:
    active = np.asarray(detected, dtype=bool)
    parent = np.arange(active.size, dtype=np.int64)
    size = np.ones(active.size, dtype=np.int64)

    def find(index: int) -> int:
        """Find a spot's connected-component root with path compression."""
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(left: int, right: int) -> None:
        """Merge two detected-spot components by size."""
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        if size[root_left] < size[root_right]:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        size[root_left] += size[root_right]

    for left, right in np.asarray(edges, dtype=np.int64):
        if active[left] and active[right]:
            union(int(left), int(right))

    joined = np.zeros(active.size, dtype=bool)
    for index in np.flatnonzero(active):
        root = find(int(index))
        joined[index] = size[root] >= int(min_component_size)
    return joined


def _graph_distance_to_mask(
    n_spots: int,
    edges: np.ndarray,
    source_mask: np.ndarray,
    *,
    max_depth: int = 3,
) -> np.ndarray:
    distance = np.full(int(n_spots), np.inf, dtype=np.float32)
    adjacency: list[list[int]] = [[] for _ in range(int(n_spots))]
    for left, right in np.asarray(edges, dtype=np.int64):
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))
    queue: deque[int] = deque()
    for index in np.flatnonzero(np.asarray(source_mask, dtype=bool)):
        distance[index] = 0.0
        queue.append(int(index))
    while queue:
        current = queue.popleft()
        if distance[current] >= float(max_depth):
            continue
        for neighbor in adjacency[current]:
            proposed = distance[current] + 1.0
            if proposed < distance[neighbor]:
                distance[neighbor] = proposed
                queue.append(neighbor)
    return distance
