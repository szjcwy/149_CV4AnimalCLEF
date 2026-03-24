from typing import Optional

import numpy as np

from .utils import eps_to_similarity_threshold


def _constrained_union_find_clustering(
    similarity: np.ndarray,
    sim_threshold: float,
    anchor_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Constrained hierarchical clustering via descending-similarity agglomeration.

    This is a single-link approximation that still enforces the required cannot-link
    constraint: clusters containing different known anchors cannot be merged.
    """
    n = similarity.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=int)
    parent = np.arange(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    cluster_anchor = np.full(n, -1, dtype=int)
    if anchor_ids is not None and len(anchor_ids) == n:
        cluster_anchor[:] = anchor_ids.astype(int)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        ax, ay = cluster_anchor[rx], cluster_anchor[ry]
        # Only block if both clusters have different known anchors
        if ax != -1 and ay != -1 and ax != ay:
            return

        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1
        # Update anchor: if one has an anchor, the merged root inherits it
        if ax == -1 and ay != -1:
            cluster_anchor[rx] = ay

    tri_i, tri_j = np.triu_indices(n, k=1)
    pair_sims = similarity[tri_i, tri_j]
    valid = np.where(pair_sims >= sim_threshold)[0]
    if valid.size == 0:
        return np.arange(n, dtype=int)
    order = valid[np.argsort(pair_sims[valid])[::-1]]
    for idx in order:
        union(int(tri_i[idx]), int(tri_j[idx]))

    roots = np.array([find(i) for i in range(n)], dtype=int)
    _, relabeled = np.unique(roots, return_inverse=True)
    return relabeled.astype(int)


def run_constrained_hclust(similarity: np.ndarray, threshold: float, anchor_ids: Optional[np.ndarray] = None) -> np.ndarray:
    if similarity.size == 0:
        return np.zeros((0,), dtype=int)
    return _constrained_union_find_clustering(similarity, sim_threshold=float(threshold), anchor_ids=anchor_ids)


def run_dbscan(similarity: np.ndarray, eps: float) -> np.ndarray:
    # Compatibility shim: in v2, discovery uses constrained hierarchical clustering.
    sim_threshold = eps_to_similarity_threshold(eps)
    return run_constrained_hclust(similarity, threshold=sim_threshold)


def query_expansion(features: np.ndarray, k: int = 5, alpha: float = 0.5) -> np.ndarray:
    """Refine features using Top-k nearest neighbors (Discovery Mode Query Expansion)."""
    if features.size == 0 or k <= 0:
        return features
    sim_matrix = np.dot(features, features.T)
    knn_indices = np.argsort(sim_matrix, axis=1)[:, -k:]
    expanded = np.zeros_like(features)
    for i in range(features.shape[0]):
        expanded[i] = features[i] + alpha * np.mean(features[knn_indices[i]], axis=0)
    # Normalization is essential for similarity/distance calculations
    return expanded / (np.linalg.norm(expanded, axis=1, keepdims=True) + 1e-12)

__all__ = [
    '_constrained_union_find_clustering',
    'run_constrained_hclust',
    'run_dbscan',
    'query_expansion',
]
