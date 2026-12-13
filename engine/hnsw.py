"""
engine/hnsw.py
--------------
From-scratch Hierarchical Navigable Small World (HNSW) approximate
nearest-neighbor vector index (Malkov & Yashunin, 2018).

Implements:
- Multi-layer proximity graph with probabilistic level assignment (mL = 1 / ln(M))
- Greedy upper-layer traversal (ef = 1)
- Beam search on layer 0 (ef_search / ef_construction)
- Bidirectional neighbor linking with heuristic neighbor selection & pruning
- Unified higher-is-better scoring matching BruteForceIndex
"""

import heapq
import math
from typing import Any

import numpy as np

from engine.base import VectorIndex

_VALID_METRICS = ("cosine", "euclidean")


class HNSWIndex(VectorIndex):
    """
    Approximate Nearest Neighbor index using a custom HNSW graph.

    Parameters
    ----------
    metric : str, optional
        Distance/similarity metric: ``"cosine"`` (default) or ``"euclidean"``.
    M : int, optional
        Maximum number of connections per node on upper layers (default 16).
        Layer 0 allows up to ``2 * M`` connections. Must be >= 2.
    ef_construction : int, optional
        Beam width during index construction (default 200). Must be >= 1.
    ef_search : int, optional
        Beam width during query search (default 50). Must be >= 1.
    seed : int | None, optional
        Optional random seed for reproducible level generation.
    """

    def __init__(
        self,
        metric: str = "cosine",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int | None = None,
    ) -> None:
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}. Must be one of {_VALID_METRICS}."
            )
        if isinstance(M, bool) or not isinstance(M, int) or M < 2:
            raise ValueError(f"M must be an integer >= 2, got {M!r}.")
        if (
            isinstance(ef_construction, bool)
            or not isinstance(ef_construction, int)
            or ef_construction < 1
        ):
            raise ValueError(
                f"ef_construction must be an integer >= 1, got {ef_construction!r}."
            )
        if isinstance(ef_search, bool) or not isinstance(ef_search, int) or ef_search < 1:
            raise ValueError(
                f"ef_search must be an integer >= 1, got {ef_search!r}."
            )

        self.metric: str = metric
        self.M: int = M
        self.M_max: int = M
        self.M_max0: int = 2 * M
        self.ef_construction: int = ef_construction
        self.ef_search: int = ef_search
        self.mL: float = 1.0 / math.log(M)
        self._rng = np.random.default_rng(seed)

        self._ids: list[str] = []
        self._id_set: set[str] = set()
        self._vectors: list[np.ndarray] = []
        self._norms: list[float] = []
        self._dim: int | None = None

        # _layers[level][node_idx] -> list of neighbor node_idx
        self._layers: list[dict[int, list[int]]] = []
        self._entry_point: int | None = None
        self._max_level: int = -1

    @property
    def dimension(self) -> int | None:
        """Return the vector dimension D, or None if the index is empty."""
        return self._dim

    def _sample_level(self) -> int:
        """Sample an insertion layer using exponentially decaying probability."""
        u = max(float(self._rng.random()), 1e-12)
        return int(-math.log(u) * self.mL)

    def _distance_vec(
        self, query: np.ndarray, query_norm: float, node_idx: int
    ) -> float:
        """Compute internal distance (lower = closer) between query and node."""
        target = self._vectors[node_idx]
        if self.metric == "cosine":
            target_norm = self._norms[node_idx]
            if query_norm == 0.0 or target_norm == 0.0:
                sim = 0.0
            else:
                sim = float(np.dot(query, target) / (query_norm * target_norm))
                sim = max(-1.0, min(1.0, sim))
            return 1.0 - sim
        return float(np.linalg.norm(query - target))

    def _distance_to_score(self, dist: float) -> float:
        """Convert internal distance to higher-is-better score."""
        if self.metric == "cosine":
            return float(1.0 - dist)
        return float(1.0 / (1.0 + dist))

    def _greedy_search_layer(
        self,
        query: np.ndarray,
        query_norm: float,
        entry_id: int,
        entry_dist: float,
        level: int,
    ) -> tuple[int, float]:
        """Greedy descent (ef=1) on an upper layer to find the local minimum."""
        curr_id = entry_id
        curr_dist = entry_dist
        changed = True
        layer = self._layers[level]

        while changed:
            changed = False
            for nb_id in layer.get(curr_id, ()):
                d = self._distance_vec(query, query_norm, nb_id)
                if d < curr_dist:
                    curr_dist = d
                    curr_id = nb_id
                    changed = True

        return curr_id, curr_dist

    def _search_layer(
        self,
        query: np.ndarray,
        query_norm: float,
        entry_id: int,
        ef: int,
        level: int,
    ) -> list[tuple[float, int]]:
        """
        Beam search on a single layer returning up to ``ef`` closest nodes
        as ``[(dist, node_id), ...]`` sorted ascending by distance.
        """
        entry_dist = self._distance_vec(query, query_norm, entry_id)
        visited: set[int] = {entry_id}

        # Min-heap of candidates to explore: (dist, node_id)
        candidates: list[tuple[float, int]] = [(entry_dist, entry_id)]
        # Max-heap of best results found so far: (-dist, node_id)
        results: list[tuple[float, int]] = [(-entry_dist, entry_id)]
        layer = self._layers[level]

        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            furthest_dist = -results[0][0]
            if c_dist > furthest_dist and len(results) >= ef:
                break

            for nb_id in layer.get(c_id, ()):
                if nb_id in visited:
                    continue
                visited.add(nb_id)

                nb_dist = self._distance_vec(query, query_norm, nb_id)
                furthest_dist = -results[0][0]

                if nb_dist < furthest_dist or len(results) < ef:
                    heapq.heappush(candidates, (nb_dist, nb_id))
                    heapq.heappush(results, (-nb_dist, nb_id))
                    if len(results) > ef:
                        heapq.heappop(results)

        sorted_results = [(-neg_d, nid) for neg_d, nid in results]
        sorted_results.sort(key=lambda item: item[0])
        return sorted_results

    def _select_neighbors_heuristic(
        self,
        candidates: list[tuple[float, int]],
        max_neighbors: int,
    ) -> list[int]:
        """
        HNSW Algorithm 4 heuristic neighbor selection.

        Prefers diverse neighbors that are closer to the base node than to
        already-selected neighbors, keeping pruned candidates if needed to
        fill up to ``max_neighbors``.
        """
        if len(candidates) <= max_neighbors:
            return [nid for _, nid in candidates]

        selected: list[int] = []
        discarded: list[tuple[float, int]] = []

        for dist_to_base, cand_id in candidates:
            if len(selected) >= max_neighbors:
                break
            cand_vec = self._vectors[cand_id]
            cand_norm = self._norms[cand_id]

            closer_to_selected = False
            for sel_id in selected:
                if self._distance_vec(cand_vec, cand_norm, sel_id) < dist_to_base:
                    closer_to_selected = True
                    break

            if not closer_to_selected:
                selected.append(cand_id)
            else:
                discarded.append((dist_to_base, cand_id))

        # Keep pruned connections if we haven't reached max_neighbors.
        for _, cand_id in discarded:
            if len(selected) >= max_neighbors:
                break
            selected.append(cand_id)

        return selected

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        """
        Add vectors and their string IDs into the HNSW graph.

        Parameters
        ----------
        ids : list[str]
            Unique non-empty string identifiers, length N.
        vectors : np.ndarray
            2-D array of shape (N, D), convertible to ``np.float32``.
        """
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise TypeError("ids must be a list of strings.")
        if not isinstance(vectors, np.ndarray):
            raise TypeError(
                f"vectors must be a numpy ndarray, got {type(vectors).__name__}."
            )
        if vectors.ndim != 2:
            raise ValueError(
                f"vectors must be a 2-D array of shape (N, D), got shape {vectors.shape}."
            )
        if len(ids) == 0 or vectors.shape[0] == 0:
            raise ValueError("Cannot add an empty batch of vectors.")
        if len(ids) != vectors.shape[0]:
            raise ValueError(
                f"Length mismatch: got {len(ids)} ids for {vectors.shape[0]} vectors."
            )
        if vectors.shape[1] == 0:
            raise ValueError("Vector dimension D must be at least 1.")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contains NaN or Inf values.")

        if any(doc_id.strip() == "" for doc_id in ids):
            raise ValueError("ids must not contain empty or whitespace-only strings.")
        if len(set(ids)) != len(ids):
            raise ValueError("ids contains duplicate identifiers within the batch.")
        duplicates = self._id_set.intersection(ids)
        if duplicates:
            sample = sorted(duplicates)[0]
            raise ValueError(f"Duplicate id already exists in index: {sample!r}.")

        dim = vectors.shape[1]
        if self._dim is not None and dim != self._dim:
            raise ValueError(
                f"Dimension mismatch: index has dimension {self._dim}, "
                f"got vectors with dimension {dim}."
            )
        if self._dim is None:
            self._dim = dim

        vecs_f32 = np.ascontiguousarray(vectors, dtype=np.float32)

        for doc_id, row in zip(ids, vecs_f32):
            vec = np.ascontiguousarray(row.copy(), dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            node_id = len(self._ids)
            self._ids.append(doc_id)
            self._id_set.add(doc_id)
            self._vectors.append(vec)
            self._norms.append(norm)

            level = self._sample_level()
            while len(self._layers) <= level:
                self._layers.append({})
            for l in range(level + 1):
                self._layers[l][node_id] = []

            if self._entry_point is None:
                self._entry_point = node_id
                self._max_level = level
                continue

            curr_id = self._entry_point
            curr_dist = self._distance_vec(vec, norm, curr_id)

            # Phase 1: Greedy descent from top layer down to level + 1.
            for l in range(self._max_level, level, -1):
                curr_id, curr_dist = self._greedy_search_layer(
                    vec, norm, curr_id, curr_dist, l
                )

            # Phase 2: Beam search and bidirectional linking from min(level, max_level) to 0.
            for l in range(min(level, self._max_level), -1, -1):
                candidates = self._search_layer(
                    vec, norm, curr_id, self.ef_construction, l
                )
                max_conn = self.M_max0 if l == 0 else self.M_max
                neighbors = self._select_neighbors_heuristic(candidates, max_conn)

                self._layers[l][node_id] = list(neighbors)
                for nb_id in neighbors:
                    nb_links = self._layers[l][nb_id]
                    if node_id not in nb_links:
                        nb_links.append(node_id)
                    if len(nb_links) > max_conn:
                        nb_vec = self._vectors[nb_id]
                        nb_norm = self._norms[nb_id]
                        scored = sorted(
                            (
                                (self._distance_vec(nb_vec, nb_norm, nid), nid)
                                for nid in nb_links
                            ),
                            key=lambda item: item[0],
                        )
                        self._layers[l][nb_id] = self._select_neighbors_heuristic(
                            scored, max_conn
                        )

                if candidates:
                    curr_id = candidates[0][1]

            if level > self._max_level:
                self._max_level = level
                self._entry_point = node_id

    def search(
        self, query_vector: np.ndarray, top_k: int = 10
    ) -> list[dict[str, Any]]:
        """
        Find approximate top-k most similar vectors to ``query_vector``.

        Parameters
        ----------
        query_vector : np.ndarray
            1-D array of shape (D,).
        top_k : int, optional
            Number of top results to return (default 10). Clamped to
            ``len(self)`` if ``top_k > len(self)``.

        Returns
        -------
        list[dict[str, Any]]
            Sorted best-first: ``[{"id": str, "score": float}, ...]``.
        """
        if self._entry_point is None or len(self._ids) == 0:
            raise ValueError("Cannot search an empty index.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
        if not isinstance(query_vector, np.ndarray):
            raise TypeError(
                f"query_vector must be a numpy ndarray, got {type(query_vector).__name__}."
            )
        if query_vector.ndim != 1:
            raise ValueError(
                f"query_vector must be 1-D, got shape {query_vector.shape}."
            )
        if query_vector.shape[0] != self._dim:
            raise ValueError(
                f"Dimension mismatch: index has dimension {self._dim}, "
                f"got query_vector with dimension {query_vector.shape[0]}."
            )
        if not np.isfinite(query_vector).all():
            raise ValueError("query_vector contains NaN or Inf values.")

        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))

        curr_id = self._entry_point
        curr_dist = self._distance_vec(q, q_norm, curr_id)

        for l in range(self._max_level, 0, -1):
            curr_id, curr_dist = self._greedy_search_layer(
                q, q_norm, curr_id, curr_dist, l
            )

        k = min(top_k, len(self._ids))
        ef = max(self.ef_search, k)
        candidates = self._search_layer(q, q_norm, curr_id, ef, 0)

        results: list[dict[str, Any]] = []
        for dist, nid in candidates[:k]:
            results.append(
                {
                    "id": self._ids[nid],
                    "score": self._distance_to_score(dist),
                }
            )
        # Ensure strict descending sort by score.
        results.sort(key=lambda item: item["score"], reverse=True)
        return results

    def __len__(self) -> int:
        """Return the number of vectors currently stored in the index."""
        return len(self._ids)

    def __repr__(self) -> str:
        return (
            f"HNSWIndex(metric={self.metric!r}, M={self.M}, "
            f"ef_construction={self.ef_construction}, ef_search={self.ef_search}, "
            f"size={len(self)}, dim={self._dim})"
        )
