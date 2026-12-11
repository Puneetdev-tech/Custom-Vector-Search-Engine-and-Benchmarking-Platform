"""
engine/brute_force.py
---------------------
Exact Brute-Force Top-K vector search index.

Scores every indexed vector against the query using vectorised NumPy
operations from ``engine/metrics.py``, guaranteeing 100% exact recall
(O(N · D) per query). Serves as both a production exact-search index for
small-to-medium corpora and the ground-truth baseline for HNSW evaluation.
"""

from typing import Any

import numpy as np

from engine.base import VectorIndex
from engine.metrics import cosine_similarity_batch, euclidean_similarity_batch

_VALID_METRICS = ("cosine", "euclidean")


class BruteForceIndex(VectorIndex):
    """
    Exact Brute-Force vector index supporting cosine and Euclidean similarity.

    Parameters
    ----------
    metric : str, optional
        Similarity metric to use: ``"cosine"`` (default) or ``"euclidean"``.
        Both return higher-is-better scores.

    Raises
    ------
    ValueError
        If ``metric`` is not ``"cosine"`` or ``"euclidean"``.
    """

    def __init__(self, metric: str = "cosine") -> None:
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}. Must be one of {_VALID_METRICS}."
            )
        self.metric: str = metric
        self._ids: list[str] = []
        self._id_set: set[str] = set()
        self._vectors: np.ndarray | None = None
        self._dim: int | None = None

    @property
    def dimension(self) -> int | None:
        """Return the vector dimension D, or None if the index is empty."""
        return self._dim

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        """
        Add vectors and their string IDs to the index.

        Parameters
        ----------
        ids : list[str]
            Unique non-empty string identifiers, length N.
        vectors : np.ndarray
            2-D array of shape (N, D), convertible to ``np.float32``.

        Raises
        ------
        TypeError
            If ``ids`` is not a list of strings or ``vectors`` is not an ndarray.
        ValueError
            If inputs are empty, shapes/dimensions mismatch, values are
            non-finite (NaN/Inf), or any ID is empty or duplicated.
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

        vecs_f32 = np.ascontiguousarray(vectors, dtype=np.float32)

        if self._vectors is None:
            # Copy so caller mutations cannot corrupt internal storage.
            self._vectors = vecs_f32.copy()
            self._dim = dim
        else:
            self._vectors = np.ascontiguousarray(
                np.vstack([self._vectors, vecs_f32]), dtype=np.float32
            )

        self._ids.extend(ids)
        self._id_set.update(ids)

    def search(
        self, query_vector: np.ndarray, top_k: int = 10
    ) -> list[dict[str, Any]]:
        """
        Find the exact top-k most similar vectors to ``query_vector``.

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

        Raises
        ------
        TypeError
            If ``query_vector`` is not a NumPy ndarray.
        ValueError
            If the index is empty, ``top_k`` is not a positive integer,
            ``query_vector`` is not 1-D, dimensions mismatch, or values
            are non-finite.
        """
        if self._vectors is None or len(self._ids) == 0:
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

        if self.metric == "cosine":
            scores = cosine_similarity_batch(q, self._vectors)
        else:
            scores = euclidean_similarity_batch(q, self._vectors)

        k = min(top_k, len(self._ids))
        top_indices = np.argsort(-scores, kind="stable")[:k]

        return [
            {"id": self._ids[int(idx)], "score": float(scores[int(idx)])}
            for idx in top_indices
        ]

    def __len__(self) -> int:
        """Return the number of vectors currently stored in the index."""
        return len(self._ids)

    def __repr__(self) -> str:
        return (
            f"BruteForceIndex(metric={self.metric!r}, "
            f"size={len(self)}, dim={self._dim})"
        )
