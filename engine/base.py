"""
engine/base.py
--------------
Abstract base class that defines the shared interface for every vector index
in this project (BruteForceIndex, HNSWIndex, etc.).

All concrete implementations must inherit from VectorIndex and implement
the three abstract methods: add, search, and __len__.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class VectorIndex(ABC):
    """
    Abstract interface that every vector index must satisfy.

    Implementations
    ---------------
    BruteForceIndex  : engine/brute_force.py  (exact search, O(N·D))
    HNSWIndex        : engine/hnsw.py          (approximate search)

    Score convention
    ----------------
    All search results use **higher-is-better** scoring.
    - Cosine similarity : range [-1, 1], higher = more similar.
    - Euclidean distance is converted to a similarity score before returning,
      so callers never need to know which metric was used internally.

    Validation contract (all concrete implementations must enforce)
    -----------------------------------------------
    - ``vectors`` must be a 2-D float32 numpy array of shape (N, D).
    - ``ids`` must be a list of strings with length == N.
    - All vectors added to the same index must share the same dimension D.
    - ``query_vector`` must be 1-D with length == D.
    - ``top_k`` must be a positive integer.
    """

    @abstractmethod
    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        """
        Add vectors to the index.

        Parameters
        ----------
        ids : list[str]
            Unique string identifiers, one per vector.
            Length must equal ``vectors.shape[0]``.
        vectors : np.ndarray
            2-D array of shape (N, D), dtype float32.
            N = number of vectors to add, D = vector dimension.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``len(ids) != vectors.shape[0]``, dimensions are inconsistent
            with previously added vectors, or ``vectors`` is not 2-D.
        TypeError
            If ``ids`` is not a list of strings or ``vectors`` is not an
            ndarray.
        """

    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int = 10
    ) -> list[dict[str, Any]]:
        """
        Find the top-k most similar vectors to the query.

        Parameters
        ----------
        query_vector : np.ndarray
            1-D array of shape (D,), dtype float32.
        top_k : int, optional
            Number of results to return (default 10).
            Implementations should clamp this to ``len(self)`` when
            ``top_k`` exceeds the number of indexed vectors.

        Returns
        -------
        list[dict[str, Any]]
            Results sorted best-first. Every element is a dict::

                {"id": "doc_001", "score": 0.98}

            ``score`` is always higher-is-better (float).

        Raises
        ------
        ValueError
            If the index is empty, or ``query_vector`` dimension does not
            match the indexed dimension.
        """

    @abstractmethod
    def __len__(self) -> int:
        """
        Return the number of vectors currently stored in the index.

        Returns
        -------
        int
            Count of indexed vectors. Returns 0 when the index is empty.
        """
