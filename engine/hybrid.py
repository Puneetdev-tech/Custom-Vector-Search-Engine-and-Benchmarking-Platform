"""
engine/hybrid.py
----------------
Hybrid retrieval combining dense vector search (BruteForceIndex / HNSWIndex)
with sparse keyword search (BM25Index) via Reciprocal Rank Fusion (RRF).

RRF Formula (Cormack, Clarke & Buettcher, 2009)
----------------------------------------------
For each ranked list :math:`L` and each document :math:`d` appearing at
1-based rank :math:`r_L(d)`:

.. math::
    \\text{RRF}(d) = \\sum_{L} \\frac{1}{k + r_L(d)}

where ``k`` (``rrf_k``, default 60) dampens the impact of high rankings from
a single retriever while rewarding documents ranked well across both.
"""

from typing import Any

import numpy as np

from engine.base import VectorIndex
from engine.bm25 import BM25Index


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """
    Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    ranked_lists : list[list[dict[str, Any]]]
        Each inner list contains ``{"id": str, "score": float}`` sorted
        descending by relevance.
    rrf_k : int, optional
        Smoothing constant (default 60). Must be >= 1.
    top_k : int, optional
        Maximum number of fused results to return (default 10).

    Returns
    -------
    list[dict[str, Any]]
        Fused results sorted descending by RRF score:
        ``[{"id": str, "score": float}]``.
    """
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError(f"rrf_k must be an integer >= 1, got {rrf_k!r}.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

    fused_scores: dict[str, float] = {}
    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            doc_id = item["id"]
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

    if not fused_scores:
        return []

    ranked = sorted(fused_scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return [
        {"id": doc_id, "score": float(score)}
        for doc_id, score in ranked[:top_k]
    ]


class HybridSearch:
    """
    Hybrid search engine combining a dense ``VectorIndex`` and a ``BM25Index``.

    Parameters
    ----------
    dense_index : VectorIndex
        Any concrete ``VectorIndex`` (e.g., ``BruteForceIndex`` or ``HNSWIndex``).
    sparse_index : BM25Index
        A ``BM25Index`` holding the same document IDs.
    rrf_k : int, optional
        Reciprocal Rank Fusion constant (default 60). Must be >= 1.
    """

    def __init__(
        self,
        dense_index: VectorIndex,
        sparse_index: BM25Index,
        rrf_k: int = 60,
    ) -> None:
        if not isinstance(dense_index, VectorIndex):
            raise TypeError("dense_index must be an instance of VectorIndex.")
        if not isinstance(sparse_index, BM25Index):
            raise TypeError("sparse_index must be an instance of BM25Index.")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
            raise ValueError(f"rrf_k must be an integer >= 1, got {rrf_k!r}.")

        self.dense_index: VectorIndex = dense_index
        self.sparse_index: BM25Index = sparse_index
        self.rrf_k: int = rrf_k

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray | None = None,
        top_k: int = 10,
        candidate_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Run hybrid retrieval and fuse dense + sparse rankings with RRF.

        Supports single-source fallback if one of the two indexes is empty
        or if ``query_vector`` is omitted (sparse-only fallback).

        Parameters
        ----------
        query_text : str
            Natural-language query for BM25.
        query_vector : np.ndarray | None
            1-D embedding vector for dense search. If None and dense index
            is empty, falls back to sparse results.
        top_k : int, optional
            Number of fused results to return (default 10).
        candidate_k : int | None, optional
            Number of candidates to retrieve from each index before fusion.
            Defaults to ``max(top_k * 2, 20)``.

        Returns
        -------
        list[dict[str, Any]]
            Sorted descending by RRF score: ``[{"id": str, "score": float}]``.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        if len(self.dense_index) == 0 and len(self.sparse_index) == 0:
            raise ValueError("Cannot search when both dense and sparse indexes are empty.")

        if candidate_k is None:
            fetch_k = max(top_k * 2, 20)
        else:
            if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k <= 0:
                raise ValueError(
                    f"candidate_k must be a positive integer, got {candidate_k!r}."
                )
            fetch_k = max(candidate_k, top_k)

        ranked_lists: list[list[dict[str, Any]]] = []

        if len(self.dense_index) > 0 and query_vector is not None:
            ranked_lists.append(self.dense_index.search(query_vector, top_k=fetch_k))

        if len(self.sparse_index) > 0:
            ranked_lists.append(self.sparse_index.search(query_text, top_k=fetch_k))

        if not ranked_lists:
            raise ValueError(
                "No searchable retriever available (provide query_vector when dense_index is populated)."
            )

        return reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_k=top_k)

    def __len__(self) -> int:
        """Return the number of documents in the larger underlying index."""
        return max(len(self.dense_index), len(self.sparse_index))

    def __repr__(self) -> str:
        return (
            f"HybridSearch(dense={self.dense_index!r}, "
            f"sparse={self.sparse_index!r}, rrf_k={self.rrf_k})"
        )
