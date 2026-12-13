"""
tests/test_hybrid.py
--------------------
Unit tests for engine/hybrid.py (HybridSearch and reciprocal_rank_fusion).
"""

import numpy as np
import pytest

from engine import BM25Index, BruteForceIndex, HNSWIndex, HybridSearch, reciprocal_rank_fusion


class TestReciprocalRankFusion:
    """Tests for the pure RRF fusion function."""

    def test_rrf_fuses_and_rewards_overlap(self):
        dense = [
            {"id": "d1", "score": 0.95},
            {"id": "d2", "score": 0.90},
        ]
        sparse = [
            {"id": "d2", "score": 8.0},
            {"id": "d3", "score": 5.0},
        ]
        fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60, top_k=3)

        # d2 appears at rank 2 in dense (1/62) + rank 1 in sparse (1/61) -> highest
        assert fused[0]["id"] == "d2"
        expected_d2 = (1.0 / 62.0) + (1.0 / 61.0)
        assert fused[0]["score"] == pytest.approx(expected_d2, abs=1e-9)
        assert len(fused) == 3

    def test_rrf_validation(self):
        with pytest.raises(ValueError, match="rrf_k"):
            reciprocal_rank_fusion([], rrf_k=0)
        with pytest.raises(ValueError, match="top_k"):
            reciprocal_rank_fusion([], top_k=0)


class TestHybridSearch:
    """Tests for HybridSearch combining dense VectorIndex + BM25Index."""

    def test_hybrid_with_brute_force_and_bm25(self):
        ids = ["doc_a", "doc_b", "doc_c"]
        texts = [
            "neural embeddings semantic similarity",
            "hnsw graph nearest neighbor vector search",
            "unrelated culinary recipe",
        ]
        vectors = np.array(
            [
                [0.9, 0.1, 0.0],   # doc_a: strong dense match
                [0.85, 0.15, 0.0], # doc_b: strong dense + exact keyword match
                [0.0, 0.0, 1.0],   # doc_c
            ],
            dtype=np.float32,
        )

        dense = BruteForceIndex(metric="cosine")
        dense.add(ids, vectors)
        sparse = BM25Index()
        sparse.add(ids, texts)

        hybrid = HybridSearch(dense, sparse, rrf_k=60)
        assert len(hybrid) == 3

        results = hybrid.search(
            query_text="hnsw vector search",
            query_vector=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            top_k=2,
        )
        assert len(results) == 2
        assert results[0]["id"] == "doc_b"
        assert results[0]["score"] > results[1]["score"]

    def test_hybrid_works_with_hnsw_index(self):
        ids = ["d1", "d2", "d3"]
        vectors = np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32
        )
        dense = HNSWIndex(metric="cosine", M=4, ef_construction=20, ef_search=20, seed=1)
        dense.add(ids, vectors)
        sparse = BM25Index()
        sparse.add(ids, ["alpha gamma delta", "beta", "alpha"])

        hybrid = HybridSearch(dense, sparse)
        res = hybrid.search("alpha", np.array([0.7, 0.7], dtype=np.float32), top_k=3)
        assert len(res) == 3
        assert res[0]["id"] == "d3"

    def test_single_source_fallback_dense_only(self):
        dense = BruteForceIndex()
        dense.add(["d1", "d2"], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        sparse = BM25Index()  # empty sparse index

        hybrid = HybridSearch(dense, sparse)
        res = hybrid.search("anything", np.array([1.0, 0.0], dtype=np.float32), top_k=2)
        assert [r["id"] for r in res] == ["d1", "d2"]

    def test_single_source_fallback_sparse_only(self):
        dense = BruteForceIndex()  # empty dense index
        sparse = BM25Index()
        sparse.add(["d1", "d2"], ["vector search", "cooking pasta"])

        hybrid = HybridSearch(dense, sparse)
        res = hybrid.search("vector", query_vector=None, top_k=2)
        assert [r["id"] for r in res] == ["d1"]

    def test_both_empty_raises(self):
        hybrid = HybridSearch(BruteForceIndex(), BM25Index())
        with pytest.raises(ValueError, match="empty"):
            hybrid.search("hello", np.array([1.0, 0.0], dtype=np.float32))
