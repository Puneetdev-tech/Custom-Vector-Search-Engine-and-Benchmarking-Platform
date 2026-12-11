"""
tests/test_hnsw.py
------------------
Unit and recall tests for engine/hnsw.py (HNSWIndex).
"""

import numpy as np
import pytest

from engine import BruteForceIndex, HNSWIndex, VectorIndex


class TestHNSWInitialization:
    """Tests for HNSWIndex constructor and parameter validation."""

    def test_is_vector_index_subclass(self):
        idx = HNSWIndex()
        assert isinstance(idx, VectorIndex)
        assert len(idx) == 0
        assert idx.dimension is None

    def test_invalid_parameters_raise(self):
        with pytest.raises(ValueError, match="Unsupported metric"):
            HNSWIndex(metric="dot")
        with pytest.raises(ValueError, match="M must be"):
            HNSWIndex(M=1)
        with pytest.raises(ValueError, match="ef_construction"):
            HNSWIndex(ef_construction=0)
        with pytest.raises(ValueError, match="ef_search"):
            HNSWIndex(ef_search=0)
        with pytest.raises(ValueError, match="M must be"):
            HNSWIndex(M=True)  # type: ignore[arg-type]


class TestHNSWAddAndValidation:
    """Tests for adding vectors, incremental inserts, and input validation."""

    def test_single_vector_add_and_search(self):
        idx = HNSWIndex(metric="cosine", seed=42)
        idx.add(["only"], np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
        assert len(idx) == 1
        assert idx.dimension == 3

        res = idx.search(np.array([1.0, 2.0, 3.0], dtype=np.float32), top_k=5)
        assert len(res) == 1
        assert res[0]["id"] == "only"
        assert res[0]["score"] == pytest.approx(1.0, abs=1e-5)

    def test_incremental_adds(self):
        idx = HNSWIndex(metric="euclidean", M=4, ef_construction=20, ef_search=20, seed=7)
        idx.add(["a", "b"], np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32))
        idx.add(["c"], np.array([[0.5, 0.0]], dtype=np.float32))
        assert len(idx) == 3

        res = idx.search(np.array([0.4, 0.0], dtype=np.float32), top_k=2)
        assert [r["id"] for r in res] == ["c", "a"]

    def test_validation_errors(self):
        idx = HNSWIndex(seed=1)
        with pytest.raises(ValueError, match="empty"):
            idx.search(np.array([1.0, 0.0], dtype=np.float32))
        with pytest.raises(ValueError, match="empty"):
            idx.add([], np.empty((0, 2), dtype=np.float32))
        with pytest.raises(TypeError, match="list of strings"):
            idx.add([123], np.ones((1, 2), dtype=np.float32))  # type: ignore[list-item]
        with pytest.raises(ValueError, match="2-D"):
            idx.add(["a"], np.ones(2, dtype=np.float32))
        with pytest.raises(ValueError, match="NaN"):
            idx.add(["a"], np.array([[np.nan, 0.0]], dtype=np.float32))

        idx.add(["a"], np.array([[1.0, 0.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="Duplicate id"):
            idx.add(["a"], np.array([[0.0, 1.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="Dimension mismatch"):
            idx.add(["b"], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="Dimension mismatch"):
            idx.search(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        with pytest.raises(ValueError, match="top_k"):
            idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=0)


class TestHNSWBehaviorAndRecall:
    """Tests for determinism, score schema, and recall against BruteForceIndex."""

    def test_determinism_with_seed(self):
        rng = np.random.default_rng(123)
        vectors = rng.standard_normal((80, 16)).astype(np.float32)
        ids = [f"doc_{i}" for i in range(80)]
        query = rng.standard_normal(16).astype(np.float32)

        idx1 = HNSWIndex(metric="cosine", M=8, ef_construction=64, ef_search=32, seed=99)
        idx2 = HNSWIndex(metric="cosine", M=8, ef_construction=64, ef_search=32, seed=99)
        idx1.add(ids, vectors)
        idx2.add(ids, vectors)

        assert idx1.search(query, top_k=10) == idx2.search(query, top_k=10)

    def test_recall_at_10_cosine_against_brute_force(self):
        rng = np.random.default_rng(42)
        n, d, n_queries = 250, 24, 20
        vectors = rng.standard_normal((n, d)).astype(np.float32)
        queries = rng.standard_normal((n_queries, d)).astype(np.float32)
        ids = [f"v_{i}" for i in range(n)]

        bf = BruteForceIndex(metric="cosine")
        bf.add(ids, vectors)

        hnsw = HNSWIndex(
            metric="cosine", M=16, ef_construction=100, ef_search=64, seed=42
        )
        hnsw.add(ids, vectors)

        recalls = []
        for q in queries:
            gt_ids = {r["id"] for r in bf.search(q, top_k=10)}
            approx_res = hnsw.search(q, top_k=10)
            assert len(approx_res) == 10
            # Verify descending score order
            scores = [r["score"] for r in approx_res]
            assert scores == sorted(scores, reverse=True)
            approx_ids = {r["id"] for r in approx_res}
            recalls.append(len(gt_ids & approx_ids) / 10.0)

        mean_recall = float(np.mean(recalls))
        assert mean_recall >= 0.90, f"Expected Recall@10 >= 0.90, got {mean_recall:.3f}"

    def test_recall_at_10_euclidean_against_brute_force(self):
        rng = np.random.default_rng(7)
        n, d, n_queries = 250, 16, 20
        vectors = rng.standard_normal((n, d)).astype(np.float32)
        queries = rng.standard_normal((n_queries, d)).astype(np.float32)
        ids = [f"v_{i}" for i in range(n)]

        bf = BruteForceIndex(metric="euclidean")
        bf.add(ids, vectors)

        hnsw = HNSWIndex(
            metric="euclidean", M=16, ef_construction=100, ef_search=64, seed=7
        )
        hnsw.add(ids, vectors)

        recalls = []
        for q in queries:
            gt_ids = {r["id"] for r in bf.search(q, top_k=10)}
            approx_res = hnsw.search(q, top_k=10)
            scores = [r["score"] for r in approx_res]
            assert all(0.0 < s <= 1.0 for s in scores)
            assert scores == sorted(scores, reverse=True)
            approx_ids = {r["id"] for r in approx_res}
            recalls.append(len(gt_ids & approx_ids) / 10.0)

        mean_recall = float(np.mean(recalls))
        assert mean_recall >= 0.90, f"Expected Recall@10 >= 0.90, got {mean_recall:.3f}"
