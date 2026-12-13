"""
tests/test_brute_force.py
-------------------------
Unit tests for engine/brute_force.py (BruteForceIndex).
"""

import numpy as np
import pytest

from engine.base import VectorIndex
from engine.brute_force import BruteForceIndex


class TestBruteForceInitialization:
    """Tests for BruteForceIndex construction and properties."""

    def test_is_vector_index_subclass(self):
        idx = BruteForceIndex()
        assert isinstance(idx, VectorIndex)
        assert len(idx) == 0
        assert idx.dimension is None

    def test_invalid_metric_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported metric"):
            BruteForceIndex(metric="manhattan")


class TestBruteForceAddAndLen:
    """Tests for adding vectors and validating inputs."""

    def test_add_single_batch_updates_len_and_dimension(self):
        idx = BruteForceIndex()
        vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        idx.add(["doc_1", "doc_2"], vecs)
        assert len(idx) == 2
        assert idx.dimension == 2

    def test_incremental_adds(self):
        idx = BruteForceIndex()
        idx.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        idx.add(["c"], np.array([[1.0, 1.0]], dtype=np.float32))
        assert len(idx) == 3

        results = idx.search(np.array([1.0, 1.0], dtype=np.float32), top_k=3)
        assert results[0]["id"] == "c"

    def test_casts_float64_input_and_copies_array(self):
        idx = BruteForceIndex()
        vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        idx.add(["doc_1", "doc_2"], vecs)
        # Mutate caller array after add; index should be unaffected.
        vecs[0] = [0.0, 1.0]
        res = idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)
        assert res[0]["id"] == "doc_1"
        assert res[0]["score"] == pytest.approx(1.0, abs=1e-6)

    def test_empty_batch_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="empty"):
            idx.add([], np.empty((0, 3), dtype=np.float32))

    def test_id_vector_length_mismatch_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="Length mismatch"):
            idx.add(["a"], np.ones((2, 3), dtype=np.float32))

    def test_non_2d_vectors_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="2-D"):
            idx.add(["a"], np.array([1.0, 2.0], dtype=np.float32))

    def test_dimension_mismatch_across_adds_raises(self):
        idx = BruteForceIndex()
        idx.add(["a"], np.ones((1, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="Dimension mismatch"):
            idx.add(["b"], np.ones((1, 3), dtype=np.float32))

    def test_duplicate_ids_within_batch_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="duplicate"):
            idx.add(["a", "a"], np.ones((2, 2), dtype=np.float32))

    def test_duplicate_ids_across_batches_raises(self):
        idx = BruteForceIndex()
        idx.add(["a"], np.ones((1, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="Duplicate id"):
            idx.add(["a"], np.ones((1, 2), dtype=np.float32))

    def test_empty_or_invalid_ids_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(TypeError, match="list of strings"):
            idx.add([1, 2], np.ones((2, 2), dtype=np.float32))  # type: ignore[list-item]
        with pytest.raises(ValueError, match="empty"):
            idx.add(["  "], np.ones((1, 2), dtype=np.float32))

    def test_nan_or_inf_vectors_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="NaN"):
            idx.add(["a"], np.array([[np.nan, 1.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="Inf"):
            idx.add(["b"], np.array([[np.inf, 1.0]], dtype=np.float32))


class TestBruteForceSearch:
    """Tests for exact Top-K search behavior."""

    def test_cosine_search_ordering_and_schema(self):
        idx = BruteForceIndex(metric="cosine")
        vectors = np.array(
            [
                [1.0, 0.0],    # doc_exact
                [1.0, 1.0],    # doc_45deg (sim ~0.707)
                [0.0, 1.0],    # doc_ortho (sim 0.0)
                [-1.0, 0.0],   # doc_opp (sim -1.0)
            ],
            dtype=np.float32,
        )
        idx.add(["doc_exact", "doc_45deg", "doc_ortho", "doc_opp"], vectors)

        results = idx.search(np.array([2.0, 0.0], dtype=np.float32), top_k=3)
        assert len(results) == 3
        assert [r["id"] for r in results] == ["doc_exact", "doc_45deg", "doc_ortho"]
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-6)
        assert results[1]["score"] == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-6)
        assert results[2]["score"] == pytest.approx(0.0, abs=1e-6)
        for item in results:
            assert set(item.keys()) == {"id", "score"}
            assert isinstance(item["id"], str)
            assert isinstance(item["score"], float)

    def test_euclidean_search_ordering_and_higher_is_better(self):
        idx = BruteForceIndex(metric="euclidean")
        vectors = np.array(
            [
                [10.0, 0.0],   # far
                [0.0, 0.0],    # exact match -> score 1.0
                [3.0, 4.0],    # dist 5 -> score 1/6
            ],
            dtype=np.float32,
        )
        idx.add(["far", "exact", "mid"], vectors)

        results = idx.search(np.array([0.0, 0.0], dtype=np.float32), top_k=3)
        assert [r["id"] for r in results] == ["exact", "mid", "far"]
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-6)
        assert results[1]["score"] == pytest.approx(1.0 / 6.0, abs=1e-6)
        assert results[0]["score"] > results[1]["score"] > results[2]["score"]

    def test_cosine_vs_euclidean_differ_when_magnitude_matters(self):
        """
        [100, 0] has cosine=1.0 with [1, 0], whereas [1.1, 0.1] is much closer
        in Euclidean space. Verify both metrics behave as mathematically expected.
        """
        vecs = np.array([[100.0, 0.0], [1.1, 0.1]], dtype=np.float32)
        ids = ["scaled_same_dir", "nearby_point"]
        query = np.array([1.0, 0.0], dtype=np.float32)

        cos_idx = BruteForceIndex(metric="cosine")
        cos_idx.add(ids, vecs)
        assert cos_idx.search(query, top_k=1)[0]["id"] == "scaled_same_dir"

        euc_idx = BruteForceIndex(metric="euclidean")
        euc_idx.add(ids, vecs)
        assert euc_idx.search(query, top_k=1)[0]["id"] == "nearby_point"

    def test_top_k_clamped_to_index_size(self):
        idx = BruteForceIndex()
        idx.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        results = idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=50)
        assert len(results) == 2

    def test_search_empty_index_raises(self):
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="empty"):
            idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=5)

    def test_search_invalid_top_k_raises(self):
        idx = BruteForceIndex()
        idx.add(["a"], np.array([[1.0, 0.0]], dtype=np.float32))
        q = np.array([1.0, 0.0], dtype=np.float32)
        for bad_k in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="top_k"):
                idx.search(q, top_k=bad_k)  # type: ignore[arg-type]

    def test_search_dimension_mismatch_raises(self):
        idx = BruteForceIndex()
        idx.add(["a"], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="Dimension mismatch"):
            idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)

    def test_search_nan_query_raises(self):
        idx = BruteForceIndex()
        idx.add(["a"], np.array([[1.0, 0.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="NaN"):
            idx.search(np.array([np.nan, 0.0], dtype=np.float32), top_k=1)
