"""
tests/test_bm25.py
------------------
Unit tests for engine/bm25.py (BM25Index).
"""

import pytest

from engine import BM25Index


class TestBM25InitializationAndAdd:
    """Tests for BM25Index construction, validation, and corpus ingestion."""

    def test_init_defaults_and_validation(self):
        idx = BM25Index()
        assert len(idx) == 0

        with pytest.raises(ValueError, match="k1"):
            BM25Index(k1=-0.1)
        with pytest.raises(ValueError, match="b must"):
            BM25Index(b=1.5)
        with pytest.raises(ValueError, match="b must"):
            BM25Index(b=True)  # type: ignore[arg-type]

    def test_add_validation(self):
        idx = BM25Index()
        with pytest.raises(TypeError, match="ids"):
            idx.add([1], ["hello"])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="texts"):
            idx.add(["d1"], [123])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="empty"):
            idx.add([], [])
        with pytest.raises(ValueError, match="Length mismatch"):
            idx.add(["d1", "d2"], ["only one"])
        with pytest.raises(ValueError, match="duplicate"):
            idx.add(["d1", "d1"], ["a", "b"])

        idx.add(["d1"], ["hello world"])
        with pytest.raises(ValueError, match="Duplicate id"):
            idx.add(["d1"], ["another doc"])


class TestBM25Search:
    """Tests for BM25 TF-IDF scoring, length normalization, and edge cases."""

    def test_tf_idf_relevance_ranking(self):
        idx = BM25Index()
        idx.add(
            ["d1", "d2", "d3"],
            [
                "python vector search engine",
                "vector vector vector search in python",
                "cooking recipes and pasta",
            ],
        )

        results = idx.search("vector search", top_k=5)
        # Only d1 and d2 contain query terms; d2 has higher TF for "vector".
        assert [r["id"] for r in results] == ["d2", "d1"]
        assert results[0]["score"] > results[1]["score"] > 0.0

    def test_idf_prefers_rarer_term(self):
        idx = BM25Index()
        idx.add(
            ["common_only", "rare_match", "filler1", "filler2"],
            [
                "search engine",
                "hnsw engine",
                "search guide",
                "search notes",
            ],
        )
        # "search" appears in 3/4 docs, "hnsw" in 1/4 docs -> rare_match should win
        results = idx.search("search hnsw", top_k=4)
        assert results[0]["id"] == "rare_match"

    def test_length_normalization_penalizes_long_documents(self):
        idx = BM25Index(k1=1.5, b=0.75)
        idx.add(
            ["short", "long"],
            [
                "vector database",
                "vector " + " ".join(["filler"] * 50),
            ],
        )
        results = idx.search("vector", top_k=2)
        assert [r["id"] for r in results] == ["short", "long"]

    def test_unknown_query_terms_return_empty_list(self):
        idx = BM25Index()
        idx.add(["d1"], ["machine learning and vector search"])
        assert idx.search("quantum entanglement", top_k=5) == []

    def test_top_k_clamped(self):
        idx = BM25Index()
        idx.add(["d1", "d2"], ["apple pie", "apple tart"])
        results = idx.search("apple", top_k=20)
        assert len(results) == 2

    def test_search_validation_errors(self):
        idx = BM25Index()
        with pytest.raises(ValueError, match="empty"):
            idx.search("hello")

        idx.add(["d1"], ["hello world"])
        with pytest.raises(TypeError, match="str"):
            idx.search(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            idx.search("   ")
        with pytest.raises(ValueError, match="top_k"):
            idx.search("hello", top_k=0)
