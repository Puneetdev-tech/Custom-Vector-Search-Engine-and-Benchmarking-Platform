"""
tests/test_benchmark.py
-----------------------
Unit tests for benchmark/datasets.py, benchmark/metrics.py, benchmark/runner.py,
and benchmark/hybrid_eval.py.
"""

import json

import pytest

from benchmark import (
    compute_latency_stats,
    generate_synthetic_dataset,
    mean_mrr_at_k,
    mean_ndcg_at_k,
    mean_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    run_benchmark,
    run_hybrid_evaluation,
    run_scaling_benchmark,
)


class TestBenchmarkMetrics:
    """Tests for Recall@K, nDCG@K, MRR@K, and latency stats."""

    def test_recall_at_k(self):
        gt = ["a", "b", "c", "d"]
        pred = ["b", "x", "a", "y"]
        assert recall_at_k(pred, gt, k=4) == pytest.approx(0.5)
        assert mean_recall_at_k([pred, gt], [gt, gt], k=4) == pytest.approx(0.75)

    def test_ndcg_and_mrr_at_k(self):
        qrels = {"d1": 2.0, "d2": 1.0}
        assert ndcg_at_k(["d1", "d2"], qrels, k=10) == pytest.approx(1.0)
        assert mrr_at_k(["x", "d2", "d1"], qrels, k=10) == pytest.approx(0.5)
        assert mean_ndcg_at_k([["d1", "d2"]], [qrels], k=10) == pytest.approx(1.0)
        assert mean_mrr_at_k([["d1", "d2"]], [qrels], k=10) == pytest.approx(1.0)

    def test_latency_stats(self):
        stats = compute_latency_stats([0.001, 0.002, 0.003, 0.004])
        assert stats["mean_ms"] == pytest.approx(2.5)
        assert stats["p50_ms"] == pytest.approx(2.5)
        assert stats["qps"] == pytest.approx(400.0)


class TestBenchmarkRunnerAndHybridEval:
    """Tests for synthetic scaling runner, crossover analysis, and hybrid eval."""

    def test_synthetic_dataset_and_runner(self, tmp_path):
        ds1 = generate_synthetic_dataset(
            n_base=60, n_queries=10, dim=16, top_k=5, metric="cosine", seed=42
        )
        ds2 = generate_synthetic_dataset(
            n_base=120, n_queries=10, dim=16, top_k=5, metric="cosine", seed=42
        )

        report = run_scaling_benchmark(
            datasets=[ds1, ds2],
            top_k=5,
            hnsw_configs=[(8, 40)],
            ef_search_values=[16, 32],
            output_dir=tmp_path,
            seed=42,
        )
        assert (tmp_path / "benchmark_results.json").exists()
        assert (tmp_path / "benchmark_results.csv").exists()

        parsed = json.loads((tmp_path / "benchmark_results.json").read_text(encoding="utf-8"))
        assert parsed["metadata"]["sizes"] == [60, 120]
        assert len(parsed["crossover_analysis"]["by_size"]) == 2
        bf_row = next(r for r in report["results"] if r["engine"] == "BruteForceIndex")
        assert bf_row["recall_at_k"] == pytest.approx(1.0)
        assert bf_row["rss_mb"] > 0.0

    def test_hybrid_evaluation_builtin(self, tmp_path):
        report = run_hybrid_evaluation(
            dataset_name="builtin",
            top_k=10,
            embedding_backend="mock",
            output_dir=tmp_path,
        )
        assert (tmp_path / "hybrid_eval.json").exists()
        assert (tmp_path / "hybrid_eval.csv").exists()
        modes = {r["mode"]: r for r in report["results"]}
        assert set(modes.keys()) == {"BM25", "VectorOnly", "HybridRRF"}
        assert modes["HybridRRF"]["ndcg_at_10"] > 0.8
        assert modes["HybridRRF"]["mrr_at_10"] > 0.8
