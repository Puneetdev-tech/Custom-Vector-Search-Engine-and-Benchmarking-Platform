"""
tests/test_benchmark.py
-----------------------
Unit tests for benchmark/datasets.py, benchmark/metrics.py, and benchmark/runner.py.
"""

import json

import pytest

from benchmark import (
    compute_latency_stats,
    generate_synthetic_dataset,
    mean_recall_at_k,
    recall_at_k,
    run_benchmark,
)


class TestBenchmarkMetrics:
    """Tests for Recall@K and latency stats."""

    def test_recall_at_k(self):
        gt = ["a", "b", "c", "d"]
        pred = ["b", "x", "a", "y"]
        assert recall_at_k(pred, gt, k=4) == pytest.approx(0.5)
        assert mean_recall_at_k([pred, gt], [gt, gt], k=4) == pytest.approx(0.75)

    def test_latency_stats(self):
        stats = compute_latency_stats([0.001, 0.002, 0.003, 0.004])
        assert stats["mean_ms"] == pytest.approx(2.5)
        assert stats["p50_ms"] == pytest.approx(2.5)
        assert stats["qps"] == pytest.approx(400.0)


class TestBenchmarkRunner:
    """Tests for synthetic dataset generation and benchmark runner."""

    def test_synthetic_dataset_and_runner(self, tmp_path):
        ds = generate_synthetic_dataset(
            n_base=80, n_queries=10, dim=16, top_k=5, metric="cosine", seed=42
        )
        assert ds.base_vectors.shape == (80, 16)
        assert ds.query_vectors.shape == (10, 16)
        assert len(ds.ground_truth) == 10

        report = run_benchmark(
            dataset=ds,
            top_k=5,
            hnsw_configs=[(8, 40)],
            ef_search_values=[16, 32],
            output_dir=tmp_path,
            seed=42,
        )
        assert (tmp_path / "benchmark_results.json").exists()
        assert (tmp_path / "benchmark_results.csv").exists()

        parsed = json.loads((tmp_path / "benchmark_results.json").read_text(encoding="utf-8"))
        assert parsed["metadata"]["n_base"] == 80
        engines = [r["engine"] for r in report["results"]]
        assert "BruteForceIndex" in engines
        assert "HNSWIndex" in engines
        bf_row = next(r for r in report["results"] if r["engine"] == "BruteForceIndex")
        assert bf_row["recall_at_k"] == pytest.approx(1.0)
