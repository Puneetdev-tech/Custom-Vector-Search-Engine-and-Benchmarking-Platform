"""
benchmark/metrics.py
--------------------
Evaluation metrics for vector search benchmarking:
- Recall@K
- Latency percentiles (p50, p95, p99, mean) in milliseconds
- Throughput (QPS)
- Peak traced memory delta via ``tracemalloc``
"""

from contextlib import contextmanager
import tracemalloc
from typing import Iterator

import numpy as np


def recall_at_k(
    predicted_ids: list[str],
    ground_truth_ids: list[str],
    k: int | None = None,
) -> float:
    """
    Compute Recall@K for a single query.

    Parameters
    ----------
    predicted_ids : list[str]
        Ordered IDs returned by the approximate or exact index.
    ground_truth_ids : list[str]
        Exact top-k ground-truth IDs.
    k : int | None, optional
        Cutoff K (defaults to ``len(ground_truth_ids)``).
    """
    cutoff = len(ground_truth_ids) if k is None else k
    if cutoff <= 0:
        raise ValueError(f"k must be positive, got {cutoff!r}.")

    gt_set = set(ground_truth_ids[:cutoff])
    if not gt_set:
        return 0.0
    pred_set = set(predicted_ids[:cutoff])
    return float(len(gt_set & pred_set) / len(gt_set))


def mean_recall_at_k(
    all_predicted: list[list[str]],
    all_ground_truth: list[list[str]],
    k: int | None = None,
) -> float:
    """Compute mean Recall@K across a batch of queries."""
    if len(all_predicted) != len(all_ground_truth):
        raise ValueError(
            f"Query count mismatch: {len(all_predicted)} vs {len(all_ground_truth)}."
        )
    if not all_predicted:
        return 0.0
    scores = [
        recall_at_k(pred, gt, k=k)
        for pred, gt in zip(all_predicted, all_ground_truth)
    ]
    return float(np.mean(scores))


def compute_latency_stats(latencies_sec: list[float]) -> dict[str, float]:
    """
    Compute latency summary (ms) and throughput (QPS) from per-query timings
    in seconds.
    """
    if not latencies_sec:
        raise ValueError("latencies_sec must not be empty.")

    arr_ms = np.asarray(latencies_sec, dtype=np.float64) * 1000.0
    total_sec = float(np.sum(latencies_sec))
    qps = float(len(latencies_sec) / total_sec) if total_sec > 0.0 else 0.0

    return {
        "mean_ms": float(np.mean(arr_ms)),
        "p50_ms": float(np.percentile(arr_ms, 50)),
        "p95_ms": float(np.percentile(arr_ms, 95)),
        "p99_ms": float(np.percentile(arr_ms, 99)),
        "qps": qps,
    }


@contextmanager
def track_peak_memory_mb() -> Iterator[dict[str, float]]:
    """
    Context manager that measures peak Python memory allocation (MB) during
    an index build or operation using ``tracemalloc``.
    """
    stats: dict[str, float] = {"peak_mb": 0.0}
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        yield stats
    finally:
        _, peak_bytes = tracemalloc.get_traced_memory()
        stats["peak_mb"] = float(peak_bytes / (1024.0 * 1024.0))
        if not was_tracing:
            tracemalloc.stop()
