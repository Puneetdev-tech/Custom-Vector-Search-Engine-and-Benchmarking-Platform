"""
benchmark/metrics.py
--------------------
Evaluation metrics for vector search and hybrid IR benchmarking:
- Recall@K
- nDCG@K (Normalized Discounted Cumulative Gain)
- MRR@K (Mean Reciprocal Rank)
- Latency percentiles (p50, p95, p99, mean) in milliseconds
- Throughput (QPS)
- Peak traced memory delta via ``tracemalloc`` and process RSS via ``resource``
"""

from contextlib import contextmanager
import math
import platform
import resource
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


def ndcg_at_k(
    predicted_ids: list[str],
    qrels: dict[str, float],
    k: int = 10,
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain (nDCG@K) for graded or
    binary relevance judgments ``qrels = {doc_id: relevance_score}``.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k!r}.")
    if not qrels:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(predicted_ids[:k], start=1):
        rel = float(qrels.get(doc_id, 0.0))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)

    ideal_rels = sorted((float(r) for r in qrels.values() if r > 0.0), reverse=True)[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def mean_ndcg_at_k(
    all_predicted: list[list[str]],
    all_qrels: list[dict[str, float]],
    k: int = 10,
) -> float:
    """Compute mean nDCG@K across a batch of queries."""
    if len(all_predicted) != len(all_qrels):
        raise ValueError(
            f"Query count mismatch: {len(all_predicted)} vs {len(all_qrels)}."
        )
    if not all_predicted:
        return 0.0
    return float(
        np.mean([ndcg_at_k(p, q, k=k) for p, q in zip(all_predicted, all_qrels)])
    )


def mrr_at_k(
    predicted_ids: list[str],
    qrels: dict[str, float],
    k: int = 10,
) -> float:
    """Compute Reciprocal Rank@K for a single query."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k!r}.")
    for rank, doc_id in enumerate(predicted_ids[:k], start=1):
        if float(qrels.get(doc_id, 0.0)) > 0.0:
            return float(1.0 / rank)
    return 0.0


def mean_mrr_at_k(
    all_predicted: list[list[str]],
    all_qrels: list[dict[str, float]],
    k: int = 10,
) -> float:
    """Compute Mean Reciprocal Rank (MRR@K) across a batch of queries."""
    if len(all_predicted) != len(all_qrels):
        raise ValueError(
            f"Query count mismatch: {len(all_predicted)} vs {len(all_qrels)}."
        )
    if not all_predicted:
        return 0.0
    return float(
        np.mean([mrr_at_k(p, q, k=k) for p, q in zip(all_predicted, all_qrels)])
    )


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


def get_rss_mb() -> float:
    """Return current process maximum resident set size (RSS) in megabytes."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports it in kilobytes.
    if platform.system() == "Darwin":
        return float(rss / (1024.0 * 1024.0))
    return float(rss / 1024.0)


@contextmanager
def track_peak_memory_mb(use_tracemalloc: bool = True) -> Iterator[dict[str, float]]:
    """
    Context manager that measures memory usage (MB) during an index build.
    Uses ``tracemalloc`` when ``use_tracemalloc=True`` (exact Python heap delta),
    or fast process RSS delta otherwise (avoids 3-5x allocation hook overhead
    on large 10k-100k HNSW builds).
    """
    stats: dict[str, float] = {"peak_mb": 0.0, "rss_mb": 0.0}
    if not use_tracemalloc:
        rss_before = get_rss_mb()
        try:
            yield stats
        finally:
            rss_after = get_rss_mb()
            stats["rss_mb"] = rss_after
            stats["peak_mb"] = max(0.0, rss_after - rss_before)
        return

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        yield stats
    finally:
        _, peak_bytes = tracemalloc.get_traced_memory()
        stats["peak_mb"] = float(peak_bytes / (1024.0 * 1024.0))
        stats["rss_mb"] = get_rss_mb()
        if not was_tracing:
            tracemalloc.stop()
