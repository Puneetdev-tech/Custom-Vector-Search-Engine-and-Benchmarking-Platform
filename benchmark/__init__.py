"""
benchmark
---------
Benchmarking datasets, metrics, runner, hybrid evaluation, and plotting utilities.
"""

from benchmark.datasets import (
    BenchmarkDataset,
    compute_exact_ground_truth,
    download_glove_6b,
    download_sift_small,
    generate_synthetic_dataset,
    load_benchmark_dataset,
    load_glove_dataset,
    load_sift_dataset,
)
from benchmark.hybrid_eval import run_hybrid_evaluation
from benchmark.metrics import (
    compute_latency_stats,
    get_rss_mb,
    mean_mrr_at_k,
    mean_ndcg_at_k,
    mean_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    track_peak_memory_mb,
)
from benchmark.plots import generate_benchmark_plots
from benchmark.runner import run_benchmark, run_scaling_benchmark

__all__ = [
    "BenchmarkDataset",
    "compute_exact_ground_truth",
    "download_glove_6b",
    "download_sift_small",
    "generate_synthetic_dataset",
    "load_benchmark_dataset",
    "load_sift_dataset",
    "load_glove_dataset",
    "recall_at_k",
    "mean_recall_at_k",
    "ndcg_at_k",
    "mean_ndcg_at_k",
    "mrr_at_k",
    "mean_mrr_at_k",
    "compute_latency_stats",
    "get_rss_mb",
    "track_peak_memory_mb",
    "run_benchmark",
    "run_scaling_benchmark",
    "run_hybrid_evaluation",
    "generate_benchmark_plots",
]
