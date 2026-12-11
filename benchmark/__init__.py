"""
benchmark
---------
Benchmarking datasets, metrics, runner, and plotting utilities.
"""

from benchmark.datasets import (
    BenchmarkDataset,
    compute_exact_ground_truth,
    generate_synthetic_dataset,
    load_glove_dataset,
    load_sift_dataset,
)
from benchmark.metrics import (
    compute_latency_stats,
    mean_recall_at_k,
    recall_at_k,
    track_peak_memory_mb,
)
from benchmark.plots import generate_benchmark_plots
from benchmark.runner import run_benchmark

__all__ = [
    "BenchmarkDataset",
    "compute_exact_ground_truth",
    "generate_synthetic_dataset",
    "load_sift_dataset",
    "load_glove_dataset",
    "recall_at_k",
    "mean_recall_at_k",
    "compute_latency_stats",
    "track_peak_memory_mb",
    "run_benchmark",
    "generate_benchmark_plots",
]
