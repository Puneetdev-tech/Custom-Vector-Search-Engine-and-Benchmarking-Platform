"""
benchmark/runner.py
-------------------
Reproducible benchmarking harness comparing:
- Custom ``BruteForceIndex``
- Custom ``HNSWIndex`` (sweeping ``M``, ``ef_construction``, ``ef_search``)
- Optional ``FAISS`` baseline (``IndexFlat*`` and ``IndexHNSWFlat``)

Separates index build time from query latency, logs environment metadata,
and writes structured JSON and CSV reports to ``results/``.

CLI usage::

    python -m benchmark.runner --n-base 1000 --n-queries 50 --dim 64 --top-k 10
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

from benchmark.datasets import BenchmarkDataset, generate_synthetic_dataset
from benchmark.metrics import (
    compute_latency_stats,
    mean_recall_at_k,
    track_peak_memory_mb,
)
from engine.brute_force import BruteForceIndex
from engine.hnsw import HNSWIndex


def _get_environment_metadata() -> dict[str, Any]:
    """Collect hardware and software metadata for benchmark reproducibility."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
    }


def _evaluate_custom_index(
    name: str,
    index: Any,
    dataset: BenchmarkDataset,
    top_k: int,
    params: dict[str, Any],
    build_time_sec: float,
    build_peak_mb: float,
) -> dict[str, Any]:
    """Run all benchmark queries on a VectorIndex and collect metrics."""
    latencies: list[float] = []
    predicted: list[list[str]] = []

    for query in dataset.query_vectors:
        t0 = time.perf_counter()
        res = index.search(query, top_k=top_k)
        latencies.append(time.perf_counter() - t0)
        predicted.append([item["id"] for item in res])

    lat_stats = compute_latency_stats(latencies)
    recall = mean_recall_at_k(predicted, dataset.ground_truth, k=top_k)

    return {
        "engine": name,
        "params": params,
        "build_time_sec": round(build_time_sec, 6),
        "build_peak_mb": round(build_peak_mb, 4),
        "recall_at_k": round(recall, 6),
        "mean_ms": round(lat_stats["mean_ms"], 4),
        "p50_ms": round(lat_stats["p50_ms"], 4),
        "p95_ms": round(lat_stats["p95_ms"], 4),
        "p99_ms": round(lat_stats["p99_ms"], 4),
        "qps": round(lat_stats["qps"], 2),
    }


def _try_run_faiss_benchmarks(
    dataset: BenchmarkDataset,
    top_k: int,
    hnsw_m: int,
    ef_construction: int,
    ef_search_values: list[int],
) -> tuple[bool, list[dict[str, Any]]]:
    """Run FAISS baseline benchmarks if faiss-cpu is installed."""
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError:
        return False, []

    results: list[dict[str, Any]] = []
    dim = int(dataset.base_vectors.shape[1])
    base = np.ascontiguousarray(dataset.base_vectors, dtype=np.float32)
    queries = np.ascontiguousarray(dataset.query_vectors, dtype=np.float32)

    if dataset.metric == "cosine":
        base_norms = np.linalg.norm(base, axis=1, keepdims=True)
        query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
        base = base / np.maximum(base_norms, 1e-12)
        queries = queries / np.maximum(query_norms, 1e-12)
        flat_index = faiss.IndexFlatIP(dim)
        hnsw_index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
    else:
        flat_index = faiss.IndexFlatL2(dim)
        hnsw_index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_L2)

    # 1. FAISS Flat
    with track_peak_memory_mb() as mem:
        t0 = time.perf_counter()
        flat_index.add(base)
        build_sec = time.perf_counter() - t0

    latencies: list[float] = []
    predicted: list[list[str]] = []
    for q in queries:
        q2d = q.reshape(1, -1)
        t0 = time.perf_counter()
        _, idxs = flat_index.search(q2d, top_k)
        latencies.append(time.perf_counter() - t0)
        predicted.append([dataset.base_ids[int(i)] for i in idxs[0] if i >= 0])

    lat_stats = compute_latency_stats(latencies)
    results.append(
        {
            "engine": "FAISS-Flat",
            "params": {"metric": dataset.metric},
            "build_time_sec": round(build_sec, 6),
            "build_peak_mb": round(mem["peak_mb"], 4),
            "recall_at_k": round(
                mean_recall_at_k(predicted, dataset.ground_truth, k=top_k), 6
            ),
            "mean_ms": round(lat_stats["mean_ms"], 4),
            "p50_ms": round(lat_stats["p50_ms"], 4),
            "p95_ms": round(lat_stats["p95_ms"], 4),
            "p99_ms": round(lat_stats["p99_ms"], 4),
            "qps": round(lat_stats["qps"], 2),
        }
    )

    # 2. FAISS HNSW
    hnsw_index.hnsw.efConstruction = ef_construction
    with track_peak_memory_mb() as mem_hnsw:
        t0 = time.perf_counter()
        hnsw_index.add(base)
        build_sec_hnsw = time.perf_counter() - t0

    for ef_s in ef_search_values:
        hnsw_index.hnsw.efSearch = ef_s
        latencies = []
        predicted = []
        for q in queries:
            q2d = q.reshape(1, -1)
            t0 = time.perf_counter()
            _, idxs = hnsw_index.search(q2d, top_k)
            latencies.append(time.perf_counter() - t0)
            predicted.append([dataset.base_ids[int(i)] for i in idxs[0] if i >= 0])

        lat_stats = compute_latency_stats(latencies)
        results.append(
            {
                "engine": "FAISS-HNSW",
                "params": {
                    "M": hnsw_m,
                    "ef_construction": ef_construction,
                    "ef_search": ef_s,
                },
                "build_time_sec": round(build_sec_hnsw, 6),
                "build_peak_mb": round(mem_hnsw["peak_mb"], 4),
                "recall_at_k": round(
                    mean_recall_at_k(predicted, dataset.ground_truth, k=top_k), 6
                ),
                "mean_ms": round(lat_stats["mean_ms"], 4),
                "p50_ms": round(lat_stats["p50_ms"], 4),
                "p95_ms": round(lat_stats["p95_ms"], 4),
                "p99_ms": round(lat_stats["p99_ms"], 4),
                "qps": round(lat_stats["qps"], 2),
            }
        )

    return True, results


def run_benchmark(
    dataset: BenchmarkDataset,
    top_k: int = 10,
    hnsw_configs: list[tuple[int, int]] | None = None,
    ef_search_values: list[int] | None = None,
    output_dir: str | Path = "results",
    seed: int = 42,
) -> dict[str, Any]:
    """
    Execute the full benchmark suite on ``dataset`` and save JSON/CSV reports.
    """
    if hnsw_configs is None:
        hnsw_configs = [(16, 100)]
    if ef_search_values is None:
        ef_search_values = [16, 32, 64]

    runs: list[dict[str, Any]] = []

    # 1. Custom BruteForceIndex
    bf = BruteForceIndex(metric=dataset.metric)
    with track_peak_memory_mb() as bf_mem:
        t0 = time.perf_counter()
        bf.add(dataset.base_ids, dataset.base_vectors)
        bf_build_sec = time.perf_counter() - t0
    runs.append(
        _evaluate_custom_index(
            name="BruteForceIndex",
            index=bf,
            dataset=dataset,
            top_k=top_k,
            params={"metric": dataset.metric},
            build_time_sec=bf_build_sec,
            build_peak_mb=bf_mem["peak_mb"],
        )
    )

    # 2. Custom HNSWIndex parameter sweep
    for m_val, ef_c in hnsw_configs:
        hnsw = HNSWIndex(
            metric=dataset.metric,
            M=m_val,
            ef_construction=ef_c,
            ef_search=ef_search_values[0],
            seed=seed,
        )
        with track_peak_memory_mb() as hnsw_mem:
            t0 = time.perf_counter()
            hnsw.add(dataset.base_ids, dataset.base_vectors)
            hnsw_build_sec = time.perf_counter() - t0

        for ef_s in ef_search_values:
            hnsw.ef_search = ef_s
            runs.append(
                _evaluate_custom_index(
                    name="HNSWIndex",
                    index=hnsw,
                    dataset=dataset,
                    top_k=top_k,
                    params={
                        "metric": dataset.metric,
                        "M": m_val,
                        "ef_construction": ef_c,
                        "ef_search": ef_s,
                    },
                    build_time_sec=hnsw_build_sec,
                    build_peak_mb=hnsw_mem["peak_mb"],
                )
            )

    # 3. Optional FAISS baseline
    faiss_available, faiss_runs = _try_run_faiss_benchmarks(
        dataset=dataset,
        top_k=top_k,
        hnsw_m=hnsw_configs[0][0],
        ef_construction=hnsw_configs[0][1],
        ef_search_values=ef_search_values,
    )
    runs.extend(faiss_runs)

    report: dict[str, Any] = {
        "metadata": {
            **_get_environment_metadata(),
            "dataset": dataset.name,
            "n_base": int(dataset.base_vectors.shape[0]),
            "n_queries": int(dataset.query_vectors.shape[0]),
            "dim": int(dataset.base_vectors.shape[1]),
            "top_k": top_k,
            "metric": dataset.metric,
            "faiss_available": faiss_available,
        },
        "results": runs,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = out_dir / "benchmark_results.csv"
    fieldnames = [
        "engine",
        "params",
        "build_time_sec",
        "build_peak_mb",
        "recall_at_k",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "qps",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in runs:
            flat_row = {**row, "params": json.dumps(row["params"])}
            writer.writerow(flat_row)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vector search benchmarks.")
    parser.add_argument("--n-base", type=int, default=500, help="Number of base vectors.")
    parser.add_argument("--n-queries", type=int, default=30, help="Number of queries.")
    parser.add_argument("--dim", type=int, default=64, help="Vector dimension.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K cutoff.")
    parser.add_argument(
        "--metric",
        choices=["cosine", "euclidean"],
        default="cosine",
        help="Similarity metric.",
    )
    parser.add_argument("--output-dir", default="results", help="Output directory.")
    args = parser.parse_args()

    dataset = generate_synthetic_dataset(
        n_base=args.n_base,
        n_queries=args.n_queries,
        dim=args.dim,
        top_k=args.top_k,
        metric=args.metric,
    )
    report = run_benchmark(
        dataset=dataset,
        top_k=args.top_k,
        output_dir=args.output_dir,
    )
    print(f"Benchmark complete. Saved reports to {args.output_dir}/")
    for row in report["results"]:
        print(
            f"  {row['engine']:16s} | Recall@{args.top_k}={row['recall_at_k']:.3f} | "
            f"p50={row['p50_ms']:.3f}ms | QPS={row['qps']:.1f} | params={row['params']}"
        )


if __name__ == "__main__":
    main()
