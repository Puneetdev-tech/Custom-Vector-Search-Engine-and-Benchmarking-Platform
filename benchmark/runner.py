"""
benchmark/runner.py
-------------------
Reproducible benchmarking harness comparing:
- Custom ``BruteForceIndex``
- Custom ``HNSWIndex`` (sweeping ``M``, ``ef_construction``, ``ef_search``)
- Optional ``FAISS`` baseline (``IndexFlat*`` and ``IndexHNSWFlat``)
- Optional ``hnswlib`` baseline

Supports multi-size scaling runs (e.g., 10k, 50k, 100k vectors) on SIFT, GloVe,
or synthetic datasets with 500–1000 queries, fixed random seed, build-time &
memory recording, and automatic BruteForce-vs-HNSW crossover detection.

CLI usage::

    python -m benchmark.runner --dataset glove --sizes 10000 50000 100000 --n-queries 500 --download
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

from benchmark.datasets import BenchmarkDataset, load_benchmark_dataset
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
    rss_mb: float,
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
        "dataset": dataset.name,
        "n_base": int(dataset.base_vectors.shape[0]),
        "n_queries": int(dataset.query_vectors.shape[0]),
        "dim": int(dataset.base_vectors.shape[1]),
        "engine": name,
        "params": params,
        "build_time_sec": round(build_time_sec, 6),
        "build_peak_mb": round(build_peak_mb, 4),
        "rss_mb": round(rss_mb, 2),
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
            "dataset": dataset.name,
            "n_base": int(dataset.base_vectors.shape[0]),
            "n_queries": int(dataset.query_vectors.shape[0]),
            "dim": dim,
            "engine": "FAISS-Flat",
            "params": {"metric": dataset.metric},
            "build_time_sec": round(build_sec, 6),
            "build_peak_mb": round(mem["peak_mb"], 4),
            "rss_mb": round(mem["rss_mb"], 2),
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
                "dataset": dataset.name,
                "n_base": int(dataset.base_vectors.shape[0]),
                "n_queries": int(dataset.query_vectors.shape[0]),
                "dim": dim,
                "engine": "FAISS-HNSW",
                "params": {
                    "M": hnsw_m,
                    "ef_construction": ef_construction,
                    "ef_search": ef_s,
                },
                "build_time_sec": round(build_sec_hnsw, 6),
                "build_peak_mb": round(mem_hnsw["peak_mb"], 4),
                "rss_mb": round(mem_hnsw["rss_mb"], 2),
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


def _try_run_hnswlib_benchmarks(
    dataset: BenchmarkDataset,
    top_k: int,
    hnsw_m: int,
    ef_construction: int,
    ef_search_values: list[int],
) -> tuple[bool, list[dict[str, Any]]]:
    """Run hnswlib baseline benchmarks if hnswlib is installed."""
    try:
        import hnswlib  # type: ignore[import-not-found]
    except ImportError:
        return False, []

    space = "cosine" if dataset.metric == "cosine" else "l2"
    dim = int(dataset.base_vectors.shape[1])
    n_base = int(dataset.base_vectors.shape[0])

    index = hnswlib.Index(space=space, dim=dim)
    with track_peak_memory_mb() as mem:
        t0 = time.perf_counter()
        index.init_index(max_elements=n_base, ef_construction=ef_construction, M=hnsw_m)
        index.add_items(dataset.base_vectors, np.arange(n_base))
        build_sec = time.perf_counter() - t0

    results: list[dict[str, Any]] = []
    for ef_s in ef_search_values:
        index.set_ef(max(ef_s, top_k))
        latencies: list[float] = []
        predicted: list[list[str]] = []
        for q in dataset.query_vectors:
            t0 = time.perf_counter()
            labels, _ = index.knn_query(q, k=top_k)
            latencies.append(time.perf_counter() - t0)
            predicted.append([dataset.base_ids[int(i)] for i in labels[0]])

        lat_stats = compute_latency_stats(latencies)
        results.append(
            {
                "dataset": dataset.name,
                "n_base": n_base,
                "n_queries": int(dataset.query_vectors.shape[0]),
                "dim": dim,
                "engine": "hnswlib",
                "params": {
                    "M": hnsw_m,
                    "ef_construction": ef_construction,
                    "ef_search": ef_s,
                },
                "build_time_sec": round(build_sec, 6),
                "build_peak_mb": round(mem["peak_mb"], 4),
                "rss_mb": round(mem["rss_mb"], 2),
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


def _compute_crossover(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Determine the smallest dataset size N where custom HNSW beats BruteForce QPS."""
    sizes = sorted({r["n_base"] for r in runs})
    per_size: list[dict[str, Any]] = []
    crossover_n: int | None = None

    for n in sizes:
        bf_rows = [r for r in runs if r["n_base"] == n and r["engine"] == "BruteForceIndex"]
        hnsw_rows = [r for r in runs if r["n_base"] == n and r["engine"] == "HNSWIndex"]
        if not bf_rows or not hnsw_rows:
            continue
        bf_qps = bf_rows[0]["qps"]
        best_hnsw = max(hnsw_rows, key=lambda r: r["qps"])
        hnsw_wins = best_hnsw["qps"] > bf_qps
        if hnsw_wins and crossover_n is None:
            crossover_n = n
        per_size.append(
            {
                "n_base": n,
                "brute_force_qps": bf_qps,
                "best_hnsw_qps": best_hnsw["qps"],
                "best_hnsw_recall": best_hnsw["recall_at_k"],
                "hnsw_faster_than_brute_force": hnsw_wins,
            }
        )

    return {"crossover_n": crossover_n, "by_size": per_size}


def run_benchmark(
    dataset: BenchmarkDataset,
    top_k: int = 10,
    hnsw_configs: list[tuple[int, int]] | None = None,
    ef_search_values: list[int] | None = None,
    output_dir: str | Path = "results",
    seed: int = 42,
    save_files: bool = True,
) -> dict[str, Any]:
    """
    Execute the benchmark suite on a single ``dataset`` and optionally save reports.
    """
    return run_scaling_benchmark(
        datasets=[dataset],
        top_k=top_k,
        hnsw_configs=hnsw_configs,
        ef_search_values=ef_search_values,
        output_dir=output_dir,
        seed=seed,
        save_files=save_files,
    )


def run_scaling_benchmark(
    datasets: list[BenchmarkDataset],
    top_k: int = 10,
    hnsw_configs: list[tuple[int, int]] | None = None,
    ef_search_values: list[int] | None = None,
    output_dir: str | Path = "results",
    seed: int = 42,
    save_files: bool = True,
) -> dict[str, Any]:
    """
    Execute benchmarks across one or more dataset scales and parameter sweeps.
    """
    if hnsw_configs is None:
        hnsw_configs = [
            (8, 50),
            (8, 100),
            (16, 100),
            (16, 200),
            (32, 200),
        ]
    if ef_search_values is None:
        ef_search_values = [16, 32, 64]

    runs: list[dict[str, Any]] = []
    faiss_available = False
    hnswlib_available = False

    for dataset in datasets:
        use_tm = dataset.base_vectors.shape[0] < 2000
        # 1. Custom BruteForceIndex
        bf = BruteForceIndex(metric=dataset.metric)
        with track_peak_memory_mb(use_tracemalloc=use_tm) as bf_mem:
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
                rss_mb=bf_mem["rss_mb"],
            )
        )

        # 2. Custom HNSWIndex parameter sweep (M, ef_construction, ef_search)
        for m_val, ef_c in hnsw_configs:
            hnsw = HNSWIndex(
                metric=dataset.metric,
                M=m_val,
                ef_construction=ef_c,
                ef_search=ef_search_values[0],
                seed=seed,
            )
            with track_peak_memory_mb(use_tracemalloc=use_tm) as hnsw_mem:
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
                        rss_mb=hnsw_mem["rss_mb"],
                    )
                )

        # 3. Optional FAISS & hnswlib baselines
        f_ok, faiss_runs = _try_run_faiss_benchmarks(
            dataset=dataset,
            top_k=top_k,
            hnsw_m=16,
            ef_construction=100,
            ef_search_values=ef_search_values,
        )
        faiss_available = faiss_available or f_ok
        runs.extend(faiss_runs)

        h_ok, hnswlib_runs = _try_run_hnswlib_benchmarks(
            dataset=dataset,
            top_k=top_k,
            hnsw_m=16,
            ef_construction=100,
            ef_search_values=ef_search_values,
        )
        hnswlib_available = hnswlib_available or h_ok
        runs.extend(hnswlib_runs)

    last_ds = datasets[-1]
    report: dict[str, Any] = {
        "metadata": {
            **_get_environment_metadata(),
            "seed": seed,
            "dataset": last_ds.name,
            "sizes": [int(d.base_vectors.shape[0]) for d in datasets],
            "n_base": int(last_ds.base_vectors.shape[0]),
            "n_queries": int(last_ds.query_vectors.shape[0]),
            "dim": int(last_ds.base_vectors.shape[1]),
            "top_k": top_k,
            "metric": last_ds.metric,
            "faiss_available": faiss_available,
            "hnswlib_available": hnswlib_available,
        },
        "crossover_analysis": _compute_crossover(runs),
        "results": runs,
    }

    if save_files:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / "benchmark_results.json"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        csv_path = out_dir / "benchmark_results.csv"
        fieldnames = [
            "dataset",
            "n_base",
            "n_queries",
            "dim",
            "engine",
            "params",
            "build_time_sec",
            "build_peak_mb",
            "rss_mb",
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
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "glove", "sift"],
        default="synthetic",
        help="Dataset source (default: synthetic).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[10000, 50000, 100000],
        help="Dataset sizes to benchmark (default: 10000 50000 100000).",
    )
    parser.add_argument("--n-queries", type=int, default=500, help="Number of queries.")
    parser.add_argument("--dim", type=int, default=64, help="Vector dimension.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K cutoff.")
    parser.add_argument(
        "--metric",
        choices=["cosine", "euclidean"],
        default="cosine",
        help="Similarity metric (for synthetic).",
    )
    parser.add_argument(
        "--ef-search",
        type=int,
        nargs="+",
        default=[16, 32, 64, 128, 256],
        help="ef_search values to sweep (default: 16 32 64 128 256).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download GloVe/SIFT dataset automatically if missing.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a single compact sweep (M=16, ef_construction=100) for fast testing.",
    )
    parser.add_argument("--output-dir", default="results", help="Output directory.")
    args = parser.parse_args()

    datasets = [
        load_benchmark_dataset(
            dataset_name=args.dataset,
            n_base=n_base,
            n_queries=args.n_queries,
            dim=args.dim,
            top_k=args.top_k,
            metric=args.metric,
            seed=args.seed,
            download=args.download,
        )
        for n_base in args.sizes
    ]

    hnsw_configs = (
        [(16, 100)]
        if args.quick
        else [(8, 50), (8, 100), (16, 100), (16, 200), (32, 200)]
    )
    report = run_scaling_benchmark(
        datasets=datasets,
        top_k=args.top_k,
        hnsw_configs=hnsw_configs,
        ef_search_values=args.ef_search,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(f"Benchmark complete. Saved reports to {args.output_dir}/")
    print(f"Crossover analysis: {report['crossover_analysis']}")
    for row in report["results"]:
        print(
            f"  N={row['n_base']:6d} | {row['engine']:16s} | Recall@{args.top_k}={row['recall_at_k']:.3f} | "
            f"p50={row['p50_ms']:.3f}ms | QPS={row['qps']:.1f} | "
            f"build={row['build_time_sec']:.2f}s | mem={row['build_peak_mb']:.2f}MB"
        )


if __name__ == "__main__":
    main()
