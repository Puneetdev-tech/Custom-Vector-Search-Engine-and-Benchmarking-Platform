"""
scripts/run_all_benchmarks.py
-----------------------------
One-command benchmark entrypoint that runs:
1. Multi-size ANN scaling & parameter sweep (``benchmark/runner.py``)
2. Chart generation (``benchmark/plots.py``)
3. Hybrid retrieval evaluation: BM25 vs. Vector vs. Hybrid RRF (``benchmark/hybrid_eval.py``)

Usage::

    python scripts/run_all_benchmarks.py --quick
    python scripts/run_all_benchmarks.py --dataset glove --sizes 10000 50000 100000 --n-queries 500 --download
"""

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmark.datasets import load_benchmark_dataset  # noqa: E402
from benchmark.hybrid_eval import run_hybrid_evaluation  # noqa: E402
from benchmark.plots import generate_benchmark_plots  # noqa: E402
from benchmark.runner import run_scaling_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all ANN and Hybrid benchmarks in one command.")
    parser.add_argument("--dataset", choices=["synthetic", "glove", "sift"], default="synthetic")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10000, 50000, 100000])
    parser.add_argument("--n-queries", type=int, default=500)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--metric", choices=["cosine", "euclidean"], default="cosine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--hybrid-dataset", choices=["builtin", "scifact"], default="builtin")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (500 & 1000 vectors, 50 queries).")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    sizes = [500, 1000] if args.quick else args.sizes
    n_queries = 50 if args.quick else args.n_queries
    hnsw_configs = [(16, 100)] if args.quick else [(8, 50), (8, 100), (16, 100), (16, 200), (32, 200)]

    print(f"[1/3] Running ANN scaling benchmark ({args.dataset}, sizes={sizes}, queries={n_queries}, seed={args.seed})...")
    datasets = [
        load_benchmark_dataset(
            dataset_name=args.dataset,
            n_base=n_base,
            n_queries=n_queries,
            dim=args.dim,
            top_k=args.top_k,
            metric=args.metric,
            seed=args.seed,
            download=args.download,
        )
        for n_base in sizes
    ]
    ann_report = run_scaling_benchmark(
        datasets=datasets,
        top_k=args.top_k,
        hnsw_configs=hnsw_configs,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(f"  Crossover analysis: {ann_report['crossover_analysis']}")

    print("[2/3] Generating benchmark plots...")
    charts = generate_benchmark_plots(
        results_json=Path(args.output_dir) / "benchmark_results.json",
        output_dir=args.output_dir,
    )
    for chart in charts:
        print(f"  Saved {chart}")

    print(f"[3/3] Running Hybrid IR evaluation ({args.hybrid_dataset})...")
    hybrid_report = run_hybrid_evaluation(
        dataset_name=args.hybrid_dataset,
        top_k=args.top_k,
        output_dir=args.output_dir,
        download=args.download,
    )
    for row in hybrid_report["results"]:
        print(
            f"  {row['mode']:10s} | nDCG@{args.top_k}={row['ndcg_at_10']:.4f} | "
            f"MRR@{args.top_k}={row['mrr_at_10']:.4f}"
        )

    print("All benchmarks complete.")


if __name__ == "__main__":
    main()
