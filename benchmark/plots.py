"""
benchmark/plots.py
------------------
Generate matplotlib comparison charts from saved benchmark results in ``results/``:
- ``recall_vs_qps.png`` (standard ANN Recall@K vs. QPS Pareto curve)
- ``latency_comparison.png`` (p50 & p95 latency comparison)
- ``crossover_scaling.png`` (Brute Force vs. HNSW QPS across dataset sizes)
"""

import json
from pathlib import Path
from typing import Any


def generate_benchmark_plots(
    results_json: str | Path = "results/benchmark_results.json",
    output_dir: str | Path = "results",
) -> list[Path]:
    """
    Read ``benchmark_results.json`` and save PNG charts to ``output_dir``.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to generate benchmark plots. "
            "Install it via `pip install matplotlib`."
        ) from exc

    json_path = Path(results_json)
    if not json_path.exists():
        raise FileNotFoundError(f"Benchmark report not found: {json_path}")

    report: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = report.get("results", [])
    if not runs:
        raise ValueError("Benchmark report contains no result rows.")

    meta = report.get("metadata", {})
    top_k = meta.get("top_k", 10)
    dataset_name = meta.get("dataset", "dataset")
    max_n = max(r.get("n_base", meta.get("n_base", 0)) for r in runs)
    max_runs = [r for r in runs if r.get("n_base", max_n) == max_n]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Recall@K vs QPS trade-off plot (at largest dataset size)
    fig, ax = plt.subplots(figsize=(8, 5))
    series: dict[str, list[dict[str, Any]]] = {}
    for row in max_runs:
        params = row.get("params", {})
        if row["engine"] == "HNSWIndex":
            label = f"HNSW (M={params.get('M')}, efc={params.get('ef_construction')})"
        else:
            label = row["engine"]
        series.setdefault(label, []).append(row)

    for label, s_rows in series.items():
        s_sorted = sorted(s_rows, key=lambda r: r["recall_at_k"])
        ax.plot(
            [r["recall_at_k"] for r in s_sorted],
            [r["qps"] for r in s_sorted],
            marker="o",
            linewidth=2,
            label=label,
        )

    ax.set_title(f"Recall@{top_k} vs. Throughput (QPS) — {dataset_name}")
    ax.set_xlabel(f"Recall@{top_k}")
    ax.set_ylabel("Queries Per Second (QPS)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    recall_qps_path = out_dir / "recall_vs_qps.png"
    fig.savefig(recall_qps_path, dpi=150)
    plt.close(fig)
    generated.append(recall_qps_path)

    # 2. Latency (p50 & p95) bar chart (at largest dataset size)
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = []
    p50_vals = []
    p95_vals = []
    for row in max_runs:
        params = row.get("params", {})
        ef_s = params.get("ef_search")
        m_val = params.get("M")
        if ef_s is not None:
            label = f"{row['engine']} (M={m_val}, ef={ef_s})"
        else:
            label = row["engine"]
        labels.append(label)
        p50_vals.append(row["p50_ms"])
        p95_vals.append(row["p95_ms"])

    x = list(range(len(labels)))
    width = 0.35
    ax.bar([i - width / 2 for i in x], p50_vals, width=width, label="p50 (ms)")
    ax.bar([i + width / 2 for i in x], p95_vals, width=width, label="p95 (ms)")
    ax.set_title(f"Query Latency Comparison — {dataset_name}")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    latency_path = out_dir / "latency_comparison.png"
    fig.savefig(latency_path, dpi=150)
    plt.close(fig)
    generated.append(latency_path)

    # 3. Crossover scaling chart (when multiple sizes exist)
    by_size = report.get("crossover_analysis", {}).get("by_size", [])
    if len(by_size) >= 2:
        fig, ax = plt.subplots(figsize=(8, 5))
        ns = [item["n_base"] for item in by_size]
        bf_qps = [item["brute_force_qps"] for item in by_size]
        hnsw_qps = [item["best_hnsw_qps"] for item in by_size]

        ax.plot(ns, bf_qps, marker="s", linewidth=2, label="BruteForceIndex")
        ax.plot(ns, hnsw_qps, marker="o", linewidth=2, label="HNSWIndex (best QPS)")
        ax.set_title("Scaling Crossover: Brute Force vs. Custom HNSW")
        ax.set_xlabel("Dataset Size (N vectors)")
        ax.set_ylabel("Queries Per Second (QPS)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        fig.tight_layout()

        crossover_path = out_dir / "crossover_scaling.png"
        fig.savefig(crossover_path, dpi=150)
        plt.close(fig)
        generated.append(crossover_path)

    return generated
