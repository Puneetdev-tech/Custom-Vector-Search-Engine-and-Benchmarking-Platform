"""
benchmark/plots.py
------------------
Generate matplotlib comparison charts from saved benchmark results in ``results/``.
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

    Returns
    -------
    list[Path]
        Paths to generated PNG chart files.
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

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Recall@K vs QPS trade-off plot
    fig, ax = plt.subplots(figsize=(8, 5))
    by_engine: dict[str, list[dict[str, Any]]] = {}
    for row in runs:
        by_engine.setdefault(row["engine"], []).append(row)

    for engine_name, engine_rows in by_engine.items():
        engine_rows_sorted = sorted(engine_rows, key=lambda r: r["recall_at_k"])
        recalls = [r["recall_at_k"] for r in engine_rows_sorted]
        qps_vals = [r["qps"] for r in engine_rows_sorted]
        ax.plot(recalls, qps_vals, marker="o", linewidth=2, label=engine_name)

    ax.set_title(f"Recall@{top_k} vs. Throughput (QPS) — {dataset_name}")
    ax.set_xlabel(f"Recall@{top_k}")
    ax.set_ylabel("Queries Per Second (QPS)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    recall_qps_path = out_dir / "recall_vs_qps.png"
    fig.savefig(recall_qps_path, dpi=150)
    plt.close(fig)
    generated.append(recall_qps_path)

    # 2. Latency (p50 & p95) bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = []
    p50_vals = []
    p95_vals = []
    for row in runs:
        ef_s = row.get("params", {}).get("ef_search")
        label = f"{row['engine']} (ef={ef_s})" if ef_s is not None else row["engine"]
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
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    latency_path = out_dir / "latency_comparison.png"
    fig.savefig(latency_path, dpi=150)
    plt.close(fig)
    generated.append(latency_path)

    return generated
