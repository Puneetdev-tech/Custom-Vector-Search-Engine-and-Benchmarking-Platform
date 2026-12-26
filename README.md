# Custom Vector Search Engine & Benchmarking Platform

A from-scratch vector search engine, hybrid retrieval system, and benchmarking platform built in Python and NumPy, integrated with document ingestion, embeddings, FastAPI, Streamlit, and Docker.

## Architecture

```
Documents (.txt, .md, .json, .csv, .pdf)
   │
   ▼
data/ingest.py ──▶ Overlapping Word Chunks (DocumentChunk)
   │
   ├──▶ data/embeddings.py (SentenceTransformers / Mock Fallback) ──▶ float32 (N, D)
   │         │
   │         ├──▶ engine/brute_force.py (Exact Top-K, O(N·D))
   │         └──▶ engine/hnsw.py        (Custom Multi-Layer HNSW Graph)
   │
   └──▶ engine/bm25.py (Okapi BM25 Sparse Index)
             │
             ▼
       engine/hybrid.py (Reciprocal Rank Fusion)
             │
             ▼
       api/main.py (FastAPI) ◀──▶ ui/app.py (Streamlit)
```

## Core Design Principles

- **From-Scratch Algorithms:** `BruteForceIndex`, `HNSWIndex`, `BM25Index`, and `HybridSearch` (RRF) are implemented in pure Python and NumPy. `faiss-cpu` is used strictly as an external baseline in `benchmark/runner.py`.
- **Unified Interface (`VectorIndex`):** Both `BruteForceIndex` and `HNSWIndex` implement `add(ids, vectors)`, `search(query_vector, top_k=10)`, and `__len__()`.
- **Higher-is-Better Scoring:** All search methods return `[{"id": str, "score": float}]` sorted descending (Euclidean distance is converted via $1 / (1 + d)$).

## Project Structure

```
engine/         VectorIndex ABC, metrics, BruteForceIndex, HNSWIndex, BM25Index, HybridSearch
data/           Document ingestion, embedding wrapper, disk persistence
benchmark/      Synthetic/SIFT/GloVe dataset loaders, Recall@K/latency metrics, runner, plots
api/            FastAPI service (/health, /ingest, /search, /benchmarks)
ui/             Streamlit interactive search & benchmark dashboard
scripts/        CLI end-to-end demo (demo_search.py)
tests/          Unit & integration test suite
```

## Setup

```bash
# Activate virtual environment
source VSE.env/bin/activate

# Install project & all dependencies (editable)
pip install -e ".[dev]"
```

## Running the CLI Demo

```bash
PYTHONPATH=. python scripts/demo_search.py
```

## Running Benchmarks & Plots

Run the entire benchmark pipeline (ANN scaling + parameter sweep + charts + hybrid IR evaluation) with **one command**:

```bash
# Quick smoke run
python scripts/run_all_benchmarks.py --quick

# Full scaling run on GloVe (10k, 50k, 100k vectors, 500 queries) + BEIR SciFact hybrid eval
python scripts/run_all_benchmarks.py --dataset glove --sizes 10000 50000 100000 --n-queries 500 --hybrid-dataset scifact --download
```

Or run individual stages:

```bash
# ANN scaling & parameter sweep (M in {8, 16, 32}, ef_construction in {50, 100, 200})
python -m benchmark.runner --dataset synthetic --sizes 10000 50000 100000 --n-queries 500 --seed 42

# Hybrid IR evaluation (BM25 vs. VectorOnly vs. Hybrid RRF using nDCG@10 & MRR@10)
python -m benchmark.hybrid_eval --dataset scifact --download

# Generate Recall vs. QPS, Latency, and Crossover Scaling PNG charts
python -c "from benchmark.plots import generate_benchmark_plots; generate_benchmark_plots()"
```

### Benchmark Results (10,000 Vectors, Random Synthetic Data)

Measured on **random synthetic test vectors** (`10,000` base vectors, `500` queries, `64` dimensions, `cosine` similarity, `top_k=10`) on Linux (`x86_64`, 2 CPUs, `Python 3.13.18`, `NumPy 2.5.3`, `faiss_available: true`). Full raw outputs are saved in [`results/benchmark_results.json`](results/benchmark_results.json) and [`results/benchmark_results.csv`](results/benchmark_results.csv).

| Engine | Parameters | Build Time (s) | Build Peak Mem (MB) | Recall@10 | p50 (ms) | p95 (ms) | QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| `BruteForceIndex` | `metric="cosine"` | 0.0022 | 3.1430 | 1.0000 | 0.8017 | 0.9572 | 1210.35 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=16` | 1059.0596 | 8.3437 | 0.5338 | 0.9360 | 1.5787 | 981.05 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=32` | 1059.0596 | 8.3437 | 0.7290 | 1.5553 | 2.7800 | 581.42 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=64` | 1059.0596 | 8.3437 | 0.8878 | 4.7743 | 5.6959 | 216.49 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=128` | 1059.0596 | 8.3437 | 0.9758 | 7.9434 | 8.8365 | 125.02 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=256` | 1059.0596 | 8.3437 | 0.9986 | 11.9054 | 14.9939 | 90.38 |
| `FAISS-Flat` | `metric="cosine"` | 0.0007 | 0.0004 | 1.0000 | 0.1548 | 0.2284 | 5827.64 |
| `FAISS-HNSW` | `M=16, ef_construction=100, ef_search=16` | 0.5463 | 0.0006 | 0.4944 | 0.0201 | 0.0323 | 45034.07 |
| `FAISS-HNSW` | `M=16, ef_construction=100, ef_search=32` | 0.5463 | 0.0006 | 0.6880 | 0.0306 | 0.0455 | 30065.19 |
| `FAISS-HNSW` | `M=16, ef_construction=100, ef_search=64` | 0.5463 | 0.0006 | 0.8560 | 0.0587 | 0.1123 | 14721.78 |
| `FAISS-HNSW` | `M=16, ef_construction=100, ef_search=128` | 0.5463 | 0.0006 | 0.9688 | 0.1080 | 0.1666 | 8149.55 |
| `FAISS-HNSW` | `M=16, ef_construction=100, ef_search=256` | 0.5463 | 0.0006 | 0.9962 | 0.2071 | 0.3127 | 4425.78 |

> *Notes: Custom `HNSWIndex` matches `FAISS-HNSW` recall closely across every `ef_search` setting (`0.9986` vs. `0.9962` at `ef_search=256`), confirming algorithmic correctness. Because the custom graph is written in pure Python, its build and query throughput are slower than C++/SIMD `FAISS` (and `tracemalloc` only captures Python heap allocations, which is why FAISS's C++ allocations report near-zero MB).*

### Previous Small-Scale Run (500 Vectors, Random Test Data)

The following earlier baseline was measured on **random synthetic test vectors** (`500` base vectors, `30` queries, `64` dimensions, `cosine` similarity, `top_k=10`) on macOS (`Python 3.14.4`, `NumPy 2.5.4`, `faiss-cpu` not installed):

| Engine | Parameters | Build Time (s) | Recall@10 | p50 (ms) | p95 (ms) | QPS |
|---|---|---:|---:|---:|---:|---:|
| `BruteForceIndex` | `metric="cosine"` | 0.0003 | 1.000 | 0.193 | 0.785 | 3353.7 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=16` | 27.990 | 0.950 | 0.786 | 1.439 | 1087.4 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=32` | 27.990 | 0.993 | 1.142 | 2.905 | 729.6 |
| `HNSWIndex` | `M=16, ef_construction=100, ef_search=64` | 27.990 | 1.000 | 1.774 | 2.227 | 577.8 |

> *Note: On a small 500-vector dataset, vectorized NumPy brute force is faster than pure-Python HNSW graph traversal; HNSW's sub-linear scaling advantage appears on larger corpora (e.g., SIFT/GloVe).*

## Running FastAPI & Streamlit

```bash
# Start FastAPI backend
uvicorn api.main:app --reload --port 8000

# Start Streamlit UI (in a second terminal)
streamlit run ui/app.py
```

## Docker

```bash
# Build image
docker build -t custom-vse .

# Run FastAPI backend
docker run -p 8000:8000 custom-vse

# Run Streamlit UI
docker run -p 8501:8501 custom-vse streamlit run ui/app.py --server.address 0.0.0.0
```

## Running Tests

```bash
pytest -v
```

## Reproducibility (Seed, Hardware & Library Versions)

Every benchmark report (`results/benchmark_results.json`) automatically records the exact environment metadata:

- **Default Random Seed:** `42` (`np.random.default_rng(42)` for synthetic generation, GloVe query splits, and `HNSWIndex` level sampling)
- **Measured Environment:** macOS `12.7.6` (`x86_64`, 4 CPUs), `Python 3.14.4`, `NumPy 2.5.4`
- **Optional Baselines:** `faiss-cpu>=1.8.0` and `hnswlib` are automatically benchmarked when installed in a compatible Python environment (e.g., Python 3.12 / Docker `.[ml]`).
