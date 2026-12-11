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

```bash
# Run synthetic benchmark (saves results/benchmark_results.json and .csv)
PYTHONPATH=. python -m benchmark.runner --n-base 500 --n-queries 30 --dim 64 --top-k 10 --metric cosine

# Generate comparison charts (requires matplotlib)
PYTHONPATH=. python -c "from benchmark.plots import generate_benchmark_plots; generate_benchmark_plots()"
```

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
