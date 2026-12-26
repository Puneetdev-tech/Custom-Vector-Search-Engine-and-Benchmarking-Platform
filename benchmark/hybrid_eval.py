"""
benchmark/hybrid_eval.py
------------------------
Evaluate BM25-only, Dense-only, and Hybrid (RRF) retrieval using ``nDCG@10``
and ``MRR@10`` on either:
1. **BEIR SciFact** (``datasets/scifact/``, optionally auto-downloaded), or
2. A built-in deterministic labeled IR dataset for offline verification.

CLI usage::

    python -m benchmark.hybrid_eval
    python -m benchmark.hybrid_eval --dataset scifact --download
"""

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any
import urllib.request
import zipfile

from benchmark.metrics import mean_mrr_at_k, mean_ndcg_at_k
from data.embeddings import EmbeddingModel
from engine.bm25 import BM25Index
from engine.brute_force import BruteForceIndex
from engine.hybrid import HybridSearch

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def download_scifact(dest_dir: str | Path = "datasets/scifact") -> Path:
    """Download and extract BEIR SciFact into ``datasets/scifact`` if missing."""
    out_dir = Path(dest_dir)
    if (out_dir / "corpus.jsonl").exists() and (out_dir / "queries.jsonl").exists():
        return out_dir

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir.parent / "scifact.zip"
    urllib.request.urlretrieve(SCIFACT_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(path=out_dir.parent)
    return out_dir


def load_scifact_dataset(
    scifact_dir: str | Path = "datasets/scifact",
    max_docs: int | None = None,
    max_queries: int | None = None,
    download: bool = False,
) -> tuple[list[str], list[str], list[tuple[str, str, dict[str, float]]]]:
    """
    Load BEIR SciFact corpus, queries, and test qrels.

    Returns ``(doc_ids, doc_texts, query_items)`` where each item in
    ``query_items`` is ``(query_id, query_text, qrels_dict)``.
    """
    root = Path(scifact_dir)
    if download and not (root / "corpus.jsonl").exists():
        download_scifact(root)

    corpus_file = root / "corpus.jsonl"
    queries_file = root / "queries.jsonl"
    qrels_file = root / "qrels" / "test.tsv"
    if not corpus_file.exists() or not queries_file.exists() or not qrels_file.exists():
        raise FileNotFoundError(
            f"SciFact files not found in {root}. Pass --download or place BEIR scifact there."
        )

    doc_ids: list[str] = []
    doc_texts: list[str] = []
    with corpus_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            doc_ids.append(str(rec["_id"]))
            title = rec.get("title", "")
            text = rec.get("text", "")
            doc_texts.append(f"{title}. {text}".strip())
            if max_docs is not None and len(doc_ids) >= max_docs:
                break

    doc_id_set = set(doc_ids)
    qrels_by_qid: dict[str, dict[str, float]] = {}
    with qrels_file.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            score = float(row["score"])
            if cid in doc_id_set and score > 0:
                qrels_by_qid.setdefault(qid, {})[cid] = score

    query_items: list[tuple[str, str, dict[str, float]]] = []
    with queries_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            qid = str(rec["_id"])
            if qid in qrels_by_qid:
                query_items.append((qid, str(rec["text"]), qrels_by_qid[qid]))
                if max_queries is not None and len(query_items) >= max_queries:
                    break

    return doc_ids, doc_texts, query_items


def load_builtin_labeled_ir_dataset() -> tuple[
    list[str], list[str], list[tuple[str, str, dict[str, float]]]
]:
    """
    Deterministic labeled IR evaluation set for offline hybrid verification.
    """
    docs = [
        ("d1", "HNSW multi-layer proximity graph enables sub-linear approximate nearest neighbor vector search with ef_search and M parameters."),
        ("d2", "Brute force exact search computes cosine similarity and Euclidean distance across all float32 vectors in O(N*D) time."),
        ("d3", "Okapi BM25 scores lexical keyword matches using inverse document frequency, k1 term saturation, and length normalization."),
        ("d4", "Reciprocal Rank Fusion (RRF) merges dense vector rankings and sparse BM25 rankings using 1 / (60 + rank)."),
        ("d5", "FAISS IndexHNSWFlat provides a C++ baseline for high-throughput approximate nearest neighbor search on SIFT1M."),
        ("d6", "GloVe 6B word embeddings represent semantic similarity in 50 to 300 dimensional cosine space."),
        ("d7", "SciFact is a labeled scientific claim verification benchmark dataset from BEIR used to measure nDCG@10 and MRR."),
        ("d8", "FastAPI exposes /ingest and /search REST endpoints backed by DocumentStore disk persistence."),
        ("d9", "Streamlit interactive dashboard visualizes Recall@10 versus QPS trade-offs and hybrid search results."),
        ("d10", "SentenceTransformers all-MiniLM-L6-v2 encodes passages into 384-dimensional normalized float32 vectors."),
    ]
    doc_ids = [d[0] for d in docs]
    doc_texts = [d[1] for d in docs]

    queries = [
        ("q1", "approximate nearest neighbor hnsw graph ef_search", {"d1": 2.0, "d5": 1.0}),
        ("q2", "exact cosine similarity brute force O(N*D)", {"d2": 2.0}),
        ("q3", "bm25 lexical keyword frequency k1 idf", {"d3": 2.0}),
        ("q4", "combine dense vector and bm25 with rrf fusion", {"d4": 2.0, "d1": 1.0, "d3": 1.0}),
        ("q5", "scifact beir ndcg@10 mrr evaluation", {"d7": 2.0}),
        ("q6", "sift1m faiss baseline indexhnswflat", {"d5": 2.0}),
        ("q7", "glove 6b cosine embeddings", {"d6": 2.0}),
        ("q8", "fastapi rest endpoints documentstore", {"d8": 2.0}),
    ]
    return doc_ids, doc_texts, queries


def run_hybrid_evaluation(
    dataset_name: str = "builtin",
    top_k: int = 10,
    embedding_backend: str = "auto",
    output_dir: str | Path = "results",
    download: bool = False,
    max_docs: int | None = None,
    max_queries: int | None = None,
) -> dict[str, Any]:
    """
    Compare BM25-only, Vector-only (BruteForceIndex), and Hybrid RRF using
    nDCG@10 and MRR@10.
    """
    if dataset_name == "scifact":
        doc_ids, doc_texts, query_items = load_scifact_dataset(
            max_docs=max_docs,
            max_queries=max_queries,
            download=download,
        )
    elif dataset_name == "builtin":
        doc_ids, doc_texts, query_items = load_builtin_labeled_ir_dataset()
    else:
        raise ValueError(f"Unsupported hybrid dataset {dataset_name!r}. Choose 'scifact' or 'builtin'.")

    embedder = EmbeddingModel(backend=embedding_backend)
    doc_vectors = embedder.encode(doc_texts)

    dense_index = BruteForceIndex(metric="cosine")
    dense_index.add(doc_ids, doc_vectors)

    bm25_index = BM25Index()
    bm25_index.add(doc_ids, doc_texts)

    hybrid = HybridSearch(dense_index=dense_index, sparse_index=bm25_index, rrf_k=60)

    qrels_list = [qrels for _, _, qrels in query_items]
    mode_results: dict[str, list[list[str]]] = {
        "BM25": [],
        "VectorOnly": [],
        "HybridRRF": [],
    }
    mode_latencies: dict[str, list[float]] = {
        "BM25": [],
        "VectorOnly": [],
        "HybridRRF": [],
    }

    for _, q_text, _ in query_items:
        q_vec = embedder.encode_query(q_text)

        t0 = time.perf_counter()
        bm25_hits = bm25_index.search(q_text, top_k=top_k)
        mode_latencies["BM25"].append((time.perf_counter() - t0) * 1000.0)
        mode_results["BM25"].append([h["id"] for h in bm25_hits])

        t0 = time.perf_counter()
        vec_hits = dense_index.search(q_vec, top_k=top_k)
        mode_latencies["VectorOnly"].append((time.perf_counter() - t0) * 1000.0)
        mode_results["VectorOnly"].append([h["id"] for h in vec_hits])

        t0 = time.perf_counter()
        hyb_hits = hybrid.search(q_text, q_vec, top_k=top_k)
        mode_latencies["HybridRRF"].append((time.perf_counter() - t0) * 1000.0)
        mode_results["HybridRRF"].append([h["id"] for h in hyb_hits])

    rows: list[dict[str, Any]] = []
    for mode_name in ("BM25", "VectorOnly", "HybridRRF"):
        preds = mode_results[mode_name]
        lats = mode_latencies[mode_name]
        rows.append(
            {
                "mode": mode_name,
                "ndcg_at_10": round(mean_ndcg_at_k(preds, qrels_list, k=top_k), 4),
                "mrr_at_10": round(mean_mrr_at_k(preds, qrels_list, k=top_k), 4),
                "mean_ms": round(sum(lats) / len(lats), 4),
            }
        )

    report: dict[str, Any] = {
        "dataset": dataset_name,
        "num_docs": len(doc_ids),
        "num_queries": len(query_items),
        "embedding_backend": embedder.active_backend,
        "top_k": top_k,
        "results": rows,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hybrid_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with (out_dir / "hybrid_eval.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mode", "ndcg_at_10", "mrr_at_10", "mean_ms"])
        writer.writeheader()
        writer.writerows(rows)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25 vs Vector vs Hybrid RRF.")
    parser.add_argument("--dataset", choices=["builtin", "scifact"], default="builtin")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    report = run_hybrid_evaluation(
        dataset_name=args.dataset,
        top_k=args.top_k,
        output_dir=args.output_dir,
        download=args.download,
        max_docs=args.max_docs,
        max_queries=args.max_queries,
    )
    print(f"Hybrid Evaluation ({report['dataset']} | docs={report['num_docs']}, queries={report['num_queries']}):")
    for row in report["results"]:
        print(
            f"  {row['mode']:10s} | nDCG@{args.top_k}={row['ndcg_at_10']:.4f} | "
            f"MRR@{args.top_k}={row['mrr_at_10']:.4f} | mean={row['mean_ms']:.3f}ms"
        )


if __name__ == "__main__":
    main()
