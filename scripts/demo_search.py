"""
scripts/demo_search.py
----------------------
End-to-end CLI demo:
1. Ingests sample documents into overlapping chunks.
2. Generates dense float32 embeddings.
3. Indexes them with BruteForceIndex, custom HNSWIndex, BM25Index, and HybridSearch.
4. Runs sample queries and prints a side-by-side comparison.

Run from the repository root::

    python scripts/demo_search.py
"""

from data.embeddings import EmbeddingModel
from data.ingest import ingest_documents
from engine import BM25Index, BruteForceIndex, HNSWIndex, HybridSearch

SAMPLE_DOCUMENTS = [
    (
        "Hierarchical Navigable Small World (HNSW) graphs enable fast approximate "
        "nearest neighbor search in high-dimensional vector spaces using multi-layer "
        "proximity graphs."
    ),
    (
        "Brute force exact vector search computes cosine similarity or Euclidean "
        "distance against every stored vector, guaranteeing 100 percent recall at "
        "O(N * D) query complexity."
    ),
    (
        "Okapi BM25 is a sparse lexical retrieval algorithm that scores documents "
        "using inverse document frequency, term frequency saturation, and length "
        "normalization."
    ),
    (
        "Reciprocal Rank Fusion (RRF) combines ranked lists from dense semantic "
        "search and sparse BM25 keyword search into a single unified ranking."
    ),
    (
        "FastAPI and Streamlit provide a lightweight REST API and interactive web "
        "dashboard for document ingestion, search, and benchmark visualization."
    ),
]


def main() -> None:
    chunks = ingest_documents(
        SAMPLE_DOCUMENTS,
        source_prefix="demo",
        chunk_size=100,
        overlap=10,
    )
    ids = [c.id for c in chunks]
    texts = [c.text for c in chunks]

    embedder = EmbeddingModel(backend="auto")
    vectors = embedder.encode(texts)

    bf = BruteForceIndex(metric="cosine")
    bf.add(ids, vectors)

    hnsw = HNSWIndex(metric="cosine", M=8, ef_construction=64, ef_search=32, seed=42)
    hnsw.add(ids, vectors)

    bm25 = BM25Index()
    bm25.add(ids, texts)

    hybrid = HybridSearch(dense_index=hnsw, sparse_index=bm25, rrf_k=60)

    print(
        f"Indexed {len(chunks)} chunks | Embedding backend: {embedder.active_backend} "
        f"({embedder.dimension}D)"
    )

    queries = [
        "approximate nearest neighbor graph hnsw",
        "combine semantic and keyword search with rrf",
    ]
    text_by_id = {c.id: c.text for c in chunks}

    for query in queries:
        q_vec = embedder.encode_query(query)
        print(f"\n=== Query: {query!r} ===")
        modes = {
            "BruteForce": bf.search(q_vec, top_k=3),
            "HNSW": hnsw.search(q_vec, top_k=3),
            "BM25": bm25.search(query, top_k=3),
            "Hybrid(RRF)": hybrid.search(query, q_vec, top_k=3),
        }
        for mode_name, hits in modes.items():
            print(f"\n  [{mode_name}]")
            for rank, hit in enumerate(hits, start=1):
                snippet = text_by_id[hit["id"]][:68]
                print(f"    {rank}. {hit['id']} (score={hit['score']:.4f}) -> {snippet}...")


if __name__ == "__main__":
    main()
