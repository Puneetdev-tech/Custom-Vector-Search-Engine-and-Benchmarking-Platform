"""
api/main.py
-----------
FastAPI backend exposing document ingestion, multi-mode search
(``brute_force``, ``hnsw``, ``bm25``, ``hybrid``), health check, and
benchmark results endpoints.

Run locally::

    uvicorn api.main:app --reload --port 8000
"""

import json
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data.embeddings import EmbeddingModel
from data.ingest import ingest_documents
from data.storage import DocumentStore
from engine.bm25 import BM25Index
from engine.brute_force import BruteForceIndex
from engine.hnsw import HNSWIndex
from engine.hybrid import HybridSearch


class IngestRequest(BaseModel):
    documents: list[str] = Field(..., min_length=1, description="Raw document texts.")
    source_prefix: str = Field(default="doc", description="ID prefix for chunks.")
    chunk_size: int = Field(default=120, ge=1)
    overlap: int = Field(default=20, ge=0)
    metadatas: list[dict[str, Any]] | None = None


class IngestResponse(BaseModel):
    chunks_added: int
    total_indexed: int
    embedding_backend: str
    dimension: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: Literal["brute_force", "hnsw", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=10, ge=1, le=100)
    ef_search: int | None = Field(default=None, ge=1)
    rrf_k: int = Field(default=60, ge=1)


class SearchHit(BaseModel):
    id: str
    score: float
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    mode: str
    query: str
    latency_ms: float
    results: list[SearchHit]


class SearchService:
    """Stateful service managing document storage, embeddings, and all indexes."""

    def __init__(
        self,
        storage_dir: str | Path = "results/store",
        results_dir: str | Path = "results",
        metric: str = "cosine",
        embedding_backend: str = "auto",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 50,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.results_dir = Path(results_dir)
        self.metric = metric

        self.embedder = EmbeddingModel(backend=embedding_backend)
        self.store = DocumentStore()
        self.brute_force = BruteForceIndex(metric=metric)
        self.hnsw = HNSWIndex(
            metric=metric,
            M=hnsw_m,
            ef_construction=hnsw_ef_construction,
            ef_search=hnsw_ef_search,
            seed=42,
        )
        self.bm25 = BM25Index()
        self._doc_counter = 0

        # Restore persisted documents if present.
        if (self.storage_dir / "documents.json").exists():
            loaded = DocumentStore.load(self.storage_dir)
            if len(loaded) > 0:
                self.store = loaded
                self.bm25.add(loaded.ids, loaded.texts)
                if loaded.vectors is not None:
                    self.brute_force.add(loaded.ids, loaded.vectors)
                    self.hnsw.add(loaded.ids, loaded.vectors)
                self._doc_counter = len(loaded)

    def ingest(self, request: IngestRequest) -> IngestResponse:
        """Chunk, embed, persist, and index incoming documents."""
        prefix = f"{request.source_prefix}_{self._doc_counter}"
        self._doc_counter += 1

        chunks = ingest_documents(
            texts=request.documents,
            source_prefix=prefix,
            chunk_size=request.chunk_size,
            overlap=request.overlap,
            metadatas=request.metadatas,
        )
        if not chunks:
            raise ValueError("No non-empty chunks produced from input documents.")

        ids = [c.id for c in chunks]
        texts = [c.text for c in chunks]
        vectors = self.embedder.encode(texts)

        self.store.add_chunks(chunks, vectors=vectors)
        self.store.save(self.storage_dir)

        self.brute_force.add(ids, vectors)
        self.hnsw.add(ids, vectors)
        self.bm25.add(ids, texts)

        return IngestResponse(
            chunks_added=len(chunks),
            total_indexed=len(self.store),
            embedding_backend=self.embedder.active_backend,
            dimension=self.embedder.dimension,
        )

    def search(self, request: SearchRequest) -> SearchResponse:
        """Execute search across the requested retrieval mode."""
        if len(self.store) == 0:
            raise ValueError("Index is empty. Ingest documents before searching.")

        t0 = time.perf_counter()
        if request.mode == "bm25":
            raw_hits = self.bm25.search(request.query, top_k=request.top_k)
        elif request.mode == "brute_force":
            q_vec = self.embedder.encode_query(request.query)
            raw_hits = self.brute_force.search(q_vec, top_k=request.top_k)
        elif request.mode == "hnsw":
            q_vec = self.embedder.encode_query(request.query)
            if request.ef_search is not None:
                self.hnsw.ef_search = request.ef_search
            raw_hits = self.hnsw.search(q_vec, top_k=request.top_k)
        else:
            q_vec = self.embedder.encode_query(request.query)
            if request.ef_search is not None:
                self.hnsw.ef_search = request.ef_search
            hybrid = HybridSearch(
                dense_index=self.hnsw,
                sparse_index=self.bm25,
                rrf_k=request.rrf_k,
            )
            raw_hits = hybrid.search(
                query_text=request.query,
                query_vector=q_vec,
                top_k=request.top_k,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hits: list[SearchHit] = []
        for item in raw_hits:
            record = self.store.get(item["id"])
            hits.append(
                SearchHit(
                    id=item["id"],
                    score=float(item["score"]),
                    text=record["text"],
                    metadata=record["metadata"],
                )
            )

        return SearchResponse(
            mode=request.mode,
            query=request.query,
            latency_ms=round(latency_ms, 4),
            results=hits,
        )


def create_app(
    storage_dir: str | Path = "results/store",
    results_dir: str | Path = "results",
    embedding_backend: str = "auto",
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    application = FastAPI(
        title="Custom Vector Search Engine API",
        version="0.1.0",
        description="Brute Force, Custom HNSW, BM25, and Hybrid (RRF) Search API.",
    )
    service = SearchService(
        storage_dir=storage_dir,
        results_dir=results_dir,
        embedding_backend=embedding_backend,
    )
    application.state.search_service = service

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "indexed_chunks": len(service.store),
            "embedding_backend": service.embedder.active_backend,
            "dimension": service.embedder.dimension,
            "metric": service.metric,
        }

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        try:
            return service.ingest(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        try:
            return service.search(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/benchmarks")
    def benchmarks() -> dict[str, Any]:
        report_file = service.results_dir / "benchmark_results.json"
        charts = sorted(
            str(p) for p in service.results_dir.glob("*.png") if p.is_file()
        )
        if not report_file.exists():
            return {"available": False, "report": None, "charts": charts}
        report = json.loads(report_file.read_text(encoding="utf-8"))
        return {"available": True, "report": report, "charts": charts}

    return application


app = create_app()
