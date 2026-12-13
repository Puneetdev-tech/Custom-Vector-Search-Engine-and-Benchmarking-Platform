"""
tests/test_api.py
-----------------
End-to-end tests for FastAPI endpoints in api/main.py.
"""

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402


def test_api_health_ingest_search_and_benchmarks(tmp_path):
    app = create_app(
        storage_dir=tmp_path / "store",
        results_dir=tmp_path / "results",
        embedding_backend="mock",
    )
    client = TestClient(app)

    # 1. Health check before ingest
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["indexed_chunks"] == 0

    # 2. Search empty index returns 400
    empty_search = client.post("/search", json={"query": "hnsw", "mode": "hybrid"})
    assert empty_search.status_code == 400

    # 3. Ingest documents
    ingest_resp = client.post(
        "/ingest",
        json={
            "documents": [
                "HNSW graph enables fast approximate nearest neighbor vector search.",
                "BM25 scores documents by keyword frequency and inverse document frequency.",
            ],
            "source_prefix": "api_doc",
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["chunks_added"] == 2
    assert ingest_resp.json()["total_indexed"] == 2

    # 4. Search across all 4 modes
    for mode in ("brute_force", "hnsw", "bm25", "hybrid"):
        search_resp = client.post(
            "/search",
            json={"query": "hnsw vector search", "mode": mode, "top_k": 2},
        )
        assert search_resp.status_code == 200
        body = search_resp.json()
        assert body["mode"] == mode
        assert len(body["results"]) >= 1
        assert body["results"][0]["id"].startswith("api_doc_")

    # 5. Benchmarks endpoint (no report yet)
    bench_resp = client.get("/benchmarks")
    assert bench_resp.status_code == 200
    assert bench_resp.json()["available"] is False
