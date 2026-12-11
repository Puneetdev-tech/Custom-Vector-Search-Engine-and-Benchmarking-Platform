"""
tests/test_data.py
------------------
Unit tests for data/ingest.py, data/embeddings.py, and data/storage.py.
"""

import json
import numpy as np
import pytest

from data import (
    DocumentStore,
    EmbeddingModel,
    chunk_text,
    clean_text,
    ingest_directory,
    ingest_documents,
    ingest_file,
    load_index_state,
    save_index_state,
)
from engine import BruteForceIndex


class TestIngest:
    """Tests for text cleaning, overlapping chunking, and file loading."""

    def test_clean_and_chunk_text_overlap(self):
        raw = "   ".join([f"w{i}" for i in range(10)])
        assert clean_text("  hello   world \n ") == "hello world"
        chunks = chunk_text(raw, chunk_size=4, overlap=1)
        assert chunks == [
            "w0 w1 w2 w3",
            "w3 w4 w5 w6",
            "w6 w7 w8 w9",
        ]

    def test_ingest_txt_json_csv_and_directory(self, tmp_path):
        (tmp_path / "a.txt").write_text("Vector search with HNSW and cosine.", encoding="utf-8")
        (tmp_path / "b.json").write_text(
            json.dumps([{"text": "BM25 keyword retrieval.", "topic": "ir"}]),
            encoding="utf-8",
        )
        (tmp_path / "c.csv").write_text("id,text\n1,Hybrid RRF search\n", encoding="utf-8")

        txt_chunks = ingest_file(tmp_path / "a.txt")
        assert len(txt_chunks) == 1
        assert "HNSW" in txt_chunks[0].text

        all_chunks = ingest_directory(tmp_path)
        assert len(all_chunks) == 3
        assert len({c.id for c in all_chunks}) == 3


class TestEmbeddings:
    """Tests for EmbeddingModel (mock backend)."""

    def test_mock_embeddings_shape_dtype_and_determinism(self):
        model = EmbeddingModel(backend="mock", mock_dim=64)
        assert model.active_backend == "mock"
        assert model.dimension == 64

        vecs1 = model.encode(["vector search", "hnsw graph"])
        vecs2 = model.encode(["vector search", "hnsw graph"])
        assert vecs1.shape == (2, 64)
        assert vecs1.dtype == np.float32
        np.testing.assert_array_equal(vecs1, vecs2)

        q = model.encode_query("vector search")
        assert q.shape == (64,)
        assert q.dtype == np.float32
        assert float(np.dot(q, vecs1[0])) > float(np.dot(q, vecs1[1]))


class TestStorage:
    """Tests for DocumentStore and index snapshot persistence."""

    def test_save_and_load_store_and_index(self, tmp_path):
        chunks = ingest_documents(["doc one text", "doc two text"], source_prefix="s")
        model = EmbeddingModel(backend="mock", mock_dim=16)
        vecs = model.encode([c.text for c in chunks])

        store = DocumentStore()
        store.add_chunks(chunks, vectors=vecs)
        store_dir = store.save(tmp_path / "store")

        loaded = DocumentStore.load(store_dir)
        assert len(loaded) == 2
        assert loaded.ids == store.ids
        assert loaded.texts == store.texts
        assert loaded.vectors is not None
        np.testing.assert_allclose(loaded.vectors, vecs)

        idx = BruteForceIndex()
        idx.add(loaded.ids, loaded.vectors)
        snap = save_index_state(idx, tmp_path / "bf.pkl")
        restored_idx = load_index_state(snap)
        assert len(restored_idx) == 2
