"""
data/storage.py
---------------
Disk persistence for ingested document chunks, metadata, ID mappings,
raw ``np.float32`` embeddings, and serialized index snapshots.
"""

import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from data.ingest import DocumentChunk


class DocumentStore:
    """
    In-memory and on-disk store for document texts, metadata, and vectors.

    Persists:
    - ``documents.json``: ordered list of ``{"id", "text", "metadata"}``
    - ``vectors.npy`` (when vectors are stored): ``np.float32`` array ``(N, D)``
    """

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._ids: list[str] = []
        self._vectors: np.ndarray | None = None

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: np.ndarray | None = None,
    ) -> None:
        """Add ``DocumentChunk`` objects (and optionally matching vectors) to the store."""
        if not chunks:
            raise ValueError("Cannot add an empty list of chunks.")

        if vectors is not None:
            if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
                raise ValueError("vectors must be a 2-D numpy ndarray.")
            if vectors.shape[0] != len(chunks):
                raise ValueError(
                    f"Length mismatch: {len(chunks)} chunks vs {vectors.shape[0]} vectors."
                )

        for chunk in chunks:
            if chunk.id in self._records:
                raise ValueError(f"Duplicate chunk id in store: {chunk.id!r}.")

        for chunk in chunks:
            self._ids.append(chunk.id)
            self._records[chunk.id] = {
                "id": chunk.id,
                "text": chunk.text,
                "metadata": dict(chunk.metadata),
            }

        if vectors is not None:
            vecs_f32 = np.ascontiguousarray(vectors, dtype=np.float32)
            if self._vectors is None:
                self._vectors = vecs_f32.copy()
            else:
                if vecs_f32.shape[1] != self._vectors.shape[1]:
                    raise ValueError(
                        f"Vector dimension mismatch: {self._vectors.shape[1]} vs {vecs_f32.shape[1]}."
                    )
                self._vectors = np.ascontiguousarray(
                    np.vstack([self._vectors, vecs_f32]), dtype=np.float32
                )

    def get(self, doc_id: str) -> dict[str, Any]:
        """Return ``{"id", "text", "metadata"}`` for ``doc_id``."""
        if doc_id not in self._records:
            raise KeyError(f"Document id not found: {doc_id!r}.")
        return self._records[doc_id]

    @property
    def ids(self) -> list[str]:
        """Return ordered list of stored document IDs."""
        return list(self._ids)

    @property
    def texts(self) -> list[str]:
        """Return ordered list of stored document texts."""
        return [self._records[doc_id]["text"] for doc_id in self._ids]

    @property
    def vectors(self) -> np.ndarray | None:
        """Return stored ``np.float32`` vector matrix, or None if not stored."""
        return self._vectors

    def __len__(self) -> int:
        return len(self._ids)

    def save(self, directory: str | Path) -> Path:
        """Persist documents, metadata, and optional vectors to ``directory``."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        docs_payload = [self._records[doc_id] for doc_id in self._ids]
        (out_dir / "documents.json").write_text(
            json.dumps(docs_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if self._vectors is not None:
            np.save(out_dir / "vectors.npy", self._vectors)

        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> "DocumentStore":
        """Load a previously saved ``DocumentStore`` from ``directory``."""
        in_dir = Path(directory)
        docs_file = in_dir / "documents.json"
        if not docs_file.exists():
            raise FileNotFoundError(f"No documents.json found in {in_dir}")

        docs_payload = json.loads(docs_file.read_text(encoding="utf-8"))
        chunks = [
            DocumentChunk(
                id=item["id"],
                text=item["text"],
                metadata=item.get("metadata", {}),
            )
            for item in docs_payload
        ]

        vecs_file = in_dir / "vectors.npy"
        vectors = np.load(vecs_file) if vecs_file.exists() else None

        store = cls()
        if chunks:
            store.add_chunks(chunks, vectors=vectors)
        return store


def save_index_state(index: Any, path: str | Path) -> Path:
    """Serialize an index object to disk using pickle."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def load_index_state(path: str | Path) -> Any:
    """Load a serialized index object from disk."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Index snapshot not found: {in_path}")
    with in_path.open("rb") as handle:
        return pickle.load(handle)
