"""
data/ingest.py
--------------
Document loading, text normalization, and overlapping chunking for the
vector search ingestion pipeline.

Supports ``.txt``, ``.md``, ``.json``, ``.csv``, and ``.pdf`` files as well as
raw in-memory text lists.
"""

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class DocumentChunk:
    """
    A single normalized, chunked passage ready for embedding and indexing.

    Attributes
    ----------
    id : str
        Unique chunk identifier (e.g. ``"notes_0_c0"``).
    text : str
        Cleaned text content of the chunk.
    metadata : dict[str, Any]
        Source metadata (``source``, ``chunk_index``, etc.).
    """

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip leading/trailing spaces."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}.")
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(
    text: str,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[str]:
    """
    Split cleaned text into overlapping word-based chunks.

    Parameters
    ----------
    text : str
        Input text string.
    chunk_size : int, optional
        Maximum number of words per chunk (default 120). Must be >= 1.
    overlap : int, optional
        Number of overlapping words between consecutive chunks (default 20).
        Must satisfy ``0 <= overlap < chunk_size``.

    Returns
    -------
    list[str]
        List of non-empty text chunks. Returns ``[]`` for empty/whitespace text.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}.")
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap!r}."
        )

    cleaned = clean_text(text)
    if not cleaned:
        return []

    words = cleaned.split(" ")
    if len(words) <= chunk_size:
        return [cleaned]

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def _extract_pdf_text(path: Path) -> str:
    """Extract text from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to ingest PDF files. Install it via `pip install pypdf`."
        ) from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_file(path: str | Path) -> list[tuple[str, dict[str, Any]]]:
    """
    Load raw text entries and metadata from a supported file.

    Supported formats: ``.txt``, ``.md``, ``.json``, ``.csv``, ``.pdf``.
    """
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    base_meta: dict[str, Any] = {"source": str(file_path), "filename": file_path.name}

    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8")
        return [(content, base_meta)]

    if suffix == ".pdf":
        content = _extract_pdf_text(file_path)
        return [(content, base_meta)]

    if suffix == ".json":
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        entries: list[tuple[str, dict[str, Any]]] = []
        items = payload if isinstance(payload, list) else [payload]
        for idx, item in enumerate(items):
            if isinstance(item, str):
                entries.append((item, {**base_meta, "record_index": idx}))
            elif isinstance(item, dict):
                text_val = item.get("text") or item.get("content") or ""
                if not isinstance(text_val, str):
                    text_val = str(text_val)
                extra_meta = {
                    k: v for k, v in item.items() if k not in {"text", "content"}
                }
                entries.append((text_val, {**base_meta, "record_index": idx, **extra_meta}))
            else:
                raise ValueError(
                    f"Unsupported JSON record type at index {idx}: {type(item).__name__}"
                )
        return entries

    if suffix == ".csv":
        entries = []
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return []
            for idx, row in enumerate(reader):
                if "text" in row:
                    text_val = row["text"] or ""
                elif "content" in row:
                    text_val = row["content"] or ""
                else:
                    text_val = " ".join(v for v in row.values() if v)
                extra_meta = {
                    k: v for k, v in row.items() if k not in {"text", "content"}
                }
                entries.append((text_val, {**base_meta, "record_index": idx, **extra_meta}))
        return entries

    raise ValueError(
        f"Unsupported file extension {suffix!r}. Supported: .txt, .md, .json, .csv, .pdf."
    )


def ingest_documents(
    texts: list[str],
    source_prefix: str = "doc",
    chunk_size: int = 120,
    overlap: int = 20,
    metadatas: list[dict[str, Any]] | None = None,
) -> list[DocumentChunk]:
    """
    Normalize and chunk a list of raw document strings into ``DocumentChunk``s.
    """
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise TypeError("texts must be a list of strings.")
    if metadatas is not None and len(metadatas) != len(texts):
        raise ValueError(
            f"Length mismatch: got {len(metadatas)} metadatas for {len(texts)} texts."
        )

    all_chunks: list[DocumentChunk] = []
    for doc_idx, text in enumerate(texts):
        base_meta = dict(metadatas[doc_idx]) if metadatas is not None else {}
        base_meta.setdefault("source", f"{source_prefix}_{doc_idx}")
        pieces = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for chunk_idx, piece in enumerate(pieces):
            chunk_id = f"{source_prefix}_{doc_idx}_c{chunk_idx}"
            meta = {**base_meta, "doc_index": doc_idx, "chunk_index": chunk_idx}
            all_chunks.append(DocumentChunk(id=chunk_id, text=piece, metadata=meta))
    return all_chunks


def ingest_file(
    path: str | Path,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[DocumentChunk]:
    """Load, normalize, and chunk a single file into ``DocumentChunk``s."""
    file_path = Path(path)
    entries = load_file(file_path)
    texts = [entry[0] for entry in entries]
    metas = [entry[1] for entry in entries]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", file_path.stem).strip("_") or "file"
    return ingest_documents(
        texts,
        source_prefix=stem,
        chunk_size=chunk_size,
        overlap=overlap,
        metadatas=metas,
    )


def ingest_directory(
    directory: str | Path,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[DocumentChunk]:
    """Recursively ingest all supported files in a directory."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    supported = {".txt", ".md", ".json", ".csv", ".pdf"}
    chunks: list[DocumentChunk] = []
    seen_ids: set[str] = set()

    for file_idx, file_path in enumerate(sorted(dir_path.rglob("*"))):
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue
        file_chunks = ingest_file(file_path, chunk_size=chunk_size, overlap=overlap)
        for chunk in file_chunks:
            cid = chunk.id
            if cid in seen_ids:
                cid = f"f{file_idx}_{cid}"
            seen_ids.add(cid)
            chunks.append(DocumentChunk(id=cid, text=chunk.text, metadata=chunk.metadata))
    return chunks
