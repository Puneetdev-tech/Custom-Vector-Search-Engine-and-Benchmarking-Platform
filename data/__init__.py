"""
data
----
Document ingestion, embedding generation, and persistence utilities.
"""

from data.embeddings import EmbeddingModel
from data.ingest import (
    DocumentChunk,
    chunk_text,
    clean_text,
    ingest_directory,
    ingest_documents,
    ingest_file,
    load_file,
)
from data.storage import DocumentStore, load_index_state, save_index_state

__all__ = [
    "DocumentChunk",
    "clean_text",
    "chunk_text",
    "load_file",
    "ingest_documents",
    "ingest_file",
    "ingest_directory",
    "EmbeddingModel",
    "DocumentStore",
    "save_index_state",
    "load_index_state",
]
