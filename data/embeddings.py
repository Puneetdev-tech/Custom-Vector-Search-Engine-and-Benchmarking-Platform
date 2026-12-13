"""
data/embeddings.py
------------------
Text embedding wrapper around ``sentence-transformers`` (default
``all-MiniLM-L6-v2``) with a deterministic lightweight hash-projection
fallback for offline environments and fast unit tests.

Outputs contiguous ``np.float32`` arrays:
- ``encode(texts)``       -> shape ``(N, D)``
- ``encode_query(query)`` -> shape ``(D,)``
"""

import hashlib
import re

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VALID_BACKENDS = ("auto", "sentence-transformers", "mock")


class EmbeddingModel:
    """
    Generate dense ``np.float32`` embeddings for documents and queries.

    Parameters
    ----------
    model_name : str, optional
        HuggingFace / SentenceTransformers model name
        (default ``"all-MiniLM-L6-v2"``).
    backend : str, optional
        ``"auto"`` (use SentenceTransformers if available, else deterministic
        mock), ``"sentence-transformers"`` (strict), or ``"mock"`` (fast offline
        hash-projection embeddings).
    mock_dim : int, optional
        Embedding dimension when using the ``"mock"`` backend (default 384).
    normalize : bool, optional
        Whether to L2-normalize output vectors (default True).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        backend: str = "auto",
        mock_dim: int = 384,
        normalize: bool = True,
    ) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend {backend!r}. Must be one of {_VALID_BACKENDS}."
            )
        if isinstance(mock_dim, bool) or not isinstance(mock_dim, int) or mock_dim < 1:
            raise ValueError(f"mock_dim must be a positive integer, got {mock_dim!r}.")

        self.model_name: str = model_name
        self.backend: str = backend
        self.mock_dim: int = mock_dim
        self.normalize: bool = normalize

        self._st_model = None
        self._active_backend: str | None = None
        self._dim: int | None = None

        if backend == "mock":
            self._active_backend = "mock"
            self._dim = mock_dim
        elif backend == "sentence-transformers":
            self._load_sentence_transformer(strict=True)
        else:
            self._load_sentence_transformer(strict=False)

    def _load_sentence_transformer(self, strict: bool) -> None:
        """Attempt to load SentenceTransformer, falling back to mock if not strict."""
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self._active_backend = "sentence-transformers"
            dim = self._st_model.get_sentence_embedding_dimension()
            self._dim = int(dim) if dim is not None else self.mock_dim
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    f"Failed to load SentenceTransformer {self.model_name!r}: {exc}"
                ) from exc
            self._st_model = None
            self._active_backend = "mock"
            self._dim = self.mock_dim

    @property
    def active_backend(self) -> str:
        """Return which backend is active (``'sentence-transformers'`` or ``'mock'``)."""
        assert self._active_backend is not None
        return self._active_backend

    @property
    def dimension(self) -> int:
        """Return the output embedding dimension D."""
        assert self._dim is not None
        return self._dim

    def _encode_mock(self, texts: list[str]) -> np.ndarray:
        """
        Deterministic token-hashed projection into ``mock_dim`` dimensions.

        Texts sharing tokens produce positively correlated vectors, enabling
        meaningful offline similarity tests without downloading model weights.
        """
        vectors = np.zeros((len(texts), self.mock_dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                # Deterministic fallback for punctuation-only strings
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                seed = int.from_bytes(digest[:8], "little")
                rng = np.random.default_rng(seed)
                vectors[row_idx] = rng.standard_normal(self.mock_dim).astype(np.float32)
            else:
                for token in tokens:
                    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
                    bucket_a = int.from_bytes(digest[0:4], "little") % self.mock_dim
                    bucket_b = int.from_bytes(digest[4:8], "little") % self.mock_dim
                    sign_a = 1.0 if (digest[8] & 1) == 0 else -1.0
                    sign_b = 1.0 if (digest[9] & 1) == 0 else -1.0
                    vectors[row_idx, bucket_a] += sign_a
                    vectors[row_idx, bucket_b] += 0.5 * sign_b

            if self.normalize:
                norm = float(np.linalg.norm(vectors[row_idx]))
                if norm > 0.0:
                    vectors[row_idx] /= norm

        return np.ascontiguousarray(vectors, dtype=np.float32)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode a batch of text strings into a 2-D ``np.float32`` matrix of shape (N, D).
        """
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings.")
        if len(texts) == 0:
            raise ValueError("Cannot encode an empty list of texts.")

        if self._active_backend == "sentence-transformers" and self._st_model is not None:
            vecs = self._st_model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.ascontiguousarray(vecs, dtype=np.float32)

        return self._encode_mock(texts)

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string into a 1-D ``np.float32`` vector of shape (D,).
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}.")
        if query.strip() == "":
            raise ValueError("query must not be empty.")
        return np.ascontiguousarray(self.encode([query])[0], dtype=np.float32)
