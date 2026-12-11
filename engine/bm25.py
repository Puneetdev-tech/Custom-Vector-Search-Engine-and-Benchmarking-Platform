"""
engine/bm25.py
--------------
From-scratch Okapi BM25 sparse keyword search index.

Implements:
- Lowercasing alphanumeric regex tokenization
- Robertson–Sparck Jones IDF with non-negative +1 smoothing
- Term-frequency saturation (k1) and document-length normalization (b)
- Higher-is-better scoring returning [{"id": str, "score": float}]
"""

from collections import Counter
import math
import re
from typing import Any

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class BM25Index:
    """
    Okapi BM25 sparse keyword search index.

    Parameters
    ----------
    k1 : float, optional
        Term-frequency saturation parameter (default 1.5). Must be >= 0.
    b : float, optional
        Document-length normalization parameter in [0.0, 1.0] (default 0.75).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or k1 < 0:
            raise ValueError(f"k1 must be a non-negative number, got {k1!r}.")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not (0.0 <= b <= 1.0):
            raise ValueError(f"b must be between 0.0 and 1.0, got {b!r}.")

        self.k1: float = float(k1)
        self.b: float = float(b)

        self._ids: list[str] = []
        self._id_set: set[str] = set()
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._df: Counter[str] = Counter()
        self._inverted_index: dict[str, list[int]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Convert text into lowercase alphanumeric tokens."""
        return _TOKEN_PATTERN.findall(text.lower())

    def _recompute_stats(self) -> None:
        """Recompute average document length and IDF table after corpus updates."""
        n_docs = len(self._ids)
        if n_docs == 0:
            self._avgdl = 0.0
            self._idf = {}
            return

        self._avgdl = sum(self._doc_lengths) / n_docs
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self._df.items()
        }

    def add(self, ids: list[str], texts: list[str]) -> None:
        """
        Add documents to the BM25 index.

        Parameters
        ----------
        ids : list[str]
            Unique non-empty string identifiers.
        texts : list[str]
            Document text strings, same length as ``ids``.
        """
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise TypeError("ids must be a list of strings.")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings.")
        if len(ids) == 0:
            raise ValueError("Cannot add an empty batch of documents.")
        if len(ids) != len(texts):
            raise ValueError(
                f"Length mismatch: got {len(ids)} ids for {len(texts)} texts."
            )
        if any(doc_id.strip() == "" for doc_id in ids):
            raise ValueError("ids must not contain empty or whitespace-only strings.")
        if len(set(ids)) != len(ids):
            raise ValueError("ids contains duplicate identifiers within the batch.")
        duplicates = self._id_set.intersection(ids)
        if duplicates:
            sample = sorted(duplicates)[0]
            raise ValueError(f"Duplicate id already exists in index: {sample!r}.")

        for doc_id, text in zip(ids, texts):
            tokens = self._tokenize(text)
            tf = Counter(tokens)
            doc_idx = len(self._ids)

            self._ids.append(doc_id)
            self._id_set.add(doc_id)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))

            for term in tf:
                self._df[term] += 1
                self._inverted_index.setdefault(term, []).append(doc_idx)

        self._recompute_stats()

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """
        Search indexed documents using Okapi BM25.

        Parameters
        ----------
        query : str
            Natural-language query string.
        top_k : int, optional
            Maximum number of matching results to return (default 10).

        Returns
        -------
        list[dict[str, Any]]
            Matching documents sorted best-first: ``[{"id": str, "score": float}]``.
            Returns ``[]`` if no query terms match any document.
        """
        if len(self._ids) == 0:
            raise ValueError("Cannot search an empty index.")
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}.")
        if query.strip() == "":
            raise ValueError("query must not be empty.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        query_tokens = self._tokenize(query)
        if not query_tokens or self._avgdl == 0.0:
            return []

        scores: dict[int, float] = {}
        for term in query_tokens:
            if term not in self._inverted_index:
                continue
            idf = self._idf[term]
            for doc_idx in self._inverted_index[term]:
                tf = self._doc_term_freqs[doc_idx][term]
                dl = self._doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                term_score = idf * ((tf * (self.k1 + 1.0)) / denom)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + term_score

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        k = min(top_k, len(ranked))
        return [
            {"id": self._ids[doc_idx], "score": float(score)}
            for doc_idx, score in ranked[:k]
        ]

    def __len__(self) -> int:
        """Return the number of documents currently stored in the index."""
        return len(self._ids)

    def __repr__(self) -> str:
        return f"BM25Index(k1={self.k1}, b={self.b}, size={len(self)})"
