from abc import ABC, abstractmethod


class VectorIndex(ABC):
    """Shared interface for every vector index."""

    @abstractmethod
    def add(self, ids, vectors):
        """ids: list of str. vectors: 2D float32 array, one row per id."""

    @abstractmethod
    def search(self, query_vector, top_k=10):
        """Return [{"id": str, "score": float}], best first.
        Higher score always means better."""

    @abstractmethod
    def __len__(self):
        """Number of vectors stored."""