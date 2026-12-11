"""
benchmark/datasets.py
---------------------
Dataset loaders for standard ANN benchmarks (SIFT ``.fvecs``/``.ivecs``,
GloVe ``.txt``) and a deterministic synthetic benchmark generator with exact
ground truth.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.brute_force import BruteForceIndex


@dataclass(frozen=True)
class BenchmarkDataset:
    """
    Container for a vector search benchmark dataset.

    Attributes
    ----------
    name : str
        Dataset identifier (e.g., ``"synthetic"``, ``"sift1m"``, ``"glove"``).
    base_vectors : np.ndarray
        2-D ``np.float32`` array of shape ``(N, D)``.
    base_ids : list[str]
        Ordered string IDs of length ``N``.
    query_vectors : np.ndarray
        2-D ``np.float32`` array of shape ``(Q, D)``.
    ground_truth : list[list[str]]
        Exact top-k ground-truth IDs per query (length ``Q``).
    metric : str
        ``"cosine"`` or ``"euclidean"``.
    """

    name: str
    base_vectors: np.ndarray
    base_ids: list[str]
    query_vectors: np.ndarray
    ground_truth: list[list[str]]
    metric: str


def compute_exact_ground_truth(
    base_ids: list[str],
    base_vectors: np.ndarray,
    query_vectors: np.ndarray,
    top_k: int = 10,
    metric: str = "cosine",
) -> list[list[str]]:
    """Compute exact top-k neighbor IDs for each query using BruteForceIndex."""
    bf = BruteForceIndex(metric=metric)
    bf.add(base_ids, base_vectors)
    gt: list[list[str]] = []
    for query in query_vectors:
        results = bf.search(query, top_k=top_k)
        gt.append([item["id"] for item in results])
    return gt


def generate_synthetic_dataset(
    n_base: int = 1000,
    n_queries: int = 50,
    dim: int = 64,
    top_k: int = 10,
    metric: str = "cosine",
    seed: int = 42,
) -> BenchmarkDataset:
    """
    Generate a deterministic synthetic clustered/isotropic dataset with exact
    ground truth so benchmarks run out of the box without external downloads.
    """
    rng = np.random.default_rng(seed)
    base_vectors = rng.standard_normal((n_base, dim)).astype(np.float32)
    query_vectors = rng.standard_normal((n_queries, dim)).astype(np.float32)

    if metric == "cosine":
        base_norms = np.linalg.norm(base_vectors, axis=1, keepdims=True)
        query_norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
        base_vectors = (base_vectors / np.maximum(base_norms, 1e-12)).astype(np.float32)
        query_vectors = (query_vectors / np.maximum(query_norms, 1e-12)).astype(np.float32)

    base_ids = [f"vec_{i}" for i in range(n_base)]
    ground_truth = compute_exact_ground_truth(
        base_ids=base_ids,
        base_vectors=base_vectors,
        query_vectors=query_vectors,
        top_k=top_k,
        metric=metric,
    )
    return BenchmarkDataset(
        name=f"synthetic_{n_base}x{dim}",
        base_vectors=np.ascontiguousarray(base_vectors, dtype=np.float32),
        base_ids=base_ids,
        query_vectors=np.ascontiguousarray(query_vectors, dtype=np.float32),
        ground_truth=ground_truth,
        metric=metric,
    )


def read_fvecs(path: str | Path, max_rows: int | None = None) -> np.ndarray:
    """Read binary ``.fvecs`` file into a 2-D ``np.float32`` array."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"fvecs file not found: {file_path}")
    raw = np.fromfile(file_path, dtype=np.int32)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    dim = int(raw[0])
    vecs = raw.reshape(-1, dim + 1)[:, 1:].view(np.float32)
    if max_rows is not None:
        vecs = vecs[:max_rows]
    return np.ascontiguousarray(vecs, dtype=np.float32)


def read_ivecs(path: str | Path, max_rows: int | None = None) -> np.ndarray:
    """Read binary ``.ivecs`` ground-truth file into a 2-D ``np.int32`` array."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"ivecs file not found: {file_path}")
    raw = np.fromfile(file_path, dtype=np.int32)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.int32)
    dim = int(raw[0])
    vecs = raw.reshape(-1, dim + 1)[:, 1:]
    if max_rows is not None:
        vecs = vecs[:max_rows]
    return np.ascontiguousarray(vecs, dtype=np.int32)


def load_sift_dataset(
    sift_dir: str | Path = "datasets/sift",
    top_k: int = 10,
    max_base: int | None = None,
    max_queries: int | None = None,
) -> BenchmarkDataset:
    """
    Load SIFT dataset (``sift_base.fvecs``, ``sift_query.fvecs``, optional
    ``sift_groundtruth.ivecs``) from ``sift_dir``.
    """
    root = Path(sift_dir)
    base_file = root / "sift_base.fvecs"
    query_file = root / "sift_query.fvecs"
    gt_file = root / "sift_groundtruth.ivecs"

    if not base_file.exists() or not query_file.exists():
        raise FileNotFoundError(
            f"SIFT files not found in {root}. Expected sift_base.fvecs and sift_query.fvecs."
        )

    base_vectors = read_fvecs(base_file, max_rows=max_base)
    query_vectors = read_fvecs(query_file, max_rows=max_queries)
    base_ids = [f"sift_{i}" for i in range(base_vectors.shape[0])]

    if gt_file.exists() and max_base is None:
        gt_indices = read_ivecs(gt_file, max_rows=query_vectors.shape[0])
        ground_truth = [
            [base_ids[int(idx)] for idx in row[:top_k]] for row in gt_indices
        ]
    else:
        ground_truth = compute_exact_ground_truth(
            base_ids=base_ids,
            base_vectors=base_vectors,
            query_vectors=query_vectors,
            top_k=top_k,
            metric="euclidean",
        )

    return BenchmarkDataset(
        name="sift",
        base_vectors=base_vectors,
        base_ids=base_ids,
        query_vectors=query_vectors,
        ground_truth=ground_truth,
        metric="euclidean",
    )


def load_glove_dataset(
    glove_file: str | Path,
    n_queries: int = 100,
    top_k: int = 10,
    max_vectors: int | None = 10000,
    seed: int = 42,
) -> BenchmarkDataset:
    """
    Load GloVe word vectors from a ``.txt`` file, splitting out ``n_queries``
    queries and computing exact cosine ground truth.
    """
    path = Path(glove_file)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {path}")

    words: list[str] = []
    vecs: list[np.ndarray] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) < 3:
                continue
            words.append(parts[0])
            vecs.append(np.asarray(parts[1:], dtype=np.float32))
            if max_vectors is not None and len(vecs) >= max_vectors + n_queries:
                break

    if len(vecs) <= n_queries:
        raise ValueError("Not enough GloVe vectors to split base and queries.")

    matrix = np.vstack(vecs).astype(np.float32)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(matrix.shape[0])

    query_idx = perm[:n_queries]
    base_idx = perm[n_queries:]

    base_vectors = np.ascontiguousarray(matrix[base_idx], dtype=np.float32)
    query_vectors = np.ascontiguousarray(matrix[query_idx], dtype=np.float32)
    base_ids = [words[int(i)] for i in base_idx]

    ground_truth = compute_exact_ground_truth(
        base_ids=base_ids,
        base_vectors=base_vectors,
        query_vectors=query_vectors,
        top_k=top_k,
        metric="cosine",
    )

    return BenchmarkDataset(
        name="glove",
        base_vectors=base_vectors,
        base_ids=base_ids,
        query_vectors=query_vectors,
        ground_truth=ground_truth,
        metric="cosine",
    )
