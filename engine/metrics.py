"""
engine/metrics.py
-----------------
Pure mathematical distance and similarity functions used by all vector indexes
in this project.

Design decisions
~~~~~~~~~~~~~~~~
* Every function accepts 1-D NumPy arrays for the single-pair case.
* Batch variants (accepting a 2-D matrix of candidates) are provided for the
  brute-force search, which must score an entire corpus at once.
* All functions return **higher-is-better** scores so that callers never need
  to know which metric was used.
* Input validation is strict: bad shapes or types raise immediately with a
  clear message rather than silently returning nonsense.

Functions
~~~~~~~~~
cosine_similarity        -- similarity for a single (query, candidate) pair
cosine_similarity_batch  -- similarity between one query and many candidates
euclidean_distance       -- raw distance for a single pair
euclidean_similarity     -- distance converted to higher-is-better score
euclidean_similarity_batch -- batch version of euclidean_similarity
"""

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_vector(v: np.ndarray, name: str = "vector") -> None:
    """
    Raise a clear error if *v* is not a 1-D NumPy array of finite floats.

    Parameters
    ----------
    v : np.ndarray
        The array to validate.
    name : str
        Human-readable name used in error messages (e.g. "query_vector").

    Raises
    ------
    TypeError
        If *v* is not a NumPy ndarray.
    ValueError
        If *v* is not 1-D, or contains NaN / Inf values.
    """
    if not isinstance(v, np.ndarray):
        raise TypeError(
            f"{name} must be a numpy ndarray, got {type(v).__name__}."
        )
    if v.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D, got shape {v.shape}."
        )
    if not np.isfinite(v).all():
        raise ValueError(
            f"{name} contains NaN or Inf values."
        )


def _validate_matrix(m: np.ndarray, name: str = "matrix") -> None:
    """
    Raise a clear error if *m* is not a 2-D NumPy array of finite floats.

    Parameters
    ----------
    m : np.ndarray
        The array to validate.
    name : str
        Human-readable name used in error messages.

    Raises
    ------
    TypeError
        If *m* is not a NumPy ndarray.
    ValueError
        If *m* is not 2-D, or contains NaN / Inf values.
    """
    if not isinstance(m, np.ndarray):
        raise TypeError(
            f"{name} must be a numpy ndarray, got {type(m).__name__}."
        )
    if m.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D, got shape {m.shape}."
        )
    if not np.isfinite(m).all():
        raise ValueError(
            f"{name} contains NaN or Inf values."
        )


def _check_same_dimension(a: np.ndarray, b: np.ndarray) -> None:
    """
    Raise ValueError when two arrays do not share the same last dimension.

    Parameters
    ----------
    a, b : np.ndarray
        Arrays whose last dimensions must match.

    Raises
    ------
    ValueError
        If ``a.shape[-1] != b.shape[-1]``.
    """
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(
            f"Dimension mismatch: a has {a.shape[-1]} dimensions, "
            f"b has {b.shape[-1]} dimensions."
        )


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute the cosine similarity between two vectors.

    Cosine similarity measures the cosine of the angle between two vectors.
    It ignores magnitude and focuses on direction.

    Formula
    -------
    ::

        cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))

    Result range: [-1.0, 1.0]
      *  1.0 — vectors point in exactly the same direction (most similar)
      *  0.0 — vectors are perpendicular (unrelated)
      * -1.0 — vectors point in opposite directions (most dissimilar)

    Zero-vector handling
    --------------------
    If either vector is the zero vector its norm is 0, which would cause
    division by zero.  We return 0.0 in that case (no similarity can be
    defined).

    Parameters
    ----------
    a : np.ndarray
        1-D array of shape (D,).
    b : np.ndarray
        1-D array of shape (D,).

    Returns
    -------
    float
        Cosine similarity in [-1.0, 1.0].

    Raises
    ------
    TypeError
        If either argument is not a NumPy ndarray.
    ValueError
        If either argument is not 1-D, dimensions differ, or values are
        non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([1.0, 0.0])
    >>> b = np.array([1.0, 0.0])
    >>> cosine_similarity(a, b)
    1.0
    >>> cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    0.0
    """
    _validate_vector(a, "a")
    _validate_vector(b, "b")
    _check_same_dimension(a, b)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    # Guard against zero vectors — similarity is undefined; return 0.
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # np.clip ensures floating-point rounding cannot push us outside [-1, 1].
    return float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0))


def cosine_similarity_batch(
    query: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """
    Compute cosine similarity between one query vector and many candidates.

    This is the vectorised version used by BruteForceIndex to score all
    indexed vectors in a single NumPy operation (much faster than a Python
    loop).

    Parameters
    ----------
    query : np.ndarray
        1-D array of shape (D,).
    matrix : np.ndarray
        2-D array of shape (N, D).  Each row is one candidate vector.

    Returns
    -------
    np.ndarray
        1-D array of shape (N,) containing cosine similarity scores,
        one per candidate row.  Higher = more similar.

    Raises
    ------
    TypeError
        If either argument is not a NumPy ndarray.
    ValueError
        If shapes are wrong, dimensions differ, or values are non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> query = np.array([1.0, 0.0])
    >>> matrix = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    >>> cosine_similarity_batch(query, matrix)
    array([ 1.,  0., -1.])
    """
    _validate_vector(query, "query")
    _validate_matrix(matrix, "matrix")
    _check_same_dimension(query, matrix)

    # Norm of each row in the matrix — shape (N,)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query)

    # Avoid division by zero: set zero-norm rows to 1 temporarily so we can
    # divide safely, then zero out the result for those rows.
    zero_rows = matrix_norms == 0.0
    matrix_norms_safe = np.where(zero_rows, 1.0, matrix_norms)

    if query_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float64)

    # matrix @ query gives dot product of each row with query — shape (N,)
    dot_products = matrix @ query
    scores = dot_products / (matrix_norms_safe * query_norm)
    scores[zero_rows] = 0.0

    return np.clip(scores, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Euclidean distance and similarity
# ---------------------------------------------------------------------------

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute the Euclidean (straight-line) distance between two vectors.

    Formula
    -------
    ::

        euclidean_distance(a, b) = sqrt(sum((a_i - b_i)^2))

    Result range: [0.0, ∞)
      * 0.0 — identical vectors
      * Larger values — further apart

    Note: this returns a **distance** (lower = more similar), not a
    similarity score.  Use :func:`euclidean_similarity` for a
    higher-is-better score.

    Parameters
    ----------
    a : np.ndarray
        1-D array of shape (D,).
    b : np.ndarray
        1-D array of shape (D,).

    Returns
    -------
    float
        Non-negative Euclidean distance.

    Raises
    ------
    TypeError
        If either argument is not a NumPy ndarray.
    ValueError
        If either argument is not 1-D, dimensions differ, or values are
        non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> euclidean_distance(np.array([0.0, 0.0]), np.array([3.0, 4.0]))
    5.0
    >>> euclidean_distance(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    0.0
    """
    _validate_vector(a, "a")
    _validate_vector(b, "b")
    _check_same_dimension(a, b)

    return float(np.linalg.norm(a - b))


def euclidean_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Convert Euclidean distance to a higher-is-better similarity score.

    Formula
    -------
    ::

        similarity = 1 / (1 + euclidean_distance(a, b))

    Result range: (0.0, 1.0]
      * 1.0 — identical vectors (distance = 0)
      * approaches 0.0 as distance approaches infinity

    This mapping is strictly monotone: smaller distance always gives a
    higher score, so ranking order is preserved.

    Parameters
    ----------
    a : np.ndarray
        1-D array of shape (D,).
    b : np.ndarray
        1-D array of shape (D,).

    Returns
    -------
    float
        Similarity score in (0.0, 1.0].

    Examples
    --------
    >>> import numpy as np
    >>> euclidean_similarity(np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    1.0
    >>> euclidean_similarity(np.array([0.0, 0.0]), np.array([3.0, 4.0]))
    0.16666666666666666
    """
    return 1.0 / (1.0 + euclidean_distance(a, b))


def euclidean_similarity_batch(
    query: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """
    Compute Euclidean similarity between one query and many candidate vectors.

    Vectorised version for use in BruteForceIndex: computes all distances in
    one NumPy broadcast operation, then converts to similarity scores.

    Parameters
    ----------
    query : np.ndarray
        1-D array of shape (D,).
    matrix : np.ndarray
        2-D array of shape (N, D).

    Returns
    -------
    np.ndarray
        1-D array of shape (N,) with similarity scores in (0.0, 1.0].
        Higher = more similar.

    Raises
    ------
    TypeError
        If either argument is not a NumPy ndarray.
    ValueError
        If shapes are wrong, dimensions differ, or values are non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> query = np.array([0.0, 0.0])
    >>> matrix = np.array([[0.0, 0.0], [3.0, 4.0]])
    >>> euclidean_similarity_batch(query, matrix)
    array([1.        , 0.16666667])
    """
    _validate_vector(query, "query")
    _validate_matrix(matrix, "matrix")
    _check_same_dimension(query, matrix)

    # Broadcasting: (N, D) - (D,) subtracts query from every row → shape (N, D)
    diff = matrix - query                        # shape (N, D)
    distances = np.linalg.norm(diff, axis=1)     # shape (N,)
    return 1.0 / (1.0 + distances)
