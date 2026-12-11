"""
tests/test_metrics.py
---------------------
Unit tests for engine/metrics.py.

Run with:
    pytest tests/test_metrics.py -v

Each test function covers one behaviour: the happy path, an edge case, or an
error condition.  The test names are written to be self-documenting.
"""

import numpy as np
import pytest

from engine.metrics import (
    cosine_similarity,
    cosine_similarity_batch,
    euclidean_distance,
    euclidean_similarity,
    euclidean_similarity_batch,
)


# ===========================================================================
# Helpers used across multiple tests
# ===========================================================================

def arr(*values: float) -> np.ndarray:
    """Shorthand: arr(1, 0) → np.array([1., 0.])"""
    return np.array(values, dtype=np.float64)


def mat(*rows) -> np.ndarray:
    """Shorthand: mat([1,0],[0,1]) → 2-D ndarray."""
    return np.array(rows, dtype=np.float64)


# ===========================================================================
# cosine_similarity — single pair
# ===========================================================================

class TestCosineSimilarity:
    """Tests for cosine_similarity(a, b)."""

    def test_identical_vectors_return_1(self):
        """Two identical vectors have cosine similarity 1."""
        a = arr(1.0, 2.0, 3.0)
        assert cosine_similarity(a, a) == pytest.approx(1.0)

    def test_opposite_vectors_return_minus_1(self):
        """Vectors pointing in opposite directions have similarity -1."""
        a = arr(1.0, 0.0)
        b = arr(-1.0, 0.0)
        assert cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_perpendicular_vectors_return_0(self):
        """Perpendicular vectors have cosine similarity 0."""
        a = arr(1.0, 0.0)
        b = arr(0.0, 1.0)
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_magnitude_does_not_affect_similarity(self):
        """Scaling a vector by a positive constant should not change similarity."""
        a = arr(1.0, 2.0, 3.0)
        b = arr(2.0, 4.0, 6.0)   # b = 2 * a
        assert cosine_similarity(a, b) == pytest.approx(1.0)

    def test_known_angle_45_degrees(self):
        """Vectors at 45 degrees have cosine similarity ~0.707."""
        a = arr(1.0, 0.0)
        b = arr(1.0, 1.0)
        expected = 1.0 / np.sqrt(2.0)
        assert cosine_similarity(a, b) == pytest.approx(expected, abs=1e-6)

    def test_result_is_clamped_to_minus_1_plus_1(self):
        """Floating-point rounding must not push score outside [-1, 1]."""
        # Identical unit vector — could be 1.0000000000000002 without clip.
        a = arr(1.0, 0.0, 0.0)
        result = cosine_similarity(a, a)
        assert -1.0 <= result <= 1.0

    def test_zero_vector_a_returns_0(self):
        """Zero vector on the left returns 0 (undefined similarity)."""
        zero = arr(0.0, 0.0)
        b = arr(1.0, 2.0)
        assert cosine_similarity(zero, b) == pytest.approx(0.0)

    def test_zero_vector_b_returns_0(self):
        """Zero vector on the right returns 0 (undefined similarity)."""
        a = arr(1.0, 2.0)
        zero = arr(0.0, 0.0)
        assert cosine_similarity(a, zero) == pytest.approx(0.0)

    def test_high_dimension_vectors(self):
        """Works correctly for high-dimensional vectors (e.g. 384-D)."""
        rng = np.random.default_rng(42)
        a = rng.standard_normal(384)
        result = cosine_similarity(a, a)
        assert result == pytest.approx(1.0, abs=1e-6)

    # --- Error / type validation ---

    def test_raises_type_error_for_list_input(self):
        """Plain Python lists should raise TypeError."""
        with pytest.raises(TypeError, match="numpy ndarray"):
            cosine_similarity([1.0, 0.0], arr(1.0, 0.0))

    def test_raises_type_error_for_scalar(self):
        """A scalar float should raise TypeError."""
        with pytest.raises(TypeError):
            cosine_similarity(1.0, arr(1.0, 0.0))

    def test_raises_value_error_for_2d_input(self):
        """A 2-D array should raise ValueError (must be 1-D)."""
        a = np.array([[1.0, 0.0]])   # shape (1, 2)
        b = arr(1.0, 0.0)
        with pytest.raises(ValueError, match="1-D"):
            cosine_similarity(a, b)

    def test_raises_value_error_for_dimension_mismatch(self):
        """Vectors of different length should raise ValueError."""
        a = arr(1.0, 0.0)
        b = arr(1.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            cosine_similarity(a, b)

    def test_raises_value_error_for_nan(self):
        """Vectors containing NaN should raise ValueError."""
        a = arr(float("nan"), 1.0)
        b = arr(1.0, 0.0)
        with pytest.raises(ValueError, match="NaN"):
            cosine_similarity(a, b)

    def test_raises_value_error_for_inf(self):
        """Vectors containing Inf should raise ValueError."""
        a = arr(float("inf"), 1.0)
        b = arr(1.0, 0.0)
        with pytest.raises(ValueError, match="Inf"):
            cosine_similarity(a, b)


# ===========================================================================
# cosine_similarity_batch — one query vs. many candidates
# ===========================================================================

class TestCosineSimilarityBatch:
    """Tests for cosine_similarity_batch(query, matrix)."""

    def test_basic_three_vectors(self):
        """Batch result matches individually computed scores."""
        query = arr(1.0, 0.0)
        matrix = mat([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0])
        expected = np.array([1.0, 0.0, -1.0])
        result = cosine_similarity_batch(query, matrix)
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_batch_matches_single_calls(self):
        """Every score in the batch equals the single-pair function output."""
        rng = np.random.default_rng(7)
        query = rng.standard_normal(8)
        matrix = rng.standard_normal((20, 8))
        batch = cosine_similarity_batch(query, matrix)
        for i in range(matrix.shape[0]):
            single = cosine_similarity(query, matrix[i])
            assert batch[i] == pytest.approx(single, abs=1e-9)

    def test_zero_query_returns_all_zeros(self):
        """Zero query vector → all scores are 0."""
        query = np.zeros(4)
        matrix = rng_matrix(5, 4)
        result = cosine_similarity_batch(query, matrix)
        np.testing.assert_array_equal(result, np.zeros(5))

    def test_zero_row_in_matrix_returns_zero(self):
        """A zero candidate row should produce a score of 0."""
        query = arr(1.0, 0.0)
        matrix = mat([1.0, 0.0], [0.0, 0.0], [0.0, 1.0])
        result = cosine_similarity_batch(query, matrix)
        assert result[1] == pytest.approx(0.0)

    def test_output_shape(self):
        """Output shape must be (N,) where N = number of rows in matrix."""
        query = np.ones(16)
        matrix = rng_matrix(50, 16)
        result = cosine_similarity_batch(query, matrix)
        assert result.shape == (50,)

    def test_scores_clamped_to_valid_range(self):
        """All scores must be in [-1, 1]."""
        query = rng_matrix(1, 32)[0]
        matrix = rng_matrix(100, 32)
        result = cosine_similarity_batch(query, matrix)
        assert (result >= -1.0).all() and (result <= 1.0).all()

    def test_raises_on_dimension_mismatch(self):
        """query D=3 vs matrix D=4 should raise ValueError."""
        query = arr(1.0, 0.0, 0.0)
        matrix = rng_matrix(5, 4)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            cosine_similarity_batch(query, matrix)

    def test_raises_on_1d_matrix(self):
        """Passing a 1-D array as matrix should raise ValueError."""
        query = arr(1.0, 0.0)
        with pytest.raises(ValueError, match="2-D"):
            cosine_similarity_batch(query, arr(1.0, 0.0))


# ===========================================================================
# euclidean_distance
# ===========================================================================

class TestEuclideanDistance:
    """Tests for euclidean_distance(a, b)."""

    def test_3_4_5_right_triangle(self):
        """Classic 3-4-5 right triangle: distance from origin to (3,4) is 5."""
        origin = arr(0.0, 0.0)
        point = arr(3.0, 4.0)
        assert euclidean_distance(origin, point) == pytest.approx(5.0)

    def test_identical_vectors_return_0(self):
        """Distance from a point to itself is 0."""
        a = arr(1.0, 2.0, 3.0)
        assert euclidean_distance(a, a) == pytest.approx(0.0)

    def test_symmetry(self):
        """distance(a, b) == distance(b, a)."""
        a = arr(1.0, 5.0)
        b = arr(4.0, 1.0)
        assert euclidean_distance(a, b) == pytest.approx(euclidean_distance(b, a))

    def test_1d_distance(self):
        """1-D vectors: distance is just the absolute difference."""
        a = arr(3.0)
        b = arr(7.0)
        assert euclidean_distance(a, b) == pytest.approx(4.0)

    def test_result_is_non_negative(self):
        """Distance is always >= 0."""
        rng = np.random.default_rng(99)
        a = rng.standard_normal(10)
        b = rng.standard_normal(10)
        assert euclidean_distance(a, b) >= 0.0

    def test_triangle_inequality(self):
        """d(a, c) <= d(a, b) + d(b, c) must always hold."""
        rng = np.random.default_rng(13)
        a, b, c = rng.standard_normal(3 * 5).reshape(3, 5)
        assert (euclidean_distance(a, c)
                <= euclidean_distance(a, b) + euclidean_distance(b, c) + 1e-9)

    def test_raises_type_error_for_list(self):
        with pytest.raises(TypeError, match="numpy ndarray"):
            euclidean_distance([1.0, 2.0], arr(1.0, 2.0))

    def test_raises_value_error_for_dimension_mismatch(self):
        with pytest.raises(ValueError, match="Dimension mismatch"):
            euclidean_distance(arr(1.0, 2.0), arr(1.0, 2.0, 3.0))

    def test_raises_value_error_for_2d_input(self):
        with pytest.raises(ValueError, match="1-D"):
            euclidean_distance(np.ones((2, 2)), arr(1.0, 0.0))


# ===========================================================================
# euclidean_similarity — higher-is-better wrapper
# ===========================================================================

class TestEuclideanSimilarity:
    """Tests for euclidean_similarity(a, b)."""

    def test_identical_vectors_return_1(self):
        """Identical vectors have similarity 1.0."""
        a = arr(1.0, 2.0, 3.0)
        assert euclidean_similarity(a, a) == pytest.approx(1.0)

    def test_farther_apart_gives_lower_score(self):
        """The farther the vectors, the lower the similarity score."""
        origin = arr(0.0, 0.0)
        close = arr(1.0, 0.0)
        far = arr(10.0, 0.0)
        assert euclidean_similarity(origin, close) > euclidean_similarity(origin, far)

    def test_score_always_positive(self):
        """Similarity is always > 0 (never zero or negative)."""
        a = arr(0.0, 0.0)
        b = arr(1000.0, 1000.0)
        assert euclidean_similarity(a, b) > 0.0

    def test_score_never_exceeds_1(self):
        """Score must be <= 1.0."""
        a = arr(1.0, 2.0)
        assert euclidean_similarity(a, a) <= 1.0

    def test_known_value(self):
        """[0,0] to [3,4]: distance=5, similarity=1/6 ≈ 0.1667."""
        a = arr(0.0, 0.0)
        b = arr(3.0, 4.0)
        assert euclidean_similarity(a, b) == pytest.approx(1.0 / 6.0, abs=1e-6)

    def test_ranking_preserved(self):
        """Ordering by similarity must match ordering by ascending distance."""
        origin = arr(0.0, 0.0)
        candidates = [arr(1.0, 0.0), arr(2.0, 0.0), arr(3.0, 0.0)]
        sims = [euclidean_similarity(origin, c) for c in candidates]
        # scores should be strictly decreasing (closest = highest score)
        assert sims[0] > sims[1] > sims[2]


# ===========================================================================
# euclidean_similarity_batch
# ===========================================================================

class TestEuclideanSimilarityBatch:
    """Tests for euclidean_similarity_batch(query, matrix)."""

    def test_basic_two_vectors(self):
        """Origin to itself → 1.0; origin to [3,4] → 1/6."""
        query = arr(0.0, 0.0)
        matrix = mat([0.0, 0.0], [3.0, 4.0])
        result = euclidean_similarity_batch(query, matrix)
        expected = np.array([1.0, 1.0 / 6.0])
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_batch_matches_single_calls(self):
        """Every score in the batch equals the single-pair function output."""
        rng = np.random.default_rng(42)
        query = rng.standard_normal(6)
        matrix = rng.standard_normal((15, 6))
        batch = euclidean_similarity_batch(query, matrix)
        for i in range(matrix.shape[0]):
            single = euclidean_similarity(query, matrix[i])
            assert batch[i] == pytest.approx(single, abs=1e-9)

    def test_output_shape(self):
        """Output shape must be (N,)."""
        query = np.ones(8)
        matrix = rng_matrix(30, 8)
        result = euclidean_similarity_batch(query, matrix)
        assert result.shape == (30,)

    def test_all_scores_positive(self):
        """All similarity scores must be > 0."""
        query = np.zeros(4)
        matrix = rng_matrix(20, 4)
        result = euclidean_similarity_batch(query, matrix)
        assert (result > 0).all()

    def test_all_scores_at_most_1(self):
        """All similarity scores must be <= 1."""
        query = np.zeros(4)
        matrix = rng_matrix(20, 4)
        matrix[0] = query          # make one row identical to query
        result = euclidean_similarity_batch(query, matrix)
        assert (result <= 1.0).all()
        assert result[0] == pytest.approx(1.0)

    def test_raises_on_dimension_mismatch(self):
        query = arr(1.0, 0.0)
        matrix = rng_matrix(5, 3)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            euclidean_similarity_batch(query, matrix)

    def test_raises_on_non_2d_matrix(self):
        query = arr(1.0, 0.0)
        with pytest.raises(ValueError, match="2-D"):
            euclidean_similarity_batch(query, arr(1.0, 0.0))


# ===========================================================================
# Shared utility (used inside this test module only)
# ===========================================================================

def rng_matrix(n: int, d: int, seed: int = 0) -> np.ndarray:
    """Return a reproducible random (N, D) matrix of float64."""
    return np.random.default_rng(seed).standard_normal((n, d))
