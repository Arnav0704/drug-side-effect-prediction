"""
sim_enzyme.py — Enzyme Similarity (SimEnz).

Computes Overlap coefficient between binary CYP/UGT enzyme vectors.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class EnzymeSimilarity:
    """
    Compute metabolizing enzyme similarity using the Overlap coefficient
    on binary CYP/UGT enzyme vectors.

    Overlap(A, B) = |A ∩ B| / min(|A|, |B|)
    """

    @staticmethod
    def overlap_coefficient(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute Overlap coefficient between two binary vectors.

        Overlap(A, B) = |A ∩ B| / min(|A|, |B|)
        Returns 0.0 if either vector is zero.
        """
        intersection = np.sum(np.logical_and(vec_a, vec_b))
        min_size = min(np.sum(vec_a > 0), np.sum(vec_b > 0))

        if min_size == 0:
            return 0.0
        return float(intersection) / float(min_size)

    def compute_vs_all(
        self,
        novel_vector: np.ndarray,
        training_vectors: np.ndarray,
    ) -> np.ndarray:
        """
        Compute Overlap coefficient of a novel drug's enzyme vector
        against all training drugs.

        Args:
            novel_vector: Binary enzyme vector, shape (n_enzymes,)
            training_vectors: Binary matrix, shape (n_drugs, n_enzymes)

        Returns:
            numpy array of shape (n_drugs,) with Overlap coefficients
        """
        n_drugs = training_vectors.shape[0]
        novel_bool = novel_vector.astype(bool)
        training_bool = training_vectors.astype(bool)
        novel_count = np.sum(novel_bool)

        similarities = np.zeros(n_drugs, dtype=np.float32)

        for i in range(n_drugs):
            intersection = np.sum(novel_bool & training_bool[i])
            min_count = min(novel_count, np.sum(training_bool[i]))
            if min_count > 0:
                similarities[i] = float(intersection) / float(min_count)

        return similarities

    def compute_vs_all_vectorized(
        self,
        novel_vector: np.ndarray,
        training_vectors: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorized Overlap coefficient computation.

        Args:
            novel_vector: Binary enzyme vector, shape (n_enzymes,)
            training_vectors: Binary matrix, shape (n_drugs, n_enzymes)

        Returns:
            numpy array of shape (n_drugs,) with Overlap coefficients
        """
        novel_bool = novel_vector.astype(bool)
        training_bool = training_vectors.astype(bool)

        intersection = np.sum(novel_bool & training_bool, axis=1).astype(np.float32)
        novel_count = np.sum(novel_bool)
        training_counts = np.sum(training_bool, axis=1).astype(np.float32)

        min_counts = np.minimum(novel_count, training_counts)

        similarities = np.where(min_counts > 0, intersection / min_counts, 0.0)
        return similarities.astype(np.float32)
