"""
sim_target_protein.py — Target Protein Similarity (SimTP).

Computes Jaccard index between binary target vectors.
"""

import numpy as np
import logging
from typing import List

logger = logging.getLogger(__name__)


class TargetProteinSimilarity:
    """
    Compute target protein similarity using Jaccard index
    on binary target binding vectors.
    """

    @staticmethod
    def jaccard(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute Jaccard index between two binary vectors.

        J(A, B) = |A ∩ B| / |A ∪ B|
        Returns 0.0 if both vectors are zero.
        """
        intersection = np.sum(np.logical_and(vec_a, vec_b))
        union = np.sum(np.logical_or(vec_a, vec_b))

        if union == 0:
            return 0.0
        return float(intersection) / float(union)

    def compute_vs_all(
        self,
        novel_vector: np.ndarray,
        training_vectors: np.ndarray,
    ) -> np.ndarray:
        """
        Compute Jaccard similarity of a novel drug's target vector
        against all training drugs.

        Args:
            novel_vector: Binary target vector, shape (n_targets,)
            training_vectors: Binary matrix, shape (n_drugs, n_targets)

        Returns:
            numpy array of shape (n_drugs,) with Jaccard values
        """
        n_drugs = training_vectors.shape[0]
        similarities = np.zeros(n_drugs, dtype=np.float32)

        for i in range(n_drugs):
            similarities[i] = self.jaccard(novel_vector, training_vectors[i])

        return similarities

    def compute_vs_all_vectorized(
        self,
        novel_vector: np.ndarray,
        training_vectors: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorized Jaccard computation for speed.

        Args:
            novel_vector: Binary target vector, shape (n_targets,)
            training_vectors: Binary matrix, shape (n_drugs, n_targets)

        Returns:
            numpy array of shape (n_drugs,) with Jaccard similarities
        """
        novel_bool = novel_vector.astype(bool)
        training_bool = training_vectors.astype(bool)

        intersection = np.sum(novel_bool & training_bool, axis=1)
        union = np.sum(novel_bool | training_bool, axis=1)

        # Avoid division by zero
        similarities = np.where(union > 0, intersection / union, 0.0)
        return similarities.astype(np.float32)
