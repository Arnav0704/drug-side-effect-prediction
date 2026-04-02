"""
sim_pathway.py — Pathway Similarity (SimPath).

Computes Cosine similarity between pathway enrichment score vectors.
"""

import numpy as np
import logging
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class PathwaySimilarity:
    """
    Compute pathway similarity using Cosine similarity
    on pathway enrichment score vectors (-log10 FDR).
    """

    @staticmethod
    def cosine(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.

        cos(A, B) = (A · B) / (||A|| × ||B||)
        Returns 0.0 if either vector is zero.
        """
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def compute_vs_all(
        self,
        novel_vector: np.ndarray,
        training_vectors: np.ndarray,
    ) -> np.ndarray:
        """
        Compute cosine similarity of a novel drug's pathway vector
        against all training drugs.

        Args:
            novel_vector: Pathway score vector, shape (n_pathways,)
            training_vectors: Score matrix, shape (n_drugs, n_pathways)

        Returns:
            numpy array of shape (n_drugs,) with cosine similarities
        """
        if np.linalg.norm(novel_vector) == 0:
            return np.zeros(training_vectors.shape[0], dtype=np.float32)

        # Use sklearn for vectorized computation
        novel_2d = novel_vector.reshape(1, -1)
        similarities = cosine_similarity(novel_2d, training_vectors).flatten()

        # Clamp to [0, 1] (cosine can be slightly negative due to float precision)
        similarities = np.clip(similarities, 0.0, 1.0)

        return similarities.astype(np.float32)
