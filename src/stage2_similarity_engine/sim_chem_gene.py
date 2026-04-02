"""
sim_chem_gene.py — Chemical-Gene Interaction Similarity (SimCGI).

Computes Jaccard index between binary gene interaction vectors.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class ChemGeneSimilarity:
    """
    Compute chemical-gene interaction similarity using Jaccard index
    on binary gene interaction vectors from CTD.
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
        Compute Jaccard similarity of a novel drug's gene-interaction vector
        against all training drugs.

        Args:
            novel_vector: Binary gene vector, shape (n_genes,)
            training_vectors: Binary matrix, shape (n_drugs, n_genes)

        Returns:
            numpy array of shape (n_drugs,) with Jaccard similarities
        """
        novel_bool = novel_vector.astype(bool)
        training_bool = training_vectors.astype(bool)

        intersection = np.sum(novel_bool & training_bool, axis=1)
        union = np.sum(novel_bool | training_bool, axis=1)

        similarities = np.where(union > 0, intersection / union, 0.0)
        return similarities.astype(np.float32)
