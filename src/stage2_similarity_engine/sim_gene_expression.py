"""
sim_gene_expression.py — Gene Expression Similarity (SimGE).

Computes Cosine similarity between ChemBERTa molecular embedding vectors.
"""

import numpy as np
import logging
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class GeneExpressionSimilarity:
    """
    Compute gene expression proxy similarity using Cosine similarity
    on ChemBERTa molecular embeddings.
    """

    @staticmethod
    def cosine(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two embedding vectors.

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
        Compute cosine similarity of a novel drug's embedding
        against all training drugs.

        Args:
            novel_vector: Embedding vector, shape (embedding_dim,) e.g. (768,)
            training_vectors: Embedding matrix, shape (n_drugs, embedding_dim)

        Returns:
            numpy array of shape (n_drugs,) with cosine similarities
        """
        if np.linalg.norm(novel_vector) == 0:
            return np.zeros(training_vectors.shape[0], dtype=np.float32)

        novel_2d = novel_vector.reshape(1, -1)
        similarities = cosine_similarity(novel_2d, training_vectors).flatten()

        # Clamp to [0, 1]
        similarities = np.clip(similarities, 0.0, 1.0)

        return similarities.astype(np.float32)
