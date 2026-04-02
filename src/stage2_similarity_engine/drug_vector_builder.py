"""
drug_vector_builder.py — Build the 6-dimensional Drug Representation Vector.

Orchestrates all 6 similarity modules to produce:
    V_drug = [SimCS ‖ SimTP ‖ SimEnz ‖ SimPath ‖ SimCGI ‖ SimGE]

Each dimension is the FULL similarity vector (one value per training drug).
Final vector length = 6 × N_training_drugs.
"""

import numpy as np
import logging
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import METABOLIZING_ENZYMES, TARGET_TRANSFER_TOP_K

from src.stage1_knowledge_base.h_build_knowledge_base import KnowledgeBase
from src.stage2_similarity_engine.sim_chemical_structure import ChemicalStructureSimilarity
from src.stage2_similarity_engine.sim_target_protein import TargetProteinSimilarity
from src.stage2_similarity_engine.sim_enzyme import EnzymeSimilarity
from src.stage2_similarity_engine.sim_pathway import PathwaySimilarity
from src.stage2_similarity_engine.sim_chem_gene import ChemGeneSimilarity
from src.stage2_similarity_engine.sim_gene_expression import GeneExpressionSimilarity

logger = logging.getLogger(__name__)


@dataclass
class DrugVector:
    """
    The 6-dimensional drug representation vector.

    Each similarity is a full vector (one value per training drug).
    """
    pubchem_cid: Optional[int] = None
    smiles: str = ""

    sim_cs: np.ndarray = field(default_factory=lambda: np.array([]))   # Chemical Structure
    sim_tp: np.ndarray = field(default_factory=lambda: np.array([]))   # Target Protein
    sim_enz: np.ndarray = field(default_factory=lambda: np.array([]))  # Enzyme
    sim_path: np.ndarray = field(default_factory=lambda: np.array([])) # Pathway
    sim_cgi: np.ndarray = field(default_factory=lambda: np.array([]))  # Chem-Gene
    sim_ge: np.ndarray = field(default_factory=lambda: np.array([]))   # Gene Expression

    training_cids: list = field(default_factory=list)

    @property
    def concatenated(self) -> np.ndarray:
        """
        Get the full concatenated vector:
        V_drug = [SimCS ‖ SimTP ‖ SimEnz ‖ SimPath ‖ SimCGI ‖ SimGE]
        """
        vectors = [self.sim_cs, self.sim_tp, self.sim_enz,
                   self.sim_path, self.sim_cgi, self.sim_ge]
        return np.concatenate(vectors)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.concatenated.shape

    def summary(self) -> str:
        """Human-readable summary of the drug vector."""
        n = len(self.training_cids)
        lines = [
            f"DrugVector for {self.smiles[:50]}{'...' if len(self.smiles) > 50 else ''}",
            f"  CID:            {self.pubchem_cid}",
            f"  Training drugs:  {n}",
            f"  SimCS shape:     {self.sim_cs.shape}  (mean={self.sim_cs.mean():.4f})",
            f"  SimTP shape:     {self.sim_tp.shape}  (mean={self.sim_tp.mean():.4f})",
            f"  SimEnz shape:    {self.sim_enz.shape}  (mean={self.sim_enz.mean():.4f})",
            f"  SimPath shape:   {self.sim_path.shape}  (mean={self.sim_path.mean():.4f})",
            f"  SimCGI shape:    {self.sim_cgi.shape}  (mean={self.sim_cgi.mean():.4f})",
            f"  SimGE shape:     {self.sim_ge.shape}  (mean={self.sim_ge.mean():.4f})",
            f"  Concatenated:    {self.concatenated.shape} (6 × {n} = {6 * n})",
        ]
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        """Serialize to a dict for JSON export."""
        return {
            "pubchem_cid": self.pubchem_cid,
            "smiles": self.smiles,
            "training_cids": self.training_cids,
            "sim_cs": self.sim_cs.tolist(),
            "sim_tp": self.sim_tp.tolist(),
            "sim_enz": self.sim_enz.tolist(),
            "sim_path": self.sim_path.tolist(),
            "sim_cgi": self.sim_cgi.tolist(),
            "sim_ge": self.sim_ge.tolist(),
            "concatenated_length": len(self.concatenated),
        }


class DrugVectorBuilder:
    """
    Build the 6-vector drug representation for novel drugs.

    Uses the KnowledgeBase for training set features and
    all 6 similarity modules.
    """

    def __init__(self, kb: KnowledgeBase, override_training_cids: list = None):
        self.kb = kb
        self.training_cids = override_training_cids if override_training_cids else kb.drug_cids

        # Initialize similarity computers
        self.sim_cs = ChemicalStructureSimilarity()
        self.sim_tp = TargetProteinSimilarity()
        self.sim_enz = EnzymeSimilarity()
        self.sim_path = PathwaySimilarity()
        self.sim_cgi = ChemGeneSimilarity()
        self.sim_ge = GeneExpressionSimilarity()

        # Pre-compute training set features
        self._precompute_training_features()

    def _precompute_training_features(self):
        """Pre-compute all training set feature matrices for fast similarity."""
        logger.info("Pre-computing training set features...")
        n = len(self.training_cids)

        # 1. Chemical structure fingerprints
        self._training_smiles = []
        for cid in self.training_cids:
            smi = self.kb.get_smiles(cid)
            self._training_smiles.append(smi if smi else "")
        self._training_fps = self.sim_cs.precompute_training_fps(self._training_smiles)

        # 2. Target vectors
        n_targets = len(self.kb.target_columns)
        self._training_target_matrix = np.zeros((n, n_targets), dtype=np.int8)
        for i, cid in enumerate(self.training_cids):
            self._training_target_matrix[i] = self.kb.get_target_vector(cid)

        # 3. Enzyme vectors
        n_enzymes = len(METABOLIZING_ENZYMES)
        self._training_enzyme_matrix = np.zeros((n, n_enzymes), dtype=np.int8)
        for i, cid in enumerate(self.training_cids):
            self._training_enzyme_matrix[i] = self.kb.get_enzyme_vector(cid)

        # 4. Pathway vectors
        n_pathways = len(self.kb.pathway_columns)
        self._training_pathway_matrix = np.zeros((n, n_pathways), dtype=np.float32)
        for i, cid in enumerate(self.training_cids):
            self._training_pathway_matrix[i] = self.kb.get_pathway_vector(cid)

        # 5. Chemical-gene interaction vectors
        n_genes = len(self.kb.gene_columns)
        self._training_cg_matrix = np.zeros((n, n_genes), dtype=np.int8)
        for i, cid in enumerate(self.training_cids):
            self._training_cg_matrix[i] = self.kb.get_chem_gene_vector(cid)

        # 6. Gene expression embeddings
        self._training_ge_matrix = np.zeros(
            (n, self.kb.gene_expr_embeddings.shape[1] if self.kb.gene_expr_embeddings.ndim == 2 else 768),
            dtype=np.float32
        )
        for i, cid in enumerate(self.training_cids):
            self._training_ge_matrix[i] = self.kb.get_gene_expr_vector(cid)

        logger.info(f"Pre-computed features for {n} training drugs")

    def build_vector(
        self,
        smiles: str,
        pubchem_cid: Optional[int] = None,
        novel_target_vector: Optional[np.ndarray] = None,
        novel_enzyme_vector: Optional[np.ndarray] = None,
        novel_pathway_vector: Optional[np.ndarray] = None,
        novel_cg_vector: Optional[np.ndarray] = None,
        novel_ge_vector: Optional[np.ndarray] = None,
    ) -> DrugVector:
        """
        Build the full 6-dimensional drug representation vector for a novel drug.

        For features not provided, uses similarity-based transfer from the
        structurally most similar training drugs.

        Args:
            smiles: SMILES string of the novel drug
            pubchem_cid: Optional PubChem CID
            novel_target_vector: Pre-computed target vector (if available)
            novel_enzyme_vector: Pre-computed enzyme vector (if available)
            novel_pathway_vector: Pre-computed pathway vector (if available)
            novel_cg_vector: Pre-computed chem-gene vector (if available)
            novel_ge_vector: Pre-computed ChemBERTa embedding (if available)

        Returns:
            DrugVector with all 6 similarity vectors
        """
        dv = DrugVector(pubchem_cid=pubchem_cid, smiles=smiles,
                        training_cids=self.training_cids)

        # ── 1. Chemical Structure Similarity (SimCS) ──
        dv.sim_cs = self.sim_cs.bulk_tanimoto(smiles, self._training_fps)
        if len(dv.sim_cs) > 0:
            logger.debug(f"SimCS: mean={dv.sim_cs.mean():.4f}, max={dv.sim_cs.max():.4f}")
        else:
            logger.warning("Knowledge Base has 0 training drugs! Cannot compute transfer features.")

        # Find top-K similar drugs for feature transfer
        top_k_indices = np.argsort(dv.sim_cs)[-TARGET_TRANSFER_TOP_K:][::-1]

        # ── 2. Target Protein Similarity (SimTP) ──
        if novel_target_vector is not None:
            target_vec = novel_target_vector
        else:
            # Transfer: average target vectors of top-K similar drugs
            target_vec = self._transfer_binary_vector(
                top_k_indices, self._training_target_matrix, dv.sim_cs
            )
        dv.sim_tp = self.sim_tp.compute_vs_all_vectorized(
            target_vec, self._training_target_matrix
        )

        # ── 3. Enzyme Similarity (SimEnz) ──
        if novel_enzyme_vector is not None:
            enzyme_vec = novel_enzyme_vector
        else:
            enzyme_vec = self._transfer_binary_vector(
                top_k_indices, self._training_enzyme_matrix, dv.sim_cs
            )
        dv.sim_enz = self.sim_enz.compute_vs_all_vectorized(
            enzyme_vec, self._training_enzyme_matrix
        )

        # ── 4. Pathway Similarity (SimPath) ──
        if novel_pathway_vector is not None:
            pathway_vec = novel_pathway_vector
        else:
            pathway_vec = self._transfer_continuous_vector(
                top_k_indices, self._training_pathway_matrix, dv.sim_cs
            )
        dv.sim_path = self.sim_path.compute_vs_all(
            pathway_vec, self._training_pathway_matrix
        )

        # ── 5. Chemical-Gene Interaction Similarity (SimCGI) ──
        if novel_cg_vector is not None:
            cg_vec = novel_cg_vector
        else:
            cg_vec = self._transfer_binary_vector(
                top_k_indices, self._training_cg_matrix, dv.sim_cs
            )
        dv.sim_cgi = self.sim_cgi.compute_vs_all(
            cg_vec, self._training_cg_matrix
        )

        # ── 6. Gene Expression Similarity (SimGE) ──
        if novel_ge_vector is not None:
            ge_vec = novel_ge_vector
        else:
            # Use ChemBERTa to generate an embedding
            ge_vec = self._generate_chemberta_embedding(smiles)
        dv.sim_ge = self.sim_ge.compute_vs_all(
            ge_vec, self._training_ge_matrix
        )

        return dv

    def _transfer_binary_vector(
        self,
        top_k_indices: np.ndarray,
        training_matrix: np.ndarray,
        similarities: np.ndarray,
    ) -> np.ndarray:
        """
        Transfer features from top-K similar drugs via weighted voting.

        For binary features, uses similarity-weighted sum thresholded at 0.5.
        """
        weights = similarities[top_k_indices]
        weight_sum = weights.sum()
        if weight_sum == 0:
            return np.zeros(training_matrix.shape[1], dtype=np.int8)

        weighted_sum = np.zeros(training_matrix.shape[1], dtype=np.float32)
        for idx, weight in zip(top_k_indices, weights):
            weighted_sum += weight * training_matrix[idx].astype(np.float32)

        weighted_avg = weighted_sum / weight_sum
        # Threshold to binary
        return (weighted_avg >= 0.5).astype(np.int8)

    def _transfer_continuous_vector(
        self,
        top_k_indices: np.ndarray,
        training_matrix: np.ndarray,
        similarities: np.ndarray,
    ) -> np.ndarray:
        """
        Transfer continuous features from top-K similar drugs via weighted average.
        """
        weights = similarities[top_k_indices]
        weight_sum = weights.sum()
        if weight_sum == 0:
            return np.zeros(training_matrix.shape[1], dtype=np.float32)

        weighted_sum = np.zeros(training_matrix.shape[1], dtype=np.float32)
        for idx, weight in zip(top_k_indices, weights):
            weighted_sum += weight * training_matrix[idx].astype(np.float32)

        return (weighted_sum / weight_sum).astype(np.float32)

    def _generate_chemberta_embedding(self, smiles: str) -> np.ndarray:
        """Generate a ChemBERTa embedding for a novel SMILES."""
        try:
            from src.stage1_knowledge_base.g_fetch_gene_expr import GeneExpressionFetcher
            fetcher = GeneExpressionFetcher()
            embedding = fetcher.get_embedding(smiles)
            if embedding is not None:
                return embedding
        except Exception as e:
            logger.warning(f"ChemBERTa embedding failed: {e}")

        # Fallback to zero vector
        dim = self._training_ge_matrix.shape[1] if self._training_ge_matrix.ndim == 2 else 768
        return np.zeros(dim, dtype=np.float32)
