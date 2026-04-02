"""
tests/test_stage2.py — Unit tests for Stage 2: Similarity Engine.

Tests similarity computations with synthetic and known data.
"""

import pytest
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ─── Test Chemical Structure Similarity ──────────────

class TestChemicalStructureSimilarity:
    """Tests for sim_chemical_structure.py"""

    def test_aspirin_self_similarity(self):
        """Tanimoto of a molecule with itself should be 1.0."""
        from src.stage2_similarity_engine.sim_chemical_structure import ChemicalStructureSimilarity

        sim = ChemicalStructureSimilarity()
        aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
        score = sim.tanimoto(aspirin, aspirin)

        assert score == pytest.approx(1.0)

    def test_similar_drugs_higher_score(self):
        """Aspirin vs Ibuprofen should score higher than Aspirin vs Metformin."""
        from src.stage2_similarity_engine.sim_chemical_structure import ChemicalStructureSimilarity

        sim = ChemicalStructureSimilarity()
        aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
        ibuprofen = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
        metformin = "CN(C)C(=N)NC(=N)N"

        sim_asp_ibu = sim.tanimoto(aspirin, ibuprofen)
        sim_asp_met = sim.tanimoto(aspirin, metformin)

        assert sim_asp_ibu > sim_asp_met

    def test_invalid_smiles_returns_zero(self):
        """Invalid SMILES should return 0.0 similarity."""
        from src.stage2_similarity_engine.sim_chemical_structure import ChemicalStructureSimilarity

        sim = ChemicalStructureSimilarity()
        score = sim.tanimoto("CC(=O)OC1=CC=CC=C1C(=O)O", "invalid_smiles_xyz")

        assert score == 0.0

    def test_compute_vs_all(self):
        """Compute against training set should return correct shape."""
        from src.stage2_similarity_engine.sim_chemical_structure import ChemicalStructureSimilarity

        sim = ChemicalStructureSimilarity()
        novel = "CC(=O)OC1=CC=CC=C1C(=O)O"
        training = [
            "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
            "CN(C)C(=N)NC(=N)N",
            "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(=O)(=O)N)C(F)(F)F",
        ]
        result = sim.compute_vs_all(novel, training)

        assert result.shape == (3,)
        assert all(0.0 <= v <= 1.0 for v in result)


# ─── Test Target Protein Similarity ──────────────────

class TestTargetProteinSimilarity:
    """Tests for sim_target_protein.py"""

    def test_identical_vectors(self):
        """Jaccard of identical vectors should be 1.0."""
        from src.stage2_similarity_engine.sim_target_protein import TargetProteinSimilarity

        sim = TargetProteinSimilarity()
        vec = np.array([1, 0, 1, 1, 0], dtype=np.int8)

        assert sim.jaccard(vec, vec) == pytest.approx(1.0)

    def test_disjoint_vectors(self):
        """Jaccard of completely disjoint vectors should be 0.0."""
        from src.stage2_similarity_engine.sim_target_protein import TargetProteinSimilarity

        sim = TargetProteinSimilarity()
        vec_a = np.array([1, 1, 0, 0], dtype=np.int8)
        vec_b = np.array([0, 0, 1, 1], dtype=np.int8)

        assert sim.jaccard(vec_a, vec_b) == pytest.approx(0.0)

    def test_zero_vectors(self):
        """Jaccard of two zero vectors should be 0.0."""
        from src.stage2_similarity_engine.sim_target_protein import TargetProteinSimilarity

        sim = TargetProteinSimilarity()
        vec = np.zeros(5, dtype=np.int8)

        assert sim.jaccard(vec, vec) == pytest.approx(0.0)

    def test_known_jaccard(self):
        """Jaccard with known intersection/union."""
        from src.stage2_similarity_engine.sim_target_protein import TargetProteinSimilarity

        sim = TargetProteinSimilarity()
        vec_a = np.array([1, 1, 1, 0, 0], dtype=np.int8)
        vec_b = np.array([1, 0, 1, 1, 0], dtype=np.int8)
        # intersection = {0, 2} = 2, union = {0, 1, 2, 3} = 4
        # Jaccard = 2/4 = 0.5
        assert sim.jaccard(vec_a, vec_b) == pytest.approx(0.5)

    def test_vectorized_matches_loop(self):
        """Vectorized computation should match loop-based."""
        from src.stage2_similarity_engine.sim_target_protein import TargetProteinSimilarity

        sim = TargetProteinSimilarity()
        novel = np.array([1, 0, 1, 1, 0], dtype=np.int8)
        training = np.array([
            [1, 1, 0, 0, 0],
            [1, 0, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ], dtype=np.int8)

        loop_result = sim.compute_vs_all(novel, training)
        vec_result = sim.compute_vs_all_vectorized(novel, training)

        np.testing.assert_array_almost_equal(loop_result, vec_result)


# ─── Test Enzyme Similarity ──────────────────────────

class TestEnzymeSimilarity:
    """Tests for sim_enzyme.py"""

    def test_overlap_identical(self):
        """Overlap of identical vectors should be 1.0."""
        from src.stage2_similarity_engine.sim_enzyme import EnzymeSimilarity

        sim = EnzymeSimilarity()
        vec = np.array([1, 0, 1, 1], dtype=np.int8)

        assert sim.overlap_coefficient(vec, vec) == pytest.approx(1.0)

    def test_overlap_subset(self):
        """Overlap when A is a subset of B should be 1.0."""
        from src.stage2_similarity_engine.sim_enzyme import EnzymeSimilarity

        sim = EnzymeSimilarity()
        vec_a = np.array([1, 0, 0, 0], dtype=np.int8)  # |A| = 1
        vec_b = np.array([1, 1, 1, 0], dtype=np.int8)  # |B| = 3
        # intersection = 1, min(1, 3) = 1 → overlap = 1.0
        assert sim.overlap_coefficient(vec_a, vec_b) == pytest.approx(1.0)

    def test_overlap_zero(self):
        """Overlap of disjoint vectors should be 0.0."""
        from src.stage2_similarity_engine.sim_enzyme import EnzymeSimilarity

        sim = EnzymeSimilarity()
        vec_a = np.array([1, 1, 0, 0], dtype=np.int8)
        vec_b = np.array([0, 0, 1, 1], dtype=np.int8)

        assert sim.overlap_coefficient(vec_a, vec_b) == pytest.approx(0.0)


# ─── Test Pathway Similarity ─────────────────────────

class TestPathwaySimilarity:
    """Tests for sim_pathway.py"""

    def test_cosine_identical(self):
        """Cosine of identical vectors should be 1.0."""
        from src.stage2_similarity_engine.sim_pathway import PathwaySimilarity

        sim = PathwaySimilarity()
        vec = np.array([3.0, 1.5, 0.0, 2.7], dtype=np.float32)

        assert sim.cosine(vec, vec) == pytest.approx(1.0)

    def test_cosine_orthogonal(self):
        """Cosine of orthogonal vectors should be 0.0."""
        from src.stage2_similarity_engine.sim_pathway import PathwaySimilarity

        sim = PathwaySimilarity()
        vec_a = np.array([1.0, 0.0], dtype=np.float32)
        vec_b = np.array([0.0, 1.0], dtype=np.float32)

        assert sim.cosine(vec_a, vec_b) == pytest.approx(0.0)


# ─── Test Gene Expression Similarity ─────────────────

class TestGeneExpressionSimilarity:
    """Tests for sim_gene_expression.py"""

    def test_cosine_normalized(self):
        """Cosine similarity of unit vectors should be in [0, 1]."""
        from src.stage2_similarity_engine.sim_gene_expression import GeneExpressionSimilarity

        sim = GeneExpressionSimilarity()
        vec_a = np.random.randn(768).astype(np.float32)
        vec_a /= np.linalg.norm(vec_a)

        training = np.random.randn(10, 768).astype(np.float32)
        for i in range(10):
            training[i] /= np.linalg.norm(training[i])

        result = sim.compute_vs_all(vec_a, training)

        assert result.shape == (10,)
        assert all(0.0 <= v <= 1.0 for v in result)


# ─── Test Drug Vector Builder (structure only) ───────

class TestDrugVector:
    """Tests for drug_vector_builder.py"""

    def test_drug_vector_to_dict(self):
        """DrugVector serialization should work."""
        from src.stage2_similarity_engine.drug_vector_builder import DrugVector

        dv = DrugVector(
            pubchem_cid=2244,
            smiles="CC(=O)OC1=CC=CC=C1C(=O)O",
            sim_cs=np.array([0.8, 0.3, 0.5]),
            sim_tp=np.array([0.4, 0.6, 0.1]),
            sim_enz=np.array([1.0, 0.5, 0.0]),
            sim_path=np.array([0.7, 0.2, 0.9]),
            sim_cgi=np.array([0.3, 0.3, 0.4]),
            sim_ge=np.array([0.6, 0.8, 0.7]),
            training_cids=[100, 200, 300],
        )

        d = dv.to_dict()
        assert d["pubchem_cid"] == 2244
        assert len(d["sim_cs"]) == 3
        assert d["concatenated_length"] == 18  # 6 × 3

    def test_concatenated_vector(self):
        """Concatenated vector should have correct length."""
        from src.stage2_similarity_engine.drug_vector_builder import DrugVector

        n = 5
        dv = DrugVector(
            sim_cs=np.ones(n),
            sim_tp=np.ones(n),
            sim_enz=np.ones(n),
            sim_path=np.ones(n),
            sim_cgi=np.ones(n),
            sim_ge=np.ones(n),
        )

        assert len(dv.concatenated) == 6 * n


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
