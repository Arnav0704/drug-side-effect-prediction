"""
tests/test_stage1.py — Unit tests for Stage 1: Knowledge Base construction.

Tests each fetcher module with known drugs and verifies data integrity.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ─── Test Structure Fetcher ──────────────────────────

class TestStructureFetcher:
    """Tests for a_fetch_structures.py"""

    def test_fetch_aspirin_by_cid(self):
        """Aspirin (CID 2244) should return a valid SMILES."""
        from src.stage1_knowledge_base.a_fetch_structures import StructureFetcher
        fetcher = StructureFetcher()
        result = fetcher.fetch_by_cid(2244)

        assert result is not None
        assert result["pubchem_cid"] == 2244
        assert result["canonical_smiles"] is not None
        assert len(result["canonical_smiles"]) > 0
        # Aspirin SMILES should contain characteristic substructures
        assert "O" in result["canonical_smiles"]

    def test_fetch_aspirin_by_name(self):
        """Searching 'Aspirin' should resolve to CID 2244."""
        from src.stage1_knowledge_base.a_fetch_structures import StructureFetcher
        fetcher = StructureFetcher()
        result = fetcher.fetch_by_name("Aspirin")

        assert result is not None
        assert result["pubchem_cid"] == 2244

    def test_invalid_cid_returns_none(self):
        """An invalid/nonexistent CID should return None."""
        from src.stage1_knowledge_base.a_fetch_structures import StructureFetcher
        fetcher = StructureFetcher()
        result = fetcher.fetch_by_cid(9999999999)

        assert result is None

    def test_batch_fetch(self):
        """Batch fetch should return a DataFrame with valid data."""
        from src.stage1_knowledge_base.a_fetch_structures import StructureFetcher
        fetcher = StructureFetcher()
        df = fetcher.fetch_batch([2244, 3672])

        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1
        assert "pubchem_cid" in df.columns
        assert "canonical_smiles" in df.columns


# ─── Test Side Effect Fetcher ────────────────────────

class TestSideEffectFetcher:
    """Tests for e_fetch_side_effects.py"""

    def test_stitch_to_pubchem_conversion(self):
        """STITCH CID conversion should work correctly."""
        from src.stage1_knowledge_base.e_fetch_side_effects import SideEffectFetcher

        # CID100000085 → CID 85 (remove prefix 'CID1', first digit after CID is flag)
        assert SideEffectFetcher._stitch_to_pubchem("CID100002244") == 2244
        assert SideEffectFetcher._stitch_to_pubchem("CID000002244") == 2244


# ─── Test Enzyme Fetcher ─────────────────────────────

class TestEnzymeFetcher:
    """Tests for c_fetch_enzymes.py"""

    def test_enzyme_vector_shape(self):
        """Enzyme vector should have 15 elements (one per CYP/UGT)."""
        from src.stage1_knowledge_base.c_fetch_enzymes import EnzymeFetcher
        from config import METABOLIZING_ENZYMES

        fetcher = EnzymeFetcher()
        vector = fetcher.get_binary_vector(2244)  # Aspirin

        assert vector.shape == (len(METABOLIZING_ENZYMES),)
        assert vector.dtype == np.int8
        assert all(v in (0, 1) for v in vector)


# ─── Test ID Mapper ──────────────────────────────────

class TestIDMapper:
    """Tests for utils/id_mapper.py"""

    def test_name_to_cid(self):
        """Drug name → CID resolution."""
        from src.utils.id_mapper import IDMapper
        mapper = IDMapper()
        cid = mapper.name_to_cid("Aspirin")

        assert cid == 2244

    def test_cid_to_smiles(self):
        """CID → SMILES resolution."""
        from src.utils.id_mapper import IDMapper
        mapper = IDMapper()
        smiles = mapper.cid_to_smiles(2244)

        assert smiles is not None
        assert len(smiles) > 0

    def test_cid_to_inchikey(self):
        """CID → InChIKey resolution."""
        from src.utils.id_mapper import IDMapper
        mapper = IDMapper()
        inchikey = mapper.cid_to_inchikey(2244)

        assert inchikey is not None
        assert len(inchikey) == 27  # Standard InChIKey length


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
