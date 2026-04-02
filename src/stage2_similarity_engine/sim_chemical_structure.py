"""
sim_chemical_structure.py — Chemical Structure Similarity (SimCS).

Computes 166-bit MACCS fingerprints and Tanimoto coefficient.
"""

import numpy as np
import logging
from typing import List, Optional

from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit import DataStructs

logger = logging.getLogger(__name__)


class ChemicalStructureSimilarity:
    """
    Compute chemical structure similarity using MACCS fingerprints
    and Tanimoto coefficient.
    """

    def __init__(self):
        self._fp_cache = {}

    def smiles_to_fingerprint(self, smiles: str) -> Optional[DataStructs.ExplicitBitVect]:
        """Convert a SMILES string to a 166-bit MACCS fingerprint."""
        if smiles in self._fp_cache:
            return self._fp_cache[smiles]

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"Invalid SMILES: {smiles}")
            return None

        fp = MACCSkeys.GenMACCSKeys(mol)
        self._fp_cache[smiles] = fp
        return fp

    def tanimoto(self, smiles_a: str, smiles_b: str) -> float:
        """Compute Tanimoto coefficient between two SMILES strings."""
        fp_a = self.smiles_to_fingerprint(smiles_a)
        fp_b = self.smiles_to_fingerprint(smiles_b)

        if fp_a is None or fp_b is None:
            return 0.0

        return DataStructs.TanimotoSimilarity(fp_a, fp_b)

    def compute_vs_all(
        self,
        novel_smiles: str,
        training_smiles: List[str],
    ) -> np.ndarray:
        """
        Compute Tanimoto similarity of a novel drug against all training drugs.

        Args:
            novel_smiles: SMILES of the novel drug
            training_smiles: List of SMILES for all training drugs

        Returns:
            numpy array of shape (len(training_smiles),) with Tanimoto values
        """
        novel_fp = self.smiles_to_fingerprint(novel_smiles)
        if novel_fp is None:
            return np.zeros(len(training_smiles), dtype=np.float32)

        similarities = []
        for train_smi in training_smiles:
            train_fp = self.smiles_to_fingerprint(train_smi)
            if train_fp is None:
                similarities.append(0.0)
            else:
                similarities.append(DataStructs.TanimotoSimilarity(novel_fp, train_fp))

        return np.array(similarities, dtype=np.float32)

    def bulk_tanimoto(
        self,
        novel_smiles: str,
        training_fps: List[DataStructs.ExplicitBitVect],
    ) -> np.ndarray:
        """
        Faster bulk Tanimoto using pre-computed fingerprints.

        Args:
            novel_smiles: SMILES of the novel drug
            training_fps: Pre-computed MACCS fingerprints for training set

        Returns:
            numpy array of Tanimoto similarities
        """
        novel_fp = self.smiles_to_fingerprint(novel_smiles)
        if novel_fp is None:
            return np.zeros(len(training_fps), dtype=np.float32)

        similarities = DataStructs.BulkTanimotoSimilarity(novel_fp, training_fps)
        return np.array(similarities, dtype=np.float32)

    def precompute_training_fps(self, training_smiles: List[str]) -> List[DataStructs.ExplicitBitVect]:
        """Pre-compute MACCS fingerprints for the entire training set."""
        fps = []
        for smi in training_smiles:
            fp = self.smiles_to_fingerprint(smi)
            if fp is None:
                # Create a zero fingerprint for invalid SMILES
                fp = DataStructs.ExplicitBitVect(167)
            fps.append(fp)
        return fps
