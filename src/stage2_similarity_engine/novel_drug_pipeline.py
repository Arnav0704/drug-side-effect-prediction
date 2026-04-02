"""
novel_drug_pipeline.py — End-to-end pipeline: SMILES → V_drug.

Takes a novel drug's SMILES string and produces the full
6-dimensional drug representation vector.

Usage:
    python -m src.stage2_similarity_engine.novel_drug_pipeline --smiles "CC(=O)OC1=CC=CC=C1C(=O)O"
"""

import json
import logging
import argparse
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED
from src.stage1_knowledge_base.h_build_knowledge_base import load_knowledge_base
from src.stage2_similarity_engine.drug_vector_builder import DrugVectorBuilder, DrugVector

logger = logging.getLogger(__name__)


class NovelDrugPipeline:
    """
    End-to-end pipeline for computing the drug representation vector
    of a novel drug from just its SMILES string.
    """

    def __init__(self, kb_path: Path = None):
        """
        Initialize the pipeline by loading the KnowledgeBase
        and building the DrugVectorBuilder.
        """
        logger.info("Initializing Novel Drug Pipeline...")
        self.kb = load_knowledge_base(kb_path)
        self.builder = DrugVectorBuilder(self.kb)
        logger.info(f"Pipeline ready. Training set: {len(self.kb.drug_cids)} drugs.")

    def predict(self, smiles: str, pubchem_cid: int = None) -> DrugVector:
        """
        Compute the drug representation vector for a novel drug.

        Args:
            smiles: SMILES string of the novel drug
            pubchem_cid: Optional PubChem CID

        Returns:
            DrugVector with all 6 similarity components
        """
        logger.info(f"Computing drug vector for: {smiles[:60]}...")

        drug_vector = self.builder.build_vector(
            smiles=smiles,
            pubchem_cid=pubchem_cid,
        )

        logger.info(f"Drug vector computed: {drug_vector.shape}")
        return drug_vector

    def predict_batch(self, smiles_list: list, cids: list = None) -> list:
        """
        Compute drug vectors for a batch of novel drugs.

        Args:
            smiles_list: List of SMILES strings
            cids: Optional list of PubChem CIDs

        Returns:
            List of DrugVector objects
        """
        if cids is None:
            cids = [None] * len(smiles_list)

        results = []
        for smi, cid in zip(smiles_list, cids):
            dv = self.predict(smi, cid)
            results.append(dv)

        return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Compute 6-vector drug representation for a novel drug"
    )
    parser.add_argument(
        "--smiles", type=str, required=True,
        help="SMILES string of the novel drug"
    )
    parser.add_argument(
        "--cid", type=int, default=None,
        help="Optional PubChem CID"
    )
    parser.add_argument(
        "--kb-path", type=str, default=None,
        help="Path to the unified knowledge base pickle file"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save the output JSON (default: stdout)"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    # Initialize pipeline
    kb_path = Path(args.kb_path) if args.kb_path else None
    pipeline = NovelDrugPipeline(kb_path=kb_path)

    # Compute drug vector
    drug_vector = pipeline.predict(args.smiles, args.cid)

    # Output
    print("\n" + drug_vector.summary())
    print(f"\nConcatenated vector shape: {drug_vector.concatenated.shape}")

    result = drug_vector.to_dict()

    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to {output_path}")
    else:
        print(f"\nTop-5 most similar drugs (by structure):")
        top5_idx = np.argsort(drug_vector.sim_cs)[-5:][::-1]
        for idx in top5_idx:
            cid = drug_vector.training_cids[idx]
            sim = drug_vector.sim_cs[idx]
            print(f"  CID {cid}: Tanimoto = {sim:.4f}")


if __name__ == "__main__":
    main()
