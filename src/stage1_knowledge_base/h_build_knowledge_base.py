"""
h_build_knowledge_base.py — Merge all Stage 1 data into a unified Knowledge Base.

Loads all processed feature tables, joins on pubchem_cid, applies the
intersection filter (drugs present in ALL 6 databases), and produces
a unified KnowledgeBase object.

Produces: data/processed/unified_kb.pkl
"""

import logging
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED, METABOLIZING_ENZYMES

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "unified_kb.pkl"


@dataclass
class KnowledgeBase:
    """
    Unified Knowledge Base containing all drug features.

    Attributes:
        drug_cids: List of PubChem CIDs in the training set
        structures: DataFrame with columns [pubchem_cid, canonical_smiles, ...]
        targets: DataFrame with columns [pubchem_cid, target_chembl_id, is_active]
        target_columns: List of all target ChEMBL IDs in the feature space
        enzymes: DataFrame with columns [pubchem_cid, CYP1A2, ..., UGT2B15]
        pathways: DataFrame with columns [pubchem_cid, pathway1, pathway2, ...]
        pathway_columns: List of pathway IDs in the feature space
        side_effects: DataFrame (drug × side_effect binary matrix)
        side_effect_columns: List of MedDRA IDs in the feature space
        chem_gene: DataFrame (drug × gene interaction binary matrix)
        gene_columns: List of gene symbols in the feature space
        gene_expr_cids: List of CIDs matching gene_expr_embeddings
        gene_expr_embeddings: numpy array of shape (n_drugs, embedding_dim)
    """
    drug_cids: List[int] = field(default_factory=list)

    # Stage 1A: Structures
    structures: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Stage 1B: Targets
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)
    target_columns: List[str] = field(default_factory=list)

    # Stage 1C: Enzymes
    enzymes: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Stage 1D: Pathways
    pathways: pd.DataFrame = field(default_factory=pd.DataFrame)
    pathway_columns: List[str] = field(default_factory=list)

    # Stage 1E: Side Effects (ground truth)
    side_effects: pd.DataFrame = field(default_factory=pd.DataFrame)
    side_effect_columns: List[str] = field(default_factory=list)

    # Stage 1F: Chemical-Gene Interactions
    chem_gene: pd.DataFrame = field(default_factory=pd.DataFrame)
    gene_columns: List[str] = field(default_factory=list)

    # Stage 1G: Gene Expression (ChemBERTa embeddings)
    gene_expr_cids: List[int] = field(default_factory=list)
    gene_expr_embeddings: np.ndarray = field(default_factory=lambda: np.array([]))

    def summary(self) -> str:
        """Print summary statistics."""
        lines = [
            "=" * 60,
            "UNIFIED KNOWLEDGE BASE — Summary",
            "=" * 60,
            f"Training drugs:       {len(self.drug_cids)}",
            f"",
            f"Structures:           {len(self.structures)} drugs with SMILES",
            f"Targets:              {len(self.target_columns)} unique targets",
            f"  Drug-target pairs:  {len(self.targets)}",
            f"Enzymes:              {len(METABOLIZING_ENZYMES)} enzyme features",
            f"  Drugs with data:    {len(self.enzymes)}",
            f"Pathways:             {len(self.pathway_columns)} pathway features",
            f"  Drugs with data:    {len(self.pathways)}",
            f"Side effects:         {len(self.side_effect_columns)} unique SEs",
            f"  Drugs with SEs:     {len(self.side_effects)}",
            f"Chem-Gene:            {len(self.gene_columns)} gene features",
            f"  Drugs with CGI:     {len(self.chem_gene)}",
            f"Gene Expression:      {len(self.gene_expr_cids)} drugs with embeddings",
            f"  Embedding dim:      {self.gene_expr_embeddings.shape[1] if self.gene_expr_embeddings.ndim == 2 else 0}",
            "=" * 60,
        ]
        return "\n".join(lines)

    @property
    def intersected_drugs(self) -> Set[int]:
        """Set of CIDs in the training set."""
        return set(self.drug_cids)

    @property
    def struct_df(self) -> pd.DataFrame:
        """Structures DataFrame indexed by pubchem_cid with a 'SMILES' column."""
        if self.structures.empty:
            return pd.DataFrame(columns=["SMILES"])
        df = self.structures.copy()
        # Normalize column name
        smiles_col = None
        for col in ["canonical_smiles", "SMILES", "smiles"]:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col and smiles_col != "SMILES":
            df = df.rename(columns={smiles_col: "SMILES"})
        if "pubchem_cid" in df.columns:
            df = df.set_index("pubchem_cid")
        return df

    @property
    def se_df(self) -> pd.DataFrame:
        """Side effects binary matrix indexed by pubchem_cid."""
        if self.side_effects.empty:
            return pd.DataFrame()
        df = self.side_effects.copy()
        if "pubchem_cid" in df.columns:
            df = df.set_index("pubchem_cid")
        return df

    def get_smiles(self, cid: int) -> Optional[str]:
        """Get canonical SMILES for a drug CID."""
        row = self.structures[self.structures["pubchem_cid"] == cid]
        if not row.empty:
            return row.iloc[0]["canonical_smiles"]
        return None

    def get_target_vector(self, cid: int) -> np.ndarray:
        """Get binary target vector for a drug."""
        drug_targets = self.targets[
            (self.targets["pubchem_cid"] == cid) & (self.targets["is_active"] == 1)
        ]
        active = set(drug_targets["target_chembl_id"].tolist())
        return np.array([1 if t in active else 0 for t in self.target_columns], dtype=np.int8)

    def get_enzyme_vector(self, cid: int) -> np.ndarray:
        """Get binary enzyme vector for a drug."""
        row = self.enzymes[self.enzymes["pubchem_cid"] == cid]
        if row.empty:
            return np.zeros(len(METABOLIZING_ENZYMES), dtype=np.int8)
        return row.iloc[0][METABOLIZING_ENZYMES].values.astype(np.int8)

    def get_pathway_vector(self, cid: int) -> np.ndarray:
        """Get pathway enrichment score vector for a drug."""
        row = self.pathways[self.pathways["pubchem_cid"] == cid]
        if row.empty:
            return np.zeros(len(self.pathway_columns), dtype=np.float32)
        return row.iloc[0][self.pathway_columns].values.astype(np.float32)

    def get_chem_gene_vector(self, cid: int) -> np.ndarray:
        """Get binary chemical-gene interaction vector for a drug."""
        row = self.chem_gene[self.chem_gene["pubchem_cid"] == cid]
        if row.empty:
            return np.zeros(len(self.gene_columns), dtype=np.int8)
        return row.iloc[0][self.gene_columns].values.astype(np.int8)

    def get_gene_expr_vector(self, cid: int) -> np.ndarray:
        """Get ChemBERTa embedding vector for a drug."""
        if cid in self.gene_expr_cids:
            idx = self.gene_expr_cids.index(cid)
            return self.gene_expr_embeddings[idx]
        return np.zeros(self.gene_expr_embeddings.shape[1] if self.gene_expr_embeddings.ndim == 2 else 768,
                        dtype=np.float32)


def build_knowledge_base() -> KnowledgeBase:
    """
    Load all Stage 1 outputs and merge into a unified KnowledgeBase.

    Applies intersection filtering: only drugs present in ALL 6 data sources
    are included in the training set.
    """
    kb = KnowledgeBase()

    # ── Load structures ──────────────────────────────
    structures_file = DATA_PROCESSED / "drug_structures.csv"
    if structures_file.exists():
        kb.structures = pd.read_csv(structures_file)
        structure_cids = set(kb.structures["pubchem_cid"].tolist())
        logger.info(f"Loaded {len(structure_cids)} structures")
    else:
        logger.warning("drug_structures.csv not found")
        structure_cids = set()

    # ── Load targets ─────────────────────────────────
    targets_file = DATA_PROCESSED / "drug_targets.csv"
    if targets_file.exists():
        kb.targets = pd.read_csv(targets_file)
        kb.target_columns = sorted(kb.targets["target_chembl_id"].unique().tolist())
        target_cids = set(kb.targets["pubchem_cid"].unique().tolist())
        logger.info(f"Loaded {len(target_cids)} drugs with targets ({len(kb.target_columns)} targets)")
    else:
        logger.warning("drug_targets.csv not found")
        target_cids = set()

    # ── Load enzymes ─────────────────────────────────
    enzymes_file = DATA_PROCESSED / "drug_enzymes.csv"
    if enzymes_file.exists():
        kb.enzymes = pd.read_csv(enzymes_file)
        # Consider a drug as "present" only if it has at least one enzyme annotation
        enzyme_cols = [c for c in METABOLIZING_ENZYMES if c in kb.enzymes.columns]
        enzyme_cids = set(
            kb.enzymes[kb.enzymes[enzyme_cols].sum(axis=1) > 0]["pubchem_cid"].tolist()
        )
        logger.info(f"Loaded {len(enzyme_cids)} drugs with enzyme data")
    else:
        logger.warning("drug_enzymes.csv not found")
        enzyme_cids = set()

    # ── Load pathways ────────────────────────────────
    pathways_file = DATA_PROCESSED / "drug_pathways.csv"
    if pathways_file.exists():
        kb.pathways = pd.read_csv(pathways_file)
        kb.pathway_columns = [c for c in kb.pathways.columns if c != "pubchem_cid"]
        pathway_cids = set(kb.pathways["pubchem_cid"].tolist())
        logger.info(f"Loaded {len(pathway_cids)} drugs with pathway data ({len(kb.pathway_columns)} pathways)")
    else:
        logger.warning("drug_pathways.csv not found")
        pathway_cids = set()

    # ── Load side effects ────────────────────────────
    se_file = DATA_PROCESSED / "drug_side_effects.csv"
    if se_file.exists():
        kb.side_effects = pd.read_csv(se_file)
        kb.side_effect_columns = [c for c in kb.side_effects.columns if c != "pubchem_cid"]
        se_cids = set(kb.side_effects["pubchem_cid"].tolist())
        logger.info(f"Loaded {len(se_cids)} drugs with side effects ({len(kb.side_effect_columns)} SEs)")
    else:
        logger.warning("drug_side_effects.csv not found")
        se_cids = set()

    # ── Load chem-gene interactions ──────────────────
    cg_file = DATA_PROCESSED / "drug_chem_gene.csv"
    if cg_file.exists():
        kb.chem_gene = pd.read_csv(cg_file)
        kb.gene_columns = [c for c in kb.chem_gene.columns if c != "pubchem_cid"]
        cg_cids = set(kb.chem_gene["pubchem_cid"].tolist())
        logger.info(f"Loaded {len(cg_cids)} drugs with chem-gene data ({len(kb.gene_columns)} genes)")
    else:
        logger.warning("drug_chem_gene.csv not found")
        cg_cids = set()

    # ── Load gene expression embeddings ──────────────
    ge_file = DATA_PROCESSED / "drug_gene_expr.npz"
    if ge_file.exists():
        data = np.load(ge_file, allow_pickle=True)
        kb.gene_expr_cids = data["cids"].tolist()
        kb.gene_expr_embeddings = data["embeddings"]
        ge_cids = set(kb.gene_expr_cids)
        logger.info(f"Loaded {len(ge_cids)} drug embeddings (dim={kb.gene_expr_embeddings.shape[1]})")
    else:
        logger.warning("drug_gene_expr.npz not found")
        ge_cids = set()

    # ── Apply intersection filter ────────────────────
    from config import MIN_FEATURE_SOURCES

    # Core requirement: must have Structure + Side Effects (ground truth)
    # Targets are highly desirable but not strictly required
    core_sets = [structure_cids, se_cids]
    core_names = ["Structures", "Side Effects"]

    all_source_sets = [structure_cids, target_cids, enzyme_cids, pathway_cids, cg_cids, ge_cids]
    all_source_names = ["Structures", "Targets", "Enzymes", "Pathways", "Chem-Gene", "Gene Expr"]

    # Start with the core intersection (Structures ∩ Side Effects)
    if all(len(s) > 0 for s in core_sets):
        candidates = set.intersection(*core_sets)
    else:
        candidates = set()

    # Filter to drugs present in at least MIN_FEATURE_SOURCES total sources
    qualified = set()
    for cid in candidates:
        source_count = sum(1 for s in all_source_sets if cid in s)
        if source_count >= MIN_FEATURE_SOURCES:
            qualified.add(cid)

    kb.drug_cids = sorted(qualified)

    logger.info(f"\n{'='*60}")
    logger.info(f"INTERSECTION FILTER (threshold >= {MIN_FEATURE_SOURCES} sources):")
    logger.info(f"  Qualified training drugs: {len(kb.drug_cids)}")
    for name, cid_set in zip(all_source_names, all_source_sets):
        overlap = len(cid_set & qualified)
        logger.info(f"  {name}: {len(cid_set)} total, {overlap} in training set")
    logger.info(f"{'='*60}\n")

    return kb


def save_knowledge_base(kb: KnowledgeBase, path: Optional[Path] = None):
    """Serialize the KnowledgeBase to disk."""
    path = path or OUTPUT_FILE
    with open(path, "wb") as f:
        pickle.dump(kb, f)
    logger.info(f"Saved KnowledgeBase to {path}")


def load_knowledge_base(path: Optional[Path] = None) -> KnowledgeBase:
    """Load a KnowledgeBase from disk."""
    path = path or OUTPUT_FILE
    with open(path, "rb") as f:
        kb = pickle.load(f)
    logger.info(f"Loaded KnowledgeBase from {path}")
    return kb


def run() -> KnowledgeBase:
    """Main entry point: build and save the unified KB."""
    kb = build_knowledge_base()
    print(kb.summary())
    save_knowledge_base(kb)
    return kb


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    kb = run()
