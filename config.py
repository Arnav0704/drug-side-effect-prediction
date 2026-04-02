"""
Central configuration for the Drug ADR Prediction Pipeline.

All paths, API endpoints, constants, and tunable parameters live here.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

# Ensure directories exist
for d in [DATA_RAW, DATA_PROCESSED, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# API Base URLs
# ─────────────────────────────────────────────
PUBCHEM_PUG_REST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUBCHEM_PUG_VIEW = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"

CHEMBL_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"

KEGG_REST_BASE = "https://rest.kegg.jp"

REACTOME_ANALYSIS_API = "https://reactome.org/AnalysisService"
REACTOME_CONTENT_API = "https://reactome.org/ContentService"

ENRICHR_API_BASE = "https://maayanlab.cloud/Enrichr"

CTD_DOWNLOAD_BASE = "https://ctdbase.org/reports"

SIDER_DOWNLOAD_BASE = "http://sideeffects.embl.de/media/download"

# ─────────────────────────────────────────────
# API Rate Limits (requests per second)
# ─────────────────────────────────────────────
RATE_LIMITS = {
    "pubchem": 5,
    "chembl": 15,
    "kegg": 10,
    "reactome": 20,
    "enrichr": 10,
    "ctd": 10,
}

# ─────────────────────────────────────────────
# Cheminformatics Constants
# ─────────────────────────────────────────────
MACCS_FP_LENGTH = 166  # 166-bit MACCS keys (RDKit uses 167 incl. bit 0)

# Activity threshold for calling drug-target binding "active"
ACTIVITY_THRESHOLD_UM = 10.0  # micromolar

# ─────────────────────────────────────────────
# Metabolizing Enzymes (CYP / UGT)
# ─────────────────────────────────────────────
METABOLIZING_ENZYMES = [
    "CYP1A2", "CYP2B6", "CYP2C8", "CYP2C9", "CYP2C19",
    "CYP2D6", "CYP2E1", "CYP3A4", "CYP3A5",
    "UGT1A1", "UGT1A3", "UGT1A4", "UGT1A9",
    "UGT2B7", "UGT2B15",
]

# ─────────────────────────────────────────────
# Gene Expression / ChemBERTa
# ─────────────────────────────────────────────
CHEMBERTA_MODEL_NAME = "seyonec/ChemBERTa-zinc-base-v1"
CHEMBERTA_EMBEDDING_DIM = 768

L1000_LANDMARK_GENES = 978  # LINCS L1000 landmark gene count

# ─────────────────────────────────────────────
# SIDER
# ─────────────────────────────────────────────
SIDER_FILES = {
    "side_effects": "meddra_all_se.tsv.gz",
    "frequencies": "meddra_freq.tsv.gz",
    "indications": "meddra_all_indications.tsv.gz",
}

# ─────────────────────────────────────────────
# CTD
# ─────────────────────────────────────────────
CTD_FILES = {
    "chem_gene": "CTD_chem_gene_ixns.tsv.gz",
    "chem_disease": "CTD_chemicals_diseases.tsv.gz",
}

# ─────────────────────────────────────────────
# Pipeline Defaults
# ─────────────────────────────────────────────
# Number of structurally similar known drugs to use for target transfer
TARGET_TRANSFER_TOP_K = 10

# Top N Reactome pathways to include in the pathway vector
TOP_N_PATHWAYS = 200

# Minimum number of feature sources a drug must appear in to be in training set
# Set to 3 (Structures + Targets + Side Effects as the core requirement).
# The similarity engine zero-fills missing features for incomplete databases.
MIN_FEATURE_SOURCES = 3
