"""
adr_embedding.py — Generate Dense Semantic Embeddings for ADRs.

Uses a pre-trained sentence-transformer (all-MiniLM-L6-v2) to generate 
dense 384-dimensional text embeddings from raw SIDER Adverse Drug Reaction names.
Ensures that semantically similar concepts (e.g., "Hepatotoxicity" and "Liver Cirrhosis")
are mapped closely in the Euclidean space, replacing the need for complex MeSH graph traversals.

Produces: data/processed/adr_embeddings.pkl
"""

import logging
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import DATA_PROCESSED

logger = logging.getLogger(__name__)

# Output file path
EMBEDDING_OUTPUT = DATA_PROCESSED / "adr_embeddings.pkl"

class ADREmbedder:
    """Generates Dense Text Embeddings for Adverse Drug Reactions."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name: HuggingFace sentence-transformer model name.
                        all-MiniLM-L6-v2 is fast, lightweight, and robust 
                        across biomedical nomenclature, generating 384-dim vectors.
        """
        logger.info(f"Loading Semantic Text Embedder: {model_name}")
        # Setting trust_remote_code false is safe for standard models
        self.model = SentenceTransformer(model_name)
        
    def generate_embeddings(self, adr_names: List[str], batch_size: int = 64) -> Dict[str, np.ndarray]:
        """
        Generate dense vectors for a list of string ADR names.
        
        Returns:
            Dict mapping ADR Name -> 1D numpy array (e.g. 384 dims)
        """
        logger.info(f"Generating embeddings for {len(adr_names)} ADRs...")
        
        embeddings = self.model.encode(
            adr_names, 
            batch_size=batch_size, 
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True  # Important for cosine distance
        )
        
        # Build mapping dict
        adr_dict = {}
        for name, emb in zip(adr_names, embeddings):
            adr_dict[name] = emb
            
        return adr_dict

def run() -> Dict[str, np.ndarray]:
    """Main pipeline entry point for fetching and embedding all SIDER ADRs."""
    side_effects_file = DATA_PROCESSED / "drug_side_effects.csv"
    
    if not side_effects_file.exists():
        logger.error(f"Cannot build ADR embeddings: SIDER matrix not found at {side_effects_file}")
        raise FileNotFoundError(side_effects_file)
        
    # Extract unique side effect names
    # The columns are [pubchem_cid, "Abdominal pain", "Headache", ...]
    df = pd.read_csv(side_effects_file, nrows=0)
    adr_names = [col for col in df.columns if col != "pubchem_cid"]
    
    logger.info(f"Extracted {len(adr_names)} unique ADRs from Knowledge Base.")
    
    embedder = ADREmbedder()
    adr_embeddings = embedder.generate_embeddings(adr_names)
    
    # Save mapping to disk
    with open(EMBEDDING_OUTPUT, "wb") as f:
        pickle.dump(adr_embeddings, f)
        
    embed_dim = next(iter(adr_embeddings.values())).shape[0]
    logger.info(f"Successfully saved {len(adr_embeddings)} ADR embeddings (Dim: {embed_dim}) to {EMBEDDING_OUTPUT}")
    
    return adr_embeddings

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run()
