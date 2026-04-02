"""
g_fetch_gene_expr.py — Generate gene expression proxy embeddings via ChemBERTa.

Uses the pre-trained ChemBERTa model (seyonec/ChemBERTa-zinc-base-v1)
to produce 768-dim molecular embeddings from SMILES strings.
These serve as a universal proxy for gene expression signatures.

Produces: data/processed/drug_gene_expr.npz
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED, CHEMBERTA_MODEL_NAME, CHEMBERTA_EMBEDDING_DIM
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_gene_expr.npz"
OUTPUT_INDEX = DATA_PROCESSED / "drug_gene_expr_index.csv"


class GeneExpressionFetcher:
    """
    Generate molecular embeddings using ChemBERTa as a proxy
    for gene expression signatures.
    """

    def __init__(self):
        self.cache = DiskCache("chemberta_embeddings")
        self.model = None
        self.tokenizer = None

    def _load_model(self):
        """Lazy-load the ChemBERTa model and tokenizer."""
        if self.model is not None:
            return

        logger.info(f"Loading ChemBERTa model: {CHEMBERTA_MODEL_NAME}")
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            self.tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL_NAME)
            self.model = AutoModel.from_pretrained(CHEMBERTA_MODEL_NAME)
            self.model.eval()

            # Use GPU if available
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = self.model.to(self.device)
            logger.info(f"ChemBERTa loaded on {self.device}")

        except ImportError:
            logger.error("transformers and torch are required for ChemBERTa embeddings. "
                         "Install with: pip install transformers torch")
            raise

    def get_embedding(self, smiles: str) -> Optional[np.ndarray]:
        """
        Generate a 768-dim embedding for a SMILES string using ChemBERTa.

        Uses the [CLS] token representation from the last hidden layer.
        """
        cache_key = f"embedding:{smiles}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self._load_model()

        try:
            import torch

            inputs = self.tokenizer(
                smiles,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            # Extract [CLS] token embedding (first token of last hidden state)
            cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()

            # Normalize to unit vector
            norm = np.linalg.norm(cls_embedding)
            if norm > 0:
                cls_embedding = cls_embedding / norm

            self.cache.set(cache_key, cls_embedding)
            return cls_embedding

        except Exception as e:
            logger.error(f"ChemBERTa embedding failed for '{smiles}': {e}")
            return None

    def get_embeddings_batch(self, smiles_list: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a batch of SMILES strings.

        Returns: numpy array of shape (n_molecules, 768)
        """
        self._load_model()
        import torch

        embeddings = []
        for i in tqdm(range(0, len(smiles_list), batch_size), desc="ChemBERTa embeddings"):
            batch = smiles_list[i:i + batch_size]

            # Check cache first
            batch_embeddings = []
            uncached_indices = []
            uncached_smiles = []

            for j, smi in enumerate(batch):
                cached = self.cache.get(f"embedding:{smi}")
                if cached is not None:
                    batch_embeddings.append((j, cached))
                else:
                    uncached_indices.append(j)
                    uncached_smiles.append(smi)

            # Compute uncached embeddings
            if uncached_smiles:
                try:
                    inputs = self.tokenizer(
                        uncached_smiles,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    ).to(self.device)

                    with torch.no_grad():
                        outputs = self.model(**inputs)

                    cls_embs = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                    for k, idx in enumerate(uncached_indices):
                        emb = cls_embs[k]
                        norm = np.linalg.norm(emb)
                        if norm > 0:
                            emb = emb / norm
                        self.cache.set(f"embedding:{uncached_smiles[k]}", emb)
                        batch_embeddings.append((idx, emb))

                except Exception as e:
                    logger.error(f"Batch embedding failed: {e}")
                    for idx in uncached_indices:
                        batch_embeddings.append((idx, np.zeros(CHEMBERTA_EMBEDDING_DIM)))

            # Sort by original index and collect
            batch_embeddings.sort(key=lambda x: x[0])
            for _, emb in batch_embeddings:
                embeddings.append(emb)

        return np.array(embeddings)

    def build_expression_matrix(
        self,
        drug_smiles: Dict[int, str],
    ) -> Dict[str, object]:
        """
        Build a drug embedding matrix.

        Args:
            drug_smiles: {pubchem_cid: canonical_smiles}

        Returns:
            Dict with 'cids' (list), 'embeddings' (numpy array)
        """
        cids = list(drug_smiles.keys())
        smiles_list = [drug_smiles[cid] for cid in cids]

        embeddings = self.get_embeddings_batch(smiles_list)

        return {
            "cids": cids,
            "embeddings": embeddings,
        }


def run(drug_smiles: Dict[int, str]) -> Dict[str, object]:
    """Main entry point: generate ChemBERTa embeddings and save."""
    fetcher = GeneExpressionFetcher()
    result = fetcher.build_expression_matrix(drug_smiles)

    # Save as numpy compressed
    np.savez_compressed(
        OUTPUT_FILE,
        cids=np.array(result["cids"]),
        embeddings=result["embeddings"],
    )

    # Save index
    idx_df = pd.DataFrame({"pubchem_cid": result["cids"]})
    idx_df.to_csv(OUTPUT_INDEX, index=False)

    logger.info(f"Saved {len(result['cids'])} drug embeddings "
                f"(dim={result['embeddings'].shape[1]}) to {OUTPUT_FILE}")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo = {
        2244: "CC(=O)OC1=CC=CC=C1C(=O)O",   # Aspirin
        3672: "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
    }
    result = run(demo)
    print(f"Embeddings shape: {result['embeddings'].shape}")
