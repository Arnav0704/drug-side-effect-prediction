"""
a_fetch_structures.py — Fetch drug structures (SMILES) from PubChem.

For each drug, resolves to a PubChem CID and fetches the canonical SMILES string.
Produces: data/processed/drug_structures.csv
"""

import logging
import pandas as pd
import pubchempy as pcp
from typing import List, Optional, Dict
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED, PUBCHEM_PUG_REST
from src.utils.rate_limiter import RateLimiter
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_structures.csv"


class StructureFetcher:
    """Fetch canonical SMILES for drugs via PubChem."""

    def __init__(self):
        self.cache = DiskCache("pubchem_structures")
        self.limiter = RateLimiter(requests_per_second=5)

    def fetch_by_cid(self, cid: int) -> Optional[Dict]:
        """Fetch structure info for a single PubChem CID."""
        cache_key = f"struct:{cid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.limiter.wait()
        try:
            compound = pcp.Compound.from_cid(cid)
            if compound:
                result = {
                    "pubchem_cid": cid,
                    "canonical_smiles": compound.canonical_smiles,
                    "isomeric_smiles": compound.isomeric_smiles,
                    "iupac_name": compound.iupac_name,
                    "molecular_formula": compound.molecular_formula,
                    "molecular_weight": compound.molecular_weight,
                    "inchikey": compound.inchikey,
                }
                self.cache.set(cache_key, result)
                return result
        except Exception as e:
            logger.error(f"Failed to fetch CID {cid}: {e}")
        return None

    def fetch_by_name(self, drug_name: str) -> Optional[Dict]:
        """Fetch structure info for a drug name (resolves to CID first)."""
        cache_key = f"struct_name:{drug_name}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.limiter.wait()
        try:
            results = pcp.get_compounds(drug_name, "name")
            if results:
                compound = results[0]
                result = {
                    "pubchem_cid": compound.cid,
                    "drug_name": drug_name,
                    "canonical_smiles": compound.canonical_smiles,
                    "isomeric_smiles": compound.isomeric_smiles,
                    "iupac_name": compound.iupac_name,
                    "molecular_formula": compound.molecular_formula,
                    "molecular_weight": compound.molecular_weight,
                    "inchikey": compound.inchikey,
                }
                self.cache.set(cache_key, result)
                return result
        except Exception as e:
            logger.error(f"Failed to fetch drug '{drug_name}': {e}")
        return None

    def fetch_by_smiles(self, smiles: str) -> Optional[Dict]:
        """Fetch structure info from a SMILES string."""
        cache_key = f"struct_smiles:{smiles}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.limiter.wait()
        try:
            results = pcp.get_compounds(smiles, "smiles")
            if results:
                compound = results[0]
                result = {
                    "pubchem_cid": compound.cid,
                    "canonical_smiles": compound.canonical_smiles,
                    "isomeric_smiles": compound.isomeric_smiles,
                    "iupac_name": compound.iupac_name,
                    "molecular_formula": compound.molecular_formula,
                    "molecular_weight": compound.molecular_weight,
                    "inchikey": compound.inchikey,
                }
                self.cache.set(cache_key, result)
                return result
        except Exception as e:
            logger.error(f"Failed to fetch SMILES '{smiles}': {e}")
        return None

    def fetch_batch(self, cids: List[int]) -> pd.DataFrame:
        """Fetch structures for a list of PubChem CIDs."""
        records = []
        for cid in tqdm(cids, desc="Fetching structures"):
            result = self.fetch_by_cid(cid)
            if result:
                records.append(result)
            else:
                logger.warning(f"No structure found for CID {cid}")

        df = pd.DataFrame(records)
        return df

    def fetch_batch_by_names(self, drug_names: List[str]) -> pd.DataFrame:
        """Fetch structures for a list of drug names."""
        records = []
        for name in tqdm(drug_names, desc="Fetching structures by name"):
            result = self.fetch_by_name(name)
            if result:
                records.append(result)
            else:
                logger.warning(f"No structure found for '{name}'")

        df = pd.DataFrame(records)
        return df


def run(cids: Optional[List[int]] = None, drug_names: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Main entry point: fetch structures and save to CSV.

    Provide either cids or drug_names (or both).
    """
    fetcher = StructureFetcher()
    frames = []

    if cids:
        frames.append(fetcher.fetch_batch(cids))
    if drug_names:
        frames.append(fetcher.fetch_batch_by_names(drug_names))

    if not frames:
        raise ValueError("Provide at least one of: cids, drug_names")

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["pubchem_cid"])
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved {len(df)} drug structures to {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Example: fetch structures for a few well-known drugs
    demo_drugs = ["Aspirin", "Ibuprofen", "Metformin", "Atorvastatin", "Omeprazole"]
    df = run(drug_names=demo_drugs)
    print(df)
