"""
c_fetch_enzymes.py — Fetch drug-metabolizing enzyme data from KEGG.

Builds a binary vector of CYP/UGT enzyme involvement per drug.
Produces: data/processed/drug_enzymes.csv
"""

import re
import logging
import requests
import pandas as pd
import numpy as np
from typing import List, Optional, Set, Dict
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED, KEGG_REST_BASE, METABOLIZING_ENZYMES
from src.utils.rate_limiter import RateLimiter
from src.utils.cache import DiskCache
from src.utils.id_mapper import IDMapper

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_enzymes.csv"


class EnzymeFetcher:
    """Fetch metabolizing enzyme annotations from KEGG Drug."""

    def __init__(self):
        self.cache = DiskCache("kegg_enzymes")
        self.limiter = RateLimiter(requests_per_second=10)
        self.id_mapper = IDMapper()
        # Normalize enzyme names for matching
        self._enzyme_patterns = self._build_enzyme_patterns()

    def _build_enzyme_patterns(self) -> Dict[str, re.Pattern]:
        """Build regex patterns for matching enzyme names in KEGG text."""
        patterns = {}
        for enz in METABOLIZING_ENZYMES:
            # Match variations: CYP3A4, CYP 3A4, Cyp3a4, etc.
            # Also match full names like "Cytochrome P450 3A4"
            base = enz.upper()
            if base.startswith("CYP"):
                number = base[3:]
                pattern = re.compile(
                    rf"(?:CYP|Cytochrome\s+P[- ]?450)\s*{re.escape(number)}",
                    re.IGNORECASE
                )
            elif base.startswith("UGT"):
                number = base[3:]
                pattern = re.compile(
                    rf"(?:UGT|UDP[- ]?glucuronosyltransferase)\s*{re.escape(number)}",
                    re.IGNORECASE
                )
            else:
                pattern = re.compile(re.escape(enz), re.IGNORECASE)
            patterns[enz] = pattern
        return patterns

    def fetch_enzymes_for_kegg_id(self, kegg_drug_id: str) -> Set[str]:
        """
        Fetch metabolizing enzymes for a KEGG Drug entry.

        Returns set of enzyme names (from METABOLIZING_ENZYMES list).
        """
        cache_key = f"enzymes:{kegg_drug_id}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return set(cached)

        self.limiter.wait()
        # Determine prefix: D=drug, C=compound
        if kegg_drug_id.startswith("D"):
            prefix = "dr"
        elif kegg_drug_id.startswith("C"):
            prefix = "cpd"
        else:
            prefix = "dr"
        url = f"{KEGG_REST_BASE}/get/{prefix}:{kegg_drug_id}"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                logger.warning(f"KEGG fetch failed for {kegg_drug_id}: HTTP {resp.status_code}")
                return set()

            text = resp.text
            found_enzymes = set()

            # Search for enzyme mentions in the KEGG flat-file text
            # Focus on METABOLISM and INTERACTION sections
            for enz_name, pattern in self._enzyme_patterns.items():
                if pattern.search(text):
                    found_enzymes.add(enz_name)

            self.cache.set(cache_key, list(found_enzymes))
            return found_enzymes

        except Exception as e:
            logger.error(f"KEGG enzyme fetch error for {kegg_drug_id}: {e}")
            return set()

    def fetch_enzymes_for_cid(self, pubchem_cid: int) -> Set[str]:
        """Fetch metabolizing enzymes for a drug given its PubChem CID."""
        kegg_id = self.id_mapper.cid_to_kegg_drug(pubchem_cid)
        if not kegg_id:
            logger.debug(f"No KEGG Drug ID found for CID {pubchem_cid}")
            return set()
        return self.fetch_enzymes_for_kegg_id(kegg_id)

    def build_enzyme_matrix(self, cids: List[int]) -> pd.DataFrame:
        """
        Build a drug×enzyme binary matrix.

        Returns DataFrame with columns: pubchem_cid + one column per enzyme.
        """
        records = []
        for cid in tqdm(cids, desc="Fetching enzymes"):
            enzymes = self.fetch_enzymes_for_cid(cid)
            row = {"pubchem_cid": cid}
            for enz in METABOLIZING_ENZYMES:
                row[enz] = 1 if enz in enzymes else 0
            records.append(row)

        df = pd.DataFrame(records)
        return df

    def get_binary_vector(self, cid: int) -> np.ndarray:
        """
        Get a binary enzyme vector for a drug.

        Returns: numpy array of shape (len(METABOLIZING_ENZYMES),)
        """
        enzymes = self.fetch_enzymes_for_cid(cid)
        vector = np.array(
            [1 if enz in enzymes else 0 for enz in METABOLIZING_ENZYMES],
            dtype=np.int8
        )
        return vector


def run(cids: List[int]) -> pd.DataFrame:
    """Main entry point: fetch enzyme data for all CIDs and save."""
    fetcher = EnzymeFetcher()
    df = fetcher.build_enzyme_matrix(cids)
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved enzyme matrix ({len(df)} drugs × {len(METABOLIZING_ENZYMES)} enzymes) to {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run([2244, 3672, 4091])  # Aspirin, Ibuprofen, Metformin
    print(df)
