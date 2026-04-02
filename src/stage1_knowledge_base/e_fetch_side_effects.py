"""
e_fetch_side_effects.py — Fetch ground-truth side effects from SIDER 4.1.

Downloads and parses SIDER's meddra_all_se.tsv.gz to build a
drug×side_effect binary matrix using MedDRA Preferred Terms.

Produces: data/processed/drug_side_effects.csv
"""

import gzip
import logging
import requests
import pandas as pd
import numpy as np
from io import BytesIO
from typing import List, Dict, Optional, Set
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_RAW, DATA_PROCESSED, SIDER_DOWNLOAD_BASE, SIDER_FILES
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_side_effects.csv"
SE_COLUMNS_FILE = DATA_PROCESSED / "side_effect_columns.csv"


class SideEffectFetcher:
    """Download and parse SIDER 4.1 side effect data."""

    def __init__(self):
        self.cache = DiskCache("sider")
        self.raw_file = DATA_RAW / SIDER_FILES["side_effects"]

    def download_sider(self) -> Path:
        """Download the SIDER meddra_all_se.tsv.gz file if not present."""
        if self.raw_file.exists():
            logger.info(f"SIDER file already downloaded: {self.raw_file}")
            return self.raw_file

        url = f"{SIDER_DOWNLOAD_BASE}/{SIDER_FILES['side_effects']}"
        logger.info(f"Downloading SIDER from {url}...")

        try:
            resp = requests.get(url, timeout=120, stream=True)
            resp.raise_for_status()

            self.raw_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.raw_file, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)

            logger.info(f"Downloaded SIDER to {self.raw_file}")
            return self.raw_file

        except Exception as e:
            logger.error(f"SIDER download failed: {e}")
            raise

    def parse_sider(self) -> pd.DataFrame:
        """
        Parse the SIDER meddra_all_se.tsv.gz file.

        SIDER format (tab-separated, no header):
            col 0: STITCH flat CID (e.g., CID100000085)
            col 1: STITCH stereo CID (e.g., CIDs00000085)
            col 2: UMLS CUI for side effect label
            col 3: MedDRA concept type (LLT or PT)
            col 4: UMLS CUI for MedDRA term
            col 5: MedDRA side effect name

        We use only PT (Preferred Terms) rows.
        STITCH flat CIDs map to PubChem CIDs by removing the "CID1" prefix
        (the leading 1 is a flag, remaining digits are the CID).
        """
        cached = self.cache.get("parsed_sider")
        if cached is not None:
            return pd.DataFrame(cached)

        self.download_sider()

        logger.info("Parsing SIDER data...")
        records = []

        with gzip.open(self.raw_file, "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 6:
                    continue

                # Only use Preferred Terms (PT), not Lower-Level Terms (LLT)
                meddra_type = parts[3].strip()
                if meddra_type != "PT":
                    continue

                # Parse STITCH CID → PubChem CID
                stitch_flat = parts[0].strip()
                pubchem_cid = self._stitch_to_pubchem(stitch_flat)
                if pubchem_cid is None:
                    continue

                meddra_id = parts[4].strip()
                se_name = parts[5].strip()

                records.append({
                    "pubchem_cid": pubchem_cid,
                    "meddra_id": meddra_id,
                    "side_effect_name": se_name,
                })

        df = pd.DataFrame(records).drop_duplicates()
        self.cache.set("parsed_sider", df.to_dict("records"))
        logger.info(f"Parsed {len(df)} drug-side effect pairs "
                    f"({df['pubchem_cid'].nunique()} drugs, "
                    f"{df['meddra_id'].nunique()} side effects)")
        return df

    @staticmethod
    def _stitch_to_pubchem(stitch_id: str) -> Optional[int]:
        """
        Convert a STITCH flat compound ID to a PubChem CID.

        STITCH format: CID0XXXXXXXX or CID1XXXXXXXX
        - The first digit after 'CID' is a stereo flag (0=flat, 1=stereo)
        - Remaining digits are the PubChem CID with zero-padding
        """
        try:
            # Remove "CID" prefix and any 's' suffix
            numeric = stitch_id.replace("CID", "").replace("s", "").replace("m", "")
            # Remove the leading stereo flag digit
            if len(numeric) > 1:
                cid = int(numeric[1:])
                return cid if cid > 0 else None
            return None
        except (ValueError, IndexError):
            return None

    def get_side_effects_for_cid(self, pubchem_cid: int) -> Set[str]:
        """Get the set of MedDRA side effect IDs for a drug."""
        df = self.parse_sider()
        mask = df["pubchem_cid"] == pubchem_cid
        return set(df.loc[mask, "meddra_id"].tolist())

    def build_side_effect_matrix(self, cids: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Build a drug×side_effect binary matrix.

        If cids is None, uses all drugs in SIDER.
        """
        df = self.parse_sider()

        if cids is not None:
            df = df[df["pubchem_cid"].isin(cids)]

        # Create pivot table
        df["value"] = 1
        matrix = df.pivot_table(
            index="pubchem_cid",
            columns="meddra_id",
            values="value",
            fill_value=0,
            aggfunc="max",
        ).reset_index()

        return matrix

    def get_all_drug_cids(self) -> List[int]:
        """Get all PubChem CIDs present in SIDER."""
        df = self.parse_sider()
        return sorted(df["pubchem_cid"].unique().tolist())

    def get_all_side_effects(self) -> pd.DataFrame:
        """Get all unique side effects with their names."""
        df = self.parse_sider()
        se_df = df[["meddra_id", "side_effect_name"]].drop_duplicates()
        return se_df.sort_values("meddra_id").reset_index(drop=True)


def run(cids: Optional[List[int]] = None) -> pd.DataFrame:
    """Main entry point: download SIDER, parse, build matrix, save."""
    fetcher = SideEffectFetcher()
    df = fetcher.build_side_effect_matrix(cids)
    df.to_csv(OUTPUT_FILE, index=False)

    # Also save side-effect column definitions
    se_df = fetcher.get_all_side_effects()
    se_df.to_csv(SE_COLUMNS_FILE, index=False)

    logger.info(f"Saved side-effect matrix ({df.shape}) to {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run()
    print(f"Shape: {df.shape}")
    print(df.head())
