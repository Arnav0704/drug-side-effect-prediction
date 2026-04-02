"""
b_fetch_targets.py — Fetch drug-target binding data from ChEMBL.

Uses direct REST API calls instead of the chembl_webresource_client library,
which is unreliable (slow, SSL errors, missing results). The approach:

1. Map PubChem CIDs → ChEMBL IDs via PubChem synonym service (much more
   reliable than InChIKey matching).
2. Batch-query ChEMBL REST API for binding activities.
3. Build binary drug×target matrix.

Produces: data/processed/drug_targets.csv
"""

import logging
import requests
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Set
from tqdm import tqdm
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED, ACTIVITY_THRESHOLD_UM, CHEMBL_API_BASE
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_targets.csv"

# ChEMBL REST API session with retry
_session = requests.Session()
_session.headers.update({"Accept": "application/json"})


class TargetFetcher:
    """Fetch drug-target binding data using direct ChEMBL REST API."""

    def __init__(self):
        self.cache = DiskCache("chembl_targets_v2")
        self.chembl_id_cache = DiskCache("cid_to_chembl_v2")

    # ── CID → ChEMBL ID (via PubChem synonyms) ──────────

    def cid_to_chembl_id(self, cid: int) -> Optional[str]:
        """
        Map PubChem CID → ChEMBL molecule ID using PubChem synonym service.

        This is far more reliable than InChIKey-based matching because PubChem
        directly stores ChEMBL cross-references in its synonym list.
        """
        cache_key = f"cid2chembl_v2:{cid}"
        cached = self.chembl_id_cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__NONE__" else None

        try:
            # PubChem stores ChEMBL IDs as synonyms
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
            resp = _session.get(url, timeout=30)

            if resp.status_code == 200:
                data = resp.json()
                synonyms = data.get("InformationList", {}).get("Information", [{}])[0].get("Synonym", [])

                # Find ChEMBL ID in synonyms
                for syn in synonyms:
                    if syn.startswith("CHEMBL") and syn[6:].isdigit():
                        self.chembl_id_cache.set(cache_key, syn)
                        return syn

            # If no ChEMBL synonym found, cache negative result
            self.chembl_id_cache.set(cache_key, "__NONE__")
            return None

        except Exception as e:
            logger.debug(f"PubChem synonym lookup failed for CID {cid}: {e}")
            return None

    # ── ChEMBL Activity Fetching (REST API) ──────────

    def _fetch_activities_rest(self, chembl_id: str) -> List[Dict]:
        """
        Fetch binding activities for a ChEMBL molecule using the REST API directly.

        Handles pagination automatically (ChEMBL pages at 20 results by default).
        """
        cache_key = f"activities_v2:{chembl_id}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        all_records = []
        offset = 0
        limit = 100  # Max per page

        while True:
            url = (
                f"{CHEMBL_API_BASE}/activity.json"
                f"?molecule_chembl_id={chembl_id}"
                f"&assay_type=B"   # Binding assays only
                f"&standard_type__in=IC50,Ki,Kd,EC50"
                f"&target_organism=Homo+sapiens"
                f"&limit={limit}&offset={offset}"
            )

            try:
                resp = _session.get(url, timeout=60)
                if resp.status_code != 200:
                    break

                data = resp.json()
                activities = data.get("activities", [])

                for act in activities:
                    val = act.get("standard_value")
                    if val is None:
                        continue
                    try:
                        value_nm = float(val)
                    except (ValueError, TypeError):
                        continue

                    value_um = value_nm / 1000.0  # nM → µM

                    all_records.append({
                        "target_chembl_id": act.get("target_chembl_id"),
                        "target_pref_name": act.get("target_pref_name"),
                        "standard_type": act.get("standard_type"),
                        "value_um": value_um,
                        "is_active": 1 if value_um <= ACTIVITY_THRESHOLD_UM else 0,
                    })

                # Check if more pages exist
                page_meta = data.get("page_meta", {})
                if page_meta.get("next"):
                    offset += limit
                    time.sleep(0.1)  # Be respectful
                else:
                    break

            except requests.exceptions.Timeout:
                logger.warning(f"Timeout fetching activities for {chembl_id} at offset {offset}")
                break
            except Exception as e:
                logger.warning(f"Error fetching activities for {chembl_id}: {e}")
                break

        self.cache.set(cache_key, all_records)
        return all_records

    # ── Gene Symbol Resolution ──────────

    def _resolve_gene_symbol(self, target_chembl_id: str) -> Optional[str]:
        """Resolve a ChEMBL target ID to a gene symbol via the REST API."""
        cache_key = f"target2gene_v2:{target_chembl_id}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__NONE__" else None

        try:
            url = f"{CHEMBL_API_BASE}/target/{target_chembl_id}.json"
            resp = _session.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                for comp in data.get("target_components", []):
                    for syn in comp.get("target_component_synonyms", []):
                        if syn.get("syn_type") == "GENE_SYMBOL":
                            gene = syn["component_synonym"]
                            self.cache.set(cache_key, gene)
                            return gene
                    # Fallback: use accession
                    accession = comp.get("accession")
                    if accession:
                        self.cache.set(cache_key, accession)
                        return accession
        except Exception as e:
            logger.debug(f"Gene symbol resolution failed for {target_chembl_id}: {e}")

        self.cache.set(cache_key, "__NONE__")
        return None

    # ── Public Interface ──────────

    def fetch_for_cid(self, pubchem_cid: int) -> List[Dict]:
        """Fetch targets for a drug given its PubChem CID."""
        chembl_id = self.cid_to_chembl_id(pubchem_cid)
        if not chembl_id:
            return []
        return self._fetch_activities_rest(chembl_id)

    def build_target_matrix(self, cids: List[int]) -> pd.DataFrame:
        """
        Build a drug×target binary activity matrix.

        Returns DataFrame with columns: pubchem_cid, target_chembl_id,
        target_name, gene_symbol, is_active
        """
        all_records = []
        seen_targets = {}  # cache target_chembl_id → gene_symbol
        mapped_count = 0
        unmapped_count = 0

        for cid in tqdm(cids, desc="Fetching targets"):
            chembl_id = self.cid_to_chembl_id(cid)
            if not chembl_id:
                unmapped_count += 1
                continue

            mapped_count += 1
            targets = self._fetch_activities_rest(chembl_id)

            for t in targets:
                if t["is_active"]:
                    target_id = t["target_chembl_id"]
                    # Resolve gene symbol (cached per target)
                    if target_id not in seen_targets:
                        gene = self._resolve_gene_symbol(target_id)
                        seen_targets[target_id] = gene
                    gene_symbol = seen_targets[target_id]

                    all_records.append({
                        "pubchem_cid": cid,
                        "target_chembl_id": target_id,
                        "target_name": t["target_pref_name"],
                        "gene_symbol": gene_symbol,
                        "is_active": 1,
                    })

        logger.info(f"ChEMBL ID mapping: {mapped_count} mapped, {unmapped_count} unmapped out of {len(cids)}")

        df = pd.DataFrame(all_records)
        if not df.empty:
            df = df.drop_duplicates(subset=["pubchem_cid", "target_chembl_id"])
        return df

    def get_binary_vector(self, cid: int, all_targets: List[str]) -> np.ndarray:
        """
        Get a binary target vector for a drug.

        Args:
            cid: PubChem CID
            all_targets: ordered list of all target ChEMBL IDs

        Returns:
            Binary numpy array of shape (len(all_targets),)
        """
        targets = self.fetch_for_cid(cid)
        active_targets = {t["target_chembl_id"] for t in targets if t["is_active"]}
        vector = np.array([1 if t in active_targets else 0 for t in all_targets], dtype=np.int8)
        return vector


def run(cids: List[int]) -> pd.DataFrame:
    """Main entry point: fetch targets for all CIDs and save."""
    fetcher = TargetFetcher()
    df = fetcher.build_target_matrix(cids)
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved {len(df)} drug-target pairs to {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Example with Aspirin (CID 2244) and Ibuprofen (CID 3672)
    df = run([2244, 3672])
    print(df)
