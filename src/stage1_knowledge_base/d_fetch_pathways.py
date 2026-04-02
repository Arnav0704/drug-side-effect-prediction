"""
d_fetch_pathways.py — Fetch pathway enrichment data from Reactome.

For each drug, submits its known targets to Reactome's Analysis Service
to compute pathway enrichment scores.

Produces: data/processed/drug_pathways.csv
"""

import logging
import requests
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_PROCESSED, REACTOME_ANALYSIS_API, TOP_N_PATHWAYS
from src.utils.rate_limiter import RateLimiter
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_pathways.csv"
PATHWAY_COLUMNS_FILE = DATA_PROCESSED / "pathway_columns.csv"


class PathwayFetcher:
    """Fetch pathway enrichment scores from Reactome for drug targets."""

    def __init__(self):
        self.cache = DiskCache("reactome_pathways")
        self.limiter = RateLimiter(requests_per_second=20)

    def enrich_gene_list(self, gene_symbols: List[str]) -> List[Dict]:
        """
        Submit a list of gene symbols to Reactome Analysis Service
        and return pathway enrichment results.

        Returns list of dicts: {pathway_id, pathway_name, p_value, fdr, entities_ratio}
        """
        if not gene_symbols:
            return []

        # Sort for cache consistency
        cache_key = f"enrichment:{','.join(sorted(gene_symbols))}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.limiter.wait()

        # Reactome expects newline-separated identifiers
        payload = "\n".join(gene_symbols)
        url = f"{REACTOME_ANALYSIS_API}/identifiers/?pageSize=500&page=1"

        try:
            resp = requests.post(
                url,
                data=payload,
                headers={"Content-Type": "text/plain"},
                timeout=60,
            )
            if resp.status_code != 200:
                logger.warning(f"Reactome enrichment failed: HTTP {resp.status_code}")
                return []

            data = resp.json()
            pathways = []
            for pw in data.get("pathways", []):
                pathways.append({
                    "pathway_id": pw.get("stId", ""),
                    "pathway_name": pw.get("name", ""),
                    "p_value": pw.get("entities", {}).get("pValue", 1.0),
                    "fdr": pw.get("entities", {}).get("fdr", 1.0),
                    "entities_found": pw.get("entities", {}).get("found", 0),
                    "entities_total": pw.get("entities", {}).get("total", 0),
                    "entities_ratio": pw.get("entities", {}).get("ratio", 0.0),
                })

            self.cache.set(cache_key, pathways)
            return pathways

        except Exception as e:
            logger.error(f"Reactome enrichment error: {e}")
            return []

    def compute_enrichment_vector(
        self,
        gene_symbols: List[str],
        pathway_ids: List[str],
    ) -> np.ndarray:
        """
        Compute a fixed-length pathway enrichment vector.

        Uses -log10(FDR) as the enrichment score.
        Pathways not found get score 0.

        Args:
            gene_symbols: list of gene symbols (drug targets)
            pathway_ids: ordered list of pathway IDs defining the feature space

        Returns:
            numpy array of shape (len(pathway_ids),)
        """
        results = self.enrich_gene_list(gene_symbols)

        # Build lookup: pathway_id → score
        scores = {}
        for pw in results:
            fdr = max(pw["fdr"], 1e-300)  # avoid log(0)
            scores[pw["pathway_id"]] = -np.log10(fdr)

        vector = np.array(
            [scores.get(pid, 0.0) for pid in pathway_ids],
            dtype=np.float32
        )
        return vector

    def build_pathway_matrix(
        self,
        drug_targets: Dict[int, List[str]],
    ) -> pd.DataFrame:
        """
        Build a drug×pathway enrichment matrix.

        Args:
            drug_targets: {pubchem_cid: [gene_symbol1, gene_symbol2, ...]}

        Returns:
            DataFrame with pubchem_cid + pathway columns
        """
        # First pass: collect all pathways across all drugs
        logger.info("Pass 1: Collecting all enriched pathways...")
        all_pathways = {}
        drug_results = {}

        for cid, genes in tqdm(drug_targets.items(), desc="Enriching pathways"):
            results = self.enrich_gene_list(genes)
            drug_results[cid] = results
            for pw in results:
                pid = pw["pathway_id"]
                if pid not in all_pathways:
                    all_pathways[pid] = pw["pathway_name"]

        # Select top N pathways by frequency
        pathway_frequency = {}
        for cid, results in drug_results.items():
            for pw in results:
                pid = pw["pathway_id"]
                if pw["fdr"] < 0.05:  # Only count significant enrichments
                    pathway_frequency[pid] = pathway_frequency.get(pid, 0) + 1

        top_pathways = sorted(pathway_frequency.keys(),
                              key=lambda x: pathway_frequency[x],
                              reverse=True)[:TOP_N_PATHWAYS]

        logger.info(f"Selected {len(top_pathways)} pathways for the feature space")

        # Save pathway column definitions
        pw_df = pd.DataFrame([
            {"pathway_id": pid, "pathway_name": all_pathways.get(pid, "")}
            for pid in top_pathways
        ])
        pw_df.to_csv(PATHWAY_COLUMNS_FILE, index=False)

        # Second pass: build matrix
        logger.info("Pass 2: Building enrichment matrix...")
        records = []
        for cid, results in drug_results.items():
            scores = {}
            for pw in results:
                fdr = max(pw["fdr"], 1e-300)
                scores[pw["pathway_id"]] = -np.log10(fdr)

            row = {"pubchem_cid": cid}
            for pid in top_pathways:
                row[pid] = scores.get(pid, 0.0)
            records.append(row)

        df = pd.DataFrame(records)
        return df


def run(drug_targets: Dict[int, List[str]]) -> pd.DataFrame:
    """Main entry point: build pathway matrix and save."""
    fetcher = PathwayFetcher()
    df = fetcher.build_pathway_matrix(drug_targets)
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved pathway matrix to {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Demo: dummy targets for Aspirin
    demo = {
        2244: ["PTGS1", "PTGS2", "ALOX5"],  # Aspirin targets
        3672: ["PTGS1", "PTGS2"],            # Ibuprofen targets
    }
    df = run(demo)
    print(df.head())
