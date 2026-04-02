"""
f_fetch_chem_gene.py — Fetch chemical-gene interaction data from CTD.

Downloads CTD_chem_gene_ixns.tsv.gz and builds a binary gene-interaction 
vector per drug.

Produces: data/processed/drug_chem_gene.csv
"""

import gzip
import logging
import requests
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Set
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import DATA_RAW, DATA_PROCESSED, CTD_DOWNLOAD_BASE, CTD_FILES
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)

OUTPUT_FILE = DATA_PROCESSED / "drug_chem_gene.csv"
GENE_COLUMNS_FILE = DATA_PROCESSED / "chem_gene_columns.csv"


class ChemGeneFetcher:
    """Download and parse CTD chemical-gene interaction data."""

    def __init__(self):
        self.cache = DiskCache("ctd_chem_gene")
        self.raw_file = DATA_RAW / CTD_FILES["chem_gene"]

    def download_ctd(self) -> Path:
        """Download CTD chemical-gene interactions file if not present or corrupted."""
        if self.raw_file.exists():
            # Verify file integrity by attempting to read the gzip
            if self._verify_gzip(self.raw_file):
                logger.info(f"CTD file already downloaded: {self.raw_file}")
                return self.raw_file
            else:
                logger.warning(f"CTD file is corrupted, re-downloading: {self.raw_file}")
                self.raw_file.unlink()

        url = f"{CTD_DOWNLOAD_BASE}/{CTD_FILES['chem_gene']}"
        logger.info(f"Downloading CTD from {url}...")

        try:
            resp = requests.get(url, timeout=600, stream=True)
            resp.raise_for_status()

            self.raw_file.parent.mkdir(parents=True, exist_ok=True)

            # Download to a temp file first, then rename (atomic-ish)
            temp_file = self.raw_file.with_suffix(".tmp")
            total_size = int(resp.headers.get("content-length", 0))
            downloaded = 0

            with open(temp_file, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
                    downloaded += len(chunk)

            # Verify the downloaded file
            if self._verify_gzip(temp_file):
                temp_file.rename(self.raw_file)
                logger.info(f"Downloaded CTD to {self.raw_file} ({downloaded / 1048576:.1f} MB)")
                return self.raw_file
            else:
                temp_file.unlink(missing_ok=True)
                raise RuntimeError("Downloaded CTD file failed integrity check")

        except Exception as e:
            # Clean up partial downloads
            temp_file = self.raw_file.with_suffix(".tmp")
            temp_file.unlink(missing_ok=True)
            logger.error(f"CTD download failed: {e}")
            raise

    @staticmethod
    def _verify_gzip(path: Path) -> bool:
        """Verify a gzip file can be fully decompressed."""
        try:
            with gzip.open(path, "rb") as f:
                # Read through the entire file to check integrity
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
            return True
        except (EOFError, gzip.BadGzipFile, OSError):
            return False

    def parse_ctd(self) -> pd.DataFrame:
        """
        Parse CTD chemical-gene interactions file.

        CTD TSV format (comment lines start with '#'):
            ChemicalName, ChemicalID (MeSH), CasRN, GeneSymbol, GeneID,
            GeneForms, Organism, OrganismID, Interaction, InteractionActions,
            PubMedIDs

        We filter for Homo sapiens (OrganismID = 9606).
        We map chemicals to PubChem CIDs using the CasRN.
        """
        cached = self.cache.get("parsed_ctd")
        if cached is not None:
            return pd.DataFrame(cached)

        self.download_ctd()

        logger.info("Parsing CTD chemical-gene interactions (this may take a few minutes)...")

        records = []
        with gzip.open(self.raw_file, "rt", encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 8:
                    continue

                organism_id = parts[7].strip()
                # Filter for human only
                if organism_id != "9606":
                    continue

                chemical_name = parts[0].strip()
                mesh_id = parts[1].strip()
                cas_rn = parts[2].strip() if len(parts) > 2 else ""
                gene_symbol = parts[3].strip()
                gene_id = parts[4].strip()

                records.append({
                    "chemical_name": chemical_name,
                    "mesh_id": mesh_id,
                    "cas_rn": cas_rn,
                    "gene_symbol": gene_symbol,
                    "gene_id": gene_id,
                })

        df = pd.DataFrame(records)
        if not df.empty:
            df = df.drop_duplicates(subset=["mesh_id", "gene_symbol"])

        logger.info(f"Parsed {len(df)} human chemical-gene interactions "
                    f"({df['mesh_id'].nunique()} chemicals, "
                    f"{df['gene_symbol'].nunique()} genes)")

        self.cache.set("parsed_ctd", df.to_dict("records"))
        return df

    def build_mesh_to_cid_mapping(self, cids: List[int]) -> Dict[str, int]:
        """
        Build a MeSH ID → PubChem CID mapping.

        Strategy:
        1. Get drug names from PubChem for each CID
        2. Parse CTD to get chemical_name → mesh_id mapping
        3. Match by name (case-insensitive) — this is far more reliable
           than the RegistryID approach which missed ~99% of drugs
        4. Also try PubChem synonym lookup for MeSH supplementary concept IDs
        """
        from src.utils.rate_limiter import RateLimiter
        import requests as req

        cache_key = "mesh_to_cid_map_v3"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        limiter = RateLimiter(requests_per_second=5)
        mapping = {}

        # Step 1: Parse CTD to get name→mesh mapping
        ctd_df = self.parse_ctd()
        ctd_name_to_mesh = {}
        for _, row in ctd_df.drop_duplicates(subset=["mesh_id"]).iterrows():
            name_lower = row["chemical_name"].lower().strip()
            ctd_name_to_mesh[name_lower] = row["mesh_id"]

        logger.info(f"CTD has {len(ctd_name_to_mesh)} unique chemical names")

        # Step 2: For each CID, get drug names from PubChem and match
        matched = 0
        for cid in tqdm(cids, desc="Building MeSH→CID mapping"):
            limiter.wait()
            try:
                # Get synonyms from PubChem (includes drug names AND MeSH IDs)
                url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
                resp = req.get(url, timeout=30)
                if resp.status_code != 200:
                    continue

                data = resp.json()
                synonyms = (data.get("InformationList", {})
                           .get("Information", [{}])[0]
                           .get("Synonym", []))

                # Try to match any synonym against CTD chemical names
                found = False
                for syn in synonyms:
                    syn_lower = syn.lower().strip()
                    if syn_lower in ctd_name_to_mesh:
                        mesh_id = ctd_name_to_mesh[syn_lower]
                        mapping[mesh_id] = cid
                        matched += 1
                        found = True
                        break

                # If name matching failed, check if any synonym IS a MeSH ID
                if not found:
                    for syn in synonyms:
                        syn_clean = syn.strip()
                        if (syn_clean.startswith(("D", "C")) and
                            len(syn_clean) >= 4 and syn_clean[1:].isdigit()):
                            mapping[syn_clean] = cid
                            matched += 1
                            break

            except Exception:
                continue

        self.cache.set(cache_key, mapping)
        logger.info(f"Built MeSH→CID mapping: {len(mapping)} entries (matched {matched}/{len(cids)} CIDs)")
        return mapping

    def build_chem_gene_matrix(self, cids: List[int]) -> pd.DataFrame:
        """
        Build a drug×gene interaction binary matrix.

        Args:
            cids: list of PubChem CIDs for which to build the matrix

        Returns:
            DataFrame with pubchem_cid + gene columns
        """
        df = self.parse_ctd()
        mesh_to_cid = self.build_mesh_to_cid_mapping(cids)

        # Map MeSH IDs to CIDs
        df["pubchem_cid"] = df["mesh_id"].map(mesh_to_cid)
        df = df.dropna(subset=["pubchem_cid"])
        df["pubchem_cid"] = df["pubchem_cid"].astype(int)

        # Filter to requested CIDs
        df = df[df["pubchem_cid"].isin(cids)]

        if df.empty:
            logger.warning("No CTD interactions found for the given CIDs")
            return pd.DataFrame(columns=["pubchem_cid"])

        # Get top genes by frequency (for manageable feature space)
        gene_counts = df["gene_symbol"].value_counts()
        top_genes = gene_counts.head(500).index.tolist()

        df_filtered = df[df["gene_symbol"].isin(top_genes)]

        # Create pivot table
        df_filtered = df_filtered.assign(value=1)
        matrix = df_filtered.pivot_table(
            index="pubchem_cid",
            columns="gene_symbol",
            values="value",
            fill_value=0,
            aggfunc="max",
        ).reset_index()

        # Save gene column definitions
        gene_df = pd.DataFrame({"gene_symbol": top_genes})
        gene_df.to_csv(GENE_COLUMNS_FILE, index=False)

        return matrix

    def get_gene_vector(self, cid: int, all_genes: List[str], ctd_df: pd.DataFrame) -> np.ndarray:
        """Get a binary gene-interaction vector for a drug."""
        drug_genes = set(ctd_df.loc[ctd_df["pubchem_cid"] == cid, "gene_symbol"].tolist())
        vector = np.array([1 if g in drug_genes else 0 for g in all_genes], dtype=np.int8)
        return vector


def run(cids: List[int]) -> pd.DataFrame:
    """Main entry point: download CTD, parse, build matrix, save."""
    fetcher = ChemGeneFetcher()
    df = fetcher.build_chem_gene_matrix(cids)
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved chem-gene matrix ({df.shape}) to {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run([2244, 3672, 4091])
    print(f"Shape: {df.shape}")
    print(df.head())
