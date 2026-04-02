"""
id_mapper.py — Cross-reference ID mapping between databases.

Maps between: PubChem CID, ChEMBL ID, KEGG Drug ID, CAS RN, InChIKey
Uses PubChem PUG REST, ChEMBL API, and KEGG conv API.
"""

import re
import requests
import logging
from typing import Optional, Dict, List

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import PUBCHEM_PUG_REST, CHEMBL_API_BASE, KEGG_REST_BASE
from src.utils.rate_limiter import RateLimiter
from src.utils.cache import DiskCache

logger = logging.getLogger(__name__)


class IDMapper:
    """Map identifiers across PubChem, ChEMBL, KEGG, and other databases."""

    def __init__(self):
        self.cache = DiskCache("id_mappings")
        self.pubchem_limiter = RateLimiter(requests_per_second=5)
        self.chembl_limiter = RateLimiter(requests_per_second=15)
        self.kegg_limiter = RateLimiter(requests_per_second=10)

    # ── PubChem CID from various inputs ──────────────

    def name_to_cid(self, drug_name: str) -> Optional[int]:
        """Resolve a drug name to a PubChem CID."""
        cache_key = f"name2cid:{drug_name}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.pubchem_limiter.wait()
        url = f"{PUBCHEM_PUG_REST}/compound/name/{requests.utils.quote(drug_name)}/cids/JSON"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                cid = data["IdentifierList"]["CID"][0]
                self.cache.set(cache_key, cid)
                return cid
            else:
                logger.warning(f"PubChem lookup failed for '{drug_name}': HTTP {resp.status_code}")
                return None
        except Exception as e:
            logger.error(f"PubChem lookup error for '{drug_name}': {e}")
            return None

    def smiles_to_cid(self, smiles: str) -> Optional[int]:
        """Resolve a SMILES string to a PubChem CID."""
        cache_key = f"smiles2cid:{smiles}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.pubchem_limiter.wait()
        url = f"{PUBCHEM_PUG_REST}/compound/smiles/cids/JSON"
        try:
            resp = requests.post(url, data={"smiles": smiles}, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                cid = data["IdentifierList"]["CID"][0]
                self.cache.set(cache_key, cid)
                return cid
            else:
                logger.warning(f"PubChem SMILES lookup failed: HTTP {resp.status_code}")
                return None
        except Exception as e:
            logger.error(f"PubChem SMILES lookup error: {e}")
            return None

    def cid_to_smiles(self, cid: int) -> Optional[str]:
        """Get canonical SMILES from a PubChem CID."""
        cache_key = f"cid2smiles:{cid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.pubchem_limiter.wait()
        url = f"{PUBCHEM_PUG_REST}/compound/cid/{cid}/property/CanonicalSMILES/JSON"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                smiles = data["PropertyTable"]["Properties"][0]["CanonicalSMILES"]
                self.cache.set(cache_key, smiles)
                return smiles
            return None
        except Exception as e:
            logger.error(f"CID→SMILES error for CID {cid}: {e}")
            return None

    # ── PubChem CID ↔ ChEMBL ID ─────────────────────

    def cid_to_inchikey(self, cid: int) -> Optional[str]:
        """Get InChIKey from a PubChem CID."""
        cache_key = f"cid2inchikey:{cid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.pubchem_limiter.wait()
        url = f"{PUBCHEM_PUG_REST}/compound/cid/{cid}/property/InChIKey/JSON"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                inchikey = data["PropertyTable"]["Properties"][0]["InChIKey"]
                self.cache.set(cache_key, inchikey)
                return inchikey
            return None
        except Exception as e:
            logger.error(f"CID→InChIKey error for CID {cid}: {e}")
            return None

    def inchikey_to_chembl_id(self, inchikey: str) -> Optional[str]:
        """Resolve an InChIKey to a ChEMBL molecule ID."""
        cache_key = f"inchikey2chembl:{inchikey}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.chembl_limiter.wait()
        url = f"{CHEMBL_API_BASE}/molecule.json?molecule_structures__standard_inchi_key={inchikey}"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                molecules = data.get("molecules", [])
                if molecules:
                    chembl_id = molecules[0]["molecule_chembl_id"]
                    self.cache.set(cache_key, chembl_id)
                    return chembl_id
            return None
        except Exception as e:
            logger.error(f"InChIKey→ChEMBL error for {inchikey}: {e}")
            return None

    def _chembl_search_by_name(self, drug_name: str) -> Optional[str]:
        """Fallback: search ChEMBL by drug preferred name."""
        cache_key = f"chembl_name:{drug_name}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.chembl_limiter.wait()
        url = f"{CHEMBL_API_BASE}/molecule/search.json?q={requests.utils.quote(drug_name)}"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                molecules = data.get("molecules", [])
                if molecules:
                    chembl_id = molecules[0]["molecule_chembl_id"]
                    self.cache.set(cache_key, chembl_id)
                    return chembl_id
            return None
        except Exception as e:
            logger.debug(f"ChEMBL name search failed for '{drug_name}': {e}")
            return None

    def cid_to_chembl_id(self, cid: int) -> Optional[str]:
        """
        Map PubChem CID → ChEMBL molecule ID.

        Tries three strategies in order:
        1. InChIKey matching
        2. PubChem synonym lookup (most reliable — PubChem stores ChEMBL xrefs)
        3. Name-based ChEMBL search
        """
        # Primary: via InChIKey
        inchikey = self.cid_to_inchikey(cid)
        if inchikey:
            chembl_id = self.inchikey_to_chembl_id(inchikey)
            if chembl_id:
                return chembl_id

        # Secondary: via PubChem synonyms (ChEMBL IDs are stored as synonyms)
        chembl_id = self._cid_to_chembl_via_synonyms(cid)
        if chembl_id:
            return chembl_id

        # Tertiary: get the drug name from PubChem and search ChEMBL
        drug_name = self._cid_to_name(cid)
        if drug_name:
            chembl_id = self._chembl_search_by_name(drug_name)
            if chembl_id:
                return chembl_id

        return None

    def _cid_to_chembl_via_synonyms(self, cid: int) -> Optional[str]:
        """Look up ChEMBL ID from PubChem's synonym list (very reliable)."""
        cache_key = f"cid2chembl_syn:{cid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__NONE__" else None

        self.pubchem_limiter.wait()
        url = f"{PUBCHEM_PUG_REST}/compound/cid/{cid}/synonyms/JSON"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                synonyms = data.get("InformationList", {}).get("Information", [{}])[0].get("Synonym", [])
                for syn in synonyms:
                    if syn.startswith("CHEMBL") and syn[6:].isdigit():
                        self.cache.set(cache_key, syn)
                        return syn
        except Exception as e:
            logger.debug(f"PubChem synonym lookup failed for CID {cid}: {e}")

        self.cache.set(cache_key, "__NONE__")
        return None

    def _cid_to_name(self, cid: int) -> Optional[str]:
        """Get preferred drug name from PubChem CID."""
        cache_key = f"cid2name:{cid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.pubchem_limiter.wait()
        url = f"{PUBCHEM_PUG_REST}/compound/cid/{cid}/property/IUPACName,Title/JSON"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                props = data["PropertyTable"]["Properties"][0]
                # 'Title' is the PubChem preferred name (usually the drug name)
                name = props.get("Title") or props.get("IUPACName")
                if name:
                    # Clean up the name for better matching (e.g. 'Ibuprofen, (+-)-' -> 'Ibuprofen')
                    name = name.split(",")[0].split("(")[0].strip()
                    self.cache.set(cache_key, name)
                    return name
            return None
        except Exception as e:
            logger.debug(f"CID→Name error for CID {cid}: {e}")
            return None

    # ── PubChem CID ↔ KEGG Drug ID ──────────────────

    def cid_to_kegg_drug(self, cid: int) -> Optional[str]:
        """
        Map PubChem CID to KEGG Drug ID.

        Strategy:
        1. Get the drug name from PubChem
        2. Use KEGG 'find' API to search by name
        3. Return the first KEGG Drug ID (Dxxxxx) match
        """
        cache_key = f"cid2kegg_v3:{cid}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        # Get the drug name from PubChem
        drug_name = self._cid_to_name(cid)
        if not drug_name:
            return None

        # Search KEGG Drug by name
        kegg_id = self._kegg_find_drug(drug_name)
        if kegg_id:
            self.cache.set(cache_key, kegg_id)
            return kegg_id

        return None

    def _kegg_find_drug(self, drug_name: str) -> Optional[str]:
        """
        Search KEGG Drug database by name using the find API.

        Returns the first matching KEGG Drug ID (Dxxxxx) or None.
        """
        cache_key = f"kegg_find:{drug_name.lower()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.kegg_limiter.wait()
        url = f"{KEGG_REST_BASE}/find/drug/{requests.utils.quote(drug_name)}"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and resp.text.strip():
                # Response format: "dr:D00109\tAspirin (JP18/USP); ...\n"
                # Take the first result
                for line in resp.text.strip().split("\n"):
                    parts = line.strip().split("\t")
                    if len(parts) >= 1:
                        kegg_entry = parts[0].replace("dr:", "").strip()
                        if re.match(r'^D\d{5}$', kegg_entry):
                            self.cache.set(cache_key, kegg_entry)
                            return kegg_entry
            return None
        except Exception as e:
            logger.debug(f"KEGG find error for '{drug_name}': {e}")
            return None

    # ── ChEMBL Target → Gene Symbol ──────────────────

    def chembl_target_to_gene_symbol(self, target_chembl_id: str) -> Optional[str]:
        """
        Resolve a ChEMBL target ID to a gene symbol via the targets API.

        Returns the gene symbol (e.g., 'PTGS2') or None.
        """
        cache_key = f"target2gene:{target_chembl_id}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.chembl_limiter.wait()
        url = f"{CHEMBL_API_BASE}/target/{target_chembl_id}.json"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                # Try to get gene symbol from target_components
                components = data.get("target_components", [])
                for comp in components:
                    # Get gene symbol from target_component_synonyms
                    for syn in comp.get("target_component_synonyms", []):
                        if syn.get("syn_type") == "GENE_SYMBOL":
                            gene = syn["component_synonym"]
                            self.cache.set(cache_key, gene)
                            return gene
                    # Fallback: use the accession as a proxy
                    accession = comp.get("accession")
                    if accession:
                        self.cache.set(cache_key, accession)
                        return accession
            return None
        except Exception as e:
            logger.debug(f"ChEMBL target→gene error for {target_chembl_id}: {e}")
            return None

    # ── Batch operations ─────────────────────────────

    def batch_map_cids(self, cids: List[int]) -> Dict[int, Dict[str, Optional[str]]]:
        """
        Map a list of PubChem CIDs to all available database IDs.

        Returns: {cid: {"smiles": ..., "inchikey": ..., "chembl_id": ..., "kegg_id": ...}}
        """
        results = {}
        for cid in cids:
            results[cid] = {
                "smiles": self.cid_to_smiles(cid),
                "inchikey": self.cid_to_inchikey(cid),
                "chembl_id": self.cid_to_chembl_id(cid),
                "kegg_id": self.cid_to_kegg_drug(cid),
            }
        return results
