"""
verifier.py — Case Study Verifier connecting real-time DGANet predictions to PubMed Entrez.

Queries biomedical literature dynamically to calculate a 'Literature Support Score' 
for novel predictions that DGANet designates as high probability.
"""

from Bio import Entrez
import json
import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# To abide by NCBI requirements, always configure an email
Entrez.email = "dganet_validation_pipeline@example.com"

def query_pubmed_association(drug_name: str, adr_name: str) -> int:
    """
    Queries PubMed for co-occurrences of the Drug and Adverse Event.
    
    Args:
        drug_name: String name of the novel drug.
        adr_name: String name of the Side Effect.
        
    Returns:
        Integer hit count representing the 'Literature Support Score'.
    """
    # NCBI Entrez formatted search string focusing on Mesh terms OR Text Words
    search_term = f'("{drug_name}"[Mesh] OR "{drug_name}"[Text Word]) AND ("{adr_name}"[Mesh] OR "{adr_name}"[Text Word])'
    
    logger.info(f"Querying PubMed: {search_term}")
    
    try:
        # eSearch returns count metadata without downloading XML bodies
        handle = Entrez.esearch(db="pubmed", term=search_term, retmax=0)
        record = Entrez.read(handle)
        handle.close()
        
        hit_count = int(record["Count"])
        return hit_count
        
    except Exception as e:
        logger.error(f"PubMed API Error: {str(e)}")
        return 0

def run_case_study(drug_name: str, top_k_adrs: List[str]) -> Dict[str, int]:
    """
    Runs an automated case study across the top K predictions for a given drug.
    
    Returns a dictionary of {ADR_Name : Literature_Hit_Count}.
    """
    logger.info(f"--- Running Case Study for `{drug_name}` ---")
    results = {}
    
    for adr in top_k_adrs:
        score = query_pubmed_association(drug_name, adr)
        results[adr] = score
        logger.info(f" -> {adr}: {score} Publications Found.")
        
    return results

if __name__ == "__main__":
    # Example execution validating known Aspirin interactions
    test_drug = "Aspirin"
    test_predictions = [
        "Gastrointestinal Hemorrhage", # Extremely well documented
        "Reye Syndrome",               # Well documented pediatric mechanism
        "Spontaneous Human Combustion" # Absurd test case; should return 0
    ]
    
    print("\nExecuting Test Verification Protocol...")
    out = run_case_study(test_drug, test_predictions)
    
    print("\n--- Validation Results ---")
    for adr, hits in out.items():
        print(f"[{'VALIDATED' if hits > 5 else 'UNVERIFIED'}] {adr}: {hits} papers.")
