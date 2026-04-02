"""
inference.py — End-to-End Prediction on Novel Compounds.

This module answers the question: "How do I test a brand new drug?"
It loads the DGANet trained weights, takes a single SMILES string representing
a completely novel compound (not in SIDER), computes its multi-modal 
similarities against the exact training anchors, and predicts side effect probabilities.
"""

import os
import sys
import json
import torch
import pickle
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.stage1_knowledge_base.h_build_knowledge_base import KnowledgeBase
from src.stage2_similarity_engine.drug_vector_builder import DrugVectorBuilder
from src.stage4_dganet.model import DGANet
from src.stage6_validation.verifier import run_case_study

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def predict_novel_drug(drug_name: str, smiles: str, top_k: int = 10, verify_pubmed: bool = False):
    """
    Given a novel SMILES string, predicts its top ADRs using a trained DGANet.
    """
    logger.info("=" * 60)
    logger.info(f"Initiating Inference for Novel Compound: {drug_name}")
    logger.info("=" * 60)
    
    # 1. Load the check-pointed Reference Index (Ensures dimensions align identically with Training)
    ref_path = "models/reference_index.json"
    weights_path = "models/dganet_weights.pt"
    
    if not os.path.exists(ref_path) or not os.path.exists(weights_path):
        logger.error("Trained model weights or reference_index.json not found in /models.")
        logger.error("Please run `python src/stage6_validation/train.py` first.")
        return
        
    with open(ref_path, "r") as f:
        training_cids = json.load(f)["training_cids"]
        
    n_train = len(training_cids)
    logger.info(f"Loaded Reference Anchors: N={n_train}")
    
    # 2. Load Knowledge Base & Feature Builder
    kb = KnowledgeBase.load("data/processed/unified_kb.pkl")
    # Tell the builder to specifically evaluate only against the exact anchors DGANet learned
    builder = DrugVectorBuilder(kb, override_training_cids=training_cids)
    
    # 3. Compute V_drug for the novel SMILES
    logger.info(f"Computing Multidimensional Similarity Profile against {n_train} references...")
    dv = builder.build_vector(smiles)
    
    v_drug = torch.tensor([
        dv.sim_cs, dv.sim_tp, dv.sim_enz, dv.sim_path, dv.sim_cgi, dv.sim_ge
    ], dtype=torch.float32).unsqueeze(0).to(DEVICE) # Shape: [1, 6, N_train]
    
    # 4. Load ADR Semantic Textual Embeddings
    with open("data/processed/adr_embeddings.pkl", "rb") as f:
        adr_embeddings = pickle.load(f)
        
    all_adrs = list(adr_embeddings.keys())
    # Convert all 4,200+ ADR vectors into a massive batch Tensor to infer them all at once!
    v_side_batch = torch.stack([torch.tensor(emb, dtype=torch.float32) for emb in adr_embeddings.values()]).to(DEVICE)
    # Shape: [4251, 384]
    
    num_adrs = len(all_adrs)
    
    # 5. Broadcast Cartesian Cross
    # We duplicate the single drug feature across the Batch dimension to match the ADR count
    v_drug_batch = v_drug.expand(num_adrs, -1, -1) # Shape: [4251, 6, N_train]
    
    # Compute Cartesian tensor [Batch(4251), 6, N_train, 384]
    v_fcs_batch = torch.einsum('bcn,bd->bcnd', v_drug_batch, v_side_batch)
    
    # 6. Instantiate & Load the Model
    logger.info("Loading DGANet Weights...")
    model = DGANet(n_training=n_train).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model.eval()
    
    # 7. Infer Probabilities
    logger.info(f"Classifying {num_adrs} independent side effects in PyTorch...")
    with torch.no_grad():
        # DGANet outputs raw Logits
        logits = model(v_drug_batch, v_side_batch, v_fcs_batch)
        # Apply Sigmoid locally for strictly [0, 1] probability outputs
        probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()
        
    # 8. Rank and Display Results
    top_indices = np.argsort(probabilities)[::-1][:top_k]
    
    print("\n" + "="*50)
    print(f"[{drug_name}] TOP {top_k} PREDICTED SIDE EFFECTS:")
    print("="*50)
    
    predicted_adr_names = []
    
    for rank, idx in enumerate(top_indices, 1):
        adr_name = all_adrs[idx]
        prob = probabilities[idx] * 100.0
        predicted_adr_names.append(adr_name)
        print(f"{rank:2d}. {adr_name:50} | Confidence: {prob:>6.2f}%")
        
    print("="*50)
    
    # 9. (Optional) PubMed Validation
    if verify_pubmed:
        print("\nConnecting to NCBI PubMed for Live Verification...")
        run_case_study(drug_name, predicted_adr_names[:5]) # Verify top 5

if __name__ == "__main__":
    # Example execution testing a novel FDA drug (Sotorasib, approved 2021)
    # Not present in SIDER 4.1.
    SOTORASIB_SMILES = "CC1=C(C(=O)N(C1=O)C2=CC=CC(=C2F)C3=C(C=C(C=C3)C4=NNN=N4)F)N5CCN(CC5)C(=O)C=C"
    predict_novel_drug(drug_name="Sotorasib", smiles=SOTORASIB_SMILES, top_k=10, verify_pubmed=True)
