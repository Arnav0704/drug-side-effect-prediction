"""
train.py — Validation Training Loop executing ZLPR ranking and Cold-Start Evaluation.

Orchestrates the creation of the Dual Linear and Convolutional architectures,
dynamically maps interactions, evaluates AUPRC, and checkpoints the model.
"""

import os
import sys
import pickle
import json
import torch
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.stage1_knowledge_base.h_build_knowledge_base import KnowledgeBase, load_knowledge_base
from src.stage2_similarity_engine.drug_vector_builder import DrugVectorBuilder
from src.stage4_dganet.model import DGANet
from src.stage5_training.loss import ZLPRLoss
from src.stage5_training.optimizer import configure_optimizer
from src.stage6_validation.dataset import split_drugs, generate_pairs, DGA_Dataset, create_weighted_dataloader
from src.stage6_validation.metrics import calculate_auprc
from torch.utils.data import DataLoader

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Constants
EPOCHS = 5
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_feature_maps(kb: KnowledgeBase, train_cids: list, all_cids: list):
    """Pre-computes V_drug and V_side tensors to prevent OOM errors during DataLoader."""
    builder = DrugVectorBuilder(kb, override_training_cids=train_cids)
    
    # 1. Compute V_drug for all cids (both train and test) exclusively against train_cids
    v_drug_map = {}
    logger.info(f"Extracting V_drug profiles against {len(train_cids)} training anchors...")
    for cid in tqdm(all_cids, desc="Precomputing V_drug"):
        smiles = kb.struct_df.loc[cid, 'SMILES']
        dv = builder.build_vector(smiles)
        
        # Stack into [6, N_train] tensor
        tensor = torch.tensor([
            dv.sim_cs, dv.sim_tp, dv.sim_enz, dv.sim_path, dv.sim_cgi, dv.sim_ge
        ], dtype=torch.float32)
        v_drug_map[cid] = tensor
        
    # 2. Extract V_side embeddings
    # with open("data/processed/adr_embeddings.pkl", "rb") as f:
    with open("/kaggle/working/drug-side-effect-prediction/data/processed/unified_kb.pkl", "rb") as f:
        adr_embeddings = pickle.load(f)
    v_side_map = {adr: torch.tensor(emb, dtype=torch.float32) for adr, emb in adr_embeddings.items()}
    
    return v_drug_map, v_side_map

def main():
    logger.info("Initializing Stage 6 Training Pipeline")
    kb = load_knowledge_base("data/processed/unified_kb.pkl")
    
    if len(kb.intersected_drugs) == 0:
        logger.error("KnowledgeBase is empty. Please run build-kb on a larger subset before training.")
        sys.exit(1)
        
    # 1. Splitting exactly at the drug boundary
    train_cids, test_cids = split_drugs(kb, train_ratio=0.9)
    all_cids = train_cids + test_cids
    
    # 2. Feature Caching
    v_drug_map, v_side_map = build_feature_maps(kb, train_cids, all_cids)
    
    # 3. Pair Generation
    train_pairs = generate_pairs(kb, train_cids)
    test_pairs = generate_pairs(kb, test_cids)
    
    # 4. DataLoaders
    # Use WeightedRandomSampler for training to enforce 25% Pos/75% Neg
    train_ds = DGA_Dataset(train_pairs, v_drug_map, v_side_map)
    train_loader = create_weighted_dataloader(train_ds, batch_size=BATCH_SIZE, pos_ratio=0.25)
    
    # Normal sequential loading for testing
    test_ds = DGA_Dataset(test_pairs, v_drug_map, v_side_map)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # 5. Architecture Initialization
    model = DGANet(n_training=len(train_cids)).to(DEVICE)
    optimizer = configure_optimizer(model)
    criterion = ZLPRLoss()
    
    # 6. Training Loop (Global Calibration)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        
        logger.info(f"--- Epoch {epoch}/{EPOCHS} ---")
        train_pbar = tqdm(train_loader, desc="Training")
        for v_d, v_s, v_f, labels in train_pbar:
            v_d, v_s, v_f, labels = v_d.to(DEVICE), v_s.to(DEVICE), v_f.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(v_d, v_s, v_f)
            
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            train_pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
        avg_loss = total_loss / len(train_loader)
        
        # 7. Evaluation (Cold-Start AUPRC)
        model.eval()
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for v_d, v_s, v_f, labels in tqdm(test_loader, desc="Testing"):
                v_d, v_s, v_f = v_d.to(DEVICE), v_s.to(DEVICE), v_f.to(DEVICE)
                logits = model(v_d, v_s, v_f)
                all_logits.extend(logits.cpu().numpy().flatten())
                all_labels.extend(labels.cpu().numpy().flatten())
                
        auprc = calculate_auprc(all_labels, all_logits)
        logger.info(f"Epoch {epoch} | ZLPR Loss: {avg_loss:.4f} | Validation AUPRC: {auprc:.4f}")
        
    # 8. Checkpoint Model & Structural Indices
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/dganet_weights.pt")
    
    with open("models/reference_index.json", "w") as f:
        json.dump({"training_cids": train_cids}, f, indent=2)
        
    logger.info("Training complete. Models and Anchor references saved securely to /models.")

if __name__ == "__main__":
    main()
