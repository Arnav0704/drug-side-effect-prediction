"""
dataset.py — PyTorch DataLoader and Leave-Drug-Out Splitter.

Implements the 90/10 split on exactly the Drug level (to enforce cold-start testing)
and builds the DGA_Dataset with on-the-fly Cartesian crossing and Weighted Random
Sampling to solve extreme ZLPR sparsity.
"""

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import random
import logging
from typing import List, Tuple, Dict
from src.stage1_knowledge_base.h_build_knowledge_base import KnowledgeBase
from src.stage2_similarity_engine.drug_vector_builder import DrugVectorBuilder

logger = logging.getLogger(__name__)

def split_drugs(kb: KnowledgeBase, train_ratio: float = 0.9, seed: int = 42) -> Tuple[List[int], List[int]]:
    """Splits the intersected drugs into 90% Training and 10% Testing."""
    random.seed(seed)
    all_cids = sorted(list(kb.intersected_drugs))
    random.shuffle(all_cids)
    
    split_idx = int(len(all_cids) * train_ratio)
    train_cids = all_cids[:split_idx]
    test_cids = all_cids[split_idx:]
    
    logger.info(f"Split {len(all_cids)} drugs -> {len(train_cids)} Train, {len(test_cids)} Test")
    return train_cids, test_cids


def generate_pairs(kb: KnowledgeBase, allowed_cids: List[int]) -> List[Tuple[int, str, float]]:
    """
    Generates (Drug, ADR, Label) pairs for the given set of drugs.
    Label is 1.0 if the drug causes the ADR according to SIDER, else 0.0.
    """
    pairs = []
    # Identify all possible ADRs across the entire KB (from SIDER ground truth)
    all_adrs = sorted(list(kb.se_df.columns))
    
    allowed_set = set(allowed_cids)
    num_pos = 0
    num_neg = 0
    
    for _, row in kb.se_df.iterrows():
        cid = int(row.name)  # row.name is typically the CID
        if cid in allowed_set:
            for adr in all_adrs:
                val = row[adr]
                label = 1.0 if val == 1 else 0.0
                pairs.append((cid, adr, label))
                if label == 1.0:
                    num_pos += 1
                else:
                    num_neg += 1
                    
    logger.info(f"Generated {len(pairs)} pairs for {len(allowed_cids)} drugs (Pos: {num_pos}, Neg: {num_neg})")
    return pairs


class DGA_Dataset(Dataset):
    """
    Dataset traversing (Drug, ADR) pairs. 
    Performs memory-efficient on-the-fly evaluation of the Cartesian Image.
    """
    def __init__(self, pairs: List[Tuple[int, str, float]], v_drug_map: Dict[int, torch.Tensor], v_side_map: Dict[str, torch.Tensor]):
        """
        Args:
            pairs: List of (cid, adr_name, label)
            v_drug_map: Dict mapping CID to its V_drug tensor shape [6, N_training]
            v_side_map: Dict mapping ADR name to its textual embedding tensor shape [384]
        """
        self.pairs = pairs
        self.v_drug_map = v_drug_map
        self.v_side_map = v_side_map
        
        # Filter pairs where ADR embedding might be missing
        self.valid_pairs = []
        for c, a, l in self.pairs:
            if c in self.v_drug_map and a in self.v_side_map:
                self.valid_pairs.append((c, a, l))
                
        if len(self.valid_pairs) < len(self.pairs):
            logger.warning(f"Dropped {len(self.pairs) - len(self.valid_pairs)} pairs due to missing embeddings.")
            
    def __len__(self):
        return len(self.valid_pairs)
        
    def __getitem__(self, idx):
        cid, adr, label = self.valid_pairs[idx]
        
        v_drug = self.v_drug_map[cid]     # [6, N_training]
        v_side = self.v_side_map[adr]     # [384]
        
        # On-the-fly Cartesian Crossing inside __getitem__ to save hundreds of GBs of RAM
        # v_drug: [6, N_training], v_side: [384] -> v_fcs: [6, N_training, 384]
        v_fcs = torch.einsum('cn,d->cnd', v_drug, v_side)
        
        target = torch.tensor([label], dtype=torch.float32)
        
        return v_drug, v_side, v_fcs, target


def create_weighted_dataloader(dataset: DGA_Dataset, batch_size: int = 64, pos_ratio: float = 0.25) -> DataLoader:
    """
    Returns a DataLoader enforcing the WeightedRandomSampler for ZLPR calibration.
    """
    labels = [pair[2] for pair in dataset.valid_pairs]
    num_pos = sum(labels)
    num_neg = len(labels) - num_pos
    
    # Calculate sampler weights to achieve the target positive ratio
    # If we want pos_ratio (e.g., 25%), Weight_pos * num_pos should relate to Weight_neg * num_neg
    # A standard approach is assigning weight = 1/count.
    
    if num_pos == 0 or num_neg == 0:
        logger.warning("Dataset lacks positive or negative samples. Reverting to standard sampling.")
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
    weight_pos = pos_ratio / num_pos
    weight_neg = (1.0 - pos_ratio) / num_neg
    
    sample_weights = [weight_pos if l == 1.0 else weight_neg for l in labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    logger.info(f"Created Weighted DataLoader (Batch: {batch_size}, Enforced Pos Ratio: {pos_ratio*100}%)")
    return loader
