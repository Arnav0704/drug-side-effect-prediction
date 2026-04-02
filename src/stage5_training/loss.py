"""
loss.py — Implementation of the Zero-Label Prioritized Ranking (ZLPR) Loss.

ZLPR is designed for extreme positive sparsity. Instead of calculating absolute 
cross-entropy classification probabilities, it computes a relative ranking loss 
that pushes all Positive logits above a "zero" anchor margin, and all Negative 
logits below it.
"""

import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

class ZLPRLoss(nn.Module):
    """
    Zero-Label Prioritized Ranking Loss.
    
    Operates on a batch of unconstrained Logits. 
    It computes the global batch-level ranking, shifting the objective to 
    Global Calibration (as discussed with the WeightedRandomSampler requirement).
    """
    
    def __init__(self):
        super().__init__()
        logger.info("Initialized Zero-Label Prioritized Ranking (ZLPR) Loss")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute the ZLPR loss for a batch.
        
        Args:
            logits: Unbounded predictions from DGANet [Batch, 1] or [Batch]
            targets: Binary labels (0 or 1), same shape as logits.
            
        Returns:
            Scalar loss value for the batch.
        """
        # Ensure flat tensors
        logits = logits.view(-1)
        targets = targets.view(-1)
        
        # 1. Mask and isolate Positive/Negative Logits
        pos_mask = (targets == 1.0)
        neg_mask = (targets == 0.0)
        
        pos_logits = logits[pos_mask]
        neg_logits = logits[neg_mask]
        
        # Protect against batches lacking either positives or negatives.
        # Although a WeightedRandomSampler should prevent this, it's safe to handle gracefully.
        if len(pos_logits) == 0:
            # If no positives exist, just penalize the negatives heavily
            loss_pos = torch.tensor(0.0, device=logits.device, requires_grad=True)
        else:
            # log(1 + sum(exp(-pos_logits)))
            # = logsumexp([0, -pos_1, -pos_2, ...])
            zero_anchor = torch.zeros(1, device=logits.device)
            pos_concat = torch.cat([zero_anchor, -pos_logits])
            loss_pos = torch.logsumexp(pos_concat, dim=0)
            
        if len(neg_logits) == 0:
            loss_neg = torch.tensor(0.0, device=logits.device, requires_grad=True)
        else:
            # log(1 + sum(exp(neg_logits)))
            # = logsumexp([0, neg_1, neg_2, ...])
            zero_anchor = torch.zeros(1, device=logits.device)
            neg_concat = torch.cat([zero_anchor, neg_logits])
            loss_neg = torch.logsumexp(neg_concat, dim=0)
            
        # ZLPR Objective
        loss = loss_pos + loss_neg
        
        return loss
