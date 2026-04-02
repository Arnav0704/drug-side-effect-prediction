"""
optimizer.py — Configuring the Adam Optimizer and Learning Rate framework.

Provides standard setup for the DGANet parameters targeting steady-state
learning rates tailored to preventing gradient vanishing/explosion given
the highly heterogeneous linear & convolutional subnetworks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import logging

logger = logging.getLogger(__name__)

def configure_optimizer(model: nn.Module, lr: float = 0.0001) -> optim.Optimizer:
    """
    Spawns an Adam optimizer configured for the DGANet.
    
    Args:
        model: PyTorch DGANet architecture instance.
        lr: Target learning rate. Kept small (0.0001) by default to manage 
            feature-fusion gradients cleanly.
            
    Returns:
        torch.optim.Adam
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    logger.info(f"Configured Adam Optimizer [LR: {lr}, Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}]")
    return optimizer
