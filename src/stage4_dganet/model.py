"""
model.py — Definition of the DGANet (Drug-Gene-ADR Network) PyTorch Architecture.

Implements the multi-modal forward pass combining 1D similarity linear pathways
with 2D feature crossing convolutional networks.
"""

import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

class LinearBlock(nn.Module):
    """Reusable dense block with Batch Normalization, ReLU, and Dropout."""
    def __init__(self, in_features: int, out_features: int, dropout_rate: float = 0.4):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ConvBlock(nn.Module):
    """Reusable Conv2d block with Batch Normalization and ReLU."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class DGANet(nn.Module):
    """
    DGANet: Predicts ADR probability using parallel dense and spatial subnetworks.
    
    Args:
        n_training (int): Dynamic parameter tracking the number of drugs in the 
                          Knowledge Base ($N_{training}$). Essential for defining
                          the input layer dimensionality.
        dropout_rate (float): Regularization percentage (user defined 0.3 - 0.5).
        emb_drug_dim (int): Output size of the Drug Linear Subnetwork.
        emb_adr_dim (int): Output size of the ADR Linear Subnetwork.
        emb_cross_dim (int): Output dimensionality of the CNN branch.
    """
    
    def __init__(
        self, 
        n_training: int, 
        dropout_rate: float = 0.5,
        emb_drug_dim: int = 256,
        emb_adr_dim: int = 128,
        emb_cross_dim: int = 512
    ):
        super().__init__()
        # Validate input config
        if n_training <= 0:
            raise ValueError(f"DGANet requires n_training > 0, got {n_training}")
            
        logger.info(f"Initializing DGANet with N_training={n_training}, Dropout={dropout_rate}")
            
        self.n_training = n_training
        
        # ─── A1. Dual Linear Subnetwork: Drug Profile (LSN_drug) ───
        # Input: Flattened V_drug [Batch, 6 * N_training]
        v_drug_dim = 6 * n_training
        self.lsn_drug = nn.Sequential(
            LinearBlock(v_drug_dim, 1024, dropout_rate),
            LinearBlock(1024, 512, dropout_rate),
            LinearBlock(512, emb_drug_dim, dropout_rate)
        )
        
        # ─── A2. Dual Linear Subnetwork: ADR Semantic Vector (LSN_adr) ───
        # Input: V_side embedding [Batch, 384]
        v_side_dim = 384
        self.lsn_adr = nn.Sequential(
            LinearBlock(v_side_dim, 256, dropout_rate),
            LinearBlock(256, 256, dropout_rate),
            LinearBlock(256, emb_adr_dim, dropout_rate)
        )
        
        # ─── B. Convolutional Subnetwork (CSN) ───
        # Input: V_FCs Image [Batch, Channels=6, Height=N_training, Width=384]
        self.csn = nn.Sequential(
            # Layer 1
            ConvBlock(6, 32),
            nn.MaxPool2d(2, 2),
            # Layer 2
            ConvBlock(32, 64),
            nn.MaxPool2d(2, 2),
            # Layer 3
            ConvBlock(64, 128),
            nn.MaxPool2d(2, 2),
            # Layer 4
            ConvBlock(128, 128),
            nn.MaxPool2d(2, 2),
            # Layer 5
            ConvBlock(128, 256),
            nn.MaxPool2d(2, 2),
            # Layer 6
            ConvBlock(256, emb_cross_dim),  # Interleaved MaxPool is enough
            
            # Compress remaining spatial dimensions robustly regardless of starting N_training
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        
        # ─── C. Feature Fusion Classifier ───
        fusion_dim = emb_drug_dim + emb_adr_dim + emb_cross_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 1)
        )
        
    def forward(self, v_drug: torch.Tensor, v_side: torch.Tensor, v_fcs: torch.Tensor) -> torch.Tensor:
        """
        Multi-modal Forward Pass.
        
        Args:
            v_drug: 2D Tensor shape [Batch, 6 * N_training] or 3D [Batch, 6, N_training]
            v_side: 2D Tensor shape [Batch, 384]
            v_fcs: 4D Tensor shape [Batch, 6, N_training, 384]
            
        Returns:
            Probability tensor shape [Batch, 1]
        """
        # Ensure flat structures for Linear networks
        if v_drug.dim() > 2:
            v_drug = v_drug.view(v_drug.size(0), -1)
            
        # 1. Linear features
        emb_d = self.lsn_drug(v_drug)       # [B, 256]
        emb_a = self.lsn_adr(v_side)        # [B, 128]
        
        # 2. Convolutional spatial features
        emb_x = self.csn(v_fcs)             # [B, 512]
        
        # 3. Fusion
        z = torch.cat([emb_d, emb_a, emb_x], dim=1) # [B, 896]
        
        # 4. Predict
        out = self.classifier(z)            # [B, 1]
        
        return out
