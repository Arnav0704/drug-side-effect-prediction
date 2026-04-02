"""
Tests for DGANet Architecture (Stage 4)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stage4_dganet.model import DGANet
import torch
import unittest

class TestDGANet(unittest.TestCase):
    def test_forward_pass_dimensions(self):
        """Verifies PyTorch DGANet architecture matches exact shapes."""
        BATCH_SIZE = 4
        N_TRAIN = 940
        D_EMBED = 384
        
        # 1. Initialize Network
        model = DGANet(n_training=N_TRAIN, dropout_rate=0.4)
        model.eval() # Prevent batchnorm errors on small dummy batch
        
        # 2. Mock Tensors
        # v_drug: [B, Channels, N_train] -> [4, 6, 940]
        v_drug = torch.randn(BATCH_SIZE, 6, N_TRAIN)
        
        # v_side: [B, D_embed] -> [4, 384]
        v_side = torch.randn(BATCH_SIZE, D_EMBED)
        
        # v_fcs: [B, Channels, N_train, D_embed] -> [4, 6, 940, 384]
        v_fcs = torch.randn(BATCH_SIZE, 6, N_TRAIN, D_EMBED)
        
        # 3. Predict Probability
        with torch.no_grad():
            preds = model(v_drug, v_side, v_fcs)
            
        # 4. Verify Output Shape
        self.assertEqual(preds.shape, (BATCH_SIZE, 1), "Output should be shape [Batch, 1]")
        
        # 5. Verify constraints
        self.assertTrue((preds >= 0.0).all() and (preds <= 1.0).all(), "Sigmoid outputs must be [0, 1]")
        
        print(f"\nDGANet Forward Pass SUCCESS.")
        print(f"Test Batch Size:     {BATCH_SIZE}")
        print(f"Output Matrix Shape: {list(preds.shape)}")

if __name__ == "__main__":
    unittest.main()
