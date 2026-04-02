"""
Tests for Optimization & Loss Function (Stage 5)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stage5_training.loss import ZLPRLoss
import torch
import unittest

class TestZLPRLoss(unittest.TestCase):
    def test_zlpr_ranking(self):
        """Verifies ZLPR Loss correctly pushes pos/neg boundaries via ranking."""
        criterion = ZLPRLoss()
        
        # Scenario A: Perfect separation
        # Positives have logits = +10, Negatives have logits = -10
        logits_good = torch.tensor([[10.0], [9.5], [-10.0], [-11.0]])
        targets_good = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
        
        loss_good = criterion(logits_good, targets_good)
        
        # Scenario B: Reverse / Terrible prediction
        # Positives have logits = -10, Negatives have logits = +10
        logits_terrible = torch.tensor([[-10.0], [-9.5], [10.0], [11.0]])
        targets_terrible = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
        
        loss_bad = criterion(logits_terrible, targets_terrible)
        
        print(f"\n[Test] Perfect Score Loss: {loss_good.item():.4f}")
        print(f"[Test] Terrible Score Loss: {loss_bad.item():.4f}")
        
        # The terrible loss should be massively larger
        self.assertGreater(loss_bad.item(), loss_good.item() * 10, "ZLPR did not prioritize perfectly separated ranking!")

if __name__ == "__main__":
    unittest.main()
