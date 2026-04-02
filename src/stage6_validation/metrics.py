"""
metrics.py — Evaluation standards targeting highly sparse datasets.

Provides calculation wrappers for Area Under the Precision-Recall Curve (AUPRC),
which severely penalizes false positives unlike standard Accuracy.
"""

from sklearn.metrics import average_precision_score, precision_recall_curve
import numpy as np
import logging

logger = logging.getLogger(__name__)

def calculate_auprc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculates Area Under the Precision-Recall Curve (AUPRC).
    
    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted probabilities or uncalibrated logits.
                Since AUPRC only requires rankings, raw logits are perfectly acceptable.
                
    Returns:
        AUPRC Score float [0.0, 1.0]. 1.0 is a perfect ranking.
    """
    if len(np.unique(y_true)) < 2:
        logger.warning("AUPRC requires both Positive and Negative labels in the batch. Returning 0.0")
        return 0.0
        
    auprc = average_precision_score(y_true, y_pred)
    return float(auprc)
