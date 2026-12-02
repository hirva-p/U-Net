"""
Loss functions.

Per-pixel cross-entropy with inverse-class-frequency weights, to
counteract the heavy class imbalance between membrane and cell-interior
pixels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCrossEntropy(nn.Module):
    """Cross-entropy with per-batch inverse-class-frequency weights."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            class_counts = torch.bincount(targets.flatten(), minlength=2).float()
            class_counts = torch.clamp(class_counts, min=1.0)
            weights = class_counts.sum() / (2.0 * class_counts)
        return F.cross_entropy(logits, targets, weight=weights.to(logits.device))
