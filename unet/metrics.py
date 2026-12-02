"""IoU and Dice metrics for binary segmentation evaluation."""
import torch


def _binarize_preds(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits, dim=1)  # (B, H, W)


def iou_score(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> float:
    preds = _binarize_preds(logits)
    intersection = ((preds == 1) & (targets == 1)).sum().float()
    union = ((preds == 1) | (targets == 1)).sum().float()
    return ((intersection + eps) / (union + eps)).item()


def dice_score(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> float:
    preds = _binarize_preds(logits)
    intersection = ((preds == 1) & (targets == 1)).sum().float()
    total = (preds == 1).sum().float() + (targets == 1).sum().float()
    return ((2 * intersection + eps) / (total + eps)).item()


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Differentiable soft Dice, usable as an auxiliary training loss."""
    probs = torch.softmax(logits, dim=1)[:, 1]
    targets_f = (targets == 1).float()
    intersection = (probs * targets_f).sum()
    total = probs.sum() + targets_f.sum()
    return 1 - (2 * intersection + eps) / (total + eps)
