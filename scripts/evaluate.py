"""Compute IoU/Dice for a checkpoint on the validation split."""
import argparse

import torch
from torch.utils.data import DataLoader

from unet.model import UNet
from unet.dataset import ISBIDataset, train_val_split, default_paths
from unet.metrics import iou_score, dice_score


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate U-Net checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=_default_device())
    return p.parse_args()


def _default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = parse_args()
    device = torch.device(args.device)

    image_path, label_path = default_paths(args.data_dir)
    _, val_idx = train_val_split(val_fraction=args.val_fraction, seed=args.seed)
    val_ds = ISBIDataset(image_path, label_path, indices=val_idx, transform=None)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = UNet(in_channels=1, out_channels=2).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ious, dices = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            ious.append(iou_score(logits, labels))
            dices.append(dice_score(logits, labels))

    print(f"val IoU:  {sum(ious) / len(ious):.4f}")
    print(f"val Dice: {sum(dices) / len(dices):.4f}")


if __name__ == "__main__":
    main()
