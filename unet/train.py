"""
Training script for U-Net on the ISBI 2012 EM segmentation dataset.

Optimizer follows the paper: SGD with a high momentum (0.99), chosen so
that many previously seen training samples continue to influence the
current optimization step -- important given the small batch size
(the paper effectively used batch size 1, since inputs are large tiles).
"""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from unet.model import UNet
from unet.dataset import ISBIDataset, train_val_split, default_paths
from unet.augment import Augment
from unet.losses import WeightedCrossEntropy
from unet.metrics import iou_score, dice_score


def parse_args():
    p = argparse.ArgumentParser(description="Train U-Net on ISBI 2012")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.99)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--log-csv", default="checkpoints/train_log.csv")
    p.add_argument("--device", default=_default_device())
    return p.parse_args()


def _default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(model, loader, device):
    model.eval()
    ious, dices = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            ious.append(iou_score(logits, labels))
            dices.append(dice_score(logits, labels))
    model.train()
    return sum(ious) / len(ious), sum(dices) / len(dices)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    image_path, label_path = default_paths(args.data_dir)
    train_idx, val_idx = train_val_split(val_fraction=args.val_fraction, seed=args.seed)

    train_ds = ISBIDataset(image_path, label_path, indices=train_idx, transform=Augment(seed=args.seed))
    val_ds = ISBIDataset(image_path, label_path, indices=val_idx, transform=None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    device = torch.device(args.device)
    model = UNet(in_channels=1, out_channels=2).to(device)
    criterion = WeightedCrossEntropy()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_iou", "val_dice", "seconds"])

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            model.train()
            epoch_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            epoch_loss /= len(train_loader)

            val_iou, val_dice = evaluate(model, val_loader, device)
            elapsed = time.time() - start
            print(f"epoch {epoch:3d} | loss {epoch_loss:.4f} | val_iou {val_iou:.4f} | val_dice {val_dice:.4f} | {elapsed:.1f}s")
            writer.writerow([epoch, epoch_loss, val_iou, val_dice, elapsed])
            f.flush()

            if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
                ckpt_path = ckpt_dir / f"unet_epoch{epoch}.pt"
                torch.save({"epoch": epoch, "model_state": model.state_dict(), "args": vars(args)}, ckpt_path)
                print(f"saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
