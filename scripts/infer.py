"""Run inference with a trained checkpoint and save prediction overlays."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from unet.model import UNet
from unet.dataset import ISBIDataset, train_val_split, default_paths


def parse_args():
    p = argparse.ArgumentParser(description="Run U-Net inference and save overlays")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="checkpoints/predictions")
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

    model = UNet(in_channels=1, out_channels=2).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in range(len(val_ds)):
            image, label = val_ds[i]
            logits = model(image.unsqueeze(0).to(device))
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

            # crop input image the same way the target was cropped, for
            # a visually aligned overlay
            image_np = image.squeeze(0).numpy()
            crop = (image_np.shape[0] - pred.shape[0]) // 2
            image_crop = image_np[crop:crop + pred.shape[0], crop:crop + pred.shape[1]]

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(image_crop, cmap="gray")
            axes[0].set_title("input")
            axes[1].imshow(label.numpy(), cmap="gray")
            axes[1].set_title("ground truth")
            axes[2].imshow(image_crop, cmap="gray")
            axes[2].contour(pred, colors="red", linewidths=0.8)
            axes[2].set_title("prediction overlay")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"val_{i:02d}.png", dpi=150)
            plt.close(fig)

    print(f"saved {len(val_ds)} overlays to {out_dir}")


if __name__ == "__main__":
    main()
