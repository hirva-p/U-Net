"""Run inference on the labeled ISBI test set in
data/raw/unmodified-data/test/{imgs,labels} and save input/ground-truth/
prediction overlay panels, same format as scripts/infer.py but on the
true held-out test split rather than a validation split of the training data.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from unet.model import UNet
from unet.dataset import mirror_pad_to, center_crop_np, INPUT_SIZE, OUTPUT_SIZE


def parse_args():
    p = argparse.ArgumentParser(description="Run U-Net inference on the labeled ISBI test set")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test-dir", default="data/raw/unmodified-data/test")
    p.add_argument("--out-dir", default="checkpoints/test_predictions")
    p.add_argument("--num-images", type=int, default=6)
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

    img_dir = Path(args.test_dir) / "imgs"
    lbl_dir = Path(args.test_dir) / "labels"
    img_paths = sorted(img_dir.glob("*.png"))[:args.num_images]

    model = UNet(in_channels=1, out_channels=2).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for img_path in img_paths:
            lbl_path = lbl_dir / img_path.name
            image = np.array(Image.open(img_path)).astype(np.float32) / 255.0
            label = (np.array(Image.open(lbl_path)) > 127).astype(np.float32)

            padded = mirror_pad_to(image, INPUT_SIZE)
            label_cropped = center_crop_np(label, OUTPUT_SIZE)

            image_t = torch.from_numpy(padded).unsqueeze(0).unsqueeze(0).float().to(device)
            logits = model(image_t)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

            crop = (padded.shape[0] - pred.shape[0]) // 2
            image_crop = padded[crop:crop + pred.shape[0], crop:crop + pred.shape[1]]

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(image_crop, cmap="gray")
            axes[0].set_title("test input")
            axes[1].imshow(label_cropped, cmap="gray")
            axes[1].set_title("ground truth")
            axes[2].imshow(image_crop, cmap="gray")
            axes[2].contour(pred, colors="red", linewidths=0.8)
            axes[2].set_title("prediction overlay")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{img_path.stem}.png", dpi=150)
            plt.close(fig)

    print(f"saved {len(img_paths)} test overlays to {out_dir}")


if __name__ == "__main__":
    main()
