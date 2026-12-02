"""Evaluate a trained checkpoint on the labeled ISBI test set found in
data/raw/unmodified-data/test/{imgs,labels} -- PNG pairs matching
test-volume.tif frame-for-frame, but (unlike the official ISBI release)
shipped with ground-truth labels, letting us compute true held-out test
metrics rather than only a self-made validation split of the training data.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from unet.model import UNet
from unet.dataset import mirror_pad_to, center_crop_np, INPUT_SIZE, OUTPUT_SIZE
from unet.metrics import iou_score, dice_score


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate U-Net on the labeled ISBI test set")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test-dir", default="data/raw/unmodified-data/test")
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
    img_paths = sorted(img_dir.glob("*.png"))

    model = UNet(in_channels=1, out_channels=2).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ious, dices = [], []
    with torch.no_grad():
        for img_path in img_paths:
            lbl_path = lbl_dir / img_path.name
            image = np.array(Image.open(img_path)).astype(np.float32) / 255.0
            label = (np.array(Image.open(lbl_path)) > 127).astype(np.int64)

            padded = mirror_pad_to(image, INPUT_SIZE)
            label_cropped = center_crop_np(label, OUTPUT_SIZE)

            image_t = torch.from_numpy(padded).unsqueeze(0).unsqueeze(0).float().to(device)
            label_t = torch.from_numpy(label_cropped).unsqueeze(0).long().to(device)

            logits = model(image_t)
            ious.append(iou_score(logits, label_t))
            dices.append(dice_score(logits, label_t))

    print(f"num test images: {len(img_paths)}")
    print(f"test IoU:  {sum(ious) / len(ious):.4f}")
    print(f"test Dice: {sum(dices) / len(dices):.4f}")


if __name__ == "__main__":
    main()
