"""
Dataset loader for the ISBI 2012 EM segmentation challenge, the same
dataset used in the original U-Net paper.

The raw images/labels are 512x512, but the network expects 572x572 input
and produces a 388x388 output. Two things bridge that gap, both described
in the paper:

1. Mirror (reflect) padding of the input image up to 572x572 -- this is
   the paper's "overlap-tile" strategy applied to a single full image
   rather than a grid of tiles.
2. Center-cropping the label mask down to 388x388 so it aligns with the
   valid-convolution output.
"""
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

INPUT_SIZE = 572
OUTPUT_SIZE = 388


def mirror_pad_to(image: np.ndarray, target_size: int) -> np.ndarray:
    h, w = image.shape[-2:]
    pad_h = target_size - h
    pad_w = target_size - w
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    return np.pad(image, ((top, bottom), (left, right)), mode="reflect")


def center_crop_np(mask: np.ndarray, target_size: int) -> np.ndarray:
    h, w = mask.shape[-2:]
    top = (h - target_size) // 2
    left = (w - target_size) // 2
    return mask[top:top + target_size, left:left + target_size]


class ISBIDataset(Dataset):
    """Loads the ISBI 2012 train-volume.tif / train-labels.tif stacks.

    Each is a 30-frame 512x512 grayscale tif. Labels are membrane masks
    (0 = membrane, 255 = cell interior in the raw files; normalized here
    to a {0, 1} foreground/background mask).
    """

    def __init__(self, image_path: str, label_path: str, indices=None, transform=None):
        images = tifffile.imread(image_path)   # (N, H, W)
        labels = tifffile.imread(label_path)   # (N, H, W)
        if indices is not None:
            images = images[indices]
            labels = labels[indices]
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].astype(np.float32) / 255.0
        label = (self.labels[idx] > 127).astype(np.float32)  # 1 = cell interior

        if self.transform is not None:
            image, label = self.transform(image, label)

        image = mirror_pad_to(image, INPUT_SIZE)
        label = center_crop_np(label, OUTPUT_SIZE)

        image_t = torch.from_numpy(image).unsqueeze(0).float()   # (1, 572, 572)
        label_t = torch.from_numpy(label).long()                 # (388, 388)
        return image_t, label_t


def train_val_split(num_frames: int = 30, val_fraction: float = 0.2, seed: int = 0):
    rng = np.random.RandomState(seed)
    indices = rng.permutation(num_frames)
    n_val = int(num_frames * val_fraction)
    val_indices = sorted(indices[:n_val].tolist())
    train_indices = sorted(indices[n_val:].tolist())
    return train_indices, val_indices


def default_paths(data_dir: str = "data/raw"):
    d = Path(data_dir)
    return str(d / "train-volume.tif"), str(d / "train-labels.tif")
