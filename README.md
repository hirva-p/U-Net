# U-Net: from-scratch implementation

A PyTorch implementation of the original U-Net paper:

> Olaf Ronneberger, Philipp Fischer, Thomas Brox.
> ["U-Net: Convolutional Networks for Biomedical Image Segmentation"](https://arxiv.org/abs/1505.04597), MICCAI 2015.

Built to be architecturally and methodologically faithful to the paper rather than a "modernized" variant — the goal is to demonstrate understanding of the paper's actual design decisions, not just to get a good segmentation score. It's trained on the same dataset the paper used: the ISBI 2012 EM neuronal structures segmentation challenge.

## Why U-Net's design looks the way it does

**The problem.** Biomedical segmentation datasets are small (here, 30 labeled images) and need pixel-precise output. A classification-style CNN throws away spatial resolution as it goes deeper; U-Net's contribution is an architecture that recovers full resolution while still getting the multi-scale context of a deep network.

**Contracting + expanding path.** The network is a symmetric "U": a contracting path (repeated 3x3 conv + ReLU, then 2x2 max pool) that shrinks spatial size while doubling channel depth, mirrored by an expanding path that upsamples (2x2 transposed convolution) while halving channels back down. See [`unet/model.py`](unet/model.py).

**Skip connections.** Downsampling loses exact spatial location even as it gains semantic context. At each level, the expanding path concatenates the corresponding contracting-path feature map (`unet/model.py`'s `Up.forward`), so the decoder has access to both the coarse "what" and the fine-grained "where."

**Valid (unpadded) convolutions.** The paper deliberately does not pad its convolutions, so every 3x3 conv shrinks the feature map by 2 pixels per side. This avoids border artifacts from padding, but it means the encoder feature map at a given level is always *larger* than the decoder feature map it needs to be concatenated with — hence the `center_crop` helper in [`unet/model.py`](unet/model.py) that crops the skip connection down to match before concatenation. The full shape trace, matching Figure 1 of the paper, is:

| Stage | Op | Output shape |
|---|---|---|
| Input | — | 572×572×1 |
| Enc1 | conv×2 (valid), 1→64→64 | 568×568×64 |
| Pool1→Enc2 | maxpool, conv×2 64→128→128 | 280×280×128 |
| Pool2→Enc3 | maxpool, conv×2 128→256→256 | 136×136×256 |
| Pool3→Enc4 | maxpool, conv×2 256→512→512 | 64×64×512 |
| Pool4→Bottleneck | maxpool, conv×2 512→1024→1024 | 28×28×1024 |
| Up1 | up-conv→512, crop Enc4 64→56, concat, conv×2 | 52×52×512 |
| Up2 | up-conv→256, crop Enc3 136→104, concat, conv×2 | 100×100×256 |
| Up3 | up-conv→128, crop Enc2 280→200, concat, conv×2 | 196×196×128 |
| Up4 | up-conv→64, crop Enc1 568→392, concat, conv×2 | 388×388×64 |
| Output | 1×1 conv →2 classes | 388×388×2 |

Note the output (388×388) is smaller than the input (572×572) — a direct consequence of using valid convolutions throughout.

**Overlap-tile strategy / mirror padding.** Because the network's *effective* input tile (572×572) is larger than its output tile (388×388), running inference on a full image requires padding the border with a mirrored reflection of the image content, so the network has real (not zero) context to look at right up to the image edge. This is implemented as `mirror_pad_to` in [`unet/dataset.py`](unet/dataset.py). For images larger than one input tile, the paper tiles the image and stitches predictions — this repo implements the single-tile case (image ≤ input tile) since the ISBI images are 512×512, and documents the multi-tile extension as a stretch goal.

**Elastic deformation augmentation.** With only 30 training images, the paper leans heavily on data augmentation, specifically random elastic deformations, to teach the network invariance to realistic tissue deformation — this is called out as important for its low-data regime. Implemented in [`unet/augment.py`](unet/augment.py) via a smoothed random displacement field (Gaussian-filtered noise, sampled with bicubic/spline interpolation), following the Simard et al. 2003 method the paper cites.

**Weighted loss.** Membrane and cell-interior pixels are heavily imbalanced (roughly 1:2), so cross-entropy is weighted per-batch by inverse class frequency (`WeightedCrossEntropy` in [`unet/losses.py`](unet/losses.py)) rather than left unweighted.

**Optimizer.** SGD with momentum 0.99 (not Adam) — a high momentum was chosen by the paper's authors so that many previously seen training samples continue to influence the current update, compensating for an effective batch size of 1 (dictated by GPU memory for the large 572×572 tiles).

## Project layout

```
unet/
  model.py       U-Net architecture + center_crop
  dataset.py     ISBI tif loading, mirror padding, label cropping
  augment.py     elastic deformation, flips, rotations
  losses.py      inverse-class-frequency weighted cross-entropy
  metrics.py     IoU, Dice
  train.py       training loop
scripts/
  infer.py       run a checkpoint, save prediction overlays
  evaluate.py    IoU/Dice on the validation split
notebooks/
  inference_visualization.ipynb
tests/
  test_model_shapes.py   forward-pass shape matches paper exactly
  test_cropping.py       center_crop matches paper's crop amounts at every level
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

This repo trains on the ISBI 2012 EM segmentation challenge dataset (the same one used in the paper). It requires registration and isn't available as a simple download — see [`data/download.sh`](data/download.sh) for instructions. Place the three files in `data/raw/`:

```
data/raw/train-volume.tif
data/raw/train-labels.tif
data/raw/test-volume.tif
```

## Usage

```bash
# sanity-check the architecture (shapes only, no data needed)
pytest tests/

# train
python -m unet.train --epochs 50 --lr 1e-2 --momentum 0.99

# evaluate a checkpoint
python -m scripts.evaluate --checkpoint checkpoints/unet_epoch50.pt

# generate prediction overlay images
python -m scripts.infer --checkpoint checkpoints/unet_epoch50.pt
```

Or open `notebooks/inference_visualization.ipynb` for an interactive walkthrough.

## Results

Trained for 50 epochs (SGD, lr 1e-2, momentum 0.99, batch size 1) on 24 training / 6 validation images from the ISBI 2012 split.

| Split | IoU | Dice |
|---|---|---|
| Validation (6 images held out from the 30 labeled training frames) | 0.792 | 0.884 |
| **True test set** (30 images, `data/raw/unmodified-data/test/`) | **0.754** | **0.859** |

The official ISBI release ships `test-volume.tif` with no labels (they're withheld for the challenge's own evaluation server), so the validation split above is a held-out slice of the *training* data. `data/raw/unmodified-data/test/{imgs,labels}` provides the same 30 test-volume frames paired with real ground-truth labels, letting us compute a true held-out test score — consistent with (slightly below) the validation IoU, which is what you'd expect and is a reasonable sign against overfitting to the training split.

Sample predictions (input / ground truth / predicted contour overlay):

Validation split — `checkpoints/predictions/val_00.png`:
![sample validation prediction](checkpoints/predictions/val_00.png)

True test split — `checkpoints/test_predictions/frame_0001.png`:
![sample test prediction](checkpoints/test_predictions/frame_0001.png)

Reproduce with:
```bash
python -m unet.train --epochs 50 --device mps   # or cuda / cpu
python -m scripts.evaluate --checkpoint checkpoints/unet_epoch50.pt        # validation split
python -m scripts.infer --checkpoint checkpoints/unet_epoch50.pt           # validation overlays
python -m scripts.evaluate_test --checkpoint checkpoints/unet_epoch50.pt   # true test split
python -m scripts.infer_test --checkpoint checkpoints/unet_epoch50.pt      # test overlays
```

Notes: loss and IoU fluctuate noticeably epoch-to-epoch (e.g. 0.60–0.81 IoU in the last 10 epochs) — expected given the effective batch size of 1 and momentum 0.99, exactly the training instability trade-off the paper's optimizer choice accepts in exchange for using all available (very limited) training data per update. A learning-rate schedule or averaging the last few checkpoints would smooth this out further.

The paper itself reports different metrics for this dataset — warping error 0.0003529, Rand error 0.0382, pixel error 0.0611 — since the ISBI EM-segmentation challenge scores topological correctness (are cells correctly merged/split) rather than plain pixel overlap. IoU/Dice here aren't directly comparable to those numbers; the paper's own IoU figures (92% / 77.5%) come from a different dataset (the ISBI cell tracking challenge, PhC-U373/DIC-HeLa).
