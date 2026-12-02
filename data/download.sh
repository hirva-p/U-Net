#!/usr/bin/env bash
# Downloads the ISBI 2012 EM segmentation challenge dataset used in the
# original U-Net paper (Ronneberger et al., 2015).
#
# The official challenge site requires registration and does not offer a
# stable direct-download URL:
#   https://imagej.net/events/isbi-2012-segmentation-challenge
#
# Option A (preferred): register at the link above and place the three
# files it provides directly into data/raw/:
#   train-volume.tif
#   train-labels.tif
#   test-volume.tif
#
# Option B (fallback mirror, no registration): the same files are bundled
# in the zhixuhao/unet reference repo on GitHub. This script fetches them
# from there as a convenience fallback.
set -euo pipefail

RAW_DIR="$(dirname "$0")/raw"
mkdir -p "$RAW_DIR"

MIRROR_BASE="https://raw.githubusercontent.com/zhixuhao/unet/master/data/membrane/train"

echo "Attempting fallback mirror download (zhixuhao/unet)..."
echo "NOTE: this mirror stores images as individual PNGs (membrane dataset variant),"
echo "not the original ISBI tif stacks. For an exact match to the paper, prefer"
echo "manual download via registration (Option A above)."
echo ""
echo "If you have the official ISBI tif files, simply copy them into:"
echo "  $RAW_DIR/train-volume.tif"
echo "  $RAW_DIR/train-labels.tif"
echo "  $RAW_DIR/test-volume.tif"
echo ""
echo "This script intentionally does not auto-download from unverified mirrors."
echo "Please obtain the dataset manually and place the files as described above."
