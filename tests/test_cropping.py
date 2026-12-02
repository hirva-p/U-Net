import torch

from unet.model import center_crop

# (enc_size, target_size) pairs from the paper's architecture table
CROP_LEVELS = [
    (64, 56),   # Enc4 -> Up1
    (136, 104), # Enc3 -> Up2
    (280, 200), # Enc2 -> Up3
    (568, 392), # Enc1 -> Up4
]


def test_center_crop_dimensions():
    for enc_size, target_size in CROP_LEVELS:
        feature = torch.randn(1, 8, enc_size, enc_size)
        cropped = center_crop(feature, (target_size, target_size))
        assert cropped.shape[-2:] == (target_size, target_size)


def test_center_crop_is_centered():
    feature = torch.arange(10 * 10).reshape(1, 1, 10, 10).float()
    cropped = center_crop(feature, (4, 4))
    expected_top_left = feature[0, 0, 3, 3].item()
    assert cropped[0, 0, 0, 0].item() == expected_top_left
