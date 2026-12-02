import torch

from unet.model import UNet


def test_paper_input_output_shape():
    model = UNet(in_channels=1, out_channels=2)
    x = torch.randn(1, 1, 572, 572)
    y = model(x)
    assert y.shape == (1, 2, 388, 388)


def test_batch_dimension_preserved():
    model = UNet(in_channels=1, out_channels=2)
    x = torch.randn(4, 1, 572, 572)
    y = model(x)
    assert y.shape[0] == 4


def test_multiclass_output_channels():
    model = UNet(in_channels=1, out_channels=5)
    x = torch.randn(1, 1, 572, 572)
    y = model(x)
    assert y.shape[1] == 5
