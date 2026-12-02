"""
U-Net architecture, faithful to Ronneberger, Fischer, Brox (2015):
"U-Net: Convolutional Networks for Biomedical Image Segmentation"
https://arxiv.org/abs/1505.04597

Design choices matching the paper:
- 3x3 "valid" (unpadded) convolutions everywhere -> spatial size shrinks by 2
  at every conv, so skip-connection features must be center-cropped before
  concatenation with the upsampled decoder features.
- No batch norm (not used in the original paper).
- 2x2 max pooling for downsampling, 2x2 transposed convolution ("up-conv")
  for upsampling.
- Channel progression 64 -> 128 -> 256 -> 512 -> 1024 at the bottleneck.
- For the canonical 572x572x1 input this produces a 388x388x2 output map,
  matching Figure 1 of the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(3x3 valid conv -> ReLU) x 2, as used at every level of the U."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Max pool then DoubleConv - one step of the contracting path."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


def center_crop(enc_feature: torch.Tensor, target_hw: tuple) -> torch.Tensor:
    """Center-crop an encoder feature map to target (H, W).

    Needed because valid convolutions shrink spatial dimensions, so the
    encoder feature map at a given level is always larger than the
    corresponding decoder feature map it must be concatenated with.
    """
    _, _, h, w = enc_feature.shape
    target_h, target_w = target_hw
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    return enc_feature[:, :, top:top + target_h, left:left + target_w]


class Up(nn.Module):
    """Up-conv, center-crop the skip connection, concat, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # up-conv halves the channel count (paper: 1024->512, etc.)
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        skip_cropped = center_crop(skip, x.shape[-2:])
        x = torch.cat([skip_cropped, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Original U-Net. Default in/out channels match the paper's binary
    membrane-segmentation task: 1 input channel (grayscale EM image),
    2 output channels (foreground/background logits)."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2, base_channels: int = 64):
        super().__init__()
        c = base_channels

        # Contracting path
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = Down(c, c * 2)
        self.enc3 = Down(c * 2, c * 4)
        self.enc4 = Down(c * 4, c * 8)
        self.bottleneck = Down(c * 8, c * 16)

        # Expanding path
        self.up1 = Up(c * 16, c * 8)
        self.up2 = Up(c * 8, c * 4)
        self.up3 = Up(c * 4, c * 2)
        self.up4 = Up(c * 2, c)

        # Final 1x1 conv maps to the desired number of classes
        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)        # 568x568x64  (for 572x572x1 input)
        e2 = self.enc2(e1)       # 280x280x128
        e3 = self.enc3(e2)       # 136x136x256
        e4 = self.enc4(e3)       # 64x64x512
        b = self.bottleneck(e4)  # 28x28x1024

        d1 = self.up1(b, e4)     # 52x52x512
        d2 = self.up2(d1, e3)    # 100x100x256
        d3 = self.up3(d2, e2)    # 196x196x128
        d4 = self.up4(d3, e1)    # 388x388x64

        return self.out_conv(d4)  # 388x388x2


if __name__ == "__main__":
    model = UNet()
    x = torch.randn(1, 1, 572, 572)
    y = model(x)
    print(f"input: {tuple(x.shape)} -> output: {tuple(y.shape)}")
