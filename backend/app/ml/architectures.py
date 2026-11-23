"""Model builders for the three segmentation models Nibble compares.

* ``unet``           - baseline U-Net trained from scratch. The layer names follow the widely used
                       milesial/Pytorch-UNet layout (inc, down1..4, up1..4, outc) so checkpoints
                       trained with that code load directly.
* ``attention_unet`` - U-Net decoder with Oktay-style attention gates on every skip connection,
                       on top of a pretrained ``segmentation_models_pytorch`` encoder (ResNet34 by
                       default).
* ``deeplabv3plus``  - ``segmentation_models_pytorch.DeepLabV3Plus``.

Builders never download weights: when a trained checkpoint is loaded it contains every
parameter, and in demo mode the network only reports its size.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder
from torch import nn

# --------------------------------------------------------------------------- baseline U-Net


class DoubleConv(nn.Module):
    """(conv => BN => ReLU) * 2"""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()
        mid_channels = mid_channels or out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels: int = 3, n_classes: int = 104, base: int = 64, bilinear=False):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        factor = 2 if bilinear else 1
        self.inc = DoubleConv(n_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.down4 = Down(base * 8, base * 16 // factor)
        self.up1 = Up(base * 16, base * 8 // factor, bilinear)
        self.up2 = Up(base * 8, base * 4 // factor, bilinear)
        self.up3 = Up(base * 4, base * 2 // factor, bilinear)
        self.up4 = Up(base * 2, base, bilinear)
        self.outc = OutConv(base, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# --------------------------------------------------------------------------- Attention U-Net


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018).

    The decoder signal ``g`` decides which encoder features ``x`` from the skip connection
    get through: out = x * sigmoid(psi(relu(W_g g + W_x x))).
    """

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=True), nn.BatchNorm2d(f_int))
        self.w_x = nn.Sequential(nn.Conv2d(f_l, f_int, 1, bias=True), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        psi = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * psi


class AttentionDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.attention = (
            AttentionGate(in_ch, skip_ch, max(skip_ch // 2, 8)) if skip_ch > 0 else None
        )
        self.conv1 = ConvBNReLU(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None and self.attention is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            skip = self.attention(x, skip)
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class AttentionUNet(nn.Module):
    """Pretrained-encoder U-Net with attention gates on every skip connection."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = None,
        num_classes: int = 104,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        self.encoder = get_encoder(encoder_name, in_channels=3, depth=5, weights=encoder_weights)
        enc_ch = list(self.encoder.out_channels)  # e.g. (3, 64, 64, 128, 256, 512)
        # Skips from deep to shallow, excluding the deepest map (the decoder input) and the
        # raw image (index 0). The last decoder block has no skip.
        skip_chs = enc_ch[1:-1][::-1] + [0]
        in_chs = [enc_ch[-1]] + list(decoder_channels[:-1])
        self.decoder = nn.ModuleList(
            AttentionDecoderBlock(i, s, o)
            for i, s, o in zip(in_chs, skip_chs, decoder_channels, strict=True)
        )
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        skips = features[1:-1][::-1]
        y = features[-1]
        for i, block in enumerate(self.decoder):
            y = block(y, skips[i] if i < len(skips) else None)
        return self.segmentation_head(y)


# --------------------------------------------------------------------------- builders


MODEL_KEYS = ("unet", "attention_unet", "deeplabv3plus")

MODEL_INFO = {
    "unet": {
        "name": "U-Net (baseline)",
        "description": "Classic encoder-decoder with skip connections, trained from scratch.",
    },
    "attention_unet": {
        "name": "Attention U-Net",
        "description": "U-Net decoder with attention gates on the skips, on a pretrained "
        "encoder.",
    },
    "deeplabv3plus": {
        "name": "DeepLabV3+",
        "description": "Atrous spatial pyramid pooling for multi-scale context plus a light "
        "decoder for sharp edges.",
    },
}


def build_model(
    key: str,
    num_classes: int,
    *,
    unet_base_channels: int = 64,
    unet_bilinear: bool = False,
    attention_unet_encoder: str = "resnet34",
    deeplab_encoder: str = "resnet34",
    encoder_weights: str | None = None,
) -> nn.Module:
    """Build a model. ``encoder_weights="imagenet"`` is only used for training (the training
    notebook); the backend always passes ``None`` because checkpoints contain every weight.
    Parameter names are identical either way, so trained checkpoints load strictly."""
    if key == "unet":
        return UNet(3, num_classes, base=unet_base_channels, bilinear=unet_bilinear)
    if key == "attention_unet":
        return AttentionUNet(attention_unet_encoder, encoder_weights, num_classes)
    if key == "deeplabv3plus":
        return smp.DeepLabV3Plus(
            encoder_name=deeplab_encoder, encoder_weights=encoder_weights, classes=num_classes
        )
    raise KeyError(f"Unknown model '{key}'. Expected one of {', '.join(MODEL_KEYS)}.")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
