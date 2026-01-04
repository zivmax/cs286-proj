"""Enhanced U-Net with residual blocks, attention gates, and ASPP bottleneck."""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = self.proj(scale)
        return x * scale


class ResidualConvBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, dropout: float = 0.0, use_se: bool = True
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.se = SqueezeExcite(out_ch) if use_se else None
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.se is not None:
            out = self.se(out)
        out = out + identity
        out = self.act(out)
        return out


class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.res = ResidualConvBlock(in_ch, out_ch, dropout=dropout)
        self.down = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res(x)
        skip = x
        down = self.down(x)
        return down, skip


class AttentionGate(nn.Module):
    def __init__(self, skip_ch: int, gate_ch: int, inter_ch: int):
        super().__init__()
        self.theta = nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False)
        self.phi = nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(
                gate, size=skip.shape[2:], mode="bilinear", align_corners=False
            )
        attn = self.theta(skip) + self.phi(gate)
        attn = self.psi(attn)
        return skip * attn


class AtrousSpatialPyramidPooling(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilations: Sequence[int] = (1, 6, 12, 18),
    ):
        super().__init__()
        branches = []
        for d in dilations:
            if d == 1:
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                        nn.BatchNorm2d(out_ch),
                        nn.GELU(),
                    )
                )
            else:
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(
                            in_ch,
                            out_ch,
                            kernel_size=3,
                            padding=d,
                            dilation=d,
                            bias=False,
                        ),
                        nn.BatchNorm2d(out_ch),
                        nn.GELU(),
                    )
                )
        self.branches = nn.ModuleList(branches)
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GELU(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (len(branches) + 1), out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x) for branch in self.branches]
        pooled = self.global_pool(x)
        pooled = F.interpolate(
            pooled, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        feats.append(pooled)
        out = torch.cat(feats, dim=1)
        return self.project(out)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        use_attention: bool = True,
    ):
        super().__init__()
        inter_ch = max(out_ch // 2, 16)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.attn = AttentionGate(skip_ch, in_ch, inter_ch) if use_attention else None
        self.res = ResidualConvBlock(in_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="bilinear", align_corners=False
            )
        if self.attn is not None:
            skip = self.attn(skip, x)
        x = torch.cat([x, skip], dim=1)
        return self.res(x)


class EnhancedUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: Sequence[int] = (80, 160, 320, 480),
        bottleneck_channels: int = 640,
        dropout: float = 0.1,
    ):
        super().__init__()
        if len(features) < 2:
            raise ValueError("features list must include at least two stages")
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, features[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features[0]),
            nn.GELU(),
        )
        encoder_blocks = []
        prev = features[0]
        for ch in features[1:]:
            encoder_blocks.append(EncoderBlock(prev, ch, dropout=dropout))
            prev = ch
        self.encoder_blocks = nn.ModuleList(encoder_blocks)
        self.bottleneck = nn.Sequential(
            AtrousSpatialPyramidPooling(features[-1], bottleneck_channels),
            nn.Dropout2d(dropout),
        )
        decoder_blocks = []
        decoder_in = bottleneck_channels
        for skip_ch in reversed(features):
            out_ch = max(skip_ch // 2, 32)
            decoder_blocks.append(
                DecoderBlock(
                    decoder_in,
                    skip_ch,
                    out_ch,
                    dropout=dropout,
                    use_attention=True,
                )
            )
            decoder_in = out_ch
        self.decoder_blocks = nn.ModuleList(decoder_blocks)
        self.head = nn.Sequential(
            nn.Conv2d(decoder_in, decoder_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_in),
            nn.GELU(),
            nn.Conv2d(decoder_in, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        skips: list[torch.Tensor] = [out]
        for block in self.encoder_blocks:
            out, skip = block(out)
            skips.append(skip)
        out = self.bottleneck(out)
        for block, skip in zip(self.decoder_blocks, reversed(skips)):
            out = block(out, skip)
        return self.head(out)


# Backward compatibility for older checkpoints/code
UNet = EnhancedUNet


if __name__ == "__main__":
    model = EnhancedUNet()
    print(model)
