"""Simplified Topaz-style CNN baseline that predicts dense particle logits."""

from __future__ import annotations

import torch
import torch.nn as nn


class DilatedResidualBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, dilation: int = 1, dropout: float = 0.0
    ):
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, padding=padding, dilation=dilation, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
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
        out = out + identity
        out = self.act(out)
        return out


class TopazNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 384,
        num_blocks: int = 6,
        dropout: float = 0.05,
        width_mult: float = 1.0,
    ):
        super().__init__()
        if width_mult <= 0:
            raise ValueError("width_mult must be positive")
        base_channels = max(4, int(round(base_channels * width_mult)))
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.GELU(),
        )

        # Cycle dilations to mimic the multiscale receptive fields used in Topaz.
        dilation_cycle = [1, 2, 4, 2, 1]
        channels = [base_channels] * num_blocks
        blocks = []
        in_ch = base_channels
        for i in range(num_blocks):
            out_ch = channels[i]
            dilation = dilation_cycle[i % len(dilation_cycle)]
            blocks.append(
                DilatedResidualBlock(
                    in_ch=in_ch, out_ch=out_ch, dilation=dilation, dropout=dropout
                )
            )
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        for block in self.blocks:
            out = block(out)
        return self.head(out)


__all__ = ["TopazNet"]
