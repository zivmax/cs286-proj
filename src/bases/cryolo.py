"""Lightweight crYOLO-inspired heatmap detector.

This is a compact YOLO-style backbone + FPN neck that outputs a dense
logit map aligned to the input resolution. It keeps dependencies minimal
while staying compatible with the existing training/eval loops.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None
    ):
        super().__init__()
        pad = (k // 2) if p is None else p
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=k, stride=s, padding=pad, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class CSPBlock(nn.Module):
    def __init__(self, channels: int, hidden_factor: float = 0.5, n: int = 1):
        super().__init__()
        hidden = max(1, int(channels * hidden_factor))
        layers = []
        for _ in range(n):
            layers.extend(
                [
                    ConvBNAct(channels, hidden, k=1, s=1),
                    ConvBNAct(hidden, channels, k=3, s=1),
                ]
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FusionBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBNAct(in_ch, out_ch, k=3, s=1),
            ConvBNAct(out_ch, out_ch, k=3, s=1),
        )

    def forward(self, high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
        if high.shape[2:] != low.shape[2:]:
            high = F.interpolate(
                high, size=low.shape[2:], mode="bilinear", align_corners=False
            )
        out = torch.cat([high, low], dim=1)
        return self.conv(out)


class CryoloNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 112,
        width_mult: float = 1.0,
    ):
        super().__init__()
        if width_mult <= 0:
            raise ValueError("width_mult must be positive")
        base_channels = max(4, int(round(base_channels * width_mult)))

        # Backbone (stride 8 overall)
        self.stem = ConvBNAct(in_channels, base_channels, k=3, s=1)
        self.stage1 = nn.Sequential(
            ConvBNAct(base_channels, base_channels * 2, k=3, s=2),
            CSPBlock(base_channels * 2, n=1),
        )
        self.stage2 = nn.Sequential(
            ConvBNAct(base_channels * 2, base_channels * 4, k=3, s=2),
            CSPBlock(base_channels * 4, n=2),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(base_channels * 4, base_channels * 6, k=3, s=2),
            CSPBlock(base_channels * 6, n=2),
        )

        # FPN neck
        self.neck3 = ConvBNAct(base_channels * 6, base_channels * 4, k=1, s=1)
        self.neck2 = FusionBlock(
            base_channels * 4 + base_channels * 4, base_channels * 4
        )
        self.neck1 = FusionBlock(
            base_channels * 4 + base_channels * 2, base_channels * 2
        )

        # Detection head (upsample back to input resolution)
        self.head = nn.Sequential(
            ConvBNAct(base_channels * 2, base_channels, k=3, s=1),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        x0 = self.stem(x)
        x1 = self.stage1(x0)  # 1/2
        x2 = self.stage2(x1)  # 1/4
        x3 = self.stage3(x2)  # 1/8

        p3 = self.neck3(x3)
        p2 = self.neck2(p3, x2)
        p1 = self.neck1(p2, x1)

        logits = self.head(p1)
        if logits.shape[2:] != (h, w):
            logits = F.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
        return logits


__all__ = ["CryoloNet"]
