"""Vanilla U-Net baseline for Cryo-EM particle probability regression."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=0),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=0),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class VanillaUNet(nn.Module):
    def __init__(
        self, in_channels=1, out_channels=1, features: list = [40, 80, 160, 320]
    ):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        prev = in_channels
        for f in features:
            self.encoders.append(ConvBlock(prev, f))
            prev = f

        self.bottleneck = ConvBlock(prev, prev * 2)

        rev_features = list(reversed(features))
        dec_prev = prev * 2
        for f in rev_features:
            self.ups.append(nn.ConvTranspose2d(dec_prev, f, kernel_size=2, stride=2))
            self.decoders.append(ConvBlock(f * 2, f))
            dec_prev = f

        self.final_conv = nn.Conv2d(dec_prev, out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        out = x
        for enc in self.encoders:
            out = enc(out)
            skips.append(out)
            out = self.pool(out)
        out = self.bottleneck(out)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            out = up(out)
            if out.shape != skip.shape:
                out = F.interpolate(out, size=skip.shape[2:], mode="nearest")
            out = torch.cat([skip, out], dim=1)
            out = dec(out)
        out = self.final_conv(out)
        return out


# Backward compatibility for older checkpoints/code
UNet = VanillaUNet


if __name__ == "__main__":
    model = VanillaUNet()
    print(model)
