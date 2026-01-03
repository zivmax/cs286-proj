"""
UNet model for Cryo-EM particle probability map regression.
"""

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


class UNet(nn.Module):
    def __init__(
        self, in_channels=1, out_channels=1, features: list = [32, 64, 128, 256]
    ):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        # Encoder
        prev = in_channels
        for f in features:
            self.encoders.append(ConvBlock(prev, f))
            prev = f

        # Bottleneck
        self.bottleneck = ConvBlock(prev, prev * 2)

        # Decoder -> reverse order
        rev_features = list(reversed(features))
        dec_prev = prev * 2
        for f in rev_features:
            self.ups.append(nn.ConvTranspose2d(dec_prev, f, kernel_size=2, stride=2))
            self.decoders.append(ConvBlock(dec_prev, f))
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
            # pad if necessary
            if out.shape != skip.shape:
                out = F.interpolate(out, size=skip.shape[2:], mode="nearest")
            out = torch.cat([skip, out], dim=1)
            out = dec(out)
        out = self.final_conv(out)
        return out


if __name__ == "__main__":
    model = UNet()
    print(model)
