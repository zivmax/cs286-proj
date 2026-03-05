"""CryoTransformer baseline: ViT encoder + lightweight decoder to heatmaps."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """Sine-cosine positional embedding, returns (grid_h*grid_w, embed_dim)."""
    assert embed_dim % 4 == 0, "Embed dim must be divisible by 4 for sin-cos pe"
    half = embed_dim // 2
    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, dtype=torch.float32),
        torch.arange(grid_w, dtype=torch.float32),
        indexing="ij",
    )
    omega = torch.arange(half, dtype=torch.float32) / float(half)
    omega = 1.0 / (10000**omega)
    out_y = torch.einsum("hw, c -> hwc", grid_y, omega)
    out_x = torch.einsum("hw, c -> hwc", grid_x, omega)
    pos = torch.cat(
        [torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1
    )
    return pos.view(-1, embed_dim)


class PatchEmbed(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_ch, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        x = self.proj(x)
        H, W = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        return x, H, W


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class CryoTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        patch_size: int = 16,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size)
        self.transformer = TransformerEncoder(embed_dim, depth, num_heads, mlp_ratio)
        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, out_channels, kernel_size=1),
        )
        self.embed_dim = embed_dim
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        tokens, H, W = self.patch_embed(x)
        pos = _get_2d_sincos_pos_embed(self.embed_dim, H, W).to(tokens.device)
        pos = pos.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        tokens = tokens + pos
        encoded = self.transformer(tokens)
        feat = encoded.transpose(1, 2).reshape(b, self.embed_dim, H, W)
        logits = self.decoder(feat)
        if logits.shape[2:] != (h, w):
            logits = F.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
        return logits


__all__ = ["CryoTransformer"]
