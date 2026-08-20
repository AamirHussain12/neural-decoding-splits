"""A small transformer encoder over time patches of a multichannel neural signal.

Written out rather than assembled from nn.TransformerEncoder so that the attention
weights can be read back: the point of the architecture here is that it says which
part of the epoch it used, and that claim is only checkable if the weights are
reachable.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Cut the epoch into non-overlapping time windows and project each to d_model.

    A patch is all channels over one window, so a token is an instant of the whole
    montage rather than one channel's history. That is the representation the
    position's own comparison implies: the spatial pattern is what carries the label.
    """

    def __init__(self, n_channels: int, patch_len: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Linear(n_channels * patch_len, d_model)

    def forward(self, x):                       # x: (B, C, T)
        b, c, t = x.shape
        n_patches = t // self.patch_len
        x = x[:, :, : n_patches * self.patch_len]
        x = x.reshape(b, c, n_patches, self.patch_len)
        x = x.permute(0, 2, 1, 3).reshape(b, n_patches, c * self.patch_len)
        return self.proj(x)                     # (B, n_patches, d_model)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, need_weights: bool = False):
        h = self.norm1(x)
        attn_out, weights = self.attn(h, h, h, need_weights=need_weights,
                                      average_attn_weights=True)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x, weights


class NeuralTransformer(nn.Module):
    def __init__(self, n_channels: int, n_times: int, n_classes: int = 2,
                 patch_len: int = 32, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 128, dropout: float = 0.3):
        super().__init__()
        self.embed = PatchEmbed(n_channels, patch_len, d_model)
        n_patches = n_times // patch_len
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, return_attn: bool = False):
        x = self.drop(self.embed(x) + self.pos)
        attn = None
        for i, block in enumerate(self.blocks):
            last = i == len(self.blocks) - 1
            x, weights = block(x, need_weights=return_attn and last)
            if last and return_attn:
                attn = weights
        x = self.norm(x).mean(dim=1)
        logits = self.head(x)
        return (logits, attn) if return_attn else logits

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
