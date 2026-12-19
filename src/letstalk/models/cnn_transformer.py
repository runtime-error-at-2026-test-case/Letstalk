"""Main model: 1D-CNN + Transformer hybrid over landmark sequences.

Follows the design that won the Google ISLR Kaggle competition (2023):
depthwise temporal convolutions capture short, local hand motion; Transformer
layers model how those motions relate across the whole sign. Small (~1-2M
params) and fast enough for real-time CPU inference, and exports to ONNX.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Pre-norm depthwise-separable temporal conv with a residual connection."""

    def __init__(self, dim: int, kernel: int = 17, expand: int = 2, dropout: float = 0.2):
        super().__init__()
        hidden = dim * expand
        self.norm = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, 2 * hidden)  # GLU halves it back to `hidden`
        self.dw = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.act = nn.SiLU()
        self.out = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        h = nn.functional.glu(self.expand(self.norm(x)), dim=-1) * m
        h = self.dw(h.transpose(1, 2))
        h = self.act(self.bn(h)).transpose(1, 2)
        return x + self.drop(self.out(h)) * m


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, expand: int = 2, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * expand), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * expand, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        x = x + self.drop(h)
        return x + self.drop(self.ff(self.norm2(x)))


def _sinusoidal(length: int, dim: int) -> torch.Tensor:
    pos = torch.arange(length).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class CNNTransformer(nn.Module):
    def __init__(
        self,
        n_features: int,
        num_classes: int,
        dim: int = 192,
        stages: int = 2,
        convs_per_stage: int = 3,
        heads: int = 4,
        kernel: int = 17,
        dropout: float = 0.2,
        max_len: int = 256,
    ):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_features, dim, bias=False), nn.LayerNorm(dim))
        self.register_buffer("pos", _sinusoidal(max_len, dim), persistent=False)
        blocks: list[nn.Module] = []
        for _ in range(stages):
            blocks += [ConvBlock(dim, kernel, dropout=dropout) for _ in range(convs_per_stage)]
            blocks.append(TransformerBlock(dim, heads, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(dim)
        self.attn_pool = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x, mask))

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The sign's "fingerprint": the pooled feature vector before the classifier."""
        mask = mask.bool()
        # A sequence with no valid frames would make attention produce NaN.
        mask = mask | (~mask.any(1, keepdim=True) & (torch.arange(mask.shape[1], device=mask.device) == 0))
        h = self.stem(x) + self.pos[: x.shape[1]]
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        # Attention pooling: learn which frames matter most.
        score = self.attn_pool(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = torch.softmax(score, dim=1).unsqueeze(-1)
        return (h * w).sum(1)
