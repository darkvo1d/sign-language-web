"""1D CNN over landmark sequences, built from MobileNetV2 / EfficientNet inverted-residual blocks."""
import torch
from torch import nn


class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduce=4):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(channels, channels // reduce), nn.SiLU(),
                                  nn.Linear(channels // reduce, channels), nn.Sigmoid())

    def forward(self, x):  # x: (B, C, T)
        return x * self.gate(x.mean(-1)).unsqueeze(-1)


class InvertedResidual(nn.Module):
    """Expand (1x1) -> depthwise temporal conv -> squeeze-excite -> project (1x1), plus skip."""

    def __init__(self, dim, expand=2, kernel=5, drop=0.2):
        super().__init__()
        hidden = dim * expand
        self.body = nn.Sequential(
            nn.Conv1d(dim, hidden, 1, bias=False), nn.BatchNorm1d(hidden), nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden, bias=False),
            nn.BatchNorm1d(hidden), nn.SiLU(),
            SqueezeExcite(hidden),
            nn.Conv1d(hidden, dim, 1, bias=False), nn.BatchNorm1d(dim),
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.body(x))


class SignNet(nn.Module):
    def __init__(self, features, classes, dim=192, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(features, dim, 1, bias=False), nn.BatchNorm1d(dim), nn.SiLU())
        self.blocks = nn.Sequential(*[InvertedResidual(dim) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, classes))

    def forward(self, x):  # x: (B, T, F)
        x = self.blocks(self.stem(x.transpose(1, 2)))
        return self.head(x.mean(-1))
