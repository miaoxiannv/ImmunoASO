"""Single-source-of-truth PyTorch building blocks for ImmunoASO-Design."""
import torch
import torch.nn as nn


class DilatedResBlockV2(nn.Module):
    """v2.0 block layout (Dropout before second BatchNorm) matching v2 checkpoints."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.Dropout(dropout),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DilatedResBlock(nn.Module):
    """v3.0 block layout matching 1,024-nt checkpoints."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
