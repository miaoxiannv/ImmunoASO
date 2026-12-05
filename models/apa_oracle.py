#!/usr/bin/env python3
"""
Step 1 Standard Multi-Task Baseline Model (Real-Data Baseline):
  Input: Real human 3'UTR 256-nt sequence (One-Hot, B x 256 x 4)
  Backbone: Dilated residual convolutions (local PAS/RBP motifs) + 2-layer Transformer Encoder (long-range cooperativity)
  Outputs:
    - Head 1: PolyASite 2.0 site expression strength log1p(TPM) regression
    - Head 2: ENCODE eCLIP multi-label binding logits for 8 core APA/immune-related RBPs
"""
import torch
import torch.nn as nn


class DilatedResBlock(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation),
            nn.Dropout(dropout),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x):
        return x + self.net(x)


class MultiTaskAPAOracle(nn.Module):
    def __init__(self, n_rbps: int = 8, d_model: int = 128, seq_len: int = 256):
        super().__init__()
        self.stem = nn.Conv1d(4, d_model, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len) * 0.02)
        self.conv_tower = nn.Sequential(
            DilatedResBlock(d_model, kernel_size=7, dilation=1),
            DilatedResBlock(d_model, kernel_size=7, dilation=2),
            DilatedResBlock(d_model, kernel_size=7, dilation=4),
            DilatedResBlock(d_model, kernel_size=7, dilation=8),
        )
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=2)
        # Center pooling (cleavage site +/-32 nt) + global mean + global max pooling
        self.norm = nn.LayerNorm(d_model * 3)
        self.head_tpm = nn.Sequential(nn.Linear(d_model * 3, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))
        self.head_rbp = nn.Sequential(nn.Linear(d_model * 3, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, n_rbps))

    def forward(self, x_onehot):
        # x_onehot: (B, L, 4)
        h = self.stem(x_onehot.transpose(1, 2)) + self.pos_emb  # (B, C, L)
        h = self.conv_tower(h)                                  # (B, C, L)
        h = self.transformer(h.transpose(1, 2))                 # (B, L, C)
        L = h.size(1)
        center = h[:, L // 2 - 32: L // 2 + 32, :].mean(dim=1)
        feat = self.norm(torch.cat([center, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        return self.head_tpm(feat).squeeze(-1), self.head_rbp(feat)
