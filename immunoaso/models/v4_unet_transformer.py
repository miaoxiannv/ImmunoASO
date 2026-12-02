"""
ImmunoASO-v4: Unified 16,384-nt End-to-End Sequence-to-Profile U-Net + RoPE Transformer
=======================================================================================
Inspired by 2025-2026 Nature / NBT / NM / bioRxiv paradigms:
  - Borzoi / AlphaGenome: Continuous 16 kb locus input -> multi-scale U-Net encoder ->
    deep global RoPE Transformer (FlashAttention/SDPA) -> U-Net skip decoder back to 8-bp
    high-resolution tracks (2,048 bins), trained with Multinomial-Poisson profile loss.
  - Parnet / RBPNet: Joint end-to-end 126-RBP ENCODE eCLIP spatial binding profile head
    trained on the EXACT same zero-leakage chromosome split (zero cross-stage leakage!).
  - Zero hand-crafted PAS geometry features and zero manual PAS-coordinate cropping.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 1024, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int):
        return self.cos[:, :, :seq_len, :], self.sin[:, :, :seq_len, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D]
    d2 = x.size(-1) // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RoPETransformerBlock(nn.Module):
    """Pre-LN Transformer block with Rotary Position Embeddings, SDPA/FlashAttention, and SwiGLU."""

    def __init__(self, d_model: int = 512, nhead: int = 8, dim_ff: int = 1536, dropout: float = 0.10):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, dim_ff * 2, bias=False)
        self.w3 = nn.Linear(dim_ff, d_model, bias=False)
        self.drop_p = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop_p if self.training else 0.0
        )
        attn = attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(attn))

        h2 = self.norm2(x)
        u, v_ff = self.w12(h2).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(u) * v_ff))
        return x


class ResConvBlock1D(nn.Module):
    """Pre-activation residual 1D conv block (GroupNorm + GELU for batch-size invariance)."""

    def __init__(self, ch: int, k: int = 7, dilation: int = 1, dropout: float = 0.08):
        super().__init__()
        pad = (k - 1) * dilation // 2
        groups = 8 if ch % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.GroupNorm(groups, ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation),
            nn.GroupNorm(groups, ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 7, dropout: float = 0.08):
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 4
        self.down = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )
        self.res = ResConvBlock1D(out_ch, k=k, dilation=1, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class UpStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.08):
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 4
        self.up_proj = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        self.skip_proj = nn.Conv1d(skip_ch, out_ch, kernel_size=1)
        self.fuse_norm = nn.GroupNorm(groups, out_ch)
        self.res = ResConvBlock1D(out_ch, k=5, dilation=1, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, size=skip.size(2), mode="nearest")
        h = F.gelu(self.fuse_norm(self.up_proj(x_up) + self.skip_proj(skip)))
        return self.res(h)


class ImmunoASOv4(nn.Module):
    """
    Unified 16,384-nt Sequence-to-Profile U-Net + RoPE Transformer (~36M params).

    Inputs:
        x_oh: [B, 4, 16384] one-hot DNA sequence (A,C,G,T; 0 vector for N or ASO mask)

    Outputs:
        dict with:
          - 'apa_logits': [B, 2048]  (8-bp resolution PolyA cleavage profile logits across 16 kb)
          - 'apa_log_tot': [B]       (predicted log1p total cleavage TPM of the locus)
          - 'rbp_logits': [B, n_rbps, 2048] (8-bp resolution ENCODE eCLIP binding profile logits)
    """

    SEQ_LEN = 16384
    BIN_SIZE = 8
    N_BINS = SEQ_LEN // BIN_SIZE  # 2048

    def __init__(
        self,
        n_rbps: int = 126,
        in_channels: int = 4,
        d_model: int = 512,
        n_layers: int = 8,
        nhead: int = 8,
        dim_ff: int = 1536,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.n_rbps = n_rbps
        self.in_channels = in_channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=15, padding=7),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            ResConvBlock1D(128, k=7, dropout=dropout * 0.5),
        )
        # Encoder: 16384 -> 8192 -> 4096 -> 2048 (8bp) -> 1024 (16bp) -> 512 (32bp)
        self.down1 = DownStage(128, 192, k=7, dropout=dropout * 0.5)   # 8192
        self.down2 = DownStage(192, 256, k=7, dropout=dropout * 0.7)   # 4096
        self.down3 = DownStage(256, 320, k=7, dropout=dropout * 0.8)   # 2048 (skip s8)
        self.down4 = DownStage(320, 384, k=7, dropout=dropout)         # 1024 (skip s16)
        self.down5 = DownStage(384, d_model, k=7, dropout=dropout)     # 512  (32bp bottleneck)

        # Bottleneck: 8-Layer RoPE Transformer over 512 tokens (full 16 kb global context)
        self.rope = RotaryEmbedding(d_model // nhead, max_seq_len=1024)
        self.blocks = nn.ModuleList(
            [RoPETransformerBlock(d_model, nhead, dim_ff, dropout) for _ in range(n_layers)]
        )
        self.tf_norm = RMSNorm(d_model)

        # U-Net Decoder: 512 -> 1024 (16bp) -> 2048 (8bp)
        self.up1 = UpStage(d_model, 384, 384, dropout=dropout)
        self.up2 = UpStage(384, 320, 256, dropout=dropout)

        # Multi-task 8-bp profile heads
        self.apa_head = nn.Sequential(
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(128, 1, kernel_size=1),
        )
        self.tot_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.rbp_head = nn.Sequential(
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(256, n_rbps, kernel_size=1),
        )

    def forward(self, x_oh: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x_oh)
        h = self.down1(h)
        h = self.down2(h)
        s8 = self.down3(h)      # [B, 320, 2048]
        s16 = self.down4(s8)    # [B, 384, 1024]
        z = self.down5(s16)     # [B, 512, 512]

        # Global 16 kb Transformer
        zt = z.transpose(1, 2)  # [B, 512, 512]
        cos, sin = self.rope(zt.size(1))
        for blk in self.blocks:
            zt = blk(zt, cos, sin)
        zt = self.tf_norm(zt)

        apa_log_tot = self.tot_head(zt.mean(dim=1)).squeeze(-1)

        # U-Net decode back to 8-bp (2,048 bins)
        u = self.up1(zt.transpose(1, 2), s16)
        u = self.up2(u, s8)     # [B, 256, 2048]

        apa_logits = self.apa_head(u).squeeze(1)  # [B, 2048]
        rbp_logits = self.rbp_head(u)             # [B, n_rbps, 2048]
        return {
            "apa_logits": apa_logits,
            "apa_log_tot": apa_log_tot,
            "rbp_logits": rbp_logits,
        }
