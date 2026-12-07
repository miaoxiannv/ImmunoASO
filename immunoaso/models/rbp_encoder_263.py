"""Phase 1A Unified 263-RBP Spatial Foundation Encoder (`RBPFoundationEncoder263`).

Implements top-journal engineering patterns distilled from PanRBPNet, BPNet, PrismNet, Skipper,
and Pangolin:
  1. Strict N -> [0, 0, 0, 0] one-hot input encoding (zero N->A corruption).
  2. 1,024-nt (+/-512 nt) hierarchical dilated Conv + 4-layer Pre-LN Transformer -> 256 tokens (4-nt/tok).
  3. Triple deconvolved outputs:
       - `spatial_logits`: (B, R, 64) at 16-nt (ASO-footprint) resolution across [-512, +512]
       - `local_logits` (+/-128 nt), `wide_logits` (+/-450 nt), `strength_pred` (log1p enrichment)
       - `assay_bias`: (B, n_assays) factorized nuisance head added strictly during training and
         discarded (set to 0) at inference so the trunk cannot exploit eCLIP/Skipper/iCLIP/PAR-CLIP
         protocol biases.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from immunoaso.models.blocks import DilatedResBlock


class RBPFoundationEncoder263(nn.Module):
    """Unified 1,024-nt 263-RBP spatial + dual-range + strength encoder with assay nuisance factorization."""

    def __init__(
        self,
        n_rbps: int = 263,
        n_assays: int = 8,
        d_model: int = 256,
        seq_len: int = 1024,
        n_spatial_bins: int = 64,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.n_rbps = int(n_rbps)
        self.n_assays = int(n_assays)
        self.d_model = int(d_model)
        self.seq_len = int(seq_len)
        self.n_spatial_bins = int(n_spatial_bins)

        # Base-resolution stem (1024 -> 1024)
        self.stem = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=11, padding=5),
            nn.GELU(),
            DilatedResBlock(128, kernel_size=7, dilation=1, dropout=0.08),
        )
        # Hierarchical 4x downsampling (1024 -> 512 -> 256 tokens, 4-nt resolution)
        self.down1 = nn.Sequential(
            nn.Conv1d(128, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            DilatedResBlock(d_model, kernel_size=7, dilation=1, dropout=dropout),
            DilatedResBlock(d_model, kernel_size=7, dilation=2, dropout=dropout),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            DilatedResBlock(d_model, kernel_size=7, dilation=4, dropout=dropout),
            DilatedResBlock(d_model, kernel_size=7, dilation=8, dropout=dropout),
            DilatedResBlock(d_model, kernel_size=7, dilation=16, dropout=dropout),
        )
        n_tok = seq_len // 4  # 256 tokens
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, n_tok) * 0.02)
        self.pre_tf_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=4)

        # 5-zone summary pooling -> 1,280-dim intrinsic sequence representation
        self.norm = nn.LayerNorm(d_model * 5)
        self.head_local = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_rbps),
        )
        self.head_wide = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_rbps),
        )
        self.head_strength = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_rbps),
        )

        # 16-nt ASO-footprint spatial binding head: (B, d_model, 256) -> (B, n_rbps, 64)
        self.spatial_pool_stride = max(1, n_tok // n_spatial_bins)
        self.head_spatial = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, n_rbps, kernel_size=1),
        )

        # Factorized assay nuisance head (added ONLY during training; discarded at inference!)
        self.head_assay_bias = nn.Sequential(
            nn.Linear(d_model * 5, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_assays),
        )

    def encode_tokens(self, x_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, L, 4) one-hot DNA (N=[0,0,0,0]) -> (h_tok [B, 256, d], feat [B, 5*d])."""
        h = self.stem(x_oh.transpose(1, 2))
        h = self.down1(h)
        h = self.down2(h) + self.pos_emb
        h_tok = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))  # (B, 256, d)
        # 5-zone pooling: [-512..-128], [-128..+128], [+128..+512], global mean, global max
        up_far = h_tok[:, :96, :].mean(dim=1)
        core = h_tok[:, 96:160, :].mean(dim=1)
        dn_far = h_tok[:, 160:, :].mean(dim=1)
        feat = self.norm(torch.cat([up_far, core, dn_far, h_tok.mean(dim=1), h_tok.max(dim=1).values], dim=-1))
        return h_tok, feat

    def forward(self, x_oh: torch.Tensor, include_assay_bias: bool = True) -> dict[str, torch.Tensor]:
        h_tok, feat = self.encode_tokens(x_oh)
        loc_logits = self.head_local(feat)
        wid_logits = self.head_wide(feat)
        str_pred = F.softplus(self.head_strength(feat))
        h_sp = F.avg_pool1d(h_tok.transpose(1, 2), kernel_size=self.spatial_pool_stride, stride=self.spatial_pool_stride)
        sp_logits = self.head_spatial(h_sp)  # (B, R, 64)
        out = {
            "feat": feat,
            "local_logits": loc_logits,
            "wide_logits": wid_logits,
            "strength_pred": str_pred,
            "spatial_logits": sp_logits,
        }
        if include_assay_bias:
            out["assay_bias"] = self.head_assay_bias(feat)
        return out

    @torch.no_grad()
    def extract_intrinsic(self, x_oh: torch.Tensor) -> dict[str, torch.Tensor]:
        """Protocol-debiased intrinsic inference (assay nuisance bias strictly omitted / 0)."""
        out = self.forward(x_oh, include_assay_bias=False)
        return {
            "feat": out["feat"],
            "p_local": torch.sigmoid(out["local_logits"]),
            "p_wide": torch.sigmoid(out["wide_logits"]),
            "p_spatial": torch.sigmoid(out["spatial_logits"]),
            "strength": out["strength_pred"],
        }
