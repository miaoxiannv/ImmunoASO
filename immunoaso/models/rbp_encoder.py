"""Canonical 126-RBP Foundation Encoders (v2.0 256-nt & v3.0 1,024-nt)."""
import torch
import torch.nn as nn

from immunoaso.models.blocks import DilatedResBlock, DilatedResBlockV2


class RBPFoundationEncoder256(nn.Module):
    """v2.0 6.7M-param 256-nt 126-RBP Foundation Encoder (chr20-22 AUROC=0.8672)."""

    def __init__(self, n_rbps: int = 126, d_model: int = 256, seq_len: int = 256):
        super().__init__()
        self.stem = nn.Conv1d(4, d_model, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len) * 0.02)
        self.conv_tower = nn.Sequential(
            DilatedResBlockV2(d_model, kernel_size=7, dilation=1, dropout=0.10),
            DilatedResBlockV2(d_model, kernel_size=7, dilation=2, dropout=0.10),
            DilatedResBlockV2(d_model, kernel_size=7, dilation=4, dropout=0.10),
            DilatedResBlockV2(d_model, kernel_size=7, dilation=8, dropout=0.10),
            DilatedResBlockV2(d_model, kernel_size=7, dilation=16, dropout=0.10),
        )
        self.pre_tf_norm = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=3)
        self.norm = nn.LayerNorm(d_model * 3)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )

    @torch.no_grad()
    def extract_embedding(self, x_oh: torch.Tensor):
        h = self.conv_tower(self.stem(x_oh.transpose(1, 2)) + self.pos_emb)
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))
        L = h.size(1)
        center = h[:, L // 2 - 32 : L // 2 + 32, :].mean(dim=1)
        feat = self.norm(torch.cat([center, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        probs = torch.sigmoid(self.head(feat))
        return torch.cat([feat, probs], dim=-1), probs


class RBPFoundationEncoder1024(nn.Module):
    """v3.0 8.9M-param 1,024-nt Dual-Range 126-RBP Encoder (chr20-22 Local AUROC=0.8886, 55/126 >= 0.90)."""

    def __init__(self, n_rbps: int = 126, d_model: int = 256, seq_len: int = 1024):
        super().__init__()
        self.seq_len = seq_len
        self.stem = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=9, padding=4),
            nn.GELU(),
            DilatedResBlock(128, kernel_size=7, dilation=1, dropout=0.08),
        )
        self.down1 = nn.Sequential(
            nn.Conv1d(128, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            DilatedResBlock(d_model, kernel_size=7, dilation=1, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=2, dropout=0.10),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            DilatedResBlock(d_model, kernel_size=7, dilation=4, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=8, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=16, dropout=0.10),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len // 4) * 0.02)
        self.pre_tf_norm = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=4)
        self.norm = nn.LayerNorm(d_model * 5)
        self.head_local = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )
        self.head_wide = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )

    @torch.no_grad()
    def extract_embedding(self, x_oh: torch.Tensor):
        h = self.stem(x_oh.transpose(1, 2))
        h = self.down1(h)
        h = self.down2(h) + self.pos_emb
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))
        up_far = h[:, :96, :].mean(dim=1)
        core = h[:, 96:160, :].mean(dim=1)
        dn_far = h[:, 160:, :].mean(dim=1)
        feat = self.norm(torch.cat([up_far, core, dn_far, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        p_loc = torch.sigmoid(self.head_local(feat))
        p_wid = torch.sigmoid(self.head_wide(feat))
        return torch.cat([feat, p_loc, p_wid], dim=-1), p_loc, p_wid
