"""Canonical Gene-Level Competitive APA Predictors (v2.0 256-nt & v3.0 1,024-nt)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from immunoaso.models.blocks import DilatedResBlock, DilatedResBlockV2


class V2RBP126GeneAPA(nn.Module):
    """v2.0 256-nt Seq+RNAplfold + 126-RBP Cross-Site Competition Transformer."""

    def __init__(self, rbp_emb_dim: int = 894, d_site: int = 160, d_comp: int = 192, seq_len: int = 256):
        super().__init__()
        self.stem = nn.Conv1d(6, d_site, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_site, seq_len) * 0.02)
        self.conv = nn.Sequential(
            DilatedResBlockV2(d_site, 7, 1, 0.12),
            DilatedResBlockV2(d_site, 7, 2, 0.12),
            DilatedResBlockV2(d_site, 7, 4, 0.12),
            DilatedResBlockV2(d_site, 7, 8, 0.12),
            DilatedResBlockV2(d_site, 7, 16, 0.12),
        )
        self.rbp_proj = nn.Sequential(
            nn.LayerNorm(rbp_emb_dim),
            nn.Linear(rbp_emb_dim, 256), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.GELU(),
        )
        site_total = d_site * 3 + 128 + 6
        self.token_proj = nn.Sequential(
            nn.LayerNorm(site_total),
            nn.Linear(site_total, d_comp), nn.GELU(), nn.Dropout(0.15),
        )
        self.intrinsic_head = nn.Linear(d_comp, 1)
        enc = nn.TransformerEncoderLayer(
            d_model=d_comp, nhead=6, dim_feedforward=d_comp * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.comp_tf = nn.TransformerEncoder(enc, num_layers=3)
        self.comp_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    @torch.no_grad()
    def predict_gene(self, x_oh: torch.Tensor, x_st: torch.Tensor, x_r: torch.Tensor, geom: torch.Tensor):
        h = self.conv(self.stem(torch.cat([x_oh, x_st], dim=-1).transpose(1, 2)) + self.pos_emb)
        L = h.size(2)
        core = h[:, :, L // 2 - 24 : L // 2 + 24].mean(dim=2)
        flank = h[:, :, L // 2 - 64 : L // 2 + 64].mean(dim=2)
        gmax = h.max(dim=2).values
        r_f = self.rbp_proj(x_r)
        tokens = self.token_proj(torch.cat([core, flank, gmax, r_f, geom], dim=-1))
        raw_s = self.intrinsic_head(tokens).squeeze(-1)
        hc = self.comp_tf(tokens.unsqueeze(0)).squeeze(0)
        logits = self.comp_head(hc).squeeze(-1) + raw_s
        return F.softmax(logits, dim=0)


class V3RBP126GeneAPA1024(nn.Module):
    """v3.0 1,024-nt Hierarchical CNN + 1,532-dim Dual-Range 126-RBP Cross-Site Competition Transformer."""

    def __init__(self, rbp_emb_dim: int = 1532, d_site: int = 160, d_comp: int = 192, seq_len: int = 1024):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, 96, kernel_size=9, padding=4),
            nn.GELU(),
            DilatedResBlock(96, 7, 1, 0.10),
        )
        self.down1 = nn.Sequential(
            nn.Conv1d(96, d_site, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_site),
            nn.GELU(),
            DilatedResBlock(d_site, 7, 1, 0.12),
            DilatedResBlock(d_site, 7, 2, 0.12),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(d_site, d_site, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_site),
            nn.GELU(),
            DilatedResBlock(d_site, 7, 4, 0.12),
            DilatedResBlock(d_site, 7, 8, 0.12),
            DilatedResBlock(d_site, 7, 16, 0.12),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, d_site, seq_len // 4) * 0.02)
        self.rbp_proj = nn.Sequential(
            nn.LayerNorm(rbp_emb_dim),
            nn.Linear(rbp_emb_dim, 320), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(320, 160), nn.GELU(),
        )
        site_total = d_site * 5 + 160 + 6
        self.token_proj = nn.Sequential(
            nn.LayerNorm(site_total),
            nn.Linear(site_total, d_comp), nn.GELU(), nn.Dropout(0.15),
        )
        self.intrinsic_head = nn.Linear(d_comp, 1)
        enc = nn.TransformerEncoderLayer(
            d_model=d_comp, nhead=6, dim_feedforward=d_comp * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.comp_tf = nn.TransformerEncoder(enc, num_layers=3)
        self.comp_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    @torch.no_grad()
    def predict_gene(self, x_oh: torch.Tensor, x_r: torch.Tensor, geom: torch.Tensor):
        h = self.stem(x_oh.transpose(1, 2))
        h = self.down1(h)
        h = self.down2(h) + self.pos_emb
        up_far = h[:, :, :96].mean(dim=2)
        core = h[:, :, 112:144].mean(dim=2)
        flank = h[:, :, 96:160].mean(dim=2)
        dn_far = h[:, :, 160:].mean(dim=2)
        gmax = h.max(dim=2).values
        r_f = self.rbp_proj(x_r)
        tokens = self.token_proj(torch.cat([up_far, core, flank, dn_far, gmax, r_f, geom], dim=-1))
        raw_s = self.intrinsic_head(tokens).squeeze(-1)
        hc = self.comp_tf(tokens.unsqueeze(0)).squeeze(0)
        logits = self.comp_head(hc).squeeze(-1) + raw_s
        return F.softmax(logits, dim=0)
