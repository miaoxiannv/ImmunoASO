#!/usr/bin/env python3
"""
ImmunoASO-Design v2.0 核心神经网络模型定义与标准特征提取工具
================================================================================
集中定义 RBPFoundationEncoder (126-RBP, 6.7M) 与 V2RBP126GeneAPA，确保训练、推理与全部基准评测
100% 共享完全一致的权重结构与前处理张量格式。
"""
import math
import numpy as np
import RNA
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.apa_oracle import DilatedResBlock

SEQ_LEN = 256
HALF = SEQ_LEN // 2
BASE_LUT = np.full(256, 0, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3
BASE_LUT[ord("U")] = 3; BASE_LUT[ord("u")] = 3


def seq_to_oh_t(seq: str) -> torch.Tensor:
    """将 256-nt 序列转为 (256, 4) float32 one-hot 张量（与 v2.0 权重严格对齐）"""
    arr = BASE_LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]
    return F.one_hot(torch.from_numpy(arr.astype(np.int64)), 4).float()


def calc_struct_2ch(seq: str) -> torch.Tensor:
    """用 ViennaRNA RNAplfold 计算 (256, 2) 局部单链可及性 (u=1, u=4)"""
    rna_s = seq.upper().replace("T", "U")
    up = RNA.pfl_fold_up(rna_s, 4, 80, 60)
    L = len(rna_s)
    st_arr = np.zeros((L, 2), dtype=np.float32)
    for j in range(1, L + 1):
        v1 = up[j][1]
        v4 = up[j][4] if j >= 4 else v1
        st_arr[j - 1, 0] = 0.0 if (v1 is None or math.isnan(v1)) else float(v1)
        st_arr[j - 1, 1] = 0.0 if (v4 is None or math.isnan(v4)) else float(v4)
    return torch.from_numpy(np.clip(st_arr, 0.0, 1.0))


def build_geom_6d(coords) -> torch.Tensor:
    """构建 (M, 6) 基因内竞争 PAS 相对几何特征"""
    M = len(coords)
    rc = [abs(c - coords[0]) for c in coords]
    span = max(rc[-1] - rc[0], 1)
    geom = np.array([
        [
            (rc[k] - rc[0]) / span,
            float(k == 0),
            float(k == M - 1),
            math.log1p(rc[k] - rc[k - 1] if k > 0 else 0) / 10.0,
            math.log1p(rc[k + 1] - rc[k] if k < M - 1 else 0) / 10.0,
            math.log(max(M, 1)) / 3.0,
        ]
        for k in range(M)
    ], dtype=np.float32)
    return torch.from_numpy(geom)


class RBPFoundationEncoder(nn.Module):
    def __init__(self, n_rbps: int = 126, d_model: int = 256, seq_len: int = 256):
        super().__init__()
        self.stem = nn.Conv1d(4, d_model, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len) * 0.02)
        self.conv_tower = nn.Sequential(
            DilatedResBlock(d_model, kernel_size=7, dilation=1, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=2, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=4, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=8, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=16, dropout=0.10),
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
        """x_oh: (B, 256, 4) -> (emb: (B, 768+n_rbps), probs: (B, n_rbps))"""
        h = self.conv_tower(self.stem(x_oh.transpose(1, 2)) + self.pos_emb)
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))
        L = h.size(1)
        center = h[:, L // 2 - 32: L // 2 + 32, :].mean(dim=1)
        feat = self.norm(torch.cat([center, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        probs = torch.sigmoid(self.head(feat))
        return torch.cat([feat, probs], dim=-1), probs


class V2RBP126GeneAPA(nn.Module):
    def __init__(self, rbp_emb_dim: int = 894, d_site: int = 160, d_comp: int = 192):
        super().__init__()
        self.stem = nn.Conv1d(6, d_site, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_site, SEQ_LEN) * 0.02)
        self.conv = nn.Sequential(
            DilatedResBlock(d_site, 7, 1, 0.12),
            DilatedResBlock(d_site, 7, 2, 0.12),
            DilatedResBlock(d_site, 7, 4, 0.12),
            DilatedResBlock(d_site, 7, 8, 0.12),
            DilatedResBlock(d_site, 7, 16, 0.12),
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
        """x_oh: (M, 256, 4), x_st: (M, 256, 2), x_r: (M, 894), geom: (M, 6) -> pau: (M,)"""
        h = self.conv(self.stem(torch.cat([x_oh, x_st], dim=-1).transpose(1, 2)) + self.pos_emb)
        L = h.size(2)
        core = h[:, :, L // 2 - 24: L // 2 + 24].mean(dim=2)
        flank = h[:, :, L // 2 - 64: L // 2 + 64].mean(dim=2)
        gmax = h.max(dim=2).values
        r_f = self.rbp_proj(x_r)
        tokens = self.token_proj(torch.cat([core, flank, gmax, r_f, geom], dim=-1))
        raw_s = self.intrinsic_head(tokens).squeeze(-1)
        hc = self.comp_tf(tokens.unsqueeze(0)).squeeze(0)
        logits = self.comp_head(hc).squeeze(-1) + raw_s
        return F.softmax(logits, dim=0)
