#!/usr/bin/env python3
"""
Step 3A 升级架构：Dual-Branch Sequence + RNAplfold Structure + Frozen 8-RBP Fusion Oracle
  - Branch 1 (Seq + Structure): 6 通道输入 [A, C, G, U, p_unpaired_1nt, p_unpaired_4nt]
    经过多尺度扩张残差卷积 (dilation=1,2,4,8,16) + 2层 Transformer Encoder
  - Branch 2 (Frozen RBP Encoder): 加载 Stage 2A (chr20-22 AUROC=0.913) 冻结的 8-RBP 主干，
    提取每位置 RBP 语境特征 + 8 个 RBP 预测结合概率，通过门控融合 (Gated Fusion) 注入主干
  - 支持两种模式：纯序列+结构+RBP (use_distal=False) 与 +串联远端上下文 (use_distal=True)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.apa_oracle import DilatedResBlock, MultiTaskAPAOracle


class DualBranchStructRBPOracle(nn.Module):
    def __init__(self, rbp_ckpt_path: str, n_rbps: int = 8, d_model: int = 160,
                 seq_len: int = 256, use_distal: bool = False):
        super().__init__()
        self.use_distal = use_distal

        # === 分支 2：冻结的 8-RBP eCLIP 专家编码器 (AUROC=0.913) ===
        self.rbp_expert = MultiTaskAPAOracle(n_rbps=n_rbps, d_model=128, seq_len=seq_len)
        self.rbp_expert.load_state_dict(torch.load(rbp_ckpt_path, map_location="cpu", weights_only=True))
        self.rbp_expert.eval()
        for p in self.rbp_expert.parameters():
            p.requires_grad_(False)

        # === 分支 1：序列 (4) + RNAplfold 二级结构 (2) 主干 ===
        self.stem = nn.Conv1d(6, d_model, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len) * 0.02)
        self.conv_tower = nn.Sequential(
            DilatedResBlock(d_model, kernel_size=7, dilation=1, dropout=0.12),
            DilatedResBlock(d_model, kernel_size=7, dilation=2, dropout=0.12),
            DilatedResBlock(d_model, kernel_size=7, dilation=4, dropout=0.12),
            DilatedResBlock(d_model, kernel_size=7, dilation=8, dropout=0.12),
            DilatedResBlock(d_model, kernel_size=7, dilation=16, dropout=0.12),
        )
        # 门控融合：将冻结 RBP 分支的 128 维逐位特征投影并门控注入主干
        self.rbp_proj = nn.Conv1d(128, d_model, kernel_size=1)
        self.rbp_gate = nn.Sequential(nn.Conv1d(d_model * 2, d_model, kernel_size=1), nn.Sigmoid())

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=2)

        # 多尺度池化 (核心切割区 ±24nt + 调控区 ±64nt + 全局均值 + 全局最大) + 8-RBP 概率 + 可选 is_distal
        pool_dim = d_model * 4 + n_rbps + (1 if use_distal else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(pool_dim),
            nn.Linear(pool_dim, 160),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(160, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _extract_rbp_features(self, x_onehot):
        self.rbp_expert.eval()
        with torch.no_grad():
            h = self.rbp_expert.stem(x_onehot.transpose(1, 2)) + self.rbp_expert.pos_emb
            h = self.rbp_expert.conv_tower(h)                     # (B, 128, L)
            ht = self.rbp_expert.transformer(h.transpose(1, 2))   # (B, L, 128)
            L = ht.size(1)
            c = ht[:, L // 2 - 32: L // 2 + 32, :].mean(dim=1)
            f = self.rbp_expert.norm(torch.cat([c, ht.mean(1), ht.max(1).values], dim=-1))
            rbp_probs = torch.sigmoid(self.rbp_expert.head_rbp(f))  # (B, 8)
        return h, rbp_probs

    def forward(self, x_onehot, x_struct, is_distal=None):
        # x_onehot: (B, L, 4), x_struct: (B, L, 2)
        rbp_seq_feat, rbp_probs = self._extract_rbp_features(x_onehot)

        x_in = torch.cat([x_onehot, x_struct], dim=-1).transpose(1, 2)  # (B, 6, L)
        h = self.stem(x_in) + self.pos_emb
        h = self.conv_tower(h)

        # Gated Dual-Branch Fusion（只增不毁，绝不覆盖 PAS 切割特征！）
        r_feat = self.rbp_proj(rbp_seq_feat)
        gate = self.rbp_gate(torch.cat([h, r_feat], dim=1))
        h = h + gate * r_feat

        h = self.transformer(h.transpose(1, 2))  # (B, L, C)
        L = h.size(1)
        core = h[:, L // 2 - 24: L // 2 + 24, :].mean(dim=1)
        flank = h[:, L // 2 - 64: L // 2 + 64, :].mean(dim=1)
        parts = [core, flank, h.mean(dim=1), h.max(dim=1).values, rbp_probs]
        if self.use_distal and is_distal is not None:
            parts.append(is_distal.unsqueeze(-1))
        feat = torch.cat(parts, dim=-1)
        return self.head(feat).squeeze(-1)
