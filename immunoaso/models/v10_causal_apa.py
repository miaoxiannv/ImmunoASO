"""
ImmunoASO-v10: Pure 7-Channel Causal Multi-Scale APA Oracle (~52M Parameters)
=============================================================================
Zero GENCODE / Zero GTEx end-to-end architecture with 5 core modules:
  1. Pure 7-ch 16-kb Multi-Scale ResU-Net + 8-Layer RoPE-SwiGLU Transformer (u3 8-bp + u0 1-bp)
  2. Explicit 126-RBP Causal Bottleneck (3-zone directional Mean+Max pooling + gated feedback + intervention hook)
  3. 512-bp Single-Base Local Cis Encoder (6-layer Dilated ResNet + SE + 4-zone USE/CSE/CS/DSE Attention Pooling)
  4. Multi-Scale Node Fusion + Inter-PAS Interval Pooling (vectorized prefix-sum pairwise edge features E_ij)
  5. 4-Layer Edge-Biased Competitive PAS Transformer + Dual Supervision Heads (Global Competitive + Local Cis Aux)
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Core Building Blocks (EMA-safe GroupNorm, RMSNorm, RoPE, DropPath, SE, AttnPool)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class DropPath(nn.Module):
    """Stochastic Depth per sample."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * rand.floor_()


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int):
        return self.cos[:, :, :seq_len, :], self.sin[:, :, :seq_len, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.size(-1) // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RoPESwiGLUBlock(nn.Module):
    """Pre-RMSNorm + RoPE SDPA + SwiGLU FFN + DropPath."""
    def __init__(self, d_model: int = 512, n_heads: int = 8, dim_ff: int = 1536,
                 dropout: float = 0.10, drop_path: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)
        self.drop_p = dropout

        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, dim_ff * 2, bias=False)
        self.w3 = nn.Linear(dim_ff, d_model, bias=False)
        self.dp2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop_p if self.training else 0.0)
        attn = attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.dp1(self.drop(self.proj(attn)))

        h2 = self.norm2(x)
        u, v_ff = self.w12(h2).chunk(2, dim=-1)
        x = x + self.dp2(self.drop(self.w3(F.silu(u) * v_ff)))
        return x


class ResConvBlock1D(nn.Module):
    """EMA-safe GroupNorm(8) + GELU residual 1D convolution block (supports in_ch != out_ch)."""
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, dilation: int = 1, dropout: float = 0.08):
        super().__init__()
        pad = (k - 1) * dilation // 2
        g_in = 8 if in_ch % 8 == 0 else 4
        g_out = 8 if out_ch % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.GroupNorm(g_in, in_ch),
            nn.GELU(),
            nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation),
            nn.GroupNorm(g_out, out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dilation),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.net(x)


class DownStage(nn.Module):
    """ResConv(in -> out, k=5) + strided Conv1d(stride=2)."""
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, dropout: float = 0.08):
        super().__init__()
        self.res = ResConvBlock1D(in_ch, out_ch, k=k, dropout=dropout)
        self.down = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.res(x))


class LightUpStage(nn.Module):
    """Lightweight skip-connection upsampling decoder stage."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.05):
        super().__init__()
        self.up_proj = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        self.skip_proj = nn.Conv1d(skip_ch, out_ch, kernel_size=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.refine = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, size=skip.size(2), mode="nearest")
        h = F.gelu(self.norm(self.up_proj(x_up) + self.skip_proj(skip)))
        return h + self.refine(h)


class SqueezeExcitation1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.GELU(),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class DilatedSEResBlock1D(nn.Module):
    """Conv(k=5, d) -> GN -> GELU -> Conv(k=5, d) -> GN -> SE(r=8) -> Residual Add."""
    def __init__(self, ch: int = 128, k: int = 5, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.conv1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, ch)
        self.se = SqueezeExcitation1D(ch, reduction=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.gn1(self.conv1(x))))
        h = self.se(self.gn2(self.conv2(h)))
        return F.gelu(x + h)


class AttentionPool1D(nn.Module):
    """Learnable single-head attention pooling over a 1D window [..., C, L] -> [..., C]."""
    def __init__(self, ch: int):
        super().__init__()
        self.score = nn.Linear(ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, L]
        xt = x.transpose(-1, -2)  # [N, L, C]
        w = F.softmax(self.score(xt), dim=-2)  # [N, L, 1]
        return (xt * w).sum(dim=-2)  # [N, C]


# ==============================================================================
# Module 1: Pure 7-ch 16-kb Multi-Scale ResU-Net + 8-Layer RoPE-SwiGLU Transformer
# ==============================================================================
class GlobalResUNetRoPE(nn.Module):
    def __init__(self, in_channels: int = 7, d_model: int = 512, n_layers: int = 8,
                 n_heads: int = 8, dim_ff: int = 1536, dropout: float = 0.10, drop_path: float = 0.10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=15, padding=7),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.down1 = DownStage(128, 192, k=5, dropout=dropout * 0.5)   # 8192 (2-bp)
        self.down2 = DownStage(192, 256, k=5, dropout=dropout * 0.7)   # 4096 (4-bp)
        self.down3 = DownStage(256, d_model, k=5, dropout=dropout)     # 2048 (8-bp)

        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=2048)
        dp_rates = [drop_path * i / max(n_layers - 1, 1) for i in range(n_layers)]
        self.blocks = nn.ModuleList([
            RoPESwiGLUBlock(d_model, n_heads, dim_ff, dropout=dropout, drop_path=dp_rates[i])
            for i in range(n_layers)
        ])
        self.tf_norm = RMSNorm(d_model)

        self.u3_fuse = ResConvBlock1D(d_model, d_model, k=3, dropout=dropout * 0.5)
        self.up2 = LightUpStage(d_model, 256, 256, dropout=dropout * 0.5)  # 4096
        self.up1 = LightUpStage(256, 192, 192, dropout=dropout * 0.5)      # 8192
        self.up0 = LightUpStage(192, 128, 128, dropout=dropout * 0.5)      # 16384

    def forward(self, x_global: torch.Tensor):
        s0 = self.stem(x_global)   # [B, 128, 16384]
        s1 = self.down1(s0)        # [B, 192, 8192]
        s2 = self.down2(s1)        # [B, 256, 4096]
        s3 = self.down3(s2)        # [B, 512, 2048]

        zt = s3.transpose(1, 2)    # [B, 2048, 512]
        cos, sin = self.rope(zt.size(1))
        for blk in self.blocks:
            zt = blk(zt, cos, sin)
        z_trans = self.tf_norm(zt).transpose(1, 2)  # [B, 512, 2048]

        u3 = self.u3_fuse(z_trans + s3)             # [B, 512, 2048]
        u2 = self.up2(u3, s2)                       # [B, 256, 4096]
        u1 = self.up1(u2, s1)                       # [B, 192, 8192]
        u0 = self.up0(u1, s0)                       # [B, 128, 16384]
        return u3, u0


# ==============================================================================
# Module 2: Explicit 126-RBP Causal Bottleneck (3-Zone Directional Gated Feedback)
# ==============================================================================
class CausalRBPBottleneck(nn.Module):
    def __init__(self, d_in: int = 512, n_rbps: int = 126, d_out: int = 128, dropout: float = 0.10):
        super().__init__()
        self.n_rbps = n_rbps
        self.rbp_head = nn.Sequential(
            nn.Conv1d(d_in, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(256, n_rbps, kernel_size=1),
        )
        # 3 zones x (Mean + Max) x 126 = 756 -> 128
        self.zone_proj = nn.Sequential(
            nn.Linear(n_rbps * 6, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_proj = nn.Linear(d_out, d_out)

        # Register constant zone bin offsets relative to b_k (padded by +16 on both sides)
        self.register_buffer("off_up", torch.arange(-15, -3, dtype=torch.long) + 16, persistent=False)   # 12 bins
        self.register_buffer("off_core", torch.arange(-3, 3, dtype=torch.long) + 16, persistent=False)   # 6 bins
        self.register_buffer("off_dn", torch.arange(3, 15, dtype=torch.long) + 16, persistent=False)     # 12 bins

    @staticmethod
    def _gather_zone(prob_pad: torch.Tensor, site_bins: torch.Tensor, offsets: torch.Tensor):
        # prob_pad: [B, R, L+32], site_bins: [B, K], offsets: [W]
        B, R, _ = prob_pad.shape
        K = site_bins.size(1)
        W = offsets.size(0)
        idx = (site_bins.unsqueeze(-1) + offsets.view(1, 1, W)).clamp(0, prob_pad.size(2) - 1)  # [B, K, W]
        idx_exp = idx.view(B, 1, K * W).expand(B, R, K * W)
        vals = torch.gather(prob_pad, 2, idx_exp).view(B, R, K, W)  # [B, R, K, W]
        z_mean = vals.mean(dim=-1).transpose(1, 2)        # [B, K, R]
        z_max = vals.amax(dim=-1).transpose(1, 2)         # [B, K, R]
        return z_mean, z_max

    def forward(
        self,
        u3: torch.Tensor,
        site_bins: torch.Tensor,
        rbp_knockout_idx: Optional[Sequence[int]] = None,
        rbp_scale: Optional[torch.Tensor] = None,
    ):
        rbp_logits = self.rbp_head(u3)                # [B, 126, 2048]
        rbp_prob = torch.sigmoid(rbp_logits.float())  # float32 for crisp probability stability

        # Latent causal intervention hook (zero-out or scale specific RBP channel(s) before feedback!)
        rbp_eff = rbp_prob
        if rbp_scale is not None:
            rbp_eff = rbp_eff * rbp_scale.to(rbp_eff.device, rbp_eff.dtype)
        if rbp_knockout_idx is not None and len(rbp_knockout_idx) > 0:
            rbp_eff = rbp_eff.clone()
            rbp_eff[:, list(rbp_knockout_idx), :] = 0.0

        prob_pad = F.pad(rbp_eff, (16, 16), mode="constant", value=0.0)
        up_m, up_x = self._gather_zone(prob_pad, site_bins, self.off_up)
        co_m, co_x = self._gather_zone(prob_pad, site_bins, self.off_core)
        dn_m, dn_x = self._gather_zone(prob_pad, site_bins, self.off_dn)

        z_cat = torch.cat([up_m, up_x, co_m, co_x, dn_m, dn_x], dim=-1).to(u3.dtype)  # [B, K, 756]
        h_raw = self.zone_proj(z_cat)                                                  # [B, K, 128]
        gate = torch.sigmoid(self.gate_proj(h_raw))
        h_rbp = h_raw * gate                                                           # [B, K, 128]
        return rbp_logits, rbp_eff, h_rbp


# ==============================================================================
# Module 3: 512-bp Single-Base Local Cis Encoder (Dilated ResNet+SE + 4-Zone Pool)
# ==============================================================================
class LocalCisEncoder512(nn.Module):
    def __init__(self, in_ch: int = 7, ch: int = 128, d_out: int = 256, dropout: float = 0.10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, ch, kernel_size=7, padding=3),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            DilatedSEResBlock1D(ch=ch, k=5, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8, 16, 32)
        ])
        # Biologically anchored 4-zone attention pooling (CS centered at index 256):
        # USE: [-120, -35] -> [136:221] | CSE: [-35, -10] -> [221:246]
        # CS:  [-10, +10]  -> [246:266] | DSE: [+10, +80] -> [266:336]
        self.pool_use = AttentionPool1D(ch)
        self.pool_cse = AttentionPool1D(ch)
        self.pool_cs = AttentionPool1D(ch)
        self.pool_dse = AttentionPool1D(ch)
        self.proj = nn.Sequential(
            nn.Linear(ch * 4, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, crops_flat: torch.Tensor) -> torch.Tensor:
        # crops_flat: [N_valid, 7, 512]
        h = self.stem(crops_flat)
        for blk in self.blocks:
            h = blk(h)
        f_use = self.pool_use(h[:, :, 136:221])
        f_cse = self.pool_cse(h[:, :, 221:246])
        f_cs = self.pool_cs(h[:, :, 246:266])
        f_dse = self.pool_dse(h[:, :, 266:336])
        return self.proj(torch.cat([f_use, f_cse, f_cs, f_dse], dim=-1))


# ==============================================================================
# Module 4 & 5: Multi-Scale Node Fusion + Inter-PAS Interval Pooling + Edge-Biased Transformer
# ==============================================================================
class EdgeBiasedTransformerLayer(nn.Module):
    """Pre-LayerNorm + Edge-Biased Multi-Head Attention + SwiGLU + DropPath."""
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_edge: int = 64,
                 dim_ff: int = 1536, dropout: float = 0.10, drop_path: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.edge_bias = nn.Linear(d_edge, n_heads, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(d_model)
        self.w12 = nn.Linear(d_model, dim_ff * 2, bias=False)
        self.w3 = nn.Linear(dim_ff, d_model, bias=False)
        self.dp2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor, edge_feat: torch.Tensor, site_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], edge_feat: [B, K, K, d_edge], site_mask: [B, K] bool (True = valid)
        B, K, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, K, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, K, Dh]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, K, K]
        e_bias = self.edge_bias(edge_feat).permute(0, 3, 1, 2)      # [B, H, K, K]
        scores = scores + e_bias
        key_pad = (~site_mask).view(B, 1, 1, K)
        scores = scores.masked_fill(key_pad, -1e4)

        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.dp1(self.drop(self.proj(out)))

        h2 = self.norm2(x)
        u, v_ff = self.w12(h2).chunk(2, dim=-1)
        x = x + self.dp2(self.drop(self.w3(F.silu(u) * v_ff)))
        return x


class ImmunoASOv10(nn.Module):
    """
    ImmunoASO-v10: 100% GENCODE-Free / GTEx-Free Causal Multi-Scale APA Oracle (~52M params).

    Forward inputs:
      - x_global:   [B, 7, 16384]   (4 DNA + PhastCons + Hairpin + Turner dG)
      - x_local:    [B, K, 7, 512]  ([-256, +256) around each PAS cleavage site)
      - site_pos:   [B, K]          (1-bp cleavage positions in [0, 16383])
      - site_geom:  [B, K, 18]      (pure sequence/structure geometry features)
      - site_mask:  [B, K]          (bool, True = valid PAS)
      - rbp_knockout_idx / rbp_scale: optional latent RBP causal intervention hooks!

    Returns dict:
      - pau_logits: [B, K]          (primary global competitive PAS logits)
      - s_local:    [B, K]          (auxiliary local cis + RBP logits)
      - rbp_logits: [B, 126, 2048]  (8-bp eCLIP binding logits)
      - rbp_prob:   [B, 126, 2048]  (effective post-intervention RBP probabilities)
    """
    SEQ_LEN = 16384
    BIN_SIZE = 8
    N_BINS = SEQ_LEN // BIN_SIZE  # 2048
    LOCAL_WIN = 512

    def __init__(
        self,
        in_channels: int = 7,
        n_rbps: int = 126,
        geom_dim: int = 18,
        d_global: int = 512,
        d_site: int = 512,
        d_edge: int = 64,
        n_global_layers: int = 8,
        n_comp_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.10,
        drop_path: float = 0.10,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.n_rbps = n_rbps

        # Module 1: 16-kb Global ResU-Net + 8-Layer RoPE-SwiGLU Transformer
        self.global_enc = GlobalResUNetRoPE(
            in_channels=in_channels, d_model=d_global, n_layers=n_global_layers,
            n_heads=n_heads, dim_ff=d_global * 3, dropout=dropout, drop_path=drop_path,
        )

        # Module 2: Explicit 126-RBP Causal Bottleneck
        self.rbp_bottleneck = CausalRBPBottleneck(d_in=d_global, n_rbps=n_rbps, d_out=128, dropout=dropout)

        # Module 3: 512-bp Single-Base Local Cis Encoder
        self.local_enc = LocalCisEncoder512(in_ch=in_channels, ch=128, d_out=256, dropout=dropout)

        # Module 4: Multi-Scale Node Fusion + Pairwise Inter-PAS Interval Pooling
        self.u3_attn_pool = AttentionPool1D(d_global)
        self.u3_proj = nn.Linear(d_global, 256)
        self.u0_proj = nn.Linear(128, 256)
        self.global_site_norm = nn.LayerNorm(256)
        self.register_buffer("off_u3", torch.arange(-8, 9, dtype=torch.long) + 8, persistent=False)  # 17 bins

        self.geom_mlp = nn.Sequential(
            nn.Linear(geom_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        # Node fusion: 256 (local) + 256 (global) + 128 (rbp) + 64 (geom) = 704 -> 512
        self.node_fuse = nn.Sequential(
            nn.Linear(256 + 256 + 128 + 64, d_site),
            nn.LayerNorm(d_site),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Pairwise edge MLP: 3 (rel geom) + 512 (u3 interval) + 126 (rbp interval) = 641 -> 64
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 + d_global + n_rbps, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_edge),
            nn.LayerNorm(d_edge),
        )

        # Module 5: 4-Layer Edge-Biased Competitive PAS Transformer + Dual Heads
        dp_comp = [drop_path * i / max(n_comp_layers - 1, 1) for i in range(n_comp_layers)]
        self.comp_layers = nn.ModuleList([
            EdgeBiasedTransformerLayer(
                d_model=d_site, n_heads=n_heads, d_edge=d_edge,
                dim_ff=d_site * 3, dropout=dropout, drop_path=dp_comp[i],
            )
            for i in range(n_comp_layers)
        ])
        self.comp_norm = nn.LayerNorm(d_site)
        self.pau_head = nn.Sequential(
            nn.Linear(d_site, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        # Auxiliary Local Cis Head: Concat(h_local[256], h_rbp[128]) = 384 -> 1
        self.local_aux_head = nn.Sequential(
            nn.LayerNorm(256 + 128),
            nn.Linear(256 + 128, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _pool_u3_and_u0(self, u3: torch.Tensor, u0: torch.Tensor, site_pos: torch.Tensor, site_bins: torch.Tensor) -> torch.Tensor:
        B, C3, _ = u3.shape
        K = site_bins.size(1)
        W = self.off_u3.size(0)
        u3_pad = F.pad(u3, (8, 8), mode="replicate")
        idx = (site_bins.unsqueeze(-1) + self.off_u3.view(1, 1, W)).clamp(0, u3_pad.size(2) - 1)  # [B, K, 17]
        idx_exp = idx.view(B, 1, K * W).expand(B, C3, K * W)
        win = torch.gather(u3_pad, 2, idx_exp).view(B, C3, K, W).permute(0, 2, 1, 3).reshape(B * K, C3, W)
        g8 = self.u3_proj(self.u3_attn_pool(win).view(B, K, C3))  # [B, K, 256]

        # 1-bp global context lookup at exact cleavage position u0[pos_k]
        p_idx = site_pos.clamp(0, u0.size(2) - 1).unsqueeze(1).expand(B, u0.size(1), K)
        g1 = self.u0_proj(torch.gather(u0, 2, p_idx).transpose(1, 2))  # [B, K, 256]
        return F.gelu(self.global_site_norm(g8 + g1))

    def _build_edge_features(self, u3: torch.Tensor, rbp_eff: torch.Tensor, site_pos: torch.Tensor, site_bins: torch.Tensor) -> torch.Tensor:
        B, K = site_pos.shape
        # Exact O(1) Inter-PAS Interval Pooling via float32 prefix sums over concat(u3, rbp_eff)
        feat = torch.cat([u3.float(), rbp_eff.float()], dim=1)  # [B, 638, 2048]
        C = feat.size(1)
        prefix = F.pad(torch.cumsum(feat, dim=-1), (1, 0), value=0.0)  # [B, 638, 2049]

        bi = site_bins.unsqueeze(2).expand(B, K, K)  # [B, K, K]
        bj = site_bins.unsqueeze(1).expand(B, K, K)  # [B, K, K]
        lo = torch.minimum(bi, bj).clamp(0, self.N_BINS - 1)
        hi = torch.maximum(bi, bj).clamp(0, self.N_BINS - 1)
        span = (hi - lo + 1).float().unsqueeze(-1)  # [B, K, K, 1]

        lo_flat = lo.reshape(B, 1, K * K).expand(B, C, K * K)
        hi1_flat = (hi + 1).reshape(B, 1, K * K).expand(B, C, K * K)
        sum_hi = torch.gather(prefix, 2, hi1_flat)
        sum_lo = torch.gather(prefix, 2, lo_flat)
        interval_mean = ((sum_hi - sum_lo).transpose(1, 2).view(B, K, K, C)) / span  # [B, K, K, 638]

        # Relative geometry: [sign(pos_j - pos_i), log1p(|d|)/9.7, |d|/16384]
        diff = (site_pos.unsqueeze(1) - site_pos.unsqueeze(2)).float()  # pos_j - pos_i
        abs_d = diff.abs()
        rel_geom = torch.stack([
            torch.sign(diff),
            torch.log1p(abs_d) / 9.7,
            abs_d / float(self.SEQ_LEN),
        ], dim=-1)  # [B, K, K, 3]

        e_in = torch.cat([rel_geom, interval_mean], dim=-1).to(u3.dtype)  # [B, K, K, 641]
        return self.edge_mlp(e_in)  # [B, K, K, 64]

    def forward(
        self,
        x_global: torch.Tensor,
        x_local: torch.Tensor,
        site_pos: torch.Tensor,
        site_geom: torch.Tensor,
        site_mask: torch.Tensor,
        rbp_knockout_idx: Optional[Sequence[int]] = None,
        rbp_scale: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B, K = site_pos.shape
        site_bins = (site_pos // self.BIN_SIZE).clamp(0, self.N_BINS - 1)

        # Module 1: Global 16-kb ResU-Net + RoPE-SwiGLU Transformer
        u3, u0 = self.global_enc(x_global)

        # Module 2: Explicit 126-RBP Causal Bottleneck (with optional knockout hook)
        rbp_logits, rbp_eff, h_rbp = self.rbp_bottleneck(
            u3, site_bins, rbp_knockout_idx=rbp_knockout_idx, rbp_scale=rbp_scale
        )

        # Module 3: 512-bp Single-Base Local Cis Encoder (only run on valid sites!)
        flat_mask = site_mask.view(-1)
        flat_crops = x_local.view(B * K, self.in_channels, self.LOCAL_WIN)
        h_local_flat = torch.zeros((B * K, 256), device=x_global.device, dtype=u3.dtype)
        if flat_mask.any():
            h_local_flat[flat_mask] = self.local_enc(flat_crops[flat_mask]).to(u3.dtype)
        h_local = h_local_flat.view(B, K, 256)

        # Module 4: Multi-Scale Node Fusion + Inter-PAS Interval Edge Features
        h_global = self._pool_u3_and_u0(u3, u0, site_pos, site_bins)
        h_geom = self.geom_mlp(site_geom.to(u3.dtype))
        H = self.node_fuse(torch.cat([h_local, h_global, h_rbp, h_geom], dim=-1))  # [B, K, 512]
        E = self._build_edge_features(u3, rbp_eff, site_pos, site_bins)            # [B, K, K, 64]

        # Module 5: 4-Layer Edge-Biased Competitive Transformer
        for layer in self.comp_layers:
            H = layer(H, E, site_mask)
        H = self.comp_norm(H)

        pad_mask = ~site_mask
        pau_logits = self.pau_head(H).squeeze(-1).masked_fill(pad_mask, -1e4)
        s_local = self.local_aux_head(torch.cat([h_local, h_rbp], dim=-1)).squeeze(-1).masked_fill(pad_mask, -1e4)
        return {
            "pau_logits": pau_logits,
            "s_local": s_local,
            "rbp_logits": rbp_logits,
            "rbp_prob": rbp_eff,
        }


# ==============================================================================
# Joint Loss: L_KL + 0.3 * L_Rank + 0.2 * L_KL(s_local) + 0.5 * L_FocalBCE(eCLIP)
# ==============================================================================
def compute_v10_loss(
    out: dict[str, torch.Tensor],
    site_paus: torch.Tensor,
    site_mask: torch.Tensor,
    rbp_targets: Optional[torch.Tensor] = None,
    has_rbp_mask: Optional[torch.Tensor] = None,
    rank_margin: float = 0.5,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.75,
) -> tuple[torch.Tensor, dict[str, float]]:
    y = site_paus.float()
    mask_f = site_mask.float()

    # 1. Site-level KL Divergence (Primary Competitive Head)
    log_p = F.log_softmax(out["pau_logits"].float(), dim=-1)
    l_kl = (-(y * log_p).sum(dim=-1) + (y * y.clamp_min(1e-7).log()).sum(dim=-1)).mean()

    # 2. Pairwise Margin Ranking Loss on pairs with |PAU_i - PAU_j| >= 0.10
    logits_f = out["pau_logits"].float()
    diff_y = y.unsqueeze(2) - y.unsqueeze(1)             # [B, K, K]
    diff_l = logits_f.unsqueeze(2) - logits_f.unsqueeze(1)
    valid_pair = site_mask.unsqueeze(2) & site_mask.unsqueeze(1) & (diff_y >= 0.10)
    if valid_pair.any():
        l_rank = F.relu(rank_margin - diff_l[valid_pair]).mean()
    else:
        l_rank = logits_f.new_tensor(0.0)

    # 3. Auxiliary Local Cis KL Divergence (forces sharp single-base cis + RBP acuity)
    log_p_loc = F.log_softmax(out["s_local"].float(), dim=-1)
    l_loc = (-(y * log_p_loc).sum(dim=-1) + (y * y.clamp_min(1e-7).log()).sum(dim=-1)).mean()

    # 4. Sparse 126-RBP Focal BCE (gamma=2.0, alpha=0.75 for positive peaks, prevents collapse!)
    if rbp_targets is not None:
        rl = out["rbp_logits"].float()
        rt = rbp_targets.float()
        if has_rbp_mask is not None:
            if has_rbp_mask.any():
                rl = rl[has_rbp_mask]
                rt = rt[has_rbp_mask]
            else:
                rl = None
        if rl is not None:
            bce = F.binary_cross_entropy_with_logits(rl, rt, reduction="none")
            p_t = torch.exp(-bce)
            alpha_t = focal_alpha * rt + (1.0 - focal_alpha) * (1.0 - rt)
            # Scale by 20x so sparse ~1% peak FocalBCE sits cleanly at O(0.1-0.4) alongside KL!
            l_rbp = (alpha_t * ((1.0 - p_t) ** focal_gamma) * bce).mean() * 20.0
        else:
            l_rbp = logits_f.new_tensor(0.0)
    else:
        l_rbp = logits_f.new_tensor(0.0)

    total = l_kl + 0.3 * l_rank + 0.2 * l_loc + 0.5 * l_rbp
    parts = {
        "total": float(total.item()),
        "kl": float(l_kl.item()),
        "rank": float(l_rank.item()),
        "local_kl": float(l_loc.item()),
        "rbp_focal": float(l_rbp.item()),
    }
    return total, parts
