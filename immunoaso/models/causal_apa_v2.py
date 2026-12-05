#!/usr/bin/env python3
"""
CausalAPA-v2: Structurally Decomposed Counterfactual APA Oracle
===============================================================
Phase 1 Module: `CisEncoder` (f_cis)
  - Pure 4-channel DNA one-hot input (B, 4, 205), CSE aligned at index 70 (100% apples-to-apples
    with official APARENT2; zero heuristic structure noise, zero GENCODE mask leakage).
  - Zero-downsampling 10-layer Pre-Activation Dilated ResNet with GroupNorm, GELU, Squeeze-and-
    Excitation (SE) channel attention, and multi-scale WaveNet/APARENT2-style skip accumulator
    (effective receptive field = 275 nt > 205 nt; ~3.68M parameters).
  - Joint 206-dim output: `cut_logits_205: (B, 205)` + `distal_logit_base: (B, 1)`.
  - Learnable 12-library distal bias `lib_distal_bias` (R^12) applied ONLY during MPRA training
    and strictly discarded during variant scoring, 3'aQTL inference, and Phase 2-4 downstream use:
        f_cis(x) = logsumexp(cut_logits_205, dim=-1) - distal_logit_base.squeeze(-1)
  - All validation, variant scoring, and 3'aQTL inference run in strict float32.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D genomic feature maps."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        s = x.mean(dim=-1)
        s = torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))
        return x * s.unsqueeze(-1)


class DilatedResBlock1d(nn.Module):
    """Pre-activation 1-bp dilated residual block with GroupNorm, GELU, SE, and gated multi-scale skip."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        groups: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        pad1 = (kernel_size - 1) * dilation // 2
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad1, dilation=dilation, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.se = SEBlock1d(channels, reduction=4)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        # Learnable residual scale + channel-wise multi-scale skip gate (avoids redundant 1x1 conv overhead)
        self.res_scale = nn.Parameter(torch.tensor(0.25))
        self.skip_gate = nn.Parameter(torch.ones(1, channels, 1) * 0.25)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.drop(h)
        h = self.conv2(F.gelu(self.norm2(h)))
        h = self.se(h)
        out = x + self.res_scale * h
        skip = out * self.skip_gate
        return out, skip


class CisEncoder(nn.Module):
    """
    CausalAPA-v2 Term 1: MPRA-Anchored 1-bp Cis-Regulatory Strength & Cleavage Encoder (f_cis).

    Input:
      x_oh: (B, 4, 205) pure DNA one-hot (A, C, G, T; CSE hexamer aligned to index 70..75).
      lib_ids: Optional (B,) int64 in [0, n_libraries-1].
               MUST ONLY be passed during MPRA training/MPRA-test evaluation!
               MUST BE `None` during human variant scoring, 3'aQTL inference, and endogenous APA!
    """

    def __init__(
        self,
        in_channels: int = 4,
        channels: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 2, 8, 16),
        kernel_size: int = 5,
        groups: int = 8,
        dropout: float = 0.05,
        n_libraries: int = 12,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.dilations = tuple(dilations)
        self.n_libraries = n_libraries

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )
        self.stem_skip = nn.Conv1d(channels, channels, kernel_size=1, bias=True)

        self.blocks = nn.ModuleList([
            DilatedResBlock1d(
                channels=channels,
                kernel_size=kernel_size,
                dilation=d,
                groups=groups,
                dropout=dropout,
            )
            for d in self.dilations
        ])

        self.head_norm = nn.GroupNorm(groups, channels)
        self.cut_head = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=1, bias=True),
        )

        # Sequence-conditioned distal/readthrough logit (pooled mean + max over 205-nt)
        self.distal_head = nn.Sequential(
            nn.Linear(channels * 2, channels // 2),
            nn.GELU(),
            nn.Linear(channels // 2, 1),
        )

        # Learnable 12-library distal backbone bias — ONLY added when lib_ids is provided (MPRA train/val/test)
        self.lib_distal_bias = nn.Embedding(n_libraries, 1)
        nn.init.zeros_(self.lib_distal_bias.weight)

    def forward(
        self,
        x_oh: torch.Tensor,
        lib_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Returns:
          cut_logits_205: (B, 205) proximal 1-bp cleavage logits
          distal_logit_base: (B, 1) library-free distal/readthrough logit
          distal_logit: (B, 1) distal logit (+ lib_distal_bias[lib_ids] if lib_ids is not None)
          logits_206: (B, 206) concatenated [cut_logits_205, distal_logit]
          f_cis: (B,) library-free intrinsic cis log-odds = logsumexp(cut_logits_205) - distal_logit_base
          iso_logodds: (B,) library-conditioned (if lib_ids given) or library-free log-odds
          cut_probs_206: (B, 206) softmax(logits_206)
        """
        h = self.stem(x_oh)
        skip_sum = self.stem_skip(h)
        for blk in self.blocks:
            h, sk = blk(h)
            skip_sum = skip_sum + sk

        feat = F.gelu(self.head_norm(skip_sum))  # (B, C, 205)
        cut_logits_205 = self.cut_head(feat).squeeze(1)  # (B, 205)

        pooled = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1)], dim=-1)  # (B, 2C)
        distal_logit_base = self.distal_head(pooled)  # (B, 1)

        if lib_ids is not None:
            distal_logit = distal_logit_base + self.lib_distal_bias(lib_ids.long())
        else:
            distal_logit = distal_logit_base

        # Compute log-odds & softmax in float32 for numerical exactness
        c32 = cut_logits_205.float()
        db32 = distal_logit_base.float()
        d32 = distal_logit.float()
        logits_206 = torch.cat([c32, d32], dim=-1)  # (B, 206)
        lse_prox = torch.logsumexp(c32, dim=-1)
        f_cis = lse_prox - db32.squeeze(-1)
        iso_logodds = lse_prox - d32.squeeze(-1)

        return {
            "cut_logits_205": c32,
            "distal_logit_base": db32,
            "distal_logit": d32,
            "logits_206": logits_206,
            "f_cis": f_cis,
            "iso_logodds": iso_logodds,
            "cut_probs_206": F.softmax(logits_206, dim=-1),
        }

    @torch.no_grad()
    def score_cis_strength(self, x_oh: torch.Tensor) -> torch.Tensor:
        """Library-free float32 intrinsic cis strength f_cis(x) for variants, 3'aQTLs, and ASOs."""
        return self.forward(x_oh.float(), lib_ids=None)["f_cis"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())




def compute_mpra_joint_loss(
    out: dict[str, torch.Tensor],
    cuts_205: torch.Tensor,
    distal_count: torch.Tensor,
    total_count: torch.Tensor,
    aux_iso_weight: float = 0.5,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Joint MPRA supervision loss (strictly float32):
      1. 206-dim KL divergence weighted by log1p(total_count)
      2. Auxiliary binary isoform KL weighted by log1p(total_count)
    """
    tot = total_count.float().clamp_min(1.0)
    w = torch.log1p(tot)
    w = w / w.mean().clamp_min(1e-6)

    # True 206-dim probability distribution
    counts_206 = torch.cat([cuts_205.float(), distal_count.float().unsqueeze(-1)], dim=-1)
    p_true = counts_206 / tot.unsqueeze(-1)
    log_p_pred = F.log_softmax(out["logits_206"].float(), dim=-1)
    # KL(p_true || p_pred) = sum p_true * (log(p_true + eps) - log_p_pred)
    kl_206_per = (p_true * (torch.log(p_true.clamp_min(eps)) - log_p_pred)).sum(dim=-1)
    loss_kl206 = (w * kl_206_per).mean()

    # Auxiliary binary isoform KL: y = prox / tot, logit = iso_logodds
    y_prox = (1.0 - distal_count.float() / tot).clamp(0.0, 1.0)
    bce_per = F.binary_cross_entropy_with_logits(out["iso_logodds"].float(), y_prox, reduction="none")
    # Subtract binary entropy H(y) so minimum is 0 (exact binary KL)
    ent_y = -(
        y_prox * torch.log(y_prox.clamp_min(eps))
        + (1.0 - y_prox) * torch.log((1.0 - y_prox).clamp_min(eps))
    )
    loss_iso = (w * (bce_per - ent_y).clamp_min(0.0)).mean()

    total_loss = loss_kl206 + aux_iso_weight * loss_iso
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "kl206": float(loss_kl206.detach().item()),
        "iso_kl": float(loss_iso.detach().item()),
    }


# ==============================================================================
# Phase 1 v2: Pure-Local Shift-Equivariant CisEncoderV2 (Zero Flank Leakage)
# ==============================================================================
class LocalDilatedResBlock1d(nn.Module):
    """
    Strictly local pre-activation dilated residual block (BatchNorm1d + GELU + 2x dilated Conv1d).
    Zero global pooling (no SE, no GroupNorm cross-position coupling at eval) so distant out-of-
    distribution flank SNPs cannot perturb cleavage logits beyond the biological receptive field.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.05,
    ):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.bn1 = nn.BatchNorm1d(channels, eps=1e-3, momentum=0.05)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.drop = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()
        self.bn2 = nn.BatchNorm1d(channels, eps=1e-3, momentum=0.05)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(0.25))
        self.skip_gate = nn.Parameter(torch.ones(1, channels, 1) * 0.25)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv1(F.gelu(self.bn1(x)))
        h = self.drop(h)
        h = self.conv2(F.gelu(self.bn2(h)))
        out = x + self.res_scale * h
        return out, out * self.skip_gate


class CisEncoderV2(nn.Module):
    """
    CausalAPA-v2 Phase 1 v2: Strictly Local Shift-Equivariant CisEncoder (f_cis).
    Fixes all 3 forensically diagnosed Run-1 gaps:
      1. Zero global pooling (no SE, no GroupNorm, no distal_head mean/max) -> eliminates 2.22x
         far-flank noise amplification on human endogenous 3'UTRs.
      2. Zero-centered 206-dim per-library bias B_lib in R^{12 x 206} absorbs BOTH distal backbone
         strength AND 205-bp sequencing/plasmid cut masks during MPRA training, while a shared
         intrinsic `base_pos_bias (205,)` captures universal biological CSE->cleavage geometry.
         At human variant / 3'aQTL inference (`lib_ids=None`), B_lib is 100% DISCARDED:
             f_cis(x) = logsumexp(cut_logits_205_base(x), dim=-1) - 0.0
      3. Compact, high-generalization capacity (~1.05M params, C=128, 10 dilated blocks,
         RF = 151 nt) with BatchNorm1d frozen stats in eval float32.
    """

    def __init__(
        self,
        in_channels: int = 4,
        channels: int = 128,
        dilations: tuple[int, ...] = (1, 1, 2, 2, 4, 4, 8, 8, 4, 2),
        kernel_size: int = 3,
        dropout: float = 0.05,
        n_libraries: int = 12,
        seq_len: int = 205,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.dilations = tuple(dilations)
        self.n_libraries = n_libraries
        self.seq_len = seq_len

        self.stem = nn.Conv1d(in_channels, channels, kernel_size=7, padding=3, bias=True)
        self.stem_skip = nn.Conv1d(channels, channels, kernel_size=1, bias=True)

        self.blocks = nn.ModuleList([
            LocalDilatedResBlock1d(
                channels=channels,
                kernel_size=kernel_size,
                dilation=d,
                dropout=dropout,
            )
            for d in self.dilations
        ])

        self.head_bn = nn.BatchNorm1d(channels, eps=1e-3, momentum=0.05)
        self.cut_head = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels, eps=1e-3, momentum=0.05),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=1, bias=True),
        )

        # Shared universal CSE-70 positional cleavage prior (retained at inference)
        self.base_pos_bias = nn.Parameter(torch.zeros(seq_len))
        # Library-specific 206-dim technical deviation bias (zero-centered across libs; DROPPED at inference!)
        self.lib_bias_206 = nn.Embedding(n_libraries, seq_len + 1)
        nn.init.zeros_(self.lib_bias_206.weight)

    def centered_lib_bias_table(self) -> torch.Tensor:
        w = self.lib_bias_206.weight
        return w - w.mean(dim=0, keepdim=True)

    def forward(
        self,
        x_oh: torch.Tensor,
        lib_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.stem(x_oh)
        skip_sum = self.stem_skip(h)
        for blk in self.blocks:
            h, sk = blk(h)
            skip_sum = skip_sum + sk

        feat = F.gelu(self.head_bn(skip_sum))
        cut_base = self.cut_head(feat).squeeze(1).float() + self.base_pos_bias.float().unsqueeze(0)  # (B, 205)
        dist_base = torch.zeros((cut_base.size(0), 1), device=cut_base.device, dtype=torch.float32)
        logits_206_base = torch.cat([cut_base, dist_base], dim=-1)  # (B, 206)

        # Library-free intrinsic cis strength f_cis(x) = logsumexp(cut_base) - 0
        f_cis = torch.logsumexp(cut_base, dim=-1)

        if lib_ids is not None:
            b_table = self.centered_lib_bias_table().float()
            b_lib = b_table[lib_ids.long()]  # (B, 206)
            logits_206 = logits_206_base + b_lib
        else:
            logits_206 = logits_206_base

        cut_logits_205 = logits_206[:, :self.seq_len]
        distal_logit = logits_206[:, self.seq_len:self.seq_len + 1]
        iso_logodds = torch.logsumexp(cut_logits_205, dim=-1) - distal_logit.squeeze(-1)

        return {
            "cut_logits_205_base": cut_base,
            "cut_logits_205": cut_logits_205,
            "distal_logit_base": dist_base,
            "distal_logit": distal_logit,
            "logits_206": logits_206,
            "f_cis": f_cis,
            "iso_logodds": iso_logodds,
            "cut_probs_206": F.softmax(logits_206, dim=-1),
        }

    @torch.no_grad()
    def score_cis_strength(self, x_oh: torch.Tensor) -> torch.Tensor:
        return self.forward(x_oh.float(), lib_ids=None)["f_cis"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ==============================================================================
# Phase 2: Structurally Decomposed Endogenous APA Oracle (`CausalAPAv2Endogenous`)
# ==============================================================================
class GeoCompetitiveAttentionBlock(nn.Module):
    """
    Pre-LN Multi-Head Self-Attention over K <= 16 PAS sites within a 3'UTR,
    modulated by explicit pairwise genomic distance & transcriptional-order bias B_ij.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.pair_bias = nn.Sequential(
            nn.Linear(5, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,          # (B, K, D)
        pair_feat: torch.Tensor,  # (B, K, K, 5)
        valid_mask: torch.Tensor, # (B, K) bool
    ) -> torch.Tensor:
        B, K, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, K, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, K, Dh)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)  # (B, H, K, K)
        pb = self.pair_bias(pair_feat).permute(0, 3, 1, 2)  # (B, H, K, K)
        attn_logits = attn_logits + pb

        # Mask invalid key positions
        key_mask = (~valid_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        attn_logits = attn_logits.masked_fill(key_mask, -1e9)
        attn = F.softmax(attn_logits, dim=-1)
        attn = self.drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).float()


class CausalAPAv2Endogenous(nn.Module):
    """
    CausalAPA-v2 Phase 2: Structurally Decomposed Endogenous Multi-Tissue & Immune APA Model.

    Exact 3-Term Structural Equation for PAS k in cell state / tissue c:
      s_k(x, c) = alpha_cis * f_cis(x_k)                       [Term 1: Frozen MPRA 1-bp Cis Anchor]
                + g_geo_k(x)                                   [Term 2: Kinetic Geometry + 1-kb Context]
                + sum_{r=1}^{R} a_r(c) * phi_{k,r}(x)          [Term 3: Identifiable Trans-RBP Axis]

    Identifiability & Causal Guarantees:
      1. `alpha_cis = softplus(theta_cis) > 0` preserves Term-1 1-bp MPRA causal cis polarity.
      2. `phi_{k,r}(x) = (w_loc_r * b_loc_{k,r} + w_wid_r * b_wid_{k,r}) * (1 + 0.5*tanh(eta_r*(rel_pos_k - 0.5)))`
         with `w_loc_r, w_wid_r >= 0` guarantees `phi_{k,r}(x) >= 0` and `phi_{k,r}(x) == 0` when
         unbound -> the regulatory sign of RBP r is 100% uniquely identifiable in `a_r(c)`.
      3. `a_r(c) = gamma_r * E_r(c) + delta_r(c)`:
         - For 2D zero-shot held-out tissues (never seen in training), `delta_r(c) = 0`, so
           trans-RBP activity is driven 100% by the tissue's GTEx v10 126-RBP expression `E(c)`!
         - Supports exact counterfactual RBP knockdown `do(RBP_r = 0)` for Phase 3.
      4. Monotonic 2-scalar logit calibration maps latent WUI -> DaPars2 PDUI for APAatlas/NatComm
         without ever altering PAS ordering or SNP/RBP sign!
    """

    def __init__(
        self,
        n_rbps: int = 126,
        d_1kb_in: int = 1280,
        d_1kb_bottleneck: int = 64,
        d_geo: int = 128,
        n_geo_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
        n_gtex_tissues: int = 50,
        n_ps_tissues: int = 53,
        n_im_states: int = 3,
    ):
        super().__init__()
        self.n_rbps = n_rbps
        self.d_1kb_in = d_1kb_in
        self.d_1kb_bottleneck = d_1kb_bottleneck
        self.d_geo = d_geo

        # ---- Term 1: Positive calibration slope on frozen MPRA f_cis ----
        # softplus(0.5413) = 1.0
        self.theta_cis = nn.Parameter(torch.tensor(0.5413))

        # ---- Term 2: Kinetic Geometry + Competitive Set Transformer + Regularized 1-kb Context ----
        self.ctx_1kb_proj = nn.Sequential(
            nn.LayerNorm(d_1kb_in),
            nn.Dropout(0.25),
            nn.Linear(d_1kb_in, d_1kb_bottleneck),
            nn.LayerNorm(d_1kb_bottleneck),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        # Learnable gate initialized small so 1-kb context complements (never swamps) frozen f_cis
        self.ctx_1kb_gate = nn.Parameter(torch.tensor(0.25))

        # Node input features:
        #   6 kinetic cis features [f_cis, f_cis_band, cum_up_cis, cum_dn_cis, rel_cis, pure_cis_p]
        # + 9 pure geometry features [rel_pos, is_prox, is_dist, log_d0, log_dn, log_span, log_gu, log_gd, log_K]
        # + 8 pure-DNA biophysical motif stats
        # + d_1kb_bottleneck (64)
        node_in_dim = 6 + 9 + 8 + d_1kb_bottleneck
        self.geo_in = nn.Sequential(
            nn.Linear(node_in_dim, d_geo),
            nn.LayerNorm(d_geo),
            nn.GELU(),
        )
        self.geo_blocks = nn.ModuleList([
            GeoCompetitiveAttentionBlock(d_model=d_geo, n_heads=n_heads, dropout=dropout)
            for _ in range(n_geo_layers)
        ])
        self.geo_head = nn.Sequential(
            nn.LayerNorm(d_geo),
            nn.Linear(d_geo, d_geo // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_geo // 2, 1),
        )

        # ---- Term 3: Identifiable 126-RBP Trans Activity x Sequence-Derived Binding ----
        # Non-negative binding weights (softplus) so regulatory sign is uniquely in a_r(c)!
        self.w_rbp_loc_raw = nn.Parameter(torch.full((n_rbps,), -0.5))
        self.w_rbp_wid_raw = nn.Parameter(torch.full((n_rbps,), -1.2))
        self.eta_rbp_pos = nn.Parameter(torch.zeros(n_rbps))
        # Per-RBP global baseline (tissue-invariant endogenous binding effect)
        self.rbp_base_alpha = nn.Parameter(torch.zeros(n_rbps))
        # Per-RBP causal expression slope gamma_r: a_r(c) = gamma_r * E_r(c) + delta_r(c)
        self.gamma_rbp = nn.Parameter(torch.zeros(n_rbps))

        # Low-norm state residuals delta_r(c) for GTEx (seen train only), PolyASite 2.0, and Primary Immune
        self.delta_gtex = nn.Embedding(n_gtex_tissues, n_rbps)
        self.delta_ps = nn.Embedding(n_ps_tissues, n_rbps)
        self.delta_im = nn.Embedding(n_im_states, n_rbps)
        nn.init.zeros_(self.delta_gtex.weight)
        nn.init.zeros_(self.delta_ps.weight)
        nn.init.zeros_(self.delta_im.weight)

        # Dedicated observational tissue-context global-length linear head (gl_obs = E_c @ obs_global_len_w),
        # cleanly SEPARATE from binding-localized causal RBP vector `gamma_rbp` AND separate from Phase 3 KD!
        self.obs_global_len_w = nn.Parameter(torch.zeros(n_rbps))
        self.global_len_gtex = nn.Embedding(n_gtex_tissues, 1)
        self.global_len_ps = nn.Embedding(n_ps_tissues, 1)
        self.global_len_im = nn.Embedding(n_im_states, 1)
        nn.init.zeros_(self.global_len_gtex.weight)
        nn.init.zeros_(self.global_len_ps.weight)
        nn.init.zeros_(self.global_len_im.weight)

        # ---- Monotonic 2-Parameter Assay Calibration (Latent WUI -> DaPars2 PDUI) ----
        # Strictly positive slope softplus(kappa) > 0 preserves 100% causal ordering & SNP sign!
        self.cal_gtex_kappa = nn.Parameter(torch.tensor(0.5413))
        self.cal_gtex_beta = nn.Parameter(torch.tensor(0.0))
        self.cal_im_kappa = nn.Parameter(torch.tensor(0.5413))
        self.cal_im_beta = nn.Parameter(torch.tensor(0.0))

    def build_pair_features(
        self,
        pas_coords: torch.Tensor,  # (B, K) float/int
        rel_pos: torch.Tensor,     # (B, K) float in [0, 1]
    ) -> torch.Tensor:
        B, K = pas_coords.shape
        idx = torch.arange(K, device=pas_coords.device)
        diff_idx = idx.unsqueeze(0) - idx.unsqueeze(1)  # (K, K): j - i
        sgn = torch.sign(diff_idx).float().unsqueeze(0).expand(B, -1, -1)
        adj_next = (diff_idx == 1).float().unsqueeze(0).expand(B, -1, -1)
        adj_prev = (diff_idx == -1).float().unsqueeze(0).expand(B, -1, -1)
        # Exact int64 coordinate subtraction eliminates float32 catastrophic cancellation at 249-Mb coordinates (0.0 bp error!)
        dist_bp = (pas_coords.to(torch.int64).unsqueeze(1) - pas_coords.to(torch.int64).unsqueeze(2)).abs().float()
        log_dist = torch.log1p(dist_bp) / 10.0
        rel_diff = (rel_pos.unsqueeze(1) - rel_pos.unsqueeze(2)).abs()
        return torch.stack([sgn, log_dist, rel_diff, adj_next, adj_prev], dim=-1)  # (B, K, K, 5)

    def compute_locus_base_terms(
        self,
        f_cis: torch.Tensor,       # (B, K)
        f_cis_band: torch.Tensor,  # (B, K)
        geo: torch.Tensor,         # (B, K, 9)
        bio: torch.Tensor,         # (B, K, 8)
        h_1kb: torch.Tensor,       # (B, K, 1280)
        rbp_loc: torch.Tensor,     # (B, K, 126) in [0, 1]
        rbp_wid: torch.Tensor,     # (B, K, 126) in [0, 1]
        pas_coords: torch.Tensor,  # (B, K)
        valid_mask: torch.Tensor,  # (B, K) bool
    ) -> dict[str, torch.Tensor]:
        """Compute tissue-independent Term 1 (cis), Term 2 (geo+1kb), and RBP binding map Phi (B, K, 126)."""
        vm = valid_mask.float()
        rel_pos = geo[..., 0]  # (B, K)

        # ---- Term 1: Frozen MPRA Cis Anchor ----
        alpha_cis = F.softplus(self.theta_cis)
        term1_cis = alpha_cis * f_cis

        # ---- Kinetic Read-Through Features from Frozen f_cis ----
        cis_pos = F.softplus(f_cis) * vm
        cum_incl = torch.cumsum(cis_pos, dim=-1)
        cum_up = (cum_incl - cis_pos) / 10.0
        tot_cis = cis_pos.sum(dim=-1, keepdim=True)
        cum_dn = (tot_cis - cum_incl).clamp_min(0.0) / 10.0
        n_valid = vm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_cis = (f_cis * vm).sum(dim=-1, keepdim=True) / n_valid
        rel_cis = (f_cis - mean_cis) * vm
        pure_cis_logits = f_cis.masked_fill(~valid_mask, -1e9)
        pure_cis_p = F.softmax(pure_cis_logits, dim=-1) * vm

        kin_feats = torch.stack([
            f_cis * 0.25,
            f_cis_band * 0.25,
            cum_up,
            cum_dn,
            rel_cis * 0.25,
            pure_cis_p,
        ], dim=-1)  # (B, K, 6)

        # ---- Term 2: Competitive Geometry + Regularized 1-kb Context ----
        h_ctx = self.ctx_1kb_proj(h_1kb) * self.ctx_1kb_gate
        node_in = torch.cat([kin_feats, geo, bio, h_ctx], dim=-1)
        h = self.geo_in(node_in) * vm.unsqueeze(-1)
        pair_f = self.build_pair_features(pas_coords, rel_pos)
        for blk in self.geo_blocks:
            h = blk(h, pair_f, valid_mask)
        g_geo_raw = self.geo_head(h).squeeze(-1) * vm
        # Zero-center g_geo over valid PAS sites per locus for clean identifiability
        g_geo_mean = g_geo_raw.sum(dim=-1, keepdim=True) / n_valid
        term2_geo = (g_geo_raw - g_geo_mean) * vm

        # ---- Term 3 Basis: Non-Negative Identifiable RBP Binding Map Phi (B, K, R) ----
        w_loc = F.softplus(self.w_rbp_loc_raw).view(1, 1, -1)  # >= 0
        w_wid = F.softplus(self.w_rbp_wid_raw).view(1, 1, -1)  # >= 0
        pos_mod = 1.0 + 0.5 * torch.tanh(self.eta_rbp_pos.view(1, 1, -1) * (rel_pos.unsqueeze(-1) - 0.5))
        phi_rbp = (w_loc * rbp_loc + w_wid * rbp_wid) * pos_mod * vm.unsqueeze(-1)  # >= 0; ==0 when unbound!

        # Tissue-invariant baseline endogenous RBP effect
        term3_base = torch.einsum("bkr,r->bk", phi_rbp, self.rbp_base_alpha) * vm

        return {
            "alpha_cis": alpha_cis,
            "term1_cis": term1_cis,
            "term2_geo": term2_geo,
            "term3_base": term3_base,
            "phi_rbp": phi_rbp,
            "rel_pos": rel_pos,
        }

    def compose_state_logits(
        self,
        base: dict[str, torch.Tensor],
        valid_mask: torch.Tensor,          # (B, K)
        wui_weights: torch.Tensor,         # (B, K)
        a_rbp: torch.Tensor | None = None, # (B, R) or (B, T, R)
        global_len: torch.Tensor | None = None,  # (B,) or (B, T)
    ) -> dict[str, torch.Tensor]:
        """
        Combine Term 1 + Term 2 + Term 3 for 1 state (B, R) or T states (B, T, R) in parallel!
        Returns exact per-PAS logits, probabilities, and WUI in strict float32.
        """
        s_base = (base["term1_cis"] + base["term2_geo"] + base["term3_base"]).float()  # (B, K)
        phi = base["phi_rbp"].float()  # (B, K, R)
        rel_pos = base["rel_pos"].float()  # (B, K)
        wui_w = wui_weights.float()

        if a_rbp is None:
            logits = s_base.masked_fill(~valid_mask, -1e9)
            probs = F.softmax(logits, dim=-1)
            wui = (probs * wui_w).sum(dim=-1)
            return {"logits": logits, "probs": probs, "wui": wui}

        if a_rbp.ndim == 2:
            # Single state per sample: a_rbp (B, R)
            t3 = torch.einsum("bkr,br->bk", phi, a_rbp.float())
            if global_len is not None:
                t3 = t3 + global_len.float().unsqueeze(-1) * (rel_pos - 0.5)
            logits = (s_base + t3).masked_fill(~valid_mask, -1e9)
            probs = F.softmax(logits, dim=-1)
            wui = (probs * wui_w).sum(dim=-1)
            return {"logits": logits, "probs": probs, "wui": wui, "term3_state": t3}
        else:
            # T states in parallel: a_rbp (B, T, R), global_len (B, T)
            t3 = torch.einsum("bkr,btr->btk", phi, a_rbp.float())
            if global_len is not None:
                t3 = t3 + global_len.float().unsqueeze(-1) * (rel_pos.unsqueeze(1) - 0.5)
            logits = (s_base.unsqueeze(1) + t3).masked_fill(~valid_mask.unsqueeze(1), -1e9)
            probs = F.softmax(logits, dim=-1)
            wui = (probs * wui_w.unsqueeze(1)).sum(dim=-1)  # (B, T)
            return {"logits": logits, "probs": probs, "wui": wui, "term3_state": t3}

    def get_gtex_activity(
        self,
        rbp_z: torch.Tensor,          # (T, R) or (B, R)
        tissue_ids: torch.Tensor | None = None,
        use_delta: bool = True,
        delta_drop_p: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute a_r(c) = gamma_r * E_r(c) + delta_r(c) and observational gl_obs(c) = E(c) @ obs_global_len_w."""
        a = rbp_z.float() * self.gamma_rbp.float()
        gl = torch.matmul(rbp_z.float(), self.obs_global_len_w.float())
        if use_delta and tissue_ids is not None:
            d_a = self.delta_gtex(tissue_ids.long()).float()
            d_g = self.global_len_gtex(tissue_ids.long()).squeeze(-1).float()
            if self.training and delta_drop_p > 0.0:
                keep = (torch.rand(d_a.shape[:-1], device=d_a.device) >= delta_drop_p).float()
                d_a = d_a * keep.unsqueeze(-1)
                d_g = d_g * keep
            a = a + d_a
            gl = gl + d_g
        return a, gl

    def get_ps_activity(
        self,
        ps_tissue_ids: torch.Tensor,          # (B,)
        gtex_rbp_z_table: torch.Tensor,       # (50, 126)
        ps_to_gtex_idx: torch.Tensor,         # (53,) int (-1 if no GTEx match)
        use_delta: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_idx = ps_to_gtex_idx[ps_tissue_ids.long()]
        has_g = (g_idx >= 0)
        safe_g = g_idx.clamp_min(0).long()
        e_z = gtex_rbp_z_table[safe_g].float() * has_g.float().unsqueeze(-1)
        a = e_z * self.gamma_rbp.float()
        gl = torch.matmul(e_z, self.obs_global_len_w.float())
        if use_delta:
            a = a + self.delta_ps(ps_tissue_ids.long()).float()
            gl = gl + self.global_len_ps(ps_tissue_ids.long()).squeeze(-1).float()
        return a, gl

    def get_immune_activity(
        self,
        im_state_ids: torch.Tensor,          # (S,) or (B,)
        whole_blood_rbp_z: torch.Tensor,     # (126,)
        use_delta: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Anchor primary immune states on GTEx Whole_Blood RBP expression prior + state delta!
        e_z = whole_blood_rbp_z.float().unsqueeze(0).expand(im_state_ids.size(0), -1)
        a = e_z * self.gamma_rbp.float()
        gl = torch.matmul(e_z, self.obs_global_len_w.float())
        if use_delta:
            a = a + self.delta_im(im_state_ids.long()).float()
            gl = gl + self.global_len_im(im_state_ids.long()).squeeze(-1).float()
        return a, gl

    def calibrate_wui_to_pdui(self, wui: torch.Tensor, assay: str) -> torch.Tensor:
        w_cl = wui.float().clamp(1e-5, 1.0 - 1e-5)
        lw = torch.log(w_cl / (1.0 - w_cl))
        if assay == "gtex":
            kappa = F.softplus(self.cal_gtex_kappa).to(w_cl.device)
            beta = self.cal_gtex_beta.to(w_cl.device)
            return torch.sigmoid(kappa * lw + beta)
        elif assay == "immune":
            kappa = F.softplus(self.cal_im_kappa).to(w_cl.device)
            beta = self.cal_im_beta.to(w_cl.device)
            return torch.sigmoid(kappa * lw + beta)
        raise ValueError(assay)

    def regularization_loss(self) -> torch.Tensor:
        """L2 regularization encouraging parsimony in state residuals, RBP slopes, and p>n obs_global_len_w ridge."""
        return (
            1e-2 * (self.delta_gtex.weight ** 2).mean()
            + 5e-3 * (self.delta_ps.weight ** 2).mean()
            + 5e-3 * (self.delta_im.weight ** 2).mean()
            + 1e-3 * (self.gamma_rbp ** 2).mean()
            + 1e-3 * (self.rbp_base_alpha ** 2).mean()
            + 5e-2 * (self.obs_global_len_w ** 2).mean()
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CausalAPAv2Interventional(CausalAPAv2Endogenous):
    """
    CausalAPA-v2 Phase 3: Endogenous 3'UTR Geometry + Identifiable 126-RBP Trans-Activity
    + True Pearl do(RBP_r = 0) Counterfactual Knockdown Interventional Operator!

    Extends `CausalAPAv2Endogenous` cleanly (warm-startable from Phase 2 EMA checkpoint) with:
      1. True Pearl do(RBP_r = 0) counterfactual removal for all 126 eCLIP-mapped RBPs:
           In baseline s_ctrl, RBP r's localized binding contribution at PAS k is:
             w_eff_r * Phi_{k, r}, where w_eff_r = rbp_base_alpha[r] + a_c[c, r].
           Under do(RBP_r = 0):
             - Zero-shot / base counterfactual (`use_res=False`, strictly enforced on all 20 unseen RBPs):
                 Delta s_do(r=0) = -sp(kd_gamma_scale_raw) * w_eff_r * Phi_r
               (ZERO universal RBP-agnostic shortening bias; ZERO observational `obs_global_len_w` leakage!)
             - Seen-RBP interventional calibration residual (`use_res=True`, strictly 0.0 on heldout_20_rbps):
                 + m_res * (r_pos * Phi_r * (rel_pos - 0.5) + r_loc * b_loc_r + r_wid * b_wid_r + r_gl * (rel_pos - 0.5))
      2. Physically interpretable Biophysical Core-CPA Operator for the 10 recovered core CPA
         subunits NOT in 126-eCLIP (NUDT21, CPSF1/2/3/3L/4/7, CSTF1/3, FIP1L1), acting on 19
         pure local sequence + physical complex-partner (CPSF6, CSTF2, CSTF2T, PABPN1) features.
      3. Strictly Perturbation-Response Covariate-Deconfounded Affected-Gene Sensitivity Heads:
         ZERO `gini_comp`, ZERO baseline `p_ctrl`-only entropy, ZERO TPM/UTR_span/n_pas shortcuts!
    """

    def __init__(
        self,
        n_rbps: int = 126,
        d_1kb_in: int = 1280,
        d_1kb_bottleneck: int = 64,
        d_geo: int = 128,
        n_geo_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
        n_gtex_tissues: int = 50,
        n_ps_tissues: int = 53,
        n_im_states: int = 3,
        n_kd_cells: int = 3,
        n_core_cpa: int = 10,
        cpa_partner_indices: tuple[int, ...] = (11, 12, 13, 76),
    ):
        super().__init__(
            n_rbps=n_rbps,
            d_1kb_in=d_1kb_in,
            d_1kb_bottleneck=d_1kb_bottleneck,
            d_geo=d_geo,
            n_geo_layers=n_geo_layers,
            n_heads=n_heads,
            dropout=dropout,
            n_gtex_tissues=n_gtex_tissues,
            n_ps_tissues=n_ps_tissues,
            n_im_states=n_im_states,
        )
        self.n_kd_cells = n_kd_cells
        self.n_core_cpa = n_core_cpa
        self.cpa_partner_indices = tuple(int(i) for i in cpa_partner_indices)
        self.d_cpa_feat = 2 + 8 + 1 + 2 * len(self.cpa_partner_indices)  # 19 biophysical features

        # Baseline cell-line states for KD assays (BE2C=0, HepG2=1, K562=2)
        self.delta_kd_cell = nn.Embedding(n_kd_cells, n_rbps)
        self.global_len_kd_cell = nn.Embedding(n_kd_cells, 1)
        nn.init.zeros_(self.delta_kd_cell.weight)
        nn.init.zeros_(self.global_len_kd_cell.weight)

        # ---- Shared Zero-Shot Pearl do(RBP_r=0) Counterfactual Removal Scale (Strictly Positive; softplus(0.5413)=1.0) ----
        # NO kd_univ_pos_slope / kd_univ_loc_slope / kd_univ_wid_slope (universal shortening bias permanently deleted!)
        self.kd_gamma_scale_raw = nn.Parameter(torch.tensor(0.5413))

        # ---- Seen-RBP Interventional Calibration Residuals (Strictly 0.0 on 20 Unseen RBPs; 50% dropped in train!) ----
        self.kd_res_loc = nn.Parameter(torch.zeros(n_rbps))
        self.kd_res_wid = nn.Parameter(torch.zeros(n_rbps))
        self.kd_res_pos = nn.Parameter(torch.zeros(n_rbps))
        self.kd_res_gl = nn.Parameter(torch.zeros(n_rbps))

        # ---- 10 Core CPA Subunit Biophysical Interventional Operator (NUDT21, CPSF1/2/3/3L/4/7, CSTF1/3, FIP1L1) ----
        self.cpa_feat_w = nn.Parameter(torch.zeros(n_core_cpa, self.d_cpa_feat))
        self.cpa_pos_w = nn.Parameter(torch.zeros(n_core_cpa, self.d_cpa_feat))
        self.cpa_global_len = nn.Parameter(torch.zeros(n_core_cpa))

        # ---- Strictly Perturbation-Response Affected-Gene Sensitivity Heads (ZERO gini_comp / TPM / Span / n_pas!) ----
        self.eclip_aff_head = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.cpa_aff_head = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Positive monotonic assay magnitude scales & direction logit temperatures
        self.kd_trend_mag_raw = nn.Parameter(torch.tensor(1.5))
        self.kd_labrat_mag_raw = nn.Parameter(torch.tensor(0.5))
        self.kd_dir_temp_raw = nn.Parameter(torch.tensor(2.5))

    def get_kd_cell_ctrl_activity(self, cell_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return baseline (a_ctrl, gl_ctrl) for KD assay cell lines (BE2C, HepG2, K562)."""
        c = cell_ids.long()
        return self.delta_kd_cell(c).float(), self.global_len_kd_cell(c).squeeze(-1).float()

    def build_cpa_biophysical_features(
        self,
        f_cis: torch.Tensor,      # (B, K)
        f_cis_band: torch.Tensor, # (B, K)
        bio: torch.Tensor,        # (B, K, 8)
        rel_pos: torch.Tensor,    # (B, K)
        rbp_loc: torch.Tensor,    # (B, K, 126)
        rbp_wid: torch.Tensor,    # (B, K, 126)
    ) -> torch.Tensor:
        """19 pure local biophysical features per PAS (ZERO global UTR_span or n_pas shortcuts!)."""
        p_idx = list(self.cpa_partner_indices)
        return torch.cat([
            (f_cis * 0.25).unsqueeze(-1),
            (f_cis_band * 0.25).unsqueeze(-1),
            bio.float(),
            (rel_pos - 0.5).unsqueeze(-1),
            rbp_loc[..., p_idx].float(),
            rbp_wid[..., p_idx].float(),
        ], dim=-1)  # (B, K, 19)

    def predict_eclip_kd(
        self,
        base: dict[str, torch.Tensor],
        rbp_loc: torch.Tensor,       # (B, K, 126)
        rbp_wid: torch.Tensor,       # (B, K, 126)
        valid_mask: torch.Tensor,    # (B, K) bool
        wui_weights: torch.Tensor,   # (B, K)
        r_idx: torch.Tensor,         # (B,) int in 0..125
        cell_ids: torch.Tensor,      # (B,) int in 0..2
        use_res: bool = True,
        res_drop_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Exact Pearl do(RBP_r = 0) counterfactual intervention for eCLIP-126 RBPs."""
        dev = base["term1_cis"].device
        B = r_idx.size(0)
        ar = torch.arange(B, device=dev)
        r = r_idx.long().to(dev)
        vm = valid_mask.to(dev)
        vm_f = vm.float()
        wui_w = wui_weights.float().to(dev)
        rel_pos = base["rel_pos"].float()  # (B, K)
        u_c = rel_pos - 0.5

        # Baseline control cell-line distribution
        a_c, gl_c = self.get_kd_cell_ctrl_activity(cell_ids.to(self.delta_kd_cell.weight.device))
        a_c_dev = a_c.to(dev)
        gl_c_dev = gl_c.to(dev)
        o_ctrl = self.compose_state_logits(base, vm, wui_w, a_c_dev, gl_c_dev)
        s_ctrl = o_ctrl["logits"]  # (B, K) with -1e9 masked
        p_ctrl = o_ctrl["probs"]   # (B, K)
        wui_ctrl = o_ctrl["wui"]   # (B,)

        # Gather exact target RBP binding channels for each sample's knocked-down RBP r_b
        phi_r = base["phi_rbp"][ar, :, r].float() * vm_f   # (B, K) >= 0
        bloc_r = rbp_loc.to(dev)[ar, :, r].float() * vm_f  # (B, K) in [0, 1]
        bwid_r = rbp_wid.to(dev)[ar, :, r].float() * vm_f  # (B, K) in [0, 1]

        # True Pearl do(RBP_r = 0): remove RBP r's FULL baseline active contribution (rbp_base_alpha[r] + a_c[b, r]) * phi_r
        k_g = F.softplus(self.kd_gamma_scale_raw).to(dev)
        a_c_r = a_c_dev[ar, r].float()                            # (B,)
        w_eff_r = self.rbp_base_alpha.to(dev)[r].float() + a_c_r  # (B,)

        # Pure zero-shot counterfactual removal (ZERO universal shortening bias, ZERO obs_global_len_w!)
        ds_kd = (-k_g * w_eff_r).unsqueeze(-1) * phi_r

        if use_res:
            m_res = torch.ones(B, device=dev)
            if self.training and res_drop_p > 0.0:
                m_res = (torch.rand(B, device=dev) >= res_drop_p).float()
            r_loc = m_res * self.kd_res_loc.to(dev)[r].float()
            r_wid = m_res * self.kd_res_wid.to(dev)[r].float()
            r_pos = m_res * self.kd_res_pos.to(dev)[r].float()
            r_gl = m_res * self.kd_res_gl.to(dev)[r].float()
            ds_kd = ds_kd + (
                r_pos.unsqueeze(-1) * phi_r * u_c
                + r_loc.unsqueeze(-1) * bloc_r
                + r_wid.unsqueeze(-1) * bwid_r
                + r_gl.unsqueeze(-1) * u_c
            )

        ds_kd = ds_kd * vm_f
        s_kd = (s_ctrl + ds_kd).masked_fill(~vm, -1e9)
        p_kd = F.softmax(s_kd, dim=-1)
        wui_kd = (p_kd * wui_w).sum(dim=-1)
        delta_wui = wui_kd - wui_ctrl

        # Exact numerically stable KL(p_kd || p_ctrl) (zero log(0) / 0*inf risk!)
        log_p_kd = F.log_softmax(s_kd, dim=-1)
        log_p_ctrl = F.log_softmax(s_ctrl, dim=-1)
        kl_diff = (log_p_kd - log_p_ctrl).masked_fill(~vm, 0.0)
        kl_shift = (p_kd * kl_diff * vm_f).sum(dim=-1).clamp_min(0.0)

        # 6 strictly perturbation-response & target-RBP binding features (ZERO gini_comp / baseline entropy!)
        max_abs_dpau = (torch.sqrt((p_kd - p_ctrl) ** 2 + 1e-8) * vm_f).max(dim=-1).values
        # CRITICAL: add eps BEFORE sqrt so d/dp sqrt(p) NEVER explodes to +inf at p==0 (padded PAS)!
        p_sqrt = torch.sqrt(p_ctrl.clamp_min(0.0) + 1e-6) * vm_f
        bloc_max = (p_sqrt * bloc_r).max(dim=-1).values
        bwid_max = (p_sqrt * bwid_r).max(dim=-1).values
        bloc_mean = (p_ctrl * bloc_r * vm_f).sum(dim=-1)

        sens_x = torch.stack([
            torch.sqrt(delta_wui ** 2 + 1e-8) * 5.0,
            kl_shift.clamp_max(5.0) * 5.0,
            max_abs_dpau * 5.0,
            bloc_max,
            bwid_max,
            bloc_mean,
        ], dim=-1)  # (B, 6)
        head_dev = next(self.eclip_aff_head.parameters()).device
        aff_logit = self.eclip_aff_head(sens_x.to(head_dev)).squeeze(-1).to(dev)

        return {
            "delta_wui": delta_wui,
            "kl_shift": kl_shift,
            "aff_logit": aff_logit,
            "p_ctrl": p_ctrl,
            "p_kd": p_kd,
            "max_abs_dpau": max_abs_dpau,
            "bloc_max": bloc_max,
            "bloc_mean": bloc_mean,
        }

    def predict_cpa_kd(
        self,
        base: dict[str, torch.Tensor],
        f_cis: torch.Tensor,         # (B, K)
        f_cis_band: torch.Tensor,    # (B, K)
        bio: torch.Tensor,           # (B, K, 8)
        rbp_loc: torch.Tensor,       # (B, K, 126)
        rbp_wid: torch.Tensor,       # (B, K, 126)
        valid_mask: torch.Tensor,    # (B, K) bool
        wui_weights: torch.Tensor,   # (B, K)
        cpa_idx: torch.Tensor,       # (B,) int in 0..9
        cell_ids: torch.Tensor,      # (B,) int in 0..2
    ) -> dict[str, torch.Tensor]:
        """Biophysical interventional operator for the 10 recovered non-eCLIP Core CPA subunits."""
        dev = base["term1_cis"].device
        c_i = cpa_idx.long().to(dev)
        vm = valid_mask.to(dev)
        vm_f = vm.float()
        wui_w = wui_weights.float().to(dev)
        rel_pos = base["rel_pos"].float()
        u_c = rel_pos - 0.5

        a_c, gl_c = self.get_kd_cell_ctrl_activity(cell_ids.to(self.delta_kd_cell.weight.device))
        o_ctrl = self.compose_state_logits(base, vm, wui_w, a_c.to(dev), gl_c.to(dev))
        s_ctrl = o_ctrl["logits"]
        p_ctrl = o_ctrl["probs"]
        wui_ctrl = o_ctrl["wui"]

        z_cpa = self.build_cpa_biophysical_features(
            f_cis.to(dev), f_cis_band.to(dev), bio.to(dev), rel_pos, rbp_loc.to(dev), rbp_wid.to(dev)
        )  # (B, K, 19)
        w_f = self.cpa_feat_w.to(dev)[c_i]        # (B, 19)
        w_p = self.cpa_pos_w.to(dev)[c_i]         # (B, 19)
        gl_m = self.cpa_global_len.to(dev)[c_i]   # (B,)

        ds_feat = torch.einsum("bkd,bd->bk", z_cpa, w_f)
        ds_pos = torch.einsum("bkd,bd->bk", z_cpa, w_p) * u_c
        ds_kd = (ds_feat + ds_pos + gl_m.unsqueeze(-1) * u_c) * vm_f

        s_kd = (s_ctrl + ds_kd).masked_fill(~vm, -1e9)
        p_kd = F.softmax(s_kd, dim=-1)
        wui_kd = (p_kd * wui_w).sum(dim=-1)
        delta_wui = wui_kd - wui_ctrl
        log_p_kd = F.log_softmax(s_kd, dim=-1)
        log_p_ctrl = F.log_softmax(s_ctrl, dim=-1)
        kl_diff = (log_p_kd - log_p_ctrl).masked_fill(~vm, 0.0)
        kl_shift = (p_kd * kl_diff * vm_f).sum(dim=-1).clamp_min(0.0)

        # 6 strictly perturbation-response & Core-CPA biophysical features (ZERO gini_comp / baseline entropy!)
        max_abs_dpau = (torch.sqrt((p_kd - p_ctrl) ** 2 + 1e-8) * vm_f).max(dim=-1).values
        ds_mean = (p_ctrl * ds_kd * vm_f).sum(dim=-1, keepdim=True)
        ds_std = torch.sqrt((p_ctrl * (ds_kd - ds_mean) ** 2 * vm_f).sum(dim=-1) + 1e-6)
        # Expected TGTA + CPSF6 and Core-CPA partner binding weighted by p_ctrl (invariant to n_pas!)
        tgta_act = (p_ctrl * (bio.to(dev)[..., 1].float() + rbp_loc.to(dev)[..., self.cpa_partner_indices[0]].float()) * vm_f).sum(dim=-1)
        partner_loc_mean = (p_ctrl * rbp_loc.to(dev)[..., list(self.cpa_partner_indices)].float().mean(dim=-1) * vm_f).sum(dim=-1)

        sens_x = torch.stack([
            torch.sqrt(delta_wui ** 2 + 1e-8) * 5.0,
            kl_shift.clamp_max(5.0) * 5.0,
            max_abs_dpau * 5.0,
            ds_std,
            tgta_act,
            partner_loc_mean,
        ], dim=-1)
        head_dev = next(self.cpa_aff_head.parameters()).device
        aff_logit = self.cpa_aff_head(sens_x.to(head_dev)).squeeze(-1).to(dev)

        return {
            "delta_wui": delta_wui,
            "kl_shift": kl_shift,
            "aff_logit": aff_logit,
            "p_ctrl": p_ctrl,
            "p_kd": p_kd,
            "max_abs_dpau": max_abs_dpau,
        }

    def phase3_regularization_loss(self) -> torch.Tensor:
        """
        Strong ridge shrinkage on `obs_global_len_w`, `kd_res_gl`, `cpa_global_len`, and `ctx_1kb_gate`
        so sequence-agnostic global slopes never swamp localized binding terms `phi_r / bloc_r / bwid_r`!
        """
        return (
            1e-2 * (self.delta_gtex.weight ** 2).mean()
            + 5e-3 * (self.delta_ps.weight ** 2).mean()
            + 5e-3 * (self.delta_im.weight ** 2).mean()
            + 2e-2 * (self.delta_kd_cell.weight ** 2).mean()
            + 2e-3 * (self.gamma_rbp ** 2).mean()
            + 2e-3 * (self.rbp_base_alpha ** 2).mean()
            + 5e-2 * (self.obs_global_len_w ** 2).mean()
            + 2e-2 * (self.ctx_1kb_gate ** 2)
            + 1e-2 * (
                (self.kd_res_loc ** 2).mean()
                + (self.kd_res_wid ** 2).mean()
                + (self.kd_res_pos ** 2).mean()
            )
            + 5e-2 * (self.kd_res_gl ** 2).sum()       # per-RBP ridge prevents sequence-agnostic global slope dominance!
            + 5e-3 * ((self.cpa_feat_w ** 2).mean() + (self.cpa_pos_w ** 2).mean())
            + 5e-2 * (self.cpa_global_len ** 2).sum()  # per-subunit ridge forces Core-CPA biophysical features to carry rank!
        )


# ==============================================================================
# Unified End-to-End Model: `ImmunoASOUnified` (Fusion Stage 1)
# ==============================================================================
class ImmunoASOUnified(nn.Module):
    """
    ImmunoASO Unified End-to-End Causal APA Model (Single Checkpoint).

    Bundles `self.cis_encoder` (`CisEncoderV2`) + monotonicity-safe endogenous multi-PAS
    geometry (`use_h1kb=False`) + identifiable 126-RBP trans-activity + true Pearl
    `do(RBP_r = 0)` counterfactual knockdown & 10 Core-CPA biophysical operators into ONE
    end-to-end jointly-trained model saved in a single checkpoint.

    Structural Guarantees:
      1. `use_h1kb = False` permanently: eliminates opaque 1,280-dim `h_1kb` SNP-noise branch.
         All 1,024-nt sequence information enters strictly through interpretable 126-RBP
         binding probabilities (`rbp_loc`, `rbp_wid`).
      2. Exact Monotonicity-Safe Decomposition:
           `term1_cis = alpha_cis * f_cis + alpha_band * f_cis_band`
         with `alpha_cis = softplus(theta_cis) > 0` and `alpha_band = softplus(theta_band) > 0`
         applied strictly pointwise OUTSIDE cross-PAS attention (`geo_blocks`), so perturbing
         PAS `k`'s cis strength mathematically CANNOT corrupt or flip relative logits of
         unperturbed PASs `j1, j2 != k`.
      3. Two clean ablation configs for `term2_geo`:
         - Config B (`geo_uses_rbp=False`): `geo_blocks` receives strictly `[geo (9), bio (8)]`
           + exact `int64` `dist_bp` pairwise attention bias (100% of 126-RBP effects flow
           exclusively through `term3`).
         - Config A (`geo_uses_rbp=True`): `geo_blocks` receives
           `[geo (9), bio (8), tanh(rbp_geo_gate) * 0.25 * rbp_geo_proj(rbp_loc, rbp_wid)]`.
      4. All Wave-2 P0 Causal Guarantees Preserved:
         - Exact `int64` coordinate subtraction (`0.0 bp` error at 249-Mb coordinates).
         - Decoupled observational tissue global-length head `obs_global_len_w` (ZERO KD
           gradients into `obs_global_len_w` or `gamma_rbp`, protecting `CPSF6` against
           Simpson's Paradox).
         - True Pearl `do(RBP_r = 0)` removal `(-k_g * (rbp_base_alpha[r] + a_c[c, r])) * phi_r`
           with ZERO universal shortening bias (no `kd_univ_pos_slope`).
         - Seen-RBP calibration residuals (`kd_res_pos/loc/wid/gl`) strictly `0.0` on all 20
           held-out unseen RBPs and per-RBP `.sum()` L2-regularized.
         - Deconfounded `eclip_aff_head` & `cpa_aff_head` (NO `gini_comp` / TPM / span / n_pas).
    """

    def __init__(
        self,
        cis_config: dict | None = None,
        geo_uses_rbp: bool = False,
        d_rbp_geo: int = 32,
        n_rbps: int = 126,
        d_geo: int = 128,
        n_geo_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
        n_gtex_tissues: int = 50,
        n_ps_tissues: int = 53,
        n_im_states: int = 3,
        n_kd_cells: int = 3,
        n_core_cpa: int = 10,
        cpa_partner_indices: tuple[int, ...] = (11, 12, 13, 76),
    ):
        super().__init__()
        self.use_h1kb = False
        self.geo_uses_rbp = bool(geo_uses_rbp)
        self.d_rbp_geo = int(d_rbp_geo)
        self.n_rbps = int(n_rbps)
        self.d_geo = int(d_geo)
        self.n_kd_cells = int(n_kd_cells)
        self.n_core_cpa = int(n_core_cpa)
        self.cpa_partner_indices = tuple(int(i) for i in cpa_partner_indices)
        self.d_cpa_feat = 2 + 8 + 1 + 2 * len(self.cpa_partner_indices)  # 19 biophysical features

        # ---- Bundled Live Cis Encoder (205-nt Pure-Local Shift-Equivariant ResNet) ----
        default_cis_cfg = {
            "in_channels": 4,
            "channels": 128,
            "dilations": [1, 1, 2, 2, 4, 4, 8, 8, 4, 2],
            "kernel_size": 3,
            "dropout": 0.05,
            "n_libraries": 12,
            "seq_len": 205,
        }
        if cis_config is not None:
            default_cis_cfg.update(cis_config)
        self.cis_config = default_cis_cfg
        self.cis_encoder = CisEncoderV2(**self.cis_config)

        # ---- Term 1: Strictly Pointwise Monotonic Cis Anchor (OUTSIDE cross-PAS attention!) ----
        # softplus(0.5413) = 1.0; softplus(-2.2) ≈ 0.105 (small positive secondary band calibration)
        self.theta_cis = nn.Parameter(torch.tensor(0.5413))
        self.theta_band = nn.Parameter(torch.tensor(-2.2))

        # ---- Term 2: Endogenous Multi-PAS Geometry (NO h_1kb, NO f_cis in attention!) ----
        if self.geo_uses_rbp:
            self.rbp_geo_proj = nn.Sequential(
                nn.LayerNorm(self.n_rbps * 2),
                nn.Dropout(0.20),
                nn.Linear(self.n_rbps * 2, self.d_rbp_geo),
                nn.LayerNorm(self.d_rbp_geo),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            # Bounded small gate: tanh(rbp_geo_gate) * 0.25 (initialized ~0.05)
            self.rbp_geo_gate = nn.Parameter(torch.tensor(0.2))
            node_in_dim = 9 + 8 + self.d_rbp_geo
        else:
            self.rbp_geo_proj = None
            self.rbp_geo_gate = None
            node_in_dim = 9 + 8

        self.geo_in = nn.Sequential(
            nn.Linear(node_in_dim, self.d_geo),
            nn.LayerNorm(self.d_geo),
            nn.GELU(),
        )
        self.geo_blocks = nn.ModuleList([
            GeoCompetitiveAttentionBlock(d_model=self.d_geo, n_heads=n_heads, dropout=dropout)
            for _ in range(n_geo_layers)
        ])
        self.geo_head = nn.Sequential(
            nn.LayerNorm(self.d_geo),
            nn.Linear(self.d_geo, self.d_geo // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_geo // 2, 1),
        )

        # ---- Term 3: Identifiable 126-RBP Trans Activity x Sequence-Derived Binding ----
        self.w_rbp_loc_raw = nn.Parameter(torch.full((self.n_rbps,), -0.5))
        self.w_rbp_wid_raw = nn.Parameter(torch.full((self.n_rbps,), -1.2))
        self.eta_rbp_pos = nn.Parameter(torch.zeros(self.n_rbps))
        self.rbp_base_alpha = nn.Parameter(torch.zeros(self.n_rbps))
        self.gamma_rbp = nn.Parameter(torch.zeros(self.n_rbps))

        self.delta_gtex = nn.Embedding(n_gtex_tissues, self.n_rbps)
        self.delta_ps = nn.Embedding(n_ps_tissues, self.n_rbps)
        self.delta_im = nn.Embedding(n_im_states, self.n_rbps)
        nn.init.zeros_(self.delta_gtex.weight)
        nn.init.zeros_(self.delta_ps.weight)
        nn.init.zeros_(self.delta_im.weight)

        # Decoupled observational tissue global-length head (ZERO KD gradients!)
        self.obs_global_len_w = nn.Parameter(torch.zeros(self.n_rbps))
        self.global_len_gtex = nn.Embedding(n_gtex_tissues, 1)
        self.global_len_ps = nn.Embedding(n_ps_tissues, 1)
        self.global_len_im = nn.Embedding(n_im_states, 1)
        nn.init.zeros_(self.global_len_gtex.weight)
        nn.init.zeros_(self.global_len_ps.weight)
        nn.init.zeros_(self.global_len_im.weight)

        # Monotonic 2-Parameter Assay Calibration (Latent WUI -> DaPars2 PDUI)
        self.cal_gtex_kappa = nn.Parameter(torch.tensor(0.5413))
        self.cal_gtex_beta = nn.Parameter(torch.tensor(0.0))
        self.cal_im_kappa = nn.Parameter(torch.tensor(0.5413))
        self.cal_im_beta = nn.Parameter(torch.tensor(0.0))

        # ---- Pearl do(RBP_r = 0) Counterfactual Knockdown & Core-CPA Operators ----
        self.delta_kd_cell = nn.Embedding(self.n_kd_cells, self.n_rbps)
        self.global_len_kd_cell = nn.Embedding(self.n_kd_cells, 1)
        nn.init.zeros_(self.delta_kd_cell.weight)
        nn.init.zeros_(self.global_len_kd_cell.weight)

        # Strictly positive shared Pearl removal scale (ZERO universal shortening bias!)
        self.kd_gamma_scale_raw = nn.Parameter(torch.tensor(0.5413))

        # Seen-RBP calibration residuals (strictly 0.0 on heldout_20_rbps; per-RBP .sum() L2!)
        self.kd_res_loc = nn.Parameter(torch.zeros(self.n_rbps))
        self.kd_res_wid = nn.Parameter(torch.zeros(self.n_rbps))
        self.kd_res_pos = nn.Parameter(torch.zeros(self.n_rbps))
        self.kd_res_gl = nn.Parameter(torch.zeros(self.n_rbps))

        # 10 Core CPA Subunit Biophysical Interventional Operators
        self.cpa_feat_w = nn.Parameter(torch.zeros(self.n_core_cpa, self.d_cpa_feat))
        self.cpa_pos_w = nn.Parameter(torch.zeros(self.n_core_cpa, self.d_cpa_feat))
        self.cpa_global_len = nn.Parameter(torch.zeros(self.n_core_cpa))

        # Strictly Perturbation-Response Covariate-Deconfounded Affected-Gene Heads (NO gini_comp!)
        self.eclip_aff_head = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.cpa_aff_head = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.kd_trend_mag_raw = nn.Parameter(torch.tensor(1.5))
        self.kd_labrat_mag_raw = nn.Parameter(torch.tensor(0.5))
        self.kd_dir_temp_raw = nn.Parameter(torch.tensor(2.5))

    def set_cis_bn_eval(self) -> None:
        """Freeze BatchNorm1d running stats inside `cis_encoder` during joint fine-tuning (affine weights stay trainable)."""
        for m in self.cis_encoder.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()

    def forward_cis_mpra(
        self,
        x_oh: torch.Tensor,
        lib_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run bundled `CisEncoderV2` for MPRA training/evaluation (pass `lib_ids=None` for variant/human scoring)."""
        return self.cis_encoder(x_oh.float(), lib_ids=lib_ids)

    def encode_cis_205(self, x_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Library-free intrinsic cis encoding from (N, 4, 205) one-hot DNA -> (f_cis, f_cis_band).
        Uses logsumexp difference for numerically exact float32 gradients matching log(p_band/(1-p_band)).
        """
        oc = self.cis_encoder(x_oh.float(), lib_ids=None)
        f_cis = oc["f_cis"].float()
        l206 = oc["logits_206"].float()
        lse_in = torch.logsumexp(l206[:, 77:127], dim=-1)
        lse_out = torch.logsumexp(torch.cat([l206[:, :77], l206[:, 127:]], dim=-1), dim=-1)
        # Matches log(clamp(p_band, 1e-7, 1-1e-7) / (1 - clamp(p_band, ...))) to float32 precision
        f_cis_band = (lse_in - lse_out).clamp(-16.118095, 16.118095)
        return f_cis, f_cis_band

    def encode_cis_loci(
        self,
        pas_205_u8: torch.Tensor,   # (B, K, 205) uint8/long
        valid_mask: torch.Tensor,   # (B, K) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack ONLY valid PAS sites -> live `self.cis_encoder` -> scatter back to padded (B, K) tensors."""
        B, K = valid_mask.shape
        dev = pas_205_u8.device
        flat_idx = valid_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if flat_idx.numel() == 0:
            z = torch.zeros((B, K), device=dev, dtype=torch.float32)
            return z, z
        u8_v = pas_205_u8.reshape(-1, pas_205_u8.size(-1))[flat_idx]
        oh_v = F.one_hot(u8_v.long().clamp(0, 4), num_classes=5)[..., :4].permute(0, 2, 1).contiguous().float()
        fc_v, fcb_v = self.encode_cis_205(oh_v)
        f_cis = torch.zeros(B * K, device=dev, dtype=torch.float32).scatter(0, flat_idx, fc_v).view(B, K)
        f_cis_band = torch.zeros(B * K, device=dev, dtype=torch.float32).scatter(0, flat_idx, fcb_v).view(B, K)
        return f_cis, f_cis_band

    def build_pair_features(
        self,
        pas_coords: torch.Tensor,  # (B, K) int/float
        rel_pos: torch.Tensor,     # (B, K) float in [0, 1]
    ) -> torch.Tensor:
        B, K = pas_coords.shape
        idx = torch.arange(K, device=pas_coords.device)
        diff_idx = idx.unsqueeze(0) - idx.unsqueeze(1)  # (K, K): j - i
        sgn = torch.sign(diff_idx).float().unsqueeze(0).expand(B, -1, -1)
        adj_next = (diff_idx == 1).float().unsqueeze(0).expand(B, -1, -1)
        adj_prev = (diff_idx == -1).float().unsqueeze(0).expand(B, -1, -1)
        # Exact int64 coordinate subtraction -> 0.0 bp error at 249-Mb chromosome coordinates!
        dist_bp = (pas_coords.to(torch.int64).unsqueeze(1) - pas_coords.to(torch.int64).unsqueeze(2)).abs().float()
        log_dist = torch.log1p(dist_bp) / 10.0
        rel_diff = (rel_pos.unsqueeze(1) - rel_pos.unsqueeze(2)).abs()
        return torch.stack([sgn, log_dist, rel_diff, adj_next, adj_prev], dim=-1)  # (B, K, K, 5)

    def compute_locus_base_terms(
        self,
        f_cis: torch.Tensor,                    # (B, K)
        f_cis_band: torch.Tensor,               # (B, K)
        geo: torch.Tensor,                      # (B, K, 9)
        bio: torch.Tensor,                      # (B, K, 8)
        h_1kb: torch.Tensor | None = None,      # IGNORED (use_h1kb=False); kept for caller compatibility
        rbp_loc: torch.Tensor | None = None,    # (B, K, 126) in [0, 1]
        rbp_wid: torch.Tensor | None = None,    # (B, K, 126) in [0, 1]
        pas_coords: torch.Tensor | None = None, # (B, K)
        valid_mask: torch.Tensor | None = None, # (B, K) bool
    ) -> dict[str, torch.Tensor]:
        """Compute tissue-independent Term 1 (pointwise cis), Term 2 (h_1kb-free geo), and RBP map Phi."""
        _ = h_1kb  # Explicitly ignored: use_h1kb == False
        if rbp_loc is None or rbp_wid is None or pas_coords is None or valid_mask is None:
            raise ValueError("rbp_loc, rbp_wid, pas_coords, and valid_mask must be provided")

        vm = valid_mask.float()
        n_valid = vm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        rel_pos = geo[..., 0].float()

        # ---- Term 1: Strictly Pointwise Monotonic Cis Anchor (OUTSIDE cross-PAS attention!) ----
        alpha_cis = F.softplus(self.theta_cis)
        alpha_band = F.softplus(self.theta_band)
        term1_cis = (alpha_cis * f_cis.float() + alpha_band * f_cis_band.float()) * vm

        # ---- Term 2: Competitive Locus Geometry (ZERO h_1kb, ZERO f_cis cross-PAS coupling!) ----
        if self.geo_uses_rbp and self.rbp_geo_proj is not None and self.rbp_geo_gate is not None:
            rbp_cat = torch.cat([rbp_loc.float(), rbp_wid.float()], dim=-1)
            gate_eff = torch.tanh(self.rbp_geo_gate) * 0.25
            h_rbp_geo = self.rbp_geo_proj(rbp_cat) * gate_eff
            node_in = torch.cat([geo.float(), bio.float(), h_rbp_geo], dim=-1)
        else:
            node_in = torch.cat([geo.float(), bio.float()], dim=-1)

        h = self.geo_in(node_in) * vm.unsqueeze(-1)
        pair_f = self.build_pair_features(pas_coords, rel_pos)
        for blk in self.geo_blocks:
            h = blk(h, pair_f, valid_mask)
        g_geo_raw = self.geo_head(h).squeeze(-1) * vm
        g_geo_mean = g_geo_raw.sum(dim=-1, keepdim=True) / n_valid
        term2_geo = (g_geo_raw - g_geo_mean) * vm

        # ---- Term 3 Basis: Non-Negative Identifiable 126-RBP Binding Map Phi (B, K, 126) ----
        w_loc = F.softplus(self.w_rbp_loc_raw).view(1, 1, -1)
        w_wid = F.softplus(self.w_rbp_wid_raw).view(1, 1, -1)
        pos_mod = 1.0 + 0.5 * torch.tanh(self.eta_rbp_pos.view(1, 1, -1) * (rel_pos.unsqueeze(-1) - 0.5))
        phi_rbp = (w_loc * rbp_loc.float() + w_wid * rbp_wid.float()) * pos_mod * vm.unsqueeze(-1)
        term3_base = torch.einsum("bkr,r->bk", phi_rbp, self.rbp_base_alpha.float()) * vm

        return {
            "alpha_cis": alpha_cis,
            "alpha_band": alpha_band,
            "term1_cis": term1_cis,
            "term2_geo": term2_geo,
            "term3_base": term3_base,
            "phi_rbp": phi_rbp,
            "rel_pos": rel_pos,
        }

    def compose_state_logits(
        self,
        base: dict[str, torch.Tensor],
        valid_mask: torch.Tensor,
        wui_weights: torch.Tensor,
        a_rbp: torch.Tensor | None = None,
        global_len: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Combine Term 1 + Term 2 + Term 3 for 1 state (B, R) or T states (B, T, R) in strict float32."""
        s_base = (base["term1_cis"] + base["term2_geo"] + base["term3_base"]).float()
        phi = base["phi_rbp"].float()
        rel_pos = base["rel_pos"].float()
        wui_w = wui_weights.float()

        if a_rbp is None:
            logits = s_base.masked_fill(~valid_mask, -1e9)
            probs = F.softmax(logits, dim=-1)
            wui = (probs * wui_w).sum(dim=-1)
            return {"logits": logits, "probs": probs, "wui": wui}

        if a_rbp.ndim == 2:
            t3 = torch.einsum("bkr,br->bk", phi, a_rbp.float())
            if global_len is not None:
                t3 = t3 + global_len.float().unsqueeze(-1) * (rel_pos - 0.5)
            logits = (s_base + t3).masked_fill(~valid_mask, -1e9)
            probs = F.softmax(logits, dim=-1)
            wui = (probs * wui_w).sum(dim=-1)
            return {"logits": logits, "probs": probs, "wui": wui, "term3_state": t3}
        else:
            t3 = torch.einsum("bkr,btr->btk", phi, a_rbp.float())
            if global_len is not None:
                t3 = t3 + global_len.float().unsqueeze(-1) * (rel_pos.unsqueeze(1) - 0.5)
            logits = (s_base.unsqueeze(1) + t3).masked_fill(~valid_mask.unsqueeze(1), -1e9)
            probs = F.softmax(logits, dim=-1)
            wui = (probs * wui_w.unsqueeze(1)).sum(dim=-1)
            return {"logits": logits, "probs": probs, "wui": wui, "term3_state": t3}

    def get_gtex_activity(
        self,
        rbp_z: torch.Tensor,
        tissue_ids: torch.Tensor | None = None,
        use_delta: bool = True,
        delta_drop_p: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = rbp_z.float() * self.gamma_rbp.float()
        gl = torch.matmul(rbp_z.float(), self.obs_global_len_w.float())
        if use_delta and tissue_ids is not None:
            d_a = self.delta_gtex(tissue_ids.long()).float()
            d_g = self.global_len_gtex(tissue_ids.long()).squeeze(-1).float()
            if self.training and delta_drop_p > 0.0:
                keep = (torch.rand(d_a.shape[:-1], device=d_a.device) >= delta_drop_p).float()
                d_a = d_a * keep.unsqueeze(-1)
                d_g = d_g * keep
            a = a + d_a
            gl = gl + d_g
        return a, gl

    def get_ps_activity(
        self,
        ps_tissue_ids: torch.Tensor,
        gtex_rbp_z_table: torch.Tensor,
        ps_to_gtex_idx: torch.Tensor,
        use_delta: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_idx = ps_to_gtex_idx[ps_tissue_ids.long()]
        has_g = (g_idx >= 0)
        safe_g = g_idx.clamp_min(0).long()
        e_z = gtex_rbp_z_table[safe_g].float() * has_g.float().unsqueeze(-1)
        a = e_z * self.gamma_rbp.float()
        gl = torch.matmul(e_z, self.obs_global_len_w.float())
        if use_delta:
            a = a + self.delta_ps(ps_tissue_ids.long()).float()
            gl = gl + self.global_len_ps(ps_tissue_ids.long()).squeeze(-1).float()
        return a, gl

    def get_immune_activity(
        self,
        im_state_ids: torch.Tensor,
        whole_blood_rbp_z: torch.Tensor,
        use_delta: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_z = whole_blood_rbp_z.float().unsqueeze(0).expand(im_state_ids.size(0), -1)
        a = e_z * self.gamma_rbp.float()
        gl = torch.matmul(e_z, self.obs_global_len_w.float())
        if use_delta:
            a = a + self.delta_im(im_state_ids.long()).float()
            gl = gl + self.global_len_im(im_state_ids.long()).squeeze(-1).float()
        return a, gl

    def get_kd_cell_ctrl_activity(self, cell_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return baseline (a_ctrl, gl_ctrl) for KD assay cell lines (ZERO obs_global_len_w / gamma_rbp!)."""
        c = cell_ids.long()
        return self.delta_kd_cell(c).float(), self.global_len_kd_cell(c).squeeze(-1).float()

    def calibrate_wui_to_pdui(self, wui: torch.Tensor, assay: str) -> torch.Tensor:
        w_cl = wui.float().clamp(1e-5, 1.0 - 1e-5)
        lw = torch.log(w_cl / (1.0 - w_cl))
        if assay == "gtex":
            kappa = F.softplus(self.cal_gtex_kappa).to(w_cl.device)
            beta = self.cal_gtex_beta.to(w_cl.device)
            return torch.sigmoid(kappa * lw + beta)
        elif assay == "immune":
            kappa = F.softplus(self.cal_im_kappa).to(w_cl.device)
            beta = self.cal_im_beta.to(w_cl.device)
            return torch.sigmoid(kappa * lw + beta)
        raise ValueError(assay)

    def build_cpa_biophysical_features(
        self,
        f_cis: torch.Tensor,
        f_cis_band: torch.Tensor,
        bio: torch.Tensor,
        rel_pos: torch.Tensor,
        rbp_loc: torch.Tensor,
        rbp_wid: torch.Tensor,
    ) -> torch.Tensor:
        p_idx = list(self.cpa_partner_indices)
        return torch.cat([
            (f_cis.float() * 0.25).unsqueeze(-1),
            (f_cis_band.float() * 0.25).unsqueeze(-1),
            bio.float(),
            (rel_pos.float() - 0.5).unsqueeze(-1),
            rbp_loc[..., p_idx].float(),
            rbp_wid[..., p_idx].float(),
        ], dim=-1)  # (B, K, 19)

    def predict_eclip_kd(
        self,
        base: dict[str, torch.Tensor],
        rbp_loc: torch.Tensor,
        rbp_wid: torch.Tensor,
        valid_mask: torch.Tensor,
        wui_weights: torch.Tensor,
        r_idx: torch.Tensor,
        cell_ids: torch.Tensor,
        use_res: bool = True,
        res_drop_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Exact Pearl do(RBP_r = 0) counterfactual intervention (ZERO universal shortening bias, ZERO gamma_rbp/obs_gl grad!)."""
        dev = base["term1_cis"].device
        B = r_idx.size(0)
        ar = torch.arange(B, device=dev)
        r = r_idx.long().to(dev)
        vm = valid_mask.to(dev)
        vm_f = vm.float()
        wui_w = wui_weights.float().to(dev)
        rel_pos = base["rel_pos"].float()
        u_c = rel_pos - 0.5

        a_c, gl_c = self.get_kd_cell_ctrl_activity(cell_ids.to(self.delta_kd_cell.weight.device))
        a_c_dev = a_c.to(dev)
        gl_c_dev = gl_c.to(dev)
        o_ctrl = self.compose_state_logits(base, vm, wui_w, a_c_dev, gl_c_dev)
        s_ctrl = o_ctrl["logits"]
        p_ctrl = o_ctrl["probs"]
        wui_ctrl = o_ctrl["wui"]

        phi_r = base["phi_rbp"][ar, :, r].float() * vm_f
        bloc_r = rbp_loc.to(dev)[ar, :, r].float() * vm_f
        bwid_r = rbp_wid.to(dev)[ar, :, r].float() * vm_f

        k_g = F.softplus(self.kd_gamma_scale_raw).to(dev)
        a_c_r = a_c_dev[ar, r].float()
        w_eff_r = self.rbp_base_alpha.to(dev)[r].float() + a_c_r
        ds_kd = (-k_g * w_eff_r).unsqueeze(-1) * phi_r

        if use_res:
            m_res = torch.ones(B, device=dev)
            if self.training and res_drop_p > 0.0:
                m_res = (torch.rand(B, device=dev) >= res_drop_p).float()
            r_loc = m_res * self.kd_res_loc.to(dev)[r].float()
            r_wid = m_res * self.kd_res_wid.to(dev)[r].float()
            r_pos = m_res * self.kd_res_pos.to(dev)[r].float()
            r_gl = m_res * self.kd_res_gl.to(dev)[r].float()
            ds_kd = ds_kd + (
                r_pos.unsqueeze(-1) * phi_r * u_c
                + r_loc.unsqueeze(-1) * bloc_r
                + r_wid.unsqueeze(-1) * bwid_r
                + r_gl.unsqueeze(-1) * u_c
            )

        ds_kd = ds_kd * vm_f
        s_kd = (s_ctrl + ds_kd).masked_fill(~vm, -1e9)
        p_kd = F.softmax(s_kd, dim=-1)
        wui_kd = (p_kd * wui_w).sum(dim=-1)
        delta_wui = wui_kd - wui_ctrl

        log_p_kd = F.log_softmax(s_kd, dim=-1)
        log_p_ctrl = F.log_softmax(s_ctrl, dim=-1)
        kl_diff = (log_p_kd - log_p_ctrl).masked_fill(~vm, 0.0)
        kl_shift = (p_kd * kl_diff * vm_f).sum(dim=-1).clamp_min(0.0)

        max_abs_dpau = (torch.sqrt((p_kd - p_ctrl) ** 2 + 1e-8) * vm_f).max(dim=-1).values
        p_sqrt = torch.sqrt(p_ctrl.clamp_min(0.0) + 1e-6) * vm_f
        bloc_max = (p_sqrt * bloc_r).max(dim=-1).values
        bwid_max = (p_sqrt * bwid_r).max(dim=-1).values
        bloc_mean = (p_ctrl * bloc_r * vm_f).sum(dim=-1)

        sens_x = torch.stack([
            torch.sqrt(delta_wui ** 2 + 1e-8) * 5.0,
            kl_shift.clamp_max(5.0) * 5.0,
            max_abs_dpau * 5.0,
            bloc_max,
            bwid_max,
            bloc_mean,
        ], dim=-1)
        head_dev = next(self.eclip_aff_head.parameters()).device
        aff_logit = self.eclip_aff_head(sens_x.to(head_dev)).squeeze(-1).to(dev)

        return {
            "delta_wui": delta_wui,
            "kl_shift": kl_shift,
            "aff_logit": aff_logit,
            "p_ctrl": p_ctrl,
            "p_kd": p_kd,
            "max_abs_dpau": max_abs_dpau,
            "bloc_max": bloc_max,
            "bloc_mean": bloc_mean,
        }

    def predict_cpa_kd(
        self,
        base: dict[str, torch.Tensor],
        f_cis: torch.Tensor,
        f_cis_band: torch.Tensor,
        bio: torch.Tensor,
        rbp_loc: torch.Tensor,
        rbp_wid: torch.Tensor,
        valid_mask: torch.Tensor,
        wui_weights: torch.Tensor,
        cpa_idx: torch.Tensor,
        cell_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Biophysical interventional operator for the 10 recovered non-eCLIP Core CPA subunits."""
        dev = base["term1_cis"].device
        c_i = cpa_idx.long().to(dev)
        vm = valid_mask.to(dev)
        vm_f = vm.float()
        wui_w = wui_weights.float().to(dev)
        rel_pos = base["rel_pos"].float()
        u_c = rel_pos - 0.5

        a_c, gl_c = self.get_kd_cell_ctrl_activity(cell_ids.to(self.delta_kd_cell.weight.device))
        o_ctrl = self.compose_state_logits(base, vm, wui_w, a_c.to(dev), gl_c.to(dev))
        s_ctrl = o_ctrl["logits"]
        p_ctrl = o_ctrl["probs"]
        wui_ctrl = o_ctrl["wui"]

        z_cpa = self.build_cpa_biophysical_features(
            f_cis.to(dev), f_cis_band.to(dev), bio.to(dev), rel_pos, rbp_loc.to(dev), rbp_wid.to(dev)
        )
        w_f = self.cpa_feat_w.to(dev)[c_i]
        w_p = self.cpa_pos_w.to(dev)[c_i]
        gl_m = self.cpa_global_len.to(dev)[c_i]

        ds_feat = torch.einsum("bkd,bd->bk", z_cpa, w_f)
        ds_pos = torch.einsum("bkd,bd->bk", z_cpa, w_p) * u_c
        ds_kd = (ds_feat + ds_pos + gl_m.unsqueeze(-1) * u_c) * vm_f

        s_kd = (s_ctrl + ds_kd).masked_fill(~vm, -1e9)
        p_kd = F.softmax(s_kd, dim=-1)
        wui_kd = (p_kd * wui_w).sum(dim=-1)
        delta_wui = wui_kd - wui_ctrl
        log_p_kd = F.log_softmax(s_kd, dim=-1)
        log_p_ctrl = F.log_softmax(s_ctrl, dim=-1)
        kl_diff = (log_p_kd - log_p_ctrl).masked_fill(~vm, 0.0)
        kl_shift = (p_kd * kl_diff * vm_f).sum(dim=-1).clamp_min(0.0)

        max_abs_dpau = (torch.sqrt((p_kd - p_ctrl) ** 2 + 1e-8) * vm_f).max(dim=-1).values
        ds_mean = (p_ctrl * ds_kd * vm_f).sum(dim=-1, keepdim=True)
        ds_std = torch.sqrt((p_ctrl * (ds_kd - ds_mean) ** 2 * vm_f).sum(dim=-1) + 1e-6)
        tgta_act = (
            p_ctrl
            * (bio.to(dev)[..., 1].float() + rbp_loc.to(dev)[..., self.cpa_partner_indices[0]].float())
            * vm_f
        ).sum(dim=-1)
        partner_loc_mean = (
            p_ctrl * rbp_loc.to(dev)[..., list(self.cpa_partner_indices)].float().mean(dim=-1) * vm_f
        ).sum(dim=-1)

        sens_x = torch.stack([
            torch.sqrt(delta_wui ** 2 + 1e-8) * 5.0,
            kl_shift.clamp_max(5.0) * 5.0,
            max_abs_dpau * 5.0,
            ds_std,
            tgta_act,
            partner_loc_mean,
        ], dim=-1)
        head_dev = next(self.cpa_aff_head.parameters()).device
        aff_logit = self.cpa_aff_head(sens_x.to(head_dev)).squeeze(-1).to(dev)

        return {
            "delta_wui": delta_wui,
            "kl_shift": kl_shift,
            "aff_logit": aff_logit,
            "p_ctrl": p_ctrl,
            "p_kd": p_kd,
            "max_abs_dpau": max_abs_dpau,
        }

    def unified_regularization_loss(self) -> torch.Tensor:
        """
        Parsimony & anti-overfitting ridge regularization across state deltas, observational
        global-length head, per-RBP `.sum()` KD residuals, Core-CPA global slopes, and optional
        Config A RBP-in-Geo gate.
        """
        reg = (
            1e-2 * (self.delta_gtex.weight ** 2).mean()
            + 5e-3 * (self.delta_ps.weight ** 2).mean()
            + 5e-3 * (self.delta_im.weight ** 2).mean()
            + 2e-2 * (self.delta_kd_cell.weight ** 2).mean()
            + 2e-3 * (self.gamma_rbp ** 2).mean()
            + 2e-3 * (self.rbp_base_alpha ** 2).mean()
            + 5e-2 * (self.obs_global_len_w ** 2).mean()
            + 1e-2 * (F.softplus(self.theta_band) ** 2)
            + 2e-3 * (
                (self.kd_res_loc ** 2).sum()
                + (self.kd_res_wid ** 2).sum()
                + (self.kd_res_pos ** 2).sum()
            )
            + 5e-2 * (self.kd_res_gl ** 2).sum()
            + 5e-3 * ((self.cpa_feat_w ** 2).mean() + (self.cpa_pos_w ** 2).mean())
            + 5e-2 * (self.cpa_global_len ** 2).sum()
        )
        if self.geo_uses_rbp and self.rbp_geo_gate is not None:
            reg = reg + 2e-2 * (self.rbp_geo_gate ** 2)
        return reg

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

