#!/usr/bin/env python3
"""
Step 4B (A100 GPU): Strict Cross-Species Zero-Shot Blind Evaluation
Directly loads the human-only (hg38) trained Step 3B model (best_step3b_gene_softmax.pt)
with zero fine-tuning and zero mouse samples, and evaluates it on all multi-PAS mouse chr1-chr3 loci.
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/content/immuno_apa_design")
from models.dual_branch_oracle import DualBranchStructRBPOracle

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/content/immuno_apa_design/runs/step4_cross_species"
os.makedirs(OUT_DIR, exist_ok=True)
RBP_CKPT = "/content/immuno_apa_design/runs/step2_upgrade/rbp_pretrained_backbone.pt"
STEP3B_CKPT = "/content/immuno_apa_design/runs/step3b_gene_softmax/best_step3b_gene_softmax.pt"
MM_NPZ = "/content/immuno_apa_design/data_mouse_zeroshot/mouse_chr1_3_zeroshot.npz"


class GeneCompetitiveAPA(nn.Module):
    def __init__(self, rbp_ckpt: str, d_comp: int = 128):
        super().__init__()
        self.site_enc = DualBranchStructRBPOracle(rbp_ckpt, n_rbps=8, d_model=160, seq_len=256, use_distal=False)
        self.site_proj = nn.Sequential(nn.LayerNorm(648 + 6 + 1), nn.Linear(648 + 6 + 1, d_comp), nn.GELU(), nn.Dropout(0.15))
        enc_layer = nn.TransformerEncoderLayer(d_comp, 4, d_comp * 2, 0.15, activation="gelu", batch_first=True)
        self.comp_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.logit_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    def forward_batch(self, x_oh, x_st, geom, lens):
        rbp_seq_feat, rbp_probs = self.site_enc._extract_rbp_features(x_oh)
        x_in = torch.cat([x_oh, x_st], dim=-1).transpose(1, 2)
        h = self.site_enc.conv_tower(self.site_enc.stem(x_in) + self.site_enc.pos_emb)
        r_feat = self.site_enc.rbp_proj(rbp_seq_feat)
        gate = self.site_enc.rbp_gate(torch.cat([h, r_feat], dim=1))
        h = self.site_enc.transformer((h + gate * r_feat).transpose(1, 2))
        L = h.size(1)
        feat = torch.cat([
            h[:, L//2 - 24: L//2 + 24, :].mean(1),
            h[:, L//2 - 64: L//2 + 64, :].mean(1),
            h.mean(1), h.max(1).values, rbp_probs
        ], dim=-1)
        raw_logit = self.site_enc.head(feat)
        tokens = self.site_proj(torch.cat([feat, geom, raw_logit], dim=-1))

        B, M_max, D = len(lens), max(lens), tokens.size(-1)
        padded = tokens.new_zeros((B, M_max, D))
        raw_pad = raw_logit.new_zeros((B, M_max))
        pad_mask = torch.ones((B, M_max), dtype=torch.bool, device=tokens.device)
        cur = 0
        for b, m in enumerate(lens):
            padded[b, :m] = tokens[cur:cur + m]
            raw_pad[b, :m] = raw_logit[cur:cur + m, 0]
            pad_mask[b, :m] = False
            cur += m
        h_comp = self.comp_transformer(padded, src_key_padding_mask=pad_mask)
        logits_pad = (self.logit_head(h_comp).squeeze(-1) + raw_pad).masked_fill(pad_mask, -1e4)
        probs_pad = F.softmax(logits_pad, dim=-1)
        return torch.cat([probs_pad[b, :m] for b, m in enumerate(lens)], dim=0)


print(f"=== [1] Loading human-trained Step 3B model for strict zero-shot evaluation on mouse (chr1-chr3) ===")
d = np.load(MM_NPZ)
X, S, G, Y, lens = d["X"], d["S"], d["geom"], d["pau"], d["lens"]
print(f"Mouse zero-shot benchmark size: {len(lens):,} multi-PAS loci ({len(X):,} sites)")

model = GeneCompetitiveAPA(RBP_CKPT, d_comp=128).to(DEVICE)
model.load_state_dict(torch.load(STEP3B_CKPT, map_location=DEVICE, weights_only=True))
model.eval()

t0 = time.time()
preds_all = []
cur = 0
BATCH_GENES = 64
with torch.no_grad():
    for g_st in range(0, len(lens), BATCH_GENES):
        b_lens = lens[g_st:g_st + BATCH_GENES].tolist()
        n_sites = sum(b_lens)
        xb = F.one_hot(torch.from_numpy(X[cur:cur + n_sites].astype(np.int64)), 4).float().to(DEVICE)
        sb = torch.from_numpy(S[cur:cur + n_sites].astype(np.float32)).to(DEVICE)
        gb = torch.from_numpy(G[cur:cur + n_sites]).to(DEVICE)
        with torch.amp.autocast("cuda"):
            pb = model.forward_batch(xb, sb, gb, b_lens)
        preds_all.append(pb.float().cpu().numpy())
        cur += n_sites

p_mm = np.concatenate(preds_all)
r_mm = float(np.corrcoef(p_mm, Y)[0, 1])
rho_mm = float(spearmanr(p_mm, Y).statistic)

# Compute per-gene Top-1 Dominant PAS Accuracy
top1_hits = 0
cur = 0
for m in lens:
    if np.argmax(p_mm[cur:cur + m]) == np.argmax(Y[cur:cur + m]):
        top1_hits += 1
    cur += m
top1_acc = top1_hits / len(lens)

print(f"\n>>> Cross-species zero-shot results (Human-trained -> Mouse-evaluated, elapsed {time.time()-t0:.2f}s):")
print(f"    Mouse chr1-3 Pearson r  = {r_mm:.4f}  (reference Human chr20-22 = 0.8553)")
print(f"    Mouse chr1-3 Spearman ρ = {rho_mm:.4f}  (reference Human chr20-22 = 0.6484)")
print(f"    Mouse Dominant PAS Top-1 Accuracy = {top1_acc:.1%} ({top1_hits}/{len(lens)} loci)")

# Plot cross-species zero-shot evaluation figure
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

ax = axes[0]
hb = ax.hexbin(Y, p_mm, gridsize=36, cmap="inferno", mincnt=1, bins="log")
ax.plot([0, 1], [0, 1], "c--", lw=1.4, alpha=0.85)
plt.colorbar(hb, ax=ax, label="log10(Count)")
ax.set_xlabel("Observed Mouse PolyASite 2.0 Relative PAU (mm10)")
ax.set_ylabel("Zero-Shot Predicted PAU (Human-Trained Model)")
ax.set_title(f"A. Cross-Species Zero-Shot: Human -> Mouse\n(r={r_mm:.3f}, ρ={rho_mm:.3f}, Top-1 Acc={top1_acc:.1%})",
             fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.25)

ax = axes[1]
bars_x = ["Human Test\n(chr20-22\nHeld-out)", "Mouse Zero-Shot\n(mm10 chr1-3\n0 Mouse Data)"]
vals_r = [0.8553, r_mm]
vals_rho = [0.6484, rho_mm]
x = np.arange(2)
b1 = ax.bar(x - 0.17, vals_r, 0.32, color="#d95f02", label="Pearson r")
b2 = ax.bar(x + 0.17, vals_rho, 0.32, color="#2b8cbe", label="Spearman ρ")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", fontsize=9.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(bars_x, fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Correlation Coefficient")
ax.set_title("B. Cross-Species Generalization Consistency", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "step4_cross_species_zeroshot.png")
plt.savefig(fig_p, dpi=180)
print(f">>> Saved cross-species zero-shot figure: {fig_p}")
