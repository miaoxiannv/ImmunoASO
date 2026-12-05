#!/usr/bin/env python3
"""
Step 3B (Architecture Upgrade): Gene-Level Competitive Softmax + Cross-Site Competition Transformer
================================================================================
Core biological and mathematical upgrade (matching the APARENT2 intra-gene competition mechanism):
  Instead of splitting multiple PAS sites within the same 3'UTR and predicting them independently,
  all M competing PAS sites from the same gene locus are grouped into a single "gene set/graph":
    1. Site Encoder: reuses the trained Step 3A dual-branch encoder (Seq + RNAplfold Struct + frozen 8-RBP)
       to extract intrinsic strength representations h_k for each competing site.
    2. Cross-Site Competition Transformer: integrates intra-gene geometric features (relative position,
       distances to upstream/downstream PAS, proximal/distal flags, total competing site count) so all
       M sites in the same gene interact via self-attention.
    3. Gene-Level Competitive Softmax + Cross-Entropy (KL) Loss:
         PAU_hat_k = exp(s_k) / sum_j exp(s_j)   (strictly guarantees site usage sums to 1 per gene!)
"""
import gzip
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/content/immuno_apa_design")
from models.dual_branch_oracle import DualBranchStructRBPOracle

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/content/immuno_apa_design/data_raw"
PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
OUT_DIR = "/content/immuno_apa_design/runs/step3b_gene_softmax"
RBP_CKPT = "/content/immuno_apa_design/runs/step2_upgrade/rbp_pretrained_backbone.pt"
STEP3A_CKPT = "/content/immuno_apa_design/runs/step3a_dual_branch/best_step3a_pure.pt"
os.makedirs(OUT_DIR, exist_ok=True)

SEQ_LEN = 256
HALF = SEQ_LEN // 2
train_chroms = {f"chr{i}" for i in range(1, 18)}
val_chroms = {"chr18", "chr19"}
test_chroms = {"chr20", "chr21", "chr22"}

def get_split(ch: str):
    if ch in train_chroms: return "train"
    if ch in val_chroms:   return "val"
    if ch in test_chroms:  return "test"
    return None

print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0)}) ===", flush=True)

# =============================================================================
# 1. Rebuild locus group indices strictly aligned 1-to-1 with pau_relative_*.npz / pau_struct_*.npy
# =============================================================================
print("\n=== [1] Extracting and caching strictly aligned intra-gene multi-PAS competition groups and geometric features ===", flush=True)
t0 = time.time()
bed_gz = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz")
tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
chrom_sizes = tb.chroms()

strand_sites = defaultdict(list)
with gzip.open(bed_gz, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"):
            continue
        cols = line.strip().split("\t")
        if len(cols) < 10 or cols[9] != "TE":
            continue
        ch = cols[0] if cols[0].startswith("chr") else ("chr" + cols[0])
        if get_split(ch) is None:
            continue
        try:
            rep = int(cols[3].split(":")[1])
        except Exception:
            rep = (int(cols[1]) + int(cols[2])) // 2
        tpm = float(cols[4])
        if tpm <= 0.0:
            continue
        strand_sites[(ch, cols[5])].append((rep, tpm))

# Follow the exact same traversal and filtering order as run_step2b_pau.py, recording global sample indices and coordinates per locus
locus_groups = {"train": [], "val": [], "test": []}
site_cursor = {"train": 0, "val": 0, "test": 0}

for (ch, strand), items in strand_sites.items():
    items.sort(key=lambda x: x[0])
    loci = []
    cur = [items[0]]
    for rep, tpm in items[1:]:
        if rep - cur[-1][0] <= 5000:
            cur.append((rep, tpm))
        else:
            loci.append(cur)
            cur = [(rep, tpm)]
    loci.append(cur)

    sp = get_split(ch)
    for locus in loci:
        if len(locus) < 2:
            continue
        tot_tpm = sum(x[1] for x in locus)
        if tot_tpm < 5.0:
            continue
        locus.sort(key=lambda x: x[0], reverse=(strand == "-"))
        valid_idxs, valid_coords, valid_paus = [], [], []
        for rep, tpm in locus:
            st, en = rep - HALF, rep + HALF
            if st < 0 or en > chrom_sizes.get(ch, 0):
                continue
            s = tb.sequence(ch, st, en).upper()
            if len(s) != SEQ_LEN or "N" in s:
                continue
            valid_idxs.append(site_cursor[sp])
            valid_coords.append(rep)
            valid_paus.append(tpm / tot_tpm)
            site_cursor[sp] += 1
        if len(valid_idxs) >= 2:
            # Compute monotonic relative distance along the transcription direction (5' -> 3')
            c0 = valid_coords[0]
            rel_coords = [abs(c - c0) for c in valid_coords]
            locus_groups[sp].append((valid_idxs, rel_coords, valid_paus))

tb.close()
for sp in ("train", "val", "test"):
    d = np.load(os.path.join(PROC_DIR, f"pau_relative_{sp}.npz"))
    assert site_cursor[sp] == len(d["X"]), f"Alignment check failed: {site_cursor[sp]} vs {len(d['X'])}"
    print(f"  [{sp:<5}] Alignment check passed! {len(locus_groups[sp]):,} multi-PAS loci ({site_cursor[sp]:,} sites)", flush=True)
print(f"Group construction finished in {time.time()-t0:.1f}s", flush=True)


# =============================================================================
# 2. Gene-level Dataset: returns all M competing PAS sites of a locus (capped at 24)
# =============================================================================
class GeneLocusDataset(Dataset):
    def __init__(self, split: str, groups):
        d = np.load(os.path.join(PROC_DIR, f"pau_relative_{split}.npz"))
        self.X = d["X"]
        self.S = np.load(os.path.join(PROC_DIR, f"pau_struct_{split}.npy"))
        self.groups = groups

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        idxs, rel_coords, paus = self.groups[i]
        # For rare loci with > 24 sites, keep the top 24 by expression while preserving 5'->3' order
        if len(idxs) > 24:
            top_k = sorted(np.argsort(paus)[-24:])
            idxs = [idxs[k] for k in top_k]
            rel_coords = [rel_coords[k] for k in top_k]
            paus = [paus[k] for k in top_k]
        M = len(idxs)
        paus_arr = np.array(paus, dtype=np.float32)
        paus_arr = paus_arr / np.maximum(paus_arr.sum(), 1e-8)

        x_oh = F.one_hot(torch.from_numpy(self.X[idxs].astype(np.int64)), 4).float()  # (M, 256, 4)
        x_st = torch.from_numpy(self.S[idxs].astype(np.float32))                       # (M, 256, 2)

        # 6D intra-gene competition geometric features: [rel_rank, is_prox, is_distal, log_dist_prev, log_dist_next, log_M]
        span = max(rel_coords[-1] - rel_coords[0], 1)
        geom = np.zeros((M, 6), dtype=np.float32)
        for k in range(M):
            d_prev = (rel_coords[k] - rel_coords[k - 1]) if k > 0 else 0
            d_next = (rel_coords[k + 1] - rel_coords[k]) if k < M - 1 else 0
            geom[k, 0] = (rel_coords[k] - rel_coords[0]) / span
            geom[k, 1] = 1.0 if k == 0 else 0.0
            geom[k, 2] = 1.0 if k == M - 1 else 0.0
            geom[k, 3] = math.log1p(d_prev) / 10.0
            geom[k, 4] = math.log1p(d_next) / 10.0
            geom[k, 5] = math.log(M) / 3.0
        return x_oh, x_st, torch.from_numpy(geom), torch.from_numpy(paus_arr)


def collate_loci(batch):
    """Dynamically collate multiple gene loci in a batch, returning flattened site tensors and per-gene site counts (lengths)."""
    xs, ss, gs, ys, lens = [], [], [], [], []
    for x, s, g, y in batch:
        xs.append(x); ss.append(s); gs.append(g); ys.append(y); lens.append(len(y))
    return torch.cat(xs, 0), torch.cat(ss, 0), torch.cat(gs, 0), torch.cat(ys, 0), lens


# =============================================================================
# 3. Gene-level competition model: Site Dual-Branch Encoder + Cross-Site Competition Transformer
# =============================================================================
class GeneCompetitiveAPA(nn.Module):
    def __init__(self, rbp_ckpt: str, step3a_ckpt: str, d_comp: int = 128):
        super().__init__()
        self.site_enc = DualBranchStructRBPOracle(rbp_ckpt, n_rbps=8, d_model=160, seq_len=256, use_distal=False)
        self.site_enc.load_state_dict(torch.load(step3a_ckpt, map_location="cpu", weights_only=True))
        # Extract penultimate feature dimension of site_enc (160*4 + 8 = 648)
        self.site_proj = nn.Sequential(
            nn.LayerNorm(648 + 6 + 1),  # 648 site representation + 6 geometric features + 1 intrinsic score prior
            nn.Linear(648 + 6 + 1, d_comp),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # 2-layer cross-site competition Transformer so all M sites in a gene attend to each other's strength and spacing
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_comp, nhead=4, dim_feedforward=d_comp * 2,
            dropout=0.15, activation="gelu", batch_first=True
        )
        self.comp_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.logit_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    def encode_sites(self, x_oh, x_st):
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
        ], dim=-1)  # (N_total, 648)
        raw_logit = self.site_enc.head(feat)  # (N_total, 1)
        return feat, raw_logit

    def forward(self, x_oh, x_st, geom, lens):
        feat, raw_logit = self.encode_sites(x_oh, x_st)
        tokens = self.site_proj(torch.cat([feat, geom, raw_logit], dim=-1))  # (N_total, d_comp)

        # Pad multiple loci in the batch to (B_genes, M_max, d_comp) with exact key_padding_mask
        B = len(lens)
        M_max = max(lens)
        D = tokens.size(-1)
        padded = tokens.new_zeros((B, M_max, D))
        raw_pad = raw_logit.new_zeros((B, M_max))
        pad_mask = torch.ones((B, M_max), dtype=torch.bool, device=tokens.device)
        cur = 0
        for b, m in enumerate(lens):
            padded[b, :m] = tokens[cur:cur + m]
            raw_pad[b, :m] = raw_logit[cur:cur + m, 0]
            pad_mask[b, :m] = False
            cur += m

        # Cross-site competition attention + residual connection from intrinsic site logits
        h_comp = self.comp_transformer(padded, src_key_padding_mask=pad_mask)
        logits_pad = self.logit_head(h_comp).squeeze(-1) + raw_pad  # (B, M_max)
        logits_pad = logits_pad.masked_fill(pad_mask, -1e4)
        log_probs_pad = F.log_softmax(logits_pad, dim=-1)

        # Flatten back to real sites
        out_logp = []
        for b, m in enumerate(lens):
            out_logp.append(log_probs_pad[b, :m])
        return torch.cat(out_logp, dim=0)


# =============================================================================
# 4. End-to-end training of Gene-Level Competitive Softmax model on A100
# =============================================================================
ds_tr = GeneLocusDataset("train", locus_groups["train"])
ds_va = GeneLocusDataset("val",   locus_groups["val"])
ds_te = GeneLocusDataset("test",  locus_groups["test"])

tr_l = DataLoader(ds_tr, batch_size=32, shuffle=True,  num_workers=4, pin_memory=True, collate_fn=collate_loci)
va_l = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_loci)
te_l = DataLoader(ds_te, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_loci)

model = GeneCompetitiveAPA(RBP_CKPT, STEP3A_CKPT, d_comp=128).to(DEVICE)
# Differential learning rates: higher lr for newly added cross-site competition layers, lower lr to fine-tune site_enc
comp_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("site_enc.")]
enc_params  = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("site_enc.")]
opt = torch.optim.AdamW([
    {"params": comp_params, "lr": 1.2e-3, "weight_decay": 2e-4},
    {"params": enc_params,  "lr": 1.5e-4, "weight_decay": 2e-4},
])
EPOCHS = 14
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def evaluate(loader):
    model.eval()
    ps, ts = [], []
    for x, s, g, y, lens in loader:
        with torch.amp.autocast("cuda"):
            logp = model(x.to(DEVICE, non_blocking=True), s.to(DEVICE, non_blocking=True),
                         g.to(DEVICE, non_blocking=True), lens)
        ps.append(torch.exp(logp.float()).cpu().numpy())
        ts.append(y.numpy())
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    return float(np.corrcoef(ps, ts)[0, 1]), float(spearmanr(ps, ts).statistic), ps, ts


print("\n=== [2] Training Step 3B Gene-Level Competitive Softmax model on A100 ===", flush=True)
t_tr = time.time()
best_r, best_st = -1.0, None
hist_val = []

for ep in range(1, EPOCHS + 1):
    model.train()
    model.site_enc.rbp_expert.eval()
    ep_loss = 0.0
    n_genes = 0
    for x, s, g, y, lens in tr_l:
        x = x.to(DEVICE, non_blocking=True)
        s = s.to(DEVICE, non_blocking=True)
        g = g.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logp = model(x, s, g, lens)
            # Gene-level cross-entropy (equivalent to minimizing KL(true_PAU || pred_PAU) per gene)
            loss = -(y * logp).sum() / len(lens)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(comp_params + enc_params, 1.0)
        scaler.step(opt)
        scaler.update()
        ep_loss += loss.item() * len(lens)
        n_genes += len(lens)
    sch.step()
    vr, vrho, _, _ = evaluate(va_l)
    hist_val.append(vr)
    if vr > best_r:
        best_r = vr
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep in (1, 4, 8, 11, EPOCHS):
        print(f"  [3B] Epoch {ep:2d}/{EPOCHS} | Gene-KL Loss={ep_loss/n_genes:.4f} | "
              f"Val Pearson r = {vr:.4f} | Val ρ = {vrho:.4f}", flush=True)

model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
te_r, te_rho, p_te, t_te = evaluate(te_l)
torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_step3b_gene_softmax.pt"))
print(f"\n>>> [Step 3B] Done ({time.time()-t_tr:.1f}s) | Held-out Chr20-22 Test Set: "
      f"Pearson r = {te_r:.4f} | Spearman ρ = {te_rho:.4f}", flush=True)


# Plot 4-stage progression milestone figure
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# Panel A: Full milestone bar chart
ax = axes[0]
labels = ["Step 1\nRaw TPM", "Step 2\nSeq PAU", "Step 3A\n+Struct+RBP\n+Distal", "Step 3B\nGene-Level\nSoftmax"]
vals = [0.2869, 0.7418, 0.7578, te_r]
cols = ["#bdbdbd", "#fdae6b", "#2b8cbe", "#d95f02"]
bs = ax.bar(range(4), vals, color=cols, width=0.55)
for bar, v in zip(bs, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 1.02)
ax.set_ylabel("Held-out Chr20-22 Test Pearson r")
ax.set_title("A. Real Human Genome Progression (Zero Leakage)", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

# Panel B: Step 3B validation convergence curve
ax = axes[1]
ax.plot(range(1, EPOCHS + 1), hist_val, color="#d95f02", marker="o", lw=2.2, label="Step 3B Val Pearson r")
ax.axhline(0.7786, color="#2b8cbe", ls="--", lw=1.4, label="Step 3A Best Val (0.779)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Pearson r (Chr18-19)")
ax.set_title("B. Cross-Site Competition Training Curve", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

# Panel C: Held-out Chr20-22 predicted vs. observed density scatter plot
ax = axes[2]
hb = ax.hexbin(t_te, p_te, gridsize=34, cmap="inferno", mincnt=1, bins="log")
ax.plot([0, 1], [0, 1], "c--", lw=1.3, alpha=0.85)
plt.colorbar(hb, ax=ax, label="log10(Count)")
ax.set_xlabel("Observed Intra-Gene Relative PAU (Chr20-22)")
ax.set_ylabel("Predicted PAU (Gene-Level Softmax)")
ax.set_title(f"C. Step 3B Held-out Test (r={te_r:.3f}, ρ={te_rho:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "step3b_gene_softmax_report.png")
plt.savefig(fig_path, dpi=180)
print(f">>> Step 3B report figure saved: {fig_path}", flush=True)
