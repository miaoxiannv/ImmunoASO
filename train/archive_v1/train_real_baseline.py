#!/usr/bin/env python3
"""
Step 1 Public-Data Baseline Training and Held-Out Chromosome (chr20-22) Evaluation Script
Trains on PolyASite 2.0 + ENCODE eCLIP multi-task datasets on A100 and evaluates:
  - Held-out test set (chr20-22) RBP eCLIP binding AUROC / AUPRC per RBP
  - Held-out test set poly(A) expression strength log1p(TPM) Pearson r / Spearman r
  - Saves best checkpoint + 3-panel real-data baseline diagnostic figure
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/content/immuno_apa_design")
from models.apa_oracle import MultiTaskAPAOracle

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROC_DIR = "/content/immuno_apa_design/data_proc"
OUT_DIR = "/content/immuno_apa_design/runs/step1_baseline"
os.makedirs(OUT_DIR, exist_ok=True)


class PolyADataset(Dataset):
    def __init__(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d["X"]                # (N, 256) uint8 in {0,1,2,3}
        self.y_tpm = d["y_tpm"]        # (N,) float32
        self.y_rbp = d["y_rbp"]        # (N, R) float32
        self.rbps = [str(r) for r in d["rbps"]]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x_idx = torch.from_numpy(self.X[idx].astype(np.int64))
        x_oh = F.one_hot(x_idx, num_classes=4).float()
        return x_oh, torch.tensor(self.y_tpm[idx]), torch.from_numpy(self.y_rbp[idx])


print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0)}) ===")
ds_tr = PolyADataset(os.path.join(PROC_DIR, "polyasite_eclip_train.npz"))
ds_va = PolyADataset(os.path.join(PROC_DIR, "polyasite_eclip_val.npz"))
ds_te = PolyADataset(os.path.join(PROC_DIR, "polyasite_eclip_test.npz"))
rbps = ds_tr.rbps
print(f"Dataset sizes | Train(chr1-17)={len(ds_tr):,} | Val(chr18-19)={len(ds_va):,} | Test(chr20-22)={len(ds_te):,}")
print(f"Multi-task RBP list ({len(rbps)}): {rbps}")

tr_loader = DataLoader(ds_tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
va_loader = DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
te_loader = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

# Compute pos_weight for imbalanced eCLIP positive rates (capped at 15 to prevent gradient explosion)
pos_rates = ds_tr.y_rbp.mean(axis=0)
pos_weight = torch.tensor(np.clip((1.0 - pos_rates) / np.maximum(pos_rates, 1e-4), 1.0, 15.0),
                          dtype=torch.float32, device=DEVICE)

model = MultiTaskAPAOracle(n_rbps=len(rbps), d_model=128, seq_len=256).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
EPOCHS = 14
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")
bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


@torch.no_grad()
def evaluate(loader):
    model.eval()
    p_tpm, t_tpm, p_rbp, t_rbp = [], [], [], []
    for x, yt, yr in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda"):
            ot, orbp = model(x)
        p_tpm.append(ot.float().cpu().numpy())
        t_tpm.append(yt.numpy())
        p_rbp.append(torch.sigmoid(orbp.float()).cpu().numpy())
        t_rbp.append(yr.numpy())
    p_tpm = np.concatenate(p_tpm); t_tpm = np.concatenate(t_tpm)
    p_rbp = np.concatenate(p_rbp); t_rbp = np.concatenate(t_rbp)
    r_pearson = float(np.corrcoef(p_tpm, t_tpm)[0, 1])
    r_spearman = float(spearmanr(p_tpm, t_tpm).statistic)
    aurocs, auprcs = [], []
    for j in range(len(rbps)):
        if t_rbp[:, j].sum() > 5:
            aurocs.append(float(roc_auc_score(t_rbp[:, j], p_rbp[:, j])))
            auprcs.append(float(average_precision_score(t_rbp[:, j], p_rbp[:, j])))
        else:
            aurocs.append(np.nan); auprcs.append(np.nan)
    return {
        "pearson": r_pearson, "spearman": r_spearman,
        "mean_auroc": float(np.nanmean(aurocs)), "aurocs": aurocs, "auprcs": auprcs,
        "p_tpm": p_tpm, "t_tpm": t_tpm,
    }


print("\n=== [1] Starting multi-task human 3'UTR baseline training on A100 ===")
t0 = time.time()
best_score = -1.0
best_path = os.path.join(OUT_DIR, "best_step1_oracle.pt")
hist_val_auroc, hist_val_r = [], []

for ep in range(1, EPOCHS + 1):
    model.train()
    ep_loss = 0.0
    for x, yt, yr in tr_loader:
        x = x.to(DEVICE, non_blocking=True)
        yt = yt.to(DEVICE, non_blocking=True)
        yr = yr.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            ot, orbp = model(x)
            loss_tpm = F.smooth_l1_loss(ot, yt)
            loss_rbp = bce_fn(orbp, yr)
            loss = loss_tpm + 1.5 * loss_rbp
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ep_loss += loss.item() * len(x)
    scheduler.step()
    va = evaluate(va_loader)
    hist_val_auroc.append(va["mean_auroc"])
    hist_val_r.append(va["pearson"])
    score = va["mean_auroc"] + 0.5 * va["pearson"]
    if score > best_score:
        best_score = score
        torch.save({"model": model.state_dict(), "rbps": rbps}, best_path)
    if ep in (1, 4, 8, 12, EPOCHS):
        print(f"  Epoch {ep:2d}/{EPOCHS} | Loss={ep_loss/len(ds_tr):.4f} | "
              f"Val Mean RBP AUROC={va['mean_auroc']:.4f} | Val TPM r={va['pearson']:.4f}")

print(f"Training completed in {time.time() - t0:.1f}s")

# Load best checkpoint and evaluate strictly on unseen held-out chromosomes (chr20-22)
ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model"])
te = evaluate(te_loader)

print("\n=== [2] Held-out Chromosome Test Set (chr20-22, Zero Data Leakage) Benchmark ===")
print(f"  Endogenous 3'UTR poly(A) log1p(TPM)   | Pearson r = {te['pearson']:.4f} | Spearman r = {te['spearman']:.4f}")
print(f"  ENCODE eCLIP Binding Mean AUROC       | Mean AUROC = {te['mean_auroc']:.4f}")
print("  Per-RBP held-out test breakdown:")
for r_name, auc, ap in zip(rbps, te["aurocs"], te["auprcs"]):
    print(f"    {r_name:<8}: AUROC = {auc:.4f} | AUPRC = {ap:.4f}")

# Plot Step 1 real-data baseline diagnostic figure
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# Panel A: Validation convergence curve
ax = axes[0]
ep_x = range(1, EPOCHS + 1)
ax.plot(ep_x, hist_val_auroc, color="#1f77b4", marker="o", lw=2, label="Val Mean RBP AUROC")
ax.plot(ep_x, hist_val_r, color="#2ca02c", marker="s", lw=2, label="Val poly(A) TPM Pearson r")
ax.set_title("A. Real Human Data Baseline Training (A100)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("Metric")
ax.set_ylim(0.2, 1.0)
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

# Panel B: Per-RBP eCLIP AUROC on held-out test set
ax = axes[1]
y_pos = np.arange(len(rbps))
vals = [v if not np.isnan(v) else 0.0 for v in te["aurocs"]]
bars = ax.barh(y_pos, vals, color="#4c72b0", alpha=0.88)
ax.axvline(0.5, color="gray", ls="--", lw=1)
for bar, v in zip(bars, vals):
    ax.text(v + 0.01, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
ax.set_yticks(y_pos); ax.set_yticklabels(rbps, fontsize=9, fontweight="bold")
ax.set_xlim(0.4, 1.02)
ax.set_xlabel("Held-out Chr20-22 Test AUROC")
ax.set_title(f"B. ENCODE eCLIP Binding (Mean AUROC={te['mean_auroc']:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.3)

# Panel C: Poly(A) TPM predicted vs. observed density scatter plot
ax = axes[2]
hb = ax.hexbin(te["t_tpm"], te["p_tpm"], gridsize=35, cmap="inferno", mincnt=1, bins="log")
lims = [0, max(float(te["t_tpm"].max()), float(te["p_tpm"].max())) * 0.9]
ax.plot(lims, lims, "c--", lw=1.2, alpha=0.8)
plt.colorbar(hb, ax=ax, label="log10(Count)")
ax.set_xlabel("Observed PolyASite 2.0 log1p(TPM)")
ax.set_ylabel("Predicted log1p(TPM)")
ax.set_title(f"C. Endogenous PAS Strength (r={te['pearson']:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "step1_real_baseline.png")
plt.savefig(fig_path, dpi=180)
print(f"\n>>> Real-data baseline report figure saved: {fig_path}")
