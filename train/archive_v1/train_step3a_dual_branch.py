#!/usr/bin/env python3
"""
Step 3A Architecture Push (A100 + 12-core parallel RNAplfold):
  1. Compute ViennaRNA local secondary-structure features (p_unpaired_1nt and p_unpaired_4nt)
     in parallel across 12 cores for all 90,132 human 3'UTR sequences and cache to disk (~30 s).
  2. Strict progressive ablation on held-out test chromosomes chr20-22:
     - Step 1: Raw TPM Baseline (r = 0.287)
     - Step 2: Pure Sequence Relative PAU (r = 0.742)
     - Step 3A-Pure: Sequence + RNAplfold Structure + Frozen 8-RBP Dual-Branch (zero positional info)
     - Step 3A-Full: Step 3A-Pure + tandem distal context (is_distal)
"""
import os
import subprocess
import sys
import time
import numpy as np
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
PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
OUT_DIR = "/content/immuno_apa_design/runs/step3a_dual_branch"
RBP_CKPT = "/content/immuno_apa_design/runs/step2_upgrade/rbp_pretrained_backbone.pt"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0)}) | CPU cores: {os.cpu_count()} ===", flush=True)
print("\n=== [1] Loading precomputed 3'UTR local secondary-structure features (RNAplfold W=80, L=60, u=4) ===", flush=True)
S_tr = np.load(os.path.join(PROC_DIR, "pau_struct_train.npy"))
S_va = np.load(os.path.join(PROC_DIR, "pau_struct_val.npy"))
S_te = np.load(os.path.join(PROC_DIR, "pau_struct_test.npy"))
print(f"Structure features loaded | train={S_tr.shape} | val={S_va.shape} | test={S_te.shape}", flush=True)


class StructPAUDataset(Dataset):
    def __init__(self, split: str, S_arr: np.ndarray):
        d = np.load(os.path.join(PROC_DIR, f"pau_relative_{split}.npz"))
        self.X = d["X"]
        self.S = S_arr
        self.pau = d["pau"]
        self.is_distal = d["is_distal"]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x_oh = F.one_hot(torch.from_numpy(self.X[i].astype(np.int64)), 4).float()
        x_st = torch.from_numpy(self.S[i].astype(np.float32))
        return x_oh, x_st, torch.tensor(self.is_distal[i], dtype=torch.float32), torch.tensor(self.pau[i], dtype=torch.float32)


ds_tr = StructPAUDataset("train", S_tr)
ds_va = StructPAUDataset("val", S_va)
ds_te = StructPAUDataset("test", S_te)

tr_l = DataLoader(ds_tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
va_l = DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
te_l = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)


@torch.no_grad()
def evaluate(net, loader):
    net.eval()
    ps, ts = [], []
    for x, s, dist, y in loader:
        with torch.amp.autocast("cuda"):
            out = net(x.to(DEVICE, non_blocking=True), s.to(DEVICE, non_blocking=True), dist.to(DEVICE, non_blocking=True))
            pred = torch.sigmoid(out.float())
        ps.append(pred.cpu().numpy())
        ts.append(y.numpy())
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    return float(np.corrcoef(ps, ts)[0, 1]), float(spearmanr(ps, ts).statistic), ps, ts


def run_experiment(use_distal: bool, tag: str, save_name: str):
    torch.manual_seed(SEED)
    net = DualBranchStructRBPOracle(RBP_CKPT, n_rbps=8, d_model=160, seq_len=256, use_distal=use_distal).to(DEVICE)
    trainable_params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=1.2e-3, weight_decay=3e-4)
    EPOCHS = 16
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    best_r, best_st = -1.0, None
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        net.train()
        net.rbp_expert.eval()  # Keep frozen RBP branch in eval mode
        for x, s, dist, y in tr_l:
            x = x.to(DEVICE, non_blocking=True)
            s = s.to(DEVICE, non_blocking=True)
            dist = dist.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out = net(x, s, dist)
                loss = F.binary_cross_entropy_with_logits(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()
        vr, _, _, _ = evaluate(net, va_l)
        if vr > best_r:
            best_r = vr
            best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 6, 12, EPOCHS):
            print(f"  [{tag}] Epoch {ep:2d}/{EPOCHS} | Val Pearson r = {vr:.4f}")

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    te_r, te_rho, preds, trues = evaluate(net, te_l)
    torch.save(net.state_dict(), os.path.join(OUT_DIR, save_name))
    print(f">>> [{tag}] Done ({time.time()-t0:.1f}s) | Held-out Chr20-22 Test Set: Pearson r = {te_r:.4f} | Spearman ρ = {te_rho:.4f}\n")
    return te_r, te_rho, preds, trues


print("\n=== [2] Training Step 3A Dual-Branch Fusion Architecture (Zero-Leakage Held-out Chr20-22 Eval) ===")
r_pure, rho_pure, p_pure, t_pure = run_experiment(False, "3A-Pure (Seq+Struct+RBP)", "best_step3a_pure.pt")
r_full, rho_full, p_full, t_full = run_experiment(True,  "3A-Full (+Distal Context)", "best_step3a_full.pt")


# Plot full progression comparison figure (Step 1 -> Step 2 -> Step 3A-Pure -> Step 3A-Full)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# Panel A: Full milestone progression bar chart
ax = axes[0]
labels = ["Step 1\nRaw TPM", "Step 2\nSeq PAU", "Step 3A-Pure\n+Struct+RBP", "Step 3A-Full\n+Distal Ctx"]
vals = [0.2869, 0.7418, r_pure, r_full]
cols = ["#bdbdbd", "#fdae6b", "#2b8cbe", "#238b45"]
bs = ax.bar(range(4), vals, color=cols, width=0.55)
for bar, v in zip(bs, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Held-out Chr20-22 Pearson r")
ax.set_title("A. Real-Genome Progression (Zero Leakage)", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

# Panel B: 3A-Pure predicted vs. observed density scatter plot
ax = axes[1]
hb = ax.hexbin(t_pure, p_pure, gridsize=32, cmap="viridis", mincnt=1, bins="log")
ax.plot([0, 1], [0, 1], "r--", lw=1.3, alpha=0.8)
plt.colorbar(hb, ax=ax, label="log10(Count)")
ax.set_xlabel("Observed Relative PAU")
ax.set_ylabel("Predicted PAU (Seq+Struct+RBP)")
ax.set_title(f"B. Step 3A-Pure (r={r_pure:.3f}, ρ={rho_pure:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.25)

# Panel C: 3A-Full predicted vs. observed density scatter plot
ax = axes[2]
hb2 = ax.hexbin(t_full, p_full, gridsize=32, cmap="plasma", mincnt=1, bins="log")
ax.plot([0, 1], [0, 1], "c--", lw=1.3, alpha=0.8)
plt.colorbar(hb2, ax=ax, label="log10(Count)")
ax.set_xlabel("Observed Relative PAU")
ax.set_ylabel("Predicted PAU (+Distal Context)")
ax.set_title(f"C. Step 3A-Full (r={r_full:.3f}, ρ={rho_full:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "step3a_dual_branch_report.png")
plt.savefig(fig_path, dpi=180)
print(f">>> Step 3A report figure saved: {fig_path}")
