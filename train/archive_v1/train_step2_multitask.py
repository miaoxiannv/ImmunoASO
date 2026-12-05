#!/usr/bin/env python3
"""
Step 2 Public-Data Upgraded Training (A100):
  Stage 2A: Pretrain backbone on transcriptome-wide balanced ENCODE 8-RBP eCLIP dataset
            -> evaluate AUROC for all 8 RBPs on unseen held-out chromosomes (chr20-22).
  Stage 2B: Ablation study on PolyASite 2.0 intra-gene relative APA usage (PAU):
            (1) Training from scratch (Scratch) to predict relative PAU
            (2) Transfer fine-tuning from Stage 2A RBP-eCLIP pretrained weights (RBP-Pretrained -> PAU)
            Tests whether pretraining on RBP binding syntax yields real gains for 3'UTR APA PAU prediction.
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
PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
OUT_DIR = "/content/immuno_apa_design/runs/step2_upgrade"
os.makedirs(OUT_DIR, exist_ok=True)


class EclipDataset(Dataset):
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.X = d["X"]
        self.y = d["y"]
        self.rbps = [str(r) for r in d["rbps"]]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = F.one_hot(torch.from_numpy(self.X[i].astype(np.int64)), 4).float()
        return x, torch.from_numpy(self.y[i])


class PAUDataset(Dataset):
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.X = d["X"]
        self.pau = d["pau"]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = F.one_hot(torch.from_numpy(self.X[i].astype(np.int64)), 4).float()
        return x, torch.tensor(self.pau[i], dtype=torch.float32)


print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0)}) ===")

# =============================================================================
# Stage 2A: Transcriptome-wide 8-RBP balanced eCLIP pretraining
# =============================================================================
print("\n=== [Stage 2A] Training transcriptome-wide 8-RBP eCLIP binding backbone ===")
ec_tr = EclipDataset(os.path.join(PROC_DIR, "eclip_balanced_train.npz"))
ec_va = EclipDataset(os.path.join(PROC_DIR, "eclip_balanced_val.npz"))
ec_te = EclipDataset(os.path.join(PROC_DIR, "eclip_balanced_test.npz"))
rbps = ec_tr.rbps

tr_l = DataLoader(ec_tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
va_l = DataLoader(ec_va, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
te_l = DataLoader(ec_te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

pos_r = ec_tr.y.mean(axis=0)
pw = torch.tensor(np.clip((1.0 - pos_r) / np.maximum(pos_r, 1e-4), 1.0, 20.0),
                  dtype=torch.float32, device=DEVICE)
bce = nn.BCEWithLogitsLoss(pos_weight=pw)

model_rbp = MultiTaskAPAOracle(n_rbps=len(rbps), d_model=128, seq_len=256).to(DEVICE)
opt = torch.optim.AdamW(model_rbp.parameters(), lr=1.5e-3, weight_decay=2e-4)
EPOCHS_2A = 14
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_2A)
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def eval_eclip(net, loader):
    net.eval()
    ps, ts = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda"):
            _, logits = net(x.to(DEVICE, non_blocking=True))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ts.append(y.numpy())
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    aucs = [float(roc_auc_score(ts[:, j], ps[:, j])) for j in range(len(rbps))]
    aps = [float(average_precision_score(ts[:, j], ps[:, j])) for j in range(len(rbps))]
    return float(np.mean(aucs)), aucs, aps


t0 = time.time()
best_auc = -1.0
ckpt_2a = os.path.join(OUT_DIR, "rbp_pretrained_backbone.pt")
for ep in range(1, EPOCHS_2A + 1):
    model_rbp.train()
    for x, y in tr_l:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            _, logits = model_rbp(x)
            loss = bce(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model_rbp.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    sch.step()
    va_auc, _, _ = eval_eclip(model_rbp, va_l)
    if va_auc > best_auc:
        best_auc = va_auc
        torch.save(model_rbp.state_dict(), ckpt_2a)
    if ep in (1, 5, 10, EPOCHS_2A):
        print(f"  [2A] Epoch {ep:2d}/{EPOCHS_2A} | Val Mean 8-RBP AUROC = {va_auc:.4f}")

model_rbp.load_state_dict(torch.load(ckpt_2a, map_location=DEVICE, weights_only=True))
te_mean_auc, te_aucs, te_aps = eval_eclip(model_rbp, te_l)
print(f"Stage 2A complete ({time.time()-t0:.1f}s) | Held-out chr20-22 Mean AUROC = {te_mean_auc:.4f}")
for r_n, a, ap in zip(rbps, te_aucs, te_aps):
    print(f"  {r_n:<8}: AUROC = {a:.4f} | AUPRC = {ap:.4f}")


# =============================================================================
# Stage 2B: Intra-gene relative APA usage (PAU) -- Scratch vs. RBP-Pretrained ablation
# =============================================================================
print("\n=== [Stage 2B] Intra-gene relative PAU ablation: Scratch vs. RBP-eCLIP transfer learning ===")
pau_tr = PAUDataset(os.path.join(PROC_DIR, "pau_relative_train.npz"))
pau_va = PAUDataset(os.path.join(PROC_DIR, "pau_relative_val.npz"))
pau_te = PAUDataset(os.path.join(PROC_DIR, "pau_relative_test.npz"))

ptr_l = DataLoader(pau_tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
pva_l = DataLoader(pau_va, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
pte_l = DataLoader(pau_te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)


@torch.no_grad()
def eval_pau(net, loader):
    net.eval()
    ps, ts = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda"):
            out, _ = net(x.to(DEVICE, non_blocking=True))
            pred = torch.sigmoid(out.float())
        ps.append(pred.cpu().numpy())
        ts.append(y.numpy())
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    r_p = float(np.corrcoef(ps, ts)[0, 1])
    r_s = float(spearmanr(ps, ts).statistic)
    return r_p, r_s, ps, ts


def train_pau_model(init_ckpt=None, tag="Scratch"):
    torch.manual_seed(SEED)
    net = MultiTaskAPAOracle(n_rbps=len(rbps), d_model=128, seq_len=256).to(DEVICE)
    if init_ckpt is not None:
        net.load_state_dict(torch.load(init_ckpt, map_location=DEVICE, weights_only=True))
    lr = 5e-4 if init_ckpt is not None else 1.2e-3
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4)
    ep_n = 14
    s = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=ep_n)
    sc = torch.amp.GradScaler("cuda")
    best_r, best_st = -1.0, None
    hist = []
    for ep in range(1, ep_n + 1):
        net.train()
        for x, y in ptr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out, _ = net(x)
                # PAU in (0, 1): BCEWithLogits fits fractional usage distributions much more stably than MSE
                loss = F.binary_cross_entropy_with_logits(out, y)
            sc.scale(loss).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            sc.step(o)
            sc.update()
        s.step()
        vr, _, _, _ = eval_pau(net, pva_l)
        hist.append(vr)
        if vr > best_r:
            best_r = vr
            best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    tr_p, tr_s, preds, trues = eval_pau(net, pte_l)
    print(f"  [{tag:<16}] Held-out Chr20-22 Test PAU | Pearson r = {tr_p:.4f} | Spearman r = {tr_s:.4f}")
    if init_ckpt is not None:
        torch.save(net.state_dict(), os.path.join(OUT_DIR, "best_pau_finetuned.pt"))
    return tr_p, tr_s, hist, preds, trues


r_scr, s_scr, h_scr, _, _ = train_pau_model(None, "PAU (Scratch)")
r_pre, s_pre, h_pre, p_pre, t_pre = train_pau_model(ckpt_2a, "PAU (RBP-Pretr)")


# =============================================================================
# Plot Step 1 vs. Step 2 upgrade comparison figure
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# Panel A: eCLIP binding AUROC for all 8 RBPs on held-out chr20-22
ax = axes[0]
y_pos = np.arange(len(rbps))
bars = ax.barh(y_pos, te_aucs, color="#2b8cbe", alpha=0.9)
ax.axvline(0.5, color="gray", ls="--", lw=1)
for bar, v in zip(bars, te_aucs):
    ax.text(v + 0.008, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
ax.set_yticks(y_pos); ax.set_yticklabels(rbps, fontsize=9, fontweight="bold")
ax.set_xlim(0.45, 1.03)
ax.set_xlabel("Held-out Chr20-22 Test AUROC")
ax.set_title(f"A. Stage 2A: All 8 RBPs (Mean AUROC={te_mean_auc:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.3)

# Panel B: Ablation bar chart (Step 1 Raw TPM vs. Step 2 Relative PAU Scratch vs. RBP-Pretrained transfer)
ax = axes[1]
names = ["Step 1:\nRaw TPM\n(Confounded)", "Step 2:\nRelative PAU\n(Scratch)", "Step 2:\nRelative PAU\n(RBP-Pretrained)"]
vals = [0.2869, r_scr, r_pre]
cols = ["#bdbdbd", "#fdae6b", "#31a354"]
bs = ax.bar(range(3), vals, color=cols, width=0.52)
for bar, v in zip(bs, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"r = {v:.3f}", ha="center", fontsize=9.5, fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylim(0, max(vals) + 0.14)
ax.set_ylabel("Held-out Chr20-22 Pearson r")
ax.set_title("B. Real-Data Ablation: Target & Transfer Learning", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

# Panel C: RBP-Pretrained predicted vs. observed intra-gene relative PAU density scatter plot
ax = axes[2]
hb = ax.hexbin(t_pre, p_pre, gridsize=32, cmap="viridis", mincnt=1, bins="log")
ax.plot([0, 1], [0, 1], "r--", lw=1.3, alpha=0.8)
plt.colorbar(hb, ax=ax, label="log10(Count)")
ax.set_xlabel("Observed Intra-Gene Relative PAU")
ax.set_ylabel("Predicted Relative PAU")
ax.set_title(f"C. Endogenous Relative PAU (r={r_pre:.3f}, ρ={s_pre:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "step2_upgrade_report.png")
plt.savefig(fig_path, dpi=180)
print(f"\n>>> Step 2 upgrade report figure saved: {fig_path}")
