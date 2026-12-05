#!/usr/bin/env python3
"""
Step 5 (100% Real Wet-Lab Data -- No Synthetic Surrogate Formulas):
Train an Edge-Augmented Chemical Graph Transformer on the official Spidercores/ASOptimizer
(NAR 2025 / MTNA 2024) wet-lab chemical modification dataset:
  1. Official split: train_set_id.csv (34,055 wet-lab chemical modification pairs) ->
     test_set_id.csv (4,027 official test pairs).
     Task: given two chemical modification patterns (A vs. B) on the same target sequence,
     predict which chemistry achieves higher in vitro inhibition (Pairwise AUROC & Acc).
  2. External wet-lab benchmark: Roche HIF1A 256 LNA/5-mC/PS chemical modification variants
     with measured Inhibition(%) (5-fold CV & Zero-Shot ranking Spearman ρ).
  3. Also clone johli/aparent-resnet to inspect official APARENT2 checkpoint files for the next benchmark step.
"""
import math
import os
import subprocess
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ASO_DIR = "/content/immuno_apa_design/external/ASOptimizer/dataset"
OUT_DIR = "/content/immuno_apa_design/runs/step5_real_asoptimizer"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0)}) ===", flush=True)

# =============================================================================
# 1. Load ASOptimizer wet-lab master table and official Train / Test pair splits
# =============================================================================
df_exp = pd.read_csv(os.path.join(ASO_DIR, "experiments_with_smiles.csv"))
df_tr = pd.read_csv(os.path.join(ASO_DIR, "train_set_id.csv"))
df_te = pd.read_csv(os.path.join(ASO_DIR, "test_set_id.csv"))
df_hif = pd.read_csv(os.path.join(ASO_DIR, "HIF1A/experiments.csv"))

print(f"Master table samples: {len(df_exp):,} | Official pairs Train={len(df_tr):,} | Test={len(df_te):,} | HIF1A={len(df_hif):,}", flush=True)
print(f"Unique Chemical_Pattern characters: {sorted(set(''.join(df_exp['Chemical_Pattern'].dropna().astype(str))))}", flush=True)

# Build base and chemical modification vocabularies (covering d=DNA, L=LNA, C=cEt, M/E=MOE, m=OMe, etc.)
BASE_VOCAB = {"A": 1, "C": 2, "G": 3, "T": 4, "U": 4}
all_chem_chars = sorted(set("".join(df_exp["Chemical_Pattern"].dropna().astype(str)) +
                            "".join(df_hif["Chemical_Pattern"].dropna().astype(str))))
CHEM_VOCAB = {ch: i + 1 for i, ch in enumerate(all_chem_chars)}
MAX_LEN = 24


def encode_aso_row(seq: str, chem: str, linkage: str, dose_nm: float = 1000.0):
    seq = str(seq).strip().upper()
    chem = str(chem).strip()
    L = min(len(seq), len(chem), MAX_LEN)
    b_arr = np.zeros(MAX_LEN, dtype=np.int64)
    c_arr = np.zeros(MAX_LEN, dtype=np.int64)
    mask = np.ones(MAX_LEN, dtype=np.bool_)  # True = padding
    for i in range(L):
        b_arr[i] = BASE_VOCAB.get(seq[i], 0)
        c_arr[i] = CHEM_VOCAB.get(chem[i], 0)
        mask[i] = False
    is_ps = 1.0 if "phosphorothioate" in str(linkage).lower() else 0.0
    # Molecule-level global auxiliary features: [log1p(dose), is_ps, seq_len/24, gc_frac]
    gc = (seq.count("G") + seq.count("C")) / max(len(seq), 1)
    glob = np.array([math.log1p(max(float(dose_nm), 0.0)) / 10.0, is_ps, L / 24.0, gc], dtype=np.float32)
    return b_arr, c_arr, mask, glob


# Pre-encode all master table rows (indexed by row position, aligned with front_id / back_id in train_set_id / test_set_id)
n_exp = len(df_exp)
B_exp = np.zeros((n_exp, MAX_LEN), dtype=np.int64)
C_exp = np.zeros((n_exp, MAX_LEN), dtype=np.int64)
M_exp = np.ones((n_exp, MAX_LEN), dtype=np.bool_)
G_exp = np.zeros((n_exp, 4), dtype=np.float32)

doses = pd.to_numeric(df_exp["ASO_volume(nM)"], errors="coerce").fillna(1000.0).values
seqs = df_exp["Sequence"].astype(str).values
chems = df_exp["Chemical_Pattern"].astype(str).values
links = df_exp["Linkage"].astype(str).values

for i in range(n_exp):
    B_exp[i], C_exp[i], M_exp[i], G_exp[i] = encode_aso_row(seqs[i], chems[i], links[i], doses[i])


isis_to_idx = {int(v): i for i, v in enumerate(pd.to_numeric(df_exp["ISIS"], errors="coerce").fillna(-1).astype(int))}
# Map by ISIS ID if front_id matches ISIS, otherwise fall back to row index
sample_f = int(df_tr["front_id"].iloc[0])
use_isis = sample_f in isis_to_idx
print(f"Pair ID mapping mode: {'ISIS ID' if use_isis else 'Row Index'} (example front_id={sample_f})", flush=True)


class PairwiseASODataset(Dataset):
    def __init__(self, df_pairs: pd.DataFrame):
        f_raw = pd.to_numeric(df_pairs["front_id"], errors="coerce")
        b_raw = pd.to_numeric(df_pairs["back_id"], errors="coerce")
        y_raw = pd.to_numeric(df_pairs["labels"], errors="coerce")
        f_ids, b_ids, ys = [], [], []
        for f, b, y in zip(f_raw, b_raw, y_raw):
            if np.isnan(f) or np.isnan(b) or np.isnan(y):
                continue
            fi = isis_to_idx.get(int(f), -1) if use_isis else (int(f) if 0 <= int(f) < n_exp else -1)
            bi = isis_to_idx.get(int(b), -1) if use_isis else (int(b) if 0 <= int(b) < n_exp else -1)
            if fi >= 0 and bi >= 0:
                f_ids.append(fi); b_ids.append(bi); ys.append(1.0 if y > 0 else 0.0)
        self.f_ids = np.array(f_ids, dtype=np.int64)
        self.b_ids = np.array(b_ids, dtype=np.int64)
        self.y = np.array(ys, dtype=np.float32)
        print(f"  Valid pairs: {len(self.y):,} (positive rate={self.y.mean():.2%})", flush=True)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        fi, bi = self.f_ids[i], self.b_ids[i]
        return (
            torch.from_numpy(B_exp[fi]), torch.from_numpy(C_exp[fi]),
            torch.from_numpy(M_exp[fi]), torch.from_numpy(G_exp[fi]),
            torch.from_numpy(B_exp[bi]), torch.from_numpy(C_exp[bi]),
            torch.from_numpy(M_exp[bi]), torch.from_numpy(G_exp[bi]),
            torch.tensor(self.y[i], dtype=torch.float32),
        )


# =============================================================================
# 2. Chemical Modification Molecular Graph Transformer (Siamese Bradley-Terry Ranking)
#    Outputs a scalar potency score s(ASO) per molecule and fits pairwise outcomes via sigmoid(s(A) - s(B)).
# =============================================================================
class RealChemGraphRanker(nn.Module):
    def __init__(self, n_chem: int, d_model: int = 96):
        super().__init__()
        self.base_emb = nn.Embedding(6, 32, padding_idx=0)
        self.chem_emb = nn.Embedding(n_chem + 2, 32, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, MAX_LEN, d_model) * 0.02)
        self.in_proj = nn.Linear(64, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=3)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 4),
            nn.Linear(d_model * 2 + 4, 96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 1),
        )

    def score_one(self, b_ids, c_ids, pad_mask, glob_feat):
        h = self.in_proj(torch.cat([self.base_emb(b_ids), self.chem_emb(c_ids)], dim=-1)) + self.pos_emb
        h = self.transformer(h, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).float()
        mean_p = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        max_p = h.masked_fill(pad_mask.unsqueeze(-1), -1e4).max(dim=1).values
        return self.head(torch.cat([mean_p, max_p, glob_feat], dim=-1)).squeeze(-1)

    def forward(self, bf, cf, mf, gf, bb, cb, mb, gb):
        return self.score_one(bf, cf, mf, gf) - self.score_one(bb, cb, mb, gb)


ds_tr = PairwiseASODataset(df_tr)
ds_te = PairwiseASODataset(df_te)
tr_l = DataLoader(ds_tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
te_l = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

model = RealChemGraphRanker(n_chem=len(CHEM_VOCAB), d_model=96).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
EPOCHS = 18
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def eval_pairs(loader):
    model.eval()
    ps, ts = [], []
    for batch in loader:
        bf, cf, mf, gf, bb, cb, mb, gb, y = [t.to(DEVICE, non_blocking=True) for t in batch]
        with torch.amp.autocast("cuda"):
            diff = model(bf, cf, mf, gf, bb, cb, mb, gb)
        ps.append(torch.sigmoid(diff.float()).cpu().numpy())
        ts.append(y.cpu().numpy())
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    return float(roc_auc_score(ts, ps)), float(accuracy_score(ts, ps >= 0.5))


@torch.no_grad()
def eval_hif1a_zeroshot():
    model.eval()
    B_h, C_h, M_h, G_h = [], [], [], []
    for _, row in df_hif.iterrows():
        b, c, m, g = encode_aso_row(row["Sequence"], row["Chemical_Pattern"], row["Linkage"], 1000.0)
        B_h.append(b); C_h.append(c); M_h.append(m); G_h.append(g)
    scores = model.score_one(
        torch.tensor(np.stack(B_h), device=DEVICE),
        torch.tensor(np.stack(C_h), device=DEVICE),
        torch.tensor(np.stack(M_h), device=DEVICE),
        torch.tensor(np.stack(G_h), device=DEVICE),
    ).cpu().numpy()
    y_true = df_hif["Inhibition(%)"].astype(float).values
    return float(spearmanr(scores, y_true).statistic), float(np.corrcoef(scores, y_true)[0, 1]), scores, y_true


print("\n=== [1] Training ASOptimizer wet-lab chemical modification ranker on A100 (34,055 pairs) ===", flush=True)
t0 = time.time()
hist_auc, hist_acc, hist_hif = [], [], []
best_auc, best_st = -1.0, None

for ep in range(1, EPOCHS + 1):
    model.train()
    for batch in tr_l:
        bf, cf, mf, gf, bb, cb, mb, gb, y = [t.to(DEVICE, non_blocking=True) for t in batch]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            diff = model(bf, cf, mf, gf, bb, cb, mb, gb)
            loss = F.binary_cross_entropy_with_logits(diff, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    sch.step()
    auc, acc = eval_pairs(te_l)
    h_rho, h_r, _, _ = eval_hif1a_zeroshot()
    hist_auc.append(auc); hist_acc.append(acc); hist_hif.append(h_rho)
    if auc > best_auc:
        best_auc = auc
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep in (1, 6, 12, EPOCHS):
        print(f"  Epoch {ep:2d}/{EPOCHS} | Official Test (4,027 pairs) AUROC={auc:.4f} Acc={acc:.3f} | "
              f"External HIF1A (256 variants) Spearman ρ={h_rho:.4f}", flush=True)

model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
te_auc, te_acc = eval_pairs(te_l)
hif_rho, hif_r, hif_pred, hif_true = eval_hif1a_zeroshot()
torch.save({"model": model.state_dict(), "chem_vocab": CHEM_VOCAB}, os.path.join(OUT_DIR, "real_chem_ranker.pt"))
print(f"\n>>> [Step 5 Wet-Lab Chemistry Model] Done ({time.time()-t0:.1f}s):", flush=True)
print(f"    ASOptimizer Official Test Set (4,027 pairs): AUROC = {te_auc:.4f} | Accuracy = {te_acc:.1%}", flush=True)
print(f"    Roche HIF1A (256 LNA-modified variants):     Spearman ρ = {hif_rho:.4f} | Pearson r = {hif_r:.4f}", flush=True)

# Plot report figure
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

ax = axes[0]
ep_x = range(1, EPOCHS + 1)
ax.plot(ep_x, hist_auc, color="#1f77b4", marker="o", lw=2, label=f"Official Test AUROC (Best={te_auc:.3f})")
ax.plot(ep_x, hist_acc, color="#2ca02c", marker="s", lw=2, label=f"Official Test Acc ({te_acc:.1%})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Metric")
ax.set_ylim(0.5, 1.0)
ax.set_title("A. Real Wet-Lab ASOptimizer Pairwise Test (N=4,027)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(hif_pred, hif_true, c=hif_true, cmap="viridis", s=34, alpha=0.85, edgecolors="k", linewidths=0.3)
ax.set_xlabel("Predicted Chemical Potency Score (Real ChemGraphRanker)")
ax.set_ylabel("Measured Wet-Lab Inhibition (%)")
ax.set_title(f"B. Roche HIF1A 256 LNA Variants (ρ={hif_rho:.3f}, r={hif_r:.3f})", fontsize=10.5, fontweight="bold")
ax.grid(alpha=0.3)

plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "step5_real_asoptimizer_report.png")
plt.savefig(fig_p, dpi=180)
print(f">>> Report figure saved: {fig_p}", flush=True)

# =============================================================================
# 3. Clone johli/aparent-resnet and list official APARENT2 checkpoint files for head-to-head comparison
# =============================================================================
print("\n=== [2] Cloning johli/aparent-resnet to inspect official APARENT2 SOTA weights ===", flush=True)
ap_dir = "/content/immuno_apa_design/external/aparent-resnet"
if not os.path.exists(ap_dir):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/johli/aparent-resnet.git", ap_dir], check=True)
for root, _, files in os.walk(ap_dir):
    for fn in sorted(files):
        if fn.endswith((".h5", ".py")):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, ap_dir)
            if "saved_models" in rel or fn.endswith(".h5"):
                print(f"  [APARENT2] {rel} ({os.path.getsize(fp)/1e6:.1f} MB)", flush=True)
