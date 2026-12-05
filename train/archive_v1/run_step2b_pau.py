#!/usr/bin/env python3
"""
Step 2B: Build relative PAU dataset by grouping tandem PolyASite 2.0 sites + run transfer-learning
ablation using the pretrained 0.9126 AUROC RBP backbone (Scratch vs. RBP-Pretrained -> Relative PAU)
"""
import gzip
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
from models.apa_oracle import MultiTaskAPAOracle

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/content/immuno_apa_design/data_raw"
PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
OUT_DIR = "/content/immuno_apa_design/runs/step2_upgrade"

RBPS = ["PTBP1", "CSTF2", "CSTF2T", "CPSF6", "PABPC4", "HNRNPK", "HNRNPC", "U2AF2"]
# Measured Stage 2A 8-RBP AUROCs on held-out test chromosomes chr20-22
STAGE2A_AUCS = [0.9549, 0.8541, 0.9268, 0.8686, 0.8275, 0.9435, 0.9813, 0.9440]

SEQ_LEN = 256
HALF = SEQ_LEN // 2
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3

train_chroms = {f"chr{i}" for i in range(1, 18)}
val_chroms = {"chr18", "chr19"}
test_chroms = {"chr20", "chr21", "chr22"}

def get_split(ch: str):
    if ch in train_chroms: return "train"
    if ch in val_chroms:   return "val"
    if ch in test_chroms:  return "test"
    return None

bed_gz = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz")
tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
chrom_sizes = tb.chroms()

def fetch_seq_arr(ch: str, center: int, strand: str):
    st, en = center - HALF, center + HALF
    if st < 0 or en > chrom_sizes.get(ch, 0):
        return None
    s = tb.sequence(ch, st, en).upper()
    if len(s) != SEQ_LEN or "N" in s:
        return None
    if strand == "-":
        s = s.translate(COMP)[::-1]
    return BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]

# Collect all TE sites per (chr, strand) and cluster same-strand tandem 3'UTR sites within <= 5000 bp into an APA locus
t0 = time.time()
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

pau_splits = {sp: {"X": [], "pau": [], "is_distal": []} for sp in ("train", "val", "test")}
n_loci_used = 0
for (ch, strand), items in strand_sites.items():
    items.sort(key=lambda x: x[0])
    # Same-strand tandem clustering: adjacent TE sites within <= 5000 bp belong to the same 3'UTR APA locus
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
        # Sort along transcription direction (ascending on '+', descending on '-')
        locus.sort(key=lambda x: x[0], reverse=(strand == "-"))
        n_loci_used += 1
        n_sites = len(locus)
        for rank_i, (rep, tpm) in enumerate(locus):
            arr = fetch_seq_arr(ch, rep, strand)
            if arr is None:
                continue
            pau_splits[sp]["X"].append(arr)
            pau_splits[sp]["pau"].append(tpm / tot_tpm)
            pau_splits[sp]["is_distal"].append(1.0 if rank_i == n_sites - 1 else 0.0)

tb.close()
print(f"Build complete: retained {n_loci_used:,} multi-PAS tandem 3'UTR loci ({time.time()-t0:.1f}s)")
for sp in ("train", "val", "test"):
    X = np.stack(pau_splits[sp]["X"]).astype(np.uint8)
    pau = np.array(pau_splits[sp]["pau"], dtype=np.float32)
    distal = np.array(pau_splits[sp]["is_distal"], dtype=np.float32)
    np.savez_compressed(os.path.join(PROC_DIR, f"pau_relative_{sp}.npz"), X=X, pau=pau, is_distal=distal)
    print(f"  [PAU {sp:<5}] N={len(X):>6,} | mean={pau.mean():.3f} | std={pau.std():.3f}")


class PAUDataset(Dataset):
    def __init__(self, path: str):
        d = np.load(path)
        self.X, self.pau = d["X"], d["pau"]
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return F.one_hot(torch.from_numpy(self.X[i].astype(np.int64)), 4).float(), torch.tensor(self.pau[i])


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
    return float(np.corrcoef(ps, ts)[0, 1]), float(spearmanr(ps, ts).statistic), ps, ts


def train_pau(init_ckpt=None, tag="Scratch"):
    torch.manual_seed(SEED)
    net = MultiTaskAPAOracle(n_rbps=len(RBPS), d_model=128, seq_len=256).to(DEVICE)
    if init_ckpt is not None:
        net.load_state_dict(torch.load(init_ckpt, map_location=DEVICE, weights_only=True))
    lr = 4e-4 if init_ckpt is not None else 1.2e-3
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4)
    ep_n = 14
    s = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=ep_n)
    sc = torch.amp.GradScaler("cuda")
    best_r, best_st = -1.0, None
    for ep in range(1, ep_n + 1):
        net.train()
        for x, y in ptr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out, _ = net(x)
                loss = F.binary_cross_entropy_with_logits(out, y)
            sc.scale(loss).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            sc.step(o)
            sc.update()
        s.step()
        vr, _, _, _ = eval_pau(net, pva_l)
        if vr > best_r:
            best_r = vr
            best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    tr_p, tr_s, preds, trues = eval_pau(net, pte_l)
    print(f"  [{tag:<16}] Held-out Chr20-22 Test PAU | Pearson r = {tr_p:.4f} | Spearman ρ = {tr_s:.4f}")
    if init_ckpt is not None:
        torch.save(net.state_dict(), os.path.join(OUT_DIR, "best_pau_finetuned.pt"))
    return tr_p, tr_s, preds, trues


print("\n=== [Stage 2B] Intra-gene relative PAU ablation (Zero-leakage Chr20-22 Test) ===")
ckpt_2a = os.path.join(OUT_DIR, "rbp_pretrained_backbone.pt")
r_scr, s_scr, _, _ = train_pau(None, "PAU (Scratch)")
r_pre, s_pre, p_pre, t_pre = train_pau(ckpt_2a, "PAU (RBP-Pretr)")

# Plot report figure
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

ax = axes[0]
y_pos = np.arange(len(RBPS))
bars = ax.barh(y_pos, STAGE2A_AUCS, color="#2b8cbe", alpha=0.9)
ax.axvline(0.5, color="gray", ls="--", lw=1)
for bar, v in zip(bars, STAGE2A_AUCS):
    ax.text(v + 0.008, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
ax.set_yticks(y_pos); ax.set_yticklabels(RBPS, fontsize=9, fontweight="bold")
ax.set_xlim(0.45, 1.05)
ax.set_xlabel("Held-out Chr20-22 Test AUROC")
ax.set_title(f"A. Stage 2A: All 8 RBPs (Mean AUROC={np.mean(STAGE2A_AUCS):.3f})", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.3)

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
ax.set_title("B. Real-Data Ablation: Target & RBP Transfer", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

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
