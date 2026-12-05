#!/usr/bin/env python3
"""
v2.0 Data & Backbone Scale-Up: ENCODE Full 100+ Human RBP eCLIP Multi-Task Foundation Encoder (A100)
================================================================================
Scales up from 8 RBPs in v1.0 to all ~100+ high-confidence ENCODE GRCh38 eCLIP RBPs, covering:
  - APA / 3'-end processing family: CPSF6, CSTF2, CSTF2T, PABPC4, NUDT21, LARP4 ...
  - RNA helicase family (parallel to DHX9): DDX3X, DDX6, DDX24, DDX42, DDX55, DHX30, UPF1 ...
  - Immune/inflammatory & RNA stability regulators: PTBP1, HNRNPK, HNRNPC, TIA1, TIAL1, IGF2BP1/2/3, RBFOX2, TARDBP ...
Uses strict chromosome-level leakage-free splits (chr1-17 train / chr18-19 val / chr20-22 held-out test),
trains the high-capacity v2.0 multi-task foundation model on A100, and outputs the full held-out per-RBP AUROC leaderboard!
"""
import concurrent.futures
import gzip
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/content/immuno_apa_design")
from models.apa_oracle import DilatedResBlock

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/content/immuno_apa_design/data_raw"
ECLIP_DIR = os.path.join(DATA_DIR, "encode_eclip_all")
PROC_DIR = "/content/immuno_apa_design/data_proc_rbp100"
OUT_DIR = "/content/immuno_apa_design/runs/v2_rbp100_foundation"
os.makedirs(ECLIP_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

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

print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0)}) ===", flush=True)

# =============================================================================
# 1. Query ENCODE and download all GRCh38 eCLIP narrowPeak files with 16 threads
# =============================================================================
NPZ_TR = os.path.join(PROC_DIR, "rbp100_train.npz")
if not os.path.exists(NPZ_TR):
    print("\n=== [1] Querying ENCODE API and concurrently downloading all GRCh38 eCLIP RBPs ===", flush=True)
    t0 = time.time()
    q_url = (
        "https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
        "&assembly=GRCh38&status=released&assay_title=eCLIP&output_type=peaks"
        "&field=href&field=biological_replicates&field=target.label&limit=all&format=json"
    )
    req = urllib.request.Request(q_url, headers={"Accept": "application/json", "User-Agent": "immuno-apa/2.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read().decode("utf-8"))

    by_rbp = defaultdict(list)
    for fobj in res.get("@graph", []):
        tgt = fobj.get("target", {})
        lbl = tgt.get("label") if isinstance(tgt, dict) else None
        if not lbl or "href" not in fobj:
            continue
        reps = fobj.get("biological_replicates", [])
        by_rbp[lbl].append((len(reps), fobj["href"]))

    # Select the file with the most merged biological replicates per RBP
    selected = []
    for lbl in sorted(by_rbp.keys()):
        by_rbp[lbl].sort(key=lambda x: -x[0])
        selected.append((lbl, "https://www.encodeproject.org" + by_rbp[lbl][0][1]))
    print(f"ENCODE API returned {len(selected)} unique GRCh38 eCLIP RBPs; starting 16-thread download...", flush=True)

    def dl_one(item):
        lbl, url = item
        dst = os.path.join(ECLIP_DIR, f"{lbl}.bed.gz")
        if os.path.exists(dst) and os.path.getsize(dst) > 200:
            return lbl, dst
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "immuno-apa/2.0"})
            with urllib.request.urlopen(rq, timeout=30) as resp, open(dst, "wb") as f:
                f.write(resp.read())
            return lbl, dst
        except Exception:
            return lbl, None

    dl_files = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for lbl, dst in ex.map(dl_one, selected):
            if dst is not None:
                dl_files[lbl] = dst
    print(f"Concurrent download finished: {len(dl_files)} RBP eCLIP files ({time.time()-t0:.1f}s)", flush=True)

    # Parse all RBP peaks and retain RBPs with >=400 high-quality peaks on chr1-22 (typically ~100-120 RBPs)
    print("\n=== [2] Parsing all RBP peaks and building multi-label chromosome-split dataset ===", flush=True)
    t1 = time.time()
    raw_peaks = {}
    for lbl, fp in sorted(dl_files.items()):
        pks = []
        try:
            with gzip.open(fp, "rt", encoding="ascii", errors="ignore") as f:
                for line in f:
                    if not line or line.startswith("#"): continue
                    c = line.strip().split("\t")
                    if len(c) < 6: continue
                    ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
                    if get_split(ch) is None: continue
                    pks.append((ch, int(c[1]), int(c[2]), c[5]))
        except Exception:
            continue
        if len(pks) >= 400:
            raw_peaks[lbl] = pks

    rbps = sorted(raw_peaks.keys())
    R = len(rbps)
    rbp2i = {r: i for i, r in enumerate(rbps)}
    print(f"Selected {R} high-quality RBPs (>=400 peaks; total peaks: {sum(len(v) for v in raw_peaks.values()):,})", flush=True)

    # Bucket peaks on a 128-bp genomic grid: each bin records all hit RBPs for fast O(N) multi-label construction
    bin_labels = defaultdict(set)  # (ch, strand, bin_id) -> set of rbp_idx
    for lbl, pks in raw_peaks.items():
        ri = rbp2i[lbl]
        for ch, st, en, strand in pks:
            center = (st + en) // 2
            bid = center // 128
            bin_labels[(ch, strand, bid)].add(ri)

    # Subsample training set to ~120,000 windows (balancing full RBP coverage with <3 min training speed)
    rng = np.random.default_rng(SEED)
    tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
    csizes = tb.chroms()

    sp_bins = {"train": [], "val": [], "test": []}
    for key, rset in bin_labels.items():
        sp_bins[get_split(key[0])].append((key, rset))

    # Cap positive bins at 100,000 for train (+20% background negatives) and 12,000 for val/test
    max_pos = {"train": 100000, "val": 12000, "test": 12000}
    for sp in ("train", "val", "test"):
        items = sp_bins[sp]
        if len(items) > max_pos[sp]:
            sel_idx = rng.choice(len(items), size=max_pos[sp], replace=False)
            items = [items[i] for i in sel_idx]

        X_l, Y_l = [], []
        for (ch, strand, bid), rset in items:
            center = bid * 128 + 64
            st, en = center - HALF, center + HALF
            if st < 0 or en > csizes.get(ch, 0): continue
            s = tb.sequence(ch, st, en).upper()
            if len(s) != SEQ_LEN or "N" in s: continue
            if strand == "-": s = s.translate(COMP)[::-1]
            X_l.append(BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)])
            vec = np.zeros(R, dtype=np.uint8)
            for ri in rset: vec[ri] = 1
            Y_l.append(vec)

            # Append same-strand ±800 nt offset background negative windows at a 20% rate
            if rng.random() < 0.20:
                nbid = bid + (6 if rng.random() < 0.5 else -6)
                if (ch, strand, nbid) not in bin_labels:
                    nc = nbid * 128 + 64
                    nst, nen = nc - HALF, nc + HALF
                    if 0 <= nst and nen <= csizes.get(ch, 0):
                        ns = tb.sequence(ch, nst, nen).upper()
                        if len(ns) == SEQ_LEN and "N" not in ns:
                            if strand == "-": ns = ns.translate(COMP)[::-1]
                            X_l.append(BASE_LUT[np.frombuffer(ns.encode("ascii"), dtype=np.uint8)])
                            Y_l.append(np.zeros(R, dtype=np.uint8))

        X_arr = np.stack(X_l).astype(np.uint8)
        Y_arr = np.stack(Y_l).astype(np.uint8)
        np.savez_compressed(os.path.join(PROC_DIR, f"rbp100_{sp}.npz"), X=X_arr, y=Y_arr, rbps=np.array(rbps))
        print(f"  [{sp:<5}] N={len(X_arr):>7,} | RBP dim={R} | Mean RBPs per window={Y_arr.sum(1).mean():.2f}", flush=True)
    tb.close()
    print(f"100+ RBP dataset built in {time.time()-t1:.1f}s", flush=True)


# =============================================================================
# 2. Define v2.0 high-capacity 100+ RBP foundation encoder (256d ResNet-5 + 3-Layer Transformer)
# =============================================================================
class RBPFoundationEncoder(nn.Module):
    def __init__(self, n_rbps: int, d_model: int = 256, seq_len: int = 256):
        super().__init__()
        self.stem = nn.Conv1d(4, d_model, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len) * 0.02)
        self.conv_tower = nn.Sequential(
            DilatedResBlock(d_model, kernel_size=7, dilation=1, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=2, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=4, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=8, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=16, dropout=0.10),
        )
        self.pre_tf_norm = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=3)
        self.norm = nn.LayerNorm(d_model * 3)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )

    def forward(self, x_oh):
        h = self.conv_tower(self.stem(x_oh.transpose(1, 2)) + self.pos_emb)
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))
        L = h.size(1)
        center = h[:, L // 2 - 32: L // 2 + 32, :].mean(dim=1)
        feat = self.norm(torch.cat([center, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        return self.head(feat)


class RBP100Dataset(Dataset):
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.X = d["X"]
        self.y = d["y"]
        self.rbps = [str(r) for r in d["rbps"]]
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return F.one_hot(torch.from_numpy(self.X[i].astype(np.int64)), 4).float(), torch.from_numpy(self.y[i].astype(np.float32))


ds_tr = RBP100Dataset(os.path.join(PROC_DIR, "rbp100_train.npz"))
ds_va = RBP100Dataset(os.path.join(PROC_DIR, "rbp100_val.npz"))
ds_te = RBP100Dataset(os.path.join(PROC_DIR, "rbp100_test.npz"))
rbps = ds_tr.rbps
R = len(rbps)

tr_l = DataLoader(ds_tr, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
va_l = DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
te_l = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

pos_rates = ds_tr.y.mean(axis=0)
pw = torch.tensor(np.clip((1.0 - pos_rates) / np.maximum(pos_rates, 1e-4), 1.0, 15.0), dtype=torch.float32, device=DEVICE)
bce = nn.BCEWithLogitsLoss(pos_weight=pw)

model = RBPFoundationEncoder(n_rbps=R, d_model=256, seq_len=256).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"\n=== [3] Training v2.0 {R}-RBP foundation encoder on A100 ({n_params:.1f}M params, BF16, Train={len(ds_tr):,}) ===", flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
EPOCHS = 14
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, epochs=EPOCHS, steps_per_epoch=len(tr_l), pct_start=0.15)


@torch.no_grad()
def eval_all(loader):
    model.eval()
    ps, ts = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to(DEVICE, non_blocking=True))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ts.append(y.numpy())
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    aucs = []
    for j in range(R):
        if ts[:, j].sum() >= 10:
            aucs.append(float(roc_auc_score(ts[:, j], ps[:, j])))
        else:
            aucs.append(np.nan)
    return float(np.nanmean(aucs)), float(np.nanmedian(aucs)), np.array(aucs)


t_tr = time.time()
best_auc, best_st = -1.0, None
hist_va = []
for ep in range(1, EPOCHS + 1):
    model.train()
    for x, y in tr_l:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = bce(logits.float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    va_m, va_med, _ = eval_all(va_l)
    hist_va.append(va_m)
    if va_m > best_auc:
        best_auc = va_m
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep in (1, 4, 8, EPOCHS):
        print(f"  Epoch {ep:2d}/{EPOCHS} | Val Mean {R}-RBP AUROC = {va_m:.4f} (Median = {va_med:.4f})", flush=True)

model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
te_mean, te_med, te_aucs = eval_all(te_l)
ckpt_p = os.path.join(OUT_DIR, "rbp100_foundation_backbone.pt")
torch.save({"model": model.state_dict(), "rbps": rbps, "test_aucs": te_aucs}, ckpt_p)

valid_mask = ~np.isnan(te_aucs)
n_valid = int(valid_mask.sum())
n_gt90 = int((te_aucs[valid_mask] >= 0.90).sum())
print(f"\n>>> [v2.0 {R}-RBP foundation encoder complete ({time.time()-t_tr:.1f}s)]:", flush=True)
print(f"    Held-out test chr20-22 ({n_valid} evaluable RBPs): Mean AUROC = {te_mean:.4f} | Median AUROC = {te_med:.4f}", flush=True)
print(f"    RBPs with AUROC >= 0.90: {n_gt90}/{n_valid} ({n_gt90/max(n_valid,1):.1%})", flush=True)

# Print results for key APA / immune / RNA helicase RBPs
key_names = ["PTBP1", "HNRNPK", "HNRNPC", "CSTF2", "CSTF2T", "CPSF6", "PABPC4", "DDX3X", "DDX6", "DHX30", "UPF1", "TIA1", "TARDBP", "RBFOX2", "U2AF2", "IGF2BP1"]
print("    Key APA / immune / helicase RBP held-out test AUROC:", flush=True)
for kn in key_names:
    if kn in rbps:
        v = te_aucs[rbps.index(kn)]
        if not np.isnan(v):
            print(f"      {kn:<10}: AUROC = {v:.4f}", flush=True)

# Plot comprehensive 100+ RBP benchmark report
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# Panel A: Histogram of AUROC across all evaluable RBPs
ax = axes[0]
va_vals = te_aucs[valid_mask]
ax.hist(va_vals, bins=22, color="#2b8cbe", alpha=0.85, edgecolor="white")
ax.axvline(te_mean, color="#d95f02", lw=2, ls="--", label=f"Mean = {te_mean:.3f}")
ax.axvline(0.90, color="#2ca02c", lw=1.6, ls=":", label=f">=0.90 ({n_gt90}/{n_valid} RBPs)")
ax.set_xlabel("Held-out Chr20-22 Test AUROC")
ax.set_ylabel("Number of RBPs")
ax.set_title(f"A. ENCODE {n_valid}-RBP Foundation AUROC Distribution", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25)

# Panel B: Top 15 highest-AUROC RBPs
ax = axes[1]
valid_pairs = sorted([(rbps[i], te_aucs[i]) for i in range(R) if not np.isnan(te_aucs[i])], key=lambda x: -x[1])
top15 = valid_pairs[:15][::-1]
ax.barh(range(len(top15)), [x[1] for x in top15], color="#31a354", alpha=0.88)
for idx, (rn, rv) in enumerate(top15):
    ax.text(rv + 0.004, idx, f"{rv:.3f}", va="center", fontsize=8, fontweight="bold")
ax.set_yticks(range(len(top15))); ax.set_yticklabels([x[0] for x in top15], fontsize=8.2, fontweight="bold")
ax.set_xlim(0.75, 1.03)
ax.set_xlabel("Chr20-22 AUROC")
ax.set_title("B. Top 15 Predicted Human RBPs", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.25)

# Panel C: Performance on key APA / immune / helicase RBPs
ax = axes[2]
sel_k = [(kn, te_aucs[rbps.index(kn)]) for kn in key_names if kn in rbps and not np.isnan(te_aucs[rbps.index(kn)])]
sel_k.sort(key=lambda x: x[1])
ax.barh(range(len(sel_k)), [x[1] for x in sel_k], color="#e6550d", alpha=0.88)
for idx, (rn, rv) in enumerate(sel_k):
    ax.text(rv + 0.005, idx, f"{rv:.3f}", va="center", fontsize=8, fontweight="bold")
ax.set_yticks(range(len(sel_k))); ax.set_yticklabels([x[0] for x in sel_k], fontsize=8.2, fontweight="bold")
ax.set_xlim(0.60, 1.03)
ax.set_xlabel("Chr20-22 AUROC")
ax.set_title("C. Key APA / Immune / Helicase RBPs", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "v2_rbp100_foundation_report.png")
plt.savefig(fig_p, dpi=180)
print(f">>> 100+ RBP summary report figure saved: {fig_p}", flush=True)
