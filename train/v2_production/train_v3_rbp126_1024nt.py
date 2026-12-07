#!/usr/bin/env python3
"""
v3.0 Long-Context Backbone Upgrade: 1,024-nt (±512 nt) 126-RBP Dual-Range Foundation Encoder (A100 BF16)
================================================================================
Addresses the 256-nt context bottleneck exposed by the Nature Neuroscience 2025 TDP-43 KD benchmark:
  1. Expands input sequence context 4x from 256 nt to 1,024 nt (±512 nt);
  2. Uses hierarchical convolutional downsampling (1024 -> 512 -> 256 tokens) + 4-layer Pre-LN Transformer +
     5-zone spatial pooling (far upstream / core / far downstream / global mean / global max) to capture both
     single-nucleotide motifs and long-range regulation;
  3. Dual-range multi-task output heads:
     - head_local: predicts exact RBP binding within ±128 nt of center (direct comparison with v2.0 256-nt)
     - head_wide : predicts long-range RBP binding across ±450 nt (captures distal regulators such as TDP-43 / PTBP1)
  4. Immediately benchmarks against v2.0 on Nature Neuroscience 2025 TDP-43 KD (3,196 genes) after training!
"""
import concurrent.futures
import gzip
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr, ttest_1samp
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Automatically ensure required dependencies are installed
for mod, pkg in [("py2bit", "py2bit"), ("openpyxl", "openpyxl")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
import py2bit

ROOT = "/content/immuno_apa_design"


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x):
        return x + self.net(x)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.join(ROOT, "data_raw")
ECLIP_DIR = os.path.join(DATA_DIR, "encode_eclip_all")
PROC_DIR = os.path.join(ROOT, "data_proc_rbp126_1024nt")
OUT_DIR = os.path.join(ROOT, "runs", "v3_rbp126_1024nt")
CKPT_OUT = os.path.join(ROOT, "checkpoints", "v2_production", "rbp126_v3_1024nt_backbone.pt")
for d in [DATA_DIR, ECLIP_DIR, PROC_DIR, OUT_DIR, os.path.dirname(CKPT_OUT)]:
    os.makedirs(d, exist_ok=True)

SEQ_LEN = 1024
HALF = SEQ_LEN // 2
LOCAL_RAD = 128
WIDE_RAD = 450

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
    if ch in val_chroms: return "val"
    if ch in test_chroms: return "test"
    return None


print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)

# 0. Ensure hg38.2bit is ready
hg_dst = os.path.join(DATA_DIR, "hg38.2bit")
if not (os.path.exists(hg_dst) and os.path.getsize(hg_dst) > 500_000_000):
    print("[0] Downloading hg38.2bit ...", flush=True)
    for u in [
        "https://hgdownload.gi.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
    ]:
        r = subprocess.run(["wget", "-q", "--tries=2", "--timeout=30", "-O", hg_dst, u])
        if r.returncode == 0 and os.path.exists(hg_dst) and os.path.getsize(hg_dst) > 500_000_000:
            break
print(f"    hg38.2bit ready: {os.path.getsize(hg_dst)/1e6:.1f} MB", flush=True)

# =============================================================================
# 1. Fetch all ENCODE GRCh38 eCLIP datasets and build leakage-free 1,024-nt dual-range dataset
# =============================================================================
NPZ_TR = os.path.join(PROC_DIR, "rbp126_1024_train.npz")
if not os.path.exists(NPZ_TR):
    t0 = time.time()
    print("\n=== [1] Concurrently downloading GRCh38 eCLIP RBP peak files from ENCODE API ===", flush=True)
    q_url = (
        "https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
        "&assembly=GRCh38&status=released&assay_title=eCLIP&output_type=peaks"
        "&field=href&field=biological_replicates&field=target.label&limit=all&format=json"
    )
    req = urllib.request.Request(q_url, headers={"Accept": "application/json", "User-Agent": "immuno-apa/3.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read().decode("utf-8"))

    by_rbp = defaultdict(list)
    for fobj in res.get("@graph", []):
        tgt = fobj.get("target", {})
        lbl = tgt.get("label") if isinstance(tgt, dict) else None
        if not lbl or "href" not in fobj:
            continue
        by_rbp[lbl].append((len(fobj.get("biological_replicates", [])), fobj["href"]))

    selected = []
    for lbl in sorted(by_rbp.keys()):
        by_rbp[lbl].sort(key=lambda x: -x[0])
        selected.append((lbl, "https://www.encodeproject.org" + by_rbp[lbl][0][1]))

    def dl_one(item):
        lbl, url = item
        dst = os.path.join(ECLIP_DIR, f"{lbl}.bed.gz")
        if os.path.exists(dst) and os.path.getsize(dst) > 200:
            return lbl, dst
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "immuno-apa/3.0"})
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
    print(f"    Download complete: {len(dl_files)} RBPs ({time.time()-t0:.1f}s)", flush=True)

    print("\n=== [2] Building 1,024-nt dual-range (±128 nt local + ±450 nt wide) dataset ===", flush=True)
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
                    score = float(c[6]) if len(c) > 6 else (float(c[4]) if len(c) > 4 else 0.0)
                    pks.append((ch, int(c[1]), int(c[2]), c[5], score))
        except Exception:
            continue
        if len(pks) >= 400:
            raw_peaks[lbl] = pks

    rbps = sorted(raw_peaks.keys())
    R = len(rbps)
    rbp_to_idx = {r: i for i, r in enumerate(rbps)}

    # Group candidate centers into 256-bp bins per (chrom, strand) and record RBP hits per bin for fast ±128 / ±450 dual-range labeling
    bin_rbps = defaultdict(set)
    for r in rbps:
        ri = rbp_to_idx[r]
        pks = raw_peaks[r]
        # Phase 0 fix (PrismNet Fig. S3a): rank peaks by enrichment signal rather than random subsampling
        if len(pks) > 4500:
            pks = sorted(pks, key=lambda x: -x[4])[:4500]
        for ch, s, e, sd, _ in pks:
            mid = (s + e) // 2
            b = mid // 256
            bin_rbps[(ch, sd, b)].add(ri)

    # Collect unique windows and generate (X_1024, y_local_128, y_wide_450)
    # 256-bp bin width: center bin covers ±128 nt (local); [b-2, b-1, b, b+1, b+2] covers ~±450-512 nt (wide)
    tb = py2bit.open(hg_dst)
    chroms_len = tb.chroms()
    split_data = {sp: ([], [], []) for sp in ("train", "val", "test")}

    # Cap training set at ~115,000 windows (comparable to v2.0 while avoiding 1,024-nt memory spikes)
    all_keys = sorted(bin_rbps.keys())
    rng_g = np.random.default_rng(SEED)
    rng_g.shuffle(all_keys)
    max_per_split = {"train": 110000, "val": 12000, "test": 14000}

    for ch, sd, b in all_keys:
        sp = get_split(ch)
        if sp is None or len(split_data[sp][0]) >= max_per_split[sp]:
            continue
        center = b * 256 + 128
        s0, e0 = center - HALF, center + HALF
        if s0 < 0 or e0 > chroms_len.get(ch, 0):
            continue
        seq = tb.sequence(ch, s0, e0).upper()
        if sd == "-":
            seq = seq.translate(COMP)[::-1]
        if len(seq) != SEQ_LEN or seq.count("N") > 10:
            continue
        # Phase 0 fix (SpliceAI/Pangolin/Parnet/SpliceTransformer hygiene): keep N as code 4 -> zero vector [0,0,0,0]
        arr = BASE_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]

        y_loc = np.zeros(R, dtype=np.uint8)
        for ri in bin_rbps[(ch, sd, b)]:
            y_loc[ri] = 1
        y_wid = y_loc.copy()
        for db in (-2, -1, 1, 2):
            hit = bin_rbps.get((ch, sd, b + db))
            if hit:
                for ri in hit:
                    y_wid[ri] = 1

        split_data[sp][0].append(arr)
        split_data[sp][1].append(y_loc)
        split_data[sp][2].append(y_wid)

    tb.close()
    for sp in ("train", "val", "test"):
        X_a = np.stack(split_data[sp][0]).astype(np.uint8)
        yl_a = np.stack(split_data[sp][1]).astype(np.uint8)
        yw_a = np.stack(split_data[sp][2]).astype(np.uint8)
        np.savez_compressed(
            os.path.join(PROC_DIR, f"rbp126_1024_{sp}.npz"),
            X=X_a, y_local=yl_a, y_wide=yw_a, rbps=np.array(rbps)
        )
        print(f"  [{sp:<5}] N={len(X_a):>7,} | RBPs={R} | Local mean={yl_a.sum(1).mean():.2f} | Wide mean={yw_a.sum(1).mean():.2f}", flush=True)
    print(f"1,024-nt dataset built ({time.time()-t1:.1f}s)", flush=True)


# =============================================================================
# 2. Define v3.0 1,024-nt hierarchical dual-range 126-RBP foundation encoder
# =============================================================================
class RBPFoundationEncoder1024(nn.Module):
    def __init__(self, n_rbps: int, d_model: int = 256, seq_len: int = 1024):
        super().__init__()
        self.seq_len = seq_len
        # Base-resolution stem (1024 -> 1024)
        self.stem = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=9, padding=4),
            nn.GELU(),
            DilatedResBlock(128, kernel_size=7, dilation=1, dropout=0.08),
        )
        # Hierarchical 4x downsampling (1024 -> 512 -> 256 tokens, each token = 4 nt)
        self.down1 = nn.Sequential(
            nn.Conv1d(128, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            DilatedResBlock(d_model, kernel_size=7, dilation=1, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=2, dropout=0.10),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            DilatedResBlock(d_model, kernel_size=7, dilation=4, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=8, dropout=0.10),
            DilatedResBlock(d_model, kernel_size=7, dilation=16, dropout=0.10),
        )
        n_tok = seq_len // 4  # 256 tokens
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, n_tok) * 0.02)
        self.pre_tf_norm = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=4)
        # 5-zone spatial pooling: up_far, core, down_far, global_mean, global_max -> d_model * 5
        self.norm = nn.LayerNorm(d_model * 5)
        self.head_local = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )
        self.head_wide = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )

    def encode_features(self, x_oh: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_oh.transpose(1, 2))
        h = self.down1(h)
        h = self.down2(h) + self.pos_emb
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))  # (B, 256, d)
        T = h.size(1)  # 256 tokens covering [-512, +512]
        # up_far: [0:96] (-512..-128), core: [96:160] (-128..+128), dn_far: [160:256] (+128..+512)
        up_far = h[:, :96, :].mean(dim=1)
        core = h[:, 96:160, :].mean(dim=1)
        dn_far = h[:, 160:, :].mean(dim=1)
        g_mean = h.mean(dim=1)
        g_max = h.max(dim=1).values
        return self.norm(torch.cat([up_far, core, dn_far, g_mean, g_max], dim=-1))

    def forward(self, x_oh: torch.Tensor):
        feat = self.encode_features(x_oh)
        return self.head_local(feat), self.head_wide(feat)


class RBP1024Dataset(Dataset):
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.X = d["X"]
        self.yl = d["y_local"]
        self.yw = d["y_wide"]
        self.rbps = [str(r) for r in d["rbps"]]

    def __len__(self): return len(self.X)

    def __getitem__(self, i):
        # Encode A/C/G/T as one-hot and N (code 4) strictly as zero vector [0, 0, 0, 0]
        x = F.one_hot(torch.from_numpy(self.X[i].astype(np.int64)).clamp(0, 4), 5)[:, :4].float()
        return x, torch.from_numpy(self.yl[i].astype(np.float32)), torch.from_numpy(self.yw[i].astype(np.float32))


ds_tr = RBP1024Dataset(os.path.join(PROC_DIR, "rbp126_1024_train.npz"))
ds_va = RBP1024Dataset(os.path.join(PROC_DIR, "rbp126_1024_val.npz"))
ds_te = RBP1024Dataset(os.path.join(PROC_DIR, "rbp126_1024_test.npz"))
rbps = ds_tr.rbps
R = len(rbps)

n_w = min(2, os.cpu_count() or 2)
tr_l = DataLoader(ds_tr, batch_size=256, shuffle=True, num_workers=n_w, pin_memory=True)
va_l = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=n_w, pin_memory=True)
te_l = DataLoader(ds_te, batch_size=256, shuffle=False, num_workers=n_w, pin_memory=True)

pw_loc = torch.tensor(np.clip((1.0 - ds_tr.yl.mean(0)) / np.maximum(ds_tr.yl.mean(0), 1e-4), 1.0, 15.0), dtype=torch.float32, device=DEVICE)
pw_wid = torch.tensor(np.clip((1.0 - ds_tr.yw.mean(0)) / np.maximum(ds_tr.yw.mean(0), 1e-4), 1.0, 12.0), dtype=torch.float32, device=DEVICE)
bce_loc = nn.BCEWithLogitsLoss(pos_weight=pw_loc)
bce_wid = nn.BCEWithLogitsLoss(pos_weight=pw_wid)

model = RBPFoundationEncoder1024(n_rbps=R, d_model=256, seq_len=SEQ_LEN).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"\n=== [3] Training v3.0 1,024-nt {R}-RBP dual-range foundation encoder on A100 ({n_params:.1f}M params, BF16, Train={len(ds_tr):,}) ===", flush=True)

EPOCHS = 6
opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, epochs=EPOCHS, steps_per_epoch=len(tr_l), pct_start=0.15)
major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
AMP_DTYPE = torch.bfloat16 if major_cc >= 8 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
print(f"    Auto-selected mixed precision: {AMP_DTYPE} (SM={major_cc}.x, workers={n_w})", flush=True)


@torch.no_grad()
def eval_dual(loader):
    model.eval()
    pl, tl, pw_p, tw = [], [], [], []
    for x, yl, yw in loader:
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            ll, lw = model(x.to(DEVICE, non_blocking=True))
        pl.append(torch.sigmoid(ll.float()).cpu().numpy()); tl.append(yl.numpy())
        pw_p.append(torch.sigmoid(lw.float()).cpu().numpy()); tw.append(yw.numpy())
    pl, tl = np.concatenate(pl), np.concatenate(tl)
    pw_p, tw = np.concatenate(pw_p), np.concatenate(tw)
    aucs_l, aucs_w = [], []
    for j in range(R):
        aucs_l.append(float(roc_auc_score(tl[:, j], pl[:, j])) if tl[:, j].sum() >= 10 else np.nan)
        aucs_w.append(float(roc_auc_score(tw[:, j], pw_p[:, j])) if tw[:, j].sum() >= 10 else np.nan)
    return float(np.nanmean(aucs_l)), float(np.nanmean(aucs_w)), np.array(aucs_l), np.array(aucs_w)


t_tr = time.time()
best_score, best_st = -1.0, None
hist = []
for ep in range(1, EPOCHS + 1):
    model.train()
    tot_loss = 0.0
    for x, yl, yw in tr_l:
        x = x.to(DEVICE, non_blocking=True)
        yl = yl.to(DEVICE, non_blocking=True)
        yw = yw.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            ll, lw = model(x)
        loss = 0.5 * bce_loc(ll.float(), yl) + 0.5 * bce_wid(lw.float(), yw)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        tot_loss += float(loss.item())
    va_loc, va_wid, _, _ = eval_dual(va_l)
    sc = 0.5 * (va_loc + va_wid)
    hist.append((ep, va_loc, va_wid))
    print(f"  Epoch {ep:2d}/{EPOCHS} | loss={tot_loss/len(tr_l):.4f} | Val Local(±128) AUROC={va_loc:.4f} | Val Wide(±450) AUROC={va_wid:.4f} ({time.time()-t_tr:.1f}s)", flush=True)
    if sc > best_score:
        best_score = sc
        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save({"model": best_st, "rbps": rbps, "seq_len": SEQ_LEN, "d_model": 256,
                    "val_local_auroc": va_loc, "val_wide_auroc": va_wid}, CKPT_OUT)

model.load_state_dict(best_st)
te_loc, te_wid, aucs_l, aucs_w = eval_dual(te_l)
n_ge90_l = int(np.sum(np.nan_to_num(aucs_l, nan=0.0) >= 0.90))
n_ge90_w = int(np.sum(np.nan_to_num(aucs_w, nan=0.0) >= 0.90))
n_eval = int(np.sum(~np.isnan(aucs_l)))

print(f"\n================ v3.0 1,024-nt Held-Out Test (chr20-22) Results ================", flush=True)
print(f"  Local (±128 nt) Mean AUROC = {te_loc:.4f} | >=0.90: {n_ge90_l}/{n_eval} RBPs", flush=True)
print(f"  Wide  (±450 nt) Mean AUROC = {te_wid:.4f} | >=0.90: {n_ge90_w}/{n_eval} RBPs", flush=True)
if "TARDBP" in rbps:
    ti = rbps.index("TARDBP")
    print(f"  TARDBP (TDP-43) chr20-22 AUROC: Local={aucs_l[ti]:.4f} | Wide={aucs_w[ti]:.4f}", flush=True)

torch.save({
    "model": best_st, "rbps": rbps, "seq_len": SEQ_LEN, "d_model": 256,
    "test_local_auroc": te_loc, "test_wide_auroc": te_wid,
    "per_rbp_local_auroc": aucs_l, "per_rbp_wide_auroc": aucs_w,
}, CKPT_OUT)
print(f">>> v3.0 checkpoint saved: {CKPT_OUT} ({os.path.getsize(CKPT_OUT)/1e6:.1f} MB)", flush=True)

# Plot v3.0 training curve and chr20-22 comparison report
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
ax = axes[0]
eps = [h[0] for h in hist]
ax.plot(eps, [h[1] for h in hist], "o-", color="#1f77b4", lw=2, label=f"Local ±128nt (Test={te_loc:.4f})")
ax.plot(eps, [h[2] for h in hist], "s-", color="#d62728", lw=2, label=f"Wide ±450nt (Test={te_wid:.4f})")
ax.axhline(0.8672, color="gray", ls="--", lw=1.2, label="v2.0 256-nt Baseline (Test=0.8672)")
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Mean AUROC (126 RBPs)")
ax.set_title("A. v3.0 1,024-nt Dual-Range Convergence", fontweight="bold")
ax.legend(fontsize=8.5); ax.grid(alpha=0.25)

ax = axes[1]
valid_idx = np.where(~np.isnan(aucs_w))[0]
order = valid_idx[np.argsort(aucs_w[valid_idx])[::-1][:15]]
yp = np.arange(len(order))
ax.barh(yp - 0.18, aucs_l[order], height=0.35, color="#1f77b4", alpha=0.85, label="Local (±128 nt)")
ax.barh(yp + 0.18, aucs_w[order], height=0.35, color="#d62728", alpha=0.85, label="Wide (±450 nt)")
ax.set_yticks(yp); ax.set_yticklabels([rbps[i] for i in order], fontsize=8.5, fontweight="bold")
ax.invert_yaxis(); ax.set_xlim(0.75, 1.01)
ax.set_xlabel("Held-Out chr20-22 AUROC")
ax.set_title(f"B. Top-15 RBPs on chr20-22 (Wide >=0.90: {n_ge90_w}/{n_eval})", fontweight="bold")
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(axis="x", alpha=0.25)

plt.suptitle(f"ImmunoASO-Design v3.0: 1,024-nt 126-RBP Dual-Range Foundation Encoder ({n_params:.1f}M Params, A100 BF16)",
             fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout()
rep_png = os.path.join(OUT_DIR, "v3_rbp126_1024nt_report.png")
plt.savefig(rep_png, bbox_inches="tight")

# =============================================================================
# 4. Immediately compare 256-nt vs 1,024-nt on Nature Neuroscience 2025 TDP-43 KD (3,196 genes)
# =============================================================================
tdp_xlsx = os.path.join(ROOT, "data", "public_benchmarks", "tdp43_2025_natneuro_apa.xlsx")
os.makedirs(os.path.dirname(tdp_xlsx), exist_ok=True)
if not os.path.exists(tdp_xlsx):
    try:
        req = urllib.request.Request(
            "https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-025-02049-3/MediaObjects/41593_2025_2049_MOESM3_ESM.xlsx",
            headers={"User-Agent": "immuno-apa/3.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as r, open(tdp_xlsx, "wb") as f:
            f.write(r.read())
    except Exception as e:
        print(f"    Failed to download TDP-43 supplementary table: {e}", flush=True)
if os.path.exists(tdp_xlsx) and "TARDBP" in rbps:
    print("\n=== [4] Nature Neuroscience 2025 TDP-43 KD zero-shot blind benchmark: v3.0 (1,024-nt) validation ===", flush=True)
    df_s4 = pd.read_excel(tdp_xlsx, sheet_name="S4")
    tb = py2bit.open(hg_dst)
    clens = tb.chroms()
    tardbp_idx = rbps.index("TARDBP")

    def ext_1024(pas_id):
        parts = str(pas_id).strip().split(":")
        if len(parts) != 3: return None
        ch, pos, sd = parts[0], int(parts[1]), parts[2]
        if not ch.startswith("chr"): ch = "chr" + ch
        s0, e0 = pos - HALF, pos + HALF
        if s0 < 0 or e0 > clens.get(ch, 0): return None
        s = tb.sequence(ch, s0, e0).upper()
        if sd == "-": s = s.translate(COMP)[::-1]
        if len(s) != SEQ_LEN or s.count("N") > 15: return None
        # Keep N as code 4 -> zero vector [0, 0, 0, 0]
        arr = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        return arr

    arr_up, arr_dn, dirs, deltas = [], [], [], []
    for _, row in df_s4.iterrows():
        au = ext_1024(row["PAS_ID_up"])
        ad = ext_1024(row["PAS_ID_down"])
        if au is not None and ad is not None:
            arr_up.append(au); arr_dn.append(ad)
            dirs.append(str(row["APA_direction"]).strip().lower())
            deltas.append(float(row["Delta_distal_PAS_usage"]))
    tb.close()

    @torch.no_grad()
    def pred_1024(arr_list, bs=256):
        pl_o, pw_o = [], []
        for i in range(0, len(arr_list), bs):
            x = F.one_hot(torch.from_numpy(np.stack(arr_list[i:i + bs]).astype(np.int64)).clamp(0, 4), 5)[:, :, :4].float().to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                ll, lw = model(x)
            pl_o.append(torch.sigmoid(ll.float()).cpu().numpy())
            pw_o.append(torch.sigmoid(lw.float()).cpu().numpy())
        return np.concatenate(pl_o), np.concatenate(pw_o)

    pl_u, pw_u = pred_1024(arr_up)
    pl_d, pw_d = pred_1024(arr_dn)

    # Run blind 126-RBP attribution and direction prediction using the Wide (±450 nt) head
    diff_w = pw_u - pw_d
    t_w = np.array([float(ttest_1samp(diff_w[:, j], 0.0)[0]) for j in range(R)])
    ord_w = np.argsort(np.abs(t_w))[::-1]
    rk_w = int(np.where(ord_w == tardbp_idx)[0][0]) + 1

    is_long = np.array([1 if d == "longer" else 0 for d in dirs], dtype=np.int32)
    t_dp_w = np.where(is_long == 1, pw_u[:, tardbp_idx] - pw_d[:, tardbp_idx], pw_d[:, tardbp_idx] - pw_u[:, tardbp_idx])
    auc_dir_w = roc_auc_score(is_long, t_dp_w)
    hi = np.abs(np.array(deltas)) >= 0.25
    auc_dir_w_hi = roc_auc_score(is_long[hi], t_dp_w[hi]) if hi.sum() > 20 else auc_dir_w
    rho_w, p_w = spearmanr(t_dp_w, deltas)

    print(f"  [v3.0 1,024-nt Wide Head] TARDBP blind rank: #{rk_w}/{R} (t = {t_w[tardbp_idx]:+.2f}) vs v2.0 256-nt (#120/126, t=-0.44)", flush=True)
    print(f"  [v3.0 1,024-nt Wide Head] Direction AUROC = {auc_dir_w:.4f} (|Δ|>=0.25: {auc_dir_w_hi:.4f}) | Spearman ρ = {rho_w:+.4f} (p={p_w:.2e})", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=180)
    ax = axes[0]
    top12 = ord_w[:12]
    yp = np.arange(len(top12))
    cols = ["#d62728" if j == tardbp_idx else "#4c72b0" for j in top12]
    ax.barh(yp, t_w[top12], color=cols, edgecolor="black", lw=0.6)
    ax.set_yticks(yp); ax.set_yticklabels([f"{rbps[j]} (*)" if j == tardbp_idx else rbps[j] for j in top12], fontsize=9, fontweight="bold")
    ax.invert_yaxis(); ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("Wide (±450 nt) Differential Binding t-stat (PAS_up - PAS_down)")
    ax.set_title(f"A. v3.0 1,024-nt Blind 126-RBP Attribution\n(TARDBP Rank #{rk_w}/{R}, t={t_w[tardbp_idx]:+.2f})", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    bp = ax.boxplot(
        [t_dp_w[is_long == 0], t_dp_w[is_long == 1]],
        labels=[f"3'UTR Shorter\n(n={(is_long==0).sum()})", f"3'UTR Longer\n(n={(is_long==1).sum()})"],
        patch_artist=True, widths=0.5, showfliers=False
    )
    bp["boxes"][0].set_facecolor("#ff9896"); bp["boxes"][1].set_facecolor("#98df8a")
    ax.axhline(0, color="gray", ls="--", lw=1.0)
    ax.set_ylabel("v3.0 Wide ΔP(TARDBP): Distal - Proximal (±450 nt)")
    ax.set_title(f"B. v3.0 1,024-nt TDP-43 KD Direction\nAUROC = {auc_dir_w:.3f} (|Δ|>=0.25: {auc_dir_w_hi:.3f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("Context Upgrade Impact (256 nt -> 1,024 nt) on 2025 Nature Neuroscience TDP-43 Nuclear Loss", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    tdp_png = os.path.join(OUT_DIR, "benchmark_2025_tdp43_v3_1024nt.png")
    plt.savefig(tdp_png, bbox_inches="tight")
    print(f">>> 1,024-nt TDP-43 comparison figure saved: {tdp_png}", flush=True)
