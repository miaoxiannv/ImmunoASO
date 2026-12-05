#!/usr/bin/env python3
"""
v2.0 Complete Mechanistic Backbone: 126-RBP Foundation Encoder + Sequence/RNAplfold Structure + Gene-Level Competition Transformer
================================================================================
Replaces the legacy 8-RBP branch with the trained 6.7M-parameter 126-RBP foundation encoder (43/124 RBPs AUROC >= 0.90):
  1. Extracts 126-RBP foundation representations (768-dim multi-scale features + 126-dim RBP binding probabilities = 894 dims)
     for all human sites (90,132 sites) and mouse zero-shot sites (14,474 sites) in one A100 BF16 pass;
  2. Trains the v2.0 dual-branch gene-level competition model (Seq+Struct CNN encoder + 126-RBP gated fusion + cross-site competition Transformer);
  3. Compares v1.0 (8-RBP) vs v2.0 (126-RBP) on both [Human held-out test chr20-22] and [Mouse cross-species zero-shot mm10 chr1-3]!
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
from models.apa_oracle import DilatedResBlock

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/content/immuno_apa_design/data_raw"
PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
MM_NPZ = "/content/immuno_apa_design/data_mouse_zeroshot/mouse_chr1_3_zeroshot.npz"
RBP126_CKPT = "/content/immuno_apa_design/runs/v2_rbp100_foundation/rbp100_foundation_backbone.pt"
OUT_DIR = "/content/immuno_apa_design/runs/v2_rbp126_gene_apa"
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
# 1. Load frozen 126-RBP foundation encoder and extract full human/mouse 126-RBP representations (894 dims/site)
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
            nn.Linear(d_model * 3, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )

    @torch.no_grad()
    def extract_embedding(self, x_oh):
        h = self.conv_tower(self.stem(x_oh.transpose(1, 2)) + self.pos_emb)
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))
        L = h.size(1)
        center = h[:, L // 2 - 32: L // 2 + 32, :].mean(dim=1)
        feat = self.norm(torch.cat([center, h.mean(dim=1), h.max(dim=1).values], dim=-1))  # (B, 768)
        probs = torch.sigmoid(self.head(feat))                                              # (B, 126)
        return torch.cat([feat, probs], dim=-1)                                             # (B, 894)


ckpt_r = torch.load(RBP126_CKPT, map_location=DEVICE, weights_only=False)
n_rbps = len(ckpt_r["rbps"])
rbp_enc = RBPFoundationEncoder(n_rbps=n_rbps, d_model=256, seq_len=256).to(DEVICE)
rbp_enc.load_state_dict(ckpt_r["model"])
rbp_enc.eval()


@torch.no_grad()
def precompute_rbp_emb(X_uint8: np.ndarray, tag: str) -> np.ndarray:
    t0 = time.time()
    outs = []
    for st in range(0, len(X_uint8), 512):
        xb = F.one_hot(torch.from_numpy(X_uint8[st:st + 512].astype(np.int64)), 4).float().to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = rbp_enc.extract_embedding(xb)
        outs.append(emb.float().cpu().numpy().astype(np.float16))
    arr = np.concatenate(outs, axis=0)
    print(f"  [126-RBP feature extraction] {tag:<12}: {arr.shape} ({time.time()-t0:.1f}s)", flush=True)
    return arr


print(f"\n=== [1] Extracting full human & mouse 126-RBP foundation representations (n_rbps={n_rbps}) ===", flush=True)
hu_data = {}
for sp in ("train", "val", "test"):
    d = np.load(os.path.join(PROC_DIR, f"pau_relative_{sp}.npz"))
    S = np.load(os.path.join(PROC_DIR, f"pau_struct_{sp}.npy"))
    R_emb = precompute_rbp_emb(d["X"], f"Human-{sp}")
    hu_data[sp] = {"X": d["X"], "S": S, "R": R_emb, "pau": d["pau"]}

d_mm = np.load(MM_NPZ)
mm_R = precompute_rbp_emb(d_mm["X"], "Mouse-mm10")

# Free rbp_enc GPU memory
del rbp_enc
torch.cuda.empty_cache()

# Rebuild human intra-gene multi-PAS competition groups (identical to Step 3B)
bed_gz = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz")
tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
csizes = tb.chroms()
ss = defaultdict(list)
with gzip.open(bed_gz, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"): continue
        c = line.strip().split("\t")
        if len(c) < 10 or c[9] != "TE": continue
        ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
        if get_split(ch) is None: continue
        rep = int(c[3].split(":")[1])
        tpm = float(c[4])
        if tpm > 0: ss[(ch, c[5])].append((rep, tpm))

locus_groups = {"train": [], "val": [], "test": []}
cursor = {"train": 0, "val": 0, "test": 0}
for (ch, st_dir), items in ss.items():
    items.sort(key=lambda x: x[0])
    loci, cur = [], [items[0]]
    for rep, tpm in items[1:]:
        if rep - cur[-1][0] <= 5000: cur.append((rep, tpm))
        else: loci.append(cur); cur = [(rep, tpm)]
    loci.append(cur)
    sp = get_split(ch)
    for loc in loci:
        if len(loc) < 2 or sum(x[1] for x in loc) < 5.0: continue
        loc.sort(key=lambda x: x[0], reverse=(st_dir == "-"))
        tot = sum(x[1] for x in loc)
        v_i, v_c, v_p = [], [], []
        for rep, tpm in loc:
            if rep - HALF < 0 or rep + HALF > csizes.get(ch, 0): continue
            s = tb.sequence(ch, rep - HALF, rep + HALF).upper()
            if len(s) != SEQ_LEN or "N" in s: continue
            v_i.append(cursor[sp]); v_c.append(rep); v_p.append(tpm / tot)
            cursor[sp] += 1
        if len(v_i) >= 2:
            c0 = v_c[0]
            locus_groups[sp].append((v_i, [abs(c - c0) for c in v_c], v_p))
tb.close()


class V2GeneDataset(Dataset):
    def __init__(self, sp: str, groups):
        self.X = hu_data[sp]["X"]
        self.S = hu_data[sp]["S"]
        self.R = hu_data[sp]["R"]
        self.groups = groups

    def __len__(self): return len(self.groups)

    def __getitem__(self, i):
        idxs, rc, paus = self.groups[i]
        if len(idxs) > 24:
            tk = sorted(np.argsort(paus)[-24:])
            idxs = [idxs[k] for k in tk]; rc = [rc[k] for k in tk]; paus = [paus[k] for k in tk]
        M = len(idxs)
        p_arr = np.array(paus, dtype=np.float32)
        p_arr = p_arr / np.maximum(p_arr.sum(), 1e-8)
        x_oh = F.one_hot(torch.from_numpy(self.X[idxs].astype(np.int64)), 4).float()
        x_st = torch.from_numpy(self.S[idxs].astype(np.float32))
        x_r = torch.from_numpy(self.R[idxs].astype(np.float32))
        span = max(rc[-1] - rc[0], 1)
        geom = np.zeros((M, 6), dtype=np.float32)
        for k in range(M):
            dp = (rc[k] - rc[k - 1]) if k > 0 else 0
            dn = (rc[k + 1] - rc[k]) if k < M - 1 else 0
            geom[k] = [(rc[k] - rc[0]) / span, float(k == 0), float(k == M - 1),
                       math.log1p(dp) / 10.0, math.log1p(dn) / 10.0, math.log(M) / 3.0]
        return x_oh, x_st, x_r, torch.from_numpy(geom), torch.from_numpy(p_arr)


def collate_v2(batch):
    xs, ss_, rs, gs, ys, ls = [], [], [], [], [], []
    for x, s, r, g, y in batch:
        xs.append(x); ss_.append(s); rs.append(r); gs.append(g); ys.append(y); ls.append(len(y))
    return torch.cat(xs, 0), torch.cat(ss_, 0), torch.cat(rs, 0), torch.cat(gs, 0), torch.cat(ys, 0), ls


# =============================================================================
# 2. v2.0 Gene-level competition model: Seq+Struct ResNet + 126-RBP gated fusion + Pre-LN cross-site competition Transformer
# =============================================================================
class V2RBP126GeneAPA(nn.Module):
    def __init__(self, rbp_emb_dim: int = 894, d_site: int = 160, d_comp: int = 192):
        super().__init__()
        self.stem = nn.Conv1d(6, d_site, kernel_size=9, padding=4)
        self.pos_emb = nn.Parameter(torch.randn(1, d_site, SEQ_LEN) * 0.02)
        self.conv = nn.Sequential(
            DilatedResBlock(d_site, 7, 1, 0.12),
            DilatedResBlock(d_site, 7, 2, 0.12),
            DilatedResBlock(d_site, 7, 4, 0.12),
            DilatedResBlock(d_site, 7, 8, 0.12),
            DilatedResBlock(d_site, 7, 16, 0.12),
        )
        # 126-RBP expert branch projection and gated fusion
        self.rbp_proj = nn.Sequential(
            nn.LayerNorm(rbp_emb_dim),
            nn.Linear(rbp_emb_dim, 256), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.GELU(),
        )
        site_total = d_site * 3 + 128 + 6
        self.token_proj = nn.Sequential(
            nn.LayerNorm(site_total),
            nn.Linear(site_total, d_comp), nn.GELU(), nn.Dropout(0.15),
        )
        self.intrinsic_head = nn.Linear(d_comp, 1)
        enc = nn.TransformerEncoderLayer(
            d_model=d_comp, nhead=6, dim_feedforward=d_comp * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.comp_tf = nn.TransformerEncoder(enc, num_layers=3)
        self.comp_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    def forward(self, x_oh, x_st, x_r, geom, lens):
        h = self.conv(self.stem(torch.cat([x_oh, x_st], dim=-1).transpose(1, 2)) + self.pos_emb)  # (N, C, L)
        L = h.size(2)
        core = h[:, :, L//2 - 24: L//2 + 24].mean(dim=2)
        flank = h[:, :, L//2 - 64: L//2 + 64].mean(dim=2)
        gmax = h.max(dim=2).values
        r_f = self.rbp_proj(x_r)
        tokens = self.token_proj(torch.cat([core, flank, gmax, r_f, geom], dim=-1))
        raw_s = self.intrinsic_head(tokens).squeeze(-1)

        B, M_max, D = len(lens), max(lens), tokens.size(-1)
        pad_t = tokens.new_zeros((B, M_max, D))
        pad_r = raw_s.new_zeros((B, M_max))
        mask = torch.ones((B, M_max), dtype=torch.bool, device=tokens.device)
        cur = 0
        for b, m in enumerate(lens):
            pad_t[b, :m] = tokens[cur:cur + m]
            pad_r[b, :m] = raw_s[cur:cur + m]
            mask[b, :m] = False
            cur += m
        hc = self.comp_tf(pad_t, src_key_padding_mask=mask)
        logits = (self.comp_head(hc).squeeze(-1) + pad_r).masked_fill(mask, -1e4)
        logp = F.log_softmax(logits, dim=-1)
        return torch.cat([logp[b, :m] for b, m in enumerate(lens)], dim=0)


ds_tr = V2GeneDataset("train", locus_groups["train"])
ds_va = V2GeneDataset("val",   locus_groups["val"])
ds_te = V2GeneDataset("test",  locus_groups["test"])
tr_l = DataLoader(ds_tr, batch_size=32, shuffle=True,  num_workers=4, pin_memory=True, collate_fn=collate_v2)
va_l = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_v2)
te_l = DataLoader(ds_te, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_v2)

model = V2RBP126GeneAPA(rbp_emb_dim=hu_data["train"]["R"].shape[1]).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-4)
EPOCHS = 16
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, epochs=EPOCHS, steps_per_epoch=len(tr_l), pct_start=0.15)


@torch.no_grad()
def eval_human(loader):
    model.eval()
    ps, ts, hits, tot_g = [], [], 0, 0
    for x, s, r, g, y, lens in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logp = model(x.to(DEVICE), s.to(DEVICE), r.to(DEVICE), g.to(DEVICE), lens)
        p_np = torch.exp(logp.float()).cpu().numpy()
        y_np = y.numpy()
        ps.append(p_np); ts.append(y_np)
        cur = 0
        for m in lens:
            if np.argmax(p_np[cur:cur + m]) == np.argmax(y_np[cur:cur + m]): hits += 1
            tot_g += 1; cur += m
    ps, ts = np.concatenate(ps), np.concatenate(ts)
    return float(np.corrcoef(ps, ts)[0, 1]), float(spearmanr(ps, ts).statistic), hits / tot_g


@torch.no_grad()
def eval_mouse_zeroshot():
    model.eval()
    X, S, G, Y, lens = d_mm["X"], d_mm["S"], d_mm["geom"], d_mm["pau"], d_mm["lens"]
    ps, hits, cur = [], 0, 0
    for st in range(0, len(lens), 64):
        bl = lens[st:st + 64].tolist()
        ns = sum(bl)
        xb = F.one_hot(torch.from_numpy(X[cur:cur + ns].astype(np.int64)), 4).float().to(DEVICE)
        sb = torch.from_numpy(S[cur:cur + ns].astype(np.float32)).to(DEVICE)
        rb = torch.from_numpy(mm_R[cur:cur + ns].astype(np.float32)).to(DEVICE)
        gb = torch.from_numpy(G[cur:cur + ns]).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logp = model(xb, sb, rb, gb, bl)
        p_np = torch.exp(logp.float()).cpu().numpy()
        ps.append(p_np)
        c2 = 0
        for m in bl:
            if np.argmax(p_np[c2:c2 + m]) == np.argmax(Y[cur + c2:cur + c2 + m]): hits += 1
            c2 += m
        cur += ns
    ps = np.concatenate(ps)
    return float(np.corrcoef(ps, Y)[0, 1]), float(spearmanr(ps, Y).statistic), hits / len(lens)


print("\n=== [2] Training v2.0 126-RBP gene-level competition APA model on A100 (BF16) ===", flush=True)
t_tr = time.time()
best_r, best_st = -1.0, None
for ep in range(1, EPOCHS + 1):
    model.train()
    for x, s, r, g, y, lens in tr_l:
        x, s, r, g, y = x.to(DEVICE), s.to(DEVICE), r.to(DEVICE), g.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logp = model(x, s, r, g, lens)
        loss = -(y * logp.float()).sum() / len(lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    vr, vrho, vacc = eval_human(va_l)
    if vr > best_r:
        best_r = vr
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if ep in (1, 5, 10, EPOCHS):
        print(f"  [v2.0] Epoch {ep:2d}/{EPOCHS} | Val Pearson r = {vr:.4f} | ρ = {vrho:.4f} | Top-1 = {vacc:.1%}", flush=True)

model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
hu_r, hu_rho, hu_acc = eval_human(te_l)
mm_r, mm_rho, mm_acc = eval_mouse_zeroshot()
torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_v2_rbp126_gene_apa.pt"))

print(f"\n>>> [v2.0 126-RBP gene-level competition model complete ({time.time()-t_tr:.1f}s)]:", flush=True)
print(f"    Human chr20-22 (660 genes):   r = {hu_r:.4f} (v1.0=0.8553) | ρ = {hu_rho:.4f} (v1.0=0.6484) | Top-1 = {hu_acc:.1%}", flush=True)
print(f"    Mouse Zero-Shot (2,044 genes): r = {mm_r:.4f} (v1.0=0.8345) | ρ = {mm_rho:.4f} (v1.0=0.6749) | Top-1 = {mm_acc:.1%} (v1.0=72.1%)", flush=True)

# Plot comparison of APARENT2 vs v1.0 (8-RBP) vs v2.0 (126-RBP)
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

ax = axes[0]
x = np.arange(2); w = 0.25
b1 = ax.bar(x - w, [0.4705, 0.4824], w, color="#969696", label="Official APARENT2")
b2 = ax.bar(x,     [0.8553, 0.8345], w, color="#fdae6b", label="Ours v1.0 (8-RBP)")
b3 = ax.bar(x + w, [hu_r,   mm_r],   w, color="#d95f02", label="Ours v2.0 (126-RBP Foundation)")
for bar in list(b1) + list(b2) + list(b3):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(["Human Held-out\n(chr20-22, 660 genes)", "Mouse Zero-Shot\n(mm10 chr1-3, 2,044 genes)"], fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Intra-Gene PAU Pearson r")
ax.set_title("A. Scaling 8-RBP -> 126-RBP Foundation (Pearson r)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=0.3)

ax = axes[1]
x2 = np.arange(3)
b4 = ax.bar(x2 - w, [0.3798, 0.4013, 0.398], w, color="#969696", label="Official APARENT2")
b5 = ax.bar(x2,     [0.6484, 0.6749, 0.721], w, color="#9ecae1", label="Ours v1.0 (8-RBP)")
b6 = ax.bar(x2 + w, [hu_rho, mm_rho, mm_acc], w, color="#2b8cbe", label="Ours v2.0 (126-RBP)")
for bar in list(b4) + list(b5) + list(b6):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(x2); ax.set_xticklabels(["Human\nSpearman ρ", "Mouse Zero-Shot\nSpearman ρ", "Mouse Top-1\nDominant PAS"], fontsize=8.8)
ax.set_ylim(0, 1.0); ax.set_ylabel("Score")
ax.set_title("B. Rank Correlation & Dominant PAS Accuracy", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "v2_rbp126_apa_report.png")
plt.savefig(fig_p, dpi=180)
print(f">>> v2.0 upgrade comparison figure saved: {fig_p}", flush=True)
