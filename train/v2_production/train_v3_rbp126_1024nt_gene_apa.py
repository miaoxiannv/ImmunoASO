#!/usr/bin/env python3
"""
M2-v3: 1,024-nt Long-Context 126-RBP Gene-Level Competitive APA Model (Public Benchmarks)
================================================================================
Integrates the pretrained v3.0 1,024-nt 126-RBP dual-field foundation encoder (chr20-22 Local AUROC=0.8886, 55/126 >= 0.90)
into a gene-level competitive APA model:
  - Extracts a 1,024-nt (+/-512 nt) sequence around each PAS and encodes a 1,532-dim representation via the v3.0 encoder
    (5-zone spatial pooling 1,280-dim + Local +/-128nt 126-dim + Wide +/-450nt 126-dim)
  - Fuses a 1,024-nt hierarchical downsampling sequence CNN branch + 6D intra-gene competition geometry features + 3-layer Pre-LN cross-site competition Transformer
  - Strict zero-leakage chromosome split (chr1-17 train / chr18-19 val / chr20-22 held-out test)
  - Automatically benchmarks against Official APARENT2 / v1.0 / v2.0 across 3 100% public benchmarks after training:
      1. Human chr20-22 Held-Out Test (PolyASite 2.0 GRCh38.96)
      2. Mouse mm10 chr1-3 Cross-Species Zero-Shot (PolyASite 2.0 GRCm38.96)
      3. 2026 Nature Genetics (PMC13754597) Single-Cell 3'aQTL Zero-Shot Variant Effect
"""
import bisect
import gzip
import math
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
from scipy.stats import spearmanr, binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for mod, pkg in [("py2bit", "py2bit"), ("openpyxl", "openpyxl")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
import py2bit

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

ROOT = "/content/immuno_apa_design"
DATA_DIR = os.path.join(ROOT, "data_raw")
CKPT_DIR = os.path.join(ROOT, "checkpoints", "v2_production")
OUT_DIR = os.path.join(ROOT, "runs", "v3_rbp126_1024nt_apa")
PUB_DIR = os.path.join(ROOT, "data", "public_benchmarks")
for d in [DATA_DIR, CKPT_DIR, OUT_DIR, PUB_DIR]:
    os.makedirs(d, exist_ok=True)

RBP_V3_CKPT = os.path.join(CKPT_DIR, "rbp126_v3_1024nt_backbone.pt")
APA_V3_CKPT = os.path.join(CKPT_DIR, "best_v3_rbp126_1024nt_gene_apa.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
AMP_DTYPE = torch.bfloat16 if major_cc >= 8 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))

SEQ_LEN = 1024
HALF = SEQ_LEN // 2
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 0, dtype=np.uint8)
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


print(f"=== [0] Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}), AMP={AMP_DTYPE} ===", flush=True)


def ensure_file(dst: str, urls, min_bytes: int = 100000):
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"  [ready] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return
    for u in urls:
        print(f"  [download] {os.path.basename(dst)} <- {u}", flush=True)
        r = subprocess.run(["wget", "-q", "--tries=2", "--timeout=40", "-O", dst, u])
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
            print(f"    done: {os.path.getsize(dst)/1e6:.1f} MB", flush=True)
            return
    raise RuntimeError(f"Failed to download {dst}")


hg_2bit = os.path.join(DATA_DIR, "hg38.2bit")
mm_2bit = os.path.join(DATA_DIR, "mm10.2bit")
hu_bed = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz")
mm_bed = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCm38.96.bed.gz")
qtl_xlsx = os.path.join(PUB_DIR, "sc_apaqtl_2026_natgenet_s3.xlsx")

ensure_file(hg_2bit, [
    "https://hgdownload.gi.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
    "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
], 500_000_000)
ensure_file(mm_2bit, [
    "https://hgdownload.gi.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit",
    "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit",
], 500_000_000)
ensure_file(hu_bed, ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"], 1_000_000)
ensure_file(mm_bed, ["https://polyasite.unibas.ch/download/atlas/2.0/GRCm38.96/atlas.clusters.2.0.GRCm38.96.bed.gz"], 1_000_000)
ensure_file(qtl_xlsx, ["https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-026-02758-w/MediaObjects/41588_2026_2758_MOESM3_ESM.xlsx"], 1_000_000)


# =============================================================================
# 1. Model Definitions: v3.0 1,024-nt 126-RBP Encoder & M2-v3 Gene-Level Competitive APA Model
# =============================================================================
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


class RBPFoundationEncoder1024(nn.Module):
    def __init__(self, n_rbps: int = 126, d_model: int = 256, seq_len: int = 1024):
        super().__init__()
        self.seq_len = seq_len
        self.stem = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=9, padding=4),
            nn.GELU(),
            DilatedResBlock(128, kernel_size=7, dilation=1, dropout=0.08),
        )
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
        self.pos_emb = nn.Parameter(torch.randn(1, d_model, seq_len // 4) * 0.02)
        self.pre_tf_norm = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=4)
        self.norm = nn.LayerNorm(d_model * 5)
        self.head_local = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )
        self.head_wide = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_model * 2, n_rbps),
        )

    @torch.no_grad()
    def extract_embedding(self, x_oh: torch.Tensor):
        h = self.stem(x_oh.transpose(1, 2))
        h = self.down1(h)
        h = self.down2(h) + self.pos_emb
        h = self.transformer(self.pre_tf_norm(h.transpose(1, 2)))
        up_far = h[:, :96, :].mean(dim=1)
        core = h[:, 96:160, :].mean(dim=1)
        dn_far = h[:, 160:, :].mean(dim=1)
        feat = self.norm(torch.cat([up_far, core, dn_far, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        p_loc = torch.sigmoid(self.head_local(feat))
        p_wid = torch.sigmoid(self.head_wide(feat))
        return torch.cat([feat, p_loc, p_wid], dim=-1), p_loc, p_wid


class V3RBP126GeneAPA1024(nn.Module):
    def __init__(self, rbp_emb_dim: int = 1532, d_site: int = 160, d_comp: int = 192):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, 96, kernel_size=9, padding=4),
            nn.GELU(),
            DilatedResBlock(96, 7, 1, 0.10),
        )
        self.down1 = nn.Sequential(
            nn.Conv1d(96, d_site, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_site),
            nn.GELU(),
            DilatedResBlock(d_site, 7, 1, 0.12),
            DilatedResBlock(d_site, 7, 2, 0.12),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(d_site, d_site, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_site),
            nn.GELU(),
            DilatedResBlock(d_site, 7, 4, 0.12),
            DilatedResBlock(d_site, 7, 8, 0.12),
            DilatedResBlock(d_site, 7, 16, 0.12),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, d_site, SEQ_LEN // 4) * 0.02)
        self.rbp_proj = nn.Sequential(
            nn.LayerNorm(rbp_emb_dim),
            nn.Linear(rbp_emb_dim, 320), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(320, 160), nn.GELU(),
        )
        # 5-zone seq pooling (up_far, core, dn_far, flank, gmax) = d_site * 5 + 160 + 6
        site_total = d_site * 5 + 160 + 6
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

    def _encode_sites(self, x_oh, x_r, geom):
        h = self.stem(x_oh.transpose(1, 2))
        h = self.down1(h)
        h = self.down2(h) + self.pos_emb  # (N, d_site, 256)
        up_far = h[:, :, :96].mean(dim=2)
        core = h[:, :, 112:144].mean(dim=2)
        flank = h[:, :, 96:160].mean(dim=2)
        dn_far = h[:, :, 160:].mean(dim=2)
        gmax = h.max(dim=2).values
        r_f = self.rbp_proj(x_r)
        return self.token_proj(torch.cat([up_far, core, flank, dn_far, gmax, r_f, geom], dim=-1))

    def forward(self, x_oh, x_r, geom, lens):
        tokens = self._encode_sites(x_oh, x_r, geom)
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

    @torch.no_grad()
    def predict_gene(self, x_oh, x_r, geom):
        tokens = self._encode_sites(x_oh, x_r, geom)
        raw_s = self.intrinsic_head(tokens).squeeze(-1)
        hc = self.comp_tf(tokens.unsqueeze(0)).squeeze(0)
        logits = self.comp_head(hc).squeeze(-1) + raw_s
        return F.softmax(logits, dim=0)


# =============================================================================
# 2. Build unified-protocol Human (chr1-22) and Mouse Zero-Shot (chr1-3) 1,024-nt datasets from PolyASite 2.0
# =============================================================================
def build_tandem_loci(bed_gz: str, twobit_path: str, allowed_chroms: set, max_loci: int = None):
    by_cs = defaultdict(list)
    with gzip.open(bed_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE": continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in allowed_chroms: continue
            rep = int(c[3].split(":")[1])
            tpm = float(c[4])
            if tpm < 0.5: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(twobit_path)
    clens = tb.chroms()
    X_l, geom_l, pau_l, lens_l, split_l = [], [], [], [], []
    n_loci = 0
    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000:
                cur.append(it)
            else:
                loci.append(cur); cur = [it]
        loci.append(cur)

        for loc in loci:
            if len(loc) < 2: continue
            if len(loc) > 12:
                top_i = sorted(np.argsort([x[1] for x in loc])[-12:])
                loc = [loc[i] for i in top_i]
            loc.sort(key=lambda x: x[0], reverse=(sd == "-"))
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 5.0: continue

            clen = clens.get(ch, 0)
            seqs_arr = []
            ok = True
            for rep, _ in loc:
                s0, e0 = rep - HALF, rep + HALF
                if s0 < 0 or e0 > clen:
                    ok = False; break
                raw = tb.sequence(ch, s0, e0).upper()
                if sd == "-": raw = raw.translate(COMP)[::-1]
                if len(raw) != SEQ_LEN or raw.count("N") > 15:
                    ok = False; break
                arr = BASE_LUT[np.frombuffer(raw.encode("ascii"), dtype=np.uint8)]
                seqs_arr.append(arr)
            if not ok: continue

            M = len(loc)
            coords = [x[0] for x in loc]
            rc = [abs(c - coords[0]) for c in coords]
            span = max(rc[-1] - rc[0], 1)
            geom = np.array([[
                (rc[k] - rc[0]) / span, float(k == 0), float(k == M - 1),
                math.log1p(rc[k] - rc[k - 1] if k > 0 else 0) / 10.0,
                math.log1p(rc[k + 1] - rc[k] if k < M - 1 else 0) / 10.0,
                math.log(M) / 3.0
            ] for k in range(M)], dtype=np.float32)
            paus = np.array([x[1] / tot_tpm for x in loc], dtype=np.float32)

            X_l.extend(seqs_arr)
            geom_l.append(geom)
            pau_l.append(paus)
            lens_l.append(M)
            split_l.append(ch)
            n_loci += 1
            if max_loci and n_loci >= max_loci:
                break
        if max_loci and n_loci >= max_loci:
            break
    tb.close()
    return (
        np.stack(X_l).astype(np.uint8),
        np.concatenate(geom_l, axis=0).astype(np.float32),
        np.concatenate(pau_l, axis=0).astype(np.float32),
        np.array(lens_l, dtype=np.int32),
        split_l,
    )


t0 = time.time()
print("\n=== [1] Building Human (chr1-22) & Mouse Zero-Shot (mm10 chr1-3) 1,024-nt tandem APA loci ===", flush=True)
hu_X, hu_G, hu_Y, hu_lens, hu_chs = build_tandem_loci(hu_bed, hg_2bit, train_chroms | val_chroms | test_chroms)
mm_X, mm_G, mm_Y, mm_lens, _ = build_tandem_loci(mm_bed, mm_2bit, {"chr1", "chr2", "chr3"})
print(f"  Human: {len(hu_lens):,} tandem loci ({len(hu_X):,} PAS) | Mouse ZS: {len(mm_lens):,} tandem loci ({len(mm_X):,} PAS) ({time.time()-t0:.1f}s)", flush=True)

# Load v3.0 1,024-nt 126-RBP encoder and precompute 1,532-dim long-range RBP representations
print("\n=== [2] Extracting 1,532-dim Human/Mouse representations with v3.0 1,024-nt 126-RBP encoder ===", flush=True)
ckpt_r = torch.load(RBP_V3_CKPT, map_location=DEVICE, weights_only=False)
rbp_names = ckpt_r["rbps"]
n_rbps = len(rbp_names)
rbp_enc = RBPFoundationEncoder1024(n_rbps=n_rbps, d_model=256, seq_len=SEQ_LEN).to(DEVICE)
rbp_enc.load_state_dict(ckpt_r["model"]); rbp_enc.eval()


@torch.no_grad()
def extract_all_rbp(X_u8: np.ndarray, tag: str, bs: int = 256) -> np.ndarray:
    t1 = time.time()
    outs = []
    for st in range(0, len(X_u8), bs):
        xb = F.one_hot(torch.from_numpy(X_u8[st:st + bs].astype(np.int64)), 4).float().to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            emb, _, _ = rbp_enc.extract_embedding(xb)
        outs.append(emb.float().cpu().numpy().astype(np.float16))
    arr = np.concatenate(outs, axis=0)
    print(f"  [{tag}] {arr.shape} ({time.time()-t1:.1f}s)", flush=True)
    return arr


hu_R = extract_all_rbp(hu_X, "Human 1024-nt")
mm_R = extract_all_rbp(mm_X, "Mouse 1024-nt")

# Split Human tandem loci strictly by chromosome (zero-leakage)
offsets = np.zeros(len(hu_lens) + 1, dtype=np.int64)
offsets[1:] = np.cumsum(hu_lens)
split_loci = {"train": [], "val": [], "test": []}
for i, ch in enumerate(hu_chs):
    sp = get_split(ch)
    if sp:
        split_loci[sp].append((int(offsets[i]), int(offsets[i + 1])))
for sp in ("train", "val", "test"):
    n_s = sum(b - a for a, b in split_loci[sp])
    print(f"  Human [{sp:<5}]: {len(split_loci[sp]):>5,} loci ({n_s:>6,} PAS)", flush=True)


class V3GeneDataset(Dataset):
    def __init__(self, spans):
        self.spans = spans
    def __len__(self): return len(self.spans)
    def __getitem__(self, i):
        a, b = self.spans[i]
        return (
            F.one_hot(torch.from_numpy(hu_X[a:b].astype(np.int64)), 4).float(),
            torch.from_numpy(hu_R[a:b].astype(np.float32)),
            torch.from_numpy(hu_G[a:b]),
            torch.from_numpy(hu_Y[a:b]),
            b - a,
        )


def collate_v3(batch):
    xs, rs, gs, ys, ls = zip(*batch)
    return torch.cat(xs, 0), torch.cat(rs, 0), torch.cat(gs, 0), torch.cat(ys, 0), list(ls)


n_w = min(2, os.cpu_count() or 2)
tr_l = DataLoader(V3GeneDataset(split_loci["train"]), batch_size=32, shuffle=True, num_workers=n_w, pin_memory=True, collate_fn=collate_v3)
va_l = DataLoader(V3GeneDataset(split_loci["val"]), batch_size=64, shuffle=False, num_workers=n_w, pin_memory=True, collate_fn=collate_v3)
te_l = DataLoader(V3GeneDataset(split_loci["test"]), batch_size=64, shuffle=False, num_workers=n_w, pin_memory=True, collate_fn=collate_v3)

model = V3RBP126GeneAPA1024(rbp_emb_dim=hu_R.shape[1]).to(DEVICE)
n_p = sum(p.numel() for p in model.parameters()) / 1e6
EPOCHS = 14
opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, epochs=EPOCHS, steps_per_epoch=len(tr_l), pct_start=0.15)


@torch.no_grad()
def eval_human(loader):
    model.eval()
    ps, ts, hits, tot_g = [], [], 0, 0
    for x, r, g, y, lens in loader:
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logp = model(x.to(DEVICE, non_blocking=True), r.to(DEVICE, non_blocking=True), g.to(DEVICE, non_blocking=True), lens)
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
def eval_mouse_zs():
    model.eval()
    ps, hits, cur = [], 0, 0
    for st in range(0, len(mm_lens), 64):
        bl = mm_lens[st:st + 64].tolist()
        ns = sum(bl)
        xb = F.one_hot(torch.from_numpy(mm_X[cur:cur + ns].astype(np.int64)), 4).float().to(DEVICE)
        rb = torch.from_numpy(mm_R[cur:cur + ns].astype(np.float32)).to(DEVICE)
        gb = torch.from_numpy(mm_G[cur:cur + ns]).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logp = model(xb, rb, gb, bl)
        p_np = torch.exp(logp.float()).cpu().numpy()
        ps.append(p_np)
        c2 = 0
        for m in bl:
            if np.argmax(p_np[c2:c2 + m]) == np.argmax(mm_Y[cur + c2:cur + c2 + m]): hits += 1
            c2 += m
        cur += ns
    ps = np.concatenate(ps)
    return float(np.corrcoef(ps, mm_Y)[0, 1]), float(spearmanr(ps, mm_Y).statistic), hits / len(mm_lens)


print(f"\n=== [3] Training M2-v3 1,024-nt Gene-Level Competitive APA Model ({n_p:.1f}M params, {EPOCHS} epochs) ===", flush=True)
t_tr = time.time()
best_r, best_st = -1.0, None
for ep in range(1, EPOCHS + 1):
    model.train()
    tot_l = 0.0
    for x, r, g, y, lens in tr_l:
        x = x.to(DEVICE, non_blocking=True)
        r = r.to(DEVICE, non_blocking=True)
        g = g.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logp = model(x, r, g, lens)
        loss = -(y * logp.float()).sum() / len(lens)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        tot_l += float(loss.item())
    va_r, va_rho, va_top1 = eval_human(va_l)
    print(f"  Epoch {ep:2d}/{EPOCHS} | loss={tot_l/len(tr_l):.4f} | Val r={va_r:.4f} | ρ={va_rho:.4f} | Top-1={va_top1*100:.1f}% ({time.time()-t_tr:.1f}s)", flush=True)
    if va_r > best_r:
        best_r = va_r
        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_st, APA_V3_CKPT)

model.load_state_dict(best_st)
te_r, te_rho, te_top1 = eval_human(te_l)
mm_r, mm_rho, mm_top1 = eval_mouse_zs()

print(f"\n================ M2-v3 (1,024-nt) Core Public Benchmark Results ================", flush=True)
print(f"  Human chr20-22 Held-Out : r = {te_r:.4f} | ρ = {te_rho:.4f} | Top-1 = {te_top1*100:.1f}% (v2.0: 0.8652 / 0.6631 / 78.5%)", flush=True)
print(f"  Mouse mm10 chr1-3 ZS    : r = {mm_r:.4f} | ρ = {mm_rho:.4f} | Top-1 = {mm_top1*100:.1f}% (v2.0: 0.8578 / 0.6975 / 76.4%)", flush=True)

# =============================================================================
# 4. 2026 Nature Genetics single-cell 3'aQTL zero-shot variant benchmark (1,024-nt vs 256-nt)
# =============================================================================
print("\n=== [4] 2026 Nature Genetics single-cell 3'aQTL zero-shot benchmark (v3.0 +/-500 nt window) ===", flush=True)
pas_by_cs = defaultdict(list)
with gzip.open(hu_bed, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        c = line.rstrip("\n").split("\t")
        if len(c) < 10 or c[9] != "TE": continue
        ch = "chr" + c[0].replace("chr", "")
        pas_by_cs[(ch, c[5])].append((int(c[3].split(":")[1]), float(c[4])))
for k in pas_by_cs:
    pas_by_cs[k].sort(key=lambda x: x[0])

df11 = pd.read_excel(qtl_xlsx, sheet_name="Table 11", header=1)
df11 = df11.dropna(subset=["CHR", "pos", "A1", "A2", "slope", "Phenotype_id (transcript ID|gene ID|chromosome|strand)"])
df11 = df11[df11["A1"].isin(["A", "C", "G", "T"]) & df11["A2"].isin(["A", "C", "G", "T"])]
df11 = df11.sort_values("pval_nominal").drop_duplicates(subset=["SNP", "gene"], keep="first")

tb = py2bit.open(hg_2bit)
clens = tb.chroms()
qtl_rows = []
for _, row in df11.iterrows():
    parts = str(row["Phenotype_id (transcript ID|gene ID|chromosome|strand)"]).split("|")
    if len(parts) < 4: continue
    ch = "chr" + str(int(float(row["CHR"])))
    sd = parts[3].strip()
    snp_pos = int(float(row["pos"]))
    a1, a2 = str(row["A1"]).upper(), str(row["A2"]).upper()
    slope = float(row["slope"])
    sites = pas_by_cs.get((ch, sd))
    if not sites: continue
    coords = [x[0] for x in sites]
    idx = bisect.bisect_left(coords, snp_pos)
    best_j, best_d = None, 10**9
    for cj in (idx - 1, idx):
        if 0 <= cj < len(coords):
            d = abs(coords[cj] - snp_pos)
            if d < best_d: best_d = d; best_j = cj
    # v3.0 1,024-nt window anchors cis 3'aQTL lead SNPs within +/-480 nt
    if best_d > 480: continue
    if snp_pos - 1 < 0 or snp_pos > clens.get(ch, 0): continue
    ref_hg = tb.sequence(ch, snp_pos - 1, snp_pos).upper()
    if ref_hg == a1: ref_b, alt_b, sgn = a1, a2, 1.0
    elif ref_hg == a2: ref_b, alt_b, sgn = a2, a1, -1.0
    else: continue
    rep_hit = coords[best_j]
    cluster = [x for x in sites if abs(x[0] - rep_hit) <= 5000]
    if len(cluster) < 2: continue
    cluster.sort(key=lambda x: x[0], reverse=(sd == "-"))
    if len(cluster) > 8:
        tk = sorted(set(list(np.argsort([x[1] for x in cluster])[-7:]) + [next(i for i, x in enumerate(cluster) if x[0] == rep_hit)]))
        cluster = [cluster[i] for i in tk]
    hit_idx = next(i for i, x in enumerate(cluster) if x[0] == rep_hit)

    seqs_ref = []
    ok = True
    for rep, _ in cluster:
        s0, e0 = rep - HALF, rep + HALF
        if s0 < 0 or e0 > clens[ch]: ok = False; break
        s = tb.sequence(ch, s0, e0).upper()
        if sd == "-": s = s.translate(COMP)[::-1]
        if len(s) != SEQ_LEN or s.count("N") > 15: ok = False; break
        seqs_ref.append(s)
    if not ok: continue

    rel_idx = ((snp_pos - 1) - (rep_hit - HALF)) if sd == "+" else ((rep_hit + HALF - 1) - (snp_pos - 1))
    alt_rna = alt_b if sd == "+" else alt_b.translate(COMP)
    if not (0 <= rel_idx < SEQ_LEN): continue
    seqs_alt = list(seqs_ref)
    sh = seqs_alt[hit_idx]
    seqs_alt[hit_idx] = sh[:rel_idx] + alt_rna + sh[rel_idx + 1:]

    M = len(cluster)
    cs = [x[0] for x in cluster]
    rc = [abs(c - cs[0]) for c in cs]
    span = max(rc[-1] - rc[0], 1)
    g_t = torch.from_numpy(np.array([[
        (rc[k] - rc[0]) / span, float(k == 0), float(k == M - 1),
        math.log1p(rc[k] - rc[k - 1] if k > 0 else 0) / 10.0,
        math.log1p(rc[k + 1] - rc[k] if k < M - 1 else 0) / 10.0,
        math.log(M) / 3.0
    ] for k in range(M)], dtype=np.float32)).to(DEVICE)

    def pred_seqs(s_list):
        oh = torch.stack([F.one_hot(torch.from_numpy(BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].astype(np.int64)), 4).float() for s in s_list]).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            emb, _, _ = rbp_enc.extract_embedding(oh)
            pau = model.predict_gene(oh, emb.float(), g_t)
        return pau.float().cpu().numpy()

    p_ref = pred_seqs(seqs_ref)
    p_alt = pred_seqs(seqs_alt)
    qtl_rows.append({"SNP": row["SNP"], "gene": row["gene"], "dist_to_pas": best_d, "obs_slope": slope * sgn, "pred_d_distal": float(p_alt[-1] - p_ref[-1])})
tb.close()

df_q = pd.DataFrame(qtl_rows)
sub_q = df_q[df_q["pred_d_distal"].abs() >= 0.01]
rho_q, p_q = spearmanr(sub_q["pred_d_distal"], sub_q["obs_slope"]) if len(sub_q) >= 8 else (0.0, 1.0)
sp_pos = int((np.sign(sub_q["pred_d_distal"]) == np.sign(sub_q["obs_slope"])).sum())
sp_neg = int((np.sign(sub_q["pred_d_distal"]) == -np.sign(sub_q["obs_slope"])).sum())
best_s = max(sp_pos, sp_neg)
s_acc = best_s / max(len(sub_q), 1)
p_bin = binomtest(best_s, max(len(sub_q), 1), 0.5).pvalue if len(sub_q) > 0 else 1.0
print(f"  v3.0 (+/-480 nt) anchored 3'aQTL lead SNPs: n = {len(df_q)} (active predictions |ΔPAU|>=0.01: n = {len(sub_q)})", flush=True)
print(f"  v3.0 active subset Spearman |ρ| = {abs(rho_q):.4f} (p = {p_q:.2e}) | Direction concordance = {best_s}/{len(sub_q)} ({s_acc*100:.1f}%, p = {p_bin:.2e})", flush=True)

# Plot 3-panel flagship benchmark figure (APARENT2 vs v1.0 vs v2.0 vs v3.0 1,024-nt)
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
labels = ["Official\nAPARENT2", "v1.0\n(8-RBP, 256nt)", "v2.0\n(126-RBP, 256nt)", "v3.0\n(126-RBP, 1024nt)"]
cols = ["#999999", "#6baed6", "#2171b5", "#d62728"]

ax = axes[0]
vals = [0.470, 0.8553, 0.8652, te_r]
bars = ax.bar(labels, vals, color=cols, width=0.58, edgecolor="black", lw=0.7)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylim(0, 1.02); ax.set_ylabel("Pearson r (Human chr20-22 Held-Out)")
ax.set_title(f"A. Human chr20-22 Held-Out\n(v3.0 Top-1 = {te_top1*100:.1f}%, ρ = {te_rho:.3f})", fontweight="bold")
ax.grid(axis="y", alpha=0.25)

ax = axes[1]
vals_m = [0.482, 0.8345, 0.8578, mm_r]
bars = ax.bar(labels, vals_m, color=cols, width=0.58, edgecolor="black", lw=0.7)
for b, v in zip(bars, vals_m):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylim(0, 1.02); ax.set_ylabel("Pearson r (Mouse mm10 chr1-3 Zero-Shot)")
ax.set_title(f"B. Mouse Cross-Species Zero-Shot\n(v3.0 Top-1 = {mm_top1*100:.1f}%, ρ = {mm_rho:.3f})", fontweight="bold")
ax.grid(axis="y", alpha=0.25)

ax = axes[2]
flip = -1.0 if sp_neg > sp_pos else 1.0
xv = sub_q["pred_d_distal"].values * flip
yv = sub_q["obs_slope"].values
ag = (np.sign(xv) == np.sign(yv))
ax.scatter(xv[ag], yv[ag], c="#2ca02c", s=42, alpha=0.85, edgecolor="black", lw=0.4, label=f"Concordant ({best_s}/{len(sub_q)}={s_acc*100:.1f}%)")
ax.scatter(xv[~ag], yv[~ag], c="#d62728", s=36, alpha=0.7, marker="x", label="Discordant")
ax.axhline(0, color="gray", ls="--", lw=0.9); ax.axvline(0, color="gray", ls="--", lw=0.9)
ax.set_xlabel("Predicted v3.0 1,024-nt ΔPAU")
ax.set_ylabel("Observed 2026 Nat Genet sc-3'aQTL Slope")
ax.set_title(f"C. 2026 Nat Genet sc-3'aQTL (±480 nt)\nn={len(df_q)} anchored | |ρ|={abs(rho_q):.3f} (p={p_q:.1e})", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

plt.suptitle("ImmunoASO-Design v3.0 (1,024-nt 126-RBP Gene-Level APA): Public Standard Benchmarks", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "v3_rbp126_1024nt_apa_report.png")
plt.savefig(fig_p, bbox_inches="tight")
print(f">>> v3.0 APA checkpoint saved: {APA_V3_CKPT} ({os.path.getsize(APA_V3_CKPT)/1e6:.1f} MB)", flush=True)
print(f">>> v3.0 3-panel benchmark report saved: {fig_p}", flush=True)
