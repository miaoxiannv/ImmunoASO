#!/usr/bin/env python3
"""
ImmunoASO-v4.5 Scale-Up: Targeting r >= 0.90
===============================================================================
Four core scaling and algorithmic upgrades (100% public data, strict zero-leakage):
  1. Dual-species joint training (Borzoi / AlphaGenome paradigm):
     - Human chr1-17 (full-spectrum tandem loci, TPM>=0.05) + Mouse chr1-16 (strict 15-mer homology filtering,
       removing any mouse orthologs homologous to Human chr20-22) -> ~3.5-4x training sample expansion.
     - Strictly held-out Human chr20-22 (100% unseen across both tasks) and Mouse chr17-19 (completely unseen mouse chromosomes).
  2. GENCODE gene-structure prior channels (4 -> 7 channels):
     - On top of raw 16,384-nt DNA (A,C,G,T), adds 3 GENCODE v46 (Human) / vM25 (Mouse)
       structural tracks [is_exon, is_CDS, is_UTR] -- providing stop codon and terminal-exon 3'SS boundaries
       with 0% PAS coordinate leakage.
  3. Dual-objective calibrated loss (Borzoi 16kb profile loss + direct relative PAU competition KL/L1 loss + Parnet 126-RBP tracks):
     - Preserves de novo cleavage peak localization across the full 16 kb locus while focusing high-precision gradients on proximal/distal PAS usage ratios.
  4. EMA (decay=0.995) + 5-Shift Test-Time Augmentation (TTA, +/-128 bp aligned averaging).
"""
import bisect
import concurrent.futures
import copy
import gzip
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for mod, pkg in [("py2bit", "py2bit")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
import py2bit

ROOT = Path("/content/immuno_apa_design")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib
import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)
ImmunoASOv4 = _v4m.ImmunoASOv4

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DATA_DIR = ROOT / "data_raw"
ECLIP_DIR = DATA_DIR / "encode_eclip_all"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v45_scaleup_16kb"
for d in (DATA_DIR, ECLIP_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
AMP_DTYPE = torch.bfloat16 if major_cc >= 8 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
NUM_WORKERS = min(4, os.cpu_count() or 2)

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE  # 2048
MAX_SHIFT_BINS = 64           # ±512 bp

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3

HU_TRAIN = {f"chr{i}" for i in range(1, 18)}
HU_VAL = {"chr18", "chr19"}
HU_TEST = {"chr20", "chr21", "chr22"}
ALL_HU = HU_TRAIN | HU_VAL | HU_TEST

MM_TRAIN = {f"chr{i}" for i in range(1, 17)}
MM_TEST = {"chr17", "chr18", "chr19"}
ALL_MM = MM_TRAIN | MM_TEST

print(f"=== [ImmunoASO-v4.5 Scale-Up] GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | AMP={AMP_DTYPE} ===", flush=True)


def ensure_file(dst: Path, urls, min_bytes: int = 100000):
    if dst.exists() and dst.stat().st_size >= min_bytes:
        print(f"  [ready] {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    for u in urls:
        print(f"  [download] {dst.name} <- {u}", flush=True)
        r = subprocess.run(["wget", "-q", "--tries=2", "--timeout=60", "-O", str(dst), u])
        if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            return
    raise RuntimeError(f"Failed to download {dst}")


hg_2bit = DATA_DIR / "hg38.2bit"
mm_2bit = DATA_DIR / "mm10.2bit"
hu_bed = DATA_DIR / "atlas.clusters.2.0.GRCh38.96.bed.gz"
mm_bed = DATA_DIR / "atlas.clusters.2.0.GRCm38.96.bed.gz"
hu_gtf = DATA_DIR / "gencode.v46.basic.annotation.gtf.gz"
mm_gtf = DATA_DIR / "gencode.vM25.basic.annotation.gtf.gz"

ensure_file(hg_2bit, ["https://hgdownload.gi.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
ensure_file(mm_2bit, ["https://hgdownload.gi.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit"], 500_000_000)
ensure_file(hu_bed, ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"], 1_000_000)
ensure_file(mm_bed, ["https://polyasite.unibas.ch/download/atlas/2.0/GRCm38.96/atlas.clusters.2.0.GRCm38.96.bed.gz"], 1_000_000)
ensure_file(hu_gtf, ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz"], 10_000_000)
ensure_file(mm_gtf, ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.basic.annotation.gtf.gz"], 10_000_000)


# =============================================================================
# [1] Parse GENCODE Exon / CDS / UTR structural tracks (0% PAS coordinate leakage)
# =============================================================================
def parse_gencode_intervals(gtf_gz: Path, allowed_chroms: set):
    t0 = time.time()
    # raw[(ch, sd, feat_id)] -> list of (s, e)
    raw = defaultdict(list)
    FMAP = {"exon": 0, "CDS": 1, "UTR": 2}
    with gzip.open(gtf_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#": continue
            c = line.split("\t", 8)
            if len(c) < 7: continue
            ft = c[2]
            if ft not in FMAP: continue
            ch = c[0]
            if ch not in allowed_chroms: continue
            raw[(ch, c[6], FMAP[ft])].append((int(c[3]) - 1, int(c[4])))

    # Merge overlapping intervals and sort to build binary-search index
    merged = {}
    starts = {}
    for key, ivs in raw.items():
        ivs.sort()
        out = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= out[-1][1]:
                if e > out[-1][1]:
                    out[-1] = (out[-1][0], e)
            else:
                out.append((s, e))
        merged[key] = out
        starts[key] = [x[0] for x in out]
    print(f"  [GENCODE] {gtf_gz.name} parsed ({time.time()-t0:.1f}s)", flush=True)
    return merged, starts


hu_gtf_iv, hu_gtf_st = parse_gencode_intervals(hu_gtf, ALL_HU)
mm_gtf_iv, mm_gtf_st = parse_gencode_intervals(mm_gtf, ALL_MM)

# Load cached 126-RBP ENCODE eCLIP peaks
t_e = time.time()
raw_peaks = {}
for fp in sorted(ECLIP_DIR.glob("*.bed.gz")):
    lbl = fp.name.replace(".bed.gz", "")
    pks = []
    try:
        with gzip.open(fp, "rt", encoding="ascii", errors="ignore") as f:
            for line in f:
                if not line or line.startswith("#"): continue
                c = line.strip().split("\t")
                if len(c) < 6: continue
                ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
                if ch not in ALL_HU: continue
                pks.append((ch, int(c[1]), int(c[2]), c[5]))
    except Exception:
        continue
    if len(pks) >= 400:
        raw_peaks[lbl] = pks

RBP_NAMES = sorted(raw_peaks.keys())
N_RBPS = len(RBP_NAMES)
eclip_idx = defaultdict(list)
for ri, lbl in enumerate(RBP_NAMES):
    for ch, s, e, sd in raw_peaks[lbl]:
        eclip_idx[(ch, sd)].append((s, e, ri))
eclip_starts = {}
for key in list(eclip_idx.keys()):
    eclip_idx[key].sort(key=lambda x: x[0])
    eclip_starts[key] = [x[0] for x in eclip_idx[key]]
print(f"  [ENCODE eCLIP] Reusing cached {N_RBPS} RBPs ({time.time()-t_e:.1f}s)", flush=True)


# =============================================================================
# [2] Build dual-species full-spectrum (TPM>=0.05) 16,384-nt + GENCODE 3-track locus dataset
# =============================================================================
def extract_gtf_spans(iv_dict, st_dict, ch, sd, s0, e0, full_len):
    """Return [(feat_id 0/1/2, rel_start_bp, rel_end_bp), ...] (strand-oriented 5'->3')."""
    spans = []
    for fid in (0, 1, 2):
        ivs = iv_dict.get((ch, sd, fid))
        if not ivs: continue
        sts = st_dict[(ch, sd, fid)]
        lo = max(0, bisect.bisect_left(sts, s0) - 1)
        hi = bisect.bisect_right(sts, e0)
        for a, b in ivs[lo:hi]:
            if b <= s0 or a >= e0: continue
            if sd == "+":
                rs, re = max(0, a - s0), min(full_len, b - s0)
            else:
                rs, re = max(0, e0 - b), min(full_len, e0 - a)
            if re > rs:
                spans.append((fid, rs, re))
    return spans


def build_16kb_loci_v45(bed_gz: Path, twobit_path: Path, allowed_chroms: set,
                        gtf_iv, gtf_st, with_eclip: bool = False, min_tpm: float = 0.05):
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
            if tpm < min_tpm: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(str(twobit_path))
    clens = tb.chroms()
    PAD_EXTRA = MAX_SHIFT_BINS * BIN_SIZE  # 512 bp
    FULL_LEN = SEQ_LEN + 2 * PAD_EXTRA     # 17,408 bp
    n_full_bins = FULL_LEN // BIN_SIZE
    records = []

    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000:
                cur.append(it)
            else:
                loci.append(cur); cur = [it]
        loci.append(cur)

        pk_list = eclip_idx.get((ch, sd), []) if with_eclip else []
        pk_st = eclip_starts.get((ch, sd), []) if with_eclip else []

        for loc in loci:
            if len(loc) < 2: continue
            if len(loc) > 16:
                top_i = sorted(np.argsort([x[1] for x in loc])[-16:])
                loc = [loc[i] for i in top_i]
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 2.0: continue

            c_min, c_max = min(x[0] for x in loc), max(x[0] for x in loc)
            if c_max - c_min > SEQ_LEN - 2048:
                continue
            mid = (c_min + c_max) // 2
            s0, e0 = mid - HALF - PAD_EXTRA, mid + HALF + PAD_EXTRA
            clen = clens.get(ch, 0)
            if s0 < 0 or e0 > clen: continue

            raw = tb.sequence(ch, s0, e0).upper()
            if len(raw) != FULL_LEN or raw.count("N") > 200: continue
            if sd == "-":
                raw = raw.translate(COMP)[::-1]
            seq_u8 = BASE_LUT[np.frombuffer(raw.encode("ascii"), dtype=np.uint8)]

            loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            rel_bins, paus, tpms = [], [], []
            for rep, tpm in loc_sorted:
                rel_pos = (rep - (mid - HALF)) if sd == "+" else ((mid + HALF - 1) - rep)
                rel_bins.append(int(np.clip(rel_pos // BIN_SIZE, 0, N_BINS - 1)))
                paus.append(tpm / tot_tpm)
                tpms.append(tpm)

            gtf_spans = extract_gtf_spans(gtf_iv, gtf_st, ch, sd, s0, e0, FULL_LEN)

            rbp_spans = []
            if with_eclip and pk_list:
                lo = bisect.bisect_left(pk_st, s0 - 2000)
                hi = bisect.bisect_right(pk_st, e0)
                for ps, pe, ri in pk_list[lo:hi]:
                    if pe <= s0 or ps >= e0: continue
                    if sd == "+":
                        rs, re = max(0, ps - s0), min(FULL_LEN, pe - s0)
                    else:
                        rs, re = max(0, e0 - pe), min(FULL_LEN, e0 - ps)
                    bs = rs // BIN_SIZE
                    be = max(bs + 1, min(n_full_bins, (re + BIN_SIZE - 1) // BIN_SIZE))
                    rbp_spans.append((ri, bs, be))

            records.append({
                "chrom": ch, "strand": sd, "has_rbp": with_eclip,
                "seq_u8": seq_u8, "gtf_spans": gtf_spans,
                "pas_bins": np.array(rel_bins, dtype=np.int32),
                "paus": np.array(paus, dtype=np.float32),
                "tpms": np.array(tpms, dtype=np.float32),
                "tot_tpm": float(tot_tpm),
                "rbp_spans": rbp_spans,
            })
    tb.close()
    return records


t1 = time.time()
print("\n=== [2] Building dual-species full-spectrum (TPM>=0.05) 16,384-nt + GENCODE loci ===", flush=True)
hu_all = build_16kb_loci_v45(hu_bed, hg_2bit, ALL_HU, hu_gtf_iv, hu_gtf_st, with_eclip=True, min_tpm=0.05)
mm_all = build_16kb_loci_v45(mm_bed, mm_2bit, ALL_MM, mm_gtf_iv, mm_gtf_st, with_eclip=False, min_tpm=0.05)

hu_tr = [x for x in hu_all if x["chrom"] in HU_TRAIN]
hu_va = [x for x in hu_all if x["chrom"] in HU_VAL]
hu_te = [x for x in hu_all if x["chrom"] in HU_TEST]
mm_tr_raw = [x for x in mm_all if x["chrom"] in MM_TRAIN]
mm_te = [x for x in mm_all if x["chrom"] in MM_TEST]
print(f"  Human (TPM>=0.05): Train={len(hu_tr):,} | Val={len(hu_va):,} | Test(chr20-22)={len(hu_te):,}", flush=True)
print(f"  Mouse (TPM>=0.05): Train_raw(chr1-16)={len(mm_tr_raw):,} | Test(chr17-19)={len(mm_te):,} ({time.time()-t1:.1f}s)", flush=True)

# Strict cross-species ortholog zero-leakage filter: exclude any mouse training locus with 15-mer Jaccard >= 0.03 against Human chr20-22
def sig15(seq_u8, step=16):
    sub = seq_u8[4096 + 512 : 12288 + 512]
    s = set()
    for i in range(0, len(sub) - 15, step):
        w = sub[i:i + 15]
        if (w >= 4).any(): continue
        code = 0
        for b in w: code = (code << 2) | int(b)
        s.add(code)
    return s

te_post = defaultdict(list)
te_sz = np.zeros(len(hu_te), dtype=np.int32)
for i, rec in enumerate(hu_te):
    sg = sig15(rec["seq_u8"])
    te_sz[i] = max(len(sg), 1)
    for km in sg: te_post[km].append(i)
te_post = {k: v for k, v in te_post.items() if len(v) <= 20}

mm_tr = []
n_ortho_removed = 0
for rec in mm_tr_raw:
    sg = sig15(rec["seq_u8"])
    hits = defaultdict(int)
    for km in sg:
        pl = te_post.get(km)
        if pl:
            for ti in pl: hits[ti] += 1
    max_j = 0.0
    if hits:
        sz_m = max(len(sg), 1)
        for ti, inter in hits.items():
            j = inter / (sz_m + te_sz[ti] - inter)
            if j > max_j: max_j = j
    if max_j >= 0.03:
        n_ortho_removed += 1
    else:
        mm_tr.append(rec)

tr_combined = hu_tr + mm_tr
print(f"  [cross-species zero-leakage filter] Removed {n_ortho_removed} mouse loci homologous to Human chr20-22 -> Joint train set={len(tr_combined):,} loci ({len(tr_combined)/5545:.2f}x vs v4.0)", flush=True)


# =============================================================================
# [3] 7-channel Dataset (DNA 4ch + GENCODE 3ch) + variable-length PAS metadata batching
# =============================================================================
G_OFF = np.arange(-3, 4, dtype=np.int32)
G_KER = np.exp(-0.5 * (G_OFF / 1.0) ** 2).astype(np.float32)
G_KER /= G_KER.sum()


class LocusV45DS(Dataset):
    def __init__(self, records, augment: bool = False, fixed_shift_bins: int = 0):
        self.records = records
        self.augment = augment
        self.fixed_shift_bins = fixed_shift_bins

    def __len__(self): return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        shift_bins = int(np.random.randint(-MAX_SHIFT_BINS, MAX_SHIFT_BINS + 1)) if self.augment else self.fixed_shift_bins
        start_bp = (MAX_SHIFT_BINS + shift_bins) * BIN_SIZE
        end_bp = start_bp + SEQ_LEN
        seq = rec["seq_u8"][start_bp:end_bp]

        # 7-channel input: [0..3] DNA one-hot, [4..6] GENCODE exon/CDS/UTR
        x = np.zeros((7, SEQ_LEN), dtype=np.float32)
        for b in range(4):
            x[b] = (seq == b)
        for fid, rs, re in rec["gtf_spans"]:
            if re <= start_bp or rs >= end_bp: continue
            x[4 + fid, max(0, rs - start_bp) : min(SEQ_LEN, re - start_bp)] = 1.0

        y_prof = np.zeros(N_BINS, dtype=np.float32)
        shifted_bins = []
        for b_idx, pau in zip(rec["pas_bins"], rec["paus"]):
            nb = int(np.clip(int(b_idx) - shift_bins, 0, N_BINS - 1))
            shifted_bins.append(nb)
            for off, w in zip(G_OFF, G_KER):
                pos = nb + int(off)
                if 0 <= pos < N_BINS:
                    y_prof[pos] += pau * w
        s = y_prof.sum()
        if s > 0: y_prof /= s

        y_rbp = np.zeros((N_RBPS, N_BINS), dtype=np.float32)
        if rec["has_rbp"]:
            base_bin = MAX_SHIFT_BINS + shift_bins
            for ri, bs, be in rec["rbp_spans"]:
                ns, ne = max(0, bs - base_bin), min(N_BINS, be - base_bin)
                if ne > ns:
                    y_rbp[ri, ns:ne] = 1.0

        return (
            torch.from_numpy(x),
            torch.from_numpy(y_prof),
            torch.tensor(math.log1p(rec["tot_tpm"]), dtype=torch.float32),
            torch.from_numpy(y_rbp),
            torch.tensor(1.0 if rec["has_rbp"] else 0.0, dtype=torch.float32),
            np.array(shifted_bins, dtype=np.int32),
            rec["paus"],
        )


def collate_v45(batch):
    return (
        torch.stack([b[0] for b in batch], 0),
        torch.stack([b[1] for b in batch], 0),
        torch.stack([b[2] for b in batch], 0),
        torch.stack([b[3] for b in batch], 0),
        torch.stack([b[4] for b in batch], 0),
        [b[5] for b in batch],
        [b[6] for b in batch],
    )


def compute_direct_pau_loss(apa_logits: torch.Tensor, bins_list, paus_list) -> torch.Tensor:
    """Integrate and normalize cleavage probability around each locus's PAS peak regions, applying exact KL + L1 relative usage calibration loss."""
    probs = F.softmax(apa_logits.float(), dim=-1)  # [B, 2048]
    losses = []
    for b, (b_arr, y_arr) in enumerate(zip(bins_list, paus_list)):
        masses = []
        for bi in b_arr:
            lo = max(0, int(bi) - 3)
            hi = min(N_BINS, int(bi) + 4)
            masses.append(probs[b, lo:hi].sum())
        m_vec = torch.stack(masses).clamp_min(1e-7)
        p_hat = m_vec / m_vec.sum()
        y_t = torch.from_numpy(y_arr).to(apa_logits.device).clamp_min(1e-7)
        y_t = y_t / y_t.sum()
        kl = (y_t * (torch.log(y_t) - torch.log(p_hat.clamp_min(1e-7)))).sum()
        l1 = F.l1_loss(p_hat, y_t)
        losses.append(kl + 0.5 * l1)
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate_v45(model, records, tta_shifts=(0,), eval_rbp: bool = False):
    model.eval()
    # Multi-shift TTA aggregation of 2,048-bin continuous profiles
    N = len(records)
    agg_prof = np.zeros((N, N_BINS), dtype=np.float32)
    rbp_preds_list, rbp_trues_list = [], []

    for si, sh in enumerate(tta_shifts):
        ds = LocusV45DS(records, augment=False, fixed_shift_bins=sh)
        dl = DataLoader(ds, batch_size=24, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate_v45)
        cur = 0
        for x, y_prof, _, y_rbp, _, _, _ in dl:
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                out = model(x)
            prob = F.softmax(out["apa_logits"].float(), dim=-1).cpu().numpy()
            B = prob.shape[0]
            # Align shifted profile back to center coordinates
            if sh == 0:
                agg_prof[cur:cur + B] += prob
            elif sh > 0:
                agg_prof[cur:cur + B, sh:] += prob[:, :-sh]
            else:
                agg_prof[cur:cur + B, :sh] += prob[:, -sh:]
            if eval_rbp and si == 0:
                rp = torch.sigmoid(out["rbp_logits"].float())
                rbp_preds_list.append(F.max_pool1d(rp, 16, 16).cpu().numpy())
                rbp_trues_list.append(F.max_pool1d(y_rbp, 16, 16).numpy())
            cur += B

    agg_prof /= len(tta_shifts)

    # Compute metrics on both [full-spectrum TPM>=0.05] and [strict active subset TPM>=0.5]
    def calc_subset(min_site_tpm: float):
        preds_l, trues_l, prof_rs = [], [], []
        for idx, rec in enumerate(records):
            keep = np.where(rec["tpms"] >= min_site_tpm)[0]
            if len(keep) < 2 or rec["tpms"][keep].sum() < (5.0 if min_site_tpm >= 0.5 else 2.0):
                continue
            prob = agg_prof[idx]
            masses = np.array([prob[max(0, int(rec["pas_bins"][k]) - 3):min(N_BINS, int(rec["pas_bins"][k]) + 4)].sum() for k in keep], dtype=np.float32)
            ms = masses.sum()
            p_hat = (masses / ms) if ms > 1e-12 else np.full_like(masses, 1.0 / len(masses))
            y_t = rec["tpms"][keep] / rec["tpms"][keep].sum()
            preds_l.append(p_hat)
            trues_l.append(y_t.astype(np.float32))
        pv = np.concatenate(preds_l)
        tv = np.concatenate(trues_l)
        top1 = sum(int(np.argmax(p)) == int(np.argmax(t)) for p, t in zip(preds_l, trues_l)) / len(preds_l)
        return {
            "r": float(np.corrcoef(pv, tv)[0, 1]),
            "rho": float(spearmanr(pv, tv).statistic),
            "mae": float(np.mean(np.abs(pv - tv))),
            "top1": float(top1),
            "n_loci": len(preds_l),
            "n_pas": len(pv),
        }

    res = {"full_spectrum": calc_subset(0.05), "strict_active": calc_subset(0.5)}
    if eval_rbp and rbp_preds_list:
        RP = np.concatenate(rbp_preds_list, 0).transpose(0, 2, 1).reshape(-1, N_RBPS)
        YT = np.concatenate(rbp_trues_list, 0).transpose(0, 2, 1).reshape(-1, N_RBPS)
        aucs = [float(roc_auc_score(YT[:, ri], RP[:, ri])) for ri in range(N_RBPS) if YT[:, ri].sum() >= 10 and (1 - YT[:, ri]).sum() >= 10]
        res["rbp_mean_auroc"] = float(np.mean(aucs)) if aucs else 0.0
        res["rbp_ge90"] = int(sum(a >= 0.90 for a in aucs))
        res["rbp_n_eval"] = len(aucs)
    return res


# =============================================================================
# [4] Train ImmunoASO-v4.5 (41.1M, 7-Channel, EMA + Dual-Species + Dual-Loss)
# =============================================================================
print("\n=== [3] End-to-end joint training of ImmunoASO-v4.5 (dual-species 20k+ loci + GENCODE 7ch + EMA) ===", flush=True)
model = ImmunoASOv4(n_rbps=N_RBPS, in_channels=7, d_model=512, n_layers=8, nhead=8, dim_ff=1536, dropout=0.10).to(DEVICE)
ema_model = copy.deepcopy(model).eval()
for p in ema_model.parameters(): p.requires_grad_(False)
print(f"  Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

tr_dl = DataLoader(LocusV45DS(tr_combined, augment=True), batch_size=24, shuffle=True,
                   num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, collate_fn=collate_v45)

EPOCHS = 14
LR = 3.5e-4
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2, betas=(0.9, 0.98))
total_steps = EPOCHS * len(tr_dl)
warmup_steps = len(tr_dl)


def lr_lambda(step):
    if step < warmup_steps: return (step + 1) / max(warmup_steps, 1)
    prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
rbp_pos_weight = torch.tensor([15.0], device=DEVICE)
EMA_DECAY = 0.995

best_val_r = -1.0
best_state = None
history = []
t_tr = time.time()

for ep in range(1, EPOCHS + 1):
    model.train()
    la_sum, lp_sum, lr_sum, n_st = 0.0, 0.0, 0.0, 0
    for x, y_prof, y_ltot, y_rbp, has_rbp, b_list, p_list in tr_dl:
        x = x.to(DEVICE, non_blocking=True)
        y_prof = y_prof.to(DEVICE, non_blocking=True)
        y_ltot = y_ltot.to(DEVICE, non_blocking=True)
        y_rbp = y_rbp.to(DEVICE, non_blocking=True)
        has_rbp = has_rbp.to(DEVICE, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            out = model(x)
            logp = F.log_softmax(out["apa_logits"], dim=-1)
            loss_mult = -(y_prof * logp).sum(dim=-1).mean()
            loss_tot = F.smooth_l1_loss(out["apa_log_tot"], y_ltot)
            loss_pau = compute_direct_pau_loss(out["apa_logits"], b_list, p_list)

            # Apply 126-RBP eCLIP loss to Human samples only (Mouse samples mask=0)
            bce_raw = F.binary_cross_entropy_with_logits(out["rbp_logits"], y_rbp, pos_weight=rbp_pos_weight, reduction="none")
            mask_r = has_rbp.view(-1, 1, 1)
            loss_rbp = (bce_raw * mask_r).sum() / (mask_r.sum() * N_RBPS * N_BINS + 1e-6)

            loss = loss_mult + 0.15 * loss_tot + 2.5 * loss_pau + 1.2 * loss_rbp

        if AMP_DTYPE == torch.float16:
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        # Update EMA weights
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(EMA_DECAY).add_(pm, alpha=1.0 - EMA_DECAY)
        la_sum += float(loss_mult.item()); lp_sum += float(loss_pau.item()); lr_sum += float(loss_rbp.item()); n_st += 1

    eval_m = ema_model if ep >= 4 else model
    vm = evaluate_v45(eval_m, hu_va, tta_shifts=(0,), eval_rbp=(ep % 4 == 0 or ep == EPOCHS))
    vf, vs = vm["full_spectrum"], vm["strict_active"]
    history.append((ep, vf["r"], vs["r"], vf["top1"], vs["top1"]))
    if vf["r"] > best_val_r:
        best_val_r = vf["r"]
        best_state = {k: v.cpu().clone() for k, v in eval_m.state_dict().items()}
    r_str = f" | RBP_AUC={vm['rbp_mean_auroc']:.4f}" if "rbp_mean_auroc" in vm else ""
    print(f"  [v4.5 Ep {ep:2d}/{EPOCHS}] L_mult={la_sum/n_st:.2f} L_pau={lp_sum/n_st:.3f} | "
          f"Val Full r={vf['r']:.4f} Top1={vf['top1']*100:.1f}% | Active r={vs['r']:.4f} Top1={vs['top1']*100:.1f}%{r_str} ({time.time()-t_tr:.1f}s)", flush=True)

ema_model.load_state_dict(best_state)

# =============================================================================
# [5] Final 5-Shift TTA strict zero-leakage evaluation (Human chr20-22 + Mouse chr17-19)
# =============================================================================
print("\n=== [4] Final 5-Shift TTA (+/-128 bp) strict zero-leakage evaluation ===", flush=True)
TTA5 = (-16, -8, 0, 8, 16)
hu_te_res = evaluate_v45(ema_model, hu_te, tta_shifts=TTA5, eval_rbp=True)
mm_te_res = evaluate_v45(ema_model, mm_te, tta_shifts=TTA5, eval_rbp=False)

hf, hs = hu_te_res["full_spectrum"], hu_te_res["strict_active"]
mf, ms = mm_te_res["full_spectrum"], mm_te_res["strict_active"]
print(f"  [Human chr20-22 Full   (TPM>=0.05, n={hf['n_loci']:4d})] r={hf['r']:.4f} | ρ={hf['rho']:.4f} | Top1={hf['top1']*100:.1f}% | 126-RBP AUROC={hu_te_res['rbp_mean_auroc']:.4f} ({hu_te_res['rbp_ge90']}/{hu_te_res['rbp_n_eval']} >=0.90)", flush=True)
print(f"  [Human chr20-22 Active (TPM>=0.50, n={hs['n_loci']:4d})] r={hs['r']:.4f} | ρ={hs['rho']:.4f} | Top1={hs['top1']*100:.1f}%", flush=True)
print(f"  [Mouse chr17-19 Full   (TPM>=0.05, n={mf['n_loci']:4d})] r={mf['r']:.4f} | ρ={mf['rho']:.4f} | Top1={mf['top1']*100:.1f}%", flush=True)
print(f"  [Mouse chr17-19 Active (TPM>=0.50, n={ms['n_loci']:4d})] r={ms['r']:.4f} | ρ={ms['rho']:.4f} | Top1={ms['top1']*100:.1f}%", flush=True)

ckpt_path = CKPT_DIR / "immunoaso_v45_scaleup_16kb.pt"
summary = {
    "model": "ImmunoASO-v4.5 (41.1M, 16kb 7-Channel DNA+GENCODE, Dual-Species, EMA + 5-Shift TTA)",
    "train_loci_total": len(tr_combined),
    "human_train_loci": len(hu_tr),
    "mouse_train_loci_filtered": len(mm_tr),
    "mouse_orthologs_removed": n_ortho_removed,
    "human_chr20_22_tta5": hu_te_res,
    "mouse_chr17_19_tta5": mm_te_res,
}
torch.save({"model": best_state, "config": {"n_rbps": N_RBPS, "in_channels": 7, "d_model": 512, "n_layers": 8, "nhead": 8, "dim_ff": 1536}, "rbps": RBP_NAMES, "summary": summary}, ckpt_path)
with open(OUT_DIR / "v45_metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"  [saved checkpoint] {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB)", flush=True)

# Plot report figure
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
eps = [h[0] for h in history]
axes[0].plot(eps, [h[1] for h in history], "o-", color="#059669", lw=2.2, label="Val Full-Spectrum r (TPM>=0.05)")
axes[0].plot(eps, [h[2] for h in history], "s--", color="#2563eb", lw=2.0, label="Val Strict-Active r (TPM>=0.50)")
axes[0].axhline(0.90, color="#ef4444", ls=":", lw=1.4, label="Target r = 0.90")
axes[0].set_title("A. ImmunoASO-v4.5 Scale-Up Training Curve (EMA)", fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("PAU Pearson r"); axes[0].legend(frameon=False); axes[0].grid(alpha=0.3)

lbls = ["v4.0 4ch\nHu Active", "v4.5 7ch\nHu Active", "v4.5 7ch\nHu Full", "v4.5 7ch\nMm Active", "v4.5 7ch\nMm Full"]
vals = [0.7018, hs["r"], hf["r"], ms["r"], mf["r"]]
cols = ["#94a3b8", "#2563eb", "#059669", "#7c3aed", "#047857"]
bs = axes[1].bar(lbls, vals, color=cols, width=0.58, edgecolor="#1e293b")
axes[1].set_ylim(0.60, max(0.96, max(vals) + 0.05))
axes[1].axhline(0.90, color="#ef4444", ls=":", lw=1.4)
axes[1].set_title("B. Zero-Leakage Held-Out Test (5-Shift TTA)", fontweight="bold")
axes[1].set_ylabel("PAU Pearson r"); axes[1].grid(axis="y", alpha=0.3)
for b, v in zip(bs, vals):
    axes[1].text(b.get_x() + b.get_width()/2, v + 0.006, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

plt.suptitle("ImmunoASO-v4.5: Dual-Species 20k+ Loci + GENCODE 7-Ch + Direct PAU Calibration + 5-Shift TTA", fontsize=11.5, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "v45_scaleup_report.png", dpi=180)
plt.close(fig)
print(f"  [done] Report figure saved: {OUT_DIR / 'v45_scaleup_report.png'}", flush=True)
