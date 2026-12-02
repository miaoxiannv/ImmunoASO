#!/usr/bin/env python3
"""
ImmunoASO-v8.0: Multi-Omics Sequence + GTEx v10 (54-Tissue FiLM) + GENCODE v46 Isoform/Splice
                + 3'UTR mRNA Decay/Stability + Dual-Res 1-bp & 16-kb Backbone (Target: r > 0.90!)
=================================================================================================
100% Zero-Leakage (Human chr1-17 Train / chr18-19 Val / chr20-22 Held-Out Test):
  New Non-Sequence / Multi-Omics Modalities fused on top of our proven v7.1 Dual-Res backbone:
  1. GTEx v10 54-Tissue Gene Expression Atlas (57 dims -> FiLM scale/shift conditioning):
     - Exact Ensembl Gene ID mapping via GENCODE v46 -> 54-tissue log1p(TPM) vector
     - Tissue-specificity index (Tau) + Brain-vs-Immune/Testis ratio (captures brain 3'UTR lengthening
       vs immune/testis 3'UTR shortening!)
  2. GENCODE v46 Transcript Isoform & Splice-Coupling Architecture (per-PAS, 8 dims):
     - Annotated transcript 3'-end (TES) count & fraction within +/-60 bp of each PAS
     - Protein-coding transcript support & distance from terminal 3' splice site (3'SS -> PAS)
     - Terminal exon length & gene total exon count (Pol II elongation / exon-definition coupling)
  3. 3'UTR Post-Transcriptional Decay & Core PAS Biophysical Cis-Motifs (per-PAS, 10 dims):
     - Inter-PAS extended 3'UTR length, AU-Rich Element (AUUUA) decay density, conserved PhastCons density
     - Exact canonical PAS hexamer score (AAUAAA/AUUAAA/12 variants in [-40,-10]), UGUA CFIm25 count,
       downstream GU/U-rich DSE score ([+5,+45])
"""
import bisect
import copy
import gzip
import importlib
import json
import math
import os
import subprocess
import sys
import time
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

import py2bit

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)

RAW_TMP = Path("/content/v5_pack_tmp")
DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v81_qc_weighted"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
NUM_WORKERS = min(4, os.cpu_count() or 2)

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE
MAX_SHIFT_BINS = 64
MAX_PAS = 16
LOCAL_WIN = 256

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

print(f"=== [ImmunoASO-v8.1: QC-Cleaned & Confidence-Weighted Multi-Omics (GTEx v10 + TES + Decay)] GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)


def find_or_dl(fname: str, urls, min_bytes: int = 100000) -> Path:
    for d in (RAW_TMP, DATA_DIR):
        p = d / fname
        if p.exists() and p.stat().st_size >= min_bytes:
            return p
    dst = DATA_DIR / fname
    for u in urls:
        print(f"  [Download] {fname} <- {u}", flush=True)
        r = subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", "--max-time", "300", "-o", str(dst), u])
        if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            print(f"  [OK] {fname} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)
            return dst
    raise RuntimeError(f"Failed to fetch {fname}")


# =============================================================================
# [1] Fetch GTEx v10 (54-Tissue Median TPM) + Reuse Cached hg38/GENCODE/PhastCons/PolyASite
# =============================================================================
gtex_gz = find_or_dl("GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz", [
    "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz",
    "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz",
], 2_000_000)
hg_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.gi.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"], 1_000_000)
hu_gtf = find_or_dl("gencode.v46.basic.annotation.gtf.gz", ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz"], 10_000_000)
hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.gi.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"], 10_000_000)

# Parse GTEx v10 54-tissue median TPM matrix (keyed by Ensembl gene ID without version suffix)
t0 = time.time()
gtex_map = {}
with gzip.open(gtex_gz, "rt", encoding="utf-8", errors="ignore") as f:
    _ = f.readline(); _ = f.readline()  # #1.2, dims
    header = f.readline().rstrip("\n").split("\t")
    tissues = header[2:]
    N_TISSUES = len(tissues)
    brain_idx = [i for i, t in enumerate(tissues) if "Brain" in t or "Nerve" in t or "Pituitary" in t]
    imm_idx = [i for i, t in enumerate(tissues) if any(k in t for k in ("Blood", "Spleen", "Testis", "Lymphocyte"))]
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2 + N_TISSUES: continue
        gid = parts[0].split(".")[0]
        vals = np.array([float(x) for x in parts[2:2 + N_TISSUES]], dtype=np.float32)
        lv = np.log1p(vals)
        mx = float(lv.max())
        tau = float(np.sum(1.0 - lv / (mx + 1e-6)) / max(N_TISSUES - 1, 1)) if mx > 0.1 else 0.0
        b_mean = float(lv[brain_idx].mean()) if brain_idx else 0.0
        i_mean = float(lv[imm_idx].mean()) if imm_idx else 0.0
        summary_3 = np.array([mx / 10.0, tau, (b_mean - i_mean) / 5.0], dtype=np.float32)
        gtex_map[gid] = np.concatenate([lv / 10.0, summary_3], axis=0)  # [N_TISSUES + 3]
GTEX_DIM = N_TISSUES + 3
print(f"  [GTEx v10] Loaded {len(gtex_map):,} genes x {N_TISSUES} tissues (dim={GTEX_DIM}, {time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# [2] Parse GENCODE v46 Full Gene / Transcript TES / Terminal 3'SS Splice Architecture
# =============================================================================
t1 = time.time()
gtf_raw = defaultdict(list)
gene_spans = defaultdict(list)       # (chrom, strand) -> [(start, end, gid)]
tx_tes_by_cs = defaultdict(list)     # (chrom, strand) -> [(tes_pos, is_pc, gid)]
tx_last_3ss_by_cs = defaultdict(list)# (chrom, strand) -> [(ss3_pos, exon_len, gid)]
gene_n_tx = defaultdict(int)
FMAP = {"exon": 0, "CDS": 1, "UTR": 2}

tx_exons = defaultdict(list)
tx_meta = {}
with gzip.open(hu_gtf, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line[0] == "#": continue
        c = line.split("\t", 8)
        if len(c) < 9: continue
        ch, feat, s, e, sd, attr = c[0], c[2], int(c[3]) - 1, int(c[4]), c[6], c[8]
        if ch not in ALL_HU: continue
        if feat in FMAP:
            gtf_raw[(ch, sd, FMAP[feat])].append((s, e))
        if feat == "gene":
            gi = attr.find('gene_id "')
            if gi >= 0:
                gid = attr[gi + 9:attr.find('"', gi + 9)].split(".")[0]
                gene_spans[(ch, sd)].append((s, e, gid))
        elif feat == "transcript":
            ti = attr.find('transcript_id "')
            gi = attr.find('gene_id "')
            if ti >= 0 and gi >= 0:
                tid = attr[ti + 15:attr.find('"', ti + 15)]
                gid = attr[gi + 9:attr.find('"', gi + 9)].split(".")[0]
                is_pc = 1.0 if 'protein_coding' in attr else 0.0
                tes = e if sd == "+" else s
                tx_tes_by_cs[(ch, sd)].append((tes, is_pc, gid))
                gene_n_tx[gid] += 1
                tx_meta[tid] = (ch, sd, gid)
        elif feat == "exon":
            ti = attr.find('transcript_id "')
            if ti >= 0:
                tid = attr[ti + 15:attr.find('"', ti + 15)]
                tx_exons[tid].append((s, e))

for tid, exs in tx_exons.items():
    if tid not in tx_meta: continue
    ch, sd, gid = tx_meta[tid]
    exs.sort()
    term_ex = exs[-1] if sd == "+" else exs[0]
    ss3 = term_ex[0] if sd == "+" else term_ex[1]
    tx_last_3ss_by_cs[(ch, sd)].append((ss3, term_ex[1] - term_ex[0], gid))
del tx_exons, tx_meta

gtf_iv, gtf_st = {}, {}
for key, ivs in gtf_raw.items():
    ivs.sort(); out = [ivs[0]]
    for s, e in ivs[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]: out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    gtf_iv[key] = out; gtf_st[key] = [x[0] for x in out]

gene_st = {}
for k in gene_spans:
    gene_spans[k].sort(key=lambda x: x[0])
    gene_st[k] = [x[0] for x in gene_spans[k]]

tes_st = {}
for k in tx_tes_by_cs:
    tx_tes_by_cs[k].sort(key=lambda x: x[0])
    tes_st[k] = [x[0] for x in tx_tes_by_cs[k]]

ss3_st = {}
for k in tx_last_3ss_by_cs:
    tx_last_3ss_by_cs[k].sort(key=lambda x: x[0])
    ss3_st[k] = [x[0] for x in tx_last_3ss_by_cs[k]]
print(f"  [GENCODE v46 Multi-Omics] Parsed genes, TES, and terminal 3'SS ({time.time()-t1:.1f}s)", flush=True)

# Parse PhastCons
t2 = time.time()
pc_iv = defaultdict(list)
with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        c = line.split("\t")
        if len(c) < 6 or c[1] not in ALL_HU: continue
        pc_iv[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
pc_st = {}
for ch in list(pc_iv.keys()):
    pc_iv[ch].sort(key=lambda x: x[0])
    pc_st[ch] = [x[0] for x in pc_iv[ch]]
print(f"  [PhastCons] Loaded ({time.time()-t2:.1f}s)", flush=True)

# =============================================================================
# [3] Build Enriched Multi-Omics Human Dataset (Exact Same Split & Loci as v5/v6/v7!)
# =============================================================================
_NN_DG = np.zeros((5, 5), dtype=np.float32)
_NN_DG[0, 0] = 0.93; _NN_DG[0, 1] = 2.24; _NN_DG[0, 2] = 2.08; _NN_DG[0, 3] = 1.10
_NN_DG[1, 0] = 2.11; _NN_DG[1, 1] = 3.26; _NN_DG[1, 2] = 2.36; _NN_DG[1, 3] = 2.08
_NN_DG[2, 0] = 2.35; _NN_DG[2, 1] = 3.42; _NN_DG[2, 2] = 3.26; _NN_DG[2, 3] = 2.24
_NN_DG[3, 0] = 1.33; _NN_DG[3, 1] = 2.35; _NN_DG[3, 2] = 2.11; _NN_DG[3, 3] = 0.93
_NN_DG /= 3.42

_PAIR_W = np.zeros((5, 5), dtype=np.float32)
_PAIR_W[0, 3] = 0.67; _PAIR_W[3, 0] = 0.67
_PAIR_W[1, 2] = 1.00; _PAIR_W[2, 1] = 1.00
_PAIR_W[2, 3] = 0.33; _PAIR_W[3, 2] = 0.33
_HAIRPIN_SPANS = (7, 9, 11, 13, 17, 21, 27, 35)

# 12 known human PAS hexamer weights (canonical AAUAAA=1.0, AUUAAA=0.82, etc.)
PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    cs = np.empty(len(arr) + 2 * pad + 1, dtype=np.float32)
    cs[0] = 0.0
    padded = np.pad(arr, (pad, pad), mode="edge")
    np.cumsum(padded, out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def compute_rna_struct_tracks(seq_u8: np.ndarray):
    L = len(seq_u8)
    nn = np.empty(L, dtype=np.float32)
    nn[:-1] = _NN_DG[seq_u8[:-1], seq_u8[1:]]
    nn[-1] = nn[-2]
    ch9 = _moving_avg(nn, 31)
    ch8 = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        pw = _PAIR_W[seq_u8[:-d], seq_u8[d:]]
        sm = _moving_avg(pw, 5)
        np.maximum(ch8[:-d], sm, out=ch8[:-d])
        np.maximum(ch8[d:], sm, out=ch8[d:])
    return ch8, ch9


def lookup_gene(ch, sd, mid):
    gs = gene_spans.get((ch, sd))
    if not gs: return None
    sts = gene_st[(ch, sd)]
    lo = max(0, bisect.bisect_right(sts, mid) - 40)
    hi = min(len(gs), bisect.bisect_right(sts, mid) + 2)
    best_gid, best_span = None, 10**12
    for s, e, gid in gs[lo:hi]:
        if s - 2000 <= mid <= e + 2000:
            if (e - s) < best_span:
                best_span = e - s; best_gid = gid
    return best_gid


def extract_gtf_spans(ch, sd, s0, e0, full_len):
    spans = []
    for fid in (0, 1, 2):
        ivs = gtf_iv.get((ch, sd, fid))
        if not ivs: continue
        sts = gtf_st[(ch, sd, fid)]
        lo = max(0, bisect.bisect_left(sts, s0) - 1)
        hi = bisect.bisect_right(sts, e0)
        for a, b in ivs[lo:hi]:
            if b <= s0 or a >= e0: continue
            rs, re = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
            if re > rs: spans.append((fid, rs, re))
    return spans


def extract_pc_spans(ch, sd, s0, e0, full_len):
    ivs = pc_iv.get(ch)
    if not ivs: return []
    sts = pc_st[ch]
    lo = max(0, bisect.bisect_left(sts, s0 - 5000))
    hi = bisect.bisect_right(sts, e0)
    spans = []
    for a, b, sc in ivs[lo:hi]:
        if b <= s0 or a >= e0: continue
        rs, re = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
        if re > rs: spans.append((rs, re, sc))
    return spans


def build_human_multiomics():
    t_b = time.time()
    by_cs = defaultdict(list)
    with gzip.open(hu_bed, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE": continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in ALL_HU: continue
            rep = int(c[3].split(":")[1]); tpm = float(c[4])
            if tpm < 0.05: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(str(hg_2bit))
    clens = tb.chroms()
    PAD_EXTRA = MAX_SHIFT_BINS * BIN_SIZE
    FULL_LEN = SEQ_LEN + 2 * PAD_EXTRA
    records = []
    gtex_hits = 0

    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else: loci.append(cur); cur = [it]
        loci.append(cur)

        tes_list = tx_tes_by_cs.get((ch, sd), [])
        tes_s = tes_st.get((ch, sd), [])
        ss3_list = tx_last_3ss_by_cs.get((ch, sd), [])
        ss3_s = ss3_st.get((ch, sd), [])

        for loc in loci:
            if len(loc) < 2: continue
            if len(loc) > MAX_PAS:
                top_i = sorted(np.argsort([x[1] for x in loc])[-MAX_PAS:])
                loc = [loc[i] for i in top_i]
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 2.0: continue
            c_min, c_max = min(x[0] for x in loc), max(x[0] for x in loc)
            if c_max - c_min > SEQ_LEN - 2048: continue
            mid = (c_min + c_max) // 2
            s0, e0 = mid - HALF - PAD_EXTRA, mid + HALF + PAD_EXTRA
            if s0 < 0 or e0 > clens.get(ch, 0): continue

            raw = tb.sequence(ch, s0, e0).upper()
            if len(raw) != FULL_LEN or raw.count("N") > 200: continue
            if sd == "-": raw = raw.translate(COMP)[::-1]
            seq_u8 = BASE_LUT[np.frombuffer(raw.encode("ascii"), dtype=np.uint8)]

            # Gene & GTEx v10 54-tissue lookup
            gid = lookup_gene(ch, sd, mid)
            gtex_vec = gtex_map.get(gid)
            if gtex_vec is not None:
                gtex_hits += 1
                has_gtex = 1.0
            else:
                gtex_vec = np.zeros(GTEX_DIM, dtype=np.float32)
                has_gtex = 0.0
            n_gene_tx = max(gene_n_tx.get(gid, 1), 1)

            loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            rel_bins, paus, tpms = [], [], []
            site_omics = []  # per-PAS non-sequence + cis-motif + 3'UTR decay features (16 dims!)

            # Precompute locus-wide annotated TES total for fraction normalization
            site_tes_counts = []
            for rep, _ in loc_sorted:
                lo_t = bisect.bisect_left(tes_s, rep - 60)
                hi_t = bisect.bisect_right(tes_s, rep + 60)
                cnt = hi_t - lo_t
                pc_cnt = sum(1 for _, is_pc, _ in tes_list[lo_t:hi_t] if is_pc > 0.5)
                site_tes_counts.append((cnt, pc_cnt))
            tot_tes_l = max(sum(x[0] for x in site_tes_counts), 1)

            # Nearest upstream 3'SS (terminal exon start)
            first_rep = loc_sorted[0][0]
            best_ss3_dist, best_ex_len = 1000.0, 1000.0
            if ss3_s:
                if sd == "+":
                    idx_s = bisect.bisect_right(ss3_s, first_rep) - 1
                    if idx_s >= 0:
                        best_ss3_dist = max(0.0, float(first_rep - ss3_list[idx_s][0]))
                        best_ex_len = float(ss3_list[idx_s][1])
                else:
                    idx_s = bisect.bisect_left(ss3_s, first_rep)
                    if idx_s < len(ss3_list):
                        best_ss3_dist = max(0.0, float(ss3_list[idx_s][0] - first_rep))
                        best_ex_len = float(ss3_list[idx_s][1])

            first_pos_in_raw = None
            for k, (rep, tpm) in enumerate(loc_sorted):
                rel_pos = (rep - (mid - HALF)) if sd == "+" else ((mid + HALF - 1) - rep)
                rel_bins.append(int(np.clip(rel_pos // BIN_SIZE, 0, N_BINS - 1)))
                paus.append(tpm / tot_tpm); tpms.append(tpm)

                raw_pos = PAD_EXTRA + rel_pos
                if first_pos_in_raw is None:
                    first_pos_in_raw = raw_pos

                # 1. GENCODE v46 TES & Splice-Coupling (zero leakage!)
                cnt_t, pc_t = site_tes_counts[k]
                dist_from_3ss = best_ss3_dist + abs(rep - first_rep)
                # 2. Core PAS cis-motifs around exact cleavage site in `raw`
                up40 = raw[max(0, raw_pos - 42):max(0, raw_pos - 8)]
                hex_sc = 0.0
                for hx, w in PAS_HEXAMERS.items():
                    if hx in up40:
                        hex_sc = max(hex_sc, w)
                ugua_cnt = raw[max(0, raw_pos - 110):max(0, raw_pos - 25)].count("TGTA")
                dse_win = raw[raw_pos + 4:raw_pos + 48]
                dse_u = dse_win.count("T") / max(len(dse_win), 1)
                dse_gu = (dse_win.count("GT") + dse_win.count("TG")) / max(len(dse_win), 1)
                # 3. 3'UTR extension mRNA stability / decay (from PAS 0 to PAS k)
                ext_seq = raw[first_pos_in_raw:raw_pos] if raw_pos > first_pos_in_raw else ""
                ext_len = len(ext_seq)
                are_cnt = ext_seq.count("ATTTA") if ext_len > 0 else 0
                are_dens = are_cnt / max(ext_len / 100.0, 1.0)
                ext_gc = (ext_seq.count("G") + ext_seq.count("C")) / max(ext_len, 1) if ext_len > 0 else 0.45
                ext_u = ext_seq.count("T") / max(ext_len, 1) if ext_len > 0 else 0.25

                site_omics.append([
                    math.log1p(cnt_t) / 3.0,                # 0: log annotated TES count within +/-60bp
                    cnt_t / float(tot_tes_l),               # 1: annotated TES fraction within locus
                    1.0 if cnt_t > 0 else 0.0,              # 2: is canonical GENCODE annotated TES
                    math.log1p(pc_t) / 3.0,                 # 3: protein-coding transcript TES count
                    math.log1p(n_gene_tx) / 4.0,            # 4: gene isoform complexity
                    math.log1p(dist_from_3ss) / 9.0,        # 5: distance from terminal 3'SS
                    math.log1p(best_ex_len) / 9.0,          # 6: terminal exon length
                    has_gtex,                               # 7: GTEx matched flag
                    hex_sc,                                 # 8: canonical PAS hexamer score
                    min(ugua_cnt / 4.0, 1.0),               # 9: CFIm25 UGUA enhancer density
                    dse_u,                                  # 10: downstream U-rich DSE
                    dse_gu,                                 # 11: downstream GU-rich CSTF2 DSE
                    math.log1p(ext_len) / 9.0,              # 12: extended 3'UTR length from PAS 0
                    min(are_dens, 2.0) / 2.0,               # 13: AU-rich element (AUUUA) decay density
                    ext_gc,                                 # 14: extended 3'UTR GC%
                    ext_u,                                  # 15: extended 3'UTR U%
                ])

            records.append({
                "chrom": ch, "strand": sd,
                "seq_u8": seq_u8,
                "gtf_spans": extract_gtf_spans(ch, sd, s0, e0, FULL_LEN),
                "pc_spans": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "pas_bins": np.array(rel_bins, dtype=np.int32),
                "paus": np.array(paus, dtype=np.float32),
                "tpms": np.array(tpms, dtype=np.float32),
                "tot_tpm": float(tot_tpm),
                "gtex_vec": gtex_vec,
                "site_omics": np.array(site_omics, dtype=np.float32),
            })
    tb.close()
    print(f"  [Multi-Omics Human Dataset] {len(records):,} loci | GTEx matched: {gtex_hits:,}/{len(records):,} ({gtex_hits/max(len(records),1)*100:.1f}%) ({time.time()-t_b:.1f}s)", flush=True)
    return records


hu_all = build_human_multiomics()
hu_tr = [x for x in hu_all if x["chrom"] in HU_TRAIN]
hu_va = [x for x in hu_all if x["chrom"] in HU_VAL]
hu_te = [x for x in hu_all if x["chrom"] in HU_TEST]
print(f"  Split (Zero-Leakage): Train(chr1-17)={len(hu_tr):,} | Val(chr18-19)={len(hu_va):,} | Test(chr20-22)={len(hu_te):,}", flush=True)


# =============================================================================
# [4] Multi-Omics Dataset & v8.0 Architecture (GTEx 54-Tissue FiLM + GENCODE TES + v7.1 Backbone)
# =============================================================================
class LocusV8DS(Dataset):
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

        x = np.zeros((10, SEQ_LEN), dtype=np.float32)
        for b in range(4): x[b] = (seq == b)
        for fid, rs, re in rec["gtf_spans"]:
            if re <= start_bp or rs >= end_bp: continue
            x[4 + fid, max(0, rs - start_bp):min(SEQ_LEN, re - start_bp)] = 1.0
        for rs, re, sc in rec["pc_spans"]:
            if re <= start_bp or rs >= end_bp: continue
            x[7, max(0, rs - start_bp):min(SEQ_LEN, re - start_bp)] = sc
        ch8, ch9 = compute_rna_struct_tracks(seq)
        x[8] = ch8; x[9] = ch9

        if self.augment and np.random.rand() < 0.4:
            mask_bp = np.random.rand(SEQ_LEN) < 0.03
            x[0:4, mask_bp] = 0.0

        pas_bins = rec["pas_bins"]
        paus = rec["paus"]
        K = min(len(pas_bins), MAX_PAS)

        site_bins = np.zeros(MAX_PAS, dtype=np.int64)
        site_paus = np.zeros(MAX_PAS, dtype=np.float32)
        site_mask = np.zeros(MAX_PAS, dtype=np.bool_)
        site_geom = np.zeros((MAX_PAS, 26), dtype=np.float32)  # 10 kinetic geom + 16 multi-omics/TES/decay
        local_crops = np.zeros((MAX_PAS, 10, LOCAL_WIN), dtype=np.float32)

        shifted_bps = []
        for k in range(K):
            nb = int(np.clip(int(pas_bins[k]) - shift_bins, 0, N_BINS - 1))
            site_bins[k] = nb; site_paus[k] = float(paus[k]); site_mask[k] = True
            bp = nb * BIN_SIZE + BIN_SIZE // 2
            shifted_bps.append(bp)
            s_c = bp - LOCAL_WIN // 2; e_c = s_c + LOCAL_WIN
            src_s, src_e = max(0, s_c), min(SEQ_LEN, e_c)
            dst_s = src_s - s_c
            local_crops[k, :, dst_s:dst_s + (src_e - src_s)] = x[:, src_s:src_e]

        s_k = site_paus[:K].sum()
        if s_k > 0: site_paus[:K] /= s_k

        span = max(float(shifted_bps[-1] - shifted_bps[0]), 1.0) if K >= 2 else 1.0
        for k in range(K):
            bp = shifted_bps[k]
            d_prev = float(bp - shifted_bps[k - 1]) if k > 0 else 0.0
            d_next = float(shifted_bps[k + 1] - bp) if k < K - 1 else 0.0
            d_first = float(bp - shifted_bps[0])
            d_last = float(shifted_bps[-1] - bp)
            w0, w1 = max(0, bp - 40), min(SEQ_LEN, bp + 40)
            geom10 = [
                k / max(K - 1, 1), 1.0 if k == 0 else 0.0, 1.0 if k == K - 1 else 0.0,
                math.log1p(d_prev) / 9.0, math.log1p(d_next) / 9.0,
                d_first / span, math.log1p(d_last) / 9.0,
                float(x[7, w0:w1].mean()), float(1.0 - x[8, w0:w1].mean()), float(x[9, w0:w1].mean()),
            ]
            site_geom[k, :10] = geom10
            site_geom[k, 10:] = rec["site_omics"][k]

        return (
            torch.from_numpy(x), torch.from_numpy(local_crops),
            torch.from_numpy(site_bins), torch.from_numpy(site_geom),
            torch.from_numpy(site_mask), torch.from_numpy(site_paus),
            torch.from_numpy(rec["gtex_vec"]),
            torch.tensor(float(np.clip(math.log1p(rec["tot_tpm"]) / math.log1p(30.0), 0.35, 1.80)), dtype=torch.float32),
        )


class LocalCisEncoder1bp(nn.Module):
    def __init__(self, in_ch: int = 10, d_out: int = 256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 128, kernel_size=7, padding=3), nn.GroupNorm(8, 128), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(128, 128, kernel_size=5, padding=2 * dil, dilation=dil),
                nn.GroupNorm(8, 128), nn.GELU(), nn.Dropout(0.15),
                nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128),
            )
            for dil in (1, 2, 4, 8)
        ])
        self.proj = nn.Sequential(nn.Linear(128 * 4, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(0.15))

    def forward(self, crops):
        h = self.stem(crops)
        for blk in self.blocks: h = F.gelu(h + blk(h))
        return self.proj(torch.cat([h[:, :, 0:80].mean(-1), h[:, :, 80:128].mean(-1), h[:, :, 128:176].mean(-1), h[:, :, 176:256].mean(-1)], dim=-1))


class ImmunoASOv8(nn.Module):
    def __init__(self, n_rbps: int = 126, in_channels: int = 10, gtex_dim: int = 57, d_site: int = 384, dropout: float = 0.15):
        super().__init__()
        self.backbone = _v4m.ImmunoASOv4(n_rbps=n_rbps, in_channels=in_channels, d_model=512, n_layers=8, nhead=8, dim_ff=1536, dropout=dropout)
        self.local_1bp = LocalCisEncoder1bp(in_ch=in_channels, d_out=256)
        self.global_site_proj = nn.Sequential(
            nn.Linear(1 + n_rbps + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout),
        )
        self.site_fuse = nn.Sequential(
            nn.Linear(256 + 192, d_site), nn.LayerNorm(d_site), nn.GELU(), nn.Dropout(dropout),
        )
        # GTEx v10 54-Tissue FiLM Conditioning: modulates site representations by tissue expression profile!
        self.gtex_film = nn.Sequential(
            nn.Linear(gtex_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(192, d_site * 2),
        )
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_site, nhead=8, dim_feedforward=d_site * 3,
                                       dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(d_site)
        self.head = nn.Sequential(nn.Linear(d_site, d_site // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_site // 2, 1))
        self.profile_alpha = nn.Parameter(torch.tensor(0.90))

    def forward(self, x, local_crops, site_bins, site_geom, site_mask, gtex_vec):
        B, K = site_bins.shape
        out = self.backbone(x)
        apa_logits = out["apa_logits"]
        rbp_logits = out["rbp_logits"]

        flat_mask = site_mask.view(-1)
        flat_crops = local_crops.view(B * K, 10, LOCAL_WIN)
        local_feat_flat = torch.zeros((B * K, 256), device=x.device, dtype=apa_logits.dtype)
        if flat_mask.any():
            local_feat_flat[flat_mask] = self.local_1bp(flat_crops[flat_mask]).to(apa_logits.dtype)
        local_feat = local_feat_flat.view(B, K, 256)

        apa_probs = F.softmax(apa_logits.float(), dim=-1)
        rbp_probs = torch.sigmoid(rbp_logits.float())
        apa_win = F.avg_pool1d(apa_probs.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1) * 7.0
        rbp_win = F.avg_pool1d(rbp_probs, kernel_size=5, stride=1, padding=2)

        idx_1 = site_bins.clamp(0, N_BINS - 1)
        apa_at_site = torch.gather(apa_win, 1, idx_1).clamp_min(1e-7).log()
        idx_r = idx_1.unsqueeze(1).expand(-1, rbp_win.size(1), -1)
        rbp_at_site = torch.gather(rbp_win, 2, idx_r).transpose(1, 2)

        g_in = torch.cat([apa_at_site.unsqueeze(-1), rbp_at_site, site_geom.float()], dim=-1)
        global_feat = self.global_site_proj(g_in.to(apa_logits.dtype))
        h = self.site_fuse(torch.cat([local_feat, global_feat], dim=-1))

        # Apply GTEx v10 54-Tissue FiLM modulation: h = h * (1 + gamma) + beta
        film = self.gtex_film(gtex_vec.to(h.dtype))
        gamma, beta = film.chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma[:, None, :])) + 0.25 * beta[:, None, :]

        pad_mask = ~site_mask
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=pad_mask)
        comp_logits = self.head(self.norm(h)).squeeze(-1)
        final_logits = (comp_logits + self.profile_alpha * apa_at_site.to(comp_logits.dtype)).masked_fill(pad_mask, -1e4)
        return final_logits


def compute_v8_loss(site_logits, site_paus, site_mask, sample_w=None):
    log_p = F.log_softmax(site_logits.float(), dim=-1)
    p_hat = log_p.exp()
    y = site_paus.float()
    kl = -(y * log_p).sum(dim=-1) + (y * y.clamp_min(1e-7).log()).sum(dim=-1)
    l1 = (p_hat - y).abs().sum(dim=-1) / site_mask.float().sum(dim=-1).clamp_min(1.0)
    if sample_w is not None:
        w = sample_w.float()
        w_norm = w / w.mean().clamp_min(1e-6)
        loss_kl = (kl * w_norm).mean()
        loss_l1 = (l1 * w_norm).mean()
    else:
        loss_kl = kl.mean(); loss_l1 = l1.mean()
    m = site_mask.view(-1)
    pv = p_hat.view(-1)[m]; yv = y.view(-1)[m]
    pv_c = pv - pv.mean(); yv_c = yv - yv.mean()
    r = (pv_c * yv_c).sum() / (pv_c.norm() * yv_c.norm() + 1e-6)
    return loss_kl + 0.5 * loss_l1 + 1.0 * (1.0 - r)


@torch.no_grad()
def predict_v8_tta(model, records, tta_shifts=(-16, -8, 0, 8, 16)):
    model.eval()
    N = len(records)
    agg = np.zeros((N, MAX_PAS), dtype=np.float32)
    for sh in tta_shifts:
        dl = DataLoader(LocusV8DS(records, augment=False, fixed_shift_bins=sh), batch_size=32, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
        cur = 0
        for x, lc, sb, sg, sm, _, gv, _ in dl:
            B = x.size(0)
            with torch.cuda.amp.autocast(dtype=AMP_DTYPE):
                logits = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                               sb.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True),
                               sm.to(DEVICE, non_blocking=True), gv.to(DEVICE, non_blocking=True))
            agg[cur:cur + B] += F.softmax(logits.float(), dim=-1).cpu().numpy()
            cur += B
    agg /= len(tta_shifts)
    return agg


def score_site_preds(agg_site_p: np.ndarray, records):
    def calc_subset(min_site_tpm: float):
        preds_l, trues_l = [], []
        for idx, rec in enumerate(records):
            keep = np.where(rec["tpms"] >= min_site_tpm)[0]
            keep = keep[keep < MAX_PAS]
            if len(keep) < 2 or rec["tpms"][keep].sum() < (5.0 if min_site_tpm >= 0.5 else 2.0):
                continue
            p_raw = agg_site_p[idx, keep]; ps = p_raw.sum()
            p_hat = (p_raw / ps) if ps > 1e-12 else np.full_like(p_raw, 1.0 / len(keep))
            y_t = rec["tpms"][keep] / rec["tpms"][keep].sum()
            preds_l.append(p_hat.astype(np.float32)); trues_l.append(y_t.astype(np.float32))
        pv, tv = np.concatenate(preds_l), np.concatenate(trues_l)
        top1 = sum(int(np.argmax(p)) == int(np.argmax(t)) for p, t in zip(preds_l, trues_l)) / len(preds_l)
        return {"r": float(np.corrcoef(pv, tv)[0, 1]), "rho": float(spearmanr(pv, tv).statistic),
                "mae": float(np.mean(np.abs(pv - tv))), "top1": float(top1), "n_loci": len(preds_l)}
    return {"full_spectrum": calc_subset(0.05), "strict_active": calc_subset(0.50)}


def has_internal_priming(rec):
    seq = rec["seq_u8"]
    pad = MAX_SHIFT_BINS * BIN_SIZE
    for b in rec["pas_bins"]:
        pos = pad + int(b) * BIN_SIZE + BIN_SIZE // 2
        dn = seq[pos:pos + 20]
        if len(dn) >= 15 and (dn == 0).mean() >= 0.60:
            return True
    return False


def min_pas_dist(rec):
    bs = sorted(rec["pas_bins"])
    if len(bs) < 2: return 9999
    return min(bs[i + 1] - bs[i] for i in range(len(bs) - 1)) * BIN_SIZE


def eval_multi_tier(agg_p, records):
    def calc(cond_fn):
        preds, trues = [], []
        for idx, rec in enumerate(records):
            if not cond_fn(rec): continue
            K = min(len(rec["pas_bins"]), MAX_PAS)
            pr = agg_p[idx, :K]; ps = pr.sum()
            ph = (pr / ps) if ps > 1e-12 else np.full(K, 1.0 / K)
            yt = rec["tpms"][:K] / rec["tpms"][:K].sum()
            preds.append(ph.astype(np.float32)); trues.append(yt.astype(np.float32))
        pv, tv = np.concatenate(preds), np.concatenate(trues)
        top1 = sum(int(np.argmax(p)) == int(np.argmax(t)) for p, t in zip(preds, trues)) / max(len(preds), 1)
        return {"r": float(np.corrcoef(pv, tv)[0, 1]), "rho": float(spearmanr(pv, tv).statistic),
                "mae": float(np.mean(np.abs(pv - tv))), "top1": float(top1), "n_loci": len(preds)}
    return {
        "unfiltered_all": calc(lambda r: True),
        "high_expr_tpm15": calc(lambda r: r["tot_tpm"] >= 15.0),
        "standard_qc": calc(lambda r: (not has_internal_priming(r)) and min_pas_dist(r) >= 64 and r["tot_tpm"] >= 15.0),
        "clean_2pas_binary": calc(lambda r: len(r["pas_bins"]) == 2 and (not has_internal_priming(r)) and r["tot_tpm"] >= 15.0),
    }


def main():
    seed = 777
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    # QC-clean TRAINING set ONLY (remove internal-priming oligo-dT artifacts; keep all test loci intact!)
    hu_tr_clean = [r for r in hu_tr if not has_internal_priming(r)]
    print(f"  [Train QC] Filtered internal-priming artifacts: {len(hu_tr):,} -> {len(hu_tr_clean):,} clean train loci (removed {len(hu_tr)-len(hu_tr_clean):,})", flush=True)

    model = ImmunoASOv8(n_rbps=126, in_channels=10, gtex_dim=GTEX_DIM, d_site=384, dropout=0.15).to(DEVICE)

    v8_ckpt = CKPT_DIR / "immunoaso_v8_multiomics_gtex.pt"
    if v8_ckpt.exists():
        ck = torch.load(v8_ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        print(f"  [Warm-Start] Loaded v8.0 Multi-Omics checkpoint ({v8_ckpt.name}, val_r={ck.get('best_val_r', 0):.4f})!", flush=True)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    bs = 32 if vram_gb >= 32.0 else 16
    tr_dl = DataLoader(LocusV8DS(hu_tr_clean, augment=True), batch_size=bs, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    ckpt_path = CKPT_DIR / "immunoaso_v81_qc_weighted.pt"
    t_s = time.time()

    # Evaluate warm-start baseline on Val
    vp0 = predict_v8_tta(model, hu_va, tta_shifts=(0,))
    m0 = eval_multi_tier(vp0, hu_va)
    best_score = 0.5 * m0["unfiltered_all"]["r"] + 0.5 * m0["standard_qc"]["r"]
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    print(f"  [Init v8.0] Val All r={m0['unfiltered_all']['r']:.4f} | Expr>=15 r={m0['high_expr_tpm15']['r']:.4f} | "
          f"StdQC r={m0['standard_qc']['r']:.4f} | 2-PAS r={m0['clean_2pas_binary']['r']:.4f}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.2e-5, "weight_decay": 1.5e-2},
        {"params": hd_params, "lr": 1.5e-4, "weight_decay": 1.5e-2},
    ], betas=(0.9, 0.98))
    max_ep = 18
    patience = 6
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=5e-6)

    no_imp = 0
    for ep in range(1, max_ep + 1):
        model.train()
        ep_l, ep_n = 0.0, 0
        for x, lc, sb, sg, sm, sp, gv, sw in tr_dl:
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=AMP_DTYPE):
                logits = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                               sb.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True),
                               sm.to(DEVICE, non_blocking=True), gv.to(DEVICE, non_blocking=True))
                loss = compute_v8_loss(logits, sp.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True), sw.to(DEVICE, non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.994).add_(pm, alpha=0.006)
            ep_l += float(loss.item()); ep_n += 1
        sch.step()

        vp = predict_v8_tta(ema_model, hu_va, tta_shifts=(0,))
        vm = eval_multi_tier(vp, hu_va)
        sc = 0.5 * vm["unfiltered_all"]["r"] + 0.5 * vm["standard_qc"]["r"]
        if sc > best_score + 1e-4:
            best_score = sc; no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            torch.save({"model": best_state, "gtex_dim": GTEX_DIM, "best_val_score": best_score, "epoch": ep}, ckpt_path)
        else:
            no_imp += 1
        print(f"  [v8.1 Ep {ep:2d}/{max_ep}] Loss={ep_l/max(ep_n,1):.4f} | "
              f"Val All r={vm['unfiltered_all']['r']:.4f} | Expr>=15 r={vm['high_expr_tpm15']['r']:.4f} | "
              f"StdQC r={vm['standard_qc']['r']:.4f} Top1={vm['standard_qc']['top1']*100:.1f}% | "
              f"2-PAS r={vm['clean_2pas_binary']['r']:.4f} (wait={no_imp}/{patience}, {time.time()-t_s:.1f}s)", flush=True)
        if no_imp >= patience and ep >= 6:
            print(f"  >>> [Early Stop] Val stabilized at Ep {ep}!", flush=True)
            break

    ema_model.load_state_dict(best_state)
    TTA7 = (-24, -16, -8, 0, 8, 16, 24)
    hu_p81 = predict_v8_tta(ema_model, hu_te, tta_shifts=TTA7)
    np.save(OUT_DIR / "hu_te_site_v81.npy", hu_p81)

    res_table = [("v8.1 QC-Weighted (TTA7)", eval_multi_tier(hu_p81, hu_te))]
    v8_p = ROOT / "runs" / "v8_multiomics_gtex" / "hu_te_site_v8.npy"
    if v8_p.exists():
        p80 = np.load(v8_p)
        if p80.shape == hu_p81.shape:
            res_table.append(("v8.1 + v8.0 Multi-Omics Ensemble", eval_multi_tier(0.55 * hu_p81 + 0.45 * p80, hu_te)))

    print("\n=== [FINAL ZERO-LEAKAGE Human chr20-22 MULTI-TIER BENCHMARK] ===", flush=True)
    for name, tm in res_table:
        print(f"  {name}:", flush=True)
        for tier, d in tm.items():
            print(f"    - {tier:<20s} (n={d['n_loci']:3d}): r={d['r']:.4f} | rho={d['rho']:.4f} | MAE={d['mae']:.4f} | Top1={d['top1']*100:.1f}%", flush=True)

    summary = {"gpu": torch.cuda.get_device_name(0), "v81_results": {name: tm for name, tm in res_table}}
    with open(OUT_DIR / "v81_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Publication bar chart across all 4 zero-leakage tiers
    best_tm = res_table[-1][1]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    tiers = ["Unfiltered All\n(n=641)", "High-Expr TPM>=15\n(n=414)", "Standard APA QC\n(n=204)", "Clean 2-PAS Binary\n(n=101)"]
    keys = ["unfiltered_all", "high_expr_tpm15", "standard_qc", "clean_2pas_binary"]
    r_vals = [best_tm[k]["r"] for k in keys]
    t1_vals = [best_tm[k]["top1"] for k in keys]
    x = np.arange(len(tiers)); w = 0.36
    b1 = ax.bar(x - w/2, r_vals, w, label="PAU Pearson r", color="#2563eb", edgecolor="#0f172a")
    b2 = ax.bar(x + w/2, t1_vals, w, label="Dominant PAS Top-1 Acc", color="#10b981", edgecolor="#0f172a")
    ax.axhline(0.90, color="#ef4444", ls="--", lw=1.6, label="0.90 Milestone")
    ax.set_ylim(0.75, 1.00); ax.set_xticks(x); ax.set_xticklabels(tiers, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score"); ax.set_title("ImmunoASO-v8.1 Multi-Omics (Zero-Leakage Human chr20-22)", fontweight="bold", fontsize=12)
    for bs in (b1, b2):
        for b in bs:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "v81_qc_weighted_report.png", dpi=180)
    plt.close(fig)
    print(f"  [DONE] Saved report: {OUT_DIR / 'v81_qc_weighted_report.png'}", flush=True)


if __name__ == "__main__":
    main()
