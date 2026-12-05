#!/usr/bin/env python3
"""
Step 2 Data Engineering: resolve two real-data bottlenecks from Step 1 (using cached public files)
  1. eclip_balanced_{train,val,test}.npz:
     Transcriptome-wide eCLIP peaks for 8 core RBPs (PTBP1/CSTF2/CSTF2T/CPSF6/PABPC4/HNRNPK/HNRNPC/U2AF2)
     + same-strand +/-600 nt background-matched negatives, strictly split by chromosome (chr1-17 / chr18-19 / chr20-22).
  2. pau_relative_{train,val,test}.npz:
     PolyASite 2.0 grouped by gene, retaining multi-PAS genes (>=2 3'UTR sites, total gene TPM >= 5.0),
     computing intra-gene relative usage PAU_k = TPM_k / sum(TPM_gene) to remove promoter transcription-rate confounding.
"""
import gzip
import os
import time
from collections import defaultdict

import numpy as np
import py2bit

DATA_DIR = "/content/immuno_apa_design/data_raw"
PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
os.makedirs(PROC_DIR, exist_ok=True)

RBPS = ["PTBP1", "CSTF2", "CSTF2T", "CPSF6", "PABPC4", "HNRNPK", "HNRNPC", "U2AF2"]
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

tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
chrom_sizes = tb.chroms()


def get_split(ch: str):
    if ch in train_chroms:
        return "train"
    if ch in val_chroms:
        return "val"
    if ch in test_chroms:
        return "test"
    return None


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


# =============================================================================
# 1. Build transcriptome-wide 8-RBP balanced eCLIP dataset
# =============================================================================
print("=== [1] Building transcriptome-wide 8-RBP balanced eCLIP dataset (strict chromosome split) ===")
t0 = time.time()
rbp_intervals = {}
all_peaks = []  # (ch, center, strand, rbp_idx)

for r_idx, rbp in enumerate(RBPS):
    pfile = os.path.join(DATA_DIR, f"eclip_{rbp}.bed.gz")
    tmp = defaultdict(list)
    with gzip.open(pfile, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            cols = line.strip().split("\t")
            if len(cols) < 6:
                continue
            ch = cols[0] if cols[0].startswith("chr") else ("chr" + cols[0])
            if get_split(ch) is None:
                continue
            st, en, strand = int(cols[1]), int(cols[2]), cols[5]
            tmp[(ch, strand)].append((st, en))
            all_peaks.append((ch, (st + en) // 2, strand, r_idx))
    idx_map = {}
    for k, ivs in tmp.items():
        ivs.sort()
        idx_map[k] = (np.array([x[0] for x in ivs], dtype=np.int64),
                      np.array([x[1] for x in ivs], dtype=np.int64))
    rbp_intervals[rbp] = idx_map


def check_rbp_vec(ch: str, strand: str, st: int, en: int):
    vec = np.zeros(len(RBPS), dtype=np.float32)
    for j, rbp in enumerate(RBPS):
        pair = rbp_intervals[rbp].get((ch, strand))
        if pair is None:
            continue
        starts, ends = pair
        pos = int(np.searchsorted(starts, en, side="left"))
        for k in range(max(0, pos - 8), pos):
            if ends[k] > st:
                vec[j] = 1.0
                break
    return vec


# Merge all peak centers (deduplicated on a 64 nt grid) and sample a same-strand +/-600 nt matched negative per positive
rng = np.random.default_rng(42)
seen_bins = set()
eclip_splits = {sp: {"X": [], "y": []} for sp in ("train", "val", "test")}

for ch, center, strand, _ in all_peaks:
    bkey = (ch, strand, center // 64)
    if bkey in seen_bins:
        continue
    seen_bins.add(bkey)
    sp = get_split(ch)

    # Positive window
    arr = fetch_seq_arr(ch, center, strand)
    if arr is not None:
        vec = check_rbp_vec(ch, strand, center - HALF, center + HALF)
        if vec.sum() > 0:
            eclip_splits[sp]["X"].append(arr)
            eclip_splits[sp]["y"].append(vec)

    # Matched background negative (same strand shifted by +/-600 nt, verified to overlap no RBP peaks)
    shift = 600 if rng.random() < 0.5 else -600
    neg_c = center + shift
    neg_vec = check_rbp_vec(ch, strand, neg_c - HALF, neg_c + HALF)
    if neg_vec.sum() == 0:
        neg_arr = fetch_seq_arr(ch, neg_c, strand)
        if neg_arr is not None:
            eclip_splits[sp]["X"].append(neg_arr)
            eclip_splits[sp]["y"].append(neg_vec)

for sp in ("train", "val", "test"):
    X = np.stack(eclip_splits[sp]["X"]).astype(np.uint8)
    y = np.stack(eclip_splits[sp]["y"]).astype(np.float32)
    np.savez_compressed(os.path.join(PROC_DIR, f"eclip_balanced_{sp}.npz"), X=X, y=y, rbps=np.array(RBPS))
    rates = ", ".join(f"{r}:{int(y[:,i].sum())}" for i, r in enumerate(RBPS))
    print(f"  [eCLIP {sp:<5}] N={len(X):>6,} | Positive counts per RBP: {rates}")
print(f"Balanced eCLIP dataset built in {time.time() - t0:.1f}s")


# =============================================================================
# 2. Build PolyASite 2.0 intra-gene relative APA usage (PAU) dataset
# =============================================================================
print("\n=== [2] Building PolyASite 2.0 intra-gene relative APA usage (PAU) dataset ===")
t1 = time.time()
gene_clusters = defaultdict(list)  # (ch, strand, gene) -> list of (rep_site, tpm)

with gzip.open(os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz"), "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"):
            continue
        cols = line.strip().split("\t")
        if len(cols) < 11 or cols[9] != "TE":
            continue
        ch = cols[0] if cols[0].startswith("chr") else ("chr" + cols[0])
        if get_split(ch) is None:
            continue
        strand = cols[5]
        gene = cols[10]
        if not gene or gene == "NA":
            continue
        try:
            rep = int(cols[3].split(":")[1])
        except Exception:
            rep = (int(cols[1]) + int(cols[2])) // 2
        tpm = float(cols[4])
        if tpm <= 0.0:
            continue
        gene_clusters[(ch, strand, gene)].append((rep, tpm))

pau_splits = {sp: {"X": [], "pau": [], "is_distal": []} for sp in ("train", "val", "test")}
n_genes_used = 0

for (ch, strand, gene), items in gene_clusters.items():
    if len(items) < 2:
        continue
    tot_tpm = sum(x[1] for x in items)
    if tot_tpm < 5.0:  # Filter very low-expression genes with noisy relative ratios
        continue
    # Sort in transcription direction (ascending on '+' strand, descending on '-' strand)
    items.sort(key=lambda x: x[0], reverse=(strand == "-"))
    sp = get_split(ch)
    n_genes_used += 1
    n_sites = len(items)
    for rank_i, (rep, tpm) in enumerate(items):
        arr = fetch_seq_arr(ch, rep, strand)
        if arr is None:
            continue
        pau = tpm / tot_tpm
        pau_splits[sp]["X"].append(arr)
        pau_splits[sp]["pau"].append(pau)
        pau_splits[sp]["is_distal"].append(1.0 if rank_i == n_sites - 1 else 0.0)

tb.close()
print(f"Retained high-confidence multi-PAS genes: {n_genes_used:,} in {time.time() - t1:.1f}s")
for sp in ("train", "val", "test"):
    X = np.stack(pau_splits[sp]["X"]).astype(np.uint8)
    pau = np.array(pau_splits[sp]["pau"], dtype=np.float32)
    distal = np.array(pau_splits[sp]["is_distal"], dtype=np.float32)
    np.savez_compressed(os.path.join(PROC_DIR, f"pau_relative_{sp}.npz"), X=X, pau=pau, is_distal=distal)
    print(f"  [PAU   {sp:<5}] N={len(X):>6,} | PAU mean={pau.mean():.3f} | PAU std={pau.std():.3f}")
