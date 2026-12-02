#!/usr/bin/env python3
"""
Step 2 数据工程：修复 Step 1 的两个真实数据病根（使用已缓存的真实公开文件）
  1. eclip_balanced_{train,val,test}.npz:
     全转录组 8 个核心 RBP (PTBP1/CSTF2/CSTF2T/CPSF6/PABPC4/HNRNPK/HNRNPC/U2AF2) 真实 eCLIP 峰
     + 同链 ±600nt 背景匹配的阴性对照，按染色体严格划分 (chr1-17 / chr18-19 / chr20-22)
  2. pau_relative_{train,val,test}.npz:
     PolyASite 2.0 按基因分组，只保留多 PAS 基因 (>=2 个 3'UTR 位点, 基因总 TPM >= 5.0)，
     计算基因内相对使用率 PAU_k = TPM_k / sum(TPM_gene)，彻底消除启动子转录速率混杂！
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
# 1. 构建全转录组 8-RBP 平衡 eCLIP 数据集
# =============================================================================
print("=== [1] 构建全转录组 8-RBP 平衡 eCLIP 数据集 (按染色体严格划分) ===")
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


# 合并所有峰中心（按 64nt 网格去重），并为每个阳性峰生成一个同链 ±600nt 匹配阴性对照
rng = np.random.default_rng(42)
seen_bins = set()
eclip_splits = {sp: {"X": [], "y": []} for sp in ("train", "val", "test")}

for ch, center, strand, _ in all_peaks:
    bkey = (ch, strand, center // 64)
    if bkey in seen_bins:
        continue
    seen_bins.add(bkey)
    sp = get_split(ch)

    # 阳性窗口
    arr = fetch_seq_arr(ch, center, strand)
    if arr is not None:
        vec = check_rbp_vec(ch, strand, center - HALF, center + HALF)
        if vec.sum() > 0:
            eclip_splits[sp]["X"].append(arr)
            eclip_splits[sp]["y"].append(vec)

    # 匹配背景阴性对照（同链偏移 ±600 nt，确保无任何 RBP 峰重叠）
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
    print(f"  [eCLIP {sp:<5}] N={len(X):>6,} | 各RBP阳性样本数: {rates}")
print(f"eCLIP 平衡集构建耗时 {time.time() - t0:.1f}s")


# =============================================================================
# 2. 构建 PolyASite 2.0 基因内相对 APA 使用率 (PAU) 数据集
# =============================================================================
print("\n=== [2] 构建 PolyASite 2.0 基因内相对 APA 使用率 (PAU) 数据集 ===")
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
    if tot_tpm < 5.0:  # 过滤表达极低、相对比例噪音过大的基因
        continue
    # 按转录方向排序（+ 链从小到大，- 链从大到小）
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
print(f"保留多 PAS 高置信基因: {n_genes_used:,} 个, 耗时 {time.time() - t1:.1f}s")
for sp in ("train", "val", "test"):
    X = np.stack(pau_splits[sp]["X"]).astype(np.uint8)
    pau = np.array(pau_splits[sp]["pau"], dtype=np.float32)
    distal = np.array(pau_splits[sp]["is_distal"], dtype=np.float32)
    np.savez_compressed(os.path.join(PROC_DIR, f"pau_relative_{sp}.npz"), X=X, pau=pau, is_distal=distal)
    print(f"  [PAU   {sp:<5}] N={len(X):>6,} | PAU 均值={pau.mean():.3f} | PAU 标准差={pau.std():.3f}")
