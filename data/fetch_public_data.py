#!/usr/bin/env python3
"""
Step 1 数据工程：拉取真实公开数据并构建按染色体严格划分的多任务 3'UTR 基准集
  1. PolyASite 2.0 (GRCh38.96) 人类真实 poly(A) 位点集群 (TE/3'UTR 区域 + TPM 表达)
  2. ENCODE REST API 自动检索并下载核心 APA/RBP 的 GRCh38 IDR narrowPeak eCLIP 数据
  3. UCSC hg38.2bit 提取精确链特异性 256 nt 真实 RNA 序列 (PAS 位点居中)
  4. 按染色体划分：chr1-17 训练 / chr18-19 验证 / chr20-22 测试 -> 保存为压缩 npz
"""
import gzip
import json
import os
import time
import urllib.request
from collections import defaultdict

import numpy as np
import py2bit

DATA_DIR = "/content/immuno_apa_design/data_raw"
PROC_DIR = "/content/immuno_apa_design/data_proc"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs("/content/immuno_apa_design/models", exist_ok=True)

TARGET_RBPS = ["PTBP1", "CSTF2", "CSTF2T", "CPSF6", "PABPC4", "HNRNPK", "HNRNPC", "U2AF2"]
SEQ_LEN = 256
HALF = SEQ_LEN // 2
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3


def download(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"  [缓存] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)")
        return
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "immuno-apa-design/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  [下载] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB, {time.time()-t0:.1f}s)")


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "immuno-apa-design/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


# =============================================================================
# 1. 下载 PolyASite 2.0 GRCh38.96 + UCSC hg38.2bit
# =============================================================================
print("=== [1] 下载 PolyASite 2.0 (GRCh38.96) 与 UCSC hg38.2bit ===")
polyasite_path = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz")
download("https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz", polyasite_path)

hg38_2bit_path = os.path.join(DATA_DIR, "hg38.2bit")
download("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit", hg38_2bit_path)


# =============================================================================
# 2. 通过 ENCODE REST API 自动拉取 8 个核心 RBP 的 GRCh38 eCLIP narrowPeak
# =============================================================================
print("\n=== [2] 通过 ENCODE API 拉取核心 RBP eCLIP (GRCh38 narrowPeak) ===")
rbp_peak_files = {}
for rbp in TARGET_RBPS:
    dst = os.path.join(DATA_DIR, f"eclip_{rbp}.bed.gz")
    if os.path.exists(dst) and os.path.getsize(dst) > 500:
        rbp_peak_files[rbp] = dst
        print(f"  [缓存] {rbp} eCLIP")
        continue
    q_url = (
        f"https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
        f"&assembly=GRCh38&status=released&assay_title=eCLIP&target.label={rbp}"
        f"&output_type=peaks&limit=10&format=json"
    )
    try:
        res = fetch_json(q_url)
        files = res.get("@graph", [])
        # 优先选合并重复的 IDR / 1,2 合并峰
        chosen = None
        for fobj in files:
            reps = fobj.get("biological_replicates", [])
            if len(reps) >= 2:
                chosen = fobj
                break
        if chosen is None and files:
            chosen = files[0]
        if chosen is not None:
            href = "https://www.encodeproject.org" + chosen["href"]
            download(href, dst)
            rbp_peak_files[rbp] = dst
        else:
            print(f"  [跳过] 未找到 {rbp} 的 GRCh38 eCLIP narrowPeak")
    except Exception as e:
        print(f"  [警告] 拉取 {rbp} 失败: {e}")

active_rbps = [r for r in TARGET_RBPS if r in rbp_peak_files]
print(f"成功获取 {len(active_rbps)}/{len(TARGET_RBPS)} 个 RBP eCLIP: {active_rbps}")


# =============================================================================
# 3. 建立 RBP eCLIP 区间快速索引（按 chr + strand 排序，供二分查找重叠）
# =============================================================================
print("\n=== [3] 解析 eCLIP 结合峰区间索引 ===")
rbp_intervals = {}  # rbp -> {(chrom, strand): (starts_sorted, ends_sorted)}
for rbp in active_rbps:
    tmp = defaultdict(list)
    with gzip.open(rbp_peak_files[rbp], "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            cols = line.strip().split("\t")
            if len(cols) < 6:
                continue
            ch, st, en, strand = cols[0], int(cols[1]), int(cols[2]), cols[5]
            if not ch.startswith("chr"):
                ch = "chr" + ch
            tmp[(ch, strand)].append((st, en))
    idx_map = {}
    total_peaks = 0
    for key, ivs in tmp.items():
        ivs.sort()
        idx_map[key] = (np.array([x[0] for x in ivs], dtype=np.int64),
                        np.array([x[1] for x in ivs], dtype=np.int64))
        total_peaks += len(ivs)
    rbp_intervals[rbp] = idx_map
    print(f"  {rbp:<8}: {total_peaks:,} 个 eCLIP 峰")


def has_overlap(idx_map, chrom: str, strand: str, q_start: int, q_end: int) -> int:
    pair = idx_map.get((chrom, strand))
    if pair is None:
        return 0
    starts, ends = pair
    # 找到所有 start < q_end 的峰，检查附近峰的 end > q_start
    pos = int(np.searchsorted(starts, q_end, side="left"))
    # 向左检查最多 8 个邻近峰（eCLIP 峰很短且按 start 排序）
    for j in range(max(0, pos - 8), pos):
        if ends[j] > q_start:
            return 1
    return 0


# =============================================================================
# 4. 解析 PolyASite 2.0 真实 3'UTR (TE) 位点 + 提取 hg38 256nt 序列 + 标注 eCLIP 标签
#    PolyASite 2.0 BED 列格式:
#      0:chr, 1:start, 2:end, 3:cluster_id, 4:tpm, 5:strand, 6:rep_site,
#      7:frac_samples, 8:nr_prots, 9:annotation (TE=terminal exon / 3'UTR), 10:gene_name, 11:signals
# =============================================================================
print("\n=== [4] 构建真实人类 3'UTR 多任务基准集 (按染色体严格划分) ===")
tb = py2bit.open(hg38_2bit_path)
valid_chroms = set(tb.chroms().keys())
train_chroms = {f"chr{i}" for i in range(1, 18)}
val_chroms = {"chr18", "chr19"}
test_chroms = {"chr20", "chr21", "chr22"}

splits = {
    "train": {"seq": [], "tpm": [], "rbp": [], "meta": []},
    "val":   {"seq": [], "tpm": [], "rbp": [], "meta": []},
    "test":  {"seq": [], "tpm": [], "rbp": [], "meta": []},
}

t0 = time.time()
total_te = 0
with gzip.open(polyasite_path, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"):
            continue
        cols = line.strip().split("\t")
        if len(cols) < 10:
            continue
        # 只保留真实 3'UTR / 末端外显子 (TE) 位点，保证机制纯净
        if cols[9] != "TE":
            continue
        ch = cols[0] if cols[0].startswith("chr") else ("chr" + cols[0])
        if ch not in valid_chroms:
            continue
        if ch in train_chroms:
            sp = "train"
        elif ch in val_chroms:
            sp = "val"
        elif ch in test_chroms:
            sp = "test"
        else:
            continue

        strand = cols[5]
        # PolyASite 2.0 cols[3] 格式为 "chr:rep_site:strand"，如 "1:16442:+"
        try:
            rep_site = int(cols[3].split(":")[1])
        except Exception:
            rep_site = (int(cols[1]) + int(cols[2])) // 2
        tpm = float(cols[4])
        # 过滤极低噪音位点 (TPM < 0.5)
        if tpm < 0.5:
            continue

        s_start = rep_site - HALF
        s_end = rep_site + HALF
        if s_start < 0 or s_end > tb.chroms()[ch]:
            continue

        raw_dna = tb.sequence(ch, s_start, s_end).upper()
        if len(raw_dna) != SEQ_LEN or "N" in raw_dna:
            continue
        if strand == "-":
            raw_dna = raw_dna.translate(COMP)[::-1]

        seq_arr = BASE_LUT[np.frombuffer(raw_dna.encode("ascii"), dtype=np.uint8)]
        rbp_vec = [has_overlap(rbp_intervals[r], ch, strand, s_start, s_end) for r in active_rbps]

        splits[sp]["seq"].append(seq_arr)
        splits[sp]["tpm"].append(np.log1p(tpm))
        splits[sp]["rbp"].append(rbp_vec)
        total_te += 1

tb.close()
print(f"提取完成: 共 {total_te:,} 个高置信真实人类 3'UTR poly(A) 位点 (TPM >= 0.5), 耗时 {time.time()-t0:.1f}s")

for sp in ("train", "val", "test"):
    X = np.stack(splits[sp]["seq"]).astype(np.uint8)
    y_tpm = np.array(splits[sp]["tpm"], dtype=np.float32)
    y_rbp = np.array(splits[sp]["rbp"], dtype=np.float32)
    out_p = os.path.join(PROC_DIR, f"polyasite_eclip_{sp}.npz")
    np.savez_compressed(out_p, X=X, y_tpm=y_tpm, y_rbp=y_rbp, rbps=np.array(active_rbps))
    pos_rates = ", ".join(f"{r}:{y_rbp[:,i].mean():.1%}" for i, r in enumerate(active_rbps))
    print(f"  [{sp:<5}] N={len(X):>6,} | log1p(TPM) 均值={y_tpm.mean():.2f} | eCLIP阳性率: {pos_rates}")

print(f"\n>>> 标准真实公开数据集已全部构建完成，保存至 {PROC_DIR}")
