#!/usr/bin/env python3
"""
Step 1 Data Engineering: fetch public datasets and construct a chromosome-split multi-task 3'UTR benchmark
  1. PolyASite 2.0 (GRCh38.96) human poly(A) site clusters (TE/3'UTR regions + TPM expression)
  2. ENCODE REST API automated lookup and download of GRCh38 IDR narrowPeak eCLIP data for core APA/RBPs
  3. UCSC hg38.2bit extraction of exact strand-specific 256 nt RNA sequences (centered on PAS sites)
  4. Strict chromosome split: chr1-17 train / chr18-19 val / chr20-22 test -> saved as compressed npz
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
        print(f"  [Cache] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)")
        return
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "immuno-apa-design/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  [Downloaded] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB, {time.time()-t0:.1f}s)")


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "immuno-apa-design/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


# =============================================================================
# 1. Download PolyASite 2.0 GRCh38.96 + UCSC hg38.2bit
# =============================================================================
print("=== [1] Downloading PolyASite 2.0 (GRCh38.96) and UCSC hg38.2bit ===")
polyasite_path = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz")
download("https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz", polyasite_path)

hg38_2bit_path = os.path.join(DATA_DIR, "hg38.2bit")
download("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit", hg38_2bit_path)


# =============================================================================
# 2. Fetch GRCh38 eCLIP narrowPeak files for 8 core RBPs via ENCODE REST API
# =============================================================================
print("\n=== [2] Fetching core RBP eCLIP (GRCh38 narrowPeak) via ENCODE API ===")
rbp_peak_files = {}
for rbp in TARGET_RBPS:
    dst = os.path.join(DATA_DIR, f"eclip_{rbp}.bed.gz")
    if os.path.exists(dst) and os.path.getsize(dst) > 500:
        rbp_peak_files[rbp] = dst
        print(f"  [Cache] {rbp} eCLIP")
        continue
    q_url = (
        f"https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
        f"&assembly=GRCh38&status=released&assay_title=eCLIP&target.label={rbp}"
        f"&output_type=peaks&limit=10&format=json"
    )
    try:
        res = fetch_json(q_url)
        files = res.get("@graph", [])
        # Prefer merged-replicate IDR / rep 1,2 combined peaks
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
            print(f"  [Skip] No GRCh38 eCLIP narrowPeak found for {rbp}")
    except Exception as e:
        print(f"  [Warning] Failed to fetch {rbp}: {e}")

active_rbps = [r for r in TARGET_RBPS if r in rbp_peak_files]
print(f"Fetched {len(active_rbps)}/{len(TARGET_RBPS)} RBP eCLIP tracks: {active_rbps}")


# =============================================================================
# 3. Build fast RBP eCLIP interval index (sorted by chr + strand for binary-search overlap)
# =============================================================================
print("\n=== [3] Parsing eCLIP binding peak interval index ===")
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
    print(f"  {rbp:<8}: {total_peaks:,} eCLIP peaks")


def has_overlap(idx_map, chrom: str, strand: str, q_start: int, q_end: int) -> int:
    pair = idx_map.get((chrom, strand))
    if pair is None:
        return 0
    starts, ends = pair
    # Find peaks with start < q_end and check whether any nearby peak has end > q_start
    pos = int(np.searchsorted(starts, q_end, side="left"))
    # Scan up to 8 preceding peaks (eCLIP peaks are short and sorted by start)
    for j in range(max(0, pos - 8), pos):
        if ends[j] > q_start:
            return 1
    return 0


# =============================================================================
# 4. Parse PolyASite 2.0 3'UTR (TE) sites + extract hg38 256 nt sequences + annotate eCLIP labels
#    PolyASite 2.0 BED column layout:
#      0:chr, 1:start, 2:end, 3:cluster_id, 4:tpm, 5:strand, 6:rep_site,
#      7:frac_samples, 8:nr_prots, 9:annotation (TE=terminal exon / 3'UTR), 10:gene_name, 11:signals
# =============================================================================
print("\n=== [4] Building human 3'UTR multi-task benchmark (strict chromosome split) ===")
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
        # Retain only terminal exon / 3'UTR (TE) sites for mechanistic purity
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
        # PolyASite 2.0 cols[3] has format "chr:rep_site:strand", e.g. "1:16442:+"
        try:
            rep_site = int(cols[3].split(":")[1])
        except Exception:
            rep_site = (int(cols[1]) + int(cols[2])) // 2
        tpm = float(cols[4])
        # Filter ultra-low-expression noise sites (TPM < 0.5)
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
print(f"Extraction complete: {total_te:,} high-confidence human 3'UTR poly(A) sites (TPM >= 0.5) in {time.time()-t0:.1f}s")

for sp in ("train", "val", "test"):
    X = np.stack(splits[sp]["seq"]).astype(np.uint8)
    y_tpm = np.array(splits[sp]["tpm"], dtype=np.float32)
    y_rbp = np.array(splits[sp]["rbp"], dtype=np.float32)
    out_p = os.path.join(PROC_DIR, f"polyasite_eclip_{sp}.npz")
    np.savez_compressed(out_p, X=X, y_tpm=y_tpm, y_rbp=y_rbp, rbps=np.array(active_rbps))
    pos_rates = ", ".join(f"{r}:{y_rbp[:,i].mean():.1%}" for i, r in enumerate(active_rbps))
    print(f"  [{sp:<5}] N={len(X):>6,} | mean log1p(TPM)={y_tpm.mean():.2f} | eCLIP pos rates: {pos_rates}")

print(f"\n>>> All public benchmark datasets built and saved to {PROC_DIR}")
