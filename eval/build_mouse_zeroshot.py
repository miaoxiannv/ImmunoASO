#!/usr/bin/env python3
"""
Step 4A (CPU-only, no torch import to avoid multiprocessing deadlocks):
  1. Download mouse PolyASite 2.0 (GRCm38.96) + UCSC mm10.2bit
  2. Extract high-confidence tandem multi-PAS 3'UTR loci on mouse chr1-chr3 + 12-core parallel RNAplfold structure features
  3. Clone Spidercores/ASOptimizer and inventory empirical wet-lab chemically modified ASO datasets
"""
import gzip
import math
import multiprocessing as mp
import os
import subprocess
import time
import urllib.request
from collections import defaultdict

import numpy as np
import py2bit
import RNA

DATA_DIR = "/content/immuno_apa_design/data_raw"
OUT_DIR = "/content/immuno_apa_design/data_mouse_zeroshot"
EXT_DIR = "/content/immuno_apa_design/external"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(EXT_DIR, exist_ok=True)

SEQ_LEN = 256
HALF = SEQ_LEN // 2
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3
BASES = np.array(list("ACGU"))


def download(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"  [Cached] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "immuno-apa/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  [Downloaded] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)


print("=== [1] Downloading mouse PolyASite 2.0 (GRCm38.96) and UCSC mm10.2bit ===", flush=True)
mm_bed = os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCm38.96.bed.gz")
mm_2bit = os.path.join(DATA_DIR, "mm10.2bit")
download("https://polyasite.unibas.ch/download/atlas/2.0/GRCm38.96/atlas.clusters.2.0.GRCm38.96.bed.gz", mm_bed)
download("https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit", mm_2bit)


print("\n=== [2] Building mouse chr1-chr3 tandem multi-PAS 3'UTR zero-shot test set ===", flush=True)
t0 = time.time()
target_chroms = {"chr1", "chr2", "chr3"}
tb = py2bit.open(mm_2bit)
chrom_sizes = tb.chroms()

strand_sites = defaultdict(list)
with gzip.open(mm_bed, "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"):
            continue
        cols = line.strip().split("\t")
        if len(cols) < 10 or cols[9] != "TE":
            continue
        ch = cols[0] if cols[0].startswith("chr") else ("chr" + cols[0])
        if ch not in target_chroms:
            continue
        try:
            rep = int(cols[3].split(":")[1])
        except Exception:
            rep = (int(cols[1]) + int(cols[2])) // 2
        tpm = float(cols[4])
        if tpm <= 0.0:
            continue
        strand_sites[(ch, cols[5])].append((rep, tpm))

X_all, geom_all, pau_all, lens_all = [], [], [], []
for (ch, strand), items in strand_sites.items():
    items.sort(key=lambda x: x[0])
    loci, cur = [], [items[0]]
    for rep, tpm in items[1:]:
        if rep - cur[-1][0] <= 5000:
            cur.append((rep, tpm))
        else:
            loci.append(cur); cur = [(rep, tpm)]
    loci.append(cur)

    for locus in loci:
        if len(locus) < 2:
            continue
        tot_tpm = sum(x[1] for x in locus)
        if tot_tpm < 5.0:
            continue
        locus.sort(key=lambda x: x[0], reverse=(strand == "-"))
        valid = []
        for rep, tpm in locus:
            st, en = rep - HALF, rep + HALF
            if st < 0 or en > chrom_sizes.get(ch, 0):
                continue
            s = tb.sequence(ch, st, en).upper()
            if len(s) != SEQ_LEN or "N" in s:
                continue
            if strand == "-":
                s = s.translate(COMP)[::-1]
            arr = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
            valid.append((arr, rep, tpm / tot_tpm))
        if len(valid) < 2:
            continue
        if len(valid) > 24:
            top_k = sorted(np.argsort([v[2] for v in valid])[-24:])
            valid = [valid[k] for k in top_k]
        M = len(valid)
        p_arr = np.array([v[2] for v in valid], dtype=np.float32)
        p_arr = p_arr / p_arr.sum()
        c0 = valid[0][1]
        rc = [abs(v[1] - c0) for v in valid]
        span = max(rc[-1] - rc[0], 1)
        g = np.zeros((M, 6), dtype=np.float32)
        for k in range(M):
            dp = (rc[k] - rc[k - 1]) if k > 0 else 0
            dn = (rc[k + 1] - rc[k]) if k < M - 1 else 0
            g[k] = [(rc[k] - rc[0]) / span, 1.0 if k == 0 else 0.0, 1.0 if k == M - 1 else 0.0,
                    math.log1p(dp) / 10.0, math.log1p(dn) / 10.0, math.log(M) / 3.0]
        X_all.append(np.stack([v[0] for v in valid]))
        geom_all.append(g)
        pau_all.append(p_arr)
        lens_all.append(M)

tb.close()
X_cat = np.concatenate(X_all, axis=0).astype(np.uint8)
G_cat = np.concatenate(geom_all, axis=0).astype(np.float32)
Y_cat = np.concatenate(pau_all, axis=0).astype(np.float32)
L_arr = np.array(lens_all, dtype=np.int32)
print(f"Mouse zero-shot dataset built: {len(L_arr):,} multi-PAS loci ({len(X_cat):,} sites, {time.time()-t0:.1f}s)", flush=True)


def _fold_batch(X_chunk: np.ndarray) -> np.ndarray:
    M, L = X_chunk.shape
    out = np.zeros((M, L, 2), dtype=np.float16)
    for i in range(M):
        seq = "".join(BASES[X_chunk[i]])
        up = RNA.pfl_fold_up(seq, 4, 80, 60)
        for j in range(1, L + 1):
            out[i, j - 1, 0] = up[j][1]
            out[i, j - 1, 1] = up[j][4] if j >= 4 else up[j][1]
    return out


t_f = time.time()
n_w = min(12, os.cpu_count() or 4)
with mp.Pool(n_w) as pool:
    S_cat = np.concatenate(pool.map(_fold_batch, np.array_split(X_cat, n_w * 4)), axis=0)
print(f"Mouse RNAplfold (12-core parallel) done: {S_cat.shape} ({time.time()-t_f:.1f}s)", flush=True)

np.savez_compressed(os.path.join(OUT_DIR, "mouse_chr1_3_zeroshot.npz"),
                    X=X_cat, S=S_cat, geom=G_cat, pau=Y_cat, lens=L_arr)


print("\n=== [3] Cloning Spidercores/ASOptimizer and inventorying wet-lab chemically modified ASO datasets ===", flush=True)
aso_repo = os.path.join(EXT_DIR, "ASOptimizer")
if not os.path.exists(aso_repo):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Spidercores/ASOptimizer.git", aso_repo], check=True)
for root, _, files in os.walk(aso_repo):
    if ".git" in root:
        continue
    for fn in sorted(files):
        if fn.endswith((".csv", ".tsv", ".xlsx", ".json", ".txt")):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, aso_repo)
            sz = os.path.getsize(fp) / 1024
            print(f"  [ASOptimizer] {rel:<50} ({sz:7.1f} KB)", flush=True)
            if fn.endswith(".csv") and sz < 2000:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    hdr = f.readline().strip()
                    n_lines = sum(1 for _ in f)
                print(f"      -> rows={n_lines:,} | header: {hdr[:120]}", flush=True)
