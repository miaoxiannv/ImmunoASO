#!/usr/bin/env python3
"""Quickly initialize the Colab L4 evaluation environment: create directories and download hg38.2bit + PolyASite 2.0."""
import os
import subprocess
import sys
import time

t0 = time.time()
ROOT = "/content/immuno_apa_design"
for d in ["data_raw", "models", "checkpoints/v2_production", "runs/v2_production", "data/public_benchmarks"]:
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)

# 1. PolyASite 2.0 (tiny, ~15 MB)
bed_dst = os.path.join(ROOT, "data_raw", "atlas.clusters.2.0.GRCh38.96.bed.gz")
if not (os.path.exists(bed_dst) and os.path.getsize(bed_dst) > 100000):
    print("[1] Downloading PolyASite 2.0 GRCh38.96 ...", flush=True)
    subprocess.run(["curl", "-fSL", "--retry", "3", "-o", bed_dst,
                    "https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"], check=True)
print(f"    PolyASite 2.0: {os.path.getsize(bed_dst)/1e6:.2f} MB", flush=True)

# 2. hg38.2bit (~835 MB) — try reliable mirrors
hg_dst = os.path.join(ROOT, "data_raw", "hg38.2bit")
if not (os.path.exists(hg_dst) and os.path.getsize(hg_dst) > 500_000_000):
    mirrors = [
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
        "https://hgdownload.gi.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
        "https://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
        "http://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
    ]
    ok = False
    for u in mirrors:
        print(f"[2] Attempting to download hg38.2bit: {u}", flush=True)
        r = subprocess.run(["wget", "-q", "--tries=2", "--timeout=30", "-O", hg_dst, u])
        if r.returncode == 0 and os.path.exists(hg_dst) and os.path.getsize(hg_dst) > 500_000_000:
            ok = True
            break
    if not ok:
        raise RuntimeError("Failed to download hg38.2bit from all UCSC mirrors")
print(f"    hg38.2bit: {os.path.getsize(hg_dst)/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)
