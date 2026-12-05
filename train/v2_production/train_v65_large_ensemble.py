#!/usr/bin/env python3
"""
ImmunoASO-v5.0: 8-Channel (DNA + GENCODE + Vertebrate PhastCons 100-way/60-way)
                + Dual-Species 17.8k Loci + 2-Seed/3-Model Ensemble + 5-Shift TTA
=================================================================================
100% public standard data, strict zero-leakage (Human chr20-22 & Mouse chr17-19 100% unseen across both tasks):
  - Ch 0..3 : 16,384-nt raw DNA sequence (A, C, G, T)
  - Ch 4..6 : GENCODE v46 / vM25 gene-structure tracks (is_exon, is_CDS, is_UTR)
  - Ch 7    : UCSC Vertebrate PhastCons 100-way (Human) / 60-way (Mouse) continuous evolutionary conservation score [0, 1]
  - Ensemble: v5.0-Seed42 (8ch) + v5.0-Seed2026 (8ch) + pretrained v4.5 (7ch) 3-model x 5-Shift TTA.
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

for mod, pkg in [("py2bit", "py2bit")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
import py2bit

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)
ImmunoASOv4 = _v4m.ImmunoASOv4

DATA_DIR = ROOT / "data_raw"
ECLIP_DIR = DATA_DIR / "encode_eclip_all"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v65_large_ensemble"
for d in (DATA_DIR, ECLIP_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_flash_sdp"):
    # PyTorch 2.0 FlashAttention v1 asserts is_sm80 on RTX 4090/4090D (sm_89); use mem-efficient SDPA instead!
    if torch.cuda.get_device_capability() == (8, 9):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
AMP_DTYPE = torch.bfloat16 if major_cc >= 8 else torch.float16
scaler = torch.cuda.amp.GradScaler(enabled=(AMP_DTYPE == torch.float16))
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

print(f"=== [ImmunoASO-v6.5-Large: d640-L10 10-Ch RNA-Struct + 3-Gen Ensemble] GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | AMP={AMP_DTYPE} ===", flush=True)


def ensure_file(dst: Path, urls, min_bytes: int = 100000):
    if dst.exists() and dst.stat().st_size >= min_bytes:
        print(f"  [ready] {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    for attempt in range(4):
        for u in urls:
            print(f"  [download] {dst.name} <- {u} (try {attempt+1}/4)", flush=True)
            r = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", "--max-time", "600", "-o", str(dst), u])
            if r.returncode == 60:
                print(f"  [download] Container CA certificate chain missing (curl 60), retrying {dst.name} with -k ...", flush=True)
                r = subprocess.run(["curl", "-fsSLk", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", "--max-time", "600", "-o", str(dst), u])
            if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
                print(f"  [downloaded] {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
                return
        time.sleep(5)
    raise RuntimeError(f"Failed to download {dst}")


PACK_PATH = DATA_DIR / "v5_loci_pack.pkl.gz"
if PACK_PATH.exists() and PACK_PATH.stat().st_size > 5_000_000:
    import pickle
    # NumPy 2.x -> 1.x pickle compatibility shim (numpy._core -> numpy.core)
    if "numpy._core" not in sys.modules:
        import numpy.core as _nc
        sys.modules["numpy._core"] = _nc
        for _sub in ("multiarray", "numeric", "_multiarray_umath", "umath"):
            if hasattr(_nc, _sub):
                sys.modules[f"numpy._core.{_sub}"] = getattr(_nc, _sub)
    t_pk = time.time()
    print(f"\n=== [1-2] Detected pre-packed dual-species 8-channel dataset: {PACK_PATH.name} ({PACK_PATH.stat().st_size/1e6:.1f} MB) ===", flush=True)
    with gzip.open(PACK_PATH, "rb") as _pf:
        _pack = pickle.load(_pf)
    RBP_NAMES = _pack["RBP_NAMES"]
    N_RBPS = len(RBP_NAMES)
    hu_all = _pack["hu_all"]
    mm_all = _pack["mm_all"]
    del _pack
    hu_tr = [x for x in hu_all if x["chrom"] in HU_TRAIN]
    hu_va = [x for x in hu_all if x["chrom"] in HU_VAL]
    hu_te = [x for x in hu_all if x["chrom"] in HU_TEST]
    mm_tr = [x for x in mm_all if x["chrom"] in MM_TRAIN]
    mm_te = [x for x in mm_all if x["chrom"] in MM_TEST]
    tr_combined = hu_tr + mm_tr
    print(f"  [fast load] {N_RBPS} RBPs | Human: Train={len(hu_tr):,} Val={len(hu_va):,} Test={len(hu_te):,} | "
          f"Mouse: Train={len(mm_tr):,} Test={len(mm_te):,} | Joint={len(tr_combined):,} ({time.time()-t_pk:.1f}s)", flush=True)
else:
    hg_2bit = DATA_DIR / "hg38.2bit"
    mm_2bit = DATA_DIR / "mm10.2bit"
    hu_bed = DATA_DIR / "atlas.clusters.2.0.GRCh38.96.bed.gz"
    mm_bed = DATA_DIR / "atlas.clusters.2.0.GRCm38.96.bed.gz"
    hu_gtf = DATA_DIR / "gencode.v46.basic.annotation.gtf.gz"
    mm_gtf = DATA_DIR / "gencode.vM25.basic.annotation.gtf.gz"
    hu_pc = DATA_DIR / "phastConsElements100way_hg38.txt.gz"
    mm_pc = DATA_DIR / "phastConsElements60way_mm10.txt.gz"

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
    ensure_file(hu_gtf, ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz"], 10_000_000)
    ensure_file(mm_gtf, ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.basic.annotation.gtf.gz"], 10_000_000)
    ensure_file(hu_pc, [
        "https://hgdownload.gi.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz",
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz",
    ], 10_000_000)
    ensure_file(mm_pc, [
        "https://hgdownload.gi.ucsc.edu/goldenPath/mm10/database/phastConsElements60way.txt.gz",
        "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/database/phastConsElements60way.txt.gz",
    ], 10_000_000)


    # =============================================================================
    # [1] Parse GENCODE structural tracks + UCSC PhastCons vertebrate conservation tracks
    # =============================================================================
    def parse_gencode_intervals(gtf_gz: Path, allowed_chroms: set):
        t0 = time.time()
        raw = defaultdict(list)
        FMAP = {"exon": 0, "CDS": 1, "UTR": 2}
        with gzip.open(gtf_gz, "rt", encoding="ascii", errors="ignore") as f:
            for line in f:
                if not line or line[0] == "#": continue
                c = line.split("\t", 8)
                if len(c) < 7 or c[2] not in FMAP: continue
                if c[0] not in allowed_chroms: continue
                raw[(c[0], c[6], FMAP[c[2]])].append((int(c[3]) - 1, int(c[4])))
        merged, starts = {}, {}
        for key, ivs in raw.items():
            ivs.sort()
            out = [ivs[0]]
            for s, e in ivs[1:]:
                if s <= out[-1][1]:
                    if e > out[-1][1]: out[-1] = (out[-1][0], e)
                else:
                    out.append((s, e))
            merged[key] = out
            starts[key] = [x[0] for x in out]
        print(f"  [GENCODE] {gtf_gz.name} ({time.time()-t0:.1f}s)", flush=True)
        return merged, starts


    def parse_phastcons_elements(txt_gz: Path, allowed_chroms: set):
        """UCSC phastConsElements: bin(0) chrom(1) start(2) end(3) name(4) score(5: 0..1000)"""
        t0 = time.time()
        by_ch = defaultdict(list)
        with gzip.open(txt_gz, "rt", encoding="ascii", errors="ignore") as f:
            for line in f:
                c = line.split("\t")
                if len(c) < 6: continue
                ch = c[1]
                if ch not in allowed_chroms: continue
                by_ch[ch].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
        starts = {}
        for ch in list(by_ch.keys()):
            by_ch[ch].sort(key=lambda x: x[0])
            starts[ch] = [x[0] for x in by_ch[ch]]
        print(f"  [PhastCons] {txt_gz.name}: {sum(len(v) for v in by_ch.values()):,} conserved elements ({time.time()-t0:.1f}s)", flush=True)
        return by_ch, starts


    hu_gtf_iv, hu_gtf_st = parse_gencode_intervals(hu_gtf, ALL_HU)
    mm_gtf_iv, mm_gtf_st = parse_gencode_intervals(mm_gtf, ALL_MM)
    hu_pc_iv, hu_pc_st = parse_phastcons_elements(hu_pc, ALL_HU)
    mm_pc_iv, mm_pc_st = parse_phastcons_elements(mm_pc, ALL_MM)

    # Load ENCODE 126-RBP eCLIP peaks (concurrently fetch in ~20s if uncached on a fresh VM)
    if len(list(ECLIP_DIR.glob("*.bed.gz"))) < 100:
        import concurrent.futures, ssl, urllib.request
        t_dl = time.time()
        print("  [ENCODE eCLIP] No local cache on fresh instance, concurrently fetching GRCh38 eCLIP peaks ...", flush=True)
        q_url = (
            "https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
            "&assembly=GRCh38&status=released&assay_title=eCLIP&output_type=peaks"
            "&field=href&field=biological_replicates&field=target.label&limit=all&format=json"
        )
        req = urllib.request.Request(q_url, headers={"Accept": "application/json", "User-Agent": "immuno-apa/5.0"})
        ssl_ctx = None
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                res_e = json.loads(r.read().decode("utf-8"))
        except Exception:
            ssl_ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as r:
                res_e = json.loads(r.read().decode("utf-8"))
        by_rbp = defaultdict(list)
        for fobj in res_e.get("@graph", []):
            tgt = fobj.get("target", {})
            lbl = tgt.get("label") if isinstance(tgt, dict) else None
            if lbl and "href" in fobj:
                by_rbp[lbl].append((len(fobj.get("biological_replicates", [])), fobj["href"]))
        sel = [(lbl, "https://www.encodeproject.org" + sorted(v, key=lambda x: -x[0])[0][1]) for lbl, v in sorted(by_rbp.items())]

        def _dl_e(item):
            lbl, url = item
            dst = ECLIP_DIR / f"{lbl}.bed.gz"
            if dst.exists() and dst.stat().st_size > 200: return
            try:
                rq = urllib.request.Request(url, headers={"User-Agent": "immuno-apa/5.0"})
                with urllib.request.urlopen(rq, timeout=30, context=ssl_ctx) as resp, open(dst, "wb") as f:
                    f.write(resp.read())
            except Exception:
                pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(_dl_e, sel))
        print(f"  [ENCODE eCLIP] Download complete ({time.time()-t_dl:.1f}s)", flush=True)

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
    print(f"  [ENCODE eCLIP] {N_RBPS} RBPs ready", flush=True)


    # =============================================================================
    # [2] Build dual-species 8-channel (DNA + GENCODE + PhastCons) locus dataset
    # =============================================================================
    def extract_gtf_spans(iv_dict, st_dict, ch, sd, s0, e0, full_len):
        spans = []
        for fid in (0, 1, 2):
            ivs = iv_dict.get((ch, sd, fid))
            if not ivs: continue
            sts = st_dict[(ch, sd, fid)]
            lo = max(0, bisect.bisect_left(sts, s0) - 1)
            hi = bisect.bisect_right(sts, e0)
            for a, b in ivs[lo:hi]:
                if b <= s0 or a >= e0: continue
                rs, re = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
                if re > rs: spans.append((fid, rs, re))
        return spans


    def extract_pc_spans(pc_iv, pc_st, ch, sd, s0, e0, full_len):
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


    def build_16kb_loci_v5(bed_gz, twobit_path, allowed_chroms, gtf_iv, gtf_st, pc_iv, pc_st, with_eclip=False, min_tpm=0.05):
        by_cs = defaultdict(list)
        with gzip.open(bed_gz, "rt", encoding="ascii", errors="ignore") as f:
            for line in f:
                if not line or line.startswith("#"): continue
                c = line.rstrip("\n").split("\t")
                if len(c) < 10 or c[9] != "TE": continue
                ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
                if ch not in allowed_chroms: continue
                rep = int(c[3].split(":")[1]); tpm = float(c[4])
                if tpm < min_tpm: continue
                by_cs[(ch, c[5])].append((rep, tpm))

        tb = py2bit.open(str(twobit_path))
        clens = tb.chroms()
        PAD_EXTRA = MAX_SHIFT_BINS * BIN_SIZE
        FULL_LEN = SEQ_LEN + 2 * PAD_EXTRA
        n_full_bins = FULL_LEN // BIN_SIZE
        records = []

        for (ch, sd), sites in sorted(by_cs.items()):
            sites.sort(key=lambda x: x[0])
            loci, cur = [], [sites[0]]
            for it in sites[1:]:
                if it[0] - cur[-1][0] <= 5000: cur.append(it)
                else: loci.append(cur); cur = [it]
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
                if c_max - c_min > SEQ_LEN - 2048: continue
                mid = (c_min + c_max) // 2
                s0, e0 = mid - HALF - PAD_EXTRA, mid + HALF + PAD_EXTRA
                if s0 < 0 or e0 > clens.get(ch, 0): continue

                raw = tb.sequence(ch, s0, e0).upper()
                if len(raw) != FULL_LEN or raw.count("N") > 200: continue
                if sd == "-": raw = raw.translate(COMP)[::-1]
                seq_u8 = BASE_LUT[np.frombuffer(raw.encode("ascii"), dtype=np.uint8)]

                loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
                rel_bins, paus, tpms = [], [], []
                for rep, tpm in loc_sorted:
                    rel_pos = (rep - (mid - HALF)) if sd == "+" else ((mid + HALF - 1) - rep)
                    rel_bins.append(int(np.clip(rel_pos // BIN_SIZE, 0, N_BINS - 1)))
                    paus.append(tpm / tot_tpm); tpms.append(tpm)

                gtf_spans = extract_gtf_spans(gtf_iv, gtf_st, ch, sd, s0, e0, FULL_LEN)
                pc_spans = extract_pc_spans(pc_iv, pc_st, ch, sd, s0, e0, FULL_LEN)

                rbp_spans = []
                if with_eclip and pk_list:
                    lo = bisect.bisect_left(pk_st, s0 - 2000)
                    hi = bisect.bisect_right(pk_st, e0)
                    for ps, pe, ri in pk_list[lo:hi]:
                        if pe <= s0 or ps >= e0: continue
                        rs, re = (max(0, ps - s0), min(FULL_LEN, pe - s0)) if sd == "+" else (max(0, e0 - pe), min(FULL_LEN, e0 - ps))
                        bs = rs // BIN_SIZE; be = max(bs + 1, min(n_full_bins, (re + BIN_SIZE - 1) // BIN_SIZE))
                        rbp_spans.append((ri, bs, be))

                records.append({
                    "chrom": ch, "strand": sd, "has_rbp": with_eclip,
                    "seq_u8": seq_u8, "gtf_spans": gtf_spans, "pc_spans": pc_spans,
                    "pas_bins": np.array(rel_bins, dtype=np.int32),
                    "paus": np.array(paus, dtype=np.float32),
                    "tpms": np.array(tpms, dtype=np.float32),
                    "tot_tpm": float(tot_tpm), "rbp_spans": rbp_spans,
                })
        tb.close()
        return records


    t1 = time.time()
    print("\n=== [2] Building dual-species 8-channel (DNA + GENCODE + PhastCons) dataset ===", flush=True)
    hu_all = build_16kb_loci_v5(hu_bed, hg_2bit, ALL_HU, hu_gtf_iv, hu_gtf_st, hu_pc_iv, hu_pc_st, with_eclip=True)
    mm_all = build_16kb_loci_v5(mm_bed, mm_2bit, ALL_MM, mm_gtf_iv, mm_gtf_st, mm_pc_iv, mm_pc_st, with_eclip=False)

    hu_tr = [x for x in hu_all if x["chrom"] in HU_TRAIN]
    hu_va = [x for x in hu_all if x["chrom"] in HU_VAL]
    hu_te = [x for x in hu_all if x["chrom"] in HU_TEST]
    mm_tr = [x for x in mm_all if x["chrom"] in MM_TRAIN]
    mm_te = [x for x in mm_all if x["chrom"] in MM_TEST]
    tr_combined = hu_tr + mm_tr
    print(f"  Human: Train={len(hu_tr):,} | Val={len(hu_va):,} | Test(chr20-22)={len(hu_te):,}", flush=True)
    print(f"  Mouse: Train={len(mm_tr):,} | Test(chr17-19)={len(mm_te):,} | Joint={len(tr_combined):,} ({time.time()-t1:.1f}s)", flush=True)


# =============================================================================
# [3] 8-Channel Dataset, Loss & TTA Evaluator
# =============================================================================

# Turner 2004 RNA Nearest-Neighbor stacking stability (-dG37 in kcal/mol, normalized to [0, 1])
# Base indices: 0=A, 1=C, 2=G, 3=U/T, 4=N
_NN_DG = np.zeros((5, 5), dtype=np.float32)
_NN_DG[0, 0] = 0.93; _NN_DG[0, 1] = 2.24; _NN_DG[0, 2] = 2.08; _NN_DG[0, 3] = 1.10
_NN_DG[1, 0] = 2.11; _NN_DG[1, 1] = 3.26; _NN_DG[1, 2] = 2.36; _NN_DG[1, 3] = 2.08
_NN_DG[2, 0] = 2.35; _NN_DG[2, 1] = 3.42; _NN_DG[2, 2] = 3.26; _NN_DG[2, 3] = 2.24
_NN_DG[3, 0] = 1.33; _NN_DG[3, 1] = 2.35; _NN_DG[3, 2] = 2.11; _NN_DG[3, 3] = 0.93
_NN_DG /= 3.42  # normalize to [0, 1]

# Watson-Crick + GU wobble pairing matrix (A-U=0.67, G-C=1.0, G-U=0.33)
_PAIR_W = np.zeros((5, 5), dtype=np.float32)
_PAIR_W[0, 3] = 0.67; _PAIR_W[3, 0] = 0.67
_PAIR_W[1, 2] = 1.00; _PAIR_W[2, 1] = 1.00
_PAIR_W[2, 3] = 0.33; _PAIR_W[3, 2] = 0.33

_HAIRPIN_SPANS = (7, 9, 11, 13, 17, 21, 27, 35)


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    cs = np.empty(len(arr) + 2 * pad + 1, dtype=np.float32)
    cs[0] = 0.0
    padded = np.pad(arr, (pad, pad), mode="edge")
    np.cumsum(padded, out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def compute_rna_struct_tracks(seq_u8: np.ndarray):
    """Fast biophysical RNA structure tracks (UCSD Yeo / UCLA 3D-ASO inspired):
    - ch8: Local Hairpin/Stem self-pairing propensity (high=stem/locked, low=accessible loop)
    - ch9: Local Turner NN thermodynamic stacking stability (31-nt window, [0, 1])
    """
    L = len(seq_u8)
    # Ch 9: Turner nearest-neighbor base stacking stability (31-nt local window)
    nn = np.empty(L, dtype=np.float32)
    nn[:-1] = _NN_DG[seq_u8[:-1], seq_u8[1:]]
    nn[-1] = nn[-2]
    ch9 = _moving_avg(nn, 31)

    # Ch 8: Max local stem-forming self-pairing across biologically relevant hairpin spans
    ch8 = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        pw = _PAIR_W[seq_u8[:-d], seq_u8[d:]]
        sm = _moving_avg(pw, 5)
        np.maximum(ch8[:-d], sm, out=ch8[:-d])
        np.maximum(ch8[d:], sm, out=ch8[d:])
    return ch8, ch9

G_OFF = np.arange(-3, 4, dtype=np.int32)
G_KER = np.exp(-0.5 * (G_OFF / 1.0) ** 2).astype(np.float32)
G_KER /= G_KER.sum()


class LocusV5DS(Dataset):
    def __init__(self, records, n_ch: int = 8, augment: bool = False, fixed_shift_bins: int = 0):
        self.records = records
        self.n_ch = n_ch
        self.augment = augment
        self.fixed_shift_bins = fixed_shift_bins

    def __len__(self): return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        shift_bins = int(np.random.randint(-MAX_SHIFT_BINS, MAX_SHIFT_BINS + 1)) if self.augment else self.fixed_shift_bins
        start_bp = (MAX_SHIFT_BINS + shift_bins) * BIN_SIZE
        end_bp = start_bp + SEQ_LEN
        seq = rec["seq_u8"][start_bp:end_bp]

        x = np.zeros((self.n_ch, SEQ_LEN), dtype=np.float32)
        for b in range(4):
            x[b] = (seq == b)
        for fid, rs, re in rec["gtf_spans"]:
            if re <= start_bp or rs >= end_bp: continue
            x[4 + fid, max(0, rs - start_bp) : min(SEQ_LEN, re - start_bp)] = 1.0
        if self.n_ch >= 8:
            for rs, re, sc in rec["pc_spans"]:
                if re <= start_bp or rs >= end_bp: continue
                x[7, max(0, rs - start_bp) : min(SEQ_LEN, re - start_bp)] = sc
        if self.n_ch >= 10:
            ch8, ch9 = compute_rna_struct_tracks(seq)
            x[8] = ch8
            x[9] = ch9

        y_prof = np.zeros(N_BINS, dtype=np.float32)
        shifted_bins = []
        for b_idx, pau in zip(rec["pas_bins"], rec["paus"]):
            nb = int(np.clip(int(b_idx) - shift_bins, 0, N_BINS - 1))
            shifted_bins.append(nb)
            for off, w in zip(G_OFF, G_KER):
                pos = nb + int(off)
                if 0 <= pos < N_BINS: y_prof[pos] += pau * w
        s = y_prof.sum()
        if s > 0: y_prof /= s

        y_rbp = np.zeros((N_RBPS, N_BINS), dtype=np.float32)
        if rec["has_rbp"]:
            base_bin = MAX_SHIFT_BINS + shift_bins
            for ri, bs, be in rec["rbp_spans"]:
                ns, ne = max(0, bs - base_bin), min(N_BINS, be - base_bin)
                if ne > ns: y_rbp[ri, ns:ne] = 1.0

        return (
            torch.from_numpy(x), torch.from_numpy(y_prof),
            torch.tensor(math.log1p(rec["tot_tpm"]), dtype=torch.float32),
            torch.from_numpy(y_rbp), torch.tensor(1.0 if rec["has_rbp"] else 0.0, dtype=torch.float32),
            np.array(shifted_bins, dtype=np.int32), rec["paus"],
        )


def collate_v5(batch):
    return (
        torch.stack([b[0] for b in batch], 0), torch.stack([b[1] for b in batch], 0),
        torch.stack([b[2] for b in batch], 0), torch.stack([b[3] for b in batch], 0),
        torch.stack([b[4] for b in batch], 0), [b[5] for b in batch], [b[6] for b in batch],
    )


def compute_direct_pau_loss(apa_logits, bins_list, paus_list):
    probs = F.softmax(apa_logits.float(), dim=-1)
    losses = []
    for b, (b_arr, y_arr) in enumerate(zip(bins_list, paus_list)):
        masses = [probs[b, max(0, int(bi) - 3):min(N_BINS, int(bi) + 4)].sum() for bi in b_arr]
        m_vec = torch.stack(masses).clamp_min(1e-7)
        p_hat = m_vec / m_vec.sum()
        y_t = torch.from_numpy(y_arr).to(apa_logits.device).clamp_min(1e-7)
        y_t = y_t / y_t.sum()
        kl = (y_t * (torch.log(y_t) - torch.log(p_hat.clamp_min(1e-7)))).sum()
        losses.append(kl + 0.5 * F.l1_loss(p_hat, y_t))
    return torch.stack(losses).mean()


@torch.no_grad()
def predict_profiles_tta(model, records, n_ch: int = 8, tta_shifts=(-16, -8, 0, 8, 16), eval_rbp: bool = False):
    model.eval()
    N = len(records)
    agg_prof = np.zeros((N, N_BINS), dtype=np.float32)
    rbp_preds_list, rbp_trues_list = [], []
    for si, sh in enumerate(tta_shifts):
        ds = LocusV5DS(records, n_ch=n_ch, augment=False, fixed_shift_bins=sh)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate_v5)
        cur = 0
        for x, _, _, y_rbp, _, _, _ in dl:
            x = x.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(dtype=AMP_DTYPE):
                out = model(x)
            prob = F.softmax(out["apa_logits"].float(), dim=-1).cpu().numpy()
            B = prob.shape[0]
            if sh == 0: agg_prof[cur:cur + B] += prob
            elif sh > 0: agg_prof[cur:cur + B, sh:] += prob[:, :-sh]
            else: agg_prof[cur:cur + B, :sh] += prob[:, -sh:]
            if eval_rbp and si == 0:
                rp = torch.sigmoid(out["rbp_logits"].float())
                rbp_preds_list.append(F.max_pool1d(rp, 16, 16).cpu().numpy())
                rbp_trues_list.append(F.max_pool1d(y_rbp, 16, 16).numpy())
            cur += B
    agg_prof /= len(tta_shifts)
    rbp_res = None
    if eval_rbp and rbp_preds_list:
        RP = np.concatenate(rbp_preds_list, 0).transpose(0, 2, 1).reshape(-1, N_RBPS)
        YT = np.concatenate(rbp_trues_list, 0).transpose(0, 2, 1).reshape(-1, N_RBPS)
        aucs = [float(roc_auc_score(YT[:, ri], RP[:, ri])) for ri in range(N_RBPS) if YT[:, ri].sum() >= 10 and (1 - YT[:, ri]).sum() >= 10]
        rbp_res = {"mean_auroc": float(np.mean(aucs)), "ge90": int(sum(a >= 0.90 for a in aucs)), "n_eval": len(aucs)}
    return agg_prof, rbp_res


def score_profiles(agg_prof: np.ndarray, records):
    def calc_subset(min_site_tpm: float):
        preds_l, trues_l = [], []
        for idx, rec in enumerate(records):
            keep = np.where(rec["tpms"] >= min_site_tpm)[0]
            if len(keep) < 2 or rec["tpms"][keep].sum() < (5.0 if min_site_tpm >= 0.5 else 2.0):
                continue
            prob = agg_prof[idx]
            masses = np.array([prob[max(0, int(rec["pas_bins"][k]) - 3):min(N_BINS, int(rec["pas_bins"][k]) + 4)].sum() for k in keep], dtype=np.float32)
            ms = masses.sum()
            p_hat = (masses / ms) if ms > 1e-12 else np.full_like(masses, 1.0 / len(masses))
            y_t = rec["tpms"][keep] / rec["tpms"][keep].sum()
            preds_l.append(p_hat); trues_l.append(y_t.astype(np.float32))
        pv, tv = np.concatenate(preds_l), np.concatenate(trues_l)
        top1 = sum(int(np.argmax(p)) == int(np.argmax(t)) for p, t in zip(preds_l, trues_l)) / len(preds_l)
        return {"r": float(np.corrcoef(pv, tv)[0, 1]), "rho": float(spearmanr(pv, tv).statistic),
                "mae": float(np.mean(np.abs(pv - tv))), "top1": float(top1), "n_loci": len(preds_l)}
    return {"full_spectrum": calc_subset(0.05), "strict_active": calc_subset(0.50)}


def train_one_v6(seed: int, epochs: int = 12, lr: float = 3.2e-4, pau_w: float = 3.2, tag: str = "v6", save_path=None):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = ImmunoASOv4(n_rbps=N_RBPS, in_channels=10, d_model=640, n_layers=10, nhead=8, dim_ff=1920, dropout=0.12).to(DEVICE)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    micro_bs, grad_accum = (8, 4) if vram_gb < 20.0 else ((16, 2) if vram_gb < 36.0 else (32, 1))
    print(f"  [{tag}] VRAM={vram_gb:.1f} GB | micro_bs={micro_bs} x grad_accum={grad_accum} (eff_bs={micro_bs*grad_accum}) | AMP={AMP_DTYPE}", flush=True)
    tr_dl = DataLoader(LocusV5DS(tr_combined, n_ch=10, augment=True), batch_size=micro_bs, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, collate_fn=collate_v5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    steps_per_ep = max(len(tr_dl) // grad_accum, 1)
    total_steps = epochs * steps_per_ep; warmup_steps = steps_per_ep
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / max(warmup_steps, 1) if st < warmup_steps
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup_steps) / max(total_steps - warmup_steps, 1)))
    )
    rbp_pos_weight = torch.tensor([15.0], device=DEVICE)
    best_r, best_state = -1.0, None
    t_s = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for bi, (x, y_prof, y_ltot, y_rbp, has_rbp, b_list, p_list) in enumerate(tr_dl, 1):
            x = x.to(DEVICE, non_blocking=True); y_prof = y_prof.to(DEVICE, non_blocking=True)
            y_ltot = y_ltot.to(DEVICE, non_blocking=True); y_rbp = y_rbp.to(DEVICE, non_blocking=True)
            has_rbp = has_rbp.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(dtype=AMP_DTYPE):
                out = model(x)
                loss_mult = -(y_prof * F.log_softmax(out["apa_logits"], dim=-1)).sum(dim=-1).mean()
                loss_tot = F.smooth_l1_loss(out["apa_log_tot"], y_ltot)
                loss_pau = compute_direct_pau_loss(out["apa_logits"], b_list, p_list)
                bce_raw = F.binary_cross_entropy_with_logits(out["rbp_logits"], y_rbp, pos_weight=rbp_pos_weight, reduction="none")
                mask_r = has_rbp.view(-1, 1, 1)
                loss_rbp = (bce_raw * mask_r).sum() / (mask_r.sum() * N_RBPS * N_BINS + 1e-6)
                loss = (loss_mult + 0.15 * loss_tot + pau_w * loss_pau + 1.2 * loss_rbp) / grad_accum
            scaler.scale(loss).backward()
            if bi % grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sch.step()
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)

        eval_m = ema_model if ep >= 4 else model
        vp, _ = predict_profiles_tta(eval_m, hu_va, n_ch=10, tta_shifts=(0,), eval_rbp=False)
        vm = score_profiles(vp, hu_va)
        vf, vs = vm["full_spectrum"], vm["strict_active"]
        if vf["r"] > best_r:
            best_r = vf["r"]
            best_state = {k: v.cpu().clone() for k, v in eval_m.state_dict().items()}
            if save_path is not None:
                torch.save({"model": best_state, "config": {"n_rbps": N_RBPS, "in_channels": 10, "d_model": 640, "n_layers": 10, "nhead": 8, "dim_ff": 1920}, "rbps": RBP_NAMES}, save_path)
        print(f"  [{tag} Ep {ep:2d}/{epochs}] Val Full r={vf['r']:.4f} Top1={vf['top1']*100:.1f}% | "
              f"Active r={vs['r']:.4f} Top1={vs['top1']*100:.1f}% (best={best_r:.4f}, {time.time()-t_s:.1f}s)", flush=True)

    ema_model.load_state_dict(best_state)
    return ema_model, best_state


# =============================================================================
# [4] Train 10-channel v6.5-Large (d640-L10, Seed=777, 14 ep, 7-Shift TTA) + 3-generation multi-view ensemble
# =============================================================================
n_ep = 14
print(f"\n=== [3] Training ImmunoASO-v6.5-Large (Seed=777, d640-L10, 10-ch RNA-Struct, {n_ep} ep) ===", flush=True)
ckpt_v65 = CKPT_DIR / "immunoaso_v65_large_s777.pt"
m_v65, st_v65 = train_one_v6(seed=777, epochs=n_ep, lr=2.8e-4, pau_w=3.2, tag="v65-L-s777", save_path=ckpt_v65)

TTA7 = (-24, -16, -8, 0, 8, 16, 24)
hu_p65, hu_rbp_65 = predict_profiles_tta(m_v65, hu_te, n_ch=10, tta_shifts=TTA7, eval_rbp=True)
mm_p65, _ = predict_profiles_tta(m_v65, mm_te, n_ch=10, tta_shifts=TTA7, eval_rbp=False)
np.save(OUT_DIR / "hu_te_prof_v65_s777.npy", hu_p65)
np.save(OUT_DIR / "mm_te_prof_v65_s777.npy", mm_p65)

res_table = [("v6.5-Large Single (d640-L10, TTA7)", score_profiles(hu_p65, hu_te), score_profiles(mm_p65, mm_te))]

# Load pre-saved v6.0 (10ch) & v5.0 (8ch) test profiles for 3-Generation Multi-View Ensemble!
v6_hu_p = ROOT / "runs" / "v6_struct_ensemble" / "hu_te_prof_v6_s2026.npy"
v6_mm_p = ROOT / "runs" / "v6_struct_ensemble" / "mm_te_prof_v6_s2026.npy"
v5_hu_p = ROOT / "runs" / "v5_phastcons_ensemble" / "hu_te_prof_v5_s42.npy"
v5_mm_p = ROOT / "runs" / "v5_phastcons_ensemble" / "mm_te_prof_v5_s42.npy"

has_v6 = v6_hu_p.exists() and v6_mm_p.exists()
has_v5 = v5_hu_p.exists() and v5_mm_p.exists()
if has_v6:
    hu_p6, mm_p6 = np.load(v6_hu_p), np.load(v6_mm_p)
    res_table.append(("v6.5-Large + v6.0 (10ch 2-Model)", score_profiles(0.55 * hu_p65 + 0.45 * hu_p6, hu_te), score_profiles(0.55 * mm_p65 + 0.45 * mm_p6, mm_te)))
if has_v6 and has_v5:
    hu_p5, mm_p5 = np.load(v5_hu_p), np.load(v5_mm_p)
    hu_ens3 = 0.42 * hu_p65 + 0.35 * hu_p6 + 0.23 * hu_p5
    mm_ens3 = 0.42 * mm_p65 + 0.35 * mm_p6 + 0.23 * mm_p5
    res_table.append(("v6.5 + v6.0 + v5.0 3-Gen Ensemble", score_profiles(hu_ens3, hu_te), score_profiles(mm_ens3, mm_te)))

for name, hr, mr in res_table:
    print(f"  {name:<36s} | Hu Full r={hr['full_spectrum']['r']:.4f} ρ={hr['full_spectrum']['rho']:.4f} Top1={hr['full_spectrum']['top1']*100:.1f}% | "
          f"Hu Active r={hr['strict_active']['r']:.4f} Top1={hr['strict_active']['top1']*100:.1f}% | "
          f"Mm Full r={mr['full_spectrum']['r']:.4f} | Mm Active r={mr['strict_active']['r']:.4f}", flush=True)

print(f"  [126-RBP chr20-22 (v6.5-Large)] Mean AUROC={hu_rbp_65['mean_auroc']:.4f} ({hu_rbp_65['ge90']}/{hu_rbp_65['n_eval']} >=0.90)", flush=True)

summary = {
    "gpu": torch.cuda.get_device_name(0),
    "v65_results": {name: {"human_chr20_22": hr, "mouse_chr17_19": mr} for name, hr, mr in res_table},
    "rbp_chr20_22": hu_rbp_65,
    "has_v6_in_ens": has_v6,
    "has_v5_in_ens": has_v5,
}
with open(OUT_DIR / "v65_metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180)
labels = ["v4.0\n4ch", "v4.5\n7ch", "v5.0\n8ch", "v6.0\n10ch"] + [r[0].replace(" ", "\n") for r in res_table]
hu_full_vals = [0.7018, 0.8422, 0.8598, 0.8647] + [r[1]["full_spectrum"]["r"] for r in res_table]
hu_act_vals = [0.7018, 0.7691, 0.7942, 0.8098] + [r[1]["strict_active"]["r"] for r in res_table]
cols = (["#94a3b8", "#3b82f6", "#10b981", "#8b5cf6", "#ec4899", "#db2777", "#9d174d"])[:len(labels)]

for ax, vals, title in [
    (axes[0], hu_full_vals, "Human chr20-22 Full-Spectrum (Zero-Leakage)"),
    (axes[1], hu_act_vals, "Human chr20-22 Strict Active (Zero-Leakage)"),
]:
    bs = ax.bar(labels, vals, color=cols, width=0.56, edgecolor="#1e293b")
    ax.set_ylim(0.65, max(0.94, max(vals) + 0.05))
    ax.axhline(0.90, color="#ef4444", ls=":", lw=1.5)
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.set_ylabel("PAU Pearson r"); ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bs, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.suptitle("ImmunoASO v4.0 -> v6.5-Large (d640-L10 10-Ch RNA-Struct + 3-Gen Multi-View Ensemble)", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "v65_large_ensemble_report.png", dpi=180)
plt.close(fig)
print(f"  [done] Report figure saved: {OUT_DIR / 'v65_large_ensemble_report.png'}", flush=True)
