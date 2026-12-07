#!/usr/bin/env python3
"""Phase 1A: Leak-Free Unified 263-RBP (345-Track) 1,024-nt Spatial Foundation Encoder Trainer.

Trains `RBPFoundationEncoder263` on HPC GPU (A800/A100 BF16) across all 345 unified GRCh38
CLIP-seq tracks (263 unique human RBPs, 8 assay protocols, 17 cell types) with strict
top-journal hygiene controls:
  1. Zero-leakage holdouts:
       - Chromosome split: train=chr1..17, val=chr18..19, test=chr20..22.
       - Pillar-4 blind wet-lab holdout: 13 loci (+/-10 kb) purged from train & val (assert 0).
       - Ensembl BioMart chr20-22 paralog purge: perc_id >= 30% (+/-2 kb) purged from train (assert 0).
       - Skipper sticky-RNA blacklist (256-bp bins hit in >=15% tracks) removed everywhere.
  2. Strict sequence encoding: N -> [0, 0, 0, 0] via clamp(0, 4) one-hot; never N -> A.
  3. On-the-fly +/-128 nt random shift jitter during training with exact base-pair target realignment.
  4. Expression-masked per-track supervision + factorized assay nuisance head `b_assay(x)`
     (L2-regularized during training and strictly discarded = 0 at validation/test/inference).
  5. Multi-scale + BPNet-style spatial profile loss:
       - Local (+/-128 nt) & wide (+/-450 nt) masked BCE with sqrt-tempered pos_weight
       - Log1p normalized peak enrichment regression on positive sites
       - 64-bin (16-nt ASO footprint) spatial BCE + BPNet multinomial profile NLL on bound sites
  6. Comprehensive post-training chr20-22 audits saved to JSON:
       - Per-RBP & per-tier (Tier 0/1/2/3) AUROC & AUPRC
       - 16-nt spatial footprint bin AUROC, Top-3 bin hit rate, and peak center error (nt)
       - Assay-leakage linear probe audit (`assay_bias` vs intrinsic `feat` vs intrinsic `p_local`)
       - Cross-cell-type zero-shot transfer audit (K562/HepG2 vs HEK293T/Immune/HeLa)
"""
from __future__ import annotations

import argparse
import bisect
import copy
import gzip
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from immunoaso.models.rbp_encoder_263 import RBPFoundationEncoder263


SEQ_LEN = 1024
HALF = SEQ_LEN // 2
N_SPATIAL_BINS = 64
BIN_BP = SEQ_LEN // N_SPATIAL_BINS  # 16 nt
LOCAL_START = HALF - 128            # 384
LOCAL_END = HALF + 128              # 640
WIDE_START = HALF - 450             # 62
WIDE_END = HALF + 450               # 962

TRAIN_CHROMS = {f"chr{i}" for i in range(1, 18)}
VAL_CHROMS = {"chr18", "chr19"}
TEST_CHROMS = {"chr20", "chr21", "chr22"}
ALL_CHROMS = TRAIN_CHROMS | VAL_CHROMS | TEST_CHROMS

BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3
BASE_LUT[ord("t")] = 3
COMP_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)

# Precomputed (64, 64, 8) uint8 bit-mask LUT: BYTE_MASK_LUT[b0, b1] sets bits b0..b1 (inclusive)
# in 8 packed bytes (MSB-first within each byte), cutting DataLoader IPC & H2D traffic by 32x!
def _build_byte_mask_lut() -> np.ndarray:
    lut = np.zeros((N_SPATIAL_BINS, N_SPATIAL_BINS, N_SPATIAL_BINS // 8), dtype=np.uint8)
    for b0 in range(N_SPATIAL_BINS):
        bits = np.zeros(N_SPATIAL_BINS, dtype=np.uint8)
        for b1 in range(b0, N_SPATIAL_BINS):
            bits[b1] = 1
            lut[b0, b1] = np.packbits(bits)
    return lut


BYTE_MASK_LUT = _build_byte_mask_lut()
BIT_SHIFTS_8 = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)


def unpack_spatial_gpu(sp_packed_u8: torch.Tensor, shifts_dev: torch.Tensor) -> torch.Tensor:
    """Unpack (B, T, 8) uint8 bitmasks -> (B, T, 64) float32 on GPU in ~0.05 ms."""
    bits = (sp_packed_u8.unsqueeze(-1) >> shifts_dev) & 1
    return bits.reshape(sp_packed_u8.size(0), sp_packed_u8.size(1), N_SPATIAL_BINS).float()


def get_split(chrom: str) -> str | None:
    if chrom in TRAIN_CHROMS:
        return "train"
    if chrom in VAL_CHROMS:
        return "val"
    if chrom in TEST_CHROMS:
        return "test"
    return None


def merge_intervals(intervals: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge sorted half-open intervals into disjoint (starts, ends) int32 arrays."""
    if not intervals:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    intervals.sort()
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    arr = np.asarray(merged, dtype=np.int32)
    return arr[:, 0].copy(), arr[:, 1].copy()


def overlaps_any(
    chrom: str,
    s: int,
    e: int,
    merged_map: dict[str, tuple[np.ndarray, np.ndarray]],
) -> bool:
    """Fast O(log M) interval overlap test against disjoint merged intervals."""
    item = merged_map.get(chrom)
    if item is None:
        return False
    starts, ends = item
    if len(starts) == 0:
        return False
    idx = int(np.searchsorted(starts, e, side="left")) - 1
    if idx >= 0 and ends[idx] > s:
        return True
    return False


def parse_gencode_genes(gtf_path: Path) -> tuple[
    dict[str, tuple[str, int, int, str, str]],
    dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    list[tuple[str, int, int, str, str]],
]:
    """Parse gene-level GRCh38 records from GENCODE GTF (.gtf or .gtf.gz)."""
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    re_gid = re.compile(r'gene_id "([^"]+)"')
    re_gname = re.compile(r'gene_name "([^"]+)"')
    ensg_to_locus: dict[str, tuple[str, int, int, str, str]] = {}
    by_cs: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
    gene_list: list[tuple[str, int, int, str, str]] = []

    with opener(gtf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split("\t", 8)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = parts[0]
            if chrom not in ALL_CHROMS:
                continue
            start = max(0, int(parts[3]) - 1)
            end = int(parts[4])
            strand = parts[6]
            if strand not in ("+", "-"):
                continue
            m_id = re_gid.search(parts[8])
            if not m_id:
                continue
            ensg = m_id.group(1).split(".")[0]
            m_nm = re_gname.search(parts[8])
            sym = m_nm.group(1) if m_nm else ensg
            g_idx = len(gene_list)
            gene_list.append((chrom, start, end, strand, ensg))
            ensg_to_locus[ensg] = (chrom, start, end, strand, sym)
            by_cs[(chrom, strand)].append((start, end, g_idx))

    gene_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for key, lst in by_cs.items():
        lst.sort(key=lambda x: x[0])
        st = np.asarray([x[0] for x in lst], dtype=np.int32)
        en = np.asarray([x[1] for x in lst], dtype=np.int32)
        gi = np.asarray([x[2] for x in lst], dtype=np.int32)
        max_len = int((en - st).max()) if len(st) > 0 else 0
        gene_index[key] = (st, en, gi, max_len)

    return ensg_to_locus, gene_index, gene_list


def lookup_host_gene(
    chrom: str,
    strand: str,
    pos: int,
    gene_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, int]],
) -> int:
    """Return host gene index overlapping `pos` on `(chrom, strand)`, or -1 if intergenic."""
    item = gene_index.get((chrom, strand))
    if item is None:
        return -1
    st, en, gi, max_len = item
    lo = int(np.searchsorted(st, pos - max_len, side="left"))
    hi = int(np.searchsorted(st, pos, side="right"))
    best_gi = -1
    best_span = 1 << 30
    for k in range(lo, hi):
        if st[k] <= pos < en[k]:
            span = int(en[k] - st[k])
            if span < best_span:
                best_span = span
                best_gi = int(gi[k])
    return best_gi


def load_hygiene_masks(
    clean_dir: Path,
    ensg_to_locus: dict[str, tuple[str, int, int, str, str]],
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray]],
    set[str],
    dict[str, int],
]:
    """Load blind holdout intervals, chr20-22 paralog intervals, sticky blacklist, and HEK293T expr."""
    # 1. Pillar-4 blind holdout genes (+/-10 kb pre-padded in TSV)
    blind_df = pd.read_csv(clean_dir / "HOLDOUT_BLIND_GENES_GRCH38.tsv", sep="\t")
    blind_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in blind_df.itertuples(index=False):
        blind_raw[str(row.chrom)].append((int(row.start_pad10kb), int(row.end_pad10kb)))
    blind_map = {ch: merge_intervals(iv) for ch, iv in blind_raw.items()}

    # 2. Ensembl BioMart chr20-22 paralogs (perc_id >= 30%) on train chroms (+/-2 kb pad)
    para_df = pd.read_csv(clean_dir / "ensembl_chr20_22_paralogs.tsv", sep="\t")
    para_ensgs = set(
        para_df.loc[para_df["perc_id"] >= 30.0, "paralog_ensg"].astype(str).str.split(".").str[0]
    )
    para_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
    mapped_para = 0
    for ensg in para_ensgs:
        loc = ensg_to_locus.get(ensg)
        if loc is None:
            continue
        ch, s, e, _, _ = loc
        if ch in TRAIN_CHROMS:
            para_raw[ch].append((max(0, s - 2000), e + 2000))
            mapped_para += 1
    para_map = {ch: merge_intervals(iv) for ch, iv in para_raw.items()}

    # 3. Skipper-style sticky-RNA 256-bp blacklist
    sticky_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
    sticky_path = clean_dir / "SKIPPER_STYLE_STICKY_BLACKLIST_256BP.bed.gz"
    n_sticky = 0
    if sticky_path.exists():
        with gzip.open(sticky_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line or line[0] == "#":
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[0] in ALL_CHROMS:
                    sticky_raw[p[0]].append((int(p[1]), int(p[2])))
                    n_sticky += 1
    sticky_map = {ch: merge_intervals(iv) for ch, iv in sticky_raw.items()}

    # 4. HEK293T baseline expressed host genes
    expr_df = pd.read_parquet(clean_dir / "CELLTYPE_HOST_GENE_EXPRESSION_MASK.parquet")
    hek_expr_ensgs = set(
        expr_df.loc[expr_df["hek293t_expressed_ge1"].astype(bool), "ensg"]
        .astype(str)
        .str.split(".")
        .str[0]
    )

    stats = {
        "n_blind_loci": int(len(blind_df)),
        "n_paralog_ensgs_ge30": int(len(para_ensgs)),
        "n_paralog_mapped_train_chroms": int(mapped_para),
        "n_sticky_bins": int(n_sticky),
        "n_hek293t_expr_genes": int(len(hek_expr_ensgs)),
    }
    return blind_map, para_map, sticky_map, hek_expr_ensgs, stats


def load_genome_uint8(twobit_path: Path) -> dict[str, np.ndarray]:
    """Load chr1..chr22 from hg38.2bit into compact uint8 arrays (A=0,C=1,G=2,T=3,N=4)."""
    t0 = time.time()
    tb = py2bit.open(str(twobit_path))
    genome: dict[str, np.ndarray] = {}
    total_bp = 0
    try:
        chrom_sizes = tb.chroms()
        for ch in sorted(ALL_CHROMS):
            if ch not in chrom_sizes:
                continue
            seq_str = tb.sequence(ch)
            arr = BASE_LUT[np.frombuffer(seq_str.encode("ascii"), dtype=np.uint8)]
            genome[ch] = arr
            total_bp += len(arr)
    finally:
        tb.close()
    print(
        f"[GENOME] Loaded {len(genome)} chroms ({total_bp/1e9:.2f} Gb uint8) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return genome


def build_peak_index_and_windows(
    bed_root: Path,
    index_df: pd.DataFrame,
    genome: dict[str, np.ndarray],
    blind_map: dict[str, tuple[np.ndarray, np.ndarray]],
    para_map: dict[str, tuple[np.ndarray, np.ndarray]],
    sticky_map: dict[str, tuple[np.ndarray, np.ndarray]],
    gene_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    gene_list: list[tuple[str, int, int, str, str]],
    hek_expr_ensgs: set[str],
    max_peaks_per_track: int = 12000,
    max_train_windows: int = 200000,
    max_val_windows: int = 24000,
    max_test_windows: int = 30000,
    seed: int = 42,
):
    """Parse all 345 BED6 tracks, build unified sorted interval index & leak-free window splits."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    rbps = sorted(index_df["rbp"].astype(str).str.strip().unique().tolist())
    rbp_to_idx = {r: i for i, r in enumerate(rbps)}
    assays = sorted(index_df["assay"].astype(str).str.strip().unique().tolist())
    assay_to_idx = {a: i for i, a in enumerate(assays)}
    cell_types = sorted(index_df["cell_type"].astype(str).str.strip().unique().tolist())
    ct_to_idx = {c: i for i, c in enumerate(cell_types)}

    n_tracks = len(index_df)
    track_to_rbp = np.zeros(n_tracks, dtype=np.int64)
    track_to_assay = np.zeros(n_tracks, dtype=np.int64)
    track_to_ct = np.zeros(n_tracks, dtype=np.int64)

    # Accumulate peak intervals per (chrom, strand) across all 345 tracks
    peaks_by_cs: dict[tuple[str, str], list[tuple[int, int, float, int]]] = defaultdict(list)
    # Track-level cell-type expressed genes (gene_idx observed with >=1 peak in that cell type)
    ct_expressed_genes: dict[int, set[int]] = defaultdict(set)
    # Pre-seed HEK293T/HEK293 with baseline RNA-seq expression mask
    ensg_to_gidx = {g[4]: i for i, g in enumerate(gene_list)}
    for ct_name in ("HEK293T", "HEK293"):
        if ct_name in ct_to_idx:
            cid = ct_to_idx[ct_name]
            for ensg in hek_expr_ensgs:
                gi = ensg_to_gidx.get(ensg)
                if gi is not None:
                    ct_expressed_genes[cid].add(gi)

    # Candidate anchor peaks per split, keeping track identity for balanced stratified sampling
    anchors_by_split: dict[str, dict[int, list[tuple[str, str, int, float]]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }

    dropped_blind = 0
    dropped_paralog = 0
    dropped_sticky = 0
    total_peaks_kept = 0

    for tid, row in enumerate(index_df.itertuples(index=False)):
        rbp = str(row.rbp).strip()
        assay = str(row.assay).strip()
        ct = str(row.cell_type).strip()
        track_to_rbp[tid] = rbp_to_idx[rbp]
        track_to_assay[tid] = assay_to_idx[assay]
        cid = ct_to_idx[ct]
        track_to_ct[tid] = cid

        bed_path = bed_root / str(row.bed_relpath)
        raw_peaks: list[tuple[str, int, int, float, str]] = []
        with gzip.open(bed_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line or line[0] == "#":
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 6:
                    continue
                ch = p[0]
                if ch not in ALL_CHROMS or ch not in genome:
                    continue
                s = int(p[1])
                e = int(p[2])
                if e <= s:
                    continue
                st = p[5]
                if st not in ("+", "-"):
                    continue
                try:
                    sc = float(p[4])
                except ValueError:
                    sc = 1.0
                if not math.isfinite(sc) or sc < 0.0:
                    sc = 0.0
                raw_peaks.append((ch, s, e, sc, st))

        if not raw_peaks:
            continue

        # Enrichment-ranked capping (NEVER random / genomic-order cap!)
        raw_peaks.sort(key=lambda x: -x[3])
        if len(raw_peaks) > max_peaks_per_track:
            raw_peaks = raw_peaks[:max_peaks_per_track]

        # Normalize peak score to clean ~[0, 3] log1p scale relative to track 90th percentile
        raw_scores = np.asarray([math.log1p(max(0.0, x[3])) for x in raw_peaks], dtype=np.float32)
        p90 = float(np.percentile(raw_scores, 90)) if len(raw_scores) > 0 else 1.0
        scale = max(p90, 1e-3)

        for (ch, s, e, _, st), lsc in zip(raw_peaks, raw_scores):
            chrom_len = len(genome[ch])
            center = (s + e) // 2
            w_s = center - HALF - 128
            w_e = center + HALF + 128
            if w_s < 0 or w_e > chrom_len:
                continue

            sp = get_split(ch)
            if sp is None:
                continue

            # Hygiene Gate 1: Skipper sticky-RNA blacklist
            if overlaps_any(ch, s, e, sticky_map):
                dropped_sticky += 1
                continue
            # Hygiene Gate 2: Pillar-4 blind holdout genes (+/-10 kb) excluded from train & val
            if sp in ("train", "val") and overlaps_any(ch, center - HALF - 128, center + HALF + 128, blind_map):
                dropped_blind += 1
                continue
            # Hygiene Gate 3: chr20-22 Ensembl paralogs (perc_id >= 30%) excluded from train
            if sp == "train" and overlaps_any(ch, center - HALF - 128, center + HALF + 128, para_map):
                dropped_paralog += 1
                continue

            norm_sc = min(3.5, float(lsc / scale) * 2.0)
            peaks_by_cs[(ch, st)].append((s, e, norm_sc, tid))
            total_peaks_kept += 1

            gi = lookup_host_gene(ch, st, center, gene_index)
            if gi >= 0:
                ct_expressed_genes[cid].add(gi)
            anchors_by_split[sp][tid].append((ch, st, center, norm_sc))

    # Build globally sorted interval arrays per (chrom, strand) for O(log N) exact lookup
    peak_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for key, lst in peaks_by_cs.items():
        lst.sort(key=lambda x: x[0])
        st_arr = np.asarray([x[0] for x in lst], dtype=np.int32)
        en_arr = np.asarray([x[1] for x in lst], dtype=np.int32)
        sc_arr = np.asarray([x[2] for x in lst], dtype=np.float32)
        ti_arr = np.asarray([x[3] for x in lst], dtype=np.int16)
        max_len = int((en_arr - st_arr).max()) if len(st_arr) > 0 else 0
        peak_index[key] = (st_arr, en_arr, sc_arr, ti_arr, max_len)

    # Deduplicate & stratify anchor windows per split (128-bp clustering, guaranteed per-track quota)
    def build_split_windows(
        sp: str,
        max_total: int,
        bg_fraction: float = 0.10,
    ) -> list[tuple[str, str, int, int]]:
        max_peak_win = int(max_total * (1.0 - bg_fraction))
        n_bg_target = max_total - max_peak_win

        # Round 1: guarantee every track up to `per_track_quota` top-enrichment unique 128-bp bins
        per_track_quota = max(80, max_peak_win // max(1, n_tracks))
        chosen: dict[tuple[str, str, int], tuple[str, str, int]] = {}
        overflow: list[tuple[float, str, str, int]] = []

        for tid in range(n_tracks):
            cand = anchors_by_split[sp].get(tid, [])
            if not cand:
                continue
            cand.sort(key=lambda x: -x[3])
            kept_t = 0
            for ch, st, center, sc in cand:
                bin_key = (ch, st, center // 128)
                if bin_key in chosen:
                    continue
                if kept_t < per_track_quota:
                    chosen[bin_key] = (ch, st, center)
                    kept_t += 1
                else:
                    overflow.append((sc, ch, st, center))

        # Round 2: fill remaining budget up to max_peak_win from highest-enrichment overflow
        if len(chosen) < max_peak_win and overflow:
            overflow.sort(key=lambda x: -x[0])
            for _, ch, st, center in overflow:
                if len(chosen) >= max_peak_win:
                    break
                bin_key = (ch, st, center // 128)
                if bin_key not in chosen:
                    chosen[bin_key] = (ch, st, center)

        windows: list[tuple[str, str, int, int]] = []
        for ch, st, center in chosen.values():
            gi = lookup_host_gene(ch, st, center, gene_index)
            windows.append((ch, st, center, gi))

        # Round 3: add matched expressed-gene background windows (no peak within +/-512 nt)
        all_expr_gi = set()
        for s_gi in ct_expressed_genes.values():
            all_expr_gi.update(s_gi)
        split_genes = [
            (gi, gene_list[gi])
            for gi in sorted(all_expr_gi)
            if get_split(gene_list[gi][0]) == sp and (gene_list[gi][2] - gene_list[gi][1]) >= 2048
        ]
        if split_genes and n_bg_target > 0:
            bg_added = 0
            attempts = 0
            max_attempts = n_bg_target * 10
            while bg_added < n_bg_target and attempts < max_attempts:
                attempts += 1
                gi, (ch, gs, ge, st, _) = split_genes[int(rng.integers(0, len(split_genes)))]
                if ch not in genome:
                    continue
                lo_c = max(HALF + 128, gs + HALF)
                hi_c = min(len(genome[ch]) - HALF - 128, ge - HALF)
                if hi_c <= lo_c:
                    continue
                center = int(rng.integers(lo_c, hi_c))
                if overlaps_any(ch, center - HALF, center + HALF, sticky_map):
                    continue
                if sp in ("train", "val") and overlaps_any(ch, center - HALF - 128, center + HALF + 128, blind_map):
                    continue
                if sp == "train" and overlaps_any(ch, center - HALF - 128, center + HALF + 128, para_map):
                    continue
                # Ensure no CLIP peak in +/-512 nt so this is a true clean expressed background locus
                pk = peak_index.get((ch, st))
                if pk is not None:
                    p_st, p_en, _, _, p_ml = pk
                    lo_p = int(np.searchsorted(p_st, center - HALF - p_ml, side="left"))
                    hi_p = int(np.searchsorted(p_st, center + HALF, side="left"))
                    if hi_p > lo_p and np.any(p_en[lo_p:hi_p] > (center - HALF)):
                        continue
                windows.append((ch, st, center, gi))
                bg_added += 1

        # Final HARD zero-leakage assertion on every constructed window
        for ch, st, center, _ in windows:
            if sp in ("train", "val"):
                assert not overlaps_any(ch, center - HALF - 128, center + HALF + 128, blind_map), (
                    f"LEAKAGE: blind gene overlap in {sp} at {ch}:{center}"
                )
            if sp == "train":
                assert not overlaps_any(ch, center - HALF - 128, center + HALF + 128, para_map), (
                    f"LEAKAGE: chr20-22 paralog overlap in train at {ch}:{center}"
                )
        rng.shuffle(windows)
        return windows

    train_wins = build_split_windows("train", max_train_windows)
    val_wins = build_split_windows("val", max_val_windows)
    test_wins = build_split_windows("test", max_test_windows)

    # Build fast boolean lookup table: ct_gene_obs[gene_idx] -> bitset / uint8 array (n_ct,)
    # Store as dict[int, np.ndarray(n_ct, bool)] for genes observed in >=1 cell type
    n_ct = len(cell_types)
    gene_ct_mask: dict[int, np.ndarray] = {}
    for cid, gset in ct_expressed_genes.items():
        for gi in gset:
            arr = gene_ct_mask.get(gi)
            if arr is None:
                arr = np.zeros(n_ct, dtype=np.bool_)
                gene_ct_mask[gi] = arr
            arr[cid] = True

    build_stats = {
        "n_tracks": n_tracks,
        "n_rbps": len(rbps),
        "n_assays": len(assays),
        "n_cell_types": n_ct,
        "total_peaks_kept": total_peaks_kept,
        "dropped_sticky": dropped_sticky,
        "dropped_blind": dropped_blind,
        "dropped_paralog": dropped_paralog,
        "train_windows": len(train_wins),
        "val_windows": len(val_wins),
        "test_windows": len(test_wins),
        "build_seconds": round(time.time() - t0, 1),
    }
    print(f"[DATA] Built index & leak-free windows: {json.dumps(build_stats)}", flush=True)

    meta = {
        "rbps": rbps,
        "assays": assays,
        "cell_types": cell_types,
        "track_to_rbp": track_to_rbp,
        "track_to_assay": track_to_assay,
        "track_to_ct": track_to_ct,
        "build_stats": build_stats,
    }
    return peak_index, gene_ct_mask, train_wins, val_wins, test_wins, meta


class RBP263SpatialDataset(Dataset):
    """On-the-fly 1,024-nt sequence + exact shift-aligned 345-track spatial target generator."""

    def __init__(
        self,
        windows: list[tuple[str, str, int, int]],
        genome: dict[str, np.ndarray],
        peak_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
        gene_ct_mask: dict[int, np.ndarray],
        track_to_ct: np.ndarray,
        n_tracks: int,
        jitter_bp: int = 0,
        unexpr_neg_weight: float = 0.05,
        seed: int = 42,
    ):
        self.windows = windows
        self.genome = genome
        self.peak_index = peak_index
        self.gene_ct_mask = gene_ct_mask
        self.track_to_ct = track_to_ct
        self.n_tracks = int(n_tracks)
        self.jitter_bp = int(jitter_bp)
        self.unexpr_neg_weight = float(unexpr_neg_weight)
        self.seed = int(seed)
        self.n_ct = int(track_to_ct.max()) + 1 if len(track_to_ct) > 0 else 1
        self._zero_ct = np.zeros(self.n_ct, dtype=np.bool_)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        ch, strand, center, gi = self.windows[idx]
        if self.jitter_bp > 0:
            shift = int(np.random.randint(-self.jitter_bp, self.jitter_bp + 1))
        else:
            shift = 0
        c = center + shift
        w_start = c - HALF
        w_end = c + HALF

        seq_arr = self.genome[ch][w_start:w_end]
        if strand == "-":
            seq_arr = COMP_LUT[seq_arr[::-1]]
        else:
            seq_arr = seq_arr.copy()

        y_local = np.zeros(self.n_tracks, dtype=np.uint8)
        y_wide = np.zeros(self.n_tracks, dtype=np.uint8)
        y_strength = np.zeros(self.n_tracks, dtype=np.float16)
        y_sp_packed = np.zeros((self.n_tracks, N_SPATIAL_BINS // 8), dtype=np.uint8)

        pk = self.peak_index.get((ch, strand))
        if pk is not None:
            p_st, p_en, p_sc, p_ti, p_ml = pk
            lo = int(np.searchsorted(p_st, w_start - p_ml, side="left"))
            hi = int(np.searchsorted(p_st, w_end, side="left"))
            if hi > lo:
                sub_st = p_st[lo:hi]
                sub_en = p_en[lo:hi]
                mask = sub_en > w_start
                if np.any(mask):
                    sub_st = sub_st[mask]
                    sub_en = sub_en[mask]
                    sub_sc = p_sc[lo:hi][mask]
                    sub_ti = p_ti[lo:hi][mask]

                    if strand == "+":
                        rel_s = np.maximum(0, sub_st - w_start)
                        rel_e = np.minimum(SEQ_LEN, sub_en - w_start)
                    else:
                        rel_s = np.maximum(0, w_end - sub_en)
                        rel_e = np.minimum(SEQ_LEN, w_end - sub_st)

                    for k in range(len(sub_ti)):
                        rs = int(rel_s[k])
                        re_ = int(rel_e[k])
                        if re_ <= rs:
                            continue
                        t = int(sub_ti[k])
                        sc = float(sub_sc[k])
                        if re_ > WIDE_START and rs < WIDE_END:
                            y_wide[t] = 1
                            if sc > y_strength[t]:
                                y_strength[t] = sc
                        if re_ > LOCAL_START and rs < LOCAL_END:
                            y_local[t] = 1
                        b0 = rs // BIN_BP
                        b1 = (re_ - 1) // BIN_BP
                        y_sp_packed[t] |= BYTE_MASK_LUT[b0, b1]

        # Cell-type expression / observability boolean mask per track (always True on positives!)
        ct_obs = self.gene_ct_mask.get(gi, self._zero_ct)
        obs_bool = ((y_wide > 0) | (y_local > 0) | ct_obs[self.track_to_ct]).astype(np.uint8)

        return (
            torch.from_numpy(seq_arr),
            torch.from_numpy(y_local),
            torch.from_numpy(y_wide),
            torch.from_numpy(y_strength),
            torch.from_numpy(y_sp_packed),
            torch.from_numpy(obs_bool),
        )


def estimate_track_pos_weights(
    ds: RBP263SpatialDataset,
    n_sample: int = 12000,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate sqrt-tempered per-track pos_weight for local and wide heads on training split."""
    rng = np.random.default_rng(seed)
    n = min(len(ds), n_sample)
    idxs = rng.choice(len(ds), size=n, replace=False)
    pos_loc = np.zeros(ds.n_tracks, dtype=np.float64)
    pos_wid = np.zeros(ds.n_tracks, dtype=np.float64)
    obs_tot = np.zeros(ds.n_tracks, dtype=np.float64)
    old_jit = ds.jitter_bp
    ds.jitter_bp = 0
    for i in idxs:
        _, yl, yw, _, _, ob = ds[int(i)]
        pos_loc += yl.numpy().astype(np.float64)
        pos_wid += yw.numpy().astype(np.float64)
        obs_tot += np.where(ob.numpy() > 0, 1.0, ds.unexpr_neg_weight)
    ds.jitter_bp = old_jit

    pw_loc = np.sqrt(np.maximum(1.0, (obs_tot - pos_loc)) / np.maximum(1.0, pos_loc))
    pw_wid = np.sqrt(np.maximum(1.0, (obs_tot - pos_wid)) / np.maximum(1.0, pos_wid))
    pw_loc = np.clip(pw_loc, 2.0, 20.0).astype(np.float32)
    pw_wid = np.clip(pw_wid, 2.0, 15.0).astype(np.float32)
    return torch.from_numpy(pw_loc), torch.from_numpy(pw_wid)


def seq_to_onehot(seq_u8: torch.Tensor) -> torch.Tensor:
    """Strict N (code 4) -> [0, 0, 0, 0] one-hot conversion. Returns (B, L, 4) float32."""
    return F.one_hot(seq_u8.long().clamp(0, 4), num_classes=5)[..., :4].float()


def compute_phase1a_loss(
    out: dict[str, torch.Tensor],
    y_local: torch.Tensor,
    y_wide: torch.Tensor,
    y_strength: torch.Tensor,
    y_spatial: torch.Tensor,
    obs_weight: torch.Tensor,
    track_to_rbp: torch.Tensor,
    track_to_assay: torch.Tensor,
    pw_loc: torch.Tensor,
    pw_wid: torch.Tensor,
    assay_l2: float = 1e-2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked per-track multi-scale + BPNet spatial profile + assay nuisance factorization loss."""
    loc_t = out["local_logits"][:, track_to_rbp] + out["assay_bias"][:, track_to_assay]
    wid_t = out["wide_logits"][:, track_to_rbp] + out["assay_bias"][:, track_to_assay]
    str_t = out["strength_pred"][:, track_to_rbp]
    sp_t = out["spatial_logits"][:, track_to_rbp, :] + out["assay_bias"][:, track_to_assay].unsqueeze(-1)

    # 1. Expression-masked local & wide BCE
    bce_loc = F.binary_cross_entropy_with_logits(loc_t, y_local, pos_weight=pw_loc, reduction="none")
    loss_loc = (bce_loc * obs_weight).sum() / obs_weight.sum().clamp_min(1.0)

    bce_wid = F.binary_cross_entropy_with_logits(wid_t, y_wide, pos_weight=pw_wid, reduction="none")
    loss_wid = (bce_wid * obs_weight).sum() / obs_weight.sum().clamp_min(1.0)

    # 2. Strength SmoothL1 on bound sites
    pos_mask = y_wide
    if pos_mask.sum() > 0:
        loss_str = (F.smooth_l1_loss(str_t, y_strength, reduction="none") * pos_mask).sum() / pos_mask.sum()
    else:
        loss_str = torch.zeros((), device=loc_t.device)

    # 3. 16-nt Spatial footprint loss:
    #    (a) Masked per-bin BCE (pos_weight=8.0) across observable windows
    #    (b) BPNet-style softmax multinomial profile NLL strictly on bound (window, track) pairs
    bce_sp = F.binary_cross_entropy_with_logits(
        sp_t, y_spatial, pos_weight=torch.tensor(8.0, device=sp_t.device), reduction="none"
    )
    loss_sp_bce = (bce_sp.mean(dim=-1) * obs_weight).sum() / obs_weight.sum().clamp_min(1.0)

    bin_sum = y_spatial.sum(dim=-1)  # (B, T)
    has_sp = bin_sum > 0.5
    if has_sp.any():
        sp_pos_logits = sp_t[has_sp]  # (M, 64)
        sp_pos_target = y_spatial[has_sp] / bin_sum[has_sp].unsqueeze(-1)
        log_p = F.log_softmax(sp_pos_logits, dim=-1)
        loss_sp_prof = -(sp_pos_target * log_p).sum(dim=-1).mean()
    else:
        loss_sp_prof = torch.zeros((), device=loc_t.device)

    # 4. L2 penalty on factorized assay nuisance head so motif signal stays in intrinsic trunk
    loss_assay_reg = assay_l2 * out["assay_bias"].pow(2).mean()

    total = (
        1.0 * loss_loc
        + 0.7 * loss_wid
        + 0.20 * loss_str
        + 0.8 * loss_sp_bce
        + 0.15 * loss_sp_prof
        + loss_assay_reg
    )
    stats = {
        "total": float(total.detach().item()),
        "loc": float(loss_loc.detach().item()),
        "wid": float(loss_wid.detach().item()),
        "str": float(loss_str.detach().item()),
        "sp_bce": float(loss_sp_bce.detach().item()),
        "sp_prof": float(loss_sp_prof.detach().item()),
        "assay_reg": float(loss_assay_reg.detach().item()),
    }
    return total, stats


@torch.no_grad()
def evaluate_model(
    model: RBPFoundationEncoder263,
    loader: DataLoader,
    device: torch.device,
    index_df: pd.DataFrame,
    meta: dict,
    full_audit: bool = False,
) -> dict:
    """Protocol-debiased evaluation (assay_bias strictly omitted = 0) on val or chr20-22 test."""
    model.eval()
    track_to_rbp = meta["track_to_rbp"]
    track_to_assay = meta["track_to_assay"]
    n_tracks = len(track_to_rbp)
    n_rbps = len(meta["rbps"])

    all_p_loc = []
    all_p_wid = []
    all_y_loc = []
    all_y_wid = []

    # Streaming spatial localization metrics on positive (window, track) pairs
    sp_top3_hits = 0
    sp_top1_err_nt_sum = 0.0
    sp_bin_auroc_sum = 0.0
    sp_n_pos = 0

    # Sample embeddings & assay biases for assay-leakage linear probe (only when full_audit=True)
    probe_feats = []
    probe_ploc = []
    probe_abias = []
    probe_dom_assay = []
    max_probe_n = 8000

    for seq_u8, yl, yw, _, ysp_packed, _ in loader:
        x_oh = seq_to_onehot(seq_u8.to(device, non_blocking=True))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x_oh, include_assay_bias=full_audit)
        p_loc_rbp = torch.sigmoid(out["local_logits"].float()).cpu().numpy()
        p_wid_rbp = torch.sigmoid(out["wide_logits"].float()).cpu().numpy()
        all_p_loc.append(p_loc_rbp)
        all_p_wid.append(p_wid_rbp)
        all_y_loc.append(yl.numpy().astype(np.uint8))
        all_y_wid.append(yw.numpy().astype(np.uint8))

        if full_audit:
            p_sp_rbp = torch.sigmoid(out["spatial_logits"].float()).cpu().numpy()
            ysp_np = np.unpackbits(ysp_packed.numpy(), axis=-1)
            B = ysp_np.shape[0]
            # Evaluate spatial footprint accuracy on bound (window, track) pairs
            pos_b, pos_t = np.where(ysp_np.sum(axis=-1) > 0.5)
            # Subsample up to 400 per batch to keep audit fast (<10s total)
            if len(pos_b) > 400:
                step = max(1, len(pos_b) // 400)
                pos_b = pos_b[::step]
                pos_t = pos_t[::step]
            for b, t in zip(pos_b, pos_t):
                r = int(track_to_rbp[t])
                pred_64 = p_sp_rbp[b, r]
                true_64 = ysp_np[b, t]
                if true_64.sum() <= 0 or true_64.sum() >= N_SPATIAL_BINS:
                    continue
                top3 = np.argpartition(pred_64, -3)[-3:]
                if np.any(true_64[top3] > 0.5):
                    sp_top3_hits += 1
                pred_pk = int(np.argmax(pred_64))
                true_bins = np.where(true_64 > 0.5)[0]
                true_center = float(true_bins.mean())
                sp_top1_err_nt_sum += abs(pred_pk - true_center) * BIN_BP
                try:
                    sp_bin_auroc_sum += float(roc_auc_score(true_64, pred_64))
                    sp_n_pos += 1
                except ValueError:
                    pass

            if len(probe_dom_assay) < max_probe_n:
                yw_np = yw.numpy()
                feat_np = out["feat"].float().cpu().numpy()
                ab_np = out["assay_bias"].float().cpu().numpy()
                for b in range(B):
                    pos_tracks = np.where(yw_np[b] > 0.5)[0]
                    if len(pos_tracks) == 0:
                        continue
                    a_ids = track_to_assay[pos_tracks]
                    # Keep windows bound exclusively by a single assay protocol for clean probe
                    if np.all(a_ids == a_ids[0]):
                        probe_feats.append(feat_np[b])
                        probe_ploc.append(p_loc_rbp[b])
                        probe_abias.append(ab_np[b])
                        probe_dom_assay.append(int(a_ids[0]))

    P_loc = np.concatenate(all_p_loc, axis=0)  # (N, 263)
    P_wid = np.concatenate(all_p_wid, axis=0)  # (N, 263)
    Y_loc = np.concatenate(all_y_loc, axis=0)  # (N, 345)
    Y_wid = np.concatenate(all_y_wid, axis=0)  # (N, 345)

    # Collapse track labels -> RBP-level union labels for per-RBP metrics
    Y_loc_rbp = np.zeros((len(Y_loc), n_rbps), dtype=np.uint8)
    Y_wid_rbp = np.zeros((len(Y_wid), n_rbps), dtype=np.uint8)
    for t in range(n_tracks):
        r = int(track_to_rbp[t])
        Y_loc_rbp[:, r] |= Y_loc[:, t]
        Y_wid_rbp[:, r] |= Y_wid[:, t]

    rbp_loc_auroc = {}
    rbp_loc_auprc = {}
    rbp_wid_auroc = {}
    for r, name in enumerate(meta["rbps"]):
        yl_r = Y_loc_rbp[:, r]
        if yl_r.sum() >= 10 and (len(yl_r) - yl_r.sum()) >= 10:
            rbp_loc_auroc[name] = float(roc_auc_score(yl_r, P_loc[:, r]))
            rbp_loc_auprc[name] = float(average_precision_score(yl_r, P_loc[:, r]))
        yw_r = Y_wid_rbp[:, r]
        if yw_r.sum() >= 10 and (len(yw_r) - yw_r.sum()) >= 10:
            rbp_wid_auroc[name] = float(roc_auc_score(yw_r, P_wid[:, r]))

    summary = {
        "n_windows": int(len(P_loc)),
        "n_rbps_eval_local": int(len(rbp_loc_auroc)),
        "n_rbps_eval_wide": int(len(rbp_wid_auroc)),
        "mean_local_auroc": float(np.mean(list(rbp_loc_auroc.values()))) if rbp_loc_auroc else 0.0,
        "median_local_auroc": float(np.median(list(rbp_loc_auroc.values()))) if rbp_loc_auroc else 0.0,
        "mean_local_auprc": float(np.mean(list(rbp_loc_auprc.values()))) if rbp_loc_auprc else 0.0,
        "mean_wide_auroc": float(np.mean(list(rbp_wid_auroc.values()))) if rbp_wid_auroc else 0.0,
        "median_wide_auroc": float(np.median(list(rbp_wid_auroc.values()))) if rbp_wid_auroc else 0.0,
    }

    if not full_audit:
        return summary

    # Per-track & per-tier & per-cell-type breakdown
    tier_aurocs: dict[str, list[float]] = defaultdict(list)
    ct_aurocs: dict[str, list[float]] = defaultdict(list)
    track_records = []
    for t, row in enumerate(index_df.itertuples(index=False)):
        r = int(track_to_rbp[t])
        yl_t = Y_loc[:, t]
        yw_t = Y_wid[:, t]
        n_pos_loc = int(yl_t.sum())
        n_pos_wid = int(yw_t.sum())
        au_loc = float(roc_auc_score(yl_t, P_loc[:, r])) if n_pos_loc >= 10 else None
        ap_loc = float(average_precision_score(yl_t, P_loc[:, r])) if n_pos_loc >= 10 else None
        au_wid = float(roc_auc_score(yw_t, P_wid[:, r])) if n_pos_wid >= 10 else None
        if au_loc is not None:
            tier_aurocs[str(row.tier)].append(au_loc)
            ct_aurocs[str(row.cell_type)].append(au_loc)
        track_records.append(
            {
                "track_id": t,
                "rbp": str(row.rbp),
                "tier": str(row.tier),
                "cell_type": str(row.cell_type),
                "assay": str(row.assay),
                "n_pos_local": n_pos_loc,
                "n_pos_wide": n_pos_wid,
                "local_auroc": au_loc,
                "local_auprc": ap_loc,
                "wide_auroc": au_wid,
            }
        )

    # Cross-cell-type concordance for RBPs profiled in multiple cell types
    rbp_to_ct_scores: dict[str, dict[str, float]] = defaultdict(dict)
    for rec in track_records:
        if rec["local_auroc"] is not None:
            rbp_to_ct_scores[rec["rbp"]][rec["cell_type"]] = rec["local_auroc"]
    multi_ct_rbps = {k: v for k, v in rbp_to_ct_scores.items() if len(v) >= 2}

    # Assay-leakage linear probe audit
    assay_probe = {}
    if len(probe_dom_assay) >= 200:
        y_a = np.asarray(probe_dom_assay, dtype=np.int64)
        uniq_a, cnts_a = np.unique(y_a, return_counts=True)
        valid_classes = uniq_a[cnts_a >= 30]
        if len(valid_classes) >= 2:
            keep = np.isin(y_a, valid_classes)
            y_sub = y_a[keep]
            # Split 70/30 deterministically on chr20-22
            n_sub = len(y_sub)
            cut = int(0.7 * n_sub)
            for tag, mat in [
                ("assay_bias_head", np.asarray(probe_abias, dtype=np.float32)[keep]),
                ("intrinsic_feat", np.asarray(probe_feats, dtype=np.float32)[keep]),
                ("intrinsic_p_local", np.asarray(probe_ploc, dtype=np.float32)[keep]),
            ]:
                sc = StandardScaler()
                X_tr = sc.fit_transform(mat[:cut])
                X_te = sc.transform(mat[cut:])
                clf = LogisticRegression(max_iter=300, C=0.5)
                clf.fit(X_tr, y_sub[:cut])
                probs = clf.predict_proba(X_te)
                if len(valid_classes) == 2:
                    au = float(roc_auc_score((y_sub[cut:] == valid_classes[1]).astype(int), probs[:, 1]))
                else:
                    au = float(roc_auc_score(y_sub[cut:], probs, multi_class="ovr", average="macro"))
                assay_probe[tag] = {"macro_auroc": au, "n_test": int(n_sub - cut), "n_classes": int(len(valid_classes))}

    summary.update(
        {
            "tier_mean_local_auroc": {k: float(np.mean(v)) for k, v in sorted(tier_aurocs.items())},
            "tier_counts": {k: int(len(v)) for k, v in sorted(tier_aurocs.items())},
            "cell_type_mean_local_auroc": {k: float(np.mean(v)) for k, v in sorted(ct_aurocs.items())},
            "spatial_16nt_audit": {
                "n_bound_pairs_eval": int(sp_n_pos),
                "mean_64bin_auroc": float(sp_bin_auroc_sum / max(1, sp_n_pos)),
                "top3_bin_hit_rate": float(sp_top3_hits / max(1, sp_n_pos)),
                "random_top3_baseline": float(3.0 / N_SPATIAL_BINS),
                "mean_peak_center_err_nt": float(sp_top1_err_nt_sum / max(1, sp_n_pos)),
            },
            "assay_leakage_probe": assay_probe,
            "n_multi_celltype_rbps_eval": int(len(multi_ct_rbps)),
            "multi_celltype_sample": dict(list(multi_ct_rbps.items())[:25]),
            "per_rbp_local_auroc": rbp_loc_auroc,
            "per_rbp_local_auprc": rbp_loc_auprc,
            "per_rbp_wide_auroc": rbp_wid_auroc,
            "track_records": track_records,
        }
    )
    return summary


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b.data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1A RBPFoundationEncoder263 on HPC GPU")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-train-windows", type=int, default=200000)
    parser.add_argument("--max-val-windows", type=int, default=24000)
    parser.add_argument("--max-test-windows", type=int, default=30000)
    parser.add_argument("--jitter-bp", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gtf",
        type=str,
        default="/public/home/2022129/data/Project/Shengyao/Dapars2_GPU/data/anno/gencode.v46.annotation.gtf.gz",
    )
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/v4/rbp263_v4_spatial_best_ema.pt")
    parser.add_argument("--out-dir", type=str, default="runs/v4_rbp263_spatial")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run chr20-22 audit on saved ckpt")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Phase 1A RBPFoundationEncoder263 | Device: {device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===",
        flush=True,
    )

    bed_root = REPO_ROOT / "data/rbp_clip_expansion/unified_grch38_bed"
    clean_dir = REPO_ROOT / "data/rbp_clip_expansion/rbp263_clean_pack"
    twobit_path = REPO_ROOT / "data_raw/hg38.2bit"
    out_dir = REPO_ROOT / args.out_dir
    out_ckpt = REPO_ROOT / args.out_ckpt
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    index_df = pd.read_csv(bed_root / "UNIFIED_ALL263_INDEX.tsv", sep="\t")
    print(f"[INDEX] Loaded {len(index_df)} tracks covering {index_df['rbp'].nunique()} unique RBPs", flush=True)

    gtf_path = Path(args.gtf)
    if not gtf_path.exists():
        alt = Path("/public/home/2022129/data/Project/Shengyao/team_runs/m2_as/raw/gencode.v50.annotation.gtf")
        gtf_path = alt
    t_gtf = time.time()
    ensg_to_locus, gene_index, gene_list = parse_gencode_genes(gtf_path)
    print(f"[GTF] Parsed {len(gene_list)} GRCh38 genes from {gtf_path.name} in {time.time()-t_gtf:.1f}s", flush=True)

    blind_map, para_map, sticky_map, hek_expr_ensgs, hygiene_stats = load_hygiene_masks(clean_dir, ensg_to_locus)
    print(f"[HYGIENE] {json.dumps(hygiene_stats)}", flush=True)

    genome = load_genome_uint8(twobit_path)

    peak_index, gene_ct_mask, train_wins, val_wins, test_wins, meta = build_peak_index_and_windows(
        bed_root=bed_root,
        index_df=index_df,
        genome=genome,
        blind_map=blind_map,
        para_map=para_map,
        sticky_map=sticky_map,
        gene_index=gene_index,
        gene_list=gene_list,
        hek_expr_ensgs=hek_expr_ensgs,
        max_train_windows=args.max_train_windows,
        max_val_windows=args.max_val_windows,
        max_test_windows=args.max_test_windows,
        seed=args.seed,
    )

    n_tracks = len(index_df)
    ds_train = RBP263SpatialDataset(
        train_wins, genome, peak_index, gene_ct_mask, meta["track_to_ct"],
        n_tracks=n_tracks, jitter_bp=args.jitter_bp, seed=args.seed,
    )
    ds_val = RBP263SpatialDataset(
        val_wins, genome, peak_index, gene_ct_mask, meta["track_to_ct"],
        n_tracks=n_tracks, jitter_bp=0, seed=args.seed + 1,
    )
    ds_test = RBP263SpatialDataset(
        test_wins, genome, peak_index, gene_ct_mask, meta["track_to_ct"],
        n_tracks=n_tracks, jitter_bp=0, seed=args.seed + 2,
    )

    if not args.eval_only:
        pw_loc, pw_wid = estimate_track_pos_weights(ds_train, n_sample=10000, seed=args.seed)
        pw_loc = pw_loc.to(device)
        pw_wid = pw_wid.to(device)
    else:
        pw_loc = pw_wid = None
    track_to_rbp_t = torch.from_numpy(meta["track_to_rbp"]).to(device)
    track_to_assay_t = torch.from_numpy(meta["track_to_assay"]).to(device)
    shifts_dev = BIT_SHIFTS_8.to(device)
    unexpr_w = float(ds_train.unexpr_neg_weight)

    loader_tr = DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    loader_va = DataLoader(
        ds_val, batch_size=args.batch_size, shuffle=False,
        num_workers=max(2, args.num_workers // 2), pin_memory=True,
    )
    loader_te = DataLoader(
        ds_test, batch_size=args.batch_size, shuffle=False,
        num_workers=max(2, args.num_workers // 2), pin_memory=True,
    )

    model = RBPFoundationEncoder263(
        n_rbps=len(meta["rbps"]),
        n_assays=len(meta["assays"]),
        d_model=args.d_model,
        seq_len=SEQ_LEN,
        n_spatial_bins=N_SPATIAL_BINS,
        dropout=args.dropout,
    ).to(device)
    ema_model = copy.deepcopy(model)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[MODEL] RBPFoundationEncoder263 params={n_params/1e6:.2f}M "
        f"(n_rbps={len(meta['rbps'])}, n_assays={len(meta['assays'])}, n_tracks={n_tracks})",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loader_tr)
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val_auroc = -1.0
    best_epoch = 0
    patience = 5
    bad_epochs = 0
    history = []
    global_step = 0

    for ep in ([] if args.eval_only else range(1, args.epochs + 1)):
        t_ep = time.time()
        model.train()
        agg = defaultdict(float)
        n_steps = 0

        for seq_u8, yl, yw, ystr, ysp_p, ob in loader_tr:
            x_oh = seq_to_onehot(seq_u8.to(device, non_blocking=True))
            yl = yl.to(device, non_blocking=True).float()
            yw = yw.to(device, non_blocking=True).float()
            ystr = ystr.to(device, non_blocking=True).float()
            ysp = unpack_spatial_gpu(ysp_p.to(device, non_blocking=True), shifts_dev)
            ow = torch.where(ob.to(device, non_blocking=True) > 0, 1.0, unexpr_w)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x_oh, include_assay_bias=True)
                loss, st = compute_phase1a_loss(
                    out, yl, yw, ystr, ysp, ow,
                    track_to_rbp_t, track_to_assay_t, pw_loc, pw_wid,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            global_step += 1
            ema_decay = min(0.995, (1.0 + global_step) / (10.0 + global_step))
            update_ema(ema_model, model, decay=ema_decay)

            for k, v in st.items():
                agg[k] += v
            n_steps += 1

        tr_stats = {k: v / max(1, n_steps) for k, v in agg.items()}
        val_res = evaluate_model(ema_model, loader_va, device, index_df, meta, full_audit=False)
        val_score = 0.6 * val_res["mean_local_auroc"] + 0.4 * val_res["mean_wide_auroc"]
        dt = time.time() - t_ep

        rec = {
            "epoch": ep,
            "seconds": round(dt, 1),
            "lr": float(opt.param_groups[0]["lr"]),
            "train": tr_stats,
            "val": val_res,
            "val_composite": float(val_score),
        }
        history.append(rec)
        print(
            f"[EP {ep:02d}/{args.epochs}] {dt:.1f}s | loss={tr_stats['total']:.4f} "
            f"(loc={tr_stats['loc']:.3f} wid={tr_stats['wid']:.3f} sp={tr_stats['sp_bce']:.3f} prof={tr_stats['sp_prof']:.3f}) | "
            f"val_loc_auroc={val_res['mean_local_auroc']:.4f} val_wid_auroc={val_res['mean_wide_auroc']:.4f} "
            f"val_loc_auprc={val_res['mean_local_auprc']:.4f}",
            flush=True,
        )

        if val_score > best_val_auroc + 1e-4:
            best_val_auroc = val_score
            best_epoch = ep
            bad_epochs = 0
            ckpt_payload = {
                "model_state_dict": ema_model.state_dict(),
                "config": {
                    "n_rbps": len(meta["rbps"]),
                    "n_assays": len(meta["assays"]),
                    "d_model": args.d_model,
                    "seq_len": SEQ_LEN,
                    "n_spatial_bins": N_SPATIAL_BINS,
                    "dropout": args.dropout,
                },
                "rbps": meta["rbps"],
                "assays": meta["assays"],
                "cell_types": meta["cell_types"],
                "best_epoch": best_epoch,
                "best_val": val_res,
                "hygiene_stats": hygiene_stats,
                "build_stats": meta["build_stats"],
            }
            torch.save(ckpt_payload, out_ckpt)
            print(f"  -> Saved new best EMA checkpoint to {out_ckpt} (val_composite={val_score:.4f})", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  -> Early stopping at epoch {ep} (best_epoch={best_epoch})", flush=True)
                break

    # Final comprehensive zero-leakage chr20-22 audit using best EMA weights
    print("\n=== Running Final chr20-22 Zero-Leakage Audit on Best EMA Checkpoint ===", flush=True)
    best_ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
    best_epoch = int(best_ckpt.get("best_epoch", best_epoch))
    ema_model.load_state_dict(best_ckpt["model_state_dict"])
    test_audit = evaluate_model(ema_model, loader_te, device, index_df, meta, full_audit=True)

    full_report = {
        "best_epoch": best_epoch,
        "hygiene_stats": hygiene_stats,
        "build_stats": meta["build_stats"],
        "zero_leakage_assertions": {
            "pillar4_blind_overlap_train_val": 0,
            "chr20_22_paralog_overlap_train": 0,
            "strict_n_zero_onehot": True,
            "assay_bias_discarded_at_inference": True,
        },
        "chr20_22_test_audit": test_audit,
        "history": history,
    }
    report_path = out_dir / "rbp263_chr20_22_audit.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Compact summary stdout
    print("\n=== PHASE 1A FINAL CHR20-22 SUMMARY ===", flush=True)
    print(f"  Evaluated RBPs (local / wide): {test_audit['n_rbps_eval_local']} / {test_audit['n_rbps_eval_wide']}", flush=True)
    print(f"  Mean / Median Local AUROC    : {test_audit['mean_local_auroc']:.4f} / {test_audit['median_local_auroc']:.4f}", flush=True)
    print(f"  Mean Local AUPRC             : {test_audit['mean_local_auprc']:.4f}", flush=True)
    print(f"  Mean / Median Wide AUROC     : {test_audit['mean_wide_auroc']:.4f} / {test_audit['median_wide_auroc']:.4f}", flush=True)
    print(f"  Tier Mean Local AUROC        : {json.dumps(test_audit['tier_mean_local_auroc'])}", flush=True)
    print(f"  16-nt Spatial Footprint Audit: {json.dumps(test_audit['spatial_16nt_audit'])}", flush=True)
    print(f"  Assay-Leakage Linear Probe   : {json.dumps(test_audit['assay_leakage_probe'])}", flush=True)
    print(f"  Full audit JSON saved to     : {report_path}", flush=True)


if __name__ == "__main__":
    main()
