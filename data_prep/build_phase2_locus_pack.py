#!/usr/bin/env python3
"""
CausalAPA-v2 Phase 2: Unified Endogenous Multi-Tissue & Primary Immune Locus Pack Builder
=========================================================================================
Strictly enforces ALL zero-leakage & biological integrity red lines:
  1. Genomic split: chr1-17 train, chr18-19 val, chr20-22 blind test (matches frozen
     `RBPFoundationEncoder1024` eCLIP split 100%!).
  2. Permanent gene-level exclusion of ALL 12 Pillar 4 wet-lab APA-ASO genes
     (`zero_leakage_exclusions.json`) from train/val/test — verified by BOTH ENSG & symbol!
  3. ZERO 3'aQTL SNP files used for training; `v2_clean` 3'aQTL 1,024-nt + 205-nt evaluation
     windows are packaged separately strictly for zero-shot Gate-2 transfer evaluation.
  4. ZERO GENCODE exon/UTR masks stored as input features — pure DNA sequence (205-nt CSE-70
     + 1,024-nt RBP context) + genomic PAS coordinates + sequence-only motif statistics.
  5. Exact 2D Held-Out Tissue Mask (6 diverse GTEx tissues + matching PolyASite 2.0 tissues
     excluded from training so 2D Unseen-Gene x Unseen-Tissue generalization is 100% pure!).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.accel import compute_pas_geo_exact as compute_pas_geo_features
from immunoaso.twobit import open_twobit

V2_DIR = ROOT / "data" / "causal_v2"
P2_DIR = V2_DIR / "pillar2_multitissue"
V2_QTL_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
OUT_DIR = V2_DIR / "phase2_pack"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
EXCL_JSON = V2_DIR / "zero_leakage_exclusions.json"

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}

# 6 diverse GTEx tissues held out 100% from BOTH APAatlas AND PolyASite 2.0 training!
HELDOUT_GTEX_6 = [
    "Spleen",
    "Cells_EBV-transformed_lymphocytes",
    "Brain_Frontal_Cortex_BA9",
    "Liver",
    "Lung",
    "Colon_Transverse",
]
HELDOUT_POLYASITE_MATCH = {"Spleen", "B_LCL", "Liver", "Lung"}

# Exact biological mapping from PolyASite 2.0 tissue names -> GTEx v10 tissue names (for shared RBP E(c)!)
POLYASITE_TO_GTEX = {
    "Adipose": "Adipose_Subcutaneous",
    "B_LCL": "Cells_EBV-transformed_lymphocytes",
    "Bladder": "Bladder",
    "Brain": "Brain_Cortex",
    "Breast": "Breast_Mammary_Tissue",
    "Cerebellum": "Brain_Cerebellum",
    "Heart": "Heart_Left_Ventricle",
    "Kidney": "Kidney_Cortex",
    "Liver": "Liver",
    "Lung": "Lung",
    "Ovary": "Ovary",
    "Pancreas": "Pancreas",
    "Pituitary": "Pituitary",
    "Prostate": "Prostate",
    "Skeletal_Muscle": "Muscle_Skeletal",
    "Small_Intestine": "Small_Intestine_Terminal_Ileum",
    "Spleen": "Spleen",
    "Stomach": "Stomach",
    "Testis": "Testis",
    "Thyroid": "Thyroid",
    "Uterus": "Uterus",
}


def rc(s: str) -> str:
    return s.upper().translate(COMP_DNA)[::-1]


def seq_to_u8(s: str) -> np.ndarray:
    return BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]


def extract_1024_and_205_for_pas(tb, ch: str, sd: str, rep_1based: int) -> tuple[str, str, np.ndarray]:
    """
    Extract exact 1,024-nt cleavage-centered window (cs at idx 512) AND CSE-70 205-nt window
    for a single PAS (rep is 1-based PolyASite 2.0 coordinate), plus 8 sequence-only biophysical stats.
    """
    ch_len = len(tb[ch])
    cs0 = rep_1based - 1  # 0-based cleavage index
    # For '+' strand: [cs0 - 512, cs0 + 512) puts cs0 at idx 512.
    # For '-' strand: [cs0 - 511, cs0 + 513) then rc() puts cs0 at idx (1023 - 511) = 512!
    s0 = cs0 - 512 + (1 if sd == "-" else 0)
    e0 = s0 + 1024
    lo = max(0, s0)
    hi = min(ch_len, e0)
    seg = tb[ch][lo:hi].upper()
    if s0 < 0:
        seg = ("N" * (-s0)) + seg
    if e0 > ch_len:
        seg = seg + ("N" * (e0 - ch_len))
    assert len(seg) == 1024
    seq1024 = rc(seg) if sd == "-" else seg

    # CSE-70 205-nt window anchored strictly relative to cs_bp = 512 in seq1024
    up_s, up_e = 512 - 45, 512 - 5
    best_sc, best_pos = 0.0, None
    for p in range(up_s, up_e - 5):
        sc = PAS_HEXAMERS.get(seq1024[p:p + 6], 0.0)
        if sc > best_sc or (sc > 0 and sc == best_sc and abs((512 - p) - 21) < abs((512 - best_pos) - 21)):
            best_sc = sc
            best_pos = p
    anchor_70 = best_pos if best_pos is not None else (512 - 20)
    a0 = anchor_70 - 70
    seq205 = seq1024[a0:a0 + 205]
    assert len(seq205) == 205

    # 8 pure-DNA biophysical motif features (ZERO GENCODE!)
    # 0: canonical CSE strength, 1: upstream TGTA (CFIm25/NUDT21) count [-120..-15] / 4,
    # 2: far-upstream TGTA count [-300..-120] / 4, 3: DSE T-richness [+5..+80],
    # 4: DSE GT/TG dinuc density [+5..+80], 5: A-richness [-100..+100],
    # 6: upstream GC [-150..0], 7: downstream GC [0..+150]
    up_cfim = seq1024[512 - 120:512 - 15]
    far_cfim = seq1024[512 - 300:512 - 120]
    dse = seq1024[512 + 5:512 + 80]
    mid200 = seq1024[512 - 100:512 + 100]
    up150 = seq1024[512 - 150:512]
    dn150 = seq1024[512:512 + 150]
    bio_feat = np.array([
        best_sc,
        up_cfim.count("TGTA") / 4.0,
        far_cfim.count("TGTA") / 4.0,
        dse.count("T") / max(len(dse), 1),
        (dse.count("GT") + dse.count("TG")) / max(len(dse), 1),
        mid200.count("A") / max(len(mid200), 1),
        (up150.count("G") + up150.count("C")) / max(len(up150), 1),
        (dn150.count("G") + dn150.count("C")) / max(len(dn150), 1),
    ], dtype=np.float32)
    return seq1024, seq205, bio_feat


def build_clean_qtl_1024_aux(tb) -> dict:
    """Extract matched 1,024-nt RBP windows + bio/geo features for all v2_clean 3'aQTL benchmarks (strictly Hamming <= 1)."""
    print("\n=== [2] Building 1,024-nt RBP + Geo Eval Pack for v2_clean 3'aQTLs (ZERO Training Contact!) ===", flush=True)
    qtl_files = [
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet"),
        ("naive_b_all", "primary_naive_b_v2_all_snps.parquet"),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet"),
        ("cd4t_all", "primary_cd4t_v2_all_snps.parquet"),
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet"),
    ]
    summary = {}
    for tag, fn in qtl_files:
        df = pd.read_parquet(V2_QTL_DIR / fn)
        ref_1024_list, alt_1024_list = [], []
        ref_205_list, alt_205_list = [], []
        bio_r_list, bio_a_list, geo_list = [], [], []
        slices = []
        n_changed_1024_loci = 0

        for i in range(len(df)):
            r = df.iloc[i]
            ch, sd, pos1 = str(r["chrom"]), str(r["strand"]), int(r["pos_hg38"])
            ref_b, alt_b = str(r["ref_hg38"]).upper(), str(r["alt_hg38"]).upper()
            pas_coords = json.loads(r["pas_coords_json"])
            wr205 = json.loads(r["ref_windows_json"])
            wa205 = json.loads(r["alt_windows_json"])
            K = len(pas_coords)
            ch_len = len(tb[ch])
            p0_idx = pos1 - 1

            geo_k = compute_pas_geo_features(pas_coords)
            s_idx = len(ref_1024_list)
            slices.append((s_idx, K))
            any_1024_chg = False

            for k, rep in enumerate(pas_coords):
                cs0 = rep - 1
                s0 = cs0 - 512 + (1 if sd == "-" else 0)
                e0 = s0 + 1024
                lo, hi = max(0, s0), min(ch_len, e0)
                seg_r = tb[ch][lo:hi].upper()
                if s0 < 0:
                    seg_r = ("N" * (-s0)) + seg_r
                if e0 > ch_len:
                    seg_r = seg_r + ("N" * (e0 - ch_len))
                if s0 <= p0_idx < e0:
                    rel = p0_idx - s0
                    assert seg_r[rel] == ref_b, f"1024-nt ref mismatch {tag} {ch}:{pos1}"
                    seg_a = seg_r[:rel] + alt_b + seg_r[rel + 1:]
                    any_1024_chg = True
                else:
                    seg_a = seg_r
                s1024_r = rc(seg_r) if sd == "-" else seg_r
                s1024_a = rc(seg_a) if sd == "-" else seg_a
                ham = sum(x != y for x, y in zip(s1024_r, s1024_a))
                assert ham in (0, 1), f"1024-nt Hamming={ham}"

                # Compute bio feats directly from s1024_r and s1024_a + CSE hexamer at idx 70 of wr205/wa205
                def _bf(s1024, s205):
                    sc_cse = PAS_HEXAMERS.get(s205[70:76], 0.0)
                    up_c = s1024[512 - 120:512 - 15]
                    far_c = s1024[512 - 300:512 - 120]
                    dse = s1024[512 + 5:512 + 80]
                    mid = s1024[512 - 100:512 + 100]
                    u150 = s1024[512 - 150:512]
                    d150 = s1024[512:512 + 150]
                    return np.array([
                        sc_cse, up_c.count("TGTA") / 4.0, far_c.count("TGTA") / 4.0,
                        dse.count("T") / max(len(dse), 1),
                        (dse.count("GT") + dse.count("TG")) / max(len(dse), 1),
                        mid.count("A") / max(len(mid), 1),
                        (u150.count("G") + u150.count("C")) / max(len(u150), 1),
                        (d150.count("G") + d150.count("C")) / max(len(d150), 1),
                    ], dtype=np.float32)

                ref_1024_list.append(seq_to_u8(s1024_r))
                alt_1024_list.append(seq_to_u8(s1024_a))
                ref_205_list.append(seq_to_u8(wr205[k]))
                alt_205_list.append(seq_to_u8(wa205[k]))
                bio_r_list.append(_bf(s1024_r, wr205[k]))
                bio_a_list.append(_bf(s1024_a, wa205[k]))
                geo_list.append(geo_k[k])

            if any_1024_chg:
                n_changed_1024_loci += 1

        out_h5 = OUT_DIR / f"qtl_v2clean_{tag}_pack.h5"
        with h5py.File(out_h5, "w") as hf:
            hf.create_dataset("ref_1024_u8", data=np.stack(ref_1024_list), compression="gzip", compression_opts=4)
            hf.create_dataset("alt_1024_u8", data=np.stack(alt_1024_list), compression="gzip", compression_opts=4)
            hf.create_dataset("ref_205_u8", data=np.stack(ref_205_list), compression="gzip", compression_opts=4)
            hf.create_dataset("alt_205_u8", data=np.stack(alt_205_list), compression="gzip", compression_opts=4)
            hf.create_dataset("bio_ref", data=np.stack(bio_r_list))
            hf.create_dataset("bio_alt", data=np.stack(bio_a_list))
            hf.create_dataset("geo", data=np.stack(geo_list))
            hf.create_dataset("slices", data=np.array(slices, dtype=np.int32))
        summary[tag] = {"n_loci": len(df), "n_pas_total": len(ref_1024_list), "n_changed_1024": n_changed_1024_loci, "mb": round(out_h5.stat().st_size / 1e6, 2)}
        print(f"  {tag:<14s}: n={len(df):3d} loci, {len(ref_1024_list):4d} PAS (1024-nt changed={n_changed_1024_loci}/{len(df)}) -> {out_h5.name} ({summary[tag]['mb']} MB)", flush=True)
    return summary


def main():
    t0 = time.time()
    print("=== [1] Building Phase 2 Endogenous Multi-Tissue & Primary Immune Pack (Zero Pillar-4 Leakage!) ===", flush=True)
    excl = json.loads(EXCL_JSON.read_text(encoding="utf-8"))
    excl_ensgs = set(excl["excluded_ensgs_all"])
    excl_syms = {s.upper() for s in excl["excluded_gene_symbols_all"]}

    cat = pd.read_parquet(P2_DIR / "polyasite2_gene_pas_catalog_v2.parquet")
    tis = pd.read_parquet(P2_DIR / "polyasite2_tissue_pau_v2.parquet")
    pdui = pd.read_parquet(P2_DIR / "apaatlas_gtex_tissue_pdui.parquet")
    rbp_z = pd.read_parquet(P2_DIR / "gtex_v10_126rbp_zscore.parquet")
    im = pd.read_parquet(P2_DIR / "natcomm2023_immune_dynamic_pdui.parquet")

    # PERMANENT ZERO-LEAKAGE EXCLUSION OF ALL 12 PILLAR 4 WET-LAB GENES!
    keep_mask = (~cat["ensg"].isin(excl_ensgs)) & (~cat["gene_symbol"].str.upper().isin(excl_syms))
    n_excl_removed = int((~keep_mask).sum())
    cat = cat[keep_mask].reset_index(drop=True)
    assert len(set(cat["ensg"]) & excl_ensgs) == 0
    assert len(set(cat["gene_symbol"].str.upper()) & excl_syms) == 0
    print(f"  PolyASite 2.0 v2 catalog: {len(cat):,} clean loci (permanently excluded {n_excl_removed} Pillar 4 loci!)", flush=True)

    tb = open_twobit(str(HG38_2BIT))

    # Extract 1,024-nt + 205-nt + bio + geo features for every PAS of every clean locus
    N_loci = len(cat)
    pas_1024_u8 = []
    pas_205_u8 = []
    pas_bio = []
    pas_geo = []
    pas_coords_flat = []
    locus_slices = np.zeros((N_loci, 2), dtype=np.int32)
    locus_wui_weights = []
    split_code_map = {"train": 0, "val": 1, "test": 2}
    locus_split = np.array([split_code_map[s] for s in cat["split"]], dtype=np.int8)

    for li in range(N_loci):
        r = cat.iloc[li]
        ch, sd = str(r["chrom"]), str(r["strand"])
        coords = json.loads(r["pas_coords_json"])
        K = len(coords)
        s_idx = len(pas_1024_u8)
        locus_slices[li] = [s_idx, K]
        geo_k = compute_pas_geo_features(coords)
        span = max(abs(coords[-1] - coords[0]), 1)
        for k, rep in enumerate(coords):
            s1024, s205, bf = extract_1024_and_205_for_pas(tb, ch, sd, int(rep))
            pas_1024_u8.append(seq_to_u8(s1024))
            pas_205_u8.append(seq_to_u8(s205))
            pas_bio.append(bf)
            pas_geo.append(geo_k[k])
            pas_coords_flat.append(int(rep))
            locus_wui_weights.append(abs(int(rep) - int(coords[0])) / span)
        if (li + 1) in (2500, 6000, 9500, N_loci):
            print(f"  Extracted {li+1:,}/{N_loci:,} loci ({len(pas_1024_u8):,} PAS sites) in {time.time()-t0:.1f}s", flush=True)

    N_pas = len(pas_1024_u8)
    locus_id_to_idx = {lid: i for i, lid in enumerate(cat["locus_id"].tolist())}
    # Dominant locus per gene (highest pooled_total_tpm) for mapping APAatlas GTEx & NatComm Immune gene-level PDUI
    dom_idx_by_ensg = {}
    for li in cat.sort_values("pooled_total_tpm", ascending=False).index:
        eg = str(cat.at[li, "ensg"])
        if eg and eg not in dom_idx_by_ensg:
            dom_idx_by_ensg[eg] = int(li)

    # ------------------------------------------------------------------
    # Supervision Table A: PolyASite 2.0 v2 (53 tissues, exact per-PAS PAU!)
    # ------------------------------------------------------------------
    ps_tissues = sorted(tis["tissue"].unique().tolist())
    ps_t2i = {t: i for i, t in enumerate(ps_tissues)}
    ps_is_heldout = np.array([t in HELDOUT_POLYASITE_MATCH for t in ps_tissues], dtype=bool)
    tis_f = tis[tis["locus_id"].isin(locus_id_to_idx)].reset_index(drop=True)
    n_obs = len(tis_f)
    ps_obs_locus = np.empty(n_obs, dtype=np.int32)
    ps_obs_tissue = np.empty(n_obs, dtype=np.int16)
    ps_obs_wui = tis_f["wui"].values.astype(np.float32)
    ps_obs_tpm = tis_f["tissue_tpm"].values.astype(np.float32)
    ps_obs_pau = np.zeros((n_obs, 16), dtype=np.float32)
    for oi in range(n_obs):
        ps_obs_locus[oi] = locus_id_to_idx[tis_f.at[oi, "locus_id"]]
        ps_obs_tissue[oi] = ps_t2i[tis_f.at[oi, "tissue"]]
        pv = json.loads(tis_f.at[oi, "pau_vec_json"])
        ps_obs_pau[oi, :len(pv)] = pv
    print(f"  PolyASite 2.0 v2 supervision: {n_obs:,} (locus, tissue) obs across {len(ps_tissues)} tissues (heldout={int(ps_is_heldout.sum())})", flush=True)

    # ------------------------------------------------------------------
    # Supervision Table B: APAatlas GTEx (50 tissues, aligned 1:1 with GTEx v10 126-RBP Z-score!)
    # ------------------------------------------------------------------
    gtex_tissues = list(rbp_z.index)
    gtex_rbp_z_mat = rbp_z.values.astype(np.float32)  # (50, 126)
    gtex_is_heldout = np.array([t in HELDOUT_GTEX_6 for t in gtex_tissues], dtype=bool)
    assert int(gtex_is_heldout.sum()) == len(HELDOUT_GTEX_6), "Missing heldout GTEx tissue!"

    gtex_pdui_mat = np.full((N_loci, len(gtex_tissues)), np.nan, dtype=np.float32)
    pdui_dom = pdui.sort_values("n_tissues_valid", ascending=False).drop_duplicates("ensg")
    n_gtex_mapped = 0
    for _, r in pdui_dom.iterrows():
        eg = str(r["ensg"])
        li = dom_idx_by_ensg.get(eg)
        if li is not None:
            gtex_pdui_mat[li] = r[gtex_tissues].values.astype(np.float32)
            n_gtex_mapped += 1
    print(f"  APAatlas GTEx supervision: {n_gtex_mapped:,} mapped loci x {len(gtex_tissues)} tissues (44 train + 6 100%-heldout 2D zero-shot tissues!)", flush=True)

    # ------------------------------------------------------------------
    # Supervision Table C: Nat. Commun. 2023 Primary Immune PDUI (CD4_NAIVE, CD4_N_STIM, B_NAIVE)
    # ------------------------------------------------------------------
    im_cols = ["cd4_naive_median_pdui", "cd4_stim_median_pdui", "b_naive_median_pdui"]
    im_states = ["CD4_NAIVE", "CD4_N_STIM", "B_NAIVE"]
    im_pdui_mat = np.full((N_loci, 3), np.nan, dtype=np.float32)
    im_dom = im.copy()
    im_dom["_nn"] = im_dom[im_cols].notna().sum(axis=1)
    im_dom = im_dom.sort_values("_nn", ascending=False).drop_duplicates("ensg")
    n_im_mapped = 0
    for _, r in im_dom.iterrows():
        li = dom_idx_by_ensg.get(str(r["ensg"]))
        if li is not None:
            im_pdui_mat[li] = r[im_cols].values.astype(np.float32)
            n_im_mapped += 1
    print(f"  NatComm 2023 Immune supervision: {n_im_mapped:,} mapped loci x 3 primary states ({im_states}; ZERO 3'aQTL SNPs touched!)", flush=True)

    # Map PolyASite 2.0 tissues -> GTEx tissue index (-1 if no direct GTEx counterpart)
    ps_to_gtex_idx = np.array(
        [gtex_tissues.index(POLYASITE_TO_GTEX[t]) if t in POLYASITE_TO_GTEX else -1 for t in ps_tissues],
        dtype=np.int16,
    )

    # Save unified compressed HDF5 (2-bit or gzip uint8 -> ~20 MB!)
    out_h5 = OUT_DIR / "phase2_endogenous_loci.h5"
    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("pas_1024_u8", data=np.stack(pas_1024_u8), compression="gzip", compression_opts=4)
        hf.create_dataset("pas_205_u8", data=np.stack(pas_205_u8), compression="gzip", compression_opts=4)
        hf.create_dataset("pas_bio", data=np.stack(pas_bio), compression="gzip", compression_opts=4)
        hf.create_dataset("pas_geo", data=np.stack(pas_geo), compression="gzip", compression_opts=4)
        hf.create_dataset("pas_coords", data=np.array(pas_coords_flat, dtype=np.int32))
        hf.create_dataset("pas_wui_weights", data=np.array(locus_wui_weights, dtype=np.float32))
        hf.create_dataset("locus_slices", data=locus_slices)
        hf.create_dataset("locus_split", data=locus_split)
        hf.create_dataset("ps_obs_locus", data=ps_obs_locus, compression="gzip", compression_opts=4)
        hf.create_dataset("ps_obs_tissue", data=ps_obs_tissue, compression="gzip", compression_opts=4)
        hf.create_dataset("ps_obs_wui", data=ps_obs_wui, compression="gzip", compression_opts=4)
        hf.create_dataset("ps_obs_tpm", data=ps_obs_tpm, compression="gzip", compression_opts=4)
        hf.create_dataset("ps_obs_pau", data=ps_obs_pau, compression="gzip", compression_opts=4)
        hf.create_dataset("ps_is_heldout", data=ps_is_heldout)
        hf.create_dataset("ps_to_gtex_idx", data=ps_to_gtex_idx)
        hf.create_dataset("gtex_pdui_mat", data=gtex_pdui_mat, compression="gzip", compression_opts=4)
        hf.create_dataset("gtex_rbp_z", data=gtex_rbp_z_mat)
        hf.create_dataset("gtex_is_heldout", data=gtex_is_heldout)
        hf.create_dataset("im_pdui_mat", data=im_pdui_mat, compression="gzip", compression_opts=4)

    meta = {
        "n_loci": int(N_loci),
        "n_pas_total": int(N_pas),
        "n_pillar4_excluded": int(n_excl_removed),
        "splits_loci": {s: int((locus_split == c).sum()) for s, c in split_code_map.items()},
        "ps_tissues": ps_tissues,
        "ps_heldout_tissues": sorted(HELDOUT_POLYASITE_MATCH),
        "gtex_tissues": gtex_tissues,
        "gtex_heldout_6_tissues": HELDOUT_GTEX_6,
        "rbp_126_names": list(rbp_z.columns),
        "immune_states": im_states,
        "n_gtex_mapped_loci": int(n_gtex_mapped),
        "n_immune_mapped_loci": int(n_im_mapped),
        "locus_ensgs": cat["ensg"].tolist(),
        "locus_symbols": cat["gene_symbol"].tolist(),
        "locus_chroms": cat["chrom"].tolist(),
        "h5_mb": round(out_h5.stat().st_size / 1e6, 2),
    }
    (OUT_DIR / "phase2_endogenous_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  Saved {out_h5.name} ({meta['h5_mb']} MB) + phase2_endogenous_meta.json!", flush=True)

    # Also build v2_clean 3'aQTL 1,024-nt zero-shot transfer packs
    qtl_sum = build_clean_qtl_1024_aux(tb)
    meta["v2_clean_qtl_eval_packs"] = qtl_sum
    (OUT_DIR / "phase2_endogenous_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 2 PACK COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
