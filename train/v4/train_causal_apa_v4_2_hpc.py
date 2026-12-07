#!/usr/bin/env python3
"""Phase 1B v4.2: Multi-Cohort 146-RBP (14 Core CPA Subunits) CausalAPA Trainer & Fusion Ablation.

Upgrades Module 3 (`CausalAPAv4`) by unifying three strictly non-NA human RBP-knockdown cohorts
across four cell types (HEK293T, HepG2, K562, BE(2)-C) covering 146 unique RBPs including all
14 core cleavage & polyadenylation (CPA) subunits:
  - Cohort 0 (canonical WUI anchor): GSE290282 HEK293T (33 QC-pass RBPs, KD>=50%, finite delta_wui)
  - Cohort 1 & 2: ENCODE LABRAT HepG2 & K562 (107 RBPs, strictly finite raw_dpsi, ZERO NA->0 fill!)
  - Cohort 3: TREND-DB BE(2)-C (34 RBPs including CPSF1/2/3/3L/4/6/7, CSTF1/2/2T/3, FIP1L1,
    NUDT21, PABPN1; all real affected pairs + 1:1 expressed unaffected controls)

Strict Route I zero-leakage guarantees:
  1. Across ALL 3 cohorts: chr1..17 train, chr18..19 val, chr20..22 test.
  2. Pillar-4 blind holdout genes (+/-10 kb) purged from train & val of ALL 3 cohorts.
  3. Ensembl BioMart chr20-22 paralogs (perc_id >= 30%) purged from train of ALL 3 cohorts.
  4. Double zero-shot (5-fold Leave-RBP-Out & Leave-Family-Out on GSE290282 chr20-22) purges
     every held-out RBP (and family) from ALL 3 cohorts during training (zero cross-cohort leakage!).
  5. Platform nuisance scale (`cohort_log_scale`) is strictly discarded (`cohort_id=None`, scale=1.0)
     at canonical GSE290282 and downstream primary B-cell/SLE inference.

Includes head-to-head Frozen Modular Fusion vs Unfrozen-Last-Layer End-to-End Fine-Tuning ablation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from immunoaso.models.causal_apa_v4 import (
    CORE_APA_CONTEXT_RBPS,
    CausalAPAv4,
    N_ZONES,
    compute_causal_apa_v4_loss,
    pool_spatial_zones,
)
from train.v4.extract_esm2_embeddings_hpc import embed_protein_sequence
from train.v4.train_causal_apa_v4_hpc import (
    RBP_FAMILY_CLUSTERS,
    align_205_cse,
    build_rbp_graph_and_imputation,
    compute_metrics,
    fetch_oriented_seq,
    load_cis_encoder_v2,
    load_rbp263_encoder,
    seq_str_to_onehot_nl4,
)

CORE_CPA_14 = {
    "CPSF1", "CPSF2", "CPSF3", "CPSF3L", "CPSF4", "CPSF6", "CPSF7",
    "CSTF1", "CSTF2", "CSTF2T", "CSTF3", "FIP1L1", "NUDT21", "PABPN1",
}

# Extended paralog/complex clusters for strict cross-cohort Leave-Family-Out zero-shot validation
EXTENDED_FAMILY_CLUSTERS = dict(RBP_FAMILY_CLUSTERS)
EXTENDED_FAMILY_CLUSTERS.update(
    {
        "CPSF7": "CFIm",
        "CSTF1": "CSTF",
        "CSTF2": "CSTF",
        "CSTF2T": "CSTF",
        "CSTF3": "CSTF",
        "CPSF1": "CPSF_CORE",
        "CPSF2": "CPSF_CORE",
        "CPSF3": "CPSF_CORE",
        "CPSF3L": "CPSF_CORE",
        "CPSF4": "CPSF_CORE",
        "FIP1L1": "CPSF_CORE",
        "PCBP2": "PCBP",
        "HNRNPH1": "HNRNPFH",
        "SRSF1": "SRSF",
        "SRSF3": "SRSF",
        "SRSF7": "SRSF",
        "TIA1": "TIA",
        "TIAL1": "TIA",
        "U2AF1": "U2AF",
        "U2AF2": "U2AF",
    }
)


def ensure_esm2_287_embeddings(clean_dir: Path, device: torch.device) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Incrementally embed any newly added UniProt RBPs (e.g. CPSF3L, CSTF1, CSTF3) into ESM-2 pack."""
    out_287 = clean_dir / "esm2_650m_rbp287_embeddings.pt"
    base_284 = clean_dir / "esm2_650m_rbp284_embeddings.pt"
    uni_p = clean_dir / "rbp_uniprot_sequences.json"

    uni_raw = json.loads(uni_p.read_text(encoding="utf-8"))
    seq_map = uni_raw["sequences"] if ("sequences" in uni_raw and isinstance(uni_raw["sequences"], dict)) else uni_raw
    target_rbps = sorted(seq_map.keys())

    if out_287.exists():
        pack = torch.load(out_287, map_location="cpu", weights_only=False)
        if set(target_rbps).issubset(set(pack["rbps"])):
            all_rbps = list(pack["rbps"])
            raw_np = pack["embeddings_raw"].float().numpy()
            c = raw_np - raw_np.mean(axis=0, keepdims=True)
            l2 = (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
            print(f"[ESM2] Loaded cached {out_287.name} ({len(all_rbps)} RBPs)", flush=True)
            return all_rbps, raw_np, l2

    base_pack = torch.load(base_284, map_location="cpu", weights_only=False)
    emb_dict = {r: base_pack["embeddings_raw"][i].clone() for i, r in enumerate(base_pack["rbps"])}
    len_dict = {r: int(base_pack["lengths_aa"][i]) for i, r in enumerate(base_pack["rbps"])}
    missing = [r for r in target_rbps if r not in emb_dict]

    if missing:
        from transformers import AutoModel, AutoTokenizer

        t0 = time.time()
        model_dir = REPO_ROOT / "checkpoints/pretrained/esm2_t33_650M_UR50D"
        print(f"[ESM2] Incrementally embedding {len(missing)} new RBPs: {missing}", flush=True)
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        mod = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
        for r in missing:
            entry = seq_map[r]
            seq = entry["sequence"] if isinstance(entry, dict) else str(entry)
            emb_dict[r] = embed_protein_sequence(seq, tok, mod, device)
            len_dict[r] = len(seq)
        del mod, tok
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[ESM2] Embedded {len(missing)} new RBPs in {time.time()-t0:.1f}s", flush=True)

    all_rbps = sorted(emb_dict.keys())
    raw_mat = torch.stack([emb_dict[r] for r in all_rbps], dim=0)
    norm_mat = F.normalize(raw_mat, p=2, dim=-1)
    torch.save(
        {
            "model_name": "facebook/esm2_t33_650M_UR50D",
            "rbps": all_rbps,
            "lengths_aa": [len_dict[r] for r in all_rbps],
            "embeddings_raw": raw_mat,
            "embeddings_l2": norm_mat,
            "dim": int(raw_mat.size(1)),
        },
        out_287,
    )
    raw_np = raw_mat.float().numpy()
    c = raw_np - raw_np.mean(axis=0, keepdims=True)
    l2 = (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    print(f"[ESM2] Saved {out_287.name} ({len(all_rbps)} RBPs)", flush=True)
    return all_rbps, raw_np, l2


def parse_locus_coords(locus_id: str) -> tuple[str, str, int, int] | None:
    """Parse `chr:strand:prox-dist` or `chr:strand:ENSG:prox-dist` into (chrom, strand, prox, dist)."""
    parts = str(locus_id).split(":")
    if len(parts) not in (3, 4):
        return None
    ch, st = parts[0], parts[1]
    span_s = parts[-1]
    if st not in ("+", "-") or "-" not in span_s:
        return None
    try:
        a, b = span_s.split("-", 1)
        prox, dist = int(a), int(b)
    except ValueError:
        return None
    if abs(dist - prox) < 10:
        return None
    return ch, st, prox, dist


def build_unified_3cohort_dataframe(
    causal_dir: Path,
    p3_dir: Path,
    cat_path: Path,
    clean_dir: Path,
    all_rbps_set: set[str],
    chrom_sizes: dict[str, int],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Build harmonized strictly non-NA multi-cohort KD dataframe across GSE290282 + LABRAT + TREND-DB."""
    rng = np.random.default_rng(seed)

    # Zero-leakage exclusion sets
    blind_df = pd.read_csv(clean_dir / "HOLDOUT_BLIND_GENES_GRCH38.tsv", sep="\t")
    blind_ensgs = set(blind_df["ensg"].astype(str).str.split(".").str[0])
    para_df = pd.read_csv(clean_dir / "ensembl_chr20_22_paralogs.tsv", sep="\t")
    para_ensgs = set(
        para_df.loc[para_df["perc_id"] >= 30.0, "paralog_ensg"].astype(str).str.split(".").str[0]
    )

    # PolyASite 2.0 pooled basal WUI map (for LABRAT / TREND-DB loci where matched)
    cat = pd.read_parquet(cat_path)
    lid_to_wui = dict(zip(cat["locus_id"].astype(str), cat["pooled_wui"].astype(float)))
    ensg_to_wui = (
        cat.assign(ensg_c=cat["ensg"].astype(str).str.split(".").str[0])
        .groupby("ensg_c")["pooled_wui"]
        .mean()
        .to_dict()
    )

    frames = []

    # -------------------------------------------------------------------------
    # Cohort 0: GSE290282 HEK293T (33 QC-pass RBPs, canonical WUI anchor)
    # -------------------------------------------------------------------------
    df_gse = pd.read_parquet(causal_dir / "gse290282_tandem3utr_delta_apa.parquet")
    qc_df = pd.read_csv(causal_dir / "gse290282_kd_efficiency_qc.tsv", sep="\t")
    qc_rbps = sorted(qc_df.loc[qc_df["kd_qc_pass_gt50pct"].astype(bool), "rbp"].astype(str).unique().tolist())
    df_gse = df_gse[
        df_gse["rbp"].isin(qc_rbps)
        & df_gse["split"].isin(["train", "val", "test"])
        & np.isfinite(df_gse["delta_wui"])
    ].copy()
    df_gse["ensg_clean"] = df_gse["ensg"].astype(str).str.split(".").str[0]
    df_gse["locus_key"] = (
        df_gse["chrom"].astype(str) + ":" + df_gse["strand"].astype(str) + ":"
        + df_gse["proximal_coord"].astype(int).astype(str) + "-" + df_gse["distal_coord"].astype(int).astype(str)
    )
    f0 = pd.DataFrame(
        {
            "cohort": "GSE290282_HEK293T",
            "cohort_id": 0,
            "rbp": df_gse["rbp"].astype(str),
            "ensg_clean": df_gse["ensg_clean"],
            "chrom": df_gse["chrom"].astype(str),
            "strand": df_gse["strand"].astype(str),
            "proximal_coord": df_gse["proximal_coord"].astype(int),
            "distal_coord": df_gse["distal_coord"].astype(int),
            "utr_span_bp": df_gse["utr_span_bp"].astype(int),
            "locus_key": df_gse["locus_key"],
            "split": df_gse["split"].astype(str),
            "y": df_gse["delta_wui"].astype(np.float32),
            "is_sig": df_gse["sig_apa_shift"].astype(bool),
            "wui_nt": df_gse["wui_nt"].astype(np.float32),
            "wui_mask": 1.0,
            "sample_weight": 1.20,
        }
    )
    frames.append(f0)

    # -------------------------------------------------------------------------
    # Cohort 1 & 2: ENCODE LABRAT HepG2 & K562 (strictly finite raw_dpsi, ZERO NA->0!)
    # -------------------------------------------------------------------------
    df_lab = pd.read_parquet(p3_dir / "labrat_tandem_cleaned_dpsi05_v2.parquet")
    df_lab = df_lab[
        np.isfinite(df_lab["raw_dpsi"])
        & df_lab["split"].isin(["train", "val", "test"])
        & df_lab["rbp"].astype(str).isin(all_rbps_set)
    ].copy()
    parsed_l = [parse_locus_coords(x) for x in df_lab["locus_id"].astype(str)]
    keep_l = [p is not None and p[0] in chrom_sizes for p in parsed_l]
    df_lab = df_lab[keep_l].copy()
    parsed_l = [p for p in parsed_l if p is not None and p[0] in chrom_sizes]

    ensg_l = df_lab["ensg"].astype(str).str.split(".").str[0]
    wui_l = np.asarray([ensg_to_wui.get(e, np.nan) for e in ensg_l], dtype=np.float32)
    cid_l = np.where(df_lab["cell_line"].astype(str) == "HepG2", 1, 2)
    cname_l = np.where(cid_l == 1, "LABRAT_HepG2", "LABRAT_K562")
    sw_l = np.where(df_lab["rbp"].astype(str).isin(CORE_CPA_14), 1.15, 0.80).astype(np.float32)

    f12 = pd.DataFrame(
        {
            "cohort": cname_l,
            "cohort_id": cid_l,
            "rbp": df_lab["rbp"].astype(str).to_numpy(),
            "ensg_clean": ensg_l.to_numpy(),
            "chrom": [p[0] for p in parsed_l],
            "strand": [p[1] for p in parsed_l],
            "proximal_coord": [p[2] for p in parsed_l],
            "distal_coord": [p[3] for p in parsed_l],
            "utr_span_bp": [abs(p[3] - p[2]) for p in parsed_l],
            "locus_key": [f"{p[0]}:{p[1]}:{p[2]}-{p[3]}" for p in parsed_l],
            "split": df_lab["split"].astype(str).to_numpy(),
            "y": df_lab["raw_dpsi"].to_numpy(dtype=np.float32).clip(-0.95, 0.95),
            "is_sig": (df_lab["raw_dpsi"].abs() >= 0.05).to_numpy(dtype=bool),
            "wui_nt": np.where(np.isfinite(wui_l), wui_l, 0.5).astype(np.float32),
            "wui_mask": np.isfinite(wui_l).astype(np.float32) * 0.5,
            "sample_weight": sw_l,
        }
    )
    frames.append(f12)

    # -------------------------------------------------------------------------
    # Cohort 3: TREND-DB BE(2)-C (34 RBPs incl. ALL 14 Core CPA subunits!)
    #   Keep ALL affected events + 1:1 matched expressed unaffected controls (no fake unexpr zeros)
    # -------------------------------------------------------------------------
    df_trd = pd.read_parquet(p3_dir / "trenddb_kd_canonical_v2.parquet")
    df_trd = df_trd[
        df_trd["split"].isin(["train", "val", "test"])
        & df_trd["rbp"].astype(str).isin(all_rbps_set)
    ].copy()
    parsed_t = [parse_locus_coords(x) for x in df_trd["locus_id"].astype(str)]
    keep_t = [p is not None and p[0] in chrom_sizes for p in parsed_t]
    df_trd = df_trd[keep_t].copy()
    parsed_t = [p for p in parsed_t if p is not None and p[0] in chrom_sizes]
    df_trd["p_ch"] = [p[0] for p in parsed_t]
    df_trd["p_st"] = [p[1] for p in parsed_t]
    df_trd["p_prox"] = [p[2] for p in parsed_t]
    df_trd["p_dist"] = [p[3] for p in parsed_t]

    # Balanced 1:1 expressed-control sampling per (rbp, split) so TREND-DB is zero-inflation-free!
    kept_trd_idx = []
    for (rbp_k, sp_k), grp in df_trd.groupby(["rbp", "split"]):
        aff_idx = grp.index[grp["is_affected"].astype(bool)].to_numpy()
        if len(aff_idx) == 0:
            continue
        kept_trd_idx.append(aff_idx)
        neg_pool = grp.index[(~grp["is_affected"].astype(bool)) & (grp["log1p_tpm"].fillna(0.0) >= 2.0)].to_numpy()
        if len(neg_pool) > 0:
            n_take = min(len(neg_pool), max(len(aff_idx), 25))
            kept_trd_idx.append(rng.choice(neg_pool, size=n_take, replace=False))

    df_trd_bal = df_trd.loc[np.concatenate(kept_trd_idx)].copy()
    ensg_t = df_trd_bal["ensg"].astype(str).str.split(".").str[0]
    wui_t = np.asarray(
        [lid_to_wui.get(lid, ensg_to_wui.get(e, np.nan)) for lid, e in zip(df_trd_bal["locus_id"].astype(str), ensg_t)],
        dtype=np.float32,
    )
    # Monotonic bounded transform of TREND-DB signed_lengthening (= -SI) onto physical Delta-WUI range
    y_trd = (0.25 * np.tanh(df_trd_bal["signed_lengthening"].to_numpy(dtype=np.float32) / 1.5)).astype(np.float32)
    sw_t = np.where(df_trd_bal["rbp"].astype(str).isin(CORE_CPA_14), 1.35, 0.90).astype(np.float32)

    f3 = pd.DataFrame(
        {
            "cohort": "TRENDDB_BE2C",
            "cohort_id": 3,
            "rbp": df_trd_bal["rbp"].astype(str).to_numpy(),
            "ensg_clean": ensg_t.to_numpy(),
            "chrom": df_trd_bal["p_ch"].to_numpy(),
            "strand": df_trd_bal["p_st"].to_numpy(),
            "proximal_coord": df_trd_bal["p_prox"].to_numpy(dtype=int),
            "distal_coord": df_trd_bal["p_dist"].to_numpy(dtype=int),
            "utr_span_bp": np.abs(df_trd_bal["p_dist"].to_numpy(dtype=int) - df_trd_bal["p_prox"].to_numpy(dtype=int)),
            "locus_key": [
                f"{c}:{s}:{p}-{d}"
                for c, s, p, d in zip(df_trd_bal["p_ch"], df_trd_bal["p_st"], df_trd_bal["p_prox"], df_trd_bal["p_dist"])
            ],
            "split": df_trd_bal["split"].astype(str).to_numpy(),
            "y": y_trd,
            "is_sig": df_trd_bal["is_affected"].to_numpy(dtype=bool),
            "wui_nt": np.where(np.isfinite(wui_t), wui_t, 0.5).astype(np.float32),
            "wui_mask": np.isfinite(wui_t).astype(np.float32) * 0.5,
            "sample_weight": sw_t,
        }
    )
    frames.append(f3)

    df_all = pd.concat(frames, ignore_index=True)

    # Filter out out-of-bounds loci
    in_bounds = [
        (min(p, d) >= 600 and max(p, d) <= chrom_sizes[c] - 600)
        for c, p, d in zip(df_all["chrom"], df_all["proximal_coord"], df_all["distal_coord"])
    ]
    df_all = df_all[in_bounds].copy().reset_index(drop=True)

    # HARD ZERO-LEAKAGE PURGE ACROSS ALL 3 COHORTS!
    drop_blind = df_all["split"].isin(["train", "val"]) & df_all["ensg_clean"].isin(blind_ensgs)
    drop_para = (df_all["split"] == "train") & df_all["ensg_clean"].isin(para_ensgs)
    df_all = df_all[~(drop_blind | drop_para)].copy().reset_index(drop=True)

    # Hard assertions
    assert not (df_all["split"].isin(["train", "val"]) & df_all["ensg_clean"].isin(blind_ensgs)).any()
    assert not ((df_all["split"] == "train") & df_all["ensg_clean"].isin(para_ensgs)).any()

    # Sign-consistency audit across cohorts on canonical Core CPA benchmarks
    sign_check = {}
    for chk_rbp in ("CPSF6", "NUDT21", "CSTF2", "CSTF2T", "FIP1L1", "PABPN1"):
        sub_r = df_all[df_all["rbp"] == chk_rbp]
        if len(sub_r) > 0:
            sign_check[chk_rbp] = {
                str(c): {"n": int(len(g)), "mean_y": round(float(g["y"].mean()), 5)}
                for c, g in sub_r.groupby("cohort")
            }

    stats = {
        "total_rows": int(len(df_all)),
        "n_unique_rbps": int(df_all["rbp"].nunique()),
        "n_unique_loci": int(df_all["locus_key"].nunique()),
        "core_cpa_14_present": sorted(set(df_all["rbp"]) & CORE_CPA_14),
        "cohort_counts": df_all["cohort"].value_counts().to_dict(),
        "split_counts": df_all["split"].value_counts().to_dict(),
        "purged_blind_train_val": int(drop_blind.sum()),
        "purged_chr20_22_paralogs_train": int(drop_para.sum()),
        "sign_consistency_check": sign_check,
    }
    print(f"[DATA v4.2] {json.dumps(stats)}", flush=True)
    return df_all, stats


@torch.no_grad()
def precompute_locus_features_v42(
    unique_loci: pd.DataFrame,
    twobit_path: Path,
    rbp_enc,
    clip_rbps: list[str],
    cis_enc,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Extract frozen RBP263 spatial/local/wide + CisEncoderV2 + DNA geometry for all unique loci."""
    t0 = time.time()
    tb = py2bit.open(str(twobit_path))
    n_l = len(unique_loci)

    prox_1024, dist_1024, prox_205, dist_205 = [], [], [], []
    geom = np.zeros((n_l, 14), dtype=np.float32)

    try:
        for i, row in enumerate(unique_loci.itertuples(index=False)):
            ch, st = str(row.chrom), str(row.strand)
            pc, dc = int(row.proximal_coord), int(row.distal_coord)
            sp = max(1, int(row.utr_span_bp))

            s_p = fetch_oriented_seq(tb, ch, pc, st, 1024)
            s_d = fetch_oriented_seq(tb, ch, dc, st, 1024)
            prox_1024.append(seq_str_to_onehot_nl4(s_p))
            dist_1024.append(seq_str_to_onehot_nl4(s_d))

            oh_p, p_aa, p_at = align_205_cse(s_p)
            oh_d, d_aa, d_at = align_205_cse(s_d)
            prox_205.append(oh_p)
            dist_205.append(oh_d)

            p_use, d_use = s_p[412:487], s_d[412:487]
            p_dse, d_dse = s_p[517:572], s_d[517:572]
            p_mid, d_mid = s_p[412:612], s_d[412:612]
            geom[i, 0] = math.log1p(sp) / 10.0
            geom[i, 4], geom[i, 5] = p_aa, p_at
            geom[i, 6], geom[i, 7] = d_aa, d_at
            geom[i, 8], geom[i, 9] = p_use.count("TGTA") / 3.0, d_use.count("TGTA") / 3.0
            geom[i, 10] = (p_dse.count("T") + 0.5 * p_dse.count("GT")) / max(1, len(p_dse))
            geom[i, 11] = (d_dse.count("T") + 0.5 * d_dse.count("GT")) / max(1, len(d_dse))
            geom[i, 12] = (p_mid.count("G") + p_mid.count("C")) / max(1, len(p_mid))
            geom[i, 13] = (d_mid.count("G") + d_mid.count("C")) / max(1, len(d_mid))
    finally:
        tb.close()

    n_clip = rbp_enc.n_rbps
    p_loc_p = np.zeros((n_l, n_clip), dtype=np.float32)
    p_wid_p = np.zeros((n_l, n_clip), dtype=np.float32)
    str_p = np.zeros((n_l, n_clip), dtype=np.float32)
    z_p = np.zeros((n_l, n_clip, N_ZONES * 2), dtype=np.float32)

    p_loc_d = np.zeros((n_l, n_clip), dtype=np.float32)
    p_wid_d = np.zeros((n_l, n_clip), dtype=np.float32)
    str_d = np.zeros((n_l, n_clip), dtype=np.float32)
    z_d = np.zeros((n_l, n_clip, N_ZONES * 2), dtype=np.float32)

    for s in range(0, n_l, batch_size):
        e = min(n_l, s + batch_size)
        xp = torch.from_numpy(np.stack(prox_1024[s:e])).to(device)
        xd = torch.from_numpy(np.stack(dist_1024[s:e])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            op = rbp_enc.extract_intrinsic(xp)
            od = rbp_enc.extract_intrinsic(xd)
        p_loc_p[s:e] = op["p_local"].float().cpu().numpy()
        p_wid_p[s:e] = op["p_wide"].float().cpu().numpy()
        str_p[s:e] = op["strength"].float().cpu().numpy()
        z_p[s:e] = pool_spatial_zones(op["p_spatial"].float()).cpu().numpy()

        p_loc_d[s:e] = od["p_local"].float().cpu().numpy()
        p_wid_d[s:e] = od["p_wide"].float().cpu().numpy()
        str_d[s:e] = od["strength"].float().cpu().numpy()
        z_d[s:e] = pool_spatial_zones(od["p_spatial"].float()).cpu().numpy()

        cp = torch.from_numpy(np.stack(prox_205[s:e])).to(device).float()
        cd = torch.from_numpy(np.stack(dist_205[s:e])).to(device).float()
        fc_p = cis_enc(cp, lib_ids=None)["f_cis"].cpu().numpy()
        fc_d = cis_enc(cd, lib_ids=None)["f_cis"].cpu().numpy()
        geom[s:e, 1] = fc_p / 5.0
        geom[s:e, 2] = fc_d / 5.0
        geom[s:e, 3] = (fc_d - fc_p) / 5.0

    bind_p = np.concatenate([z_p, p_loc_p[:, :, None], p_wid_p[:, :, None], str_p[:, :, None]], axis=-1)
    bind_d = np.concatenate([z_d, p_loc_d[:, :, None], p_wid_d[:, :, None], str_d[:, :, None]], axis=-1)

    clip_to_i = {r: i for i, r in enumerate(clip_rbps)}
    ctx_idx = np.asarray([clip_to_i[r] for r in CORE_APA_CONTEXT_RBPS if r in clip_to_i], dtype=np.int64)
    gene_ctx = np.concatenate([p_loc_p[:, ctx_idx], p_loc_d[:, ctx_idx]], axis=-1).astype(np.float32)

    print(
        f"[PRECOMP v4.2] Extracted {n_l} unique loci (ctx={len(ctx_idx)}x2={gene_ctx.shape[1]}d) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "bind_prox_clip": bind_p,
        "bind_dist_clip": bind_d,
        "p_loc_prox": p_loc_p,
        "p_loc_dist": p_loc_d,
        "gene_ctx": gene_ctx,
        "ctx_idx": ctx_idx,
        "geom": geom,
        "prox_1024": prox_1024,
        "dist_1024": dist_1024,
    }


def assemble_v42_tensors(
    df: pd.DataFrame,
    locus_to_idx: dict[str, int],
    rbp_to_all: dict[str, int],
    locus_feats: dict[str, np.ndarray],
    impute_w: np.ndarray,
    has_clip_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    l_idx = np.asarray([locus_to_idx[k] for k in df["locus_key"].astype(str)], dtype=np.int64)
    r_idx = np.asarray([rbp_to_all[r] for r in df["rbp"].astype(str)], dtype=np.int64)

    bp = locus_feats["bind_prox_clip"]
    bd = locus_feats["bind_dist_clip"]
    N = len(df)
    target_bind = np.zeros((N, 45), dtype=np.float32)
    for ru in np.unique(r_idx):
        m = r_idx == ru
        li = l_idx[m]
        w = impute_w[ru]
        nz = np.where(w > 1e-6)[0]
        if len(nz) == 1:
            c0 = int(nz[0])
            p15 = bp[li, c0, :]
            d15 = bd[li, c0, :]
        else:
            wnz = w[nz][None, :, None]
            p15 = (bp[li][:, nz, :] * wnz).sum(axis=1)
            d15 = (bd[li][:, nz, :] * wnz).sum(axis=1)
        target_bind[m, :15] = p15
        target_bind[m, 15:30] = d15
        target_bind[m, 30:45] = d15 - p15

    return {
        "l_idx": l_idx,
        "r_idx": r_idx,
        "cohort_id": df["cohort_id"].to_numpy(dtype=np.int64),
        "gene_ctx": locus_feats["gene_ctx"][l_idx],
        "geom": locus_feats["geom"][l_idx],
        "target_bind": target_bind,
        "has_clip": has_clip_vec[r_idx].astype(np.float32),
        "wui_nt": df["wui_nt"].to_numpy(dtype=np.float32),
        "wui_mask": df["wui_mask"].to_numpy(dtype=np.float32),
        "sample_weight": df["sample_weight"].to_numpy(dtype=np.float32),
        "y": df["y"].to_numpy(dtype=np.float32),
        "is_sig": df["is_sig"].to_numpy(dtype=np.bool_),
        "rbp_names": df["rbp"].astype(str).to_numpy(),
        "ensg": df["ensg_clean"].astype(str).to_numpy(),
    }


@torch.no_grad()
def predict_v42(
    model: CausalAPAv4,
    data: dict[str, np.ndarray],
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    use_seen_residual: bool = True,
    use_cohort_scale: bool = False,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    N = len(data["y"])
    mus = np.zeros(N, dtype=np.float32)
    sigs = np.zeros(N, dtype=np.float32)
    wuts = np.zeros(N, dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        cid = torch.from_numpy(data["cohort_id"][s:e]).to(device) if use_cohort_scale else None
        out = model(
            torch.from_numpy(data["r_idx"][s:e]).to(device),
            esm_all_t,
            adj_norm_t,
            torch.from_numpy(data["gene_ctx"][s:e]).to(device),
            torch.from_numpy(data["geom"][s:e]).to(device),
            torch.from_numpy(data["target_bind"][s:e]).to(device),
            torch.from_numpy(data["has_clip"][s:e]).to(device),
            use_seen_residual=use_seen_residual,
            known_wui_nt=None,
            cohort_id=cid,
        )
        mus[s:e] = out["mu"].cpu().numpy()
        sigs[s:e] = out["sigma"].cpu().numpy()
        wuts[s:e] = out["wui_wt_hat"].cpu().numpy()
    return mus, sigs, wuts


def train_v42_single(
    tr_data: dict[str, np.ndarray],
    va_gse: dict[str, np.ndarray],
    va_all: dict[str, np.ndarray],
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    epochs: int = 60,
    batch_size: int = 1536,
    lr: float = 2.0e-3,
    zero_shot_only: bool = False,
    n_cohorts: int = 4,
) -> tuple[CausalAPAv4, dict]:
    """GPU-resident multi-cohort CausalAPA v4.2 training (~2-3s per model on RTX 4090)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = CausalAPAv4(
        n_rbps_total=esm_all_t.size(0),
        esm_dim=esm_all_t.size(1),
        gene_ctx_dim=tr_data["gene_ctx"].shape[1],
        geom_dim=tr_data["geom"].shape[1],
        d_rbp=64,
        d_gene=32,
        dropout=0.25,
        n_cohorts=n_cohorts,
    ).to(device)

    r_tr = torch.from_numpy(tr_data["r_idx"]).to(device)
    cid_tr = torch.from_numpy(tr_data["cohort_id"]).to(device)
    gc_tr = torch.from_numpy(tr_data["gene_ctx"]).to(device)
    gm_tr = torch.from_numpy(tr_data["geom"]).to(device)
    tb_tr = torch.from_numpy(tr_data["target_bind"]).to(device)
    hc_tr = torch.from_numpy(tr_data["has_clip"]).to(device)
    wnt_tr = torch.from_numpy(tr_data["wui_nt"]).to(device)
    wm_tr = torch.from_numpy(tr_data["wui_mask"]).to(device)
    sw_tr = torch.from_numpy(tr_data["sample_weight"]).to(device)
    y_tr = torch.from_numpy(tr_data["y"]).to(device)
    sig_tr = torch.from_numpy(tr_data["is_sig"]).to(device)
    n_tr = len(r_tr)

    no_decay = [p for n, p in model.named_parameters() if ("seen_prior_bias" in n or "cohort_log_scale" in n)]
    decay = [p for n, p in model.named_parameters() if ("seen_prior_bias" not in n and "cohort_log_scale" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 3e-2}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_score = -1e9
    best_sd = copy.deepcopy(model.state_dict())
    best_val = {}
    bad = 0
    patience = 12

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(
                r_tr[idx], esm_all_t, adj_norm_t,
                gc_tr[idx], gm_tr[idx], tb_tr[idx], hc_tr[idx],
                use_seen_residual=(not zero_shot_only),
                known_wui_nt=None,
                cohort_id=cid_tr[idx],
            )
            loss, _ = compute_causal_apa_v4_loss(
                out, y_tr[idx], sig_tr[idx], model,
                wui_nt_true=wnt_tr[idx],
                wui_nt_mask=wm_tr[idx],
                sample_weight=sw_tr[idx],
                dual_gnn_weight=(0.0 if zero_shot_only else 0.18),
                focused_mse_weight=0.08,
                sign_weight=0.015,
                basal_wui_weight=0.35,
                unc_weight=0.05,
                seen_res_l2=3e-2,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Select using strict chr18-19 validation across GSE290282 + all cohorts (platform-debiased!)
        v_mu_g, v_sig_g, _ = predict_v42(
            model, va_gse, esm_all_t, adj_norm_t, device, use_seen_residual=(not zero_shot_only)
        )
        mg = compute_metrics(va_gse["y"], v_mu_g, va_gse["is_sig"], va_gse["rbp_names"], v_sig_g)
        v_mu_a, v_sig_a, _ = predict_v42(
            model, va_all, esm_all_t, adj_norm_t, device, use_seen_residual=(not zero_shot_only)
        )
        ma = compute_metrics(va_all["y"], v_mu_a, va_all["is_sig"], va_all["rbp_names"], v_sig_a)

        score = (
            0.7 * mg["pearson_r"]
            + 0.7 * mg["within_rbp_mean_r"]
            + 0.6 * ma["pearson_r"]
            + 0.6 * ma["within_rbp_mean_r"]
            + 0.25 * ma["active_sign_acc"]
            - 15.0 * mg["mse_all"]
        )
        if score > best_score + 1e-4:
            best_score = score
            best_sd = copy.deepcopy(model.state_dict())
            best_val = {"val_gse_r": mg["pearson_r"], "val_all_r": ma["pearson_r"], "val_all_sign": ma["active_sign_acc"]}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_sd)
    return model, best_val


def run_cross_cohort_leave_rbp_out(
    df_all: pd.DataFrame,
    qc_rbps: list[str],
    locus_to_idx: dict[str, int],
    rbp_to_all: dict[str, int],
    locus_feats: dict[str, np.ndarray],
    impute_w: np.ndarray,
    has_clip_vec: np.ndarray,
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    family_clustered: bool = False,
    n_folds: int = 5,
    epochs: int = 50,
) -> dict:
    """Double zero-shot on GSE290282 chr20-22, purging held-out RBPs (& families) from ALL 3 cohorts!"""
    if family_clustered:
        groups: dict[str, list[str]] = defaultdict(list)
        for r in qc_rbps:
            groups[EXTENDED_FAMILY_CLUSTERS.get(r, r)].append(r)
        sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        folds: list[list[str]] = [[] for _ in range(n_folds)]
        for _, members in sorted_groups:
            tf = min(range(n_folds), key=lambda f: len(folds[f]))
            folds[tf].extend(members)
    else:
        folds = [qc_rbps[i::n_folds] for i in range(n_folds)]

    all_y, all_mu, all_sig, all_is_sig, all_rbp = [], [], [], [], []
    for fi, held_qc in enumerate(folds):
        held_set = set(held_qc)
        if family_clustered:
            held_fams = {EXTENDED_FAMILY_CLUSTERS.get(r, r) for r in held_qc}
            # Purge EVERY RBP across all 3 cohorts belonging to any held-out family!
            purge_rbps = {r for r in df_all["rbp"].unique() if EXTENDED_FAMILY_CLUSTERS.get(r, r) in held_fams}
        else:
            purge_rbps = held_set

        df_tr = df_all[(df_all["split"] == "train") & (~df_all["rbp"].isin(purge_rbps))]
        df_va_all = df_all[(df_all["split"] == "val") & (~df_all["rbp"].isin(purge_rbps))]
        df_va_gse = df_va_all[df_va_all["cohort_id"] == 0]
        df_te_gse = df_all[(df_all["split"] == "test") & (df_all["cohort_id"] == 0) & (df_all["rbp"].isin(held_set))]

        tr_d = assemble_v42_tensors(df_tr, locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
        va_a = assemble_v42_tensors(df_va_all, locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
        va_g = assemble_v42_tensors(df_va_gse, locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
        te_g = assemble_v42_tensors(df_te_gse, locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)

        model, _ = train_v42_single(
            tr_d, va_g, va_a, esm_all_t, adj_norm_t, device,
            seed=200 + fi, epochs=epochs, zero_shot_only=True,
        )
        mu, sig, _ = predict_v42(model, te_g, esm_all_t, adj_norm_t, device, use_seen_residual=False)
        all_y.append(te_g["y"])
        all_mu.append(mu)
        all_sig.append(sig)
        all_is_sig.append(te_g["is_sig"])
        all_rbp.append(te_g["rbp_names"])

    return compute_metrics(
        np.concatenate(all_y),
        np.concatenate(all_mu),
        np.concatenate(all_is_sig),
        np.concatenate(all_rbp),
        np.concatenate(all_sig),
    )


def run_unfrozen_last_layer_ablation(
    rbp_enc_frozen,
    causal_init_model: CausalAPAv4,
    df_all: pd.DataFrame,
    locus_to_idx: dict[str, int],
    rbp_to_all: dict[str, int],
    locus_feats: dict[str, np.ndarray],
    impute_w: np.ndarray,
    has_clip_vec: np.ndarray,
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    unfreeze_epochs: int = 3,
    batch_size: int = 64,
) -> dict:
    """Nature Methods Ablation: Unfreeze RBPFoundationEncoder263 last Transformer layer + heads (lr=1e-5)
    and fine-tune end-to-end with CausalAPAv4 on chr1-17, then compare strictly on chr20-22 benchmarks!
    """
    t0 = time.time()
    rbp_ft = copy.deepcopy(rbp_enc_frozen).to(device)
    causal_ft = copy.deepcopy(causal_init_model).to(device)

    # Freeze stem/down1/down2/layers[0..2]; unfreeze ONLY last Transformer layer + local/wide/strength/spatial heads
    for p in rbp_ft.parameters():
        p.requires_grad_(False)
    for mod in (
        rbp_ft.transformer.layers[-1],
        rbp_ft.norm,
        rbp_ft.head_local,
        rbp_ft.head_wide,
        rbp_ft.head_strength,
        rbp_ft.head_spatial,
    ):
        for p in mod.parameters():
            p.requires_grad_(True)
    for p in causal_ft.parameters():
        p.requires_grad_(True)

    # Sample up to 24,000 train rows (stratified across cohorts) for clean ~60s 4090 end-to-end fine-tune
    df_tr = df_all[df_all["split"] == "train"].sample(n=min(24000, int((df_all["split"] == "train").sum())), random_state=42)
    l_idx_tr = np.asarray([locus_to_idx[k] for k in df_tr["locus_key"].astype(str)], dtype=np.int64)
    r_idx_tr = np.asarray([rbp_to_all[r] for r in df_tr["rbp"].astype(str)], dtype=np.int64)
    cid_tr = df_tr["cohort_id"].to_numpy(dtype=np.int64)
    y_tr = df_tr["y"].to_numpy(dtype=np.float32)
    sig_tr = df_tr["is_sig"].to_numpy(dtype=bool)
    wnt_tr = df_tr["wui_nt"].to_numpy(dtype=np.float32)
    wm_tr = df_tr["wui_mask"].to_numpy(dtype=np.float32)
    sw_tr = df_tr["sample_weight"].to_numpy(dtype=np.float32)

    ctx_idx_t = torch.from_numpy(locus_feats["ctx_idx"]).to(device)
    impute_w_t = torch.from_numpy(impute_w).to(device)
    has_clip_t = torch.from_numpy(has_clip_vec).to(device)
    geom_all = locus_feats["geom"]
    prox_1024 = locus_feats["prox_1024"]
    dist_1024 = locus_feats["dist_1024"]

    c_no_decay = [p for n, p in causal_ft.named_parameters() if ("seen_prior_bias" in n or "cohort_log_scale" in n)]
    c_decay = [p for n, p in causal_ft.named_parameters() if ("seen_prior_bias" not in n and "cohort_log_scale" not in n)]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in rbp_ft.parameters() if p.requires_grad], "lr": 1e-5, "weight_decay": 1e-2},
            {"params": c_decay, "lr": 3e-4, "weight_decay": 3e-2},
            {"params": c_no_decay, "lr": 3e-4, "weight_decay": 0.0},
        ]
    )

    rng = np.random.default_rng(42)
    n_tr = len(df_tr)
    for ep in range(1, unfreeze_epochs + 1):
        # Keep BatchNorm frozen in eval mode inside stem/down1/down2 while training last Transformer layer!
        rbp_ft.eval()
        rbp_ft.transformer.layers[-1].train()
        causal_ft.train()
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = order[s : s + batch_size]
            li = l_idx_tr[idx]
            ri_t = torch.from_numpy(r_idx_tr[idx]).to(device)
            xp = torch.from_numpy(np.stack([prox_1024[k] for k in li])).to(device)
            xd = torch.from_numpy(np.stack([dist_1024[k] for k in li])).to(device)
            gm = torch.from_numpy(geom_all[li]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                op = rbp_ft(xp, include_assay_bias=False)
                od = rbp_ft(xd, include_assay_bias=False)
                pl_p = torch.sigmoid(op["local_logits"])
                pw_p = torch.sigmoid(op["wide_logits"])
                st_p = op["strength_pred"]
                zp = pool_spatial_zones(torch.sigmoid(op["spatial_logits"]))
                pl_d = torch.sigmoid(od["local_logits"])
                pw_d = torch.sigmoid(od["wide_logits"])
                st_d = od["strength_pred"]
                zd = pool_spatial_zones(torch.sigmoid(od["spatial_logits"]))

                bp_all = torch.cat([zp, pl_p.unsqueeze(-1), pw_p.unsqueeze(-1), st_p.unsqueeze(-1)], dim=-1)
                bd_all = torch.cat([zd, pl_d.unsqueeze(-1), pw_d.unsqueeze(-1), st_d.unsqueeze(-1)], dim=-1)
                w_b = impute_w_t[ri_t].unsqueeze(-1)  # (B, 263, 1)
                p15 = (bp_all * w_b).sum(dim=1)
                d15 = (bd_all * w_b).sum(dim=1)
                tb_t = torch.cat([p15, d15, d15 - p15], dim=-1)
                gc_t = torch.cat([pl_p[:, ctx_idx_t], pl_d[:, ctx_idx_t]], dim=-1)

                out = causal_ft(
                    ri_t, esm_all_t, adj_norm_t,
                    gc_t.float(), gm, tb_t.float(), has_clip_t[ri_t],
                    use_seen_residual=True, cohort_id=torch.from_numpy(cid_tr[idx]).to(device),
                )
                loss, _ = compute_causal_apa_v4_loss(
                    out,
                    torch.from_numpy(y_tr[idx]).to(device),
                    torch.from_numpy(sig_tr[idx]).to(device),
                    causal_ft,
                    wui_nt_true=torch.from_numpy(wnt_tr[idx]).to(device),
                    wui_nt_mask=torch.from_numpy(wm_tr[idx]).to(device),
                    sample_weight=torch.from_numpy(sw_tr[idx]).to(device),
                    dual_gnn_weight=0.18,
                    focused_mse_weight=0.08,
                    sign_weight=0.015,
                    basal_wui_weight=0.35,
                    unc_weight=0.05,
                    seen_res_l2=3e-2,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(rbp_ft.parameters()) + list(causal_ft.parameters()), 2.0)
            opt.step()

    # Re-extract chr20-22 test features through fine-tuned rbp_ft and evaluate on all 3 chr20-22 benchmarks!
    rbp_ft.eval()
    causal_ft.eval()
    test_loci_idx = sorted(set(locus_to_idx[k] for k in df_all.loc[df_all["split"] == "test", "locus_key"].astype(str)))
    ft_bp = np.zeros_like(locus_feats["bind_prox_clip"])
    ft_bd = np.zeros_like(locus_feats["bind_dist_clip"])
    ft_gc = np.zeros_like(locus_feats["gene_ctx"])
    ctx_np = locus_feats["ctx_idx"]

    with torch.no_grad():
        for s in range(0, len(test_loci_idx), 128):
            sub = test_loci_idx[s : s + 128]
            xp = torch.from_numpy(np.stack([prox_1024[k] for k in sub])).to(device)
            xd = torch.from_numpy(np.stack([dist_1024[k] for k in sub])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                op = rbp_ft.extract_intrinsic(xp)
                od = rbp_ft.extract_intrinsic(xd)
            plp = op["p_local"].float().cpu().numpy()
            pwp = op["p_wide"].float().cpu().numpy()
            stp = op["strength"].float().cpu().numpy()
            zp = pool_spatial_zones(op["p_spatial"].float()).cpu().numpy()
            pld = od["p_local"].float().cpu().numpy()
            pwd = od["p_wide"].float().cpu().numpy()
            std = od["strength"].float().cpu().numpy()
            zd = pool_spatial_zones(od["p_spatial"].float()).cpu().numpy()
            bp_b = np.concatenate([zp, plp[:, :, None], pwp[:, :, None], stp[:, :, None]], axis=-1)
            bd_b = np.concatenate([zd, pld[:, :, None], pwd[:, :, None], std[:, :, None]], axis=-1)
            gc_b = np.concatenate([plp[:, ctx_np], pld[:, ctx_np]], axis=-1)
            for j, li in enumerate(sub):
                ft_bp[li] = bp_b[j]
                ft_bd[li] = bd_b[j]
                ft_gc[li] = gc_b[j]

    ft_feats = dict(locus_feats)
    ft_feats["bind_prox_clip"] = ft_bp
    ft_feats["bind_dist_clip"] = ft_bd
    ft_feats["gene_ctx"] = ft_gc

    # Quantify whether unfreezing drifted RBP263 CLIP binding probabilities on chr20-22 test loci
    orig_ploc = locus_feats["bind_prox_clip"][test_loci_idx, :, 12].ravel()
    ft_ploc = ft_bp[test_loci_idx, :, 12].ravel()
    drift_r = float(pearsonr(orig_ploc, ft_ploc)[0]) if (np.std(orig_ploc) > 1e-8 and np.std(ft_ploc) > 1e-8) else 1.0
    drift_mae = float(np.mean(np.abs(orig_ploc - ft_ploc)))

    res = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "rbp263_chr20_22_binding_preservation_r": round(drift_r, 6),
        "rbp263_chr20_22_binding_drift_mae": round(drift_mae, 6),
    }
    for tag, mask_expr in [
        ("gse290282_chr20_22", (df_all["split"] == "test") & (df_all["cohort_id"] == 0)),
        ("labrat_chr20_22", (df_all["split"] == "test") & (df_all["cohort_id"].isin([1, 2]))),
        ("trenddb_cpa14_chr20_22", (df_all["split"] == "test") & (df_all["cohort_id"] == 3) & (df_all["rbp"].isin(CORE_CPA_14))),
    ]:
        sub_df = df_all[mask_expr]
        te_d = assemble_v42_tensors(sub_df, locus_to_idx, rbp_to_all, ft_feats, impute_w, has_clip_vec)
        mu, sig, _ = predict_v42(causal_ft, te_d, esm_all_t, adj_norm_t, device, use_seen_residual=True)
        m = compute_metrics(te_d["y"], mu, te_d["is_sig"], te_d["rbp_names"], sig)
        res[tag] = {k: v for k, v in m.items() if k != "per_rbp"}
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & audit CausalAPA v4.2 (146 RBPs, 14 Core CPA) on 4090")
    parser.add_argument("--rbp-ckpt", type=str, default="checkpoints/v4/rbp263_v4_spatial_best_ema.pt")
    parser.add_argument("--cis-ckpt", type=str, default="checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out-dir", type=str, default="runs/v4_2_causal_apa")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/v4/causal_apa_v4_2_ensemble.pt")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Phase 1B v4.2 Multi-Cohort CausalAPA (146 RBPs / 14 Core CPA) | Device: {device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===",
        flush=True,
    )

    clean_dir = REPO_ROOT / "data/rbp_clip_expansion/rbp263_clean_pack"
    causal_dir = REPO_ROOT / "data/rbp_clip_expansion/unified_causal_apa"
    p3_dir = REPO_ROOT / "data/causal_v2/pillar3_rbp_kd"
    cat_path = REPO_ROOT / "data/causal_v2/pillar2_multitissue/polyasite2_gene_pas_catalog_v2.parquet"
    twobit_path = REPO_ROOT / "data_raw/hg38.2bit"
    out_dir = REPO_ROOT / args.out_dir
    out_ckpt = REPO_ROOT / args.out_ckpt
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    # 1. Ensure 287-RBP frozen centered ESM-2 (650M) embeddings
    all_rbps, _, esm_l2_np = ensure_esm2_287_embeddings(clean_dir, device)
    rbp_to_all = {r: i for i, r in enumerate(all_rbps)}
    esm_all_t = torch.from_numpy(esm_l2_np).to(device)

    tb = py2bit.open(str(twobit_path))
    chrom_sizes = dict(tb.chroms())
    tb.close()

    # 2. Build unified zero-leakage 3-cohort non-NA dataframe
    df_all, data_stats = build_unified_3cohort_dataframe(
        causal_dir, p3_dir, cat_path, clean_dir, set(all_rbps), chrom_sizes, seed=42
    )
    qc_rbps = sorted(df_all.loc[df_all["cohort_id"] == 0, "rbp"].unique().tolist())
    trained_rbps = sorted(df_all["rbp"].unique().tolist())

    # 3. Load frozen Module 1 (CisEncoderV2) and Module 2 (RBPFoundationEncoder263)
    rbp_enc, clip_rbps = load_rbp263_encoder(REPO_ROOT / args.rbp_ckpt, device)
    cis_enc = load_cis_encoder_v2(REPO_ROOT / args.cis_ckpt, device)

    unique_loci = (
        df_all[["locus_key", "chrom", "strand", "proximal_coord", "distal_coord", "utr_span_bp", "split"]]
        .drop_duplicates(subset=["locus_key"])
        .reset_index(drop=True)
    )
    locus_to_idx = {k: i for i, k in enumerate(unique_loci["locus_key"].astype(str))}
    locus_feats = precompute_locus_features_v42(unique_loci, twobit_path, rbp_enc, clip_rbps, cis_enc, device)

    # 4. Build leak-free 287x287 RBP similarity graph (ESM-2 + train-chr CLIP co-binding ONLY!)
    tr_loc_m = (unique_loci["split"] == "train").to_numpy()
    tr_ploc = np.concatenate([locus_feats["p_loc_prox"][tr_loc_m], locus_feats["p_loc_dist"][tr_loc_m]], axis=0)
    adj_norm_np, impute_w, has_clip_vec, _ = build_rbp_graph_and_imputation(
        all_rbps=all_rbps, clip_rbps=clip_rbps, esm_l2=esm_l2_np, train_gene_ploc=tr_ploc
    )
    adj_norm_t = torch.from_numpy(adj_norm_np).to(device)

    # =========================================================================
    # EXP A: Multi-Cohort 146-RBP CausalAPA v4.2 (3-Seed Ensemble)
    # =========================================================================
    print("\n=== [EXP A] Multi-Cohort 146-RBP CausalAPA v4.2 (3-seed ensemble, chr20-22) ===", flush=True)
    tr_all = assemble_v42_tensors(df_all[df_all["split"] == "train"], locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
    va_all = assemble_v42_tensors(df_all[df_all["split"] == "val"], locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
    va_gse = assemble_v42_tensors(df_all[(df_all["split"] == "val") & (df_all["cohort_id"] == 0)], locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)

    te_gse = assemble_v42_tensors(df_all[(df_all["split"] == "test") & (df_all["cohort_id"] == 0)], locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
    te_lab = assemble_v42_tensors(df_all[(df_all["split"] == "test") & (df_all["cohort_id"].isin([1, 2]))], locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec)
    te_cpa = assemble_v42_tensors(
        df_all[(df_all["split"] == "test") & (df_all["cohort_id"] == 3) & (df_all["rbp"].isin(CORE_CPA_14))],
        locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec,
    )

    seeds = [42, 137, 2026]
    ens_models = []
    learned_cohort_scales = {}
    for sd in seeds:
        m, vm = train_v42_single(tr_all, va_gse, va_all, esm_all_t, adj_norm_t, device, seed=sd, epochs=args.epochs)
        ens_models.append(m)
        with torch.no_grad():
            sc = torch.exp(m.cohort_log_scale.detach().clamp(-1.2, 1.2)).cpu().numpy()
            learned_cohort_scales[f"seed_{sd}"] = {
                "GSE290282_anchor": 1.0,
                "LABRAT_HepG2": round(float(sc[1]), 4),
                "LABRAT_K562": round(float(sc[2]), 4),
                "TRENDDB_BE2C": round(float(sc[3]), 4),
            }
        print(f"  [Seed {sd}] val={vm} cohort_scales={learned_cohort_scales[f'seed_{sd}']}", flush=True)

    def eval_ens(te_d: dict, label: str) -> tuple[dict, np.ndarray, np.ndarray]:
        mus, vars_, wuts = [], [], []
        for m in ens_models:
            mu, sig, wut = predict_v42(m, te_d, esm_all_t, adj_norm_t, device, use_seen_residual=True)
            mus.append(mu)
            vars_.append(sig ** 2)
            wuts.append(wut)
        mu_e = np.mean(mus, axis=0)
        sig_e = np.sqrt(np.mean(vars_, axis=0) + np.var(mus, axis=0))
        met = compute_metrics(te_d["y"], mu_e, te_d["is_sig"], te_d["rbp_names"], sig_e)
        print(
            f"  [{label:22s}] n={met['n_pairs']:4d} r={met['pearson_r']:.4f} rho={met['spearman_rho']:.4f} "
            f"within_r={met['within_rbp_mean_r']:.4f} mse={met['mse_all']:.5f} "
            f"sign={met['active_sign_acc']:.4f} top50_sign={met.get('top50pct_confident_sign_acc',0):.4f} "
            f"fmse={met['active_focused_mse']:.5f}",
            flush=True,
        )
        return met, mu_e, sig_e

    met_gse, mu_gse, sig_gse = eval_ens(te_gse, "GSE290282 ALL-33")
    cov8 = {"CPSF6", "MBNL1", "NUDT21", "PCBP1", "PRPF4", "RBM22", "RBM5", "YWHAG"}
    m8 = np.isin(te_gse["rbp_names"], list(cov8))
    met_cov8 = compute_metrics(te_gse["y"][m8], mu_gse[m8], te_gse["is_sig"][m8], te_gse["rbp_names"][m8], sig_gse[m8])
    md = te_gse["has_clip"] > 0.5
    met_dir16 = compute_metrics(te_gse["y"][md], mu_gse[md], te_gse["is_sig"][md], te_gse["rbp_names"][md], sig_gse[md])
    met_imp17 = compute_metrics(te_gse["y"][~md], mu_gse[~md], te_gse["is_sig"][~md], te_gse["rbp_names"][~md], sig_gse[~md])
    print(
        f"  [GSE290282 DIRECT-16   ] r={met_dir16['pearson_r']:.4f} mse={met_dir16['mse_all']:.5f} "
        f"sign={met_dir16['active_sign_acc']:.4f} top50_sign={met_dir16.get('top50pct_confident_sign_acc',0):.4f} "
        f"fmse={met_dir16['active_focused_mse']:.5f}",
        flush=True,
    )
    print(
        f"  [GSE290282 COV-8       ] r={met_cov8['pearson_r']:.4f} rho={met_cov8['spearman_rho']:.4f} "
        f"mse={met_cov8['mse_all']:.5f} sign={met_cov8['active_sign_acc']:.4f} "
        f"top50_sign={met_cov8.get('top50pct_confident_sign_acc',0):.4f} fmse={met_cov8['active_focused_mse']:.5f}",
        flush=True,
    )

    met_lab, _, _ = eval_ens(te_lab, "LABRAT ENCODE 107")
    met_cpa, _, _ = eval_ens(te_cpa, "TRENDDB CORE-CPA 14")

    # Save v4.2 ensemble checkpoint
    torch.save(
        {
            "model_state_dicts": [m.state_dict() for m in ens_models],
            "config": {
                "n_rbps_total": len(all_rbps),
                "esm_dim": int(esm_all_t.size(1)),
                "gene_ctx_dim": int(tr_all["gene_ctx"].shape[1]),
                "geom_dim": int(tr_all["geom"].shape[1]),
                "d_rbp": 64,
                "d_gene": 32,
                "dropout": 0.25,
                "n_cohorts": 4,
            },
            "ctx_idx": locus_feats["ctx_idx"],
            "all_rbps": all_rbps,
            "clip_rbps": clip_rbps,
            "qc_rbps": trained_rbps,  # All 146 trained RBPs have calibrated seen residuals!
            "gse_qc_rbps": qc_rbps,
            "core_cpa_14": sorted(CORE_CPA_14),
            "adj_norm": adj_norm_np,
            "impute_w": impute_w,
            "has_clip_vec": has_clip_vec,
        },
        out_ckpt,
    )
    print(f"[CKPT] Saved {out_ckpt} (146 trained RBPs incl. all 14 Core CPA subunits)", flush=True)

    # =========================================================================
    # EXP B: Strict Cross-Cohort-Purged Double Zero-Shot (GSE290282 chr20-22)
    # =========================================================================
    print("\n=== [EXP B] Cross-Cohort-Purged Double Zero-Shot (Unseen RBP x Unseen chr20-22) ===", flush=True)
    lro_v42 = run_cross_cohort_leave_rbp_out(
        df_all, qc_rbps, locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec,
        esm_all_t, adj_norm_t, device, family_clustered=False, n_folds=5, epochs=50,
    )
    print(
        f"  [v4.2 5-Fold LRO (ESM2+GNN)] r={lro_v42['pearson_r']:.4f} rho={lro_v42['spearman_rho']:.4f} "
        f"within_r={lro_v42['within_rbp_mean_r']:.4f} sign={lro_v42['active_sign_acc']:.4f} "
        f"fmse={lro_v42['active_focused_mse']:.5f}",
        flush=True,
    )
    lfo_v42 = run_cross_cohort_leave_rbp_out(
        df_all, qc_rbps, locus_to_idx, rbp_to_all, locus_feats, impute_w, has_clip_vec,
        esm_all_t, adj_norm_t, device, family_clustered=True, n_folds=5, epochs=50,
    )
    print(
        f"  [v4.2 Strict LFO (ESM2+GNN)] r={lfo_v42['pearson_r']:.4f} rho={lfo_v42['spearman_rho']:.4f} "
        f"within_r={lfo_v42['within_rbp_mean_r']:.4f} sign={lfo_v42['active_sign_acc']:.4f} "
        f"fmse={lfo_v42['active_focused_mse']:.5f}",
        flush=True,
    )

    # =========================================================================
    # EXP C: Frozen Modular Fusion vs Unfrozen-Last-Layer End-to-End Fine-Tuning Ablation
    # =========================================================================
    print("\n=== [EXP C] Ablation: Frozen Modular Fusion vs Unfrozen-Last-Layer E2E Fine-Tuning ===", flush=True)
    # Compare single Seed-42 frozen model vs Seed-42 unfrozen-last-layer fine-tuned model
    frozen_s42 = {}
    for tag, te_d in [
        ("gse290282_chr20_22", te_gse),
        ("labrat_chr20_22", te_lab),
        ("trenddb_cpa14_chr20_22", te_cpa),
    ]:
        mu_f, sig_f, _ = predict_v42(ens_models[0], te_d, esm_all_t, adj_norm_t, device, use_seen_residual=True)
        mf = compute_metrics(te_d["y"], mu_f, te_d["is_sig"], te_d["rbp_names"], sig_f)
        frozen_s42[tag] = {k: v for k, v in mf.items() if k != "per_rbp"}

    unfrozen_s42 = run_unfrozen_last_layer_ablation(
        rbp_enc, ens_models[0], df_all, locus_to_idx, rbp_to_all, locus_feats,
        impute_w, has_clip_vec, esm_all_t, adj_norm_t, device, unfreeze_epochs=3, batch_size=64,
    )
    for tag in ("gse290282_chr20_22", "labrat_chr20_22", "trenddb_cpa14_chr20_22"):
        f_m = frozen_s42[tag]
        u_m = unfrozen_s42[tag]
        print(
            f"  [{tag:22s}] FROZEN r={f_m['pearson_r']:.4f} sign={f_m['active_sign_acc']:.4f} fmse={f_m['active_focused_mse']:.5f} "
            f"| UNFROZEN r={u_m['pearson_r']:.4f} sign={u_m['active_sign_acc']:.4f} fmse={u_m['active_focused_mse']:.5f}",
            flush=True,
        )

    report = {
        "version": "CausalAPA_v4.2_146RBP_14CoreCPA",
        "elapsed_seconds": round(time.time() - t0, 1),
        "data_stats": data_stats,
        "learned_cohort_scales": learned_cohort_scales,
        "exp_a_gse290282_all33": met_gse,
        "exp_a_gse290282_cov8": {k: v for k, v in met_cov8.items() if k != "per_rbp"},
        "exp_a_gse290282_direct_clip_16": {k: v for k, v in met_dir16.items() if k != "per_rbp"},
        "exp_a_gse290282_esm2_imputed_17": {k: v for k, v in met_imp17.items() if k != "per_rbp"},
        "exp_a_labrat_encode_107_chr20_22": {k: v for k, v in met_lab.items() if k != "per_rbp"},
        "exp_a_trenddb_core_cpa_14_chr20_22": met_cpa,
        "exp_b_cross_cohort_purged_5fold_lro": {k: v for k, v in lro_v42.items() if k != "per_rbp"},
        "exp_b_cross_cohort_purged_strict_lfo": {k: v for k, v in lfo_v42.items() if k != "per_rbp"},
        "exp_c_fusion_ablation_frozen_s42": frozen_s42,
        "exp_c_fusion_ablation_unfrozen_last_layer_s42": unfrozen_s42,
    }
    report_path = out_dir / "causal_apa_v4_2_zero_leakage_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full v4.2 report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
