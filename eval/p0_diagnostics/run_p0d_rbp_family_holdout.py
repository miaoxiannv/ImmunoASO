#!/usr/bin/env python3
"""
Diagnostic Gate P0-D: Seen-RBP Family-Holdout Transfer & Affectedness Negative-Label Audit
==========================================================================================
Strictly zero-leakage diagnostic gate operating ONLY on the 90 seen eCLIP RBPs and
chr1-17 (split == 0) / chr18-19 dev (split == 1) loci for all fitting, CV, feature
extraction, and covariate-matched evaluations.

Zero-Leakage Contract:
  1. The 20 held-out unseen eCLIP RBPs (`heldout_20_unseen_rbps`) and chr20-22 (`split == 2`)
     are NEVER used for training, feature computation, standardization, CV, or matching.
  2. Read-only raw label-count statistics across splits (including chr20-22 / unseen RBPs)
     are reported strictly as descriptive data-quality audits without fitting or scoring.
  3. Existing model, training, eval files, and checkpoints are read-only and untouched.

Part 1 -- Seen-RBP Protein-Family Holdout CV:
  - Groups all 90 seen eCLIP RBPs into 10 biologically coherent protein / RBD families
    without splitting close paralogs across folds.
  - Builds leak-free RBP descriptors (canonical multi-hot RBD biochemical domains and
    chr1-17 positional eCLIP binding profiles with zero KD labels).
  - Runs strict Leave-One-Family-Out CV (masking all held-out family KD rows and setting
    residuals = 0) evaluating direction prediction on chr18-19 (split == 1) and chr1-17
    held-out family loci, reporting both pooled accuracy and RBP-macro-balanced accuracy
    with RBP-clustered bootstrap 95% CIs.

Part 2 -- LABRAT & TREND-DB Affectedness Negative-Label Audit & Clean-Subset Benchmark:
  - Audits raw MOESM5/6/7_ESM.xlsx, trendseq.RData, and processed parquets by
    dataset x RBP split x chromosome split x label magnitude/NA bucket.
  - Runs strict no-fallback 1:1 caliper matching (within exact dataset x RBP x cell_line
    on chr1-17 standardized log1p(TPM), log1p(UTR_span), n_PAS; dropping unmatched
    positives) comparing old NA-included negatives vs strictly measured-finite weak
    negatives across coverage_tpm_only, binding_magnitude_only, frozen_unified_aff_head,
    and abs_delta_wui.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import openpyxl
import pandas as pd
import pyreadr
import torch
import torch.nn.functional as F
from scipy.stats import binomtest, mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.causal_apa_v2 import (
    CausalAPAv2Endogenous,
    CisEncoderV2,
    ImmunoASOUnified,
    _safe_masked_log_softmax,
    _safe_masked_logits_and_softmax,
)
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

MAX_K = 16
DEVICE = torch.device("cpu")

# ------------------------------------------------------------------------------
# Canonical Protein / RNA-Binding-Domain Family Table for All 90 Seen eCLIP RBPs
# ------------------------------------------------------------------------------
# Biochemical multi-hot feature schema (10 binary canonical RBD / pathway classes):
#   0: RRM
#   1: KH
#   2: ZnF (CCCH / CCHC / C2H2 / RanBP2 / PHD / CH)
#   3: dsRBD
#   4: Helicase (DEAD / DEAH / SF1 / SF2 RNA helicase)
#   5: Core_CPA (core nuclear 3'-end cleavage & polyadenylation subunit)
#   6: Spliceosome (core snRNP / U2AF / SF3 / PRPF / RES spliceosomal factor)
#   7: Nuclear_export_decay (RNA export, exosome/NMD/deadenylation decay, RNA mod/nuclease)
#   8: SR_RS (Arg/Ser-rich SR or SR-related splicing regulator)
#   9: Other_RBD_or_Translation (CSD / PUF / WD40 / Tudor / G-patch / eIF / ribosome)
DOMAIN_FEATURE_NAMES = [
    "RRM",
    "KH",
    "ZnF",
    "dsRBD",
    "Helicase",
    "Core_CPA",
    "Spliceosome",
    "Nuclear_export_decay",
    "SR_RS",
    "Other_RBD_or_Translation",
]

# Explicit mapping for every seen eCLIP RBP with KD records in chr1-19 (90 RBPs total).
# Format: rbp -> (family_name, domain_tags_list, canonical_pfam_summary)
SEEN_RBP_ANNOTATIONS: dict[str, tuple[str, list[str], str]] = {
    # 1. Core CPA machinery (4 RBPs)
    "CPSF6": ("CPA_core", ["RRM", "Core_CPA", "SR_RS"], "CFIm68: RRM + RS-like domain"),
    "CSTF2": ("CPA_core", ["RRM", "Core_CPA"], "CstF-64: RRM + hinge/Pro-Gly"),
    "CSTF2T": ("CPA_core", ["RRM", "Core_CPA"], "tauCstF-64: RRM + hinge/Pro-Gly"),
    "PABPN1": ("CPA_core", ["RRM", "Core_CPA"], "Nuclear poly(A)-binding protein: RRM"),
    # 2. hnRNP / FET / DBHS / SAFB nuclear RRM scaffolds (9 RBPs)
    "HNRNPL": ("HNRNP_RRM", ["RRM"], "4x RRM hnRNP"),
    "HNRNPM": ("HNRNP_RRM", ["RRM"], "3x RRM hnRNP"),
    "HNRNPUL1": ("HNRNP_RRM", ["Other_RBD_or_Translation"], "hnRNP U-like: SAP + SPRY + RGG"),
    "EWSR1": ("HNRNP_RRM", ["RRM", "ZnF"], "FET family: RRM + RanBP2 ZnF + RGG"),
    "TAF15": ("HNRNP_RRM", ["RRM", "ZnF"], "FET family: RRM + RanBP2 ZnF + RGG"),
    "NONO": ("HNRNP_RRM", ["RRM"], "DBHS family: 2x RRM + NOPS"),
    "SFPQ": ("HNRNP_RRM", ["RRM"], "DBHS family: 2x RRM + NOPS"),
    "SAFB2": ("HNRNP_RRM", ["RRM"], "SAFB family: SAP + RRM"),
    "SLTM": ("HNRNP_RRM", ["RRM"], "SAFB-like: SAP + RRM"),
    # 3. SR & RS-domain splicing regulators (6 RBPs)
    "SRSF1": ("SR_SRSF", ["RRM", "SR_RS"], "2x RRM + RS domain"),
    "SRSF9": ("SR_SRSF", ["RRM", "SR_RS"], "2x RRM + RS domain"),
    "TRA2A": ("SR_SRSF", ["RRM", "SR_RS"], "RRM + dual RS domains"),
    "BCLAF1": ("SR_SRSF", ["SR_RS"], "RS-rich splicing/transcriptional regulator"),
    "PPIG": ("SR_SRSF", ["SR_RS", "Other_RBD_or_Translation"], "SR-cyclophilin: PPIase + RS domain"),
    "PPIL4": ("SR_SRSF", ["RRM", "SR_RS", "Other_RBD_or_Translation"], "PPIase + RRM + RS-rich"),
    # 4. KH-domain RBPs (9 RBPs)
    "IGF2BP1": ("KH_domain", ["RRM", "KH"], "2x RRM + 4x KH"),
    "IGF2BP3": ("KH_domain", ["RRM", "KH"], "2x RRM + 4x KH"),
    "PCBP2": ("KH_domain", ["KH"], "3x KH poly(rC)-binding"),
    "KHDRBS1": ("KH_domain", ["KH"], "Sam68: STAR/KH domain"),
    "FMR1": ("KH_domain", ["KH"], "2x KH + RGG + Agenet"),
    "FXR1": ("KH_domain", ["KH"], "2x KH + RGG + Agenet"),
    "FXR2": ("KH_domain", ["KH"], "2x KH + RGG + Agenet"),
    "FUBP3": ("KH_domain", ["KH"], "4x KH far-upstream element BP"),
    "AKAP1": ("KH_domain", ["KH", "Other_RBD_or_Translation"], "KH + Tudor RNA-binding"),
    # 5. Core spliceosome / U2AF / SF3 / PRPF / RES (13 RBPs)
    "U2AF2": ("Spliceosome_U2AF_SF3_PRPF", ["RRM", "Spliceosome"], "U2AF65: 2x RRM + UHM"),
    "SF3A3": ("Spliceosome_U2AF_SF3_PRPF", ["ZnF", "Spliceosome"], "SF3a60: C2H2 ZnF"),
    "SF3B4": ("Spliceosome_U2AF_SF3_PRPF", ["RRM", "Spliceosome"], "SF3b49: 2x RRM"),
    "PRPF4": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Other_RBD_or_Translation"], "U4/U6 snRNP WD40"),
    "PRPF8": ("Spliceosome_U2AF_SF3_PRPF", ["RRM", "Spliceosome"], "U5 snRNP core: RRM-like + Jab1/RNaseH"),
    "EFTUD2": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Other_RBD_or_Translation"], "U5-116kD spliceosomal GTPase"),
    "BUD13": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome"], "RES retention and splicing complex"),
    "CDC40": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Other_RBD_or_Translation"], "PRP17: WD40 step-2 splicing"),
    "SMNDC1": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Other_RBD_or_Translation"], "SPF30: Tudor spliceosome assembly"),
    "RBM22": ("Spliceosome_U2AF_SF3_PRPF", ["RRM", "ZnF", "Spliceosome"], "RRM + C3H1 ZnF catalytic spliceosome"),
    "GPKOW": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Other_RBD_or_Translation"], "G-patch + 2x KOW spliceosome cofactor"),
    "SUGP2": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Other_RBD_or_Translation"], "SURP + G-patch splicing factor"),
    "LSM11": ("Spliceosome_U2AF_SF3_PRPF", ["Spliceosome", "Nuclear_export_decay"], "Sm-like U7 snRNP 3'-end histone processing"),
    # 6. DEAD / DEAH / SF1 RNA Helicases (9 RBPs)
    "DDX1": ("DEAD_DEAH_Helicase", ["Helicase"], "DEAD-box helicase + SPRY"),
    "DDX24": ("DEAD_DEAH_Helicase", ["Helicase"], "DEAD-box RNA helicase"),
    "DDX51": ("DEAD_DEAH_Helicase", ["Helicase"], "DEAD-box RNA helicase"),
    "DDX52": ("DEAD_DEAH_Helicase", ["Helicase"], "DEAD-box RNA helicase"),
    "DDX55": ("DEAD_DEAH_Helicase", ["Helicase"], "DEAD-box RNA helicase"),
    "DDX59": ("DEAD_DEAH_Helicase", ["Helicase"], "DEAD-box RNA helicase"),
    "DDX6": ("DEAD_DEAH_Helicase", ["Helicase", "Nuclear_export_decay"], "DEAD-box helicase: P-body/decapping decay"),
    "UPF1": ("DEAD_DEAH_Helicase", ["Helicase", "ZnF", "Nuclear_export_decay"], "SF1 helicase + CH zinc-binding: NMD"),
    "AQR": ("DEAD_DEAH_Helicase", ["Helicase", "Spliceosome"], "Aquarius: intron-binding SF1 RNA helicase"),
    # 7. Zinc-finger / CSD / PUF / OCRE RBPs (9 RBPs)
    "LIN28B": ("ZincFinger_CSD_PUF", ["ZnF", "Other_RBD_or_Translation"], "CSD + 2x CCHC ZnF"),
    "ZNF622": ("ZincFinger_CSD_PUF", ["ZnF"], "C2H2 zinc-finger RBP"),
    "PHF6": ("ZincFinger_CSD_PUF", ["ZnF"], "2x extended PHD ZnF"),
    "AKAP8L": ("ZincFinger_CSD_PUF", ["ZnF"], "2x C2H2 ZnF nuclear RBP"),
    "RBM5": ("ZincFinger_CSD_PUF", ["RRM", "ZnF", "Spliceosome"], "2x RRM + C2H2/RanBP2 ZnF + OCRE"),
    "YBX3": ("ZincFinger_CSD_PUF", ["Other_RBD_or_Translation"], "Cold-shock domain (CSD) 3'UTR RBP"),
    "PUM2": ("ZincFinger_CSD_PUF", ["Nuclear_export_decay", "Other_RBD_or_Translation"], "8x PUF repeats: 3'UTR deadenylation/decay"),
    "AGGF1": ("ZincFinger_CSD_PUF", ["Other_RBD_or_Translation"], "FHA + G-patch + OCRE"),
    "FASTKD2": ("ZincFinger_CSD_PUF", ["Other_RBD_or_Translation"], "FAST/RAP mitochondrial RNA processing"),
    # 8. Other 3'UTR RRM RBPs (TIA/HuR/PABPC/LARP/GRSF1/FAM120A) (7 RBPs)
    "TIA1": ("Other_RRM_RBP", ["RRM"], "3x RRM + Q-rich U-tract regulator"),
    "TIAL1": ("Other_RRM_RBP", ["RRM"], "TIAR: 3x RRM + Q-rich U-tract regulator"),
    "ELAVL1": ("Other_RRM_RBP", ["RRM"], "HuR: 3x RRM AU-rich 3'UTR stabilizer"),
    "GRSF1": ("Other_RRM_RBP", ["RRM"], "3x qRRM G-rich RBP"),
    "PABPC4": ("Other_RRM_RBP", ["RRM", "Nuclear_export_decay"], "4x RRM + PABC cytoplasmic poly(A) BP"),
    "LARP4": ("Other_RRM_RBP", ["RRM", "Nuclear_export_decay"], "La module + RRM-like poly(A) stabilizer"),
    "FAM120A": ("Other_RRM_RBP", ["Other_RBD_or_Translation"], "OSSA: 3'UTR G-rich RNA-binding"),
    # 9. dsRBD / Nuclease / Nuclear Export / Decay / Modification (12 RBPs)
    "DROSHA": ("dsRBD_Decay_Export_Mod", ["dsRBD", "Nuclear_export_decay"], "2x RNase III + dsRBD"),
    "NKRF": ("dsRBD_Decay_Export_Mod", ["dsRBD", "Other_RBD_or_Translation"], "dsRBD + G-patch rRNA processing"),
    "XPO5": ("dsRBD_Decay_Export_Mod", ["dsRBD", "Nuclear_export_decay"], "dsRNA nuclear exportin"),
    "EXOSC10": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay"], "3'-5' exoribonuclease (nuclear exosome)"),
    "SND1": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay", "Other_RBD_or_Translation"], "4x SNase + Tudor RNA decay/RISC"),
    "FTO": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay"], "m6A RNA demethylase"),
    "NSUN2": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay"], "m5C RNA methyltransferase"),
    "DKC1": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay", "Other_RBD_or_Translation"], "Pseudouridine synthase + PUA domain"),
    "APOBEC3C": ("dsRBD_Decay_Export_Mod", ["ZnF", "Nuclear_export_decay"], "Zn-binding cytidine deaminase"),
    "MTPAP": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay"], "Mitochondrial poly(A) polymerase"),
    "GEMIN5": ("dsRBD_Decay_Export_Mod", ["Spliceosome", "Other_RBD_or_Translation"], "WD40 snRNA-binding SMN complex"),
    "TROVE2": ("dsRBD_Decay_Export_Mod", ["Nuclear_export_decay", "Other_RBD_or_Translation"], "Ro60 HEAT/vWA RNA quality control"),
    # 10. Translation / Ribosome Biogenesis / Misc RBPs (12 RBPs)
    "EIF3D": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "Cap-binding eIF3 subunit"),
    "EIF4E": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "m7G cap-binding translation initiation"),
    "EIF4G2": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "MIF4G/MA3 translation initiation scaffold"),
    "RPS3": ("Translation_Ribosome_Misc", ["KH", "Other_RBD_or_Translation"], "40S ribosomal protein with KH-like fold"),
    "GRWD1": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "WD40 ribosome biogenesis factor"),
    "AATF": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "Ribosome biogenesis / rRNA processing"),
    "BCCIP": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "Ribosome biogenesis nuclear cofactor"),
    "FKBP4": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "PPIase + TPR chaperone RBP"),
    "GTF2F1": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "TFIIF Pol II elongation factor"),
    "SUB1": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "PC4 ssDNA/RNA coactivator"),
    "METAP2": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "Methionine aminopeptidase / eIF2a regulator"),
    "UCHL5": ("Translation_Ribosome_Misc", ["Other_RBD_or_Translation"], "Deubiquitinase / INO80 RBP"),
}


# ------------------------------------------------------------------------------
# Strict RFC-8259 JSON Sanitizer & Statistical Utilities
# ------------------------------------------------------------------------------
def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace any non-finite floats with None."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return 0.0
    x, y = a[ok].astype(np.float64), b[ok].astype(np.float64)
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    r = float(pearsonr(x, y)[0])
    return 0.0 if (math.isnan(r) or math.isinf(r)) else r


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return 0.0
    x, y = a[ok].astype(np.float64), b[ok].astype(np.float64)
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y)[0])
    return 0.0 if (math.isnan(r) or math.isinf(r)) else r


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    ok = np.isfinite(y_true) & np.isfinite(y_score)
    if ok.sum() < 4:
        return None
    yt, ys = y_true[ok], y_score[ok]
    if len(np.unique(yt)) < 2:
        return None
    v = float(roc_auc_score(yt, ys))
    return None if (math.isnan(v) or math.isinf(v)) else v


def compute_smd(va: np.ndarray, vc: np.ndarray) -> float:
    """Standardized mean difference between positives and matched negatives."""
    ma, mc = float(np.mean(va)), float(np.mean(vc))
    va_var = float(np.var(va, ddof=1)) if len(va) > 1 else 0.0
    vc_var = float(np.var(vc, ddof=1)) if len(vc) > 1 else 0.0
    pooled_sd = math.sqrt(max(0.5 * (va_var + vc_var), 1e-12))
    return (ma - mc) / pooled_sd


def u8_to_onehot_ncl(u8_t: torch.Tensor) -> torch.Tensor:
    oh = F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


def u8_to_onehot_nlc(u8_t: torch.Tensor) -> torch.Tensor:
    return F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4].contiguous().float()


# ------------------------------------------------------------------------------
# Feature Extraction & Model Forward Passes (Strictly chr1-17 & chr18-19 Only!)
# ------------------------------------------------------------------------------
def load_or_extract_chr1_19_rbp_features(
    kd_npz: dict[str, np.ndarray],
    h5_path: Path,
    rbp_ckpt_path: Path,
    cache_npz: Path | None,
) -> dict[str, np.ndarray]:
    """
    Extract frozen RBPFoundationEncoder1024 features (rbp_loc, rbp_wid, h_1kb) strictly for
    unique chr1-17 / chr18-19 loci touched by seen eCLIP RBPs (ZERO chr20-22 loci!).
    """
    with h5py.File(h5_path, "r") as hf:
        slices = hf["locus_slices"][:]
        locus_split = hf["locus_split"][:]

    loci_set: set[int] = set()
    for tag in ("trend", "labrat"):
        m = (
            ((kd_npz[f"{tag}_split"] == 0) | (kd_npz[f"{tag}_split"] == 1))
            & (~kd_npz[f"{tag}_is_heldout_rbp"])
            & (kd_npz[f"{tag}_eclip_idx"] >= 0)
        )
        loci_set.update(kd_npz[f"{tag}_locus_idx"][m].tolist())
    locus_ids = np.array(sorted(loci_set), dtype=np.int32)
    assert np.all(np.isin(locus_split[locus_ids], [0, 1])), "LEAKAGE: chr20-22 locus detected!"

    if cache_npz is not None and cache_npz.exists():
        dat = np.load(cache_npz)
        if np.array_equal(dat["locus_ids"], locus_ids):
            print(f"  [Cache HIT] Loaded frozen RBP-126 features for {len(locus_ids)} chr1-19 loci from {cache_npz}", flush=True)
            return {k: dat[k] for k in dat.files}

    t0 = time.time()
    with h5py.File(h5_path, "r") as hf:
        u1024_all = hf["pas_1024_u8"][:]

    pas_chunks = []
    sub_slices = np.zeros((len(locus_ids), 2), dtype=np.int32)
    cur = 0
    for i, li in enumerate(locus_ids):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        pas_chunks.append(np.arange(s0, s0 + K, dtype=np.int32))
        sub_slices[i, 0] = cur
        sub_slices[i, 1] = K
        cur += K
    pas_idx = np.concatenate(pas_chunks)
    u1024_sub = u1024_all[pas_idx]
    del u1024_all

    n_pas = len(pas_idx)
    print(f"  [Extract] Computing frozen RBPFoundationEncoder1024 (float32) for {len(locus_ids)} loci ({n_pas} PAS)...", flush=True)
    ck = torch.load(rbp_ckpt_path, map_location="cpu", weights_only=False)
    rbp_model = RBPFoundationEncoder1024(
        n_rbps=len(ck["rbps"]), d_model=int(ck["d_model"]), seq_len=int(ck["seq_len"])
    ).float().eval()
    rbp_model.load_state_dict(ck["model"], strict=True)

    rbp_loc = np.empty((n_pas, 126), dtype=np.float32)
    rbp_wid = np.empty((n_pas, 126), dtype=np.float32)
    h_1kb = np.empty((n_pas, 1280), dtype=np.float32)
    bs = 64
    with torch.no_grad():
        for i in range(0, n_pas, bs):
            j = min(n_pas, i + bs)
            x = u8_to_onehot_nlc(torch.from_numpy(u1024_sub[i:j]))
            emb, pl, pw = rbp_model.extract_embedding(x)
            h_1kb[i:j] = emb[:, :1280].float().numpy()
            rbp_loc[i:j] = pl.float().numpy()
            rbp_wid[i:j] = pw.float().numpy()
            if (i // bs) % 50 == 0 or j == n_pas:
                print(f"    {j:5d}/{n_pas} ({100.0*j/n_pas:5.1f}%) | {time.time()-t0:.1f}s", flush=True)

    out = {
        "locus_ids": locus_ids,
        "sub_slices": sub_slices,
        "pas_idx": pas_idx,
        "rbp_loc": rbp_loc,
        "rbp_wid": rbp_wid,
        "h_1kb": h_1kb,
    }
    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_npz, **out)
    return out


def pack_subset_loci(
    h5_path: Path,
    feat_cache: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[int, int], np.ndarray]:
    """Pack the 3,333 chr1-19 loci into padded (N_sub, MAX_K, ...) tensors plus locus covariates."""
    locus_ids = feat_cache["locus_ids"]
    sub_slices = feat_cache["sub_slices"]
    pas_idx = feat_cache["pas_idx"]
    rloc_flat = feat_cache["rbp_loc"]
    rwid_flat = feat_cache["rbp_wid"]
    h1kb_flat = feat_cache["h_1kb"]

    with h5py.File(h5_path, "r") as hf:
        u205_flat = hf["pas_205_u8"][:][pas_idx]
        bio_flat = hf["pas_bio"][:][pas_idx]
        geo_flat = hf["pas_geo"][:][pas_idx]
        coords_flat = hf["pas_coords"][:][pas_idx]
        wui_w_flat = hf["pas_wui_weights"][:][pas_idx]
        locus_split_all = hf["locus_split"][:]
        slices_all = hf["locus_slices"][:]
        ps_obs_locus = hf["ps_obs_locus"][:]
        ps_obs_tpm = hf["ps_obs_tpm"][:]
        pas_coords_all = hf["pas_coords"][:]
        n_ps_t = int(hf["ps_is_heldout"].shape[0])

    # Exact locus covariates matching train_immunoaso_unified.py (standardized strictly on chr1-17!)
    n_loci_all = len(slices_all)
    locus_tot_tpm = np.zeros(n_loci_all, dtype=np.float64)
    np.add.at(locus_tot_tpm, ps_obs_locus, ps_obs_tpm)
    locus_log1p_tpm = np.log1p(locus_tot_tpm / float(n_ps_t)).astype(np.float32)
    locus_log1p_span = np.array(
        [
            math.log1p(abs(int(pas_coords_all[int(s0) + int(K) - 1]) - int(pas_coords_all[int(s0)])))
            for s0, K in slices_all
        ],
        dtype=np.float32,
    )
    locus_n_pas = slices_all[:, 1].astype(np.float32)
    locus_cov_raw = np.stack([locus_log1p_tpm, locus_log1p_span, locus_n_pas], axis=-1)

    N = len(locus_ids)
    pas_205 = np.full((N, MAX_K, 205), 4, dtype=np.uint8)
    geo = np.zeros((N, MAX_K, 9), dtype=np.float32)
    bio = np.zeros((N, MAX_K, 8), dtype=np.float32)
    rloc = np.zeros((N, MAX_K, 126), dtype=np.float32)
    rwid = np.zeros((N, MAX_K, 126), dtype=np.float32)
    h1kb = np.zeros((N, MAX_K, 1280), dtype=np.float32)
    coords = np.zeros((N, MAX_K), dtype=np.int64)
    wui_w = np.zeros((N, MAX_K), dtype=np.float32)
    vm = np.zeros((N, MAX_K), dtype=bool)
    gc_205 = np.zeros((N, MAX_K), dtype=np.float32)
    u_205 = np.zeros((N, MAX_K), dtype=np.float32)

    for i in range(N):
        s0, K = int(sub_slices[i, 0]), int(sub_slices[i, 1])
        s1 = s0 + K
        u205_k = u205_flat[s0:s1]
        pas_205[i, :K] = u205_k
        geo[i, :K] = geo_flat[s0:s1]
        bio[i, :K] = bio_flat[s0:s1]
        rloc[i, :K] = rloc_flat[s0:s1]
        rwid[i, :K] = rwid_flat[s0:s1]
        h1kb[i, :K] = h1kb_flat[s0:s1]
        coords[i, :K] = coords_flat[s0:s1].astype(np.int64)
        wui_w[i, :K] = wui_w_flat[s0:s1]
        vm[i, :K] = True
        # Base encoding: A=0, C=1, G=2, T/U=3, N=4
        valid_nt = np.maximum((u205_k < 4).sum(axis=-1), 1)
        gc_205[i, :K] = ((u205_k == 1) | (u205_k == 2)).sum(axis=-1) / valid_nt
        u_205[i, :K] = (u205_k == 3).sum(axis=-1) / valid_nt

    global_to_local = {int(li): i for i, li in enumerate(locus_ids)}
    packed = {
        "locus_ids": locus_ids,
        "locus_split": locus_split_all[locus_ids],
        "pas_205_u8": pas_205,
        "geo": geo,
        "bio": bio,
        "rbp_loc": rloc,
        "rbp_wid": rwid,
        "h_1kb": h1kb,
        "coords": coords,
        "wui_w": wui_w,
        "valid_mask": vm,
        "gc_205": gc_205,
        "u_205": u_205,
    }
    return packed, global_to_local, locus_cov_raw


@torch.no_grad()
def _encode_cis_flat_batched(
    cis_model: CisEncoderV2,
    pas_205_u8: np.ndarray,
    valid_mask: np.ndarray,
    pas_batch_size: int = 256,
    label: str = "cis",
) -> tuple[np.ndarray, np.ndarray]:
    """Run CisEncoderV2 on flat valid PAS sites in CPU-cache-friendly batches."""
    t0 = time.time()
    N, K, L = pas_205_u8.shape
    flat_mask = valid_mask.reshape(-1)
    flat_idx = np.flatnonzero(flat_mask)
    u8_v = pas_205_u8.reshape(-1, L)[flat_idx]
    n_valid = len(flat_idx)
    fc_v = np.empty(n_valid, dtype=np.float32)
    fcb_v = np.empty(n_valid, dtype=np.float32)

    for i in range(0, n_valid, pas_batch_size):
        j = min(n_valid, i + pas_batch_size)
        oh = u8_to_onehot_ncl(torch.from_numpy(u8_v[i:j]))
        oc = cis_model.forward(oh, lib_ids=None)
        l206 = oc["logits_206"].float()
        lse_in = torch.logsumexp(l206[:, 77:127], dim=-1)
        lse_out = torch.logsumexp(torch.cat([l206[:, :77], l206[:, 127:]], dim=-1), dim=-1)
        fc_v[i:j] = oc["f_cis"].float().numpy()
        fcb_v[i:j] = (lse_in - lse_out).clamp(-16.118095, 16.118095).numpy()
        if (i // pas_batch_size) % 25 == 0 or j == n_valid:
            print(f"    [{label}] {j:5d}/{n_valid} PAS ({100.0*j/n_valid:5.1f}%) | {time.time()-t0:.1f}s", flush=True)

    fc = np.zeros(N * K, dtype=np.float32)
    fcb = np.zeros(N * K, dtype=np.float32)
    fc[flat_idx] = fc_v
    fcb[flat_idx] = fcb_v
    return fc.reshape(N, K), fcb.reshape(N, K)


@torch.no_grad()
def compute_phase2_zero_kd_baselines(
    packed: dict[str, np.ndarray],
    fcis_ckpt_path: Path,
    phase2_ckpt_path: Path,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """
    Compute 100%-KD-free baseline p_ctrl, f_cis, and Phase 2 endogenous Phi_p2 / rbp_base_alpha
    using ONLY Phase 1 CisEncoderV2 + Phase 2 CausalAPAv2Endogenous (ZERO KD gradients on any RBP!).
    """
    ck_fc = torch.load(fcis_ckpt_path, map_location="cpu", weights_only=False)
    fcis_model = CisEncoderV2(**ck_fc["config"]).float().eval()
    fcis_model.load_state_dict(ck_fc["model_state_dict"], strict=True)

    f_cis_out, f_cis_band_out = _encode_cis_flat_batched(
        fcis_model, packed["pas_205_u8"], packed["valid_mask"], pas_batch_size=256, label="Phase1_CisV2"
    )

    ck_p2 = torch.load(phase2_ckpt_path, map_location="cpu", weights_only=False)
    p2_model = CausalAPAv2Endogenous(**ck_p2["config"]).float().eval()
    p2_model.load_state_dict(ck_p2["model_state_dict"], strict=True)

    N = len(packed["locus_ids"])
    p_ctrl_p2 = np.zeros((N, MAX_K), dtype=np.float32)
    phi_p2_out = np.zeros((N, MAX_K, 126), dtype=np.float32)
    s_base_p2 = np.zeros((N, MAX_K), dtype=np.float32)

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        vm = torch.from_numpy(packed["valid_mask"][i:j])
        fc = torch.from_numpy(f_cis_out[i:j])
        fcb = torch.from_numpy(f_cis_band_out[i:j])
        geo = torch.from_numpy(packed["geo"][i:j])
        bio = torch.from_numpy(packed["bio"][i:j])
        h1kb = torch.from_numpy(packed["h_1kb"][i:j])
        rloc = torch.from_numpy(packed["rbp_loc"][i:j])
        rwid = torch.from_numpy(packed["rbp_wid"][i:j])
        coords = torch.from_numpy(packed["coords"][i:j])
        ww = torch.from_numpy(packed["wui_w"][i:j])

        base = p2_model.compute_locus_base_terms(fc, fcb, geo, bio, h1kb, rloc, rwid, coords, vm)
        o_ctrl = p2_model.compose_state_logits(base, vm, ww, a_rbp=None)
        p_ctrl_p2[i:j] = o_ctrl["probs"].numpy()
        s_base_p2[i:j] = o_ctrl["logits"].numpy()
        phi_p2_out[i:j] = base["phi_rbp"].numpy()

    return {
        "f_cis_p1": f_cis_out,
        "p_ctrl_p2": p_ctrl_p2,
        "s_base_p2": s_base_p2,
        "phi_p2": phi_p2_out,
        "p2_rbp_base_alpha": p2_model.rbp_base_alpha.detach().float().numpy().copy(),
        "p2_gamma_rbp": p2_model.gamma_rbp.detach().float().numpy().copy(),
    }


@torch.no_grad()
def compute_unified_model_cache(
    packed: dict[str, np.ndarray],
    unified_ckpt_path: Path,
    batch_size: int = 256,
) -> tuple[ImmunoASOUnified, dict[str, torch.Tensor]]:
    """Load frozen ImmunoASOUnified checkpoint and precompute base locus terms strictly on chr1-19."""
    ck = torch.load(unified_ckpt_path, map_location="cpu", weights_only=False)
    model = ImmunoASOUnified(**ck["config"]).float().eval()
    model.load_state_dict(ck["model_state_dict"], strict=True)

    fc_u, fcb_u = _encode_cis_flat_batched(
        model.cis_encoder, packed["pas_205_u8"], packed["valid_mask"], pas_batch_size=256, label="Unified_CisV2"
    )

    N = len(packed["locus_ids"])
    parts: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("term1_cis", "term2_geo", "term3_base", "phi_rbp", "rel_pos")
    }
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        vm = torch.from_numpy(packed["valid_mask"][i:j])
        res = model.compute_locus_base_terms(
            torch.from_numpy(fc_u[i:j]),
            torch.from_numpy(fcb_u[i:j]),
            torch.from_numpy(packed["geo"][i:j]),
            torch.from_numpy(packed["bio"][i:j]),
            None,
            torch.from_numpy(packed["rbp_loc"][i:j]),
            torch.from_numpy(packed["rbp_wid"][i:j]),
            torch.from_numpy(packed["coords"][i:j]),
            vm,
        )
        for k in parts:
            parts[k].append(res[k].float().cpu())
    base_all = {k: torch.cat(v, dim=0) for k, v in parts.items()}
    return model, base_all


@torch.no_grad()
def predict_unified_rows(
    model: ImmunoASOUnified,
    base_all: dict[str, torch.Tensor],
    packed: dict[str, np.ndarray],
    local_loci: np.ndarray,
    eclip_idx: np.ndarray,
    cell_id: np.ndarray,
    use_res: bool,
    mode: str = "standard",
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    """
    Run frozen ImmunoASOUnified eCLIP KD inference on seen-RBP chr1-19 rows.
    Precomputes per-(cell_id, locus) baseline o_ctrl once for O(1) lookup, verified bit-equivalent
    to model.predict_eclip_kd.
    Modes:
      - "standard": exact model.predict_eclip_kd(..., use_res=use_res)
      - "zero_delta_kd_cell": sets cell_id delta_kd_cell to 0 (isolates rbp_base_alpha)
      - "gamma_rbp_only": replaces w_eff_r with gamma_rbp[r] (strictly zero KD gradient!)
    """
    N_loci = base_all["term1_cis"].shape[0]
    vm_all = torch.from_numpy(packed["valid_mask"])
    ww_all = torch.from_numpy(packed["wui_w"]).float()
    rloc_all = torch.from_numpy(packed["rbp_loc"]).float()
    rwid_all = torch.from_numpy(packed["rbp_wid"]).float()
    phi_all = base_all["phi_rbp"].float()
    rel_pos_all = base_all["rel_pos"].float()

    # Precompute baseline (s_ctrl, p_ctrl, wui_ctrl) once for all 3 KD cell lines (or cell-free)
    if mode == "standard":
        a_cells, gl_cells = model.get_kd_cell_ctrl_activity(torch.arange(3, dtype=torch.long))
        o_cells = model.compose_state_logits(
            base_all,
            vm_all,
            ww_all,
            a_cells.unsqueeze(0).expand(N_loci, -1, -1),
            gl_cells.unsqueeze(0).expand(N_loci, -1),
        )
        # Transpose to (3, N_loci, K) and (3, N_loci)
        s_ctrl_tbl = o_cells["logits"].permute(1, 0, 2).contiguous()
        p_ctrl_tbl = o_cells["probs"].permute(1, 0, 2).contiguous()
        wui_ctrl_tbl = o_cells["wui"].permute(1, 0).contiguous()
        a_cell_tbl = a_cells.float()  # (3, 126)
    else:
        o_none = model.compose_state_logits(base_all, vm_all, ww_all, a_rbp=None, global_len=None)
        s_ctrl_none = o_none["logits"]
        p_ctrl_none = o_none["probs"]
        wui_ctrl_none = o_none["wui"]

    N = len(local_loci)
    dwui = np.zeros(N, dtype=np.float32)
    aff_l = np.zeros(N, dtype=np.float32)

    k_g = F.softplus(model.kd_gamma_scale_raw).float()
    gamma_v = model.gamma_rbp.float()
    base_a_v = model.rbp_base_alpha.float()
    res_loc_v = model.kd_res_loc.float()
    res_wid_v = model.kd_res_wid.float()
    res_pos_v = model.kd_res_pos.float()
    res_gl_v = model.kd_res_gl.float()

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        li = torch.from_numpy(local_loci[i:j]).long()
        ri = torch.from_numpy(eclip_idx[i:j]).long()
        ci = torch.from_numpy(cell_id[i:j]).long()
        vm = vm_all[li]
        vm_f = vm.float()
        ww = ww_all[li]
        u_c = rel_pos_all[li] - 0.5

        phi_r = phi_all[li, :, ri] * vm_f
        bloc_r = rloc_all[li, :, ri] * vm_f
        bwid_r = rwid_all[li, :, ri] * vm_f

        if mode == "standard":
            s_ctrl = s_ctrl_tbl[ci, li]
            p_ctrl = p_ctrl_tbl[ci, li]
            wui_ctrl = wui_ctrl_tbl[ci, li]
            w_eff = base_a_v[ri] + a_cell_tbl[ci, ri]
        else:
            s_ctrl = s_ctrl_none[li]
            p_ctrl = p_ctrl_none[li]
            wui_ctrl = wui_ctrl_none[li]
            w_eff = base_a_v[ri] if mode == "zero_delta_kd_cell" else gamma_v[ri]

        ds_kd = (-k_g * w_eff).unsqueeze(-1) * phi_r
        if mode == "standard" and use_res:
            ds_kd = ds_kd + (
                res_pos_v[ri].unsqueeze(-1) * phi_r * u_c
                + res_loc_v[ri].unsqueeze(-1) * bloc_r
                + res_wid_v[ri].unsqueeze(-1) * bwid_r
                + res_gl_v[ri].unsqueeze(-1) * u_c
            )
        ds_kd = ds_kd * vm_f
        s_kd, p_kd = _safe_masked_logits_and_softmax(s_ctrl + ds_kd, vm, dim=-1)
        wui_kd = (p_kd * ww).sum(dim=-1)
        d_w = wui_kd - wui_ctrl
        dwui[i:j] = d_w.numpy()

        if mode == "standard":
            log_p_kd = _safe_masked_log_softmax(s_kd, vm, dim=-1)
            log_p_ctrl = _safe_masked_log_softmax(s_ctrl, vm, dim=-1)
            kl_diff = (log_p_kd - log_p_ctrl) * vm_f
            kl_shift = (p_kd * kl_diff * vm_f).sum(dim=-1).clamp_min(0.0)
            max_abs_dpau = (torch.sqrt((p_kd - p_ctrl) ** 2 + 1e-8) * vm_f).max(dim=-1).values
            p_sqrt = torch.sqrt(p_ctrl.clamp_min(0.0) + 1e-6) * vm_f
            bloc_max = (p_sqrt * bloc_r).max(dim=-1).values
            bwid_max = (p_sqrt * bwid_r).max(dim=-1).values
            bloc_mean = (p_ctrl * bloc_r * vm_f).sum(dim=-1)
            sens_x = torch.stack(
                [
                    torch.sqrt(d_w ** 2 + 1e-8) * 5.0,
                    kl_shift.clamp_max(5.0) * 5.0,
                    max_abs_dpau * 5.0,
                    bloc_max,
                    bwid_max,
                    bloc_mean,
                ],
                dim=-1,
            )
            aff_l[i:j] = model.eclip_aff_head(sens_x).squeeze(-1).numpy()
        else:
            aff_l[i:j] = np.abs(dwui[i:j])

    return {"delta_wui": dwui, "aff_logit": aff_l}


# ------------------------------------------------------------------------------
# Part 1: RBP Descriptors & Strict Leave-One-Family-Out CV
# ------------------------------------------------------------------------------
def compute_binding_covariances(
    packed: dict[str, np.ndarray],
    p_ctrl: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Compute exact locus x RBP binding covariance Cov_{p_ctrl}(w_k, Phi_{gkr}) and binding
    magnitude statistics using purely KD-free frozen eCLIP features Phi_raw = 0.5*(loc + wid).
    Shapes returned: (N_loci, 126).
    """
    vm = packed["valid_mask"]
    w = packed["wui_w"].astype(np.float64)
    p = p_ctrl.astype(np.float64) * vm
    p_sum = np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    p = p / p_sum

    rloc = packed["rbp_loc"].astype(np.float64) * vm[:, :, None]
    rwid = packed["rbp_wid"].astype(np.float64) * vm[:, :, None]
    phi_raw = 0.5 * rloc + 0.5 * rwid

    w_bar = (p * w).sum(axis=1, keepdims=True)  # (N, 1)
    dw = w - w_bar  # (N, K)

    phi_bar = np.einsum("nk,nkr->nr", p, phi_raw)  # (N, 126)
    dphi = phi_raw - phi_bar[:, None, :]  # (N, K, 126)
    cov_w_phi = np.einsum("nk,nk,nkr->nr", p, dw, dphi).astype(np.float32)

    # Also compute pure rbp_loc covariance and binding magnitude stats for Part 2
    loc_bar = np.einsum("nk,nkr->nr", p, rloc)
    cov_w_loc = np.einsum("nk,nk,nkr->nr", p, dw, rloc - loc_bar[:, None, :]).astype(np.float32)

    var_p_phi = np.einsum("nk,nkr->nr", p, dphi ** 2)
    std_p_phi = np.sqrt(np.maximum(var_p_phi, 0.0)).astype(np.float32)

    # Unweighted max and std across valid PAS sites per locus
    max_phi = np.where(vm[:, :, None], phi_raw, -1.0).max(axis=1).astype(np.float32)
    max_loc = np.where(vm[:, :, None], rloc, -1.0).max(axis=1).astype(np.float32)
    n_valid = np.maximum(vm.sum(axis=1, keepdims=True), 1.0)
    mean_u_phi = (phi_raw * vm[:, :, None]).sum(axis=1, keepdims=True) / n_valid[:, :, None]
    var_u_phi = (((phi_raw - mean_u_phi) ** 2) * vm[:, :, None]).sum(axis=1) / n_valid
    std_u_phi = np.sqrt(np.maximum(var_u_phi, 0.0)).astype(np.float32)

    return {
        "cov_w_phi": cov_w_phi,
        "cov_w_loc": cov_w_loc,
        "max_phi": max_phi,
        "max_loc": max_loc,
        "std_u_phi": std_u_phi,
        "std_p_phi": std_p_phi,
    }


def build_chr1_17_eclip_profile_descriptors(
    packed: dict[str, np.ndarray],
    f_cis_p1: np.ndarray,
    cov_w_phi: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """
    Build 12-dim positional eCLIP binding profile descriptors for all 126 RBPs strictly
    from chr1-17 loci (split == 0), using ZERO KD labels!
    """
    m_tr = packed["locus_split"] == 0
    vm = packed["valid_mask"][m_tr]
    rloc = packed["rbp_loc"][m_tr]
    rwid = packed["rbp_wid"][m_tr]
    gc = packed["gc_205"][m_tr]
    u_frac = packed["u_205"][m_tr]
    fcis = f_cis_p1[m_tr]
    cov_tr = cov_w_phi[m_tr]

    n_tr = int(m_tr.sum())
    ks = vm.sum(axis=1).astype(np.int32)
    ar = np.arange(n_tr)

    # Proximal PAS is k=0; distal PAS is k=K-1
    loc_prox = rloc[ar, 0, :]  # (N_tr, 126)
    loc_dist = rloc[ar, ks - 1, :]
    wid_prox = rwid[ar, 0, :]
    wid_dist = rwid[ar, ks - 1, :]

    # Flatten valid chr1-17 PAS sites
    flat_loc = rloc[vm]  # (N_pas_tr, 126)
    flat_wid = rwid[vm]
    flat_gc = gc[vm].astype(np.float64)
    flat_u = u_frac[vm].astype(np.float64)
    flat_fc = fcis[vm].astype(np.float64)

    gc_c = flat_gc - flat_gc.mean()
    gc_n = np.linalg.norm(gc_c) + 1e-12
    u_c = flat_u - flat_u.mean()
    u_n = np.linalg.norm(u_c) + 1e-12
    fc_c = flat_fc - flat_fc.mean()
    fc_n = np.linalg.norm(fc_c) + 1e-12

    fl_c = flat_loc.astype(np.float64) - flat_loc.mean(axis=0, keepdims=True)
    fl_n = np.linalg.norm(fl_c, axis=0) + 1e-12

    corr_gc = (gc_c @ fl_c) / (gc_n * fl_n)
    corr_u = (u_c @ fl_c) / (u_n * fl_n)
    corr_fc = (fc_c @ fl_c) / (fc_n * fl_n)

    mean_loc_all = flat_loc.mean(axis=0)
    mean_wid_all = flat_wid.mean(axis=0)
    mean_loc_prox = loc_prox.mean(axis=0)
    mean_loc_dist = loc_dist.mean(axis=0)
    dist_minus_prox_loc = mean_loc_dist - mean_loc_prox
    loc_minus_wid = mean_loc_all - mean_wid_all
    dist_minus_prox_lw = (loc_dist - wid_dist).mean(axis=0) - (loc_prox - wid_prox).mean(axis=0)
    mean_cov = cov_tr.mean(axis=0)
    std_cov = cov_tr.std(axis=0)

    feat_names = [
        "mean_loc_all",
        "mean_wid_all",
        "mean_loc_prox",
        "mean_loc_dist",
        "dist_minus_prox_loc",
        "loc_minus_wid",
        "dist_minus_prox_loc_minus_wid",
        "corr_gc_205",
        "corr_u_205",
        "corr_fcis_p1",
        "mean_cov_w_phi",
        "std_cov_w_phi",
    ]
    mat = np.stack(
        [
            mean_loc_all,
            mean_wid_all,
            mean_loc_prox,
            mean_loc_dist,
            dist_minus_prox_loc,
            loc_minus_wid,
            dist_minus_prox_lw,
            corr_gc,
            corr_u,
            corr_fc,
            mean_cov,
            std_cov,
        ],
        axis=-1,
    ).astype(np.float64)
    return mat, feat_names


def predict_ridge(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, lam: float) -> np.ndarray:
    """Standardize using X_train only, fit closed-form ridge with unpenalized intercept, predict on X_eval."""
    mu_x = X_train.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_train.std(axis=0, keepdims=True), 1e-6)
    X_tr_s = (X_train - mu_x) / sd_x
    X_ev_s = (X_eval - mu_x) / sd_x
    mu_y = float(y_train.mean())
    yc = y_train - mu_y
    d = X_tr_s.shape[1]
    w = np.linalg.solve(X_tr_s.T @ X_tr_s + lam * np.eye(d, dtype=np.float64), X_tr_s.T @ yc)
    return X_ev_s @ w + mu_y


def select_ridge_lambda_inner_lfo(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    fam_tr: np.ndarray,
    lam_grid: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
) -> float:
    """Select ridge L2 penalty strictly via inner Leave-One-Family-Out CV inside training families."""
    uniq_fams = np.unique(fam_tr)
    best_lam = 10.0
    best_mse = float("inf")
    for lam in lam_grid:
        sq_errs = []
        for f in uniq_fams:
            m_val = fam_tr == f
            m_fit = ~m_val
            if m_fit.sum() < 2 or m_val.sum() == 0:
                continue
            pred = predict_ridge(X_tr[m_fit], y_tr[m_fit], X_tr[m_val], lam)
            sq_errs.append((pred - y_tr[m_val]) ** 2)
        if sq_errs:
            mse = float(np.mean(np.concatenate(sq_errs)))
            if mse < best_mse:
                best_mse = mse
                best_lam = float(lam)
    return best_lam


def compute_direction_metrics_with_cluster_ci(
    y_dir: np.ndarray,
    pred_score: np.ndarray,
    rbp_ids: np.ndarray,
    signed_len: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """
    Compute pooled accuracy, pooled balanced accuracy, RBP-macro-balanced accuracy, and
    RBP-clustered bootstrap 95% CIs (resampling RBPs with replacement!).
    """
    n_ev = int(len(y_dir))
    if n_ev == 0:
        return {"n_events": 0, "n_rbps": 0}

    pred_sign = np.sign(pred_score)
    correct = (pred_sign == y_dir).astype(np.float64)
    n_zero = int((pred_sign == 0).sum())

    pooled_acc = float(correct.mean())
    m_s = y_dir == -1
    m_l = y_dir == 1
    short_rec = float(correct[m_s].mean()) if m_s.sum() > 0 else None
    long_rec = float(correct[m_l].mean()) if m_l.sum() > 0 else None
    pooled_bal_acc = (
        0.5 * (short_rec + long_rec) if (short_rec is not None and long_rec is not None) else None
    )

    # Pre-aggregate per-RBP sufficient statistics for fast exact RBP-clustered bootstrap
    uniq_rbps = np.unique(rbp_ids)
    n_rbps = int(len(uniq_rbps))
    r_n = np.zeros(n_rbps, dtype=np.float64)
    r_hits = np.zeros(n_rbps, dtype=np.float64)
    r_acc = np.zeros(n_rbps, dtype=np.float64)
    r_bal = np.full(n_rbps, np.nan, dtype=np.float64)
    r_has_both = np.zeros(n_rbps, dtype=bool)
    r_ns = np.zeros(n_rbps, dtype=np.float64)
    r_hs = np.zeros(n_rbps, dtype=np.float64)
    r_nl = np.zeros(n_rbps, dtype=np.float64)
    r_hl = np.zeros(n_rbps, dtype=np.float64)

    for idx_r, rid in enumerate(uniq_rbps):
        mr = rbp_ids == rid
        r_n[idx_r] = float(mr.sum())
        r_hits[idx_r] = float(correct[mr].sum())
        r_acc[idx_r] = r_hits[idx_r] / r_n[idx_r]
        ms_r = mr & m_s
        ml_r = mr & m_l
        r_ns[idx_r] = float(ms_r.sum())
        r_hs[idx_r] = float(correct[ms_r].sum())
        r_nl[idx_r] = float(ml_r.sum())
        r_hl[idx_r] = float(correct[ml_r].sum())
        if r_ns[idx_r] > 0 and r_nl[idx_r] > 0:
            r_has_both[idx_r] = True
            r_bal[idx_r] = 0.5 * (r_hs[idx_r] / r_ns[idx_r] + r_hl[idx_r] / r_nl[idx_r])

    macro_acc = float(r_acc.mean())
    n_both = int(r_has_both.sum())
    macro_bal_acc = float(np.nanmean(r_bal)) if n_both > 0 else None

    # RBP-clustered bootstrap
    rng = np.random.default_rng(seed)
    boot_pooled = np.empty(n_boot, dtype=np.float64)
    boot_pbal = np.full(n_boot, np.nan, dtype=np.float64)
    boot_macc = np.empty(n_boot, dtype=np.float64)
    boot_mbal = np.full(n_boot, np.nan, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_rbps, size=n_rbps)
        boot_pooled[b] = r_hits[draw].sum() / max(r_n[draw].sum(), 1.0)
        ns_b, nl_b = r_ns[draw].sum(), r_nl[draw].sum()
        if ns_b > 0 and nl_b > 0:
            boot_pbal[b] = 0.5 * (r_hs[draw].sum() / ns_b + r_hl[draw].sum() / nl_b)
        boot_macc[b] = r_acc[draw].mean()
        both_d = r_has_both[draw]
        if both_d.any():
            boot_mbal[b] = r_bal[draw][both_d].mean()

    def _ci(arr: np.ndarray) -> list[float] | None:
        fin = arr[np.isfinite(arr)]
        if len(fin) < 10:
            return None
        return [round(float(np.percentile(fin, 2.5)), 4), round(float(np.percentile(fin, 97.5)), 4)]

    out = {
        "n_events": n_ev,
        "n_rbps": n_rbps,
        "n_rbps_both_classes": n_both,
        "n_zero_pred": n_zero,
        "pooled_acc": round(pooled_acc, 4),
        "pooled_acc_ci95": _ci(boot_pooled),
        "pooled_bal_acc": round(pooled_bal_acc, 4) if pooled_bal_acc is not None else None,
        "pooled_bal_acc_ci95": _ci(boot_pbal),
        "short_recall": round(short_rec, 4) if short_rec is not None else None,
        "long_recall": round(long_rec, 4) if long_rec is not None else None,
        "rbp_macro_acc": round(macro_acc, 4),
        "rbp_macro_acc_ci95": _ci(boot_macc),
        "rbp_macro_bal_acc": round(macro_bal_acc, 4) if macro_bal_acc is not None else None,
        "rbp_macro_bal_acc_ci95": _ci(boot_mbal),
    }
    if signed_len is not None:
        out["spearman_rho"] = round(safe_spearman(signed_len, pred_score), 4)
    return out


def paired_cluster_bootstrap_diff(
    y_dir: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    rbp_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Paired RBP-clustered bootstrap difference (method A minus method B) on pooled acc & macro bal acc."""
    uniq_rbps = np.unique(rbp_ids)
    n_rbps = len(uniq_rbps)
    ca = (np.sign(score_a) == y_dir).astype(np.float64)
    cb = (np.sign(score_b) == y_dir).astype(np.float64)
    m_s, m_l = y_dir == -1, y_dir == 1

    rn = np.zeros(n_rbps)
    ha, hb = np.zeros(n_rbps), np.zeros(n_rbps)
    ba, bb = np.full(n_rbps, np.nan), np.full(n_rbps, np.nan)
    both = np.zeros(n_rbps, dtype=bool)
    for idx_r, rid in enumerate(uniq_rbps):
        mr = rbp_ids == rid
        rn[idx_r] = float(mr.sum())
        ha[idx_r] = float(ca[mr].sum())
        hb[idx_r] = float(cb[mr].sum())
        ms_r, ml_r = mr & m_s, mr & m_l
        if ms_r.sum() > 0 and ml_r.sum() > 0:
            both[idx_r] = True
            ba[idx_r] = 0.5 * (ca[ms_r].mean() + ca[ml_r].mean())
            bb[idx_r] = 0.5 * (cb[ms_r].mean() + cb[ml_r].mean())

    diff_pooled_obs = float(ha.sum() / rn.sum() - hb.sum() / rn.sum())
    diff_mbal_obs = float(np.nanmean(ba) - np.nanmean(bb)) if both.any() else None

    rng = np.random.default_rng(seed)
    dp = np.empty(n_boot)
    dm = np.full(n_boot, np.nan)
    for b in range(n_boot):
        d = rng.integers(0, n_rbps, size=n_rbps)
        tot = max(rn[d].sum(), 1.0)
        dp[b] = (ha[d].sum() - hb[d].sum()) / tot
        if both[d].any():
            dm[b] = (ba[d][both[d]] - bb[d][both[d]]).mean()

    def _summ(obs: float | None, arr: np.ndarray) -> dict[str, Any]:
        fin = arr[np.isfinite(arr)]
        if obs is None or len(fin) < 10:
            return {"delta": None, "ci95": None, "p_greater_zero": None}
        # One-sided bootstrap p-value for H1: delta > 0
        p_gt = float((fin <= 0.0).mean())
        return {
            "delta": round(obs, 4),
            "ci95": [round(float(np.percentile(fin, 2.5)), 4), round(float(np.percentile(fin, 97.5)), 4)],
            "p_greater_zero": round(p_gt, 4),
        }

    return {
        "pooled_acc_diff": _summ(diff_pooled_obs, dp),
        "rbp_macro_bal_acc_diff": _summ(diff_mbal_obs, dm),
    }


def run_part1_family_holdout_cv(
    kd_npz: dict[str, np.ndarray],
    meta3: dict[str, Any],
    packed: dict[str, np.ndarray],
    global_to_local: dict[int, int],
    p2_base: dict[str, np.ndarray],
    unified_model: ImmunoASOUnified,
    unified_base_all: dict[str, torch.Tensor],
    cov_stats: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run strict Leave-One-Family-Out CV across the 10 seen RBP families."""
    print("\n=== [Part 1] Seen-RBP Protein-Family Holdout CV ===", flush=True)
    rbp126 = list(meta3["rbp_126_names"])
    heldout20 = set(meta3["heldout_20_unseen_rbps"])

    # Gather all seen eCLIP affected rows in chr1-17 (split==0) and chr18-19 (split==1)
    ev_parts = []
    for ds_id, tag in enumerate(("trend", "labrat")):
        sp = kd_npz[f"{tag}_split"]
        is_h = kd_npz[f"{tag}_is_heldout_rbp"]
        ec = kd_npz[f"{tag}_eclip_idx"]
        li = kd_npz[f"{tag}_locus_idx"]
        cl = kd_npz[f"{tag}_cell_id"]
        ia = kd_npz[f"{tag}_is_affected"]
        dr = kd_npz[f"{tag}_direction"]
        sl = kd_npz[f"{tag}_signed_lengthening"]

        m = ((sp == 0) | (sp == 1)) & (~is_h) & (ec >= 0) & (ia == 1) & (dr != 0)
        idx = np.flatnonzero(m)
        loc_local = np.array([global_to_local[int(x)] for x in li[idx]], dtype=np.int32)
        ev_parts.append(
            pd.DataFrame(
                {
                    "dataset": tag,
                    "ds_id": ds_id,
                    "split": sp[idx].astype(np.int32),
                    "eclip_idx": ec[idx].astype(np.int32),
                    "rbp": [rbp126[int(r)] for r in ec[idx]],
                    "cell_id": cl[idx].astype(np.int32),
                    "global_locus": li[idx].astype(np.int32),
                    "local_locus": loc_local,
                    "direction": dr[idx].astype(np.int32),
                    "signed_len": sl[idx].astype(np.float32),
                }
            )
        )
    df_ev = pd.concat(ev_parts, ignore_index=True)

    # Zero-leakage assertions
    seen_rbps = sorted(df_ev["rbp"].unique().tolist())
    assert len(set(seen_rbps) & heldout20) == 0, "LEAKAGE: unseen RBP in Part 1!"
    assert set(seen_rbps) == set(SEEN_RBP_ANNOTATIONS.keys()), (
        f"RBP set mismatch: extra={set(seen_rbps)-set(SEEN_RBP_ANNOTATIONS)}, "
        f"missing={set(SEEN_RBP_ANNOTATIONS)-set(seen_rbps)}"
    )
    assert set(df_ev["split"].unique()).issubset({0, 1}), "LEAKAGE: chr20-22 in Part 1!"

    # Build RBP-level descriptor matrices (aligned to sorted `seen_rbps`, 90 RBPs)
    seen_eclip_indices = np.array([rbp126.index(r) for r in seen_rbps], dtype=np.int32)
    rbp_to_pos = {r: i for i, r in enumerate(seen_rbps)}
    families = np.array([SEEN_RBP_ANNOTATIONS[r][0] for r in seen_rbps])
    uniq_families = sorted(np.unique(families).tolist())

    # 1) Biochemical domain multi-hot matrix (90, 10)
    X_domain = np.zeros((len(seen_rbps), len(DOMAIN_FEATURE_NAMES)), dtype=np.float64)
    for i, r in enumerate(seen_rbps):
        tags = SEEN_RBP_ANNOTATIONS[r][1]
        for t in tags:
            X_domain[i, DOMAIN_FEATURE_NAMES.index(t)] = 1.0

    # 2) Positional eCLIP binding profile descriptor strictly from chr1-17 loci (zero KD labels!)
    prof_126, prof_names = build_chr1_17_eclip_profile_descriptors(
        packed, p2_base["f_cis_p1"], cov_stats["cov_w_phi"]
    )
    X_profile = prof_126[seen_eclip_indices]
    X_combined = np.concatenate([X_domain, X_profile], axis=1)

    # Attach KD-free binding covariance Cov_{p_ctrl}(w_k, Phi_raw) to every event
    loc_arr = df_ev["local_locus"].values
    ec_arr = df_ev["eclip_idx"].values
    cov_ev = cov_stats["cov_w_phi"][loc_arr, ec_arr].astype(np.float64)
    df_ev["cov_w_phi"] = cov_ev
    df_ev["family"] = df_ev["rbp"].map(lambda r: SEEN_RBP_ANNOTATIONS[r][0])

    # Precompute Method 7 (frozen unified & Phase 2 observational comparators) on all events
    u_std_nores = predict_unified_rows(
        unified_model, unified_base_all, packed, loc_arr, ec_arr, df_ev["cell_id"].values,
        use_res=False, mode="standard",
    )["delta_wui"]
    u_zero_cell = predict_unified_rows(
        unified_model, unified_base_all, packed, loc_arr, ec_arr, df_ev["cell_id"].values,
        use_res=False, mode="zero_delta_kd_cell",
    )["delta_wui"]
    u_gamma_only = predict_unified_rows(
        unified_model, unified_base_all, packed, loc_arr, ec_arr, df_ev["cell_id"].values,
        use_res=False, mode="gamma_rbp_only",
    )["delta_wui"]

    # Pure Phase 2 zero-KD baseline: exact softmax shift using Phase 2 (no KD!) rbp_base_alpha * phi_p2
    p2_dwui = np.zeros(len(df_ev), dtype=np.float32)
    p2_alpha = p2_base["p2_rbp_base_alpha"]
    s_base_p2 = p2_base["s_base_p2"]
    phi_p2 = p2_base["phi_p2"]
    vm_all = packed["valid_mask"]
    ww_all = packed["wui_w"]
    for idx_i in range(len(df_ev)):
        li = int(loc_arr[idx_i])
        ri = int(ec_arr[idx_i])
        km = vm_all[li]
        sc = s_base_p2[li, km].astype(np.float64)
        ds = (-float(p2_alpha[ri])) * phi_p2[li, km, ri].astype(np.float64)
        sk = sc + ds
        ec_p = np.exp(sc - sc.max()); pc = ec_p / ec_p.sum()
        ek_p = np.exp(sk - sk.max()); pk = ek_p / ek_p.sum()
        ww_k = ww_all[li, km].astype(np.float64)
        p2_dwui[idx_i] = float(np.dot(pk - pc, ww_k))

    # Empirical per-RBP targets on chr1-17 strictly (for training folds only!)
    # Global RMS of cov_w_phi on chr1-17 seen events for consistent dimensionless scaling
    m_sp0 = df_ev["split"].values == 0
    m_sp1 = df_ev["split"].values == 1
    y_all = df_ev["direction"].values.astype(np.float64)

    # Compute per-RBP chr1-17 summary stats (for target alpha_r in training folds & oracle ceiling)
    n_seen = len(seen_rbps)
    alpha_tr_emp = np.zeros(n_seen, dtype=np.float64)
    global_dir_tr_emp = np.zeros(n_seen, dtype=np.float64)
    n_tr_per_rbp = np.zeros(n_seen, dtype=np.int32)
    n_va_per_rbp = np.zeros(n_seen, dtype=np.int32)

    cov_rms_chr1_17 = float(np.sqrt(np.mean(cov_ev[m_sp0] ** 2))) + 1e-8
    emp_shrink = 5.0
    for i, r in enumerate(seen_rbps):
        mr0 = m_sp0 & (df_ev["rbp"].values == r)
        mr1 = m_sp1 & (df_ev["rbp"].values == r)
        n_tr_per_rbp[i] = int(mr0.sum())
        n_va_per_rbp[i] = int(mr1.sum())
        if mr0.sum() > 0:
            c_norm = cov_ev[mr0] / cov_rms_chr1_17
            y_r = y_all[mr0]
            # Ridge-shrunk slope of y_r on (-c_norm): alpha > 0 means RBP activates bound PAS
            alpha_tr_emp[i] = float(np.sum((-c_norm) * y_r) / (np.sum(c_norm ** 2) + emp_shrink))
            # Empirical-Bayes shrunk global direction propensity (for diagnostic comparison)
            global_dir_tr_emp[i] = float(np.sum(y_r) / (len(y_r) + emp_shrink))

    # Leave-One-Family-Out CV predictions across all events (held-out family predictions filled fold-by-fold)
    N_ev = len(df_ev)
    preds: dict[str, np.ndarray] = {
        "majority_direction_baseline": np.zeros(N_ev, dtype=np.float64),
        "binding_cov_only_fixed_sign": np.zeros(N_ev, dtype=np.float64),
        "domain_ridge": np.zeros(N_ev, dtype=np.float64),
        "profile_ridge": np.zeros(N_ev, dtype=np.float64),
        "domain_plus_profile_ridge": np.zeros(N_ev, dtype=np.float64),
        "domain_plus_profile_global_sign_ridge": np.zeros(N_ev, dtype=np.float64),
        "frozen_unified_shared_only": u_std_nores.astype(np.float64),
        "frozen_unified_shared_only_zero_delta_kd_cell": u_zero_cell.astype(np.float64),
        "frozen_unified_gamma_rbp_only": u_gamma_only.astype(np.float64),
        "frozen_phase2_zero_kd_rbp_base_alpha": p2_dwui.astype(np.float64),
        # Seen-RBP chr1-17 -> chr18-19 oracle ceiling (upper bound on any descriptor predicting alpha_r!)
        "oracle_chr1_17_per_rbp_sign_on_binding_cov": np.zeros(N_ev, dtype=np.float64),
        "oracle_chr1_17_per_rbp_majority_sign": np.zeros(N_ev, dtype=np.float64),
    }
    n_shuf_seeds = 20
    shuf_preds = np.zeros((n_shuf_seeds, N_ev), dtype=np.float64)

    # Fill oracle ceilings (strictly fit on chr1-17, evaluated meaningfully on chr18-19)
    for idx_i, r in enumerate(df_ev["rbp"].values):
        rp = rbp_to_pos[r]
        a_r = alpha_tr_emp[rp]
        g_r = global_dir_tr_emp[rp]
        preds["oracle_chr1_17_per_rbp_sign_on_binding_cov"][idx_i] = (-a_r) * cov_ev[idx_i]
        preds["oracle_chr1_17_per_rbp_majority_sign"][idx_i] = g_r

    fold_audit: dict[str, Any] = {}
    pred_alpha_lfo = {
        "domain_ridge": np.zeros(n_seen, dtype=np.float64),
        "profile_ridge": np.zeros(n_seen, dtype=np.float64),
        "domain_plus_profile_ridge": np.zeros(n_seen, dtype=np.float64),
    }

    for fam in uniq_families:
        m_rbp_ho = families == fam
        m_rbp_tr = (~m_rbp_ho) & (n_tr_per_rbp > 0)
        m_ev_ho = df_ev["family"].values == fam
        # Training events: STRICTLY chr1-17 (split == 0) of non-heldout families!
        m_ev_tr = m_sp0 & (~m_ev_ho)

        # 1. Majority direction baseline (pooled training-fold majority sign)
        maj_sign = 1.0 if float(y_all[m_ev_tr].mean()) >= 0.0 else -1.0
        preds["majority_direction_baseline"][m_ev_ho] = maj_sign

        # 2. Binding covariance only with single global sign learned strictly on training families (chr1-17)
        acc_pos_alpha = float((np.sign(-cov_ev[m_ev_tr]) == y_all[m_ev_tr]).mean())
        acc_neg_alpha = float((np.sign(+cov_ev[m_ev_tr]) == y_all[m_ev_tr]).mean())
        global_alpha_sign = 1.0 if acc_pos_alpha >= acc_neg_alpha else -1.0
        preds["binding_cov_only_fixed_sign"][m_ev_ho] = (-global_alpha_sign) * cov_ev[m_ev_ho]

        # Recompute training-fold cov_rms strictly inside training families (zero leakage!)
        c_rms_fold = float(np.sqrt(np.mean(cov_ev[m_ev_tr] ** 2))) + 1e-8
        y_alpha_fold = np.zeros(n_seen, dtype=np.float64)
        y_gdir_fold = np.zeros(n_seen, dtype=np.float64)
        for i_r in np.flatnonzero(m_rbp_tr):
            r_name = seen_rbps[i_r]
            mr = m_ev_tr & (df_ev["rbp"].values == r_name)
            cn = cov_ev[mr] / c_rms_fold
            yr = y_all[mr]
            y_alpha_fold[i_r] = float(np.sum((-cn) * yr) / (np.sum(cn ** 2) + emp_shrink))
            y_gdir_fold[i_r] = float(np.sum(yr) / (len(yr) + emp_shrink))

        # 3-5. Inner-LFO-CV-tuned Ridge models on RBP descriptors -> predicted alpha_r
        lam_dom = select_ridge_lambda_inner_lfo(X_domain[m_rbp_tr], y_alpha_fold[m_rbp_tr], families[m_rbp_tr])
        lam_prof = select_ridge_lambda_inner_lfo(X_profile[m_rbp_tr], y_alpha_fold[m_rbp_tr], families[m_rbp_tr])
        lam_comb = select_ridge_lambda_inner_lfo(X_combined[m_rbp_tr], y_alpha_fold[m_rbp_tr], families[m_rbp_tr])
        lam_gdir = select_ridge_lambda_inner_lfo(X_combined[m_rbp_tr], y_gdir_fold[m_rbp_tr], families[m_rbp_tr])

        a_dom = predict_ridge(X_domain[m_rbp_tr], y_alpha_fold[m_rbp_tr], X_domain[m_rbp_ho], lam_dom)
        a_prof = predict_ridge(X_profile[m_rbp_tr], y_alpha_fold[m_rbp_tr], X_profile[m_rbp_ho], lam_prof)
        a_comb = predict_ridge(X_combined[m_rbp_tr], y_alpha_fold[m_rbp_tr], X_combined[m_rbp_ho], lam_comb)
        g_comb = predict_ridge(X_combined[m_rbp_tr], y_gdir_fold[m_rbp_tr], X_combined[m_rbp_ho], lam_gdir)

        ho_indices = np.flatnonzero(m_rbp_ho)
        ho_map = {seen_rbps[i_r]: k for k, i_r in enumerate(ho_indices)}
        pred_alpha_lfo["domain_ridge"][m_rbp_ho] = a_dom
        pred_alpha_lfo["profile_ridge"][m_rbp_ho] = a_prof
        pred_alpha_lfo["domain_plus_profile_ridge"][m_rbp_ho] = a_comb

        ev_ho_idx = np.flatnonzero(m_ev_ho)
        ev_ho_k = np.array([ho_map[r] for r in df_ev["rbp"].values[ev_ho_idx]], dtype=np.int32)
        preds["domain_ridge"][ev_ho_idx] = (-a_dom[ev_ho_k]) * cov_ev[ev_ho_idx]
        preds["profile_ridge"][ev_ho_idx] = (-a_prof[ev_ho_k]) * cov_ev[ev_ho_idx]
        preds["domain_plus_profile_ridge"][ev_ho_idx] = (-a_comb[ev_ho_k]) * cov_ev[ev_ho_idx]
        preds["domain_plus_profile_global_sign_ridge"][ev_ho_idx] = g_comb[ev_ho_k]

        # 6. Shuffled descriptor null (20 seeds; permute training-family descriptors!)
        for s_i in range(n_shuf_seeds):
            rng_s = np.random.default_rng(10000 + s_i * 97 + uniq_families.index(fam))
            perm_tr = rng_s.permutation(int(m_rbp_tr.sum()))
            X_shuf_tr = X_combined[m_rbp_tr][perm_tr]
            a_sh = predict_ridge(X_shuf_tr, y_alpha_fold[m_rbp_tr], X_combined[m_rbp_ho], lam_comb)
            shuf_preds[s_i, ev_ho_idx] = (-a_sh[ev_ho_k]) * cov_ev[ev_ho_idx]

        fold_audit[fam] = {
            "n_rbps_heldout": int(m_rbp_ho.sum()),
            "rbps_heldout": [seen_rbps[i_r] for i_r in ho_indices],
            "n_events_chr1_17": int((m_ev_ho & m_sp0).sum()),
            "n_events_chr18_19": int((m_ev_ho & m_sp1).sum()),
            "train_majority_sign": int(maj_sign),
            "train_global_alpha_sign": int(global_alpha_sign),
            "inner_cv_lam_domain": lam_dom,
            "inner_cv_lam_profile": lam_prof,
            "inner_cv_lam_combined": lam_comb,
        }

    # Summarize all methods across splits & dataset slices
    def _eval_slice(row_mask: np.ndarray, include_rho: bool) -> dict[str, Any]:
        idx = np.flatnonzero(row_mask)
        yd = y_all[idx]
        rids = ec_arr[idx]
        sl_v = df_ev["signed_len"].values[idx] if include_rho else None

        res: dict[str, Any] = {}
        for mname, pvec in preds.items():
            res[mname] = compute_direction_metrics_with_cluster_ci(yd, pvec[idx], rids, sl_v)

        # Shuffled descriptor null: compute metrics per seed and summarize across 20 seeds
        sh_pooled, sh_mbal, sh_macc = [], [], []
        for s_i in range(n_shuf_seeds):
            ms = compute_direction_metrics_with_cluster_ci(
                yd, shuf_preds[s_i, idx], rids, sl_v, n_boot=200, seed=20261205 + s_i
            )
            sh_pooled.append(ms["pooled_acc"])
            if ms["rbp_macro_bal_acc"] is not None:
                sh_mbal.append(ms["rbp_macro_bal_acc"])
            sh_macc.append(ms["rbp_macro_acc"])
        res["shuffled_descriptor_null_20seeds"] = {
            "n_seeds": n_shuf_seeds,
            "n_events": int(len(idx)),
            "n_rbps": int(len(np.unique(rids))),
            "pooled_acc_mean": round(float(np.mean(sh_pooled)), 4),
            "pooled_acc_sd": round(float(np.std(sh_pooled, ddof=1)), 4),
            "pooled_acc_min_max": [round(float(np.min(sh_pooled)), 4), round(float(np.max(sh_pooled)), 4)],
            "rbp_macro_acc_mean": round(float(np.mean(sh_macc)), 4),
            "rbp_macro_bal_acc_mean": round(float(np.mean(sh_mbal)), 4) if sh_mbal else None,
            "rbp_macro_bal_acc_sd": round(float(np.std(sh_mbal, ddof=1)), 4) if len(sh_mbal) > 1 else None,
            "rbp_macro_bal_acc_min_max": [round(float(np.min(sh_mbal)), 4), round(float(np.max(sh_mbal)), 4)] if sh_mbal else None,
        }

        # Paired RBP-clustered bootstrap comparisons against baselines
        comps = {}
        for cand in ("domain_ridge", "profile_ridge", "domain_plus_profile_ridge", "domain_plus_profile_global_sign_ridge"):
            for base_m in ("majority_direction_baseline", "binding_cov_only_fixed_sign"):
                comps[f"{cand}_minus_{base_m}"] = paired_cluster_bootstrap_diff(
                    yd, preds[cand][idx], preds[base_m][idx], rids
                )
        res["paired_cluster_bootstrap_comparisons"] = comps
        return res

    slices_eval = {
        "chr18_19_combined": _eval_slice(m_sp1, include_rho=False),
        "chr18_19_labrat_only": _eval_slice(m_sp1 & (df_ev["dataset"].values == "labrat"), include_rho=True),
        "chr18_19_trend_only": _eval_slice(m_sp1 & (df_ev["dataset"].values == "trend"), include_rho=True),
        "chr1_17_heldout_family_combined": _eval_slice(m_sp0, include_rho=False),
        "chr1_17_heldout_family_labrat_only": _eval_slice(m_sp0 & (df_ev["dataset"].values == "labrat"), include_rho=True),
        "chr1_17_heldout_family_trend_only": _eval_slice(m_sp0 & (df_ev["dataset"].values == "trend"), include_rho=True),
    }

    # Per-family breakdown on chr18-19 and chr1-17
    per_family_breakdown = {}
    key_methods = [
        "majority_direction_baseline",
        "binding_cov_only_fixed_sign",
        "domain_ridge",
        "profile_ridge",
        "domain_plus_profile_ridge",
        "frozen_unified_shared_only",
        "frozen_unified_gamma_rbp_only",
        "oracle_chr1_17_per_rbp_sign_on_binding_cov",
    ]
    for fam in uniq_families:
        m_f = df_ev["family"].values == fam
        per_family_breakdown[fam] = {
            "chr18_19": {},
            "chr1_17": {},
        }
        for sp_key, m_sp in [("chr18_19", m_sp1), ("chr1_17", m_sp0)]:
            idx_f = np.flatnonzero(m_f & m_sp)
            if len(idx_f) == 0:
                continue
            yd_f = y_all[idx_f]
            rids_f = ec_arr[idx_f]
            for km in key_methods:
                mf = compute_direction_metrics_with_cluster_ci(yd_f, preds[km][idx_f], rids_f, n_boot=300)
                per_family_breakdown[fam][sp_key][km] = {
                    "n_events": mf["n_events"],
                    "pooled_acc": mf["pooled_acc"],
                    "rbp_macro_bal_acc": mf["rbp_macro_bal_acc"],
                }

    # RBP-level alpha_r correlation diagnostic (does Ridge actually predict per-RBP alpha_r out-of-family?)
    alpha_corr_diag = {}
    for mname, pa in pred_alpha_lfo.items():
        alpha_corr_diag[mname] = {
            "pearson_r_vs_chr1_17_emp_alpha": round(safe_pearson(alpha_tr_emp, pa), 4),
            "spearman_rho_vs_chr1_17_emp_alpha": round(safe_spearman(alpha_tr_emp, pa), 4),
            "sign_agreement_with_chr1_17_emp_alpha": round(float((np.sign(pa) == np.sign(alpha_tr_emp)).mean()), 4),
        }

    # Full 90-RBP family + biochemical domain + chr1-17 positional profile table
    rbp_table = []
    for i, r in enumerate(seen_rbps):
        fam, tags, pfam_desc = SEEN_RBP_ANNOTATIONS[r]
        mr01 = df_ev["rbp"].values == r
        n_s = int((y_all[mr01] == -1).sum())
        n_l = int((y_all[mr01] == 1).sum())
        rbp_table.append(
            {
                "rbp": r,
                "eclip_idx": int(seen_eclip_indices[i]),
                "family": fam,
                "pfam_summary": pfam_desc,
                "domain_tags": tags,
                "domain_multihot": [int(v) for v in X_domain[i]],
                "chr1_17_eclip_profile": {
                    prof_names[k]: round(float(X_profile[i, k]), 5) for k in range(len(prof_names))
                },
                "n_aff_chr1_17": int(n_tr_per_rbp[i]),
                "n_aff_chr18_19": int(n_va_per_rbp[i]),
                "pct_shortening_chr1_19": round(100.0 * n_s / max(n_s + n_l, 1), 2),
                "emp_alpha_chr1_17": round(float(alpha_tr_emp[i]), 5),
                "lfo_pred_alpha_combined": round(float(pred_alpha_lfo["domain_plus_profile_ridge"][i]), 5),
                "unified_rbp_base_alpha": round(float(unified_model.rbp_base_alpha[seen_eclip_indices[i]].item()), 5),
                "unified_gamma_rbp": round(float(unified_model.gamma_rbp[seen_eclip_indices[i]].item()), 5),
                "phase2_zero_kd_rbp_base_alpha": round(float(p2_alpha[seen_eclip_indices[i]]), 5),
            }
        )

    return {
        "n_seen_rbps": len(seen_rbps),
        "n_families": len(uniq_families),
        "domain_feature_names": DOMAIN_FEATURE_NAMES,
        "eclip_profile_feature_names": prof_names,
        "eclip_profile_chr1_17_loci_count": int((packed["locus_split"] == 0).sum()),
        "eclip_profile_uses_zero_kd_labels": True,
        "p_ctrl_source": "Phase 2 CausalAPAv2Endogenous baseline (a_rbp=None; 0 KD supervision on any RBP)",
        "phi_source": "Frozen RBPFoundationEncoder1024 0.5*(rbp_loc + rbp_wid) (0 KD supervision)",
        "frozen_unified_leakage_note": (
            "In ImmunoASOUnified.predict_eclip_kd(use_res=False), gamma_rbp received strictly ZERO KD gradient "
            "(only observational endogenous/GTEx/immune gradient), HOWEVER predict_eclip_kd computes "
            "w_eff_r = rbp_base_alpha[r] + delta_kd_cell[c, r], both of which DID receive seen-RBP KD gradients "
            "on chr1-17 during unified training (while strictly 0.0 on the 20 unseen RBPs). Therefore we report "
            "all four variants explicitly: standard use_res=False, zero_delta_kd_cell, pure zero-KD gamma_rbp_only, "
            "and pure zero-KD Phase 2 rbp_base_alpha."
        ),
        "family_folds": fold_audit,
        "lfo_alpha_prediction_diagnostics": alpha_corr_diag,
        "evaluations": slices_eval,
        "per_family_breakdown": per_family_breakdown,
        "seen_rbp_family_and_feature_table": rbp_table,
    }


# ------------------------------------------------------------------------------
# Part 2: Raw & Parquet Negative-Label Audit + Strict No-Fallback Caliper Benchmark
# ------------------------------------------------------------------------------
def audit_raw_upstream_files(root: Path) -> dict[str, Any]:
    """Read-only audit of raw MOESM5/6/7_ESM.xlsx and trendseq.RData."""
    print("\n=== [Part 2A] Auditing Raw Upstream LABRAT Excel & TREND-DB RData Files ===", flush=True)
    raw_dir = root / "data/causal_v2/raw"
    out: dict[str, Any] = {}

    for fn, cell in [
        ("LABRAT_12864_2021_7781_MOESM5_ESM.xlsx", "HepG2"),
        ("LABRAT_12864_2021_7781_MOESM6_ESM.xlsx", "K562"),
    ]:
        p = raw_dir / fn
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        sheets = list(wb.sheetnames)
        wb.close()
        df_x = pd.read_excel(p, na_values=["NA", "      NA", "       NA", "        NA", "         NA"])
        cols = list(df_x.columns)
        has_pval = any("pval" in str(c).lower() or "p_val" in str(c).lower() for c in cols)
        has_fdr = any("fdr" in str(c).lower() or "padj" in str(c).lower() for c in cols)
        has_psi = any("ctrl" in str(c).lower() or "base" in str(c).lower() or "count" in str(c).lower() for c in cols)
        num = df_x.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").values
        fin = np.isfinite(num)
        av = np.abs(num[fin])
        n_total = int(num.size)
        n_na = int((~fin).sum())
        n_zero = int((av == 0.0).sum())
        n_weak = int(((av > 0.0) & (av < 0.05)).sum())
        n_mod = int(((av >= 0.05) & (av < 0.10)).sum())
        n_strong = int((av >= 0.10).sum())
        out[f"LABRAT_{cell}_{fn}"] = {
            "sheet_names": sheets,
            "n_genes": int(len(df_x)),
            "n_rbp_columns": int(len(cols) - 1),
            "sample_columns": [str(c) for c in cols[:6]],
            "has_pval_column": has_pval,
            "has_fdr_column": has_fdr,
            "has_baseline_psi_or_counts": has_psi,
            "total_cells": n_total,
            "na_unreported": n_na,
            "na_fraction": round(n_na / max(n_total, 1), 4),
            "exact_zero_reported": n_zero,
            "measured_finite_weak_lt005": n_weak,
            "sig_moderate_005_to_010": n_mod,
            "sig_strong_ge010": n_strong,
            "finite_abs_dpsi_quantiles": {
                "min": float(np.min(av)),
                "q05": round(float(np.quantile(av, 0.05)), 6),
                "q25": round(float(np.quantile(av, 0.25)), 6),
                "median": round(float(np.quantile(av, 0.50)), 6),
                "q75": round(float(np.quantile(av, 0.75)), 6),
                "q95": round(float(np.quantile(av, 0.95)), 6),
            },
            "audit_conclusion": (
                "Upstream sheet reports ONLY FDR-significant dpsi values (sheet name '*.sig.dpsi'); "
                "non-significant nulls and unexpressed/low-coverage genes are BOTH already 'NA' in the "
                "raw supplementary Excel file with zero p-value/FDR/baseline-psi/count columns. "
                "However, finite FDR-significant weak events (0 < |dpsi| < 0.05) ARE present."
            ),
        }

    # Inspect MOESM7
    p7 = raw_dir / "LABRAT_12864_2021_7781_MOESM7_ESM.xlsx"
    wb7 = openpyxl.load_workbook(p7, read_only=True, data_only=True)
    sh7 = list(wb7.sheetnames)
    ws7 = wb7[sh7[0]]
    preview7 = []
    for i, r in enumerate(ws7.iter_rows(values_only=True)):
        if i < 6:
            preview7.append([str(x)[:120] if x is not None else None for x in r[:5]])
        else:
            break
    n_rows7 = int(ws7.max_row)
    n_cols7 = int(ws7.max_column)
    wb7.close()
    out["LABRAT_MOESM7_ESM.xlsx"] = {
        "sheet_names": sh7,
        "max_row": n_rows7,
        "max_col": n_cols7,
        "top_rows_preview": preview7,
        "contains_per_rbp_kd_dpsi_or_fdr": False,
        "audit_conclusion": (
            "MOESM7 (TableS2) contains only gene-level Spearman correlations between expression and APA "
            "(TCGA_cor, ENCODE_cor), not per-RBP knockdown dpsi, p-values, FDR, or read counts."
        ),
    }

    # Inspect raw trendseq.RData
    res = pyreadr.read_r(str(raw_dir / "trendseq.RData"))
    kd_mat = res["KDmat"].apply(pd.to_numeric, errors="coerce").values
    kd_mat0 = res["KDmat0"].apply(pd.to_numeric, errors="coerce").values
    pp_mat = res["pValPmat"].apply(pd.to_numeric, errors="coerce").values
    pd_mat = res["pValDmat"].apply(pd.to_numeric, errors="coerce").values
    nz = (kd_mat0 != 0) & np.isfinite(kd_mat0)
    sig = ((pp_mat < 0.05) | (pd_mat < 0.05)) & nz
    out["TRENDDB_trendseq.RData"] = {
        "n_genes": int(kd_mat.shape[0]),
        "n_knockdowns": int(kd_mat.shape[1]),
        "total_cells": int(kd_mat.size),
        "KDmat_na_count": int(np.isnan(kd_mat).sum()),
        "KDmat_exact_zero_count": int((kd_mat == 0).sum()),
        "KDmat_nonzero_finite_count": int(((kd_mat != 0) & np.isfinite(kd_mat)).sum()),
        "KDmat0_exact_zero_count": int((kd_mat0 == 0).sum()),
        "pValPmat_na_count": int(np.isnan(pp_mat).sum()),
        "pValDmat_na_count": int(np.isnan(pd_mat).sum()),
        "nonzero_and_sig_count": int(sig.sum()),
        "nonzero_and_nonsig_count": int((nz & (~sig)).sum()),
        "zero_and_finite_pval_count": int(((kd_mat0 == 0) & (np.isfinite(pp_mat) | np.isfinite(pd_mat))).sum()),
        "audit_conclusion": (
            "In upstream trendseq.RData, KDmat stores NA for all 453,694 non-significant/untested cells "
            "(KDmat0 simply replaces NA with 0.0), and pValPmat/pValDmat are NA for 453,693/453,694 of those "
            "cells. Zero non-significant finite SI measurements exist in TREND-DB."
        ),
    }
    return out


def audit_processed_parquets(root: Path, meta3: dict[str, Any]) -> dict[str, Any]:
    """Read-only exact bucket breakdown across LABRAT and TREND-DB parquets by split x RBP group."""
    p3_dir = root / "data/causal_v2/pillar3_rbp_kd"
    heldout20 = set(meta3["heldout_20_unseen_rbps"])
    rbp126_set = set(meta3["rbp_126_names"])

    def _rbp_group(r: str) -> str:
        if r in heldout20:
            return "unseen_20_eclip"
        if r in rbp126_set:
            return "seen_eclip"
        return "core_cpa_non_eclip"

    def _bucket_labrat(sub: pd.DataFrame) -> dict[str, int]:
        rd = sub["raw_dpsi"].values.astype(np.float64)
        fin = np.isfinite(rd)
        av = np.abs(np.where(fin, rd, np.nan))
        return {
            "total_rows": int(len(sub)),
            "sig_strong_ge_010": int((fin & (av >= 0.10)).sum()),
            "sig_moderate_005_to_010": int((fin & (av >= 0.05) & (av < 0.10)).sum()),
            "measured_finite_weak_0_to_005": int((fin & (av > 0.0) & (av < 0.05)).sum()),
            "exact_zero_reported": int((fin & (av == 0.0)).sum()),
            "na_unreported": int((~fin).sum()),
            "label_is_affected_1": int((sub["is_affected"] == 1).sum()),
            "label_is_affected_0": int((sub["is_affected"] == 0).sum()),
        }

    def _bucket_trend(sub: pd.DataFrame) -> dict[str, int]:
        si = sub["raw_si"].values.astype(np.float64)
        ps = sub["p_short"].values.astype(np.float64)
        pl = sub["p_long"].values.astype(np.float64)
        ia = sub["is_affected"].values == 1
        av = np.abs(np.where(np.isfinite(si), si, np.nan))
        has_p = np.isfinite(ps) | np.isfinite(pl)
        return {
            "total_rows": int(len(sub)),
            "sig_strong_abs_si_ge_1": int((ia & (av >= 1.0)).sum()),
            "sig_moderate_abs_si_05_to_1": int((ia & (av >= 0.5) & (av < 1.0)).sum()),
            "sig_weak_abs_si_lt_05": int((ia & (av > 0.0) & (av < 0.5)).sum()),
            "nonsig_measured_finite_nonzero": int(((~ia) & np.isfinite(si) & (si != 0.0)).sum()),
            "exact_zero_with_finite_pval": int(((~ia) & (si == 0.0) & has_p).sum()),
            "na_imputed_zero_missing_pval": int(((~ia) & ((si == 0.0) | (~np.isfinite(si))) & (~has_p)).sum()),
            "label_is_affected_1": int(ia.sum()),
            "label_is_affected_0": int((~ia).sum()),
        }

    out: dict[str, Any] = {}
    for key, fn, kind in [
        ("labrat_encode_kd_canonical", "labrat_encode_kd_canonical.parquet", "labrat"),
        ("labrat_tandem_cleaned_dpsi05_v2", "labrat_tandem_cleaned_dpsi05_v2.parquet", "labrat"),
        ("trenddb_kd_canonical_v2", "trenddb_kd_canonical_v2.parquet", "trend"),
        ("trenddb_core_cpa_complete", "trenddb_core_cpa_complete.parquet", "trend"),
    ]:
        df = pd.read_parquet(p3_dir / fn)
        df["_rbp_grp"] = df["rbp"].map(_rbp_group)
        fn_b = _bucket_labrat if kind == "labrat" else _bucket_trend
        tbl: dict[str, Any] = {"overall": fn_b(df), "by_rbp_group_and_split": {}}
        for rg in sorted(df["_rbp_grp"].unique()):
            tbl["by_rbp_group_and_split"][rg] = {}
            for sp_name in ("train", "val", "test"):
                sub = df[(df["_rbp_grp"] == rg) & (df["split"] == sp_name)]
                if len(sub) > 0:
                    tbl["by_rbp_group_and_split"][rg][sp_name] = fn_b(sub)
        out[key] = tbl

        # Confounder distribution across buckets strictly on seen_eclip chr1-17 + chr18-19!
        if key == "labrat_tandem_cleaned_dpsi05_v2":
            sub_s = df[(df["_rbp_grp"] == "seen_eclip") & (df["split"].isin(["train", "val"]))].copy()
            rd = sub_s["raw_dpsi"].values.astype(np.float64)
            fin = np.isfinite(rd)
            av = np.abs(np.where(fin, rd, np.nan))
            b_masks = {
                "na_unreported": ~fin,
                "measured_finite_weak_0_to_005": fin & (av > 0.0) & (av < 0.05),
                "sig_moderate_005_to_010": fin & (av >= 0.05) & (av < 0.10),
                "sig_strong_ge_010": fin & (av >= 0.10),
            }
            cov_shift = {}
            for bname, bm in b_masks.items():
                sb = sub_s.loc[bm]
                cov_shift[bname] = {
                    "n_rows": int(len(sb)),
                    "log1p_tpm_median": round(float(sb["log1p_tpm"].median()), 4),
                    "log1p_tpm_mean": round(float(sb["log1p_tpm"].mean()), 4),
                    "log1p_utr_span_median": round(float(sb["log1p_utr_span"].median()), 4),
                    "n_pas_median": round(float(sb["n_pas"].median()), 4),
                    "n_pas_mean": round(float(sb["n_pas"].mean()), 4),
                }
            # Explicit Mann-Whitney test comparing NA negatives vs measured weak negatives on log1p_tpm
            va_tpm = sub_s.loc[b_masks["measured_finite_weak_0_to_005"], "log1p_tpm"].dropna().values
            vb_tpm = sub_s.loc[b_masks["na_unreported"], "log1p_tpm"].dropna().values
            cov_shift["weak_vs_na_log1p_tpm_smd"] = round(compute_smd(va_tpm, vb_tpm), 4)
            cov_shift["weak_vs_na_log1p_tpm_mwu_p"] = float(mannwhitneyu(va_tpm, vb_tpm, alternative="two-sided").pvalue)
            out["labrat_seen_chr1_19_confounder_by_bucket"] = cov_shift

    return out


def strict_no_fallback_caliper_match(
    locus_idx: np.ndarray,
    rbp_idx: np.ndarray,
    cell_id: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    locus_cov_z: np.ndarray,
    locus_cov_raw: np.ndarray,
    caliper: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Strict within-(rbp, cell_line) 1:1 nearest-neighbor caliper matching WITHOUT fallback
    and WITHOUT replacement. Unmatched positives are dropped. Zero self-locus matches.
    """
    pos_all = np.flatnonzero(pos_mask)
    neg_all = np.flatnonzero(neg_mask)
    assert len(np.intersect1d(pos_all, neg_all)) == 0, "Positives and negatives must be disjoint!"

    pos_grp: dict[tuple[int, int], list[int]] = defaultdict(list)
    neg_grp: dict[tuple[int, int], list[int]] = defaultdict(list)
    for g in pos_all:
        pos_grp[(int(rbp_idx[g]), int(cell_id[g]))].append(int(g))
    for g in neg_all:
        neg_grp[(int(rbp_idx[g]), int(cell_id[g]))].append(int(g))

    aff_out: list[int] = []
    ctrl_out: list[int] = []
    pair_dists: list[float] = []
    n_groups_matched = 0

    for key in sorted(pos_grp.keys()):
        if key not in neg_grp:
            continue
        a_rows = np.array(pos_grp[key], dtype=np.int32)
        c_rows = np.array(neg_grp[key], dtype=np.int32)
        Za = locus_cov_z[locus_idx[a_rows]]
        Zc = locus_cov_z[locus_idx[c_rows]]
        dmat = np.sqrt(((Za[:, None, :] - Zc[None, :, :]) ** 2).sum(axis=-1))
        # Prohibit identical locus self-matching if ever present
        same_loc = locus_idx[a_rows][:, None] == locus_idx[c_rows][None, :]
        dmat = np.where(same_loc, 1e9, dmat)
        cand = np.argwhere(dmat <= caliper)
        if len(cand) == 0:
            continue
        dists = dmat[cand[:, 0], cand[:, 1]]
        order = np.argsort(dists, kind="mergesort")
        used_a: set[int] = set()
        used_c: set[int] = set()
        got = 0
        for idx_o in order:
            ia, ic = int(cand[idx_o, 0]), int(cand[idx_o, 1])
            if ia in used_a or ic in used_c:
                continue
            used_a.add(ia)
            used_c.add(ic)
            aff_out.append(int(a_rows[ia]))
            ctrl_out.append(int(c_rows[ic]))
            pair_dists.append(float(dists[idx_o]))
            got += 1
        if got > 0:
            n_groups_matched += 1

    aff_arr = np.array(aff_out, dtype=np.int32)
    ctrl_arr = np.array(ctrl_out, dtype=np.int32)
    cov_names = ["log1p_tpm", "log1p_utr_span", "n_pas"]

    smd_before = {}
    smd_after = {}
    for ci, cname in enumerate(cov_names):
        va_pre = locus_cov_raw[locus_idx[pos_all], ci]
        vc_pre = locus_cov_raw[locus_idx[neg_all], ci]
        smd_before[cname] = round(compute_smd(va_pre, vc_pre), 4) if (len(va_pre) > 1 and len(vc_pre) > 1) else None
        if len(aff_arr) >= 5:
            va_post = locus_cov_raw[locus_idx[aff_arr], ci]
            vc_post = locus_cov_raw[locus_idx[ctrl_arr], ci]
            smd_after[cname] = {
                "smd": round(compute_smd(va_post, vc_post), 4),
                "pos_median": round(float(np.median(va_post)), 4),
                "neg_median": round(float(np.median(vc_post)), 4),
                "mwu_p": round(float(mannwhitneyu(va_post, vc_post, alternative="two-sided").pvalue), 4),
            }

    audit = {
        "caliper_sd": caliper,
        "no_fallback_enforced": True,
        "n_positives_total": int(len(pos_all)),
        "n_negatives_total": int(len(neg_all)),
        "n_matched_pairs": int(len(aff_arr)),
        "match_rate": round(float(len(aff_arr) / max(len(pos_all), 1)), 4),
        "n_rbp_cell_groups_matched": int(n_groups_matched),
        "median_pair_caliper_dist": round(float(np.median(pair_dists)), 4) if pair_dists else None,
        "max_pair_caliper_dist": round(float(np.max(pair_dists)), 4) if pair_dists else None,
        "smd_before_matching": smd_before,
        "balance_after_matching": smd_after,
    }
    return aff_arr, ctrl_arr, audit


def evaluate_matched_scores(
    aff_rows: np.ndarray,
    ctrl_rows: np.ndarray,
    rbp_idx_all: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    unmatched_pos_rows: np.ndarray,
    unmatched_neg_rows: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Compute pooled matched AUROC and within-pair win rate with RBP-clustered bootstrap 95% CIs."""
    n_p = int(len(aff_rows))
    if n_p < 5:
        return {"n_pairs": n_p, "insufficient_pairs": True}

    y_m = np.concatenate([np.ones(n_p, dtype=np.int32), np.zeros(n_p, dtype=np.int32)])
    y_u = np.concatenate([np.ones(len(unmatched_pos_rows), dtype=np.int32), np.zeros(len(unmatched_neg_rows), dtype=np.int32)])
    pair_rbps = rbp_idx_all[aff_rows]
    uniq_rbps = np.unique(pair_rbps)
    n_rbps = len(uniq_rbps)
    rbp_pair_indices = [np.flatnonzero(pair_rbps == r) for r in uniq_rbps]

    out: dict[str, Any] = {}
    for sname, svec in scores_dict.items():
        sa = svec[aff_rows].astype(np.float64)
        sc = svec[ctrl_rows].astype(np.float64)
        auroc_m = safe_auroc(y_m, np.concatenate([sa, sc]))
        auroc_u = safe_auroc(y_u, np.concatenate([svec[unmatched_pos_rows], svec[unmatched_neg_rows]]))

        strict_wins = int((sa > sc).sum())
        ties = int((sa == sc).sum())
        tie_adj_wins = (sa > sc).astype(np.float64) + 0.5 * (sa == sc).astype(np.float64)
        win_rate_strict = strict_wins / n_p
        win_rate_tie_adj = float(tie_adj_wins.mean())
        bp = float(binomtest(strict_wins, n_p, 0.5, alternative="greater").pvalue)

        # RBP-clustered bootstrap 95% CI for matched AUROC and within-pair win rate
        rng = np.random.default_rng(seed)
        b_auc = np.full(n_boot, np.nan)
        b_win = np.full(n_boot, np.nan)
        for b in range(n_boot):
            draw_r = rng.integers(0, n_rbps, size=n_rbps)
            p_idx = np.concatenate([rbp_pair_indices[r] for r in draw_r])
            sa_b, sc_b = sa[p_idx], sc[p_idx]
            y_b = np.concatenate([np.ones(len(p_idx), dtype=np.int32), np.zeros(len(p_idx), dtype=np.int32)])
            a_b = safe_auroc(y_b, np.concatenate([sa_b, sc_b]))
            if a_b is not None:
                b_auc[b] = a_b
            b_win[b] = ((sa_b > sc_b).astype(np.float64) + 0.5 * (sa_b == sc_b).astype(np.float64)).mean()

        fin_a = b_auc[np.isfinite(b_auc)]
        fin_w = b_win[np.isfinite(b_win)]
        out[sname] = {
            "unmatched_auroc": round(auroc_u, 4) if auroc_u is not None else None,
            "pooled_matched_auroc": round(auroc_m, 4) if auroc_m is not None else None,
            "pooled_matched_auroc_ci95": (
                [round(float(np.percentile(fin_a, 2.5)), 4), round(float(np.percentile(fin_a, 97.5)), 4)]
                if len(fin_a) >= 10
                else None
            ),
            "within_pair_win_rate_tie_adj": round(win_rate_tie_adj, 4),
            "within_pair_win_rate_ci95": (
                [round(float(np.percentile(fin_w, 2.5)), 4), round(float(np.percentile(fin_w, 97.5)), 4)]
                if len(fin_w) >= 10
                else None
            ),
            "within_pair_win_rate_strict": round(win_rate_strict, 4),
            "n_strict_wins": strict_wins,
            "n_ties": ties,
            "binom_p_strict": bp,
        }
    return out


def run_part2_affectedness_benchmark(
    root: Path,
    kd_npz: dict[str, np.ndarray],
    meta3: dict[str, Any],
    packed: dict[str, np.ndarray],
    global_to_local: dict[int, int],
    locus_cov_raw: np.ndarray,
    unified_model: ImmunoASOUnified,
    unified_base_all: dict[str, torch.Tensor],
    cov_stats: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run strict no-fallback caliper matching benchmarks on seen RBPs (chr18-19 dev & chr1-17 LFO)."""
    print("\n=== [Part 2B] Strict No-Fallback Caliper Matching Affectedness Benchmark ===", flush=True)
    # Fit covariate standardization STRICTLY on chr1-17 train loci (split == 0)!
    with h5py.File(root / "data/causal_v2/phase2_pack/phase2_endogenous_loci.h5", "r") as hf:
        locus_split_all = hf["locus_split"][:]
    tr_loci_mask = locus_split_all == 0
    cov_mu = locus_cov_raw[tr_loci_mask].mean(axis=0, keepdims=True)
    cov_sd = np.maximum(locus_cov_raw[tr_loci_mask].std(axis=0, keepdims=True), 1e-6)
    locus_cov_z = ((locus_cov_raw - cov_mu) / cov_sd).astype(np.float32)

    # Recover exact raw_dpsi for every row in labrat phase3_kd_pack.npz via exact verified alignment
    excl = json.loads((root / "data/causal_v2/zero_leakage_exclusions.json").read_text(encoding="utf-8"))
    excl_ensgs = set(excl["excluded_ensgs_all"])
    excl_syms = {s.upper() for s in excl["excluded_gene_symbols_all"]}
    cat = pd.read_parquet(root / "data/causal_v2/pillar2_multitissue/polyasite2_gene_pas_catalog_v2.parquet")
    cat = cat[(~cat["ensg"].isin(excl_ensgs)) & (~cat["gene_symbol"].astype(str).str.upper().isin(excl_syms))].reset_index(drop=True)
    ensg_to_best: dict[str, int] = {}
    for li in cat.sort_values("pooled_total_tpm", ascending=False).index:
        eg = str(cat.at[li, "ensg"])
        if eg and eg not in ensg_to_best:
            ensg_to_best[eg] = int(li)

    df_lb = pd.read_parquet(root / "data/causal_v2/pillar3_rbp_kd/labrat_tandem_cleaned_dpsi05_v2.parquet")
    ec_lb = df_lb["ensg"].astype(str).str.split(".").str[0]
    su_lb = df_lb["gene_symbol"].astype(str).str.strip().str.upper()
    df_lb = df_lb[(~ec_lb.isin(excl_ensgs)) & (~su_lb.isin(excl_syms))].copy()
    df_lb["locus_idx"] = ec_lb.loc[df_lb.index].map(ensg_to_best)
    df_lb = df_lb[df_lb["locus_idx"].notna()].reset_index(drop=True)
    assert np.array_equal(df_lb["locus_idx"].astype(np.int32).values, kd_npz["labrat_locus_idx"]), "LABRAT alignment mismatch!"
    assert np.array_equal(df_lb["is_affected"].astype(np.int8).values, kd_npz["labrat_is_affected"]), "LABRAT is_affected mismatch!"
    labrat_raw_dpsi = df_lb["raw_dpsi"].values.astype(np.float64)

    def _score_subset_rows(tag: str, base_mask: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        rows = np.flatnonzero(base_mask)
        li_g = kd_npz[f"{tag}_locus_idx"][rows]
        li_l = np.array([global_to_local[int(x)] for x in li_g], dtype=np.int32)
        ri = kd_npz[f"{tag}_eclip_idx"][rows]
        ci = kd_npz[f"{tag}_cell_id"][rows]

        u_res = predict_unified_rows(unified_model, unified_base_all, packed, li_l, ri, ci, use_res=True, mode="standard")
        u_nores = predict_unified_rows(unified_model, unified_base_all, packed, li_l, ri, ci, use_res=False, mode="standard")

        scores = {
            "coverage_tpm_only": locus_cov_raw[li_g, 0].astype(np.float32),
            "binding_mag_max_phi": cov_stats["max_phi"][li_l, ri],
            "binding_mag_std_phi_unweighted": cov_stats["std_u_phi"][li_l, ri],
            "binding_mag_std_phi_pctrl": cov_stats["std_p_phi"][li_l, ri],
            "binding_mag_max_loc": cov_stats["max_loc"][li_l, ri],
            "binding_abs_cov_w_phi": np.abs(cov_stats["cov_w_phi"][li_l, ri]),
            "frozen_unified_aff_head_use_res": u_res["aff_logit"],
            "frozen_unified_aff_head_no_res": u_nores["aff_logit"],
            "abs_delta_wui_use_res": np.abs(u_res["delta_wui"]),
            "abs_delta_wui_no_res": np.abs(u_nores["delta_wui"]),
        }
        return rows, scores

    results: dict[str, Any] = {}

    # 1. LABRAT Seen RBPs on chr18-19 dev (split == 1) and chr1-17 (split == 0)
    for sp_id, sp_label in [(1, "chr18_19_dev"), (0, "chr1_17_seen_lfo_pool")]:
        m_base = (kd_npz["labrat_split"] == sp_id) & (~kd_npz["labrat_is_heldout_rbp"]) & (kd_npz["labrat_eclip_idx"] >= 0)
        rows_b, scores_b = _score_subset_rows("labrat", m_base)
        li_b = kd_npz["labrat_locus_idx"][rows_b]
        ri_b = kd_npz["labrat_eclip_idx"][rows_b]
        ci_b = kd_npz["labrat_cell_id"][rows_b]
        ia_b = kd_npz["labrat_is_affected"][rows_b]
        rd_b = labrat_raw_dpsi[rows_b]
        fin_b = np.isfinite(rd_b)
        av_b = np.abs(np.where(fin_b, rd_b, np.nan))

        regimes = {
            "old_na_included_negatives_dpsi05": (
                ia_b == 1,
                ia_b == 0,
            ),
            "strict_na_only_negatives_dpsi05": (
                ia_b == 1,
                ~fin_b,
            ),
            "strict_measured_finite_weak_negatives_dpsi05": (
                fin_b & (av_b >= 0.05),
                fin_b & (av_b > 0.0) & (av_b < 0.05),
            ),
            "strict_measured_finite_weak_negatives_strong_dpsi10": (
                fin_b & (av_b >= 0.10),
                fin_b & (av_b > 0.0) & (av_b < 0.05),
            ),
        }
        sp_res = {}
        for rname, (pm, nm) in regimes.items():
            aff_loc, ctrl_loc, m_audit = strict_no_fallback_caliper_match(
                li_b, ri_b, ci_b, pm, nm, locus_cov_z, locus_cov_raw, caliper=0.50
            )
            ev = evaluate_matched_scores(
                aff_loc, ctrl_loc, ri_b, scores_b,
                np.flatnonzero(pm), np.flatnonzero(nm),
                n_boot=500 if sp_id == 0 else 1000, seed=20261205,
            )
            entry: dict[str, Any] = {
                "matching_audit": m_audit,
                "metrics": ev,
            }
            # On chr1-17 LFO pool, also summarize matched AUROC & win rate per held-out RBP family
            if sp_id == 0 and len(aff_loc) >= 5:
                rbp126 = meta3["rbp_126_names"]
                pair_fams = np.array([SEEN_RBP_ANNOTATIONS[rbp126[int(r)]][0] for r in ri_b[aff_loc]])
                fam_summ = {}
                for fam in sorted(np.unique(pair_fams)):
                    mf = pair_fams == fam
                    nf = int(mf.sum())
                    if nf < 5:
                        continue
                    af_f, ct_f = aff_loc[mf], ctrl_loc[mf]
                    yf = np.concatenate([np.ones(nf, dtype=np.int32), np.zeros(nf, dtype=np.int32)])
                    fam_summ[fam] = {"n_pairs": nf}
                    for sk in ("coverage_tpm_only", "binding_mag_max_phi", "frozen_unified_aff_head_use_res", "frozen_unified_aff_head_no_res", "abs_delta_wui_use_res"):
                        sa_f, sc_f = scores_b[sk][af_f], scores_b[sk][ct_f]
                        auc_f = safe_auroc(yf, np.concatenate([sa_f, sc_f]))
                        wr_f = float(((sa_f > sc_f).astype(np.float64) + 0.5 * (sa_f == sc_f).astype(np.float64)).mean())
                        fam_summ[fam][sk] = {
                            "auroc": round(auc_f, 4) if auc_f is not None else None,
                            "win_rate": round(wr_f, 4),
                        }
                entry["per_family_lfo_breakdown"] = fam_summ
            sp_res[rname] = entry
        results[f"labrat_seen_{sp_label}"] = sp_res

    # 2. TREND-DB Seen RBPs on chr18-19 dev (split == 1) and chr1-17 (split == 0)
    for sp_id, sp_label in [(1, "chr18_19_dev"), (0, "chr1_17_seen_lfo_pool")]:
        m_base = (kd_npz["trend_split"] == sp_id) & (~kd_npz["trend_is_heldout_rbp"]) & (kd_npz["trend_eclip_idx"] >= 0)
        rows_b, scores_b = _score_subset_rows("trend", m_base)
        li_b = kd_npz["trend_locus_idx"][rows_b]
        ri_b = kd_npz["trend_eclip_idx"][rows_b]
        ci_b = kd_npz["trend_cell_id"][rows_b]
        ia_b = kd_npz["trend_is_affected"][rows_b]

        aff_loc, ctrl_loc, m_audit = strict_no_fallback_caliper_match(
            li_b, ri_b, ci_b, ia_b == 1, ia_b == 0, locus_cov_z, locus_cov_raw, caliper=0.50
        )
        ev = evaluate_matched_scores(
            aff_loc, ctrl_loc, ri_b, scores_b,
            np.flatnonzero(ia_b == 1), np.flatnonzero(ia_b == 0),
            n_boot=1000, seed=20261205,
        )
        results[f"trend_seen_{sp_label}"] = {
            "old_na_imputed_zero_negatives": {
                "matching_audit": m_audit,
                "metrics": ev,
            },
            "strict_measured_finite_nonsig_negatives": {
                "n_available": 0,
                "blocked_reason": (
                    "Upstream trendseq.RData contains 0 non-significant finite SI measurements "
                    "(all 453,694 non-affected cells are NA in KDmat and NA in pValPmat/pValDmat). "
                    "Raw upstream TREND-seq RNA-seq re-quantification is strictly required."
                ),
            },
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic Gate P0-D: Seen-RBP Family Holdout & Negative-Label Audit")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(ROOT / "results/p0_diagnostics/p0d_rbp_family_holdout.json"),
    )
    parser.add_argument(
        "--cache-npz",
        type=str,
        default=None,
        help="Optional scratch cache path for frozen RBP-126 features on chr1-19 loci",
    )
    parser.add_argument(
        "--forward-cache-npz",
        type=str,
        default=None,
        help="Optional scratch cache path for Phase 1+2 and Unified base locus terms",
    )
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    p2_dir = ROOT / "data/causal_v2/phase2_pack"
    p3_dir = ROOT / "data/causal_v2/phase3_pack"
    fcis_ckpt = ROOT / "checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt"
    p2_ckpt = ROOT / "checkpoints/causal_v2/causal_apa_v2_phase2_best_ema.pt"
    unified_ckpt = ROOT / "checkpoints/causal_v2/immunoaso_unified_best_ema.pt"
    rbp_ckpt = ROOT / "checkpoints/v2_production/rbp126_v3_1024nt_backbone.pt"

    meta3 = json.loads((p3_dir / "phase3_kd_meta.json").read_text(encoding="utf-8"))
    kd_npz = dict(np.load(p3_dir / "phase3_kd_pack.npz"))

    # Part 2A raw & parquet audits (fast read-only)
    raw_audit = audit_raw_upstream_files(ROOT)
    parquet_audit = audit_processed_parquets(ROOT, meta3)

    # Load or extract frozen RBP-126 features strictly for chr1-17 & chr18-19 seen-eCLIP loci
    cache_path = Path(args.cache_npz) if args.cache_npz else None
    feat_cache = load_or_extract_chr1_19_rbp_features(
        kd_npz, p2_dir / "phase2_endogenous_loci.h5", rbp_ckpt, cache_path
    )
    packed, global_to_local, locus_cov_raw = pack_subset_loci(
        p2_dir / "phase2_endogenous_loci.h5", feat_cache
    )
    del feat_cache

    print("  [Forward] Computing KD-free Phase 1+2 baseline p_ctrl and frozen ImmunoASOUnified base terms...", flush=True)
    fwd_cache = Path(args.forward_cache_npz) if args.forward_cache_npz else None
    if fwd_cache is not None and fwd_cache.exists():
        print(f"  [Forward Cache HIT] Loading Phase 1+2 and Unified base terms from {fwd_cache}", flush=True)
        fc_d = np.load(fwd_cache)
        p2_base = {
            k: fc_d[f"p2_{k}"]
            for k in ("f_cis_p1", "p_ctrl_p2", "s_base_p2", "phi_p2", "p2_rbp_base_alpha", "p2_gamma_rbp")
        }
        ck_u = torch.load(unified_ckpt, map_location="cpu", weights_only=False)
        unified_model = ImmunoASOUnified(**ck_u["config"]).float().eval()
        unified_model.load_state_dict(ck_u["model_state_dict"], strict=True)
        unified_base_all = {
            k: torch.from_numpy(fc_d[f"u_{k}"])
            for k in ("term1_cis", "term2_geo", "term3_base", "phi_rbp", "rel_pos")
        }
    else:
        p2_base = compute_phase2_zero_kd_baselines(packed, fcis_ckpt, p2_ckpt, batch_size=256)
        unified_model, unified_base_all = compute_unified_model_cache(packed, unified_ckpt, batch_size=256)
        if fwd_cache is not None:
            fwd_cache.parent.mkdir(parents=True, exist_ok=True)
            save_d = {f"p2_{k}": v for k, v in p2_base.items()}
            for k, v in unified_base_all.items():
                save_d[f"u_{k}"] = v.numpy()
            np.savez(fwd_cache, **save_d)
            print(f"  [Forward Cache SAVE] Saved base terms -> {fwd_cache}", flush=True)

    # Sanity-assert exact numerical equivalence of vectorized predict_unified_rows vs model.predict_eclip_kd
    _n_chk = min(64, len(packed["locus_ids"]))
    _li_chk = np.arange(_n_chk, dtype=np.int32)
    _ri_chk = np.full(_n_chk, 11, dtype=np.int32)
    _ci_chk = np.arange(_n_chk, dtype=np.int32) % 3
    _fast_o = predict_unified_rows(unified_model, unified_base_all, packed, _li_chk, _ri_chk, _ci_chk, use_res=True, mode="standard")
    with torch.no_grad():
        _b_chk = {k: v[:_n_chk] for k, v in unified_base_all.items()}
        _ref_o = unified_model.predict_eclip_kd(
            _b_chk,
            torch.from_numpy(packed["rbp_loc"][:_n_chk]),
            torch.from_numpy(packed["rbp_wid"][:_n_chk]),
            torch.from_numpy(packed["valid_mask"][:_n_chk]),
            torch.from_numpy(packed["wui_w"][:_n_chk]),
            torch.from_numpy(_ri_chk).long(),
            torch.from_numpy(_ci_chk).long(),
            use_res=True,
            res_drop_p=0.0,
        )
    assert float(np.max(np.abs(_fast_o["delta_wui"] - _ref_o["delta_wui"].numpy()))) < 1e-5, "delta_wui equivalence check failed!"
    assert float(np.max(np.abs(_fast_o["aff_logit"] - _ref_o["aff_logit"].numpy()))) < 1e-4, "aff_logit equivalence check failed!"
    print("  [Equivalence Check PASS] Vectorized unified KD scorer matches predict_eclip_kd (<1e-5)", flush=True)

    cov_stats = compute_binding_covariances(packed, p2_base["p_ctrl_p2"])

    # Run Part 1 (Leave-One-Family-Out CV)
    part1_res = run_part1_family_holdout_cv(
        kd_npz, meta3, packed, global_to_local, p2_base, unified_model, unified_base_all, cov_stats
    )

    # Run Part 2B (Strict no-fallback caliper matching affectedness benchmark)
    part2_bench = run_part2_affectedness_benchmark(
        ROOT, kd_npz, meta3, packed, global_to_local, locus_cov_raw, unified_model, unified_base_all, cov_stats
    )

    # Assemble clean RFC-8259 JSON summary
    e18 = part1_res["evaluations"]["chr18_19_combined"]
    lb18 = part2_bench["labrat_seen_chr18_19_dev"]
    tr18 = part2_bench["trend_seen_chr18_19_dev"]

    out_doc = {
        "gate": "P0-D",
        "title": "Seen-RBP Protein-Family Holdout Transfer & Affectedness Negative-Label Audit",
        "zero_leakage_contract": {
            "unseen_20_rbps_excluded_from_all_fitting_and_eval": True,
            "chr20_22_excluded_from_all_fitting_and_eval": True,
            "raw_label_audit_read_only_only": True,
            "heldout_20_unseen_rbps_count": len(meta3["heldout_20_unseen_rbps"]),
            "chr1_19_unique_loci_scored": int(len(packed["locus_ids"])),
            "chr1_17_loci_scored": int((packed["locus_split"] == 0).sum()),
            "chr18_19_loci_scored": int((packed["locus_split"] == 1).sum()),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
        "part1_seen_rbp_family_holdout_cv": part1_res,
        "part2_affectedness_negative_label_audit_and_benchmark": {
            "raw_upstream_file_audit": raw_audit,
            "processed_parquet_bucket_audit": parquet_audit,
            "strict_no_fallback_caliper_benchmarks": part2_bench,
        },
        "executive_highlights": {
            "part1_chr18_19_combined_summary": {
                k: {
                    "pooled_acc": e18[k].get("pooled_acc", e18[k].get("pooled_acc_mean")),
                    "pooled_acc_ci95": e18[k].get("pooled_acc_ci95"),
                    "rbp_macro_bal_acc": e18[k].get("rbp_macro_bal_acc", e18[k].get("rbp_macro_bal_acc_mean")),
                    "rbp_macro_bal_acc_ci95": e18[k].get("rbp_macro_bal_acc_ci95"),
                }
                for k in (
                    "majority_direction_baseline",
                    "binding_cov_only_fixed_sign",
                    "domain_ridge",
                    "profile_ridge",
                    "domain_plus_profile_ridge",
                    "shuffled_descriptor_null_20seeds",
                    "frozen_unified_shared_only",
                    "frozen_unified_gamma_rbp_only",
                    "frozen_phase2_zero_kd_rbp_base_alpha",
                    "oracle_chr1_17_per_rbp_sign_on_binding_cov",
                )
            },
            "part2_chr18_19_labrat_old_na_vs_measured_weak": {
                "old_na_included": {
                    "n_pairs": lb18["old_na_included_negatives_dpsi05"]["matching_audit"]["n_matched_pairs"],
                    "match_rate": lb18["old_na_included_negatives_dpsi05"]["matching_audit"]["match_rate"],
                    "coverage_tpm_only_auroc": lb18["old_na_included_negatives_dpsi05"]["metrics"].get("coverage_tpm_only", {}).get("pooled_matched_auroc"),
                    "binding_max_phi_auroc": lb18["old_na_included_negatives_dpsi05"]["metrics"].get("binding_mag_max_phi", {}).get("pooled_matched_auroc"),
                    "aff_head_use_res_auroc": lb18["old_na_included_negatives_dpsi05"]["metrics"].get("frozen_unified_aff_head_use_res", {}).get("pooled_matched_auroc"),
                    "aff_head_no_res_auroc": lb18["old_na_included_negatives_dpsi05"]["metrics"].get("frozen_unified_aff_head_no_res", {}).get("pooled_matched_auroc"),
                    "abs_dwui_use_res_auroc": lb18["old_na_included_negatives_dpsi05"]["metrics"].get("abs_delta_wui_use_res", {}).get("pooled_matched_auroc"),
                },
                "strict_measured_finite_weak_dpsi05": {
                    "n_pairs": lb18["strict_measured_finite_weak_negatives_dpsi05"]["matching_audit"]["n_matched_pairs"],
                    "match_rate": lb18["strict_measured_finite_weak_negatives_dpsi05"]["matching_audit"]["match_rate"],
                    "coverage_tpm_only_auroc": lb18["strict_measured_finite_weak_negatives_dpsi05"]["metrics"].get("coverage_tpm_only", {}).get("pooled_matched_auroc"),
                    "binding_max_phi_auroc": lb18["strict_measured_finite_weak_negatives_dpsi05"]["metrics"].get("binding_mag_max_phi", {}).get("pooled_matched_auroc"),
                    "aff_head_use_res_auroc": lb18["strict_measured_finite_weak_negatives_dpsi05"]["metrics"].get("frozen_unified_aff_head_use_res", {}).get("pooled_matched_auroc"),
                    "aff_head_no_res_auroc": lb18["strict_measured_finite_weak_negatives_dpsi05"]["metrics"].get("frozen_unified_aff_head_no_res", {}).get("pooled_matched_auroc"),
                    "abs_dwui_use_res_auroc": lb18["strict_measured_finite_weak_negatives_dpsi05"]["metrics"].get("abs_delta_wui_use_res", {}).get("pooled_matched_auroc"),
                },
            },
            "part2_chr18_19_trend_old_na_imputed": {
                "n_pairs": tr18["old_na_imputed_zero_negatives"]["matching_audit"]["n_matched_pairs"],
                "match_rate": tr18["old_na_imputed_zero_negatives"]["matching_audit"]["match_rate"],
                "coverage_tpm_only_auroc": tr18["old_na_imputed_zero_negatives"]["metrics"].get("coverage_tpm_only", {}).get("pooled_matched_auroc"),
                "aff_head_use_res_auroc": tr18["old_na_imputed_zero_negatives"]["metrics"].get("frozen_unified_aff_head_use_res", {}).get("pooled_matched_auroc"),
                "n_strict_nonsig_finite_negatives_in_trenddb": 0,
            },
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_doc = sanitize_json(out_doc)
    json_str = json.dumps(clean_doc, indent=2, allow_nan=False)
    out_path.write_text(json_str, encoding="utf-8")
    print(f"\n=== [P0-D COMPLETE in {time.time()-t0:.1f}s] Saved strict RFC-8259 JSON -> {out_path} ===", flush=True)
    print(json.dumps(clean_doc["executive_highlights"], indent=2), flush=True)


if __name__ == "__main__":
    main()
