#!/usr/bin/env python3
"""
CausalAPA-v2 Phase 2: Endogenous Geometry + Identifiable 126-RBP Trans-Activity Training & Gate-2 Eval
======================================================================================================
Strictly enforces ALL zero-leakage and scientific integrity rules:
  1. Genomic split: chr1-17 train, chr18-19 val (early stopping), chr20-22 blind test.
  2. ZERO Pillar 4 wet-lab APA-ASO genes (permanently excluded in phase2_endogenous_loci.h5).
  3. ZERO 3'aQTL SNP contact during training or validation.
  4. 6 diverse GTEx tissues + 4 matching PolyASite 2.0 tissues 100% masked out of training ->
     pure 2D zero-shot (Unseen Genes chr20-22 x Unseen Tissues) evaluation driven solely by E(c)!
  5. Strict float32 evaluation with ZERO post-hoc sign flipping (`physical_sign = +1.0` hardcoded).
  6. Evaluates Gate-2 (Static PAU/WUI ablation ladder + 1D Immune/Tissue Dynamic + 2D Unseen-Tissue
     Dynamic + Zero-Shot Transfer to `v2_clean` Primary Naive B / CD4+ T / EBV-LCL 3'aQTLs!).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
WORK_ENV = os.environ.get("CAUSAL_V2_P2_WORK", "").strip()
WORK_DIR = Path(WORK_ENV) if WORK_ENV else ROOT
for _p in (str(ROOT), str(WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from immunoaso.models.causal_apa_v2 import CisEncoderV2, CausalAPAv2Endogenous
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_K = 16

SEEN44_EVAL_PAIRS = [
    ("Brain_Cortex", "Whole_Blood"),
    ("Brain_Cerebellum", "Whole_Blood"),
    ("Brain_Cortex", "Testis"),
    ("Brain_Cortex", "Muscle_Skeletal"),
    ("Brain_Cortex", "Cells_Cultured_fibroblasts"),
    ("Testis", "Whole_Blood"),
    ("Muscle_Skeletal", "Whole_Blood"),
    ("Heart_Left_Ventricle", "Whole_Blood"),
    ("Pancreas", "Whole_Blood"),
    ("Kidney_Cortex", "Whole_Blood"),
    ("Thyroid", "Testis"),
    ("Skin_Sun_Exposed_Lower_leg", "Brain_Cortex"),
    ("Adipose_Subcutaneous", "Brain_Cortex"),
    ("Stomach", "Cells_Cultured_fibroblasts"),
]

NON_SIBLING_HELDOUT_TISSUES = [
    "Liver",
    "Lung",
    "Spleen",
    "Cells_EBV-transformed_lymphocytes",
]


def _gtex_organ_group(name: str) -> str:
    for pref in ("Brain_", "Artery_", "Esophagus_", "Adipose_", "Heart_", "Skin_", "Colon_", "Cells_"):
        if name.startswith(pref):
            return pref.rstrip("_")
    return name


def compute_organ_balanced_gtex_weights(gtex_tissues: list[str], train_indices: np.ndarray) -> torch.Tensor:
    """Inverse organ-group multiplicity weights across the 44 seen GTEx tissues (mean 1.0)."""
    organs = [_gtex_organ_group(gtex_tissues[int(i)]) for i in train_indices]
    counts: dict[str, int] = {}
    for o in organs:
        counts[o] = counts.get(o, 0) + 1
    w = np.array([1.0 / counts[o] for o in organs], dtype=np.float32)
    w = w / w.mean()
    return torch.from_numpy(w)


def build_cross_organ_seen_pairs(gtex_tissues: list[str], train_indices: np.ndarray) -> np.ndarray:
    """Return all (local_i, local_j) pairs among the 44 seen GTEx tissues from distinct organ groups."""
    organs = [_gtex_organ_group(gtex_tissues[int(i)]) for i in train_indices]
    pairs = []
    n = len(train_indices)
    for i in range(n):
        for j in range(i + 1, n):
            if organs[i] != organs[j]:
                pairs.append((i, j))
    return np.array(pairs, dtype=np.int64)


def compute_gene_demeaned_pair_loss(
    p_mat: torch.Tensor,   # (B, T_seen)
    y_mat: torch.Tensor,   # (B, T_seen) with NaNs
    m_mat: torch.Tensor,   # (B, T_seen) bool
    t1_idx: torch.Tensor,  # (P,) long
    t2_idx: torch.Tensor,  # (P,) long
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batch-level gene-demeaned cross-tissue differential loss across pairs (t1, t2) of SEEN tissues.
    Subtracts the batch mean ACROSS GENES for each pair so constant tissue-mean offsets cancel to 0,
    forcing `gamma_rbp` + `phi_rbp` to learn genuine gene-specific cross-tissue RBP biology!
    """
    m_pair = (m_mat[:, t1_idx] & m_mat[:, t2_idx]).float()  # (B, P)
    cnt_p = m_pair.sum(dim=0, keepdim=True)                  # (1, P)
    valid_p = (cnt_p >= 8.0).float()

    y_diff = torch.nan_to_num(y_mat[:, t1_idx] - y_mat[:, t2_idx], 0.0) * m_pair
    p_diff = (p_mat[:, t1_idx] - p_mat[:, t2_idx]) * m_pair

    y_mean = y_diff.sum(dim=0, keepdim=True) / cnt_p.clamp_min(1.0)
    p_mean = p_diff.sum(dim=0, keepdim=True) / cnt_p.clamp_min(1.0)
    yc = (y_diff - y_mean) * m_pair
    pc = (p_diff - p_mean) * m_pair

    w_l1 = m_pair * valid_p
    loss_l1 = (F.smooth_l1_loss(pc, yc, reduction="none", beta=0.04) * w_l1).sum() / w_l1.sum().clamp_min(1.0)

    # Across-gene 1 - Pearson correlation per valid tissue pair
    cov = (pc * yc).sum(dim=0)
    std_p = torch.sqrt((pc ** 2).sum(dim=0) + 1e-6)
    std_y = torch.sqrt((yc ** 2).sum(dim=0) + 1e-6)
    valid_corr = ((cnt_p.squeeze(0) >= 12.0) & (std_y > 0.04)).float()
    r_pair = cov / (std_p * std_y)
    loss_corr = ((1.0 - r_pair) * valid_corr).sum() / valid_corr.sum().clamp_min(1.0)
    return loss_l1, loss_corr


def compute_within_gene_demeaned_corr(yt_mat: np.ndarray, yp_mat: np.ndarray) -> tuple[float, float]:
    """Within-gene across-tissue demeaned Pearson r and Spearman rho."""
    valid = ~np.isnan(yt_mat)
    m_rows = valid.sum(axis=1) >= 2
    yt_dm, yp_dm = [], []
    for ri in np.flatnonzero(m_rows):
        ok_c = valid[ri]
        yt_dm.append(yt_mat[ri, ok_c] - yt_mat[ri, ok_c].mean())
        yp_dm.append(yp_mat[ri, ok_c] - yp_mat[ri, ok_c].mean())
    if not yt_dm:
        return 0.0, 0.0
    yt_v = np.concatenate(yt_dm)
    yp_v = np.concatenate(yp_dm)
    return safe_pearson(yt_v, yp_v)[0], safe_spearman(yt_v, yp_v)[0]


def u8_to_onehot_ncl(u8_t: torch.Tensor) -> torch.Tensor:
    """(B, L) uint8 -> (B, 4, L) float32 [A,C,G,T], N->0."""
    oh = F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


def u8_to_onehot_nlc(u8_t: torch.Tensor) -> torch.Tensor:
    """(B, L) uint8 -> (B, L, 4) float32 [A,C,G,T], N->0 (exact input layout for RBPFoundationEncoder1024)."""
    return F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4].contiguous().float()


@torch.no_grad()
def extract_frozen_backbone_features(
    fcis_model: CisEncoderV2,
    rbp_model: RBPFoundationEncoder1024,
    u205: np.ndarray,
    u1024: np.ndarray,
    batch_size: int = 256,
    label: str = "loci",
) -> dict[str, np.ndarray]:
    """Extract strictly float32 frozen Term-1 (f_cis) and frozen 1,024-nt 126-RBP features."""
    t0 = time.time()
    N = len(u205)
    f_cis_out = np.empty(N, dtype=np.float32)
    f_cis_band_out = np.empty(N, dtype=np.float32)
    h1k_out = np.empty((N, 1280), dtype=np.float16)
    rloc_out = np.empty((N, 126), dtype=np.float32)
    rwid_out = np.empty((N, 126), dtype=np.float32)

    fcis_model.eval()
    rbp_model.eval()
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        x205 = u8_to_onehot_ncl(torch.from_numpy(u205[i:j]).to(DEVICE))
        out_c = fcis_model.forward(x205, lib_ids=None)
        f_cis_out[i:j] = out_c["f_cis"].float().cpu().numpy()
        p206 = out_c["cut_probs_206"].float()
        p_band = p206[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        f_cis_band_out[i:j] = torch.log(p_band / (1.0 - p_band)).cpu().numpy()

        x1024 = u8_to_onehot_nlc(torch.from_numpy(u1024[i:j]).to(DEVICE))
        # Exact match to RBPFoundationEncoder1024.extract_embedding():
        emb_cat, p_loc, p_wid = rbp_model.extract_embedding(x1024)
        h1k_out[i:j] = emb_cat[:, :1280].float().cpu().numpy().astype(np.float16)
        rloc_out[i:j] = p_loc.float().cpu().numpy()
        rwid_out[i:j] = p_wid.float().cpu().numpy()

    print(f"  [Frozen Extract {label}] {N:,} PAS sites in {time.time()-t0:.1f}s (strict float32)", flush=True)
    return {
        "f_cis": f_cis_out,
        "f_cis_band": f_cis_band_out,
        "h_1kb": h1k_out,
        "rbp_loc": rloc_out,
        "rbp_wid": rwid_out,
    }


def pad_loci_tensors(
    slices: np.ndarray,
    feats: dict[str, np.ndarray],
    geo_flat: np.ndarray,
    bio_flat: np.ndarray,
    coords_flat: np.ndarray,
    wui_w_flat: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Pack variable-K (2..16) PAS sites into padded (N_loci, 16, ...) tensors for fast vectorized training."""
    N = len(slices)
    f_cis = np.zeros((N, MAX_K), dtype=np.float32)
    f_cis_b = np.zeros((N, MAX_K), dtype=np.float32)
    geo = np.zeros((N, MAX_K, 9), dtype=np.float32)
    bio = np.zeros((N, MAX_K, 8), dtype=np.float32)
    h1k = np.zeros((N, MAX_K, 1280), dtype=np.float16)
    rloc = np.zeros((N, MAX_K, 126), dtype=np.float32)
    rwid = np.zeros((N, MAX_K, 126), dtype=np.float32)
    coords = np.zeros((N, MAX_K), dtype=np.int32)
    wui_w = np.zeros((N, MAX_K), dtype=np.float32)
    vm = np.zeros((N, MAX_K), dtype=bool)

    for li in range(N):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        s1 = s0 + K
        f_cis[li, :K] = feats["f_cis"][s0:s1]
        f_cis_b[li, :K] = feats["f_cis_band"][s0:s1]
        geo[li, :K] = geo_flat[s0:s1]
        bio[li, :K] = bio_flat[s0:s1]
        h1k[li, :K] = feats["h_1kb"][s0:s1]
        rloc[li, :K] = feats["rbp_loc"][s0:s1]
        rwid[li, :K] = feats["rbp_wid"][s0:s1]
        coords[li, :K] = coords_flat[s0:s1]
        wui_w[li, :K] = wui_w_flat[s0:s1]
        vm[li, :K] = True

    return {
        "f_cis": torch.from_numpy(f_cis),
        "f_cis_band": torch.from_numpy(f_cis_b),
        "geo": torch.from_numpy(geo),
        "bio": torch.from_numpy(bio),
        "h_1kb": torch.from_numpy(h1k),
        "rbp_loc": torch.from_numpy(rloc),
        "rbp_wid": torch.from_numpy(rwid),
        "coords": torch.from_numpy(coords),
        "wui_w": torch.from_numpy(wui_w),
        "valid_mask": torch.from_numpy(vm),
    }


def slice_batch(padded: dict[str, torch.Tensor], idx: np.ndarray) -> dict[str, torch.Tensor]:
    idx_t = torch.from_numpy(idx).long()
    out = {}
    for k, v in padded.items():
        t = v[idx_t].to(DEVICE, non_blocking=True)
        if k == "h_1kb":
            t = t.float()
        out[k] = t
    return out


def compute_base_for_subset(model: CausalAPAv2Endogenous, padded: dict[str, torch.Tensor], idx: np.ndarray, batch_size: int = 256) -> dict[str, torch.Tensor]:
    parts = {k: [] for k in ["term1_cis", "term2_geo", "term3_base", "phi_rbp", "rel_pos"]}
    with torch.no_grad():
        for i in range(0, len(idx), batch_size):
            b = slice_batch(padded, idx[i:i + batch_size])
            res = model.compute_locus_base_terms(
                b["f_cis"], b["f_cis_band"], b["geo"], b["bio"], b["h_1kb"],
                b["rbp_loc"], b["rbp_wid"], b["coords"], b["valid_mask"],
            )
            for k in parts:
                parts[k].append(res[k].float().cpu())
    return {k: torch.cat(v, dim=0) for k, v in parts.items()}


def safe_pearson(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0, 1.0
    r, p = pearsonr(a, b)
    return (0.0 if np.isnan(r) else float(r)), (1.0 if np.isnan(p) else float(p))


def safe_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0, 1.0
    r, p = spearmanr(a, b)
    return (0.0 if np.isnan(r) else float(r)), (1.0 if np.isnan(p) else float(p))


def eval_contrast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    ok = (~np.isnan(y_true)) & (~np.isnan(y_pred))
    yt, yp = y_true[ok], y_pred[ok]
    if len(yt) < 5:
        return {"n": int(len(yt))}
    r_all, _ = safe_pearson(yt, yp)
    rho_all, p_all = safe_spearman(yt, yp)
    res = {
        "n_all": int(len(yt)),
        "r_all": round(float(r_all), 4),
        "rho_all": round(float(rho_all), 4),
        "p_all": float(p_all),
    }
    for thr, tag in [(0.05, "ge005"), (0.10, "ge010")]:
        m = np.abs(yt) >= thr
        if m.sum() >= 5:
            hits = int((np.sign(yp[m]) == np.sign(yt[m])).sum())
            n_m = int(m.sum())
            bp = float(binomtest(hits, n_m, 0.5, alternative="greater").pvalue)
            r_m, _ = safe_pearson(yt[m], yp[m])
            rho_m, _ = safe_spearman(yt[m], yp[m])
            res[tag] = {
                "n": n_m, "dir_acc": round(hits / n_m, 4), "hits": hits,
                "binom_p": bp, "r": round(r_m, 4), "rho": round(rho_m, 4),
            }
    return res


@torch.no_grad()
def evaluate_split_comprehensive(
    model: CausalAPAv2Endogenous,
    padded: dict[str, torch.Tensor],
    split_idx: np.ndarray,
    ps_wui_dense: np.ndarray,      # (N_loci, 53) float32 with NaN
    ps_pau_dense: np.ndarray,      # (N_loci, 53, 16) float32
    gtex_pdui_mat: np.ndarray,     # (N_loci, 50) float32 with NaN
    im_pdui_mat: np.ndarray,       # (N_loci, 3) float32 with NaN
    gtex_rbp_z_t: torch.Tensor,    # (50, 126) on DEVICE
    ps_to_gtex_t: torch.Tensor,    # (53,) on DEVICE
    wb_idx: int,
    meta: dict,
    split_name: str = "test",
    include_heldout_tissues: bool = False,
    gtex_pdui_train_ref: np.ndarray | None = None,
) -> dict:
    model.eval()
    base = compute_base_for_subset(model, padded, split_idx)
    vm = padded["valid_mask"][split_idx]
    wui_w = padded["wui_w"][split_idx]
    f_cis_sub = padded["f_cis"][split_idx]

    # ---- G2-1: Static Ablation Ladder on PolyASite 2.0 v2 ----
    # When include_heldout_tissues=False (val early stopping), strictly exclude the 4 held-out PolyASite tissues!
    ps_wui_sub = ps_wui_dense[split_idx]  # (N_sub, 53)
    ps_pau_sub = ps_pau_dense[split_idx]  # (N_sub, 53, 16)
    ps_tissues = meta["ps_tissues"]
    ps_t2i = {t: i for i, t in enumerate(ps_tissues)}
    ps_held_set = set(meta["ps_heldout_tissues"])
    ps_eval_indices = list(range(len(ps_tissues))) if include_heldout_tissues else [
        i for i, t in enumerate(ps_tissues) if t not in ps_held_set
    ]

    # (a) Pure-cis frozen f_cis v2 alone
    p_cis_only = F.softmax(f_cis_sub.masked_fill(~vm, -1e9), dim=-1)
    wui_cis_only = (p_cis_only * wui_w).sum(dim=-1).numpy()

    # (b) Term 1 + Term 2 (no state trans-RBP)
    out_t12 = model.compose_state_logits(base, vm, wui_w, a_rbp=None)
    wui_t12 = out_t12["wui"].numpy()

    # (c) Full Term 1 + Term 2 + Term 3 across evaluated PolyASite 2.0 tissues
    # CRITICAL: for held-out PolyASite tissues (Spleen, Liver, Lung, B_LCL), use_delta=False (pure zero-shot E(c)!)
    N_sub = len(split_idx)
    pred_ps_wui = np.zeros((N_sub, len(ps_tissues)), dtype=np.float32)
    pred_ps_pau = np.zeros((N_sub, len(ps_tissues), MAX_K), dtype=np.float32)
    for ti in ps_eval_indices:
        tname = ps_tissues[ti]
        tid_t = torch.tensor([ti], device=DEVICE)
        a_t, gl_t = model.get_ps_activity(tid_t, gtex_rbp_z_t, ps_to_gtex_t, use_delta=(tname not in ps_held_set))
        o_t = model.compose_state_logits(
            base, vm, wui_w,
            a_t.cpu().expand(N_sub, -1),
            gl_t.cpu().expand(N_sub),
        )
        pred_ps_wui[:, ti] = o_t["wui"].numpy()
        pred_ps_pau[:, ti, :] = o_t["probs"].numpy()

    ps_eval_mask = np.zeros(len(ps_tissues), dtype=bool)
    ps_eval_mask[ps_eval_indices] = True
    obs_ok = (~np.isnan(ps_wui_sub)) & ps_eval_mask[None, :]
    y_w_flat = ps_wui_sub[obs_ok]
    p_cis_flat = np.broadcast_to(wui_cis_only[:, None], ps_wui_sub.shape)[obs_ok]
    p_t12_flat = np.broadcast_to(wui_t12[:, None], ps_wui_sub.shape)[obs_ok]
    p_full_flat = pred_ps_wui[obs_ok]

    # Per-PAS PAU correlation & KL over all valid (locus, tissue, k)
    pau_true_list, pau_cis_list, pau_t12_list, pau_full_list = [], [], [], []
    kl_cis_list, kl_t12_list, kl_full_list = [], [], []
    p_cis_np = p_cis_only.numpy()
    p_t12_np = out_t12["probs"].numpy()
    vm_np = vm.numpy()
    for li in range(N_sub):
        K = int(vm_np[li].sum())
        for ti in np.flatnonzero(obs_ok[li]):
            pt = ps_pau_sub[li, ti, :K]
            if pt.sum() < 0.9:
                continue
            pt = pt / pt.sum()
            pc = np.clip(p_cis_np[li, :K], 1e-7, 1.0)
            p12 = np.clip(p_t12_np[li, :K], 1e-7, 1.0)
            pf = np.clip(pred_ps_pau[li, ti, :K], 1e-7, 1.0)
            pau_true_list.append(pt); pau_cis_list.append(pc); pau_t12_list.append(p12); pau_full_list.append(pf)
            ent = np.sum(pt * np.log(np.clip(pt, 1e-7, 1.0)))
            kl_cis_list.append(float(ent - np.sum(pt * np.log(pc))))
            kl_t12_list.append(float(ent - np.sum(pt * np.log(p12))))
            kl_full_list.append(float(ent - np.sum(pt * np.log(pf))))

    pt_all = np.concatenate(pau_true_list)
    g2_static_ablation = {
        "n_loci": int(N_sub),
        "n_tissues_evaluated": int(len(ps_eval_indices)),
        "n_locus_tissue_obs": int(obs_ok.sum()),
        "term1_pure_fcis_only": {
            "wui_r": round(float(pearsonr(y_w_flat, p_cis_flat)[0]), 4),
            "wui_rho": round(float(spearmanr(y_w_flat, p_cis_flat)[0]), 4),
            "pau_r": round(float(pearsonr(pt_all, np.concatenate(pau_cis_list))[0]), 4),
            "mean_kl": round(float(np.mean(kl_cis_list)), 4),
        },
        "term1_plus_term2_geo": {
            "wui_r": round(float(pearsonr(y_w_flat, p_t12_flat)[0]), 4),
            "wui_rho": round(float(spearmanr(y_w_flat, p_t12_flat)[0]), 4),
            "pau_r": round(float(pearsonr(pt_all, np.concatenate(pau_t12_list))[0]), 4),
            "mean_kl": round(float(np.mean(kl_t12_list)), 4),
        },
        "full_causal_apa_v2_t123": {
            "wui_r": round(float(pearsonr(y_w_flat, p_full_flat)[0]), 4),
            "wui_rho": round(float(spearmanr(y_w_flat, p_full_flat)[0]), 4),
            "pau_r": round(float(pearsonr(pt_all, np.concatenate(pau_full_list))[0]), 4),
            "mean_kl": round(float(np.mean(kl_full_list)), 4),
        },
    }

    # ---- G2-2A: PolyASite 2.0 v2 Dynamic Contrasts ----
    ps_pairs = [
        ("Brain", "Testis"),
        ("Brain", "Naive_B_cells"),
        ("Brain", "T_cells_CD3"),
        ("Naive_B_cells", "GC_B_cells"),
        ("Naive_B_cells", "Memory_B_cells"),
        ("Naive_B_cells", "Myeloma_CD138"),
        ("Memory_B_cells", "Myeloma_CD138"),
        ("Naive_B_cells", "T_cells_CD3"),
    ]
    if include_heldout_tissues:
        ps_pairs.extend([
            ("Brain", "Spleen"),
            ("Brain", "Liver"),
            ("Brain", "B_LCL"),
            ("Liver", "Spleen"),
            ("Lung", "Spleen"),
            ("Liver", "B_LCL"),
        ])
    ps_dyn = {}
    for tA, tB in ps_pairs:
        if tA in ps_t2i and tB in ps_t2i:
            iA, iB = ps_t2i[tA], ps_t2i[tB]
            ps_dyn[f"{tA}_vs_{tB}"] = eval_contrast_metrics(
                ps_wui_sub[:, iA] - ps_wui_sub[:, iB],
                pred_ps_wui[:, iA] - pred_ps_wui[:, iB],
            )

    # ---- G2-2B: Nat. Commun. 2023 Primary Immune Dynamic PDUI (CD4 Activation & T vs B Lineage!) ----
    im_sub = im_pdui_mat[split_idx]  # (N_sub, 3)
    im_ids = torch.arange(3, device=DEVICE)
    a_im, gl_im = model.get_immune_activity(im_ids, gtex_rbp_z_t[wb_idx], use_delta=True)
    o_im = model.compose_state_logits(
        base, vm, wui_w,
        a_im.cpu().unsqueeze(0).expand(N_sub, -1, -1),
        gl_im.cpu().unsqueeze(0).expand(N_sub, -1),
    )
    pred_im_pdui = model.calibrate_wui_to_pdui(o_im["wui"], "immune").numpy()  # (N_sub, 3)
    im_dyn = {
        "CD4_N_STIM_vs_CD4_NAIVE": eval_contrast_metrics(im_sub[:, 1] - im_sub[:, 0], pred_im_pdui[:, 1] - pred_im_pdui[:, 0]),
        "Naive_CD4T_vs_Naive_B": eval_contrast_metrics(im_sub[:, 0] - im_sub[:, 2], pred_im_pdui[:, 0] - pred_im_pdui[:, 2]),
        "CD4_N_STIM_vs_Naive_B": eval_contrast_metrics(im_sub[:, 1] - im_sub[:, 2], pred_im_pdui[:, 1] - pred_im_pdui[:, 2]),
    }

    # ---- G2-3A: APAatlas GTEx — 44 SEEN TISSUES ONLY (used for val early stopping, ZERO heldout peeking!) ----
    gtex_tissues = meta["gtex_tissues"]
    g_t2i = {t: i for i, t in enumerate(gtex_tissues)}
    gtex_held_set = set(meta["gtex_heldout_6_tissues"])
    seen44_idx = [i for i, t in enumerate(gtex_tissues) if t not in gtex_held_set]
    assert len(seen44_idx) == 44, f"Expected 44 seen GTEx tissues, got {len(seen44_idx)}"
    g_sub = gtex_pdui_mat[split_idx]  # (N_sub, 50)

    # Pure E(c)-only (use_delta=False!) predictions
    a_g_zero, gl_g_zero = model.get_gtex_activity(gtex_rbp_z_t, tissue_ids=None, use_delta=False)
    o_g_zero = model.compose_state_logits(
        base, vm, wui_w,
        a_g_zero.cpu().unsqueeze(0).expand(N_sub, -1, -1),
        gl_g_zero.cpu().unsqueeze(0).expand(N_sub, -1),
    )
    pred_g_zero = model.calibrate_wui_to_pdui(o_g_zero["wui"], "gtex").numpy()

    # Seen-44 pure-E(c) demeaned + within-pair across-gene differential correlations (ZERO held-out tissues!)
    seen44_demeaned_r, seen44_demeaned_rho = compute_within_gene_demeaned_corr(
        g_sub[:, seen44_idx], pred_g_zero[:, seen44_idx]
    )
    seen44_pair_rhos = []
    for tA, tB in SEEN44_EVAL_PAIRS:
        assert tA not in gtex_held_set and tB not in gtex_held_set, f"Held-out tissue leaked into SEEN44_EVAL_PAIRS: {tA}, {tB}"
        if tA in g_t2i and tB in g_t2i:
            iA, iB = g_t2i[tA], g_t2i[tB]
            m_p = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_g_zero[:, iA] - pred_g_zero[:, iB])
            if "rho_all" in m_p:
                seen44_pair_rhos.append(m_p["rho_all"])
    seen44_mean_pair_rho = float(np.mean(seen44_pair_rhos)) if seen44_pair_rhos else 0.0

    # With delta for seen tissues ONLY (heldout tissues ALWAYS zero-shot delta=0!)
    g_ids = torch.arange(len(gtex_tissues), device=DEVICE)
    a_g_full, gl_g_full = model.get_gtex_activity(gtex_rbp_z_t, tissue_ids=g_ids, use_delta=True)
    for ht in gtex_held_set:
        hi = g_t2i[ht]
        a_g_full[hi] = a_g_zero[hi]
        gl_g_full[hi] = gl_g_zero[hi]
    o_g_full = model.compose_state_logits(
        base, vm, wui_w,
        a_g_full.cpu().unsqueeze(0).expand(N_sub, -1, -1),
        gl_g_full.cpu().unsqueeze(0).expand(N_sub, -1),
    )
    pred_g_full = model.calibrate_wui_to_pdui(o_g_full["wui"], "gtex").numpy()

    gtex_1d_seen = {}
    for tA, tB in [
        ("Brain_Cortex", "Whole_Blood"),
        ("Brain_Cerebellum", "Whole_Blood"),
        ("Testis", "Whole_Blood"),
        ("Brain_Cortex", "Testis"),
        ("Brain_Cortex", "Muscle_Skeletal"),
    ]:
        iA, iB = g_t2i[tA], g_t2i[tB]
        gtex_1d_seen[f"{tA}_vs_{tB}"] = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_g_full[:, iA] - pred_g_full[:, iB])

    # STRICT ZERO-LEAKAGE validation selection score (ZERO held-out tissue peeking, ZERO test/QTL peeking!)
    sel_score = (
        0.45 * g2_static_ablation["full_causal_apa_v2_t123"]["wui_r"]
        + 0.20 * max(0.0, seen44_demeaned_rho)
        + 0.20 * max(0.0, seen44_mean_pair_rho)
        + 0.15 * max(0.0, im_dyn["CD4_N_STIM_vs_CD4_NAIVE"].get("rho_all", 0.0))
    )

    out_dict = {
        "split": split_name,
        "val_selection_score": round(sel_score, 5),
        "early_stopping_uses_heldout_tissues": False,
        "g2_1_static_polyasite2_ablation": g2_static_ablation,
        "g2_2a_polyasite2_dynamic_contrasts": ps_dyn,
        "g2_2b_natcomm2023_immune_dynamic": im_dyn,
        "g2_3a_gtex_1d_seen_tissue_dynamic": gtex_1d_seen,
        "g2_3a_seen44_ec_only": {
            "seen44_demeaned_r": round(seen44_demeaned_r, 4),
            "seen44_demeaned_rho": round(seen44_demeaned_rho, 4),
            "seen44_mean_pair_rho": round(seen44_mean_pair_rho, 4),
            "n_eval_pairs": len(seen44_pair_rhos),
        },
    }

    # ---- G2-3B: 2D ZERO-SHOT 6 HELD-OUT GTEx TISSUES (EVALUATED ONCE AT FINAL BLIND TEST ONLY!) ----
    if include_heldout_tissues:
        held_list = list(meta["gtex_heldout_6_tissues"])
        h_idx = [g_t2i[t] for t in held_list]
        yt_h = g_sub[:, h_idx]
        yp_h = pred_g_zero[:, h_idx]
        unseen6_demeaned_r, unseen6_demeaned_rho = compute_within_gene_demeaned_corr(yt_h, yp_h)

        # Exact zero-feature tissue-mean constant benchmark on the 6 held-out tissues
        t_means_emp = np.nanmean(yt_h, axis=0)
        yp_const_emp = np.broadcast_to(t_means_emp[None, :], yt_h.shape)
        const_emp_r, const_emp_rho = compute_within_gene_demeaned_corr(yt_h, yp_const_emp)
        const_tr_r, const_tr_rho = (None, None)
        if gtex_pdui_train_ref is not None:
            t_means_tr = np.nanmean(gtex_pdui_train_ref[:, h_idx], axis=0)
            yp_const_tr = np.broadcast_to(t_means_tr[None, :], yt_h.shape)
            const_tr_r, const_tr_rho = compute_within_gene_demeaned_corr(yt_h, yp_const_tr)

        held_pairs = [
            ("Brain_Frontal_Cortex_BA9", "Spleen"),
            ("Brain_Frontal_Cortex_BA9", "Cells_EBV-transformed_lymphocytes"),
            ("Brain_Frontal_Cortex_BA9", "Liver"),
            ("Brain_Frontal_Cortex_BA9", "Lung"),
            ("Brain_Frontal_Cortex_BA9", "Colon_Transverse"),
            ("Liver", "Spleen"),
            ("Colon_Transverse", "Spleen"),
            ("Lung", "Cells_EBV-transformed_lymphocytes"),
        ]
        gtex_2d_unseen = {}
        unseen_rhos = []
        for tA, tB in held_pairs:
            iA, iB = g_t2i[tA], g_t2i[tB]
            m = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_g_zero[:, iA] - pred_g_zero[:, iB])
            gtex_2d_unseen[f"{tA}_vs_{tB}"] = m
            if "rho_all" in m:
                unseen_rhos.append(m["rho_all"])

        # All 15 pairs among the 6 held-out tissues
        all15_rhos = []
        for a_i in range(len(held_list)):
            for b_i in range(a_i + 1, len(held_list)):
                iA, iB = g_t2i[held_list[a_i]], g_t2i[held_list[b_i]]
                m15 = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_g_zero[:, iA] - pred_g_zero[:, iB])
                if "rho_all" in m15:
                    all15_rhos.append(m15["rho_all"])

        # Strictly non-sibling held-out pairs (Liver, Lung, Spleen, EBV-LCL — excluding Brain/Colon training siblings!)
        ns_idx = [g_t2i[t] for t in NON_SIBLING_HELDOUT_TISSUES]
        yt_ns = g_sub[:, ns_idx]
        yp_ns = pred_g_zero[:, ns_idx]
        ns_dm_r, ns_dm_rho = compute_within_gene_demeaned_corr(yt_ns, yp_ns)
        ns_const_emp = np.broadcast_to(np.nanmean(yt_ns, axis=0)[None, :], yt_ns.shape)
        ns_const_r, ns_const_rho = compute_within_gene_demeaned_corr(yt_ns, ns_const_emp)
        ns_pairs = {}
        ns_pair_rhos = []
        for a_i in range(len(NON_SIBLING_HELDOUT_TISSUES)):
            for b_i in range(a_i + 1, len(NON_SIBLING_HELDOUT_TISSUES)):
                tA, tB = NON_SIBLING_HELDOUT_TISSUES[a_i], NON_SIBLING_HELDOUT_TISSUES[b_i]
                iA, iB = g_t2i[tA], g_t2i[tB]
                m_ns = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_g_zero[:, iA] - pred_g_zero[:, iB])
                ns_pairs[f"{tA}_vs_{tB}"] = m_ns
                if "rho_all" in m_ns:
                    ns_pair_rhos.append(m_ns["rho_all"])

        gl_diag = {}
        for ht in held_list:
            hi = g_t2i[ht]
            gl_diag[ht] = {
                "emp_mean_pdui": round(float(np.nanmean(g_sub[:, hi])), 4),
                "pred_obs_global_len": round(float(gl_g_zero[hi].item()), 4),
            }

        out_dict["g2_3b_gtex_2d_unseen_tissue_zeroshot"] = {
            "demeaned_6heldout_r": round(unseen6_demeaned_r, 4),
            "demeaned_6heldout_rho": round(unseen6_demeaned_rho, 4),
            "demeaned_r": round(unseen6_demeaned_r, 4),
            "demeaned_rho": round(unseen6_demeaned_rho, 4),
            "tissue_mean_const_baseline_r": round(const_emp_r, 4),
            "tissue_mean_const_baseline_rho": round(const_emp_rho, 4),
            "tissue_mean_const_train_ref_r": round(const_tr_r, 4) if const_tr_r is not None else None,
            "tissue_mean_const_train_ref_rho": round(const_tr_rho, 4) if const_tr_rho is not None else None,
            "mean_pair_rho": round(float(np.mean(unseen_rhos)), 4) if unseen_rhos else 0.0,
            "all_15_pairs_mean_rho": round(float(np.mean(all15_rhos)), 4) if all15_rhos else 0.0,
            "global_len_diagnostic": gl_diag,
            "non_sibling_pairs_summary": {
                "tissues": NON_SIBLING_HELDOUT_TISSUES,
                "demeaned_4nonsibling_r": round(ns_dm_r, 4),
                "demeaned_4nonsibling_rho": round(ns_dm_rho, 4),
                "tissue_mean_const_4nonsibling_r": round(ns_const_r, 4),
                "tissue_mean_const_4nonsibling_rho": round(ns_const_rho, 4),
                "mean_pair_rho": round(float(np.mean(ns_pair_rhos)), 4) if ns_pair_rhos else 0.0,
                "pairs": ns_pairs,
            },
            "pairs": gtex_2d_unseen,
        }

    return out_dict


@torch.no_grad()
def evaluate_zeroshot_clean_3aqtl_transfer(
    model: CausalAPAv2Endogenous,
    fcis_model: CisEncoderV2,
    rbp_model: RBPFoundationEncoder1024,
    qtl_dir: Path,
    pack_dir: Path,
    gtex_rbp_z_t: torch.Tensor,
    meta: dict,
    wb_idx: int,
) -> dict:
    """
    Zero-Shot Transfer to `v2_clean` Human Immune 3'aQTL Benchmarks (ZERO 3'aQTL Training Contact!).
    Compares Phase 1 Pure-Cis (`f_cis v2`) vs Phase 2 Full `CausalAPA-v2` (Term1 + Term2 + Matched Immune State Term3)
    on Overall, Top-Q, Core_PAS (45..125), and Far_flank (<45 or >125)!
    STRICTLY a-priori physical_sign = +1.0 (ZERO post-hoc sign flipping!).
    """
    model.eval()
    g_t2i = {t: i for i, t in enumerate(meta["gtex_tissues"])}
    lcl_gtex_idx = g_t2i["Cells_EBV-transformed_lymphocytes"]

    # Precompute immune state activity vectors:
    # - Naive B: NatComm B_NAIVE (state_id = 2)
    # - CD4+ T: NatComm CD4_NAIVE (state_id = 0)
    # - EBV-LCL: 100% Zero-Shot GTEx EBV-LCL E(c) (delta = 0!)
    a_b, gl_b = model.get_immune_activity(torch.tensor([2], device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
    a_t, gl_t = model.get_immune_activity(torch.tensor([0], device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
    a_lcl, gl_lcl = model.get_gtex_activity(gtex_rbp_z_t[lcl_gtex_idx:lcl_gtex_idx + 1], tissue_ids=None, use_delta=False)

    specs = [
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui", a_b, gl_b),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui", a_t, gl_t),
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas", a_lcl, gl_lcl),
    ]

    def _m_vec(pred: np.ndarray, y: np.ndarray) -> dict:
        n = len(y)
        hits_a = (np.sign(pred) == np.sign(y))
        hits = int(hits_a.sum())
        bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
        rho, _ = safe_spearman(y, pred)
        q75 = np.quantile(np.abs(pred), 0.75)
        hc = np.abs(pred) >= q75
        hcn, hch = int(hc.sum()), int(hits_a[hc].sum())
        hc_rho, _ = safe_spearman(y[hc], pred[hc])
        return {
            "n": n, "acc": round(hits / n, 4), "hits": hits, "binom_p": bp, "rho": round(rho, 4),
            "topq_n": hcn, "topq_acc": round(hch / hcn, 4), "topq_rho": round(hc_rho, 4),
        }, hits_a

    def _mcnemar(ha: np.ndarray, hb: np.ndarray) -> dict:
        a_only = int(np.sum(ha & (~hb)))
        b_only = int(np.sum((~ha) & hb))
        nd = a_only + b_only
        p = float(binomtest(min(a_only, b_only), nd, 0.5, alternative="two-sided").pvalue) if nd > 0 else 1.0
        return {"p2_only_wins": a_only, "p1_only_wins": b_only, "mcnemar_p": p}

    out_all = {}
    for tag, qfn, mode, a_st, gl_st in specs:
        df = pd.read_parquet(qtl_dir / qfn)
        with h5py.File(pack_dir / f"qtl_v2clean_{tag}_pack.h5", "r") as hf:
            r1024 = hf["ref_1024_u8"][:]
            a1024 = hf["alt_1024_u8"][:]
            r205 = hf["ref_205_u8"][:]
            a205 = hf["alt_205_u8"][:]
            bio_r = hf["bio_ref"][:]
            bio_a = hf["bio_alt"][:]
            geo_f = hf["geo"][:]
            slices = hf["slices"][:]

        fr = extract_frozen_backbone_features(fcis_model, rbp_model, r205, r1024, batch_size=256, label=f"{tag}_ref")
        fa = extract_frozen_backbone_features(fcis_model, rbp_model, a205, a1024, batch_size=256, label=f"{tag}_alt")

        # Build padded tensors for ref and alt
        coords_flat, wui_w_flat = [], []
        zones = []
        for i in range(len(df)):
            pcs = json.loads(df.iloc[i]["pas_coords_json"])
            ws = json.loads(df.iloc[i]["wui_weights_json"])
            coords_flat.extend(pcs)
            wui_w_flat.extend(ws)
            wr = json.loads(df.iloc[i]["ref_windows_json"])
            wa = json.loads(df.iloc[i]["alt_windows_json"])
            pos_l = [p for sr_, sa_ in zip(wr, wa) if sr_ != sa_ for p, (c1, c2) in enumerate(zip(sr_, sa_)) if c1 != c2]
            zones.append("Core_PAS_45_125" if any(45 <= p <= 125 for p in pos_l) else "Far_flank")
        coords_flat = np.array(coords_flat, dtype=np.int32)
        wui_w_flat = np.array(wui_w_flat, dtype=np.float32)
        zones = np.array(zones)

        pad_r = pad_loci_tensors(slices, fr, geo_f, bio_r, coords_flat, wui_w_flat)
        pad_a = pad_loci_tensors(slices, fa, geo_f, bio_a, coords_flat, wui_w_flat)
        idx_all = np.arange(len(df))
        base_r = compute_base_for_subset(model, pad_r, idx_all)
        base_a = compute_base_for_subset(model, pad_a, idx_all)
        vm = pad_r["valid_mask"]
        wui_w = pad_r["wui_w"]
        N = len(df)

        # (1) Phase 1 Pure-Cis (frozen f_cis v2)
        p_cis_r = F.softmax(pad_r["f_cis"].masked_fill(~vm, -1e9), dim=-1)
        p_cis_a = F.softmax(pad_a["f_cis"].masked_fill(~vm, -1e9), dim=-1)
        # (2) Phase 2 Term1 + Term2 (Endogenous Geometry + 1-kb Context, no state)
        o_12_r = model.compose_state_logits(base_r, vm, wui_w, a_rbp=None)
        o_12_a = model.compose_state_logits(base_a, vm, wui_w, a_rbp=None)
        # (3) Phase 2 Full (Term1 + Term2 + Matched Immune State Term3)
        o_f_r = model.compose_state_logits(base_r, vm, wui_w, a_st.cpu().expand(N, -1), gl_st.cpu().expand(N))
        o_f_a = model.compose_state_logits(base_a, vm, wui_w, a_st.cpu().expand(N, -1), gl_st.cpu().expand(N))

        def _delta(pr_t, pa_t):
            if mode == "wui":
                return ((pa_t * wui_w).sum(dim=-1) - (pr_t * wui_w).sum(dim=-1)).numpy()
            k_arr = df["tx_pas_idx"].values.astype(np.int64)
            return (pa_t[np.arange(N), k_arr] - pr_t[np.arange(N), k_arr]).numpy()

        d_p1 = _delta(p_cis_r, p_cis_a)
        d_t12 = _delta(o_12_r["probs"], o_12_a["probs"])
        d_full = _delta(o_f_r["probs"], o_f_a["probs"])
        y = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)

        m_p1, h_p1 = _m_vec(d_p1, y)
        m_t12, h_t12 = _m_vec(d_t12, y)
        m_full, h_full = _m_vec(d_full, y)

        core_m = zones == "Core_PAS_45_125"
        far_m = zones == "Far_flank"
        chrom_s = df["chrom"].astype(str).values
        tr_c = np.isin(chrom_s, [f"chr{i}" for i in range(1, 18)])
        u1822_c = np.isin(chrom_s, ["chr18", "chr19", "chr20", "chr21", "chr22"])
        b2022_c = np.isin(chrom_s, ["chr20", "chr21", "chr22"])

        def _chr_sub(cmask):
            nc = int(cmask.sum())
            if nc == 0:
                return {"n": 0}
            return {
                "n": nc,
                "p1_fcis_acc": round(float(h_p1[cmask].mean()), 4),
                "p2_full_acc": round(float(h_full[cmask].mean()), 4),
                "p1_rho": round(safe_spearman(y[cmask], d_p1[cmask])[0], 4) if nc >= 5 else None,
                "p2_rho": round(safe_spearman(y[cmask], d_full[cmask])[0], 4) if nc >= 5 else None,
            }

        out_all[tag] = {
            "phase1_pure_fcis": m_p1,
            "phase2_term12_geo": m_t12,
            "phase2_full_immune_state": m_full,
            "mcnemar_p2full_vs_p1fcis": _mcnemar(h_full, h_p1),
            "chrom_train_chr1_17": _chr_sub(tr_c),
            "chrom_unseen_chr18_22": _chr_sub(u1822_c),
            "chrom_blind_chr20_22": _chr_sub(b2022_c),
            "core_pas_45_125": {
                "n": int(core_m.sum()),
                "p1_fcis_acc": round(float(h_p1[core_m].mean()), 4) if core_m.sum() else None,
                "p2_full_acc": round(float(h_full[core_m].mean()), 4) if core_m.sum() else None,
                "p1_rho": round(safe_spearman(y[core_m], d_p1[core_m])[0], 4) if core_m.sum() >= 3 else None,
                "p2_rho": round(safe_spearman(y[core_m], d_full[core_m])[0], 4) if core_m.sum() >= 3 else None,
            },
            "far_flank_outside_45_125": {
                "n": int(far_m.sum()),
                "p1_fcis_acc": round(float(h_p1[far_m].mean()), 4) if far_m.sum() else None,
                "p2_full_acc": round(float(h_full[far_m].mean()), 4) if far_m.sum() else None,
                "p1_rho": round(safe_spearman(y[far_m], d_p1[far_m])[0], 4) if far_m.sum() >= 3 else None,
                "p2_rho": round(safe_spearman(y[far_m], d_full[far_m])[0], 4) if far_m.sum() >= 3 else None,
            },
        }
        ff = out_all[tag]["far_flank_outside_45_125"]
        ff_str = f"{ff['p1_fcis_acc']*100:4.1f}% -> {ff['p2_full_acc']*100:4.1f}%" if ff["p1_fcis_acc"] is not None else "n/a"
        print(
            f"  [Zero-Shot 3'aQTL {tag:<12s}] P1 f_cis: {m_p1['acc']*100:5.1f}% (ρ={m_p1['rho']:+.3f}, TopQ={m_p1['topq_acc']*100:5.1f}%) -> "
            f"P2 Full: {m_full['acc']*100:5.1f}% (ρ={m_full['rho']:+.3f}, TopQ={m_full['topq_acc']*100:5.1f}%) | "
            f"FarFlank({int(far_m.sum())}): {ff_str} | "
            f"McNemar={out_all[tag]['mcnemar_p2full_vs_p1fcis']}",
            flush=True,
        )
    return out_all


def main():
    t0 = time.time()
    torch.manual_seed(20261204)
    np.random.seed(20261204)

    print(f"=== [CausalAPA-v2 Phase 2 (Wave-2 Clean): Endogenous Geometry + Identifiable 126-RBP Axis | device={DEVICE}] ===", flush=True)
    if WORK_ENV:
        pack_dir = WORK_DIR / "phase2_pack"
        qtl_dir = WORK_DIR / "v2_clean"
        fcis_ckpt_path = WORK_DIR / "backbones" / "causal_apa_v2_fcis_v2_best_ema.pt"
        rbp_ckpt_path = WORK_DIR / "backbones" / "rbp126_v3_1024nt_backbone.pt"
        out_dir = WORK_DIR / "phase2_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = out_dir / "causal_apa_v2_phase2_best_ema.pt"
        res_path = out_dir / "phase2_gate2_complete_results.json"
    else:
        pack_dir = ROOT / "data" / "causal_v2" / "phase2_pack"
        qtl_dir = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
        fcis_ckpt_path = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
        rbp_ckpt_path = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
        best_ckpt = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase2_best_ema.pt"
        res_path = ROOT / "results" / "causal_v2_phase2_gate2_results.json"
        best_ckpt.parent.mkdir(parents=True, exist_ok=True)
        res_path.parent.mkdir(parents=True, exist_ok=True)

    meta = json.loads((pack_dir / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    with h5py.File(pack_dir / "phase2_endogenous_loci.h5", "r") as hf:
        u1024 = hf["pas_1024_u8"][:]
        u205 = hf["pas_205_u8"][:]
        bio_flat = hf["pas_bio"][:]
        geo_flat = hf["pas_geo"][:]
        coords_flat = hf["pas_coords"][:]
        wui_w_flat = hf["pas_wui_weights"][:]
        slices = hf["locus_slices"][:]
        locus_split = hf["locus_split"][:]
        ps_obs_locus = hf["ps_obs_locus"][:]
        ps_obs_tissue = hf["ps_obs_tissue"][:]
        ps_obs_wui = hf["ps_obs_wui"][:]
        ps_obs_tpm = hf["ps_obs_tpm"][:]
        ps_obs_pau = hf["ps_obs_pau"][:]
        ps_is_heldout = hf["ps_is_heldout"][:]
        ps_to_gtex_idx = hf["ps_to_gtex_idx"][:]
        gtex_pdui_mat = hf["gtex_pdui_mat"][:]
        gtex_rbp_z = hf["gtex_rbp_z"][:]
        gtex_is_heldout = hf["gtex_is_heldout"][:]
        im_pdui_mat = hf["im_pdui_mat"][:]

    N_loci = len(slices)
    n_ps_t = len(meta["ps_tissues"])
    n_gtex_t = len(meta["gtex_tissues"])
    wb_idx = meta["gtex_tissues"].index("Whole_Blood")
    print(f"  Loaded {N_loci:,} clean loci ({len(u205):,} PAS; 0 Pillar-4 genes) | splits={meta['splits_loci']}", flush=True)

    # Load FROZEN Phase 1 v2 CisEncoderV2 + FROZEN 1,024-nt RBPFoundationEncoder1024 (chr1-17 split verified!)
    ck_fc = torch.load(fcis_ckpt_path, map_location=DEVICE, weights_only=False)
    fcis_frozen = CisEncoderV2(**ck_fc["config"]).to(DEVICE).float().eval()
    fcis_frozen.load_state_dict(ck_fc["model_state_dict"], strict=True)
    for p in fcis_frozen.parameters():
        p.requires_grad_(False)

    ck_rbp = torch.load(rbp_ckpt_path, map_location=DEVICE, weights_only=False)
    rbp_frozen = RBPFoundationEncoder1024(n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])).to(DEVICE).float().eval()
    rbp_frozen.load_state_dict(ck_rbp["model"], strict=True)
    for p in rbp_frozen.parameters():
        p.requires_grad_(False)
    assert list(ck_rbp["rbps"]) == list(meta["rbp_126_names"]), "CRITICAL: RBP-126 ordering mismatch between eCLIP backbone and GTEx Z-score!"
    print("  Verified 126/126 EXACT RBP-name order alignment between RBPFoundationEncoder1024 and GTEx v10 Z-score!", flush=True)

    # Stage 0: Fast GPU extraction of frozen features for all 51,147 PAS sites (~15s on V100S!)
    feats = extract_frozen_backbone_features(fcis_frozen, rbp_frozen, u205, u1024, batch_size=256, label="endogenous_51k")
    del u205, u1024
    gc.collect()

    padded = pad_loci_tensors(slices, feats, geo_flat, bio_flat, coords_flat, wui_w_flat)
    del feats, geo_flat, bio_flat, coords_flat, wui_w_flat
    gc.collect()

    # Build dense PolyASite 2.0 lookup tables (N_loci, 53) & (N_loci, 53, 16) for ultra-fast vectorized training!
    ps_wui_dense = np.full((N_loci, n_ps_t), np.nan, dtype=np.float32)
    ps_tpm_dense = np.zeros((N_loci, n_ps_t), dtype=np.float32)
    ps_pau_dense = np.zeros((N_loci, n_ps_t, MAX_K), dtype=np.float32)
    ps_wui_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_wui
    ps_tpm_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_tpm
    ps_pau_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_pau

    tr_idx = np.flatnonzero(locus_split == 0)
    va_idx = np.flatnonzero(locus_split == 1)
    te_idx = np.flatnonzero(locus_split == 2)
    ps_train_tissues = np.flatnonzero(~ps_is_heldout)       # 49 train PolyASite tissues (excludes Spleen, B_LCL, Liver, Lung!)
    gtex_train_tissues = np.flatnonzero(~gtex_is_heldout)   # 44 train GTEx tissues (excludes 6 heldout!)

    gtex_rbp_z_t = torch.from_numpy(gtex_rbp_z).to(DEVICE)          # (50, 126)
    ps_to_gtex_t = torch.from_numpy(ps_to_gtex_idx).to(DEVICE)      # (53,)
    ps_tr_t_tensor = torch.from_numpy(ps_train_tissues).long().to(DEVICE)
    gtex_tr_t_tensor = torch.from_numpy(gtex_train_tissues).long().to(DEVICE)
    im_ids_tensor = torch.arange(3, device=DEVICE)
    gtex_organ_w = compute_organ_balanced_gtex_weights(meta["gtex_tissues"], gtex_train_tissues).to(DEVICE)  # (44,)
    seen44_cross_organ_pairs = build_cross_organ_seen_pairs(meta["gtex_tissues"], gtex_train_tissues)
    print(f"  44 seen GTEx tissues organ-balanced | {len(seen44_cross_organ_pairs)} cross-organ seen tissue pairs for gene-demeaned diff loss", flush=True)

    # Build Phase 2 CausalAPAv2Endogenous model + EMA
    model_cfg = {
        "n_rbps": 126,
        "d_1kb_in": 1280,
        "d_1kb_bottleneck": 64,
        "d_geo": 128,
        "n_geo_layers": 2,
        "n_heads": 4,
        "dropout": 0.15,
        "n_gtex_tissues": n_gtex_t,
        "n_ps_tissues": n_ps_t,
        "n_im_states": 3,
    }
    model = CausalAPAv2Endogenous(**model_cfg).to(DEVICE).float()
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"  CausalAPAv2Endogenous trainable parameters: {model.count_parameters():,} ({model.count_parameters()/1e6:.3f}M)", flush=True)

    EPOCHS = int(os.environ.get("PHASE2_EPOCHS", "60"))
    BATCH_SIZE = 128
    BASE_LR_TRUNK = 1.2e-3
    BASE_LR_TRANS = 2.5e-3
    MIN_LR = 2e-5
    EMA_DECAY = 0.992
    trunk_prefixes = ("theta_cis", "ctx_1kb", "geo_in", "geo_blocks", "geo_head")
    trunk_params, trans_params = [], []
    for pname, p in model.named_parameters():
        if pname.startswith(trunk_prefixes):
            trunk_params.append(p)
        else:
            trans_params.append(p)
    optimizer = torch.optim.AdamW([
        {"params": trunk_params, "lr": BASE_LR_TRUNK, "weight_decay": 1e-2},
        {"params": trans_params, "lr": BASE_LR_TRANS, "weight_decay": 5e-3},
    ])
    rng = np.random.default_rng(20261204)

    best_score = -1e9
    best_epoch = -1
    history = []

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        # Cosine LR
        prog = (ep - 1) / max(EPOCHS - 1, 1)
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = MIN_LR + (BASE_LR_TRUNK - MIN_LR) * cos_f
        optimizer.param_groups[1]["lr"] = MIN_LR + (BASE_LR_TRANS - MIN_LR) * cos_f

        acc_loss, acc_ps_kl, acc_ps_dyn, acc_gx_dyn, acc_gx_pair, acc_im_dyn = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_steps = 0

        for i in range(0, len(perm), BATCH_SIZE):
            b_idx = perm[i:i + BATCH_SIZE]
            if len(b_idx) < 16:
                continue
            B = len(b_idx)
            b = slice_batch(padded, b_idx)

            optimizer.zero_grad(set_to_none=True)
            base = model.compute_locus_base_terms(
                b["f_cis"], b["f_cis_band"], b["geo"], b["bio"], b["h_1kb"],
                b["rbp_loc"], b["rbp_wid"], b["coords"], b["valid_mask"],
            )

            # ---- (A) PolyASite 2.0 v2 (49 train tissues; 4 heldout masked out!) ----
            a_ps, gl_ps = model.get_ps_activity(ps_tr_t_tensor, gtex_rbp_z_t, ps_to_gtex_t, use_delta=True)
            o_ps = model.compose_state_logits(
                base, b["valid_mask"], b["wui_w"],
                a_ps.unsqueeze(0).expand(B, -1, -1),
                gl_ps.unsqueeze(0).expand(B, -1),
            )
            y_ps_w = torch.from_numpy(ps_wui_dense[b_idx][:, ps_train_tissues]).to(DEVICE)   # (B, 49)
            y_ps_tpm = torch.from_numpy(ps_tpm_dense[b_idx][:, ps_train_tissues]).to(DEVICE) # (B, 49)
            y_ps_pau = torch.from_numpy(ps_pau_dense[b_idx][:, ps_train_tissues]).to(DEVICE) # (B, 49, 16)
            m_ps = ~torch.isnan(y_ps_w)  # (B, 49)

            # Exact K-way KL weighted by log1p(TPM)
            log_p_ps = F.log_softmax(o_ps["logits"], dim=-1)  # (B, 49, 16)
            pt_safe = y_ps_pau.clamp_min(1e-7)
            vm_btk = b["valid_mask"].unsqueeze(1).float()
            kl_bt = (y_ps_pau * (torch.log(pt_safe) - log_p_ps) * vm_btk).sum(dim=-1)  # (B, 49)
            w_tpm = torch.log1p(y_ps_tpm.clamp_min(0.0)) * m_ps.float()
            loss_ps_kl = (kl_bt * w_tpm).sum() / w_tpm.sum().clamp_min(1.0)
            loss_ps_wui = (F.smooth_l1_loss(o_ps["wui"], torch.nan_to_num(y_ps_w, 0.0), reduction="none", beta=0.05) * m_ps.float()).sum() / m_ps.float().sum().clamp_min(1.0)

            cnt_ps = m_ps.float().sum(dim=-1, keepdim=True)  # (B, 1)
            has_dyn_ps = (cnt_ps >= 2.0).float()
            mf_ps = m_ps.float()
            y_ps_0 = torch.nan_to_num(y_ps_w, 0.0) * mf_ps
            y_ps_mean = y_ps_0.sum(dim=-1, keepdim=True) / cnt_ps.clamp_min(1.0)
            p_ps_mean = (o_ps["wui"] * mf_ps).sum(dim=-1, keepdim=True) / cnt_ps.clamp_min(1.0)
            y_ps_dm = (y_ps_0 - y_ps_mean) * mf_ps * has_dyn_ps
            p_ps_dm = (o_ps["wui"] - p_ps_mean) * mf_ps * has_dyn_ps
            loss_ps_dyn = (F.smooth_l1_loss(p_ps_dm, y_ps_dm, reduction="none", beta=0.04) * mf_ps * has_dyn_ps).sum() / (mf_ps * has_dyn_ps).sum().clamp_min(1.0)

            # ---- (B) APAatlas GTEx (44 train tissues; 6 heldout 100% excluded!; organ-balanced + gene-demeaned pair diff!) ----
            a_gx, gl_gx = model.get_gtex_activity(gtex_rbp_z_t[gtex_tr_t_tensor], tissue_ids=gtex_tr_t_tensor, use_delta=True, delta_drop_p=0.50)
            o_gx = model.compose_state_logits(
                base, b["valid_mask"], b["wui_w"],
                a_gx.unsqueeze(0).expand(B, -1, -1),
                gl_gx.unsqueeze(0).expand(B, -1),
            )
            p_gx = model.calibrate_wui_to_pdui(o_gx["wui"], "gtex")  # (B, 44)

            # Pure E(c) (use_delta=False) pass on the 44 seen GTEx tissues -> directly drives zero-shot gamma_rbp & obs_global_len_w!
            # Detach static term1_cis & term2_geo ONLY inside the gene-demeaned pair-correlation branch so
            # Pearson-r gradients train Term-3 (phi_rbp, gamma_rbp, obs_global_len_w) without flattening alpha_cis/term2_geo!
            base_trans = {
                k: (v.detach() if k in ("term1_cis", "term2_geo") else v)
                for k, v in base.items()
            }
            a_gx_ec, gl_gx_ec = model.get_gtex_activity(gtex_rbp_z_t[gtex_tr_t_tensor], tissue_ids=None, use_delta=False)
            o_gx_ec = model.compose_state_logits(
                base_trans, b["valid_mask"], b["wui_w"],
                a_gx_ec.unsqueeze(0).expand(B, -1, -1),
                gl_gx_ec.unsqueeze(0).expand(B, -1),
            )
            p_gx_ec = model.calibrate_wui_to_pdui(o_gx_ec["wui"], "gtex")  # (B, 44)

            o_gx_tr = model.compose_state_logits(
                base_trans, b["valid_mask"], b["wui_w"],
                a_gx.unsqueeze(0).expand(B, -1, -1),
                gl_gx.unsqueeze(0).expand(B, -1),
            )
            p_gx_tr = model.calibrate_wui_to_pdui(o_gx_tr["wui"], "gtex")  # (B, 44)

            y_gx = torch.from_numpy(gtex_pdui_mat[b_idx][:, gtex_train_tissues]).to(DEVICE)
            m_gx = ~torch.isnan(y_gx)
            mf_gx = m_gx.float()
            ow_gx = mf_gx * gtex_organ_w.unsqueeze(0)  # organ-group balanced mask weights!
            y_gx_0 = torch.nan_to_num(y_gx, 0.0) * mf_gx
            loss_gx_stat = (F.smooth_l1_loss(p_gx, y_gx_0, reduction="none", beta=0.05) * ow_gx).sum() / ow_gx.sum().clamp_min(1.0)

            w_sum_gx = ow_gx.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            has_dyn_gx = (mf_gx.sum(dim=-1, keepdim=True) >= 2.0).float()
            y_gx_dm = (y_gx_0 - (y_gx_0 * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dyn_gx
            p_gx_dm = (p_gx - (p_gx * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dyn_gx
            p_gx_ec_dm = (p_gx_ec - (p_gx_ec * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dyn_gx
            loss_gx_dyn = (F.smooth_l1_loss(p_gx_dm, y_gx_dm, reduction="none", beta=0.04) * ow_gx * has_dyn_gx).sum() / (ow_gx * has_dyn_gx).sum().clamp_min(1.0)
            loss_gx_dyn_ec = (F.smooth_l1_loss(p_gx_ec_dm, y_gx_dm, reduction="none", beta=0.04) * ow_gx * has_dyn_gx).sum() / (ow_gx * has_dyn_gx).sum().clamp_min(1.0)

            # Batch-level GENE-DEMEANED tissue-pair differential loss across 48 cross-organ SEEN GTEx tissue pairs!
            p_sel = rng.choice(len(seen44_cross_organ_pairs), size=48, replace=False)
            t1_t = torch.from_numpy(seen44_cross_organ_pairs[p_sel, 0]).long().to(DEVICE)
            t2_t = torch.from_numpy(seen44_cross_organ_pairs[p_sel, 1]).long().to(DEVICE)
            loss_pair_l1_ec, loss_pair_corr_ec = compute_gene_demeaned_pair_loss(p_gx_ec, y_gx, m_gx, t1_t, t2_t)
            loss_pair_l1_d, loss_pair_corr_d = compute_gene_demeaned_pair_loss(p_gx_tr, y_gx, m_gx, t1_t, t2_t)
            loss_gx_pair = 0.65 * (3.0 * loss_pair_l1_ec + 0.35 * loss_pair_corr_ec) + 0.35 * (3.0 * loss_pair_l1_d + 0.35 * loss_pair_corr_d)

            # ---- (C) Nat. Commun. 2023 Primary Immune Dynamic PDUI (CD4_NAIVE, CD4_N_STIM, B_NAIVE) ----
            a_im, gl_im = model.get_immune_activity(im_ids_tensor, gtex_rbp_z_t[wb_idx], use_delta=True)
            o_im = model.compose_state_logits(
                base, b["valid_mask"], b["wui_w"],
                a_im.unsqueeze(0).expand(B, -1, -1),
                gl_im.unsqueeze(0).expand(B, -1),
            )
            p_im = model.calibrate_wui_to_pdui(o_im["wui"], "immune")  # (B, 3)
            y_im = torch.from_numpy(im_pdui_mat[b_idx]).to(DEVICE)
            m_im = ~torch.isnan(y_im)
            mf_im = m_im.float()
            y_im_0 = torch.nan_to_num(y_im, 0.0) * mf_im
            loss_im_stat = (F.smooth_l1_loss(p_im, y_im_0, reduction="none", beta=0.05) * mf_im).sum() / mf_im.sum().clamp_min(1.0)
            m_stim = m_im[:, 1] & m_im[:, 0]
            m_lin = m_im[:, 0] & m_im[:, 2]
            loss_im_stim = (F.smooth_l1_loss(p_im[:, 1] - p_im[:, 0], torch.nan_to_num(y_im[:, 1] - y_im[:, 0], 0.0), reduction="none", beta=0.04) * m_stim.float()).sum() / m_stim.float().sum().clamp_min(1.0)
            loss_im_lin = (F.smooth_l1_loss(p_im[:, 0] - p_im[:, 2], torch.nan_to_num(y_im[:, 0] - y_im[:, 2], 0.0), reduction="none", beta=0.04) * m_lin.float()).sum() / m_lin.float().sum().clamp_min(1.0)
            loss_im_dyn = 0.5 * (loss_im_stim + loss_im_lin)

            # Total loss (organ-balanced GTEx + gene-demeaned cross-organ pair differential loss!)
            total_loss = (
                1.0 * loss_ps_kl
                + 1.0 * loss_ps_wui
                + 5.0 * loss_ps_dyn
                + 0.6 * loss_gx_stat
                + 4.0 * loss_gx_dyn
                + 3.0 * loss_gx_dyn_ec
                + 1.0 * loss_gx_pair
                + 0.5 * loss_im_stat
                + 4.0 * loss_im_dyn
                + model.regularization_loss()
            )
            assert torch.isfinite(total_loss), f"Non-finite total_loss at ep={ep} step={n_steps}!"
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(EMA_DECAY).add_(pc.data, alpha=1.0 - EMA_DECAY)

            acc_loss += float(total_loss.item())
            acc_ps_kl += float(loss_ps_kl.item())
            acc_ps_dyn += float(loss_ps_dyn.item())
            acc_gx_dyn += float(loss_gx_dyn.item())
            acc_gx_pair += float(loss_gx_pair.item())
            acc_im_dyn += float(loss_im_dyn.item())
            n_steps += 1

        if ep in (1, 3, 5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60) or ep == EPOCHS:
            # STRICT ZERO HELDOUT-TISSUE PEEKING: include_heldout_tissues=False on chr18-19 validation!
            val_res = evaluate_split_comprehensive(
                ema_model, padded, va_idx, ps_wui_dense, ps_pau_dense,
                gtex_pdui_mat, im_pdui_mat, gtex_rbp_z_t, ps_to_gtex_t, wb_idx, meta,
                split_name="val", include_heldout_tissues=False,
            )
            assert "g2_3b_gtex_2d_unseen_tissue_zeroshot" not in val_res, "LEAKAGE: held-out tissues evaluated during val!"
            sc = val_res["val_selection_score"]
            imp = sc > best_score
            if imp:
                best_score = sc
                best_epoch = ep
                torch.save({
                    "model_class": "CausalAPAv2Endogenous",
                    "model_state_dict": {k: v.float().cpu() for k, v in ema_model.state_dict().items()},
                    "config": model_cfg,
                    "rbp_126_names": meta["rbp_126_names"],
                    "ps_tissues": meta["ps_tissues"],
                    "gtex_tissues": meta["gtex_tissues"],
                    "gtex_heldout_6_tissues": meta["gtex_heldout_6_tissues"],
                    "immune_states": meta["immune_states"],
                    "best_epoch": ep,
                    "best_val_score": sc,
                    "early_stopping_zero_heldout_tissue_peeking": True,
                    "n_parameters": model.count_parameters(),
                }, best_ckpt)
            st_r = val_res["g2_1_static_polyasite2_ablation"]["full_causal_apa_v2_t123"]["wui_r"]
            s44_dm = val_res["g2_3a_seen44_ec_only"]["seen44_demeaned_rho"]
            s44_pr = val_res["g2_3a_seen44_ec_only"]["seen44_mean_pair_rho"]
            im_rho = val_res["g2_2b_natcomm2023_immune_dynamic"]["CD4_N_STIM_vs_CD4_NAIVE"].get("rho_all", 0.0)
            print(
                f"  [Ep {ep:02d}/{EPOCHS}] loss={acc_loss/n_steps:.4f} (kl={acc_ps_kl/n_steps:.3f} ps_d={acc_ps_dyn/n_steps:.4f} gx_d={acc_gx_dyn/n_steps:.4f} gx_p={acc_gx_pair/n_steps:.3f} im_d={acc_im_dyn/n_steps:.4f}) | "
                f"VAL(chr18-19 seen-only): WUI_r={st_r:.4f} Seen44_dm={s44_dm:+.4f} Seen44_pair={s44_pr:+.4f} CD4Stim_rho={im_rho:+.4f} sel={sc:.4f} ({time.time()-ep_t0:.1f}s) {'*BEST*' if imp else ''}",
                flush=True,
            )
            history.append({
                "epoch": ep,
                "loss": round(acc_loss / n_steps, 5),
                "val_wui_r": st_r,
                "val_seen44_demeaned_rho": s44_dm,
                "val_seen44_mean_pair_rho": s44_pr,
                "val_cd4stim_rho": im_rho,
                "val_sel": sc,
            })

    # =========================================================================
    # FINAL GATE-2 BLIND TEST EVALUATION (chr20-22 + 2D Unseen Tissues evaluated ONCE + 3'aQTL)
    # =========================================================================
    ck_best = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
    best_model = CausalAPAv2Endogenous(**ck_best["config"]).to(DEVICE).float().eval()
    best_model.load_state_dict(ck_best["model_state_dict"], strict=True)

    print(f"\n=== [GATE-2 BLIND TEST EVALUATION (chr20-22, strict float32) | Best EMA ep={ck_best['best_epoch']}] ===", flush=True)
    alpha_cis_learned = float(F.softplus(best_model.theta_cis).item())
    ctx_gate_learned = float(best_model.ctx_1kb_gate.item())
    print(f"  Learned structural gates: alpha_cis={alpha_cis_learned:.4f}, ctx_1kb_gate={ctx_gate_learned:.4f}", flush=True)

    test_res = evaluate_split_comprehensive(
        best_model, padded, te_idx, ps_wui_dense, ps_pau_dense,
        gtex_pdui_mat, im_pdui_mat, gtex_rbp_z_t, ps_to_gtex_t, wb_idx, meta,
        split_name="test_chr20_22", include_heldout_tissues=True, gtex_pdui_train_ref=gtex_pdui_mat[tr_idx],
    )

    # Print crisp Gate-2 tables
    ab = test_res["g2_1_static_polyasite2_ablation"]
    print("\n--- [G2-1] Blind chr20-22 Static Endogenous PolyASite 2.0 v2 Ablation Ladder ---", flush=True)
    for k in ["term1_pure_fcis_only", "term1_plus_term2_geo", "full_causal_apa_v2_t123"]:
        m = ab[k]
        print(f"  {k:<26s}: WUI r={m['wui_r']:.4f} rho={m['wui_rho']:.4f} | PAU r={m['pau_r']:.4f} | KL={m['mean_kl']:.4f}", flush=True)

    print("\n--- [G2-2A] Blind chr20-22 PolyASite 2.0 v2 Dynamic Contrasts (B-Cell Axis & Tissues) ---", flush=True)
    for k, m in test_res["g2_2a_polyasite2_dynamic_contrasts"].items():
        g10 = m.get("ge010", {})
        print(f"  {k:<32s}: all({m.get('n_all',0):3d}) r={m.get('r_all',0):+.4f} rho={m.get('rho_all',0):+.4f} | |Δ|>=0.10({g10.get('n',0):3d}) Acc={g10.get('dir_acc',0)*100:5.1f}% (p={g10.get('binom_p',1):.1e}) rho={g10.get('rho',0):+.4f}", flush=True)

    print("\n--- [G2-2B] Blind chr20-22 Nat. Commun. 2023 Primary Immune Dynamic PDUI ---", flush=True)
    for k, m in test_res["g2_2b_natcomm2023_immune_dynamic"].items():
        g10 = m.get("ge010", {})
        print(f"  {k:<32s}: all({m.get('n_all',0):3d}) r={m.get('r_all',0):+.4f} rho={m.get('rho_all',0):+.4f} | |Δ|>=0.10({g10.get('n',0):3d}) Acc={g10.get('dir_acc',0)*100:5.1f}% (p={g10.get('binom_p',1):.1e}) rho={g10.get('rho',0):+.4f}", flush=True)

    print("\n--- [G2-3A] Blind chr20-22 APAatlas GTEx 1D Seen Tissues ---", flush=True)
    for k, m in test_res["g2_3a_gtex_1d_seen_tissue_dynamic"].items():
        g10 = m.get("ge010", {})
        print(f"  {k:<38s}: all({m.get('n_all',0):3d}) rho={m.get('rho_all',0):+.4f} | |Δ|>=0.10({g10.get('n',0):3d}) Acc={g10.get('dir_acc',0)*100:5.1f}% (p={g10.get('binom_p',1):.1e}) rho={g10.get('rho',0):+.4f}", flush=True)

    u2d = test_res["g2_3b_gtex_2d_unseen_tissue_zeroshot"]
    ns = u2d["non_sibling_pairs_summary"]
    print(f"\n--- [G2-3B] 2D ZERO-SHOT: Unseen chr20-22 Genes x 6 COMPLETELY UNSEEN GTEx Tissues (delta=0, 100% E(c)!) ---", flush=True)
    print(
        f"  Overall demeaned 6-heldout: model r={u2d['demeaned_6heldout_r']:+.4f}, rho={u2d['demeaned_6heldout_rho']:+.4f} "
        f"vs tissue-mean-const r={u2d['tissue_mean_const_baseline_r']:+.4f}, rho={u2d['tissue_mean_const_baseline_rho']:+.4f} | "
        f"mean_pair_rho(8)={u2d['mean_pair_rho']:+.4f}, all15={u2d['all_15_pairs_mean_rho']:+.4f}",
        flush=True,
    )
    print(
        f"  Non-sibling 4 tissues (Liver/Lung/Spleen/EBV-LCL): model demeaned rho={ns['demeaned_4nonsibling_rho']:+.4f} "
        f"vs const rho={ns['tissue_mean_const_4nonsibling_rho']:+.4f} | mean_pair_rho(6)={ns['mean_pair_rho']:+.4f}",
        flush=True,
    )
    for k, m in u2d["pairs"].items():
        g10 = m.get("ge010", {})
        print(f"  {k:<46s}: all({m.get('n_all',0):3d}) rho={m.get('rho_all',0):+.4f} | |Δ|>=0.10({g10.get('n',0):3d}) Acc={g10.get('dir_acc',0)*100:5.1f}% (p={g10.get('binom_p',1):.1e}) rho={g10.get('rho',0):+.4f}", flush=True)

    # ---- G2-4: Zero-Shot Transfer to v2_clean Human Immune 3'aQTLs ----
    print("\n--- [G2-4] ZERO-SHOT TRANSFER TO v2_clean PRIMARY HUMAN IMMUNE 3'aQTLs (ZERO 3'aQTL Training Contact!) ---", flush=True)
    qtl_transfer = evaluate_zeroshot_clean_3aqtl_transfer(
        best_model, fcis_frozen, rbp_frozen, qtl_dir, pack_dir, gtex_rbp_z_t, meta, wb_idx
    )

    # ---- G2-5: Interpretable Learned RBP Causal Slopes gamma_r & Immune State Activity Shifts ----
    rbps = meta["rbp_126_names"]
    cpsf6_i = rbps.index("CPSF6")
    gamma_np = best_model.gamma_rbp.detach().cpu().numpy()
    base_alpha_np = best_model.rbp_base_alpha.detach().cpu().numpy()
    obs_gl_np = best_model.obs_global_len_w.detach().cpu().numpy()
    w_tot_np = (F.softplus(best_model.w_rbp_loc_raw) + F.softplus(best_model.w_rbp_wid_raw)).detach().cpu().numpy()
    eff_gamma = gamma_np * w_tot_np
    top_pos_r = [(rbps[i], round(float(eff_gamma[i]), 4)) for i in np.argsort(-eff_gamma)[:10]]
    top_neg_r = [(rbps[i], round(float(eff_gamma[i]), 4)) for i in np.argsort(eff_gamma)[:10]]
    d_im = best_model.delta_im.weight.detach().cpu().numpy()  # (3, 126): 0=CD4_N, 1=CD4_STIM, 2=B_NAIVE
    stim_shift = (d_im[1] - d_im[0]) * w_tot_np
    top_stim_pos = [(rbps[i], round(float(stim_shift[i]), 4)) for i in np.argsort(-stim_shift)[:8]]
    top_stim_neg = [(rbps[i], round(float(stim_shift[i]), 4)) for i in np.argsort(stim_shift)[:8]]
    rbp_interp = {
        "alpha_cis_learned": round(alpha_cis_learned, 4),
        "ctx_1kb_gate_learned": round(ctx_gate_learned, 4),
        "cpsf6_gamma_rbp": round(float(gamma_np[cpsf6_i]), 6),
        "cpsf6_rbp_base_alpha": round(float(base_alpha_np[cpsf6_i]), 6),
        "cpsf6_obs_global_len_w": round(float(obs_gl_np[cpsf6_i]), 6),
        "top_positive_rbp_expression_slopes": top_pos_r,
        "top_negative_rbp_expression_slopes": top_neg_r,
        "top_cd4_activation_rbp_activity_up": top_stim_pos,
        "top_cd4_activation_rbp_activity_down": top_stim_neg,
    }
    print(
        f"\n--- [G2-5] Top Learned RBP Expression Slopes gamma*w (CPSF6 gamma={gamma_np[cpsf6_i]:+.4f}, base_alpha={base_alpha_np[cpsf6_i]:+.4f}, obs_gl={obs_gl_np[cpsf6_i]:+.4f}) ---\n  +:{top_pos_r[:6]}\n  -:{top_neg_r[:6]}",
        flush=True,
    )

    report = {
        "meta": {
            "phase": "Phase 2 Wave-2 Clean (Zero Held-Out Peeking + Decoupled obs_global_len_w + Gene-Demeaned Cross-Tissue Loss)",
            "trainable_params": int(model.count_parameters()),
            "best_epoch": int(ck_best["best_epoch"]),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "eval_dtype": "strict_float32",
            "post_hoc_sign_flipping": False,
            "early_stopping_zero_heldout_tissue_peeking": True,
            "pillar4_genes_excluded": int(meta["n_pillar4_excluded"]),
            "gtex_6_heldout_tissues": meta["gtex_heldout_6_tissues"],
            "elapsed_s": round(time.time() - t0, 1),
        },
        "training_history": history,
        "gate2_blind_chr20_22": test_res,
        "gate2_zeroshot_v2clean_3aqtl_transfer": qtl_transfer,
        "rbp_interpretability_audit": rbp_interp,
    }
    res_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== PHASE 2 COMPLETE! Saved {res_path} & {best_ckpt} in {report['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
