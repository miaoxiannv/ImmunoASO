#!/usr/bin/env python3
"""
Diagnostic Gate P0-C: GTEx 44-Seen-Tissue Leave-Organ-Out & PDUI Event-Mapping Audit
====================================================================================
Strict zero-leakage diagnostic script evaluating:
  Part 1: Strict Leave-One-Organ-Group-Out (26 organ groups across 44 seen GTEx
          tissues) on chr18-19 dev loci (split == 1), fitting all LOO probes
          strictly on chr1-17 (split == 0) and training organs (groups != g).
          Compares:
            - True LOO baselines & probes:
                * expr_ridge_mean_only (gene-constant tissue-mean scalar; all 7,864 chr1-17 loci)
                * loo_global_len_softmax (true LOO single global-length scalar passed through
                  frozen s_base softmax + calibration; isolates baseline competition susceptibility)
                * diagonal_phi_ridge_loo (true LOO diagonal gamma_r + tissue mean)
                * diagonal_phi_over_glsoftmax_loo (true LOO diagonal gamma_r over loo_global_len_softmax)
                * closedform_mean_plus_lowrank_r2 / r4 (unified Phi + p_base)
                * closedform_glsoftmax_plus_lowrank_r2 / r4 (low-rank RBP residual over loo_global_len_softmax)
                * closedform_lowrank_r2 / r4_trained_exact_only (trained strictly on exact_match chr1-17 loci)
                * nonlinear_lowrank_r2 / r4 (warm-started PyTorch softmax-logit low-rank adapter)
                * tissue_blind_mean_plus_lowrank_r2 / r4 (100% GTEx-blind MPRA
                  CisEncoderV2 + ENCODE eCLIP RBPFoundationEncoder1024)
            - Frozen unified checkpoint in-tissue upper-bound diagnostics
              (checkpoints/causal_v2/immunoaso_unified_best_ema.pt, use_delta=False;
              explicitly marked as in-tissue upper bounds because the checkpoint saw
              all 44 seen tissues during original training), with both fold-standardized
              and default 44-tissue-standardized expression:
                * frozen_global_only
                * frozen_phi_only
                * frozen_both
                * shuffled_expr_null (10-seed expression permutation null)
            - Oracle chr1-17 tissue-mean scalar upper-bound reference (all 7,864 chr1-17 loci).
  Part 2: PDUI <-> PolyASite 2.0 Event-Mapping Quality Audit (lifting hg19 APAatlas
          coordinates from APAatlas_PDUI_polyA_sites.zip strictly across the 44 seen
          tissue files to hg38 via hg19ToHg38.over.chain.gz) across chr1-17 (all 7,864)
          and chr18-19 (all 630), tier stratification of all Part 1 LOO metrics,
          zero-parameter matched-2PAS readout diagnostic, exact-match-only training probe,
          and two-way ANOVA variance decomposition + SVD interaction spectrum on chr18-19.

Zero-Leakage Contract:
  - NEVER touches the 6 held-out GTEx tissues or chr20-22 (split == 2).
  - Modifies NO existing scripts, data files, or checkpoints.
  - Emits strict RFC-8259 JSON (no NaN/Infinity) to results/p0_diagnostics/p0c_gtex_loo.json.
"""

from __future__ import annotations

import argparse
import array
import gc
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

# Prevent OpenBLAS thread-barrier contention on small per-fold linear solves on CPU
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyliftover import LiftOver
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.causal_apa_v2 import CisEncoderV2, ImmunoASOUnified
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

MAX_K = 16

# Exact filename stem mapping for APAatlas_PDUI_polyA_sites.zip -> GTEx v10 names.
# Held-out tissue files are explicitly mapped so we can assert they are NEVER opened.
ZIP_STEM_TO_GTEX = {
    "Adipose_Visceral": "Adipose_Visceral_Omentum",
    "Brain_Anterior_cingulate_cortex": "Brain_Anterior_cingulate_cortex_BA24",
    "Brain_Caudate": "Brain_Caudate_basal_ganglia",
    "Brain_Frontal_Cortex": "Brain_Frontal_Cortex_BA9",
    "Brain_Nucleus_accumbens": "Brain_Nucleus_accumbens_basal_ganglia",
    "Brain_Putamen": "Brain_Putamen_basal_ganglia",
    "Brain_Spinal_cord": "Brain_Spinal_cord_cervical_c-1",
    "Cells_EBV_transformed_lymphocytes": "Cells_EBV-transformed_lymphocytes",
    "Cells_Transformed_fibroblasts": "Cells_Cultured_fibroblasts",
    "Skin_Not_Sun_Exposed": "Skin_Not_Sun_Exposed_Suprapubic",
    "Skin_Sun_Exposed": "Skin_Sun_Exposed_Lower_leg",
}


def gtex_organ_group(name: str) -> str:
    """Exact organ-grouping prefix rule matching train/causal_v2/train_immunoaso_unified.py."""
    for pref in ("Brain_", "Artery_", "Esophagus_", "Adipose_", "Heart_", "Skin_", "Colon_", "Cells_"):
        if name.startswith(pref):
            return pref.rstrip("_")
    return name


def sanitize_json(obj):
    """Recursively convert NumPy/PyTorch scalars and guard against NaN/Infinity for RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    r = float(pearsonr(a, b)[0])
    return 0.0 if not math.isfinite(r) else r


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    r = float(spearmanr(a, b)[0])
    return 0.0 if not math.isfinite(r) else r


def compute_within_gene_demeaned_corr(yt_mat: np.ndarray, yp_mat: np.ndarray) -> tuple[float, float]:
    """Exact within-gene demeaned Pearson r and Spearman rho matching train_immunoaso_unified.py."""
    valid = (~np.isnan(yt_mat)) & (~np.isnan(yp_mat))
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
    return safe_pearson(yt_v, yp_v), safe_spearman(yt_v, yp_v)


def fit_two_way_additive_als(
    Y: np.ndarray,
    col_weights: np.ndarray | None = None,
    n_iter: int = 80,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact alternating least squares for unbalanced two-way additive model:
        Y_{i,t} ~ mu + a_i + b_t
    with weighted zero-mean constraint sum_t w_t b_t = 0.
    Returns (mu, a_gene (N,), b_tissue (T,), residuals (N, T) with NaN on missing entries).
    """
    N, T = Y.shape
    M = ~np.isnan(Y)
    w = np.ones(T, dtype=np.float64) if col_weights is None else np.asarray(col_weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    W_mat = M.astype(np.float64) * w[None, :]
    Y0 = np.where(M, Y.astype(np.float64), 0.0)

    row_w_sum = np.maximum(W_mat.sum(axis=1, keepdims=True), 1e-12)
    col_n_sum = np.maximum(M.sum(axis=0, keepdims=True).astype(np.float64), 1e-12)

    a = np.zeros((N, 1), dtype=np.float64)
    b = np.zeros((1, T), dtype=np.float64)
    for _ in range(n_iter):
        a = ((Y0 - b) * W_mat).sum(axis=1, keepdims=True) / row_w_sum
        b_raw = ((Y0 - a) * M).sum(axis=0, keepdims=True) / col_n_sum
        b = b_raw - float(np.sum(b_raw[0] * w))

    obs_rows = M.sum(axis=1) > 0
    mu = float(a[obs_rows, 0].mean()) if obs_rows.any() else 0.0
    a_c = a[:, 0] - mu
    b_c = b[0]
    res = np.where(M, Y.astype(np.float64) - (mu + a_c[:, None] + b_c[None, :]), np.nan)
    return mu, a_c, b_c, res


def compute_double_centered_corr(yt_mat: np.ndarray, yp_mat: np.ndarray) -> tuple[float, float]:
    """Correlate double-centered (gene + tissue additive effects removed) interaction residuals."""
    mask = (~np.isnan(yt_mat)) & (~np.isnan(yp_mat))
    if mask.sum() < 20:
        return 0.0, 0.0
    yt_m = np.where(mask, yt_mat.astype(np.float64), np.nan)
    yp_m = np.where(mask, yp_mat.astype(np.float64), np.nan)
    _, _, _, rt = fit_two_way_additive_als(yt_m, n_iter=60)
    _, _, _, rp = fit_two_way_additive_als(yp_m, n_iter=60)
    v_t = rt[mask]
    v_p = rp[mask]
    return safe_pearson(v_t, v_p), safe_spearman(v_t, v_p)


def compute_anova_and_svd(Y: np.ndarray, label: str) -> dict:
    """Two-way ANOVA variance decomposition + SVD interaction spectrum on observed GTEx PDUI."""
    M = ~np.isnan(Y)
    valid_rows = M.sum(axis=1) >= 2
    Y_sub = Y[valid_rows].astype(np.float64)
    M_sub = ~np.isnan(Y_sub)
    n_loci, n_tissues = Y_sub.shape
    n_obs = int(M_sub.sum())
    if n_loci < 3 or n_obs < 10:
        return {"label": label, "n_loci": int(n_loci), "n_obs": n_obs}

    obs = Y_sub[M_sub]
    mu0 = float(obs.mean())
    ss_tot = float(((obs - mu0) ** 2).sum())
    if ss_tot < 1e-12:
        return {"label": label, "n_loci": int(n_loci), "n_obs": n_obs}

    g_mean = np.nanmean(Y_sub, axis=1, keepdims=True)
    ss_res_gene = float(((Y_sub - g_mean)[M_sub] ** 2).sum())
    r2_gene = 1.0 - ss_res_gene / ss_tot

    t_mean = np.nanmean(Y_sub, axis=0, keepdims=True)
    ss_res_tis = float(((Y_sub - t_mean)[M_sub] ** 2).sum())
    r2_tis = 1.0 - ss_res_tis / ss_tot

    _, _, _, res_add = fit_two_way_additive_als(Y_sub, col_weights=None, n_iter=100)
    ss_res_add = float((res_add[M_sub] ** 2).sum())
    r2_add = 1.0 - ss_res_add / ss_tot
    r2_int = ss_res_add / ss_tot

    within_gene_tis = (ss_res_gene - ss_res_add) / max(ss_res_gene, 1e-12)
    within_gene_int = ss_res_add / max(ss_res_gene, 1e-12)

    E = np.where(M_sub, res_add, 0.0)
    sv = np.linalg.svd(E, compute_uv=False)
    sv_sq = sv ** 2
    sv_tot = float(sv_sq.sum())
    cumvar = {}
    for k in (1, 2, 3, 4, 6, 8, 12):
        cumvar[f"rank_{k}"] = round(float(sv_sq[: min(k, len(sv_sq))].sum() / max(sv_tot, 1e-12)), 4)

    return {
        "label": label,
        "n_loci": int(n_loci),
        "n_tissues": int(n_tissues),
        "n_obs": n_obs,
        "missing_rate": round(float(1.0 - n_obs / max(n_loci * n_tissues, 1)), 4),
        "total_variance_r2": {
            "gene_main_only": round(r2_gene, 4),
            "tissue_main_only": round(r2_tis, 4),
            "gene_plus_tissue_additive": round(r2_add, 4),
            "incremental_tissue_given_gene": round(r2_add - r2_gene, 4),
            "gene_x_tissue_interaction": round(r2_int, 4),
        },
        "within_gene_variance_share": {
            "tissue_main_effect": round(within_gene_tis, 4),
            "gene_x_tissue_interaction": round(within_gene_int, 4),
        },
        "interaction_svd_cumvar": cumvar,
    }


def organ_balanced_weights(organ_groups: list[str]) -> np.ndarray:
    """Inverse organ-group-size weights normalized to mean 1.0."""
    counts: dict[str, int] = {}
    for o in organ_groups:
        counts[o] = counts.get(o, 0) + 1
    w = np.array([1.0 / counts[o] for o in organ_groups], dtype=np.float64)
    return w / w.mean()


def fit_weighted_ridge_nested_organ_loo(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    organs_tr: list[str],
    alphas: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
) -> tuple[float, np.ndarray, float, float]:
    """
    Weighted ridge regression with unpenalized intercept and nested inner
    leave-one-organ-group-out CV strictly inside training tissues.
    Returns (intercept, coef (D,), best_alpha, inner_loo_mse).
    """
    n, d = X_tr.shape
    w = organ_balanced_weights(organs_tr)
    uniq_orgs = sorted(set(organs_tr))
    org_arr = np.array(organs_tr)
    I_d = np.eye(d, dtype=np.float64)

    def _solve(Xm, ym, wm, alpha):
        w_sum = wm.sum()
        x_mu = (Xm * wm[:, None]).sum(axis=0) / w_sum
        y_mu = float((ym * wm).sum() / w_sum)
        Xc = Xm - x_mu[None, :]
        yc = ym - y_mu
        sw = np.sqrt(wm)
        Xw = Xc * sw[:, None]
        yw = yc * sw
        if Xm.shape[0] <= d:
            K = Xw @ Xw.T
            K[np.diag_indices_from(K)] += alpha
            coef = Xw.T @ np.linalg.solve(K, yw)
        else:
            A = Xw.T @ Xw + alpha * I_d
            coef = np.linalg.solve(A, Xw.T @ yw)
        inter = y_mu - float(x_mu @ coef)
        return inter, coef

    best_alpha = alphas[0]
    best_mse = float("inf")
    for alpha in alphas:
        sq_errs = []
        for o in uniq_orgs:
            ho = org_arr == o
            tr = ~ho
            if tr.sum() < 3:
                continue
            b0, b = _solve(X_tr[tr], y_tr[tr], organ_balanced_weights([organs_tr[i] for i in np.flatnonzero(tr)]), alpha)
            pred_ho = b0 + X_tr[ho] @ b
            sq_errs.append(float(np.mean((pred_ho - y_tr[ho]) ** 2)))
        mse = float(np.mean(sq_errs)) if sq_errs else float("inf")
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)

    inter_f, coef_f = _solve(X_tr, y_tr, w, best_alpha)
    return inter_f, coef_f, best_alpha, best_mse


def _fast_masked_spearman_boot(A: np.ndarray, B: np.ndarray, min_valid: int = 10) -> np.ndarray:
    """Fast C-vectorized Spearman for bootstrap replicates (point estimates use exact rankdata)."""
    mask = np.isfinite(A) & np.isfinite(B)
    cnt = mask.sum(axis=0)
    N, P = A.shape
    out = np.full(P, np.nan, dtype=np.float64)
    A0 = np.where(mask, A, 0.0)
    B0 = np.where(mask, B, 0.0)
    cnt_f = np.maximum(cnt, 1).astype(np.float64)
    ma = A0.sum(axis=0) / cnt_f
    mb = B0.sum(axis=0) / cnt_f
    va = ((A0 - ma[None, :]) ** 2 * mask).sum(axis=0) / cnt_f
    vb = ((B0 - mb[None, :]) ** 2 * mask).sum(axis=0) / cnt_f
    valid_true = (cnt >= min_valid) & (va > 1e-20)
    out[valid_true & (vb <= 1e-20)] = 0.0
    act = np.flatnonzero(valid_true & (vb > 1e-20))
    if len(act) == 0:
        return out
    m_a = mask[:, act]
    k_a = cnt[act].astype(np.float64)
    # Single-pass C-vectorized quicksort rank (NaNs sent to +inf, masked out after ranking)
    Aa = np.where(m_a, A[:, act].astype(np.float32), np.float32(np.inf))
    Ba = np.where(m_a, B[:, act].astype(np.float32), np.float32(np.inf))
    ia = np.argsort(Aa, axis=0)
    ib = np.argsort(Ba, axis=0)
    cols = np.arange(len(act))[None, :]
    rows = np.arange(N, dtype=np.float32)[:, None]
    ra = np.empty((N, len(act)), dtype=np.float32)
    rb = np.empty((N, len(act)), dtype=np.float32)
    ra[ia, cols] = rows
    rb[ib, cols] = rows
    # For valid entries, ranks are 0..k-1 so exact mean is (k-1)/2
    mu_r = 0.5 * (k_a - 1.0)
    ca = np.where(m_a, ra.astype(np.float64) - mu_r[None, :], 0.0)
    cb = np.where(m_a, rb.astype(np.float64) - mu_r[None, :], 0.0)
    num = (ca * cb).sum(axis=0)
    den = np.sqrt((ca ** 2).sum(axis=0) * (cb ** 2).sum(axis=0))
    out[act] = np.clip(np.where(den > 1e-12, num / den, 0.0), -1.0, 1.0)
    return out


def vectorized_masked_spearman(A: np.ndarray, B: np.ndarray, min_valid: int = 10, chunk_cols: int = 64) -> np.ndarray:
    """Memory-frugal vectorized Spearman correlation per column for (N, P) arrays with NaNs."""
    N, P = A.shape
    out = np.full(P, np.nan, dtype=np.float64)
    for c0 in range(0, P, chunk_cols):
        c1 = min(P, c0 + chunk_cols)
        Ac = A[:, c0:c1]
        Bc = B[:, c0:c1]
        mask = np.isfinite(Ac) & np.isfinite(Bc)
        cnt = mask.sum(axis=0)
        A_m = np.where(mask, Ac, np.nan)
        B_m = np.where(mask, Bc, np.nan)

        with np.errstate(all="ignore"):
            mu_a = np.nanmean(A_m, axis=0)
            mu_b = np.nanmean(B_m, axis=0)
            da = np.where(mask, A_m - mu_a[None, :], 0.0)
            db = np.where(mask, B_m - mu_b[None, :], 0.0)
            std_a = np.sqrt((da ** 2).sum(axis=0) / np.maximum(cnt, 1))
            std_b = np.sqrt((db ** 2).sum(axis=0) / np.maximum(cnt, 1))

        valid_true = (cnt >= min_valid) & (std_a > 1e-12)
        oc = np.full(c1 - c0, np.nan, dtype=np.float64)
        oc[valid_true & (std_b <= 1e-12)] = 0.0

        active = np.flatnonzero(valid_true & (std_b > 1e-12))
        if len(active) > 0:
            Ra = rankdata(A_m[:, active], axis=0, nan_policy="omit")
            Rb = rankdata(B_m[:, active], axis=0, nan_policy="omit")
            m_act = mask[:, active]
            cnt_act = m_act.sum(axis=0).astype(np.float64)
            Ra0 = np.where(m_act, Ra, 0.0)
            Rb0 = np.where(m_act, Rb, 0.0)
            ma = Ra0.sum(axis=0) / cnt_act
            mb = Rb0.sum(axis=0) / cnt_act
            ca = np.where(m_act, Ra0 - ma[None, :], 0.0)
            cb = np.where(m_act, Rb0 - mb[None, :], 0.0)
            num = (ca * cb).sum(axis=0)
            den = np.sqrt((ca ** 2).sum(axis=0) * (cb ** 2).sum(axis=0))
            rho = np.where(den > 1e-12, num / den, 0.0)
            oc[active] = np.clip(rho, -1.0, 1.0)
        out[c0:c1] = oc
    return out


def evaluate_prediction_matrix(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    seen_tissues: list[str],
    organ_groups: list[str],
    boot_organ_reps: int = 500,
    boot_2way_reps: int = 200,
    min_pair_genes: int = 10,
    seed: int = 20261205,
) -> dict:
    """Complete P0-C evaluation suite on a (N_loci, 44) prediction matrix."""
    N, T = Y_true.shape
    assert T == len(seen_tissues) == len(organ_groups)
    nonbrain_cols = np.array([i for i, o in enumerate(organ_groups) if o != "Brain"], dtype=np.int64)

    dm_r_all, dm_rho_all = compute_within_gene_demeaned_corr(Y_true, Y_pred)
    dm_r_nb, dm_rho_nb = compute_within_gene_demeaned_corr(Y_true[:, nonbrain_cols], Y_pred[:, nonbrain_cols])
    dc_r_all, dc_rho_all = compute_double_centered_corr(Y_true, Y_pred)
    dc_r_nb, dc_rho_nb = compute_double_centered_corr(Y_true[:, nonbrain_cols], Y_pred[:, nonbrain_cols])

    mask_all = (~np.isnan(Y_true)) & (~np.isnan(Y_pred))
    _, _, b_true, _ = fit_two_way_additive_als(np.where(mask_all, Y_true, np.nan), n_iter=60)
    _, _, b_pred, _ = fit_two_way_additive_als(np.where(mask_all, Y_pred, np.nan), n_iter=60)
    t_mean_rho_44 = safe_spearman(b_true, b_pred)
    t_mean_r_44 = safe_pearson(b_true, b_pred)

    uniq_orgs = sorted(set(organ_groups))
    org_to_cols = {o: np.array([i for i, og in enumerate(organ_groups) if og == o], dtype=np.int64) for o in uniq_orgs}
    org_true = np.array([float(np.mean(b_true[org_to_cols[o]])) for o in uniq_orgs])
    org_pred = np.array([float(np.mean(b_pred[org_to_cols[o]])) for o in uniq_orgs])
    org_mean_rho_26 = safe_spearman(org_true, org_pred)
    org_mean_r_26 = safe_pearson(org_true, org_pred)

    pair_i, pair_j, pair_is_nb, pair_is_bvb = [], [], [], []
    for i in range(T):
        for j in range(i + 1, T):
            if organ_groups[i] != organ_groups[j]:
                pair_i.append(i)
                pair_j.append(j)
                is_nb = (organ_groups[i] != "Brain") and (organ_groups[j] != "Brain")
                pair_is_nb.append(is_nb)
                pair_is_bvb.append((organ_groups[i] == "Brain") != (organ_groups[j] == "Brain"))
    pair_i = np.array(pair_i, dtype=np.int64)
    pair_j = np.array(pair_j, dtype=np.int64)
    pair_is_nb = np.array(pair_is_nb, dtype=bool)
    pair_is_bvb = np.array(pair_is_bvb, dtype=bool)
    P = len(pair_i)

    diff_true = Y_true[:, pair_i] - Y_true[:, pair_j]
    diff_pred = Y_pred[:, pair_i] - Y_pred[:, pair_j]
    pair_mask = np.isfinite(diff_true) & np.isfinite(diff_pred)
    pair_cnt = pair_mask.sum(axis=0)
    valid_pair = pair_cnt >= min_pair_genes

    with np.errstate(all="ignore"):
        true_mean_off = np.where(valid_pair, np.nanmean(np.where(pair_mask, diff_true, np.nan), axis=0), np.nan)
        pred_mean_off = np.where(valid_pair, np.nanmean(np.where(pair_mask, diff_pred, np.nan), axis=0), np.nan)

    pair_rhos = vectorized_masked_spearman(diff_true, diff_pred, min_valid=min_pair_genes)

    rho_mat = np.full((T, T), np.nan, dtype=np.float64)
    off_err_mat = np.full((T, T), np.nan, dtype=np.float64)
    for k in range(P):
        i, j = int(pair_i[k]), int(pair_j[k])
        rho_mat[i, j] = rho_mat[j, i] = pair_rhos[k]
        if valid_pair[k]:
            err_k = abs(float(pred_mean_off[k] - true_mean_off[k]))
            off_err_mat[i, j] = off_err_mat[j, i] = err_k

    pred_is_gene_const = bool(np.nanmax(np.nanstd(np.where(pair_mask, diff_pred, np.nan), axis=0)) < 1e-12) if valid_pair.any() else True

    rng = np.random.default_rng(seed)
    nb_orgs = [o for o in uniq_orgs if o != "Brain"]
    org_ids_per_t = np.array([uniq_orgs.index(o) for o in organ_groups], dtype=np.int64)
    n_orgs = len(uniq_orgs)

    def _organ_cluster_ci(org_pool: list[str], mat: np.ndarray, subset_mode: str = "all") -> list[float] | None:
        G = len(org_pool)
        if G < 2 or boot_organ_reps <= 0:
            return None
        pool_cols = [org_to_cols[o] for o in org_pool]
        is_brain_org = [o == "Brain" for o in org_pool]
        blk_sum = np.zeros((G, G), dtype=np.float64)
        blk_cnt = np.zeros((G, G), dtype=np.float64)
        for a in range(G):
            for b in range(a + 1, G):
                if subset_mode == "brain_vs_nonbrain" and (is_brain_org[a] == is_brain_org[b]):
                    continue
                sub = mat[np.ix_(pool_cols[a], pool_cols[b])]
                ok = np.isfinite(sub)
                if ok.any():
                    blk_sum[a, b] = blk_sum[b, a] = float(sub[ok].sum())
                    blk_cnt[a, b] = blk_cnt[b, a] = float(ok.sum())
        vals = []
        tri = np.triu(np.ones((G, G), dtype=bool), k=1)
        for _ in range(boot_organ_reps):
            draw = rng.integers(0, G, size=G)
            S_sub = blk_sum[np.ix_(draw, draw)]
            C_sub = blk_cnt[np.ix_(draw, draw)]
            m_b = tri & (draw[:, None] != draw[None, :])
            tot_c = float(C_sub[m_b].sum())
            if tot_c > 0:
                vals.append(float(S_sub[m_b].sum() / tot_c))
        if len(vals) < 10:
            return None
        lo, hi = np.quantile(vals, [0.025, 0.975])
        return [round(float(lo), 4), round(float(hi), 4)]

    b2_all, b2_nb, b2_bvb = [], [], []
    if boot_2way_reps > 0 and N >= min_pair_genes:
        if pred_is_gene_const:
            b2_all = [0.0] * boot_2way_reps
            b2_nb = [0.0] * boot_2way_reps
            b2_bvb = [0.0] * boot_2way_reps
        else:
            p_oa = org_ids_per_t[pair_i]
            p_ob = org_ids_per_t[pair_j]
            org_pair_to_ks: dict[tuple[int, int], np.ndarray] = {}
            for a in range(n_orgs):
                for b in range(a + 1, n_orgs):
                    ks = np.flatnonzero(((p_oa == a) & (p_ob == b)) | ((p_oa == b) & (p_ob == a)))
                    if len(ks) > 0:
                        org_pair_to_ks[(a, b)] = ks
            brain_oid = uniq_orgs.index("Brain") if "Brain" in uniq_orgs else -1
            nb_oids = [i for i in range(n_orgs) if i != brain_oid]

            for _ in range(boot_2way_reps):
                g_draw = rng.integers(0, N, size=N)
                rhos_g = _fast_masked_spearman_boot(diff_true[g_draw], diff_pred[g_draw], min_valid=min_pair_genes)
                o_draw = rng.integers(0, n_orgs, size=n_orgs)
                s_all, c_all, s_bvb, c_bvb = 0.0, 0, 0.0, 0
                for u in range(n_orgs):
                    ou = int(o_draw[u])
                    for v in range(u + 1, n_orgs):
                        ov = int(o_draw[v])
                        if ou == ov:
                            continue
                        key = (ou, ov) if ou < ov else (ov, ou)
                        ks = org_pair_to_ks.get(key)
                        if ks is None:
                            continue
                        rv = rhos_g[ks]
                        ok = np.isfinite(rv)
                        if ok.any():
                            sv = float(rv[ok].sum())
                            cv = int(ok.sum())
                            s_all += sv
                            c_all += cv
                            if (ou == brain_oid) != (ov == brain_oid):
                                s_bvb += sv
                                c_bvb += cv
                if c_all > 0:
                    b2_all.append(s_all / c_all)
                if c_bvb > 0:
                    b2_bvb.append(s_bvb / c_bvb)

                o_draw_nb = rng.choice(nb_oids, size=len(nb_oids), replace=True)
                s_nb, c_nb = 0.0, 0
                for u in range(len(nb_oids)):
                    ou = int(o_draw_nb[u])
                    for v in range(u + 1, len(nb_oids)):
                        ov = int(o_draw_nb[v])
                        if ou == ov:
                            continue
                        key = (ou, ov) if ou < ov else (ov, ou)
                        ks = org_pair_to_ks.get(key)
                        if ks is None:
                            continue
                        rv = rhos_g[ks]
                        ok = np.isfinite(rv)
                        if ok.any():
                            s_nb += float(rv[ok].sum())
                            c_nb += int(ok.sum())
                if c_nb > 0:
                    b2_nb.append(s_nb / c_nb)

    def _summarize_pair_subset(mask_p: np.ndarray, org_pool: list[str], subset_mode: str, b2_vals: list[float]) -> dict:
        sel = mask_p & valid_pair
        n_p = int(sel.sum())
        if n_p == 0:
            return {"n_pairs": 0}
        to = true_mean_off[sel]
        po = pred_mean_off[sel]
        mae = float(np.abs(po - to).mean())
        off_r = safe_pearson(to, po)
        off_rho = safe_spearman(to, po)

        nz = np.abs(to) > 1e-12
        dir_all = float((np.sign(po[nz]) == np.sign(to[nz])).mean()) if nz.any() else 0.0
        ge01 = np.abs(to) >= 0.01
        dir_ge01 = float((np.sign(po[ge01]) == np.sign(to[ge01])).mean()) if ge01.any() else None

        rv = pair_rhos[sel]
        rv_ok = rv[np.isfinite(rv)]
        res_mean = float(rv_ok.mean()) if len(rv_ok) else 0.0
        res_med = float(np.median(rv_ok)) if len(rv_ok) else 0.0
        res_pos = float((rv_ok > 0.0).mean()) if len(rv_ok) else 0.0

        ci_org_rho = _organ_cluster_ci(org_pool, rho_mat, subset_mode=subset_mode)
        ci_org_mae = _organ_cluster_ci(org_pool, off_err_mat, subset_mode=subset_mode)
        ci_2way = None
        if len(b2_vals) >= 10:
            lo2, hi2 = np.quantile(b2_vals, [0.025, 0.975])
            ci_2way = [round(float(lo2), 4), round(float(hi2), 4)]

        return {
            "n_pairs": n_p,
            "mean_offset_mae": round(mae, 5),
            "mean_offset_mae_organ_ci95": ci_org_mae,
            "mean_offset_pearson_r": round(off_r, 4),
            "mean_offset_spearman_rho": round(off_rho, 4),
            "mean_dir_acc_all": round(dir_all, 4),
            "mean_dir_acc_abs_ge_001": round(dir_ge01, 4) if dir_ge01 is not None else None,
            "n_pairs_abs_ge_001": int(ge01.sum()),
            "gene_residual_mean_spearman_rho": round(res_mean, 4),
            "gene_residual_median_spearman_rho": round(res_med, 4),
            "gene_residual_frac_positive": round(res_pos, 4),
            "gene_residual_organ_cluster_ci95": ci_org_rho,
            "gene_residual_2way_cluster_ci95": ci_2way,
        }

    return {
        "n_loci": int(N),
        "n_obs": int(mask_all.sum()),
        "pooled_within_gene_demeaned_all44_r": round(dm_r_all, 4),
        "pooled_within_gene_demeaned_all44_rho": round(dm_rho_all, 4),
        "pooled_within_gene_demeaned_nonbrain32_r": round(dm_r_nb, 4),
        "pooled_within_gene_demeaned_nonbrain32_rho": round(dm_rho_nb, 4),
        "double_centered_interaction_all44_r": round(dc_r_all, 4),
        "double_centered_interaction_all44_rho": round(dc_rho_all, 4),
        "double_centered_interaction_nonbrain32_r": round(dc_r_nb, 4),
        "double_centered_interaction_nonbrain32_rho": round(dc_rho_nb, 4),
        "tissue_mean_44_pearson_r": round(t_mean_r_44, 4),
        "tissue_mean_44_spearman_rho": round(t_mean_rho_44, 4),
        "organ_mean_26_pearson_r": round(org_mean_r_26, 4),
        "organ_mean_26_spearman_rho": round(org_mean_rho_26, 4),
        "cross_organ_pairs_all": _summarize_pair_subset(np.ones(P, dtype=bool), uniq_orgs, "all", b2_all),
        "cross_organ_pairs_nonbrain": _summarize_pair_subset(pair_is_nb, nb_orgs, "all", b2_nb),
        "cross_organ_pairs_brain_vs_nonbrain": _summarize_pair_subset(pair_is_bvb, uniq_orgs, "brain_vs_nonbrain", b2_bvb),
    }


def extract_or_load_backbone_features(
    loci_idx: np.ndarray,
    h5_path: Path,
    unified_ckpt_path: Path,
    fcis_ckpt_path: Path,
    rbp_ckpt_path: Path,
    cache_path: Path | None,
    batch_size_rbp: int = 64,
    batch_size_cis: int = 256,
) -> dict[str, np.ndarray]:
    """Extract frozen RBP126, ImmunoASOUnified base terms, and pure-MPRA CisEncoderV2 features in strict fp32."""
    if cache_path is not None and cache_path.exists():
        print(f"  [Cache HIT] Loading precomputed strict-fp32 backbone features from {cache_path}", flush=True)
        loaded = dict(np.load(cache_path))
        if np.array_equal(loaded["loci_idx"], loci_idx):
            return loaded
        print("  [Cache MISMATCH] loci_idx differs; recomputing...", flush=True)

    t0 = time.time()
    with h5py.File(h5_path, "r") as hf:
        locus_split = hf["locus_split"][:]
        assert np.all(locus_split[loci_idx] != 2), "ZERO-LEAKAGE VIOLATION: split==2 requested!"
        slices = hf["locus_slices"][:]
        u1024_all = hf["pas_1024_u8"][:]
        u205_all = hf["pas_205_u8"][:]
        geo_all = hf["pas_geo"][:]
        bio_all = hf["pas_bio"][:]
        coords_all = hf["pas_coords"][:]
        wui_w_all = hf["pas_wui_weights"][:]

    N = len(loci_idx)
    pas_positions = []
    sub_slices = np.zeros((N, 2), dtype=np.int32)
    cursor = 0
    for i, li in enumerate(loci_idx):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        sub_slices[i] = [cursor, K]
        pas_positions.append(np.arange(s0, s0 + K, dtype=np.int64))
        cursor += K
    flat_pas_idx = np.concatenate(pas_positions)
    N_pas = len(flat_pas_idx)
    print(f"  [Extract] {N:,} chr1-19 GTEx loci ({N_pas:,} PAS sites) in strict float32 on CPU...", flush=True)

    u1024 = u1024_all[flat_pas_idx]
    u205 = u205_all[flat_pas_idx]
    geo_f = geo_all[flat_pas_idx]
    bio_f = bio_all[flat_pas_idx]
    coords_f = coords_all[flat_pas_idx].astype(np.int64)
    wui_w_f = wui_w_all[flat_pas_idx]
    del u1024_all, u205_all, geo_all, bio_all, coords_all, wui_w_all
    gc.collect()

    ck_rbp = torch.load(rbp_ckpt_path, map_location="cpu", weights_only=False)
    rbp_model = RBPFoundationEncoder1024(
        n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])
    ).float().eval()
    rbp_model.load_state_dict(ck_rbp["model"], strict=True)

    rloc_flat = np.empty((N_pas, 126), dtype=np.float32)
    rwid_flat = np.empty((N_pas, 126), dtype=np.float32)
    t_rbp = time.time()
    with torch.inference_mode():
        for i in range(0, N_pas, batch_size_rbp):
            j = min(N_pas, i + batch_size_rbp)
            x1024 = F.one_hot(torch.from_numpy(u1024[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].contiguous().float()
            _, pl, pw = rbp_model.extract_embedding(x1024)
            rloc_flat[i:j] = pl.float().numpy()
            rwid_flat[i:j] = pw.float().numpy()
            if j == N_pas or (i > 0 and (i // batch_size_rbp) % 25 == 0):
                el = time.time() - t_rbp
                eta = el * (N_pas - j) / max(j, 1)
                print(f"    RBP-126: {j:,}/{N_pas:,} PAS ({100.0*j/N_pas:5.1f}%) | elapsed={el:.0f}s | eta={eta:.0f}s", flush=True)
    del rbp_model, ck_rbp, u1024
    gc.collect()

    ck_fc = torch.load(fcis_ckpt_path, map_location="cpu", weights_only=False)
    mpra_cis = CisEncoderV2(**ck_fc["config"]).float().eval()
    mpra_cis.load_state_dict(ck_fc["model_state_dict"], strict=True)
    fc_mpra_flat = np.empty(N_pas, dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, N_pas, batch_size_cis):
            j = min(N_pas, i + batch_size_cis)
            x205 = F.one_hot(torch.from_numpy(u205[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].permute(0, 2, 1).contiguous().float()
            fc_mpra_flat[i:j] = mpra_cis.forward(x205, lib_ids=None)["f_cis"].float().numpy()
    del mpra_cis, ck_fc
    gc.collect()

    ck_u = torch.load(unified_ckpt_path, map_location="cpu", weights_only=False)
    umodel = ImmunoASOUnified(**ck_u["config"]).float().eval()
    umodel.load_state_dict(ck_u["model_state_dict"], strict=True)

    fc_uni_flat = np.empty(N_pas, dtype=np.float32)
    fcb_uni_flat = np.empty(N_pas, dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, N_pas, batch_size_cis):
            j = min(N_pas, i + batch_size_cis)
            x205 = F.one_hot(torch.from_numpy(u205[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].permute(0, 2, 1).contiguous().float()
            fc, fcb = umodel.encode_cis_205(x205)
            fc_uni_flat[i:j] = fc.float().numpy()
            fcb_uni_flat[i:j] = fcb.float().numpy()
    del u205
    gc.collect()

    geo_p = np.zeros((N, MAX_K, 9), dtype=np.float32)
    bio_p = np.zeros((N, MAX_K, 8), dtype=np.float32)
    rloc_p = np.zeros((N, MAX_K, 126), dtype=np.float32)
    rwid_p = np.zeros((N, MAX_K, 126), dtype=np.float32)
    coords_p = np.zeros((N, MAX_K), dtype=np.int64)
    wui_w_p = np.zeros((N, MAX_K), dtype=np.float32)
    fc_u_p = np.zeros((N, MAX_K), dtype=np.float32)
    fcb_u_p = np.zeros((N, MAX_K), dtype=np.float32)
    fc_m_p = np.zeros((N, MAX_K), dtype=np.float32)
    vm_p = np.zeros((N, MAX_K), dtype=bool)

    for i in range(N):
        s0, K = int(sub_slices[i, 0]), int(sub_slices[i, 1])
        s1 = s0 + K
        geo_p[i, :K] = geo_f[s0:s1]
        bio_p[i, :K] = bio_f[s0:s1]
        rloc_p[i, :K] = rloc_flat[s0:s1]
        rwid_p[i, :K] = rwid_flat[s0:s1]
        coords_p[i, :K] = coords_f[s0:s1]
        wui_w_p[i, :K] = wui_w_f[s0:s1]
        fc_u_p[i, :K] = fc_uni_flat[s0:s1]
        fcb_u_p[i, :K] = fcb_uni_flat[s0:s1]
        fc_m_p[i, :K] = fc_mpra_flat[s0:s1]
        vm_p[i, :K] = True

    s_base_p = np.zeros((N, MAX_K), dtype=np.float32)
    phi_p = np.zeros((N, MAX_K, 126), dtype=np.float32)
    rel_pos_p = np.zeros((N, MAX_K), dtype=np.float32)

    with torch.inference_mode():
        for i in range(0, N, 256):
            j = min(N, i + 256)
            res = umodel.compute_locus_base_terms(
                torch.from_numpy(fc_u_p[i:j]),
                torch.from_numpy(fcb_u_p[i:j]),
                torch.from_numpy(geo_p[i:j]),
                torch.from_numpy(bio_p[i:j]),
                None,
                torch.from_numpy(rloc_p[i:j]),
                torch.from_numpy(rwid_p[i:j]),
                torch.from_numpy(coords_p[i:j]),
                torch.from_numpy(vm_p[i:j]),
            )
            sb = (res["term1_cis"] + res["term2_geo"] + res["term3_base"]).float().numpy()
            s_base_p[i:j] = sb
            phi_p[i:j] = res["phi_rbp"].float().numpy()
            rel_pos_p[i:j] = res["rel_pos"].float().numpy()

    with torch.inference_mode():
        p_base_p = F.softmax(torch.from_numpy(s_base_p).masked_fill(~torch.from_numpy(vm_p), -1e9), dim=-1).numpy()
        p_cis_m_p = F.softmax(torch.from_numpy(fc_m_p).masked_fill(~torch.from_numpy(vm_p), -1e9), dim=-1).numpy()

    w_mean_u = (p_base_p * wui_w_p).sum(axis=-1, keepdims=True)
    w_dev_u = (wui_w_p - w_mean_u) * vm_p
    var_w_u = (p_base_p * (w_dev_u ** 2)).sum(axis=-1, keepdims=True)
    cov_phi_u = np.einsum("bk,bk,bkr->br", p_base_p, w_dev_u, phi_p).astype(np.float32)

    w_mean_m = (p_cis_m_p * wui_w_p).sum(axis=-1, keepdims=True)
    w_dev_m = (wui_w_p - w_mean_m) * vm_p
    var_w_m = (p_cis_m_p * (w_dev_m ** 2)).sum(axis=-1, keepdims=True)
    cov_rloc_m = np.einsum("bk,bk,bkr->br", p_cis_m_p, w_dev_m, rloc_p).astype(np.float32)
    cov_rwid_m = np.einsum("bk,bk,bkr->br", p_cis_m_p, w_dev_m, rwid_p).astype(np.float32)
    bio_mean_m = np.einsum("bk,bkd->bd", p_cis_m_p, bio_p).astype(np.float32)
    span_log = np.log1p(np.abs(coords_p[np.arange(N), vm_p.sum(axis=1) - 1] - coords_p[:, 0])).astype(np.float32)[:, None]
    n_pas_f = vm_p.sum(axis=1).astype(np.float32)[:, None]

    X_uni = np.concatenate([cov_phi_u, var_w_u.astype(np.float32)], axis=-1)
    X_blind = np.concatenate([cov_rloc_m, cov_rwid_m, var_w_m.astype(np.float32), bio_mean_m, span_log, n_pas_f], axis=-1)

    feats = {
        "loci_idx": loci_idx.astype(np.int32),
        "s_base": s_base_p,
        "p_base": p_base_p,
        "phi_rbp": phi_p,
        "rel_pos": rel_pos_p,
        "wui_w": wui_w_p,
        "valid_mask": vm_p,
        "coords": coords_p,
        "cov_phi_u": cov_phi_u,
        "X_uni": X_uni,
        "X_blind": X_blind,
    }
    print(f"  [Extract Done] {N:,} loci ({N_pas:,} PAS) in {time.time() - t0:.1f}s", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **feats)
        print(f"  [Cache SAVED] {cache_path}", flush=True)
    return feats


def run_frozen_unified_decompositions(
    s_base: np.ndarray,
    phi_rbp: np.ndarray,
    rel_pos: np.ndarray,
    wui_w: np.ndarray,
    valid_mask: np.ndarray,
    Z_expr: np.ndarray,
    gamma_rbp: np.ndarray,
    obs_global_len_w: np.ndarray,
    cal_kappa: float,
    cal_beta: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen ImmunoASOUnified forward (use_delta=False) in mode in {'global_only', 'phi_only', 'both'}."""
    sb = torch.from_numpy(s_base).float()
    phi = torch.from_numpy(phi_rbp).float()
    rp = torch.from_numpy(rel_pos).float()
    ww = torch.from_numpy(wui_w).float()
    vm = torch.from_numpy(valid_mask)
    z = torch.from_numpy(Z_expr).float()
    g_r = torch.from_numpy(gamma_rbp).float()
    w_gl = torch.from_numpy(obs_global_len_w).float()

    T = z.shape[0]
    a = z * g_r.unsqueeze(0)
    gl = z @ w_gl

    if mode == "global_only":
        t3 = gl.view(1, T, 1) * (rp.unsqueeze(1) - 0.5)
    elif mode == "phi_only":
        t3 = torch.einsum("bkr,tr->btk", phi, a)
    elif mode == "both":
        t3 = torch.einsum("bkr,tr->btk", phi, a) + gl.view(1, T, 1) * (rp.unsqueeze(1) - 0.5)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    logits = (sb.unsqueeze(1) + t3).masked_fill(~vm.unsqueeze(1), -1e9)
    probs = F.softmax(logits, dim=-1)
    wui = (probs * ww.unsqueeze(1)).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)
    lw = torch.log(wui / (1.0 - wui))
    kappa_pos = float(F.softplus(torch.tensor(cal_kappa)).item())
    pdui = torch.sigmoid(kappa_pos * lw + float(cal_beta)).numpy().astype(np.float64)
    return pdui, logits.numpy()


def softmax_pdui_from_global_scalar(
    s_base: np.ndarray,
    rel_pos: np.ndarray,
    wui_w: np.ndarray,
    valid_mask: np.ndarray,
    gl_vec: np.ndarray,
    cal_kappa: float,
    cal_beta: float,
) -> np.ndarray:
    """Apply tissue global-length scalar vector gl_vec (T,) through frozen s_base softmax + calibration."""
    sb = s_base.astype(np.float64)
    u = (rel_pos - 0.5).astype(np.float64)
    ww = wui_w.astype(np.float64)
    vm = valid_mask
    kappa_pos = math.log1p(math.exp(cal_kappa)) if cal_kappa < 20.0 else float(cal_kappa)
    N = sb.shape[0]
    T = len(gl_vec)
    out = np.empty((N, T), dtype=np.float64)
    for ti in range(T):
        lg = sb + float(gl_vec[ti]) * u
        lg = np.where(vm, lg, -1e9)
        lg = lg - lg.max(axis=1, keepdims=True)
        ex = np.where(vm, np.exp(lg), 0.0)
        pr = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        wui = np.clip((pr * ww).sum(axis=1), 1e-5, 1.0 - 1e-5)
        lw = np.log(wui / (1.0 - wui))
        out[:, ti] = 1.0 / (1.0 + np.exp(-np.clip(kappa_pos * lw + cal_beta, -30.0, 30.0)))
    return out


def fit_per_tissue_optimal_gl_scalar(
    s_base_tr: np.ndarray,
    rel_pos_tr: np.ndarray,
    wui_w_tr: np.ndarray,
    vm_tr: np.ndarray,
    Y_tr_44: np.ndarray,
    cal_kappa: float,
    cal_beta: float,
) -> np.ndarray:
    """
    For each tissue t in 0..43 independently on chr1-17, find the exact 1D global-length
    scalar g*_t minimizing within-gene demeaned MSE against Y_tr[:, t] - Y_tr_base_pred.
    Because g*_t depends ONLY on tissue t's own chr1-17 labels, precomputing g*[0..43]
    and indexing g*[tr_cols] per LOO fold has ZERO leakage from held-out organ g!
    """
    p0 = softmax_pdui_from_global_scalar(
        s_base_tr, rel_pos_tr, wui_w_tr, vm_tr, np.array([0.0]), cal_kappa, cal_beta
    )[:, 0]
    sb = s_base_tr.astype(np.float64)
    u = (rel_pos_tr - 0.5).astype(np.float64)
    ww = wui_w_tr.astype(np.float64)
    kappa_pos = math.log1p(math.exp(cal_kappa)) if cal_kappa < 20.0 else float(cal_kappa)

    # Fit per-tissue scalar g*_t matching observed tissue mean offset around baseline p0
    g_star = np.zeros(Y_tr_44.shape[1], dtype=np.float64)
    for t in range(Y_tr_44.shape[1]):
        yt = Y_tr_44[:, t]
        ok = np.isfinite(yt)
        if ok.sum() < 20:
            continue
        sb_ok, u_ok, ww_ok, vm_ok, y_ok = sb[ok], u[ok], ww[ok], vm_tr[ok], yt[ok]
        # Target deviation of tissue t from baseline gene level
        p0_ok = p0[ok]
        target_shift = y_ok - p0_ok

        def _obj(g_val: float) -> float:
            lg = np.where(vm_ok, sb_ok + g_val * u_ok, -1e9)
            lg = lg - lg.max(axis=1, keepdims=True)
            ex = np.where(vm_ok, np.exp(lg), 0.0)
            pr = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            wui = np.clip((pr * ww_ok).sum(axis=1), 1e-5, 1.0 - 1e-5)
            lw = np.log(wui / (1.0 - wui))
            p_g = 1.0 / (1.0 + np.exp(-np.clip(kappa_pos * lw + cal_beta, -30.0, 30.0)))
            return float(np.mean(((p_g - p0_ok) - target_shift) ** 2))

        res = minimize_scalar(_obj, bounds=(-4.0, 4.0), method="bounded", options={"xatol": 1e-3})
        g_star[t] = float(res.x)
    return g_star


class PrecomputedGeneGrams:
    """Precompute per-tissue masked Gram matrices X_t^T X_t ONCE across 44 tissues for instant 26-fold LOO."""

    def __init__(self, X_tr_raw: np.ndarray, X_va_raw: np.ndarray, Y_tr_44: np.ndarray):
        x_mu = X_tr_raw.mean(axis=0, keepdims=True)
        x_sd = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-6)
        self.X_tr = np.clip((X_tr_raw - x_mu) / x_sd, -8.0, 8.0).astype(np.float64)
        self.X_va = np.clip((X_va_raw - x_mu) / x_sd, -8.0, 8.0).astype(np.float64)
        self.N_tr, self.D = self.X_tr.shape
        self.XtX_full = self.X_tr.T @ self.X_tr
        self.M_44 = np.isfinite(Y_tr_44)
        self.T = Y_tr_44.shape[1]
        self.XtX_per_t = np.zeros((self.T, self.D, self.D), dtype=np.float64)
        self.n_obs_per_t = np.zeros(self.T, dtype=np.int64)
        for t in range(self.T):
            ok = self.M_44[:, t]
            self.n_obs_per_t[t] = int(ok.sum())
            if ok.sum() >= 10:
                Xt = self.X_tr[ok]
                self.XtX_per_t[t] = Xt.T @ Xt


def fit_closedform_lowrank_from_grams(
    grams: PrecomputedGeneGrams,
    tr_cols: np.ndarray,
    E_tr: np.ndarray,
    Z_tr: np.ndarray,
    Z_ho: np.ndarray,
    organs_tr: list[str],
    base_ho: np.ndarray,
    ranks: tuple[int, ...] = (2, 4),
    gene_ridge_lambda: float = 1500.0,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, np.ndarray, dict]:
    """
    Fast closed-form Reduced-Rank Bilinear Ridge from precomputed per-tissue Gram matrices.
    Adds low-rank gene-specific residual on top of base_ho (either gene-constant mean or
    loo_global_len_softmax). Also returns (V_full, U_coef_full) for warm-starting nonlinear probes!
    """
    D = grams.D
    T_tr = len(tr_cols)
    T_ho = Z_ho.shape[0]
    w_tr = organ_balanced_weights(organs_tr)
    I_d = np.eye(D, dtype=np.float64)

    W_gene = np.zeros((D, T_tr), dtype=np.float64)
    M_tr = np.isfinite(E_tr)
    for k_t, t_glob in enumerate(tr_cols):
        ok = M_tr[:, k_t]
        n_ok = int(ok.sum())
        if n_ok < 10:
            continue
        lam_eff = gene_ridge_lambda * (n_ok / max(float(grams.N_tr), 1.0))
        rhs = grams.X_tr[ok].T @ E_tr[ok, k_t]
        W_gene[:, k_t] = np.linalg.solve(grams.XtX_per_t[t_glob] + lam_eff * I_d, rhs)

    sw = np.sqrt(w_tr)
    G_mat = (sw[:, None] * (W_gene.T @ grams.XtX_full @ W_gene)) * sw[None, :]
    G_mat = 0.5 * (G_mat + G_mat.T)
    eigvals, eigvecs = np.linalg.eigh(G_mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    max_r = max(ranks)
    B_full = eigvecs[:, :max_r] / sw[:, None]
    V_full = W_gene @ (w_tr[:, None] * B_full)

    B_hat_ho = np.zeros((T_ho, max_r), dtype=np.float64)
    U_coef = np.zeros((Z_tr.shape[1], max_r), dtype=np.float64)
    factor_alphas = []
    for j in range(max_r):
        fb0, fcoef, falpha, _ = fit_weighted_ridge_nested_organ_loo(Z_tr, B_full[:, j], organs_tr)
        B_hat_ho[:, j] = fb0 + Z_ho @ fcoef
        U_coef[:, j] = fcoef
        factor_alphas.append(float(falpha))

    preds_full: dict[int, np.ndarray] = {}
    preds_res_only: dict[int, np.ndarray] = {}
    for r in ranks:
        res_ho = (grams.X_va @ V_full[:, :r]) @ B_hat_ho[:, :r].T
        preds_res_only[r] = res_ho
        preds_full[r] = base_ho + res_ho

    diag = {
        "factor_ridge_alphas": factor_alphas,
        "top_svd_var_frac": [round(float(eigvals[j] / max(eigvals.sum(), 1e-12)), 4) for j in range(min(4, len(eigvals)))],
    }
    return preds_full, preds_res_only, V_full, U_coef, diag


def fit_diagonal_phi_ridge_from_grams(
    cov_phi_tr: np.ndarray,
    cov_phi_va: np.ndarray,
    XtX_cov_per_t: np.ndarray,
    tr_cols: np.ndarray,
    E_tr: np.ndarray,
    Z_tr: np.ndarray,
    Z_ho: np.ndarray,
    organs_tr: list[str],
    base_ho: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Ultra-fast exact LOO diagonal Phi-by-expression ridge using precomputed per-tissue Gram matrices."""
    R = cov_phi_tr.shape[1]
    w_tr = organ_balanced_weights(organs_tr)
    M_tr = np.isfinite(E_tr)
    X_f64 = np.asarray(cov_phi_tr, dtype=np.float64)

    uniq_orgs = sorted(set(organs_tr))
    org_ts: dict[str, list[int]] = defaultdict(list)
    for k_t, o in enumerate(organs_tr):
        org_ts[o].append(k_t)

    org_A: dict[str, np.ndarray] = {}
    org_c: dict[str, np.ndarray] = {}
    A_tot = np.zeros((R, R), dtype=np.float64)
    c_tot = np.zeros(R, dtype=np.float64)

    for o, ks in org_ts.items():
        Ao = np.zeros((R, R), dtype=np.float64)
        co = np.zeros(R, dtype=np.float64)
        for k_t in ks:
            t_glob = int(tr_cols[k_t])
            ok = M_tr[:, k_t]
            if ok.sum() < 5:
                continue
            zt = Z_tr[k_t].astype(np.float64)
            wt = float(w_tr[k_t])
            Ao += wt * np.outer(zt, zt) * XtX_cov_per_t[t_glob]
            co += wt * zt * (X_f64[ok].T @ E_tr[ok, k_t])
        org_A[o] = Ao
        org_c[o] = co
        A_tot += Ao
        c_tot += co

    I_r = np.eye(R, dtype=np.float64)
    alphas = (10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0)
    best_alpha = alphas[0]
    best_mse = float("inf")
    for alpha in alphas:
        errs = []
        for o in uniq_orgs:
            gamma_in = np.linalg.solve(A_tot - org_A[o] + alpha * I_r, c_tot - org_c[o])
            o_sq, o_n = 0.0, 0
            for k_t in org_ts[o]:
                ok = M_tr[:, k_t]
                if ok.sum() < 5:
                    continue
                pred_e = (X_f64[ok] * Z_tr[k_t][None, :]) @ gamma_in
                o_sq += float(np.sum((pred_e - E_tr[ok, k_t]) ** 2))
                o_n += int(ok.sum())
            if o_n > 0:
                errs.append(o_sq / o_n)
        mse = float(np.mean(errs)) if errs else float("inf")
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)

    gamma_f = np.linalg.solve(A_tot + best_alpha * I_r, c_tot)
    res_ho = np.einsum("ir,tr,r->it", cov_phi_va.astype(np.float64), Z_ho.astype(np.float64), gamma_f)
    return base_ho + res_ho, {
        "best_alpha": best_alpha,
        "inner_loo_mse": round(best_mse, 6),
        "gamma_l2": round(float(np.linalg.norm(gamma_f)), 4),
    }


def fit_nonlinear_softmax_lowrank_adapter(
    s_base_tr: np.ndarray,
    phi_tr: np.ndarray,
    rel_pos_tr: np.ndarray,
    wui_w_tr: np.ndarray,
    vm_tr: np.ndarray,
    Y_tr: np.ndarray,
    Z_tr: np.ndarray,
    s_base_va: np.ndarray,
    phi_va: np.ndarray,
    rel_pos_va: np.ndarray,
    wui_w_va: np.ndarray,
    vm_va: np.ndarray,
    Z_ho: np.ndarray,
    organs_tr: list[str],
    init_w_gl: np.ndarray,
    init_gl_b0: float,
    init_V: np.ndarray,
    init_U: np.ndarray,
    init_cal_kappa: float,
    init_cal_beta: float,
    rank: int,
    n_steps: int = 16,
    batch_size: int = 256,
    seed: int = 20261205,
) -> np.ndarray:
    """
    Fast warm-started PyTorch exact softmax-logit low-rank adapter trained strictly on
    chr1-17 & training organs (groups != g) on precomputed (s_base, Phi, u_gk):
        Delta s_{g,t,k} = (b0_gl + z_t^T w_gl) * u_{g,k} + sum_{j=1}^r (Phi_{g,k} V_j)(z_t^T U_j)
    Warm-starts w_gl from loo_global_len_softmax and (U, V) from closed-form SVD/ridge
    so exact nonlinear softmax refinement converges cleanly in 16 mini-batch steps.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    N_tr = s_base_tr.shape[0]
    T_tr = Z_tr.shape[0]
    R = Z_tr.shape[1]
    w_tr = organ_balanced_weights(organs_tr).astype(np.float32)

    sb_tr_t = torch.from_numpy(s_base_tr).float()
    phi_tr_t = torch.from_numpy(phi_tr).float()
    u_tr_t = torch.from_numpy(rel_pos_tr - 0.5).float()
    ww_tr_t = torch.from_numpy(wui_w_tr).float()
    vm_tr_t = torch.from_numpy(vm_tr)
    z_tr_t = torch.from_numpy(Z_tr).float()
    y_tr_t = torch.from_numpy(Y_tr).float()
    m_tr_t = ~torch.isnan(y_tr_t)
    y_tr_0 = torch.nan_to_num(y_tr_t, 0.0)
    w_tr_t = torch.from_numpy(w_tr).float()

    # Warm-start from closed-form LOO solutions (zero contact with held-out organ g!)
    w_gl_init = torch.from_numpy(init_w_gl.astype(np.float32))
    w_gl = nn.Parameter(w_gl_init.clone())
    gl_b0 = nn.Parameter(torch.tensor(float(init_gl_b0), dtype=torch.float32))
    v_init = init_V[:R, :rank].astype(np.float32)
    u_init = init_U[:R, :rank].astype(np.float32)
    v_scale = max(float(np.linalg.norm(v_init)), 1e-6)
    u_scale = max(float(np.linalg.norm(u_init)), 1e-6)
    V = nn.Parameter(torch.from_numpy((v_init / v_scale) * 0.10).float())
    U = nn.Parameter(torch.from_numpy((u_init / u_scale) * 0.10).float())
    cal_k_raw = nn.Parameter(torch.tensor(float(init_cal_kappa), dtype=torch.float32))
    cal_b = nn.Parameter(torch.tensor(float(init_cal_beta), dtype=torch.float32))

    opt = torch.optim.AdamW(
        [
            {"params": [w_gl, gl_b0], "lr": 1e-3, "weight_decay": 0.0},
            {"params": [U, V], "lr": 5e-3, "weight_decay": 0.0},
            {"params": [cal_k_raw, cal_b], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )

    bs = min(batch_size, N_tr)
    for _ in range(n_steps):
        b_idx = rng.choice(N_tr, size=bs, replace=False)
        bi = torch.from_numpy(b_idx).long()
        opt.zero_grad(set_to_none=True)

        vm = vm_tr_t[bi]
        k_max = int(vm.sum(dim=1).max().item())
        sb = sb_tr_t[bi, :k_max]
        ph = phi_tr_t[bi, :k_max, :]
        ug = u_tr_t[bi, :k_max]
        ww = ww_tr_t[bi, :k_max]
        vm = vm[:, :k_max]
        yb = y_tr_0[bi]
        mb = m_tr_t[bi].float()

        gl = gl_b0 + z_tr_t @ w_gl                                       # (T_tr,)
        z_u = z_tr_t @ U                                                 # (T_tr, r)
        ph_v = torch.matmul(ph, V)                                       # (B, K_m, r)
        t3 = torch.matmul(ph_v, z_u.T).transpose(1, 2) + gl.view(1, T_tr, 1) * ug.unsqueeze(1)
        logits = (sb.unsqueeze(1) + t3).masked_fill(~vm.unsqueeze(1), -1e9)
        probs = F.softmax(logits, dim=-1)
        wui = (probs * ww.unsqueeze(1)).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)
        lw = torch.log(wui / (1.0 - wui))
        p_pred = torch.sigmoid(F.softplus(cal_k_raw) * lw + cal_b)

        ow = mb * w_tr_t.unsqueeze(0)
        ow_sum = ow.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        has_dyn = (mb.sum(dim=-1, keepdim=True) >= 2.0).float()

        y_dm = (yb - (yb * ow).sum(dim=-1, keepdim=True) / ow_sum) * mb * has_dyn
        p_dm = (p_pred - (p_pred * ow).sum(dim=-1, keepdim=True) / ow_sum) * mb * has_dyn
        loss_dyn = (F.smooth_l1_loss(p_dm, y_dm, reduction="none", beta=0.04) * ow * has_dyn).sum() / (ow * has_dyn).sum().clamp_min(1.0)

        col_cnt = mb.sum(dim=0).clamp_min(1.0)
        y_tbar = (y_dm * mb).sum(dim=0) / col_cnt
        p_tbar = (p_dm * mb).sum(dim=0) / col_cnt
        loss_tmean = (w_tr_t * (p_tbar - y_tbar) ** 2).mean()

        loss_reg = 3e-2 * ((w_gl - w_gl_init) ** 2).sum() + 3e-2 * (U ** 2).sum() + 2e-3 * (V ** 2).sum()
        loss = 4.0 * loss_dyn + 2.0 * loss_tmean + loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w_gl, gl_b0, U, V, cal_k_raw, cal_b], 2.0)
        opt.step()

    with torch.inference_mode():
        sb_v = torch.from_numpy(s_base_va).float()
        ph_v = torch.from_numpy(phi_va).float()
        ug_v = torch.from_numpy(rel_pos_va - 0.5).float()
        ww_v = torch.from_numpy(wui_w_va).float()
        vm_v = torch.from_numpy(vm_va)
        z_ho_t = torch.from_numpy(Z_ho).float()

        gl_ho = gl_b0 + z_ho_t @ w_gl
        zu_ho = z_ho_t @ U
        phv_v = torch.matmul(ph_v, V)
        t3_v = torch.matmul(phv_v, zu_ho.T).transpose(1, 2) + gl_ho.view(1, Z_ho.shape[0], 1) * ug_v.unsqueeze(1)
        logits_v = (sb_v.unsqueeze(1) + t3_v).masked_fill(~vm_v.unsqueeze(1), -1e9)
        probs_v = F.softmax(logits_v, dim=-1)
        wui_v = (probs_v * ww_v.unsqueeze(1)).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)
        lw_v = torch.log(wui_v / (1.0 - wui_v))
        p_ho = torch.sigmoid(F.softplus(cal_k_raw) * lw_v + cal_b).numpy().astype(np.float64)
    return p_ho


def audit_pdui_polyasite_event_mapping(
    root: Path,
    cat_df: pd.DataFrame,
    pdui_df: pd.DataFrame,
    seen44_tissues: list[str],
    heldout6_tissues: list[str],
    slices: np.ndarray,
    pas_coords: np.ndarray,
    target_loci_idx: np.ndarray,
    locus_split: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """Part 2 Event-Mapping Audit (hg19 APAatlas -> hg38 liftover vs PolyASite 2.0 v2)."""
    assert np.all(locus_split[target_loci_idx] != 2), "ZERO-LEAKAGE VIOLATION: split==2 in mapping audit!"
    seen44_set = set(seen44_tissues)
    held6_set = set(heldout6_tissues)

    zip_path = root / "data" / "causal_v2" / "raw" / "APAatlas_PDUI_polyA_sites.zip"
    chain_path = root / "data" / "causal_v2" / "raw" / "hg19ToHg38.over.chain.gz"

    pdui_dom = pdui_df.sort_values("n_tissues_valid", ascending=False).drop_duplicates("ensg").set_index("ensg")
    target_ensgs = set(cat_df.iloc[target_loci_idx]["ensg"].astype(str).tolist())
    target_refseqs = set(pdui_dom.loc[pdui_dom.index.isin(target_ensgs), "refseq_transcript"].astype(str).tolist())

    refseq_utr: dict[str, tuple[str, str, int, int]] = {}
    refseq_prox_vals: dict[str, array.array] = {}
    opened_seen = []
    skipped_heldout = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.file_size == 0 or not info.filename.endswith(".txt") or info.filename.startswith("__MACOSX"):
                continue
            stem = Path(info.filename).stem
            gtex_name = ZIP_STEM_TO_GTEX.get(stem, stem)
            if gtex_name in held6_set:
                skipped_heldout.append(gtex_name)
                continue
            if gtex_name not in seen44_set:
                continue
            opened_seen.append(gtex_name)
            with zf.open(info.filename) as f:
                f.readline()
                for bline in f:
                    c = bline.decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
                    if len(c) < 9:
                        continue
                    rs = c[5].strip()
                    if rs not in target_refseqs:
                        continue
                    if rs not in refseq_utr:
                        ch = c[1].strip()
                        if not ch.startswith("chr"):
                            ch = "chr" + ch
                        refseq_utr[rs] = (ch, c[3].strip(), int(c[7]), int(c[8]))
                        refseq_prox_vals[rs] = array.array("i")
                    refseq_prox_vals[rs].append(int(c[2]))

    assert len(opened_seen) == 44 and set(opened_seen) == seen44_set
    assert len(set(opened_seen) & held6_set) == 0

    alt_loci_by_ensg: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for li in range(len(cat_df)):
        if int(locus_split[li]) == 2:
            continue
        eg = str(cat_df.at[li, "ensg"])
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        alt_loci_by_ensg[eg].append((li, pas_coords[s0 : s0 + K].astype(np.int64)))

    lo = LiftOver(str(chain_path))

    def _lift(ch: str, pos19: int | None) -> int | None:
        if pos19 is None or pos19 < 0:
            return None
        res = lo.convert_coordinate(ch, int(pos19))
        if not res:
            return None
        for c, p, _, _ in res:
            if c == ch:
                return int(p)
        return int(res[0][1])

    rows = []
    for li in target_loci_idx:
        li_int = int(li)
        r = cat_df.iloc[li_int]
        eg = str(r["ensg"])
        ch = str(r["chrom"])
        sd = str(r["strand"])
        sp = int(locus_split[li_int])
        s0, K = int(slices[li_int, 0]), int(slices[li_int, 1])
        coords = pas_coords[s0 : s0 + K].astype(np.int64)
        ps_lo, ps_hi = int(coords.min()), int(coords.max())
        ps_prox, ps_dist = int(coords[0]), int(coords[-1])
        ps_span = max(abs(ps_dist - ps_prox), 1)

        pr = pdui_dom.loc[eg]
        rs = str(pr["refseq_transcript"])
        if rs in refseq_utr:
            ach, asd, us19, ue19 = refseq_utr[rs]
            pvals = np.array(refseq_prox_vals[rs], dtype=np.float64)
            prox19 = int(round(float(np.median(pvals))))
            prox_iqr_bp = float(np.percentile(pvals, 75) - np.percentile(pvals, 25)) if len(pvals) >= 2 else 0.0
            prox_range_bp = float(pvals.max() - pvals.min()) if len(pvals) >= 2 else 0.0
            n_zip_tissues = int(len(pvals))
        else:
            ach, asd = str(pr["chrom"]), str(pr["strand"])
            us19, ue19, prox19 = int(pr["utr_start"]), int(pr["utr_end"]), int(pr["prox_pas_approx"])
            prox_iqr_bp, prox_range_bp, n_zip_tissues = np.nan, np.nan, 0

        us38 = _lift(ach, us19)
        ue38 = _lift(ach, ue19)
        p38 = _lift(ach, prox19)

        if us38 is None or ue38 is None or p38 is None or ach != ch or asd != sd:
            rows.append({
                "locus_idx": li_int, "split": sp, "ensg": eg, "gene_symbol": str(r["gene_symbol"]),
                "refseq": rs, "n_pas": K, "lifted_ok": False, "same_chr_strand": bool(ach == ch and asd == sd),
                "d_near_p": -1, "d_near_d": -1, "d_end_p": -1, "d_end_d": -1,
                "k_prox": -1, "k_dist": -1, "same_pas_collision": False,
                "utr_span_iou": 0.0, "pas_span_iou": 0.0, "apa_wui_eff_span": 0.0,
                "prox_iqr_bp": prox_iqr_bp, "prox_range_bp": prox_range_bp,
                "n_zip_tissues": n_zip_tissues, "better_alt_ps_locus": False,
                "tier": "misaligned", "subtier": "liftover_or_chr_strand_fail",
            })
            continue

        d38 = ue38 if sd == "+" else us38
        apa_utr_lo, apa_utr_hi = min(us38, ue38), max(us38, ue38)
        apa_pas_lo, apa_pas_hi = min(p38, d38), max(p38, d38)

        inter_utr = max(0, min(ps_hi, apa_utr_hi) - max(ps_lo, apa_utr_lo))
        union_utr = max(1, max(ps_hi, apa_utr_hi) - min(ps_lo, apa_utr_lo))
        iou_utr = inter_utr / union_utr

        inter_pas = max(0, min(ps_hi, apa_pas_hi) - max(ps_lo, apa_pas_lo))
        union_pas = max(1, max(ps_hi, apa_pas_hi) - min(ps_lo, apa_pas_lo))
        iou_pas = inter_pas / union_pas

        kp = int(np.argmin(np.abs(coords - p38)))
        kd = int(np.argmin(np.abs(coords - d38)))
        d_near_p = int(abs(coords[kp] - p38))
        d_near_d = int(abs(coords[kd] - d38))
        d_end_p = int(abs(ps_prox - p38))
        d_end_d = int(abs(ps_dist - d38))

        sgn = 1.0 if sd == "+" else -1.0
        rel_p = sgn * (p38 - ps_prox) / ps_span
        rel_d = sgn * (d38 - ps_prox) / ps_span
        apa_wui_eff_span = float(max(0.0, min(1.0, rel_d) - max(0.0, rel_p)))

        better_alt = False
        if len(alt_loci_by_ensg[eg]) > 1:
            for alt_li, alt_coords in alt_loci_by_ensg[eg]:
                if alt_li == li_int:
                    continue
                alo, ahi = int(alt_coords.min()), int(alt_coords.max())
                aiou = max(0, min(ahi, apa_pas_hi) - max(alo, apa_pas_lo)) / max(1, max(ahi, apa_pas_hi) - min(alo, apa_pas_lo))
                if aiou > iou_pas + 0.10:
                    better_alt = True
                    break

        same_coll = bool(d_near_p <= 250 and d_near_d <= 250 and kp == kd)
        if d_near_p <= 250 and d_near_d <= 250 and kp != kd and iou_pas >= 0.50:
            tier = "exact_match"
            subtier = "exact_match"
        elif (iou_utr > 0.0 or iou_pas > 0.0) and (d_near_p <= 250 or d_near_d <= 250):
            tier = "partial_match"
            if d_near_p <= 250 and d_near_d <= 250 and kp != kd:
                subtier = "partial_both_pas_diluted_span"
            else:
                subtier = "partial_one_pas_only"
        else:
            tier = "misaligned"
            subtier = "disjoint_exon" if iou_utr == 0.0 else "neither_pas_within_250bp"

        rows.append({
            "locus_idx": li_int, "split": sp, "ensg": eg, "gene_symbol": str(r["gene_symbol"]),
            "refseq": rs, "n_pas": K, "lifted_ok": True, "same_chr_strand": True,
            "d_near_p": d_near_p, "d_near_d": d_near_d, "d_end_p": d_end_p, "d_end_d": d_end_d,
            "k_prox": kp, "k_dist": kd, "same_pas_collision": same_coll,
            "utr_span_iou": float(iou_utr), "pas_span_iou": float(iou_pas),
            "apa_wui_eff_span": apa_wui_eff_span, "prox_iqr_bp": prox_iqr_bp,
            "prox_range_bp": prox_range_bp, "n_zip_tissues": n_zip_tissues,
            "better_alt_ps_locus": better_alt, "tier": tier, "subtier": subtier,
        })

    df_map = pd.DataFrame(rows)

    def _summarize_split(sub_df: pd.DataFrame) -> dict:
        n = len(sub_df)
        ok = sub_df["lifted_ok"].values
        s_ok = sub_df[ok]
        tier_cnts = {k: int(v) for k, v in sub_df["tier"].value_counts().to_dict().items()}
        tier_fracs = {k: round(v / max(n, 1), 4) for k, v in tier_cnts.items()}
        sub_cnts = {k: int(v) for k, v in sub_df["subtier"].value_counts().to_dict().items()}
        sub_fracs = {k: round(v / max(n, 1), 4) for k, v in sub_cnts.items()}
        iqr_v = s_ok["prox_iqr_bp"].dropna().values
        rng_v = s_ok["prox_range_bp"].dropna().values
        return {
            "n_gtex_mapped_loci": int(n),
            "n_lifted_hg19_to_hg38_ok": int(ok.sum()),
            "tier_counts": tier_cnts,
            "tier_fractions": tier_fracs,
            "subtier_counts": sub_cnts,
            "subtier_fractions": sub_fracs,
            "frac_d_near_prox_le_250bp": round(float((s_ok["d_near_p"] <= 250).mean()), 4),
            "frac_d_near_dist_le_250bp": round(float((s_ok["d_near_d"] <= 250).mean()), 4),
            "frac_both_near_le_250bp": round(float(((s_ok["d_near_p"] <= 250) & (s_ok["d_near_d"] <= 250)).mean()), 4),
            "frac_both_endpoints_le_250bp": round(float(((s_ok["d_end_p"] <= 250) & (s_ok["d_end_d"] <= 250)).mean()), 4),
            "frac_same_pas_collision": round(float(s_ok["same_pas_collision"].mean()), 4),
            "frac_disjoint_utr_iou_zero": round(float((s_ok["utr_span_iou"] == 0.0).mean()), 4),
            "frac_better_alt_polyasite_locus_exists": round(float(s_ok["better_alt_ps_locus"].mean()), 4),
            "median_d_near_prox_bp": round(float(s_ok["d_near_p"].median()), 1),
            "median_d_near_dist_bp": round(float(s_ok["d_near_d"].median()), 1),
            "median_d_end_prox_bp": round(float(s_ok["d_end_p"].median()), 1),
            "median_d_end_dist_bp": round(float(s_ok["d_end_d"].median()), 1),
            "median_utr_span_iou": round(float(s_ok["utr_span_iou"].median()), 4),
            "median_pas_span_iou": round(float(s_ok["pas_span_iou"].median()), 4),
            "median_apa_wui_effective_span": round(float(s_ok["apa_wui_eff_span"].median()), 4),
            "dapars_prox_across_seen44_tissues_iqr_bp_median": round(float(np.median(iqr_v)), 1) if len(iqr_v) else None,
            "dapars_prox_across_seen44_tissues_range_bp_median": round(float(np.median(rng_v)), 1) if len(rng_v) else None,
        }

    audit_summary = {
        "coordinate_build_finding": (
            "APAatlas_PDUI_polyA_sites.zip coordinates are in hg19 (GRCh37) while "
            "PolyASite 2.0 v2 catalog coordinates are in hg38 (GRCh38); all overlap metrics "
            "were computed after exact hg19->hg38 liftover via hg19ToHg38.over.chain.gz."
        ),
        "seen44_zip_files_opened": int(len(opened_seen)),
        "heldout6_zip_files_skipped": sorted(skipped_heldout),
        "tier_definitions": {
            "exact_match": "same chr & strand, d_near_prox <= 250 bp, d_near_dist <= 250 bp, distinct matched PolyASite PAS indices (k_prox != k_dist), and pas_span_iou >= 0.50",
            "partial_match": "not exact_match, same chr & strand, overlapping UTR/PAS span (iou > 0), and at least one of (d_near_prox <= 250 bp, d_near_dist <= 250 bp); subdivided into partial_both_pas_diluted_span (both PASs present within 250 bp inside a wider 15-kb PolyASite locus, pas_span_iou < 0.50) and partial_one_pas_only",
            "misaligned": "liftover/strand mismatch, completely disjoint UTR span (iou == 0), or neither proximal nor distal APAatlas PAS within 250 bp of any PolyASite cluster",
        },
        "chr1_17_train": _summarize_split(df_map[df_map["split"] == 0]),
        "chr18_19_val": _summarize_split(df_map[df_map["split"] == 1]),
    }
    return df_map, audit_summary


def main():
    parser = argparse.ArgumentParser(description="Diagnostic Gate P0-C: GTEx 44-Seen-Tissue LOO & Event-Mapping Audit")
    parser.add_argument("--num-threads", type=int, default=8, help="PyTorch CPU threads")
    parser.add_argument("--max-train-loci", type=int, default=0, help="0 = ALL 7,864 chr1-17 loci; >0 = tier-stratified deterministic subset for backbone probes (expr_ridge_mean_only & mapping audit always use ALL 7,864)")
    parser.add_argument("--boot-organ-reps", type=int, default=500)
    parser.add_argument("--boot-2way-reps", type=int, default=200)
    parser.add_argument("--nonlinear-steps", type=int, default=12)
    parser.add_argument("--feature-cache", type=str, default="", help="Optional external scratch .npz cache path")
    parser.add_argument("--preds-cache", type=str, default="", help="Optional external scratch .npz cache for 26-fold predictions")
    parser.add_argument("--out-json", type=str, default=str(ROOT / "results" / "p0_diagnostics" / "p0c_gtex_loo.json"))
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()

    t_global = time.time()
    torch.set_num_threads(max(1, int(args.num_threads)))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    p2_dir = ROOT / "data" / "causal_v2" / "phase2_pack"
    p2_raw = ROOT / "data" / "causal_v2" / "pillar2_multitissue"
    h5_path = p2_dir / "phase2_endogenous_loci.h5"
    meta_path = p2_dir / "phase2_endogenous_meta.json"
    unified_ckpt_path = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
    fcis_ckpt_path = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
    rbp_ckpt_path = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"

    print("=== [P0-C] GTEx 44-Seen-Tissue Leave-Organ-Out & PDUI Event-Mapping Audit ===", flush=True)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gtex_tissues_50 = list(meta["gtex_tissues"])
    heldout_6 = list(meta["gtex_heldout_6_tissues"])
    heldout_6_set = set(heldout_6)

    with h5py.File(h5_path, "r") as hf:
        locus_split = hf["locus_split"][:]
        gtex_pdui_50 = hf["gtex_pdui_mat"][:]
        gtex_rbp_z_50 = hf["gtex_rbp_z"][:]
        gtex_is_heldout = hf["gtex_is_heldout"][:]
        slices = hf["locus_slices"][:]
        pas_coords = hf["pas_coords"][:]

    seen_t_indices = np.flatnonzero(~gtex_is_heldout)
    seen44_tissues = [gtex_tissues_50[int(i)] for i in seen_t_indices]
    assert len(seen44_tissues) == 44
    assert len(set(seen44_tissues) & heldout_6_set) == 0

    tpm_df = pd.read_parquet(p2_raw / "gtex_v10_126rbp_tpm.parquet")
    assert list(tpm_df.index) == gtex_tissues_50
    A_log2_44 = np.log2(tpm_df.loc[seen44_tissues].values.astype(np.float64) + 1.0)
    Z_default_44 = gtex_rbp_z_50[seen_t_indices].astype(np.float64)

    mu_44 = A_log2_44.mean(axis=0, keepdims=True)
    sd_44 = A_log2_44.std(axis=0, keepdims=True) + 1e-6
    z_check_err = float(np.max(np.abs((A_log2_44 - mu_44) / sd_44 - Z_default_44)))
    assert z_check_err < 1e-4
    print(f"  Verified 44 seen tissues & exact log2(TPM+1) z-score reconstruction (max diff={z_check_err:.2e})", flush=True)

    seen_organs = [gtex_organ_group(t) for t in seen44_tissues]
    uniq_organs = sorted(set(seen_organs))
    assert len(uniq_organs) == 26
    print(f"  Grouped 44 seen tissues into {len(uniq_organs)} organ groups (Brain={sum(o=='Brain' for o in seen_organs)} tissues)", flush=True)

    gtex_pdui_44 = gtex_pdui_50[:, seen_t_indices]
    has_gtex = ~np.isnan(gtex_pdui_44).all(axis=1)
    tr_loci_all = np.flatnonzero((locus_split == 0) & has_gtex)
    va_loci = np.flatnonzero((locus_split == 1) & has_gtex)
    assert np.all(locus_split[tr_loci_all] == 0) and np.all(locus_split[va_loci] == 1)

    # ------------------------------------------------------------------
    # Part 2A: Full Event-Mapping Audit (ALL 7,864 chr1-17 + ALL 630 chr18-19)
    # ------------------------------------------------------------------
    print("\n--- [Part 2A] Auditing PDUI <-> PolyASite 2.0 Event Mapping (hg19 -> hg38 liftover) ---", flush=True)
    cat_df = pd.read_parquet(
        p2_raw / "polyasite2_gene_pas_catalog_v2.parquet",
        columns=["ensg", "gene_symbol", "chrom", "strand"],
    )
    excl = json.loads((ROOT / "data" / "causal_v2" / "zero_leakage_exclusions.json").read_text(encoding="utf-8"))
    excl_ensgs = set(excl["excluded_ensgs_all"])
    excl_syms = {s.upper() for s in excl["excluded_gene_symbols_all"]}
    cat_df = cat_df[(~cat_df["ensg"].isin(excl_ensgs)) & (~cat_df["gene_symbol"].str.upper().isin(excl_syms))].reset_index(drop=True)
    assert len(cat_df) == int(meta["n_loci"])

    pdui_df = pd.read_parquet(
        p2_raw / "apaatlas_gtex_tissue_pdui.parquet",
        columns=["ensg", "refseq_transcript", "chrom", "strand", "utr_start", "utr_end", "prox_pas_approx", "n_tissues_valid"],
    )
    all_audit_loci = np.concatenate([tr_loci_all, va_loci])
    df_map_all, mapping_audit = audit_pdui_polyasite_event_mapping(
        ROOT, cat_df, pdui_df, seen44_tissues, heldout_6, slices, pas_coords, all_audit_loci, locus_split
    )
    del cat_df, pdui_df, gtex_pdui_50, gtex_rbp_z_50, slices, pas_coords
    gc.collect()
    map_by_locus = df_map_all.set_index("locus_idx")
    tr_all_tiers = map_by_locus.loc[tr_loci_all, "tier"].values
    va_tiers = map_by_locus.loc[va_loci, "tier"].values
    va_subtiers = map_by_locus.loc[va_loci, "subtier"].values
    print(f"  chr1-17 mapping tiers (ALL {len(tr_loci_all):,}): {mapping_audit['chr1_17_train']['tier_counts']}", flush=True)
    print(f"  chr18-19 mapping tiers (ALL {len(va_loci):,}): {mapping_audit['chr18_19_val']['tier_counts']}", flush=True)
    print(f"  chr18-19 mapping subtiers: {mapping_audit['chr18_19_val']['subtier_counts']}", flush=True)

    # Select chr1-17 training loci for neural backbone probes (tier-stratified if capped)
    if args.max_train_loci > 0 and args.max_train_loci < len(tr_loci_all):
        rng_sub = np.random.default_rng(args.seed)
        chosen = []
        for tname in ("exact_match", "partial_match", "misaligned"):
            pool = tr_loci_all[tr_all_tiers == tname]
            k_take = max(1, int(round(args.max_train_loci * len(pool) / len(tr_loci_all))))
            chosen.append(rng_sub.choice(pool, size=min(k_take, len(pool)), replace=False))
        tr_loci = np.sort(np.concatenate(chosen))
        print(f"  [TIER-STRATIFIED TRAIN SUBSET FOR BACKBONE PROBES] {len(tr_loci):,} / {len(tr_loci_all):,} chr1-17 loci (expr_ridge_mean_only & mapping audit use ALL {len(tr_loci_all):,}); val chr18-19: ALL {len(va_loci):,}", flush=True)
    else:
        tr_loci = tr_loci_all
        print(f"  [FULL MODE] ALL {len(tr_loci):,} chr1-17 train loci; ALL {len(va_loci):,} chr18-19 val loci", flush=True)
    tr_tiers = map_by_locus.loc[tr_loci, "tier"].values

    # ------------------------------------------------------------------
    # Backbone Feature Extraction + 26-Fold LOO (with optional preds-cache)
    # ------------------------------------------------------------------
    n_tr = len(tr_loci)
    n_va = len(va_loci)
    Y_va_44 = gtex_pdui_44[va_loci].astype(np.float64)

    ck_u = torch.load(unified_ckpt_path, map_location="cpu", weights_only=False)
    sd_u = ck_u["model_state_dict"]
    gamma_rbp_u = sd_u["gamma_rbp"].float().numpy()
    obs_gl_w_u = sd_u["obs_global_len_w"].float().numpy()
    cal_kappa_u = float(sd_u["cal_gtex_kappa"].item())
    cal_beta_u = float(sd_u["cal_gtex_beta"].item())
    del ck_u, sd_u

    preds_cache_path = Path(args.preds_cache) if args.preds_cache else None
    loaded_preds_from_cache = False
    if preds_cache_path is not None and preds_cache_path.exists():
        print(f"\n  [Preds Cache HIT] Loading precomputed 26-fold LOO predictions from {preds_cache_path}", flush=True)
        pc = np.load(preds_cache_path, allow_pickle=False)
        model_preds = {k[5:]: pc[k].astype(np.float64) for k in pc.files if k.startswith("pred_")}
        null_seed_preds = [pc[f"null_{i}"].astype(np.float64) for i in range(10)]
        frozen_both_logits_va = pc["frozen_both_logits_va"]
        frozen_phi_logits_va = pc["frozen_phi_logits_va"]
        fold_diagnostics = json.loads(str(pc["fold_diagnostics_json"].item()))
        pc.close()
        loaded_preds_from_cache = True
        null_seed_metrics_all = [
            evaluate_prediction_matrix(
                Y_va_44, p_n, seen44_tissues, seen_organs,
                boot_organ_reps=0, boot_2way_reps=0, seed=args.seed + si,
            )
            for si, p_n in enumerate(null_seed_preds)
        ]

    if not loaded_preds_from_cache:
        print("\n--- [Extract] Precomputing Frozen Backbone Features (strict float32) ---", flush=True)
        used_loci = np.concatenate([tr_loci, va_loci])
        cache_path = Path(args.feature_cache) if args.feature_cache else None
        feats = extract_or_load_backbone_features(
            used_loci, h5_path, unified_ckpt_path, fcis_ckpt_path, rbp_ckpt_path, cache_path
        )

        tr_sl = slice(0, n_tr)
        va_sl = slice(n_tr, n_tr + n_va)

        Y_tr_all_44 = gtex_pdui_44[tr_loci_all].astype(np.float64)
        Y_tr_44 = gtex_pdui_44[tr_loci].astype(np.float64)

        # Precompute per-tissue Gram matrices ONCE across the 44 tissues (for millisecond 26-fold LOO!)
        print("\n--- [Precompute] Per-Tissue Gram Matrices & Per-Tissue Optimal Global-Length Scalars on chr1-17 ---", flush=True)
        t_pre = time.time()
        grams_uni = PrecomputedGeneGrams(feats["X_uni"][tr_sl], feats["X_uni"][va_sl], Y_tr_44)
        grams_blind = PrecomputedGeneGrams(feats["X_blind"][tr_sl], feats["X_blind"][va_sl], Y_tr_44)
        grams_blind_rbp_only = PrecomputedGeneGrams(feats["X_blind"][tr_sl, :252], feats["X_blind"][va_sl, :252], Y_tr_44)
        grams_geom_bio_only = PrecomputedGeneGrams(feats["X_blind"][tr_sl, 252:], feats["X_blind"][va_sl, 252:], Y_tr_44)
        tr_exact_mask = tr_tiers == "exact_match"
        grams_uni_exact = PrecomputedGeneGrams(feats["X_uni"][tr_sl][tr_exact_mask], feats["X_uni"][va_sl], Y_tr_44[tr_exact_mask])

        cov_tr = feats["cov_phi_u"][tr_sl].astype(np.float64)
        cov_va = feats["cov_phi_u"][va_sl].astype(np.float64)
        XtX_cov_per_t = np.zeros((44, 126, 126), dtype=np.float64)
        for t in range(44):
            ok = np.isfinite(Y_tr_44[:, t])
            if ok.sum() >= 10:
                Xt = cov_tr[ok]
                XtX_cov_per_t[t] = Xt.T @ Xt

        g_star_44 = fit_per_tissue_optimal_gl_scalar(
            feats["s_base"][tr_sl], feats["rel_pos"][tr_sl], feats["wui_w"][tr_sl],
            feats["valid_mask"][tr_sl], Y_tr_44, cal_kappa_u, cal_beta_u,
        )
        print(f"  Precomputed Gram matrices & g*_t (range [{g_star_44.min():+.3f}, {g_star_44.max():+.3f}]) in {time.time() - t_pre:.1f}s", flush=True)

        print("\n--- [Part 1] Running 26-Organ-Group Leave-One-Organ-Out on chr18-19 ---", flush=True)
        model_preds: dict[str, np.ndarray] = {
            "expr_ridge_mean_only": np.full((n_va, 44), np.nan, dtype=np.float64),
            "loo_global_len_softmax": np.full((n_va, 44), np.nan, dtype=np.float64),
            "diagonal_phi_ridge_loo": np.full((n_va, 44), np.nan, dtype=np.float64),
            "diagonal_phi_over_glsoftmax_loo": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_mean_plus_lowrank_r2": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_mean_plus_lowrank_r4": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_glsoftmax_plus_lowrank_r2": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_glsoftmax_plus_lowrank_r4": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_lowrank_r2_residual_only": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_lowrank_r4_residual_only": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_lowrank_r2_trained_exact_only": np.full((n_va, 44), np.nan, dtype=np.float64),
            "closedform_lowrank_r4_trained_exact_only": np.full((n_va, 44), np.nan, dtype=np.float64),
            "nonlinear_lowrank_r2": np.full((n_va, 44), np.nan, dtype=np.float64),
            "nonlinear_lowrank_r4": np.full((n_va, 44), np.nan, dtype=np.float64),
            "tissue_blind_mean_plus_lowrank_r2": np.full((n_va, 44), np.nan, dtype=np.float64),
            "tissue_blind_mean_plus_lowrank_r4": np.full((n_va, 44), np.nan, dtype=np.float64),
            "tissue_blind_rbp_only_lowrank_r2": np.full((n_va, 44), np.nan, dtype=np.float64),
            "tissue_blind_rbp_only_lowrank_r4": np.full((n_va, 44), np.nan, dtype=np.float64),
            "geom_bio_only_lowrank_r2": np.full((n_va, 44), np.nan, dtype=np.float64),
            "geom_bio_only_lowrank_r4": np.full((n_va, 44), np.nan, dtype=np.float64),
            "frozen_global_only_fold_z": np.full((n_va, 44), np.nan, dtype=np.float64),
            "frozen_phi_only_fold_z": np.full((n_va, 44), np.nan, dtype=np.float64),
            "frozen_both_fold_z": np.full((n_va, 44), np.nan, dtype=np.float64),
            "frozen_global_only_default_z": np.full((n_va, 44), np.nan, dtype=np.float64),
            "frozen_phi_only_default_z": np.full((n_va, 44), np.nan, dtype=np.float64),
            "frozen_both_default_z": np.full((n_va, 44), np.nan, dtype=np.float64),
            "oracle_chr1_17_tissue_mean": np.full((n_va, 44), np.nan, dtype=np.float64),
        }

        frozen_both_logits_va = np.zeros((n_va, 44, MAX_K), dtype=np.float32)
        frozen_phi_logits_va = np.zeros((n_va, 44, MAX_K), dtype=np.float32)
        Z_fold_ho_assembled = np.zeros((44, 126), dtype=np.float64)

        w_all44 = organ_balanced_weights(seen_organs)
        mu_or, _, b_or, _ = fit_two_way_additive_als(Y_tr_all_44, col_weights=w_all44, n_iter=80)
        oracle_tis_mean = mu_or + b_or
        model_preds["oracle_chr1_17_tissue_mean"][:] = oracle_tis_mean[None, :]

        for m_tag, m_mode in [
            ("frozen_global_only_default_z", "global_only"),
            ("frozen_phi_only_default_z", "phi_only"),
            ("frozen_both_default_z", "both"),
        ]:
            p_def, _ = run_frozen_unified_decompositions(
                feats["s_base"][va_sl], feats["phi_rbp"][va_sl], feats["rel_pos"][va_sl],
                feats["wui_w"][va_sl], feats["valid_mask"][va_sl],
                Z_default_44, gamma_rbp_u, obs_gl_w_u, cal_kappa_u, cal_beta_u, mode=m_mode,
            )
            model_preds[m_tag] = p_def

        fold_diagnostics = {}
        t_loo = time.time()

        for fi, org_g in enumerate(uniq_organs):
            ho_cols = np.array([i for i, o in enumerate(seen_organs) if o == org_g], dtype=np.int64)
            tr_cols = np.array([i for i, o in enumerate(seen_organs) if o != org_g], dtype=np.int64)
            organs_tr = [seen_organs[int(i)] for i in tr_cols]
            w_tr = organ_balanced_weights(organs_tr)

            mu_f = A_log2_44[tr_cols].mean(axis=0, keepdims=True)
            sd_f = A_log2_44[tr_cols].std(axis=0, keepdims=True) + 1e-6
            Z_fold = (A_log2_44 - mu_f) / sd_f
            Z_tr = Z_fold[tr_cols]
            Z_ho = Z_fold[ho_cols]
            Z_fold_ho_assembled[ho_cols] = Z_ho

            mu_all_f, _, b_all_f, _ = fit_two_way_additive_als(Y_tr_all_44[:, tr_cols], col_weights=w_tr, n_iter=80)
            m_b0, m_coef, m_alpha, m_mse = fit_weighted_ridge_nested_organ_loo(Z_tr, mu_all_f + b_all_f, organs_tr)
            pred_mean_ho = m_b0 + Z_ho @ m_coef
            base_mean_ho = np.broadcast_to(pred_mean_ho[None, :], (n_va, len(ho_cols)))
            model_preds["expr_ridge_mean_only"][:, ho_cols] = base_mean_ho

            gl_b0, gl_coef, gl_alpha, gl_mse = fit_weighted_ridge_nested_organ_loo(Z_tr, g_star_44[tr_cols], organs_tr)
            gl_hat_tr = gl_b0 + Z_tr @ gl_coef
            gl_hat_ho = gl_b0 + Z_ho @ gl_coef
            p_gl_tr = softmax_pdui_from_global_scalar(
                feats["s_base"][tr_sl], feats["rel_pos"][tr_sl], feats["wui_w"][tr_sl],
                feats["valid_mask"][tr_sl], gl_hat_tr, cal_kappa_u, cal_beta_u,
            )
            p_gl_ho = softmax_pdui_from_global_scalar(
                feats["s_base"][va_sl], feats["rel_pos"][va_sl], feats["wui_w"][va_sl],
                feats["valid_mask"][va_sl], gl_hat_ho, cal_kappa_u, cal_beta_u,
            )
            model_preds["loo_global_len_softmax"][:, ho_cols] = p_gl_ho

            Y_tr_fold = Y_tr_44[:, tr_cols]
            _, _, _, E_tr = fit_two_way_additive_als(Y_tr_fold, col_weights=w_tr, n_iter=80)
            Y_res_gl = Y_tr_fold - p_gl_tr
            _, _, _, E_tr_post_gl = fit_two_way_additive_als(Y_res_gl, col_weights=w_tr, n_iter=80)

            cf_full, cf_res, V_cf, U_cf, cf_diag = fit_closedform_lowrank_from_grams(
                grams_uni, tr_cols, E_tr, Z_tr, Z_ho, organs_tr, base_mean_ho, ranks=(2, 4)
            )
            model_preds["closedform_mean_plus_lowrank_r2"][:, ho_cols] = cf_full[2]
            model_preds["closedform_mean_plus_lowrank_r4"][:, ho_cols] = cf_full[4]
            model_preds["closedform_lowrank_r2_residual_only"][:, ho_cols] = cf_res[2]
            model_preds["closedform_lowrank_r4_residual_only"][:, ho_cols] = cf_res[4]

            cf_gl_full, _, V_post_gl, U_post_gl, cf_gl_diag = fit_closedform_lowrank_from_grams(
                grams_uni, tr_cols, E_tr_post_gl, Z_tr, Z_ho, organs_tr, p_gl_ho, ranks=(2, 4)
            )
            model_preds["closedform_glsoftmax_plus_lowrank_r2"][:, ho_cols] = cf_gl_full[2]
            model_preds["closedform_glsoftmax_plus_lowrank_r4"][:, ho_cols] = cf_gl_full[4]

            _, _, _, E_tr_ex = fit_two_way_additive_als(Y_tr_fold[tr_exact_mask], col_weights=w_tr, n_iter=80)
            cf_ex_full, _, _, _, _ = fit_closedform_lowrank_from_grams(
                grams_uni_exact, tr_cols, E_tr_ex, Z_tr, Z_ho, organs_tr, base_mean_ho, ranks=(2, 4)
            )
            model_preds["closedform_lowrank_r2_trained_exact_only"][:, ho_cols] = cf_ex_full[2]
            model_preds["closedform_lowrank_r4_trained_exact_only"][:, ho_cols] = cf_ex_full[4]

            pred_diag_ho, diag_info = fit_diagonal_phi_ridge_from_grams(
                cov_tr, cov_va, XtX_cov_per_t, tr_cols, E_tr, Z_tr, Z_ho, organs_tr, base_mean_ho
            )
            pred_diag_gl_ho, _ = fit_diagonal_phi_ridge_from_grams(
                cov_tr, cov_va, XtX_cov_per_t, tr_cols, E_tr_post_gl, Z_tr, Z_ho, organs_tr, p_gl_ho
            )
            model_preds["diagonal_phi_ridge_loo"][:, ho_cols] = pred_diag_ho
            model_preds["diagonal_phi_over_glsoftmax_loo"][:, ho_cols] = pred_diag_gl_ho

            tb_full, _, _, _, tb_diag = fit_closedform_lowrank_from_grams(
                grams_blind, tr_cols, E_tr, Z_tr, Z_ho, organs_tr, base_mean_ho, ranks=(2, 4)
            )
            model_preds["tissue_blind_mean_plus_lowrank_r2"][:, ho_cols] = tb_full[2]
            model_preds["tissue_blind_mean_plus_lowrank_r4"][:, ho_cols] = tb_full[4]

            tbr_full, _, _, _, _ = fit_closedform_lowrank_from_grams(
                grams_blind_rbp_only, tr_cols, E_tr, Z_tr, Z_ho, organs_tr, base_mean_ho, ranks=(2, 4)
            )
            model_preds["tissue_blind_rbp_only_lowrank_r2"][:, ho_cols] = tbr_full[2]
            model_preds["tissue_blind_rbp_only_lowrank_r4"][:, ho_cols] = tbr_full[4]

            gb_full, _, _, _, _ = fit_closedform_lowrank_from_grams(
                grams_geom_bio_only, tr_cols, E_tr, Z_tr, Z_ho, organs_tr, base_mean_ho, ranks=(2, 4), gene_ridge_lambda=200.0
            )
            model_preds["geom_bio_only_lowrank_r2"][:, ho_cols] = gb_full[2]
            model_preds["geom_bio_only_lowrank_r4"][:, ho_cols] = gb_full[4]

            for rk in (2, 4):
                p_nl = fit_nonlinear_softmax_lowrank_adapter(
                    feats["s_base"][tr_sl], feats["phi_rbp"][tr_sl], feats["rel_pos"][tr_sl],
                    feats["wui_w"][tr_sl], feats["valid_mask"][tr_sl], Y_tr_fold, Z_tr,
                    feats["s_base"][va_sl], feats["phi_rbp"][va_sl], feats["rel_pos"][va_sl],
                    feats["wui_w"][va_sl], feats["valid_mask"][va_sl], Z_ho,
                    organs_tr, gl_coef, gl_b0, V_post_gl, U_post_gl,
                    cal_kappa_u, cal_beta_u, rank=rk,
                    n_steps=int(args.nonlinear_steps), batch_size=256, seed=args.seed + fi * 17 + rk,
                )
                model_preds[f"nonlinear_lowrank_r{rk}"][:, ho_cols] = p_nl

            p_gl_f, _ = run_frozen_unified_decompositions(
                feats["s_base"][va_sl], feats["phi_rbp"][va_sl], feats["rel_pos"][va_sl],
                feats["wui_w"][va_sl], feats["valid_mask"][va_sl],
                Z_ho, gamma_rbp_u, obs_gl_w_u, cal_kappa_u, cal_beta_u, mode="global_only",
            )
            p_ph_f, l_ph_f = run_frozen_unified_decompositions(
                feats["s_base"][va_sl], feats["phi_rbp"][va_sl], feats["rel_pos"][va_sl],
                feats["wui_w"][va_sl], feats["valid_mask"][va_sl],
                Z_ho, gamma_rbp_u, obs_gl_w_u, cal_kappa_u, cal_beta_u, mode="phi_only",
            )
            p_bo_f, l_bo_f = run_frozen_unified_decompositions(
                feats["s_base"][va_sl], feats["phi_rbp"][va_sl], feats["rel_pos"][va_sl],
                feats["wui_w"][va_sl], feats["valid_mask"][va_sl],
                Z_ho, gamma_rbp_u, obs_gl_w_u, cal_kappa_u, cal_beta_u, mode="both",
            )
            model_preds["frozen_global_only_fold_z"][:, ho_cols] = p_gl_f
            model_preds["frozen_phi_only_fold_z"][:, ho_cols] = p_ph_f
            model_preds["frozen_both_fold_z"][:, ho_cols] = p_bo_f
            frozen_phi_logits_va[:, ho_cols, :] = l_ph_f
            frozen_both_logits_va[:, ho_cols, :] = l_bo_f

            fold_diagnostics[org_g] = {
                "n_tissues": int(len(ho_cols)),
                "tissues": [seen44_tissues[int(c)] for c in ho_cols],
                "true_chr1_17_als_mean": round(float(np.mean(oracle_tis_mean[ho_cols])), 4),
                "expr_ridge_pred_mean": round(float(np.mean(pred_mean_ho)), 4),
                "mean_ridge_alpha": float(m_alpha),
                "gl_ridge_alpha": float(gl_alpha),
                "gl_star_true_mean": round(float(np.mean(g_star_44[ho_cols])), 4),
                "gl_hat_pred_mean": round(float(np.mean(gl_hat_ho)), 4),
                "closedform_unified_diag": cf_diag,
                "closedform_post_gl_diag": cf_gl_diag,
                "diagonal_loo_diag": diag_info,
                "tissue_blind_diag": tb_diag,
            }
            if (fi + 1) in (1, 5, 10, 15, 20, 26):
                print(f"  Completed fold {fi+1:2d}/26 ({org_g:<30s}) in {time.time() - t_loo:.1f}s", flush=True)
            del p_gl_tr, Y_res_gl, E_tr, E_tr_post_gl, E_tr_ex
            gc.collect()

        print("\n--- [Null] Running 10-Seed Shuffled-Expression Null ---", flush=True)
        null_seed_metrics_all = []
        null_seed_preds = []
        for s_i in range(10):
            rng_n = np.random.default_rng(args.seed + 9000 + s_i)
            perm_t = rng_n.permutation(44)
            p_null, _ = run_frozen_unified_decompositions(
                feats["s_base"][va_sl], feats["phi_rbp"][va_sl], feats["rel_pos"][va_sl],
                feats["wui_w"][va_sl], feats["valid_mask"][va_sl],
                Z_fold_ho_assembled[perm_t], gamma_rbp_u, obs_gl_w_u, cal_kappa_u, cal_beta_u, mode="both",
            )
            null_seed_preds.append(p_null)
            null_seed_metrics_all.append(
                evaluate_prediction_matrix(
                    Y_va_44, p_null, seen44_tissues, seen_organs,
                    boot_organ_reps=0, boot_2way_reps=0, seed=args.seed + s_i,
                )
            )

        if preds_cache_path is not None:
            preds_cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_d = {f"pred_{k}": v.astype(np.float32) for k, v in model_preds.items()}
            for si, pn in enumerate(null_seed_preds):
                save_d[f"null_{si}"] = pn.astype(np.float32)
            save_d["frozen_both_logits_va"] = frozen_both_logits_va
            save_d["frozen_phi_logits_va"] = frozen_phi_logits_va
            save_d["fold_diagnostics_json"] = np.array(json.dumps(sanitize_json(fold_diagnostics)))
            np.savez(preds_cache_path, **save_d)
            print(f"  [Preds Cache SAVED] {preds_cache_path}", flush=True)

        del feats, grams_uni, grams_blind, grams_blind_rbp_only, grams_geom_bio_only, grams_uni_exact, cov_tr, cov_va, XtX_cov_per_t, Y_tr_all_44, Y_tr_44
        gc.collect()

    def _aggregate_null_metrics(m_list: list[dict]) -> dict:
        def _ms(vals):
            arr = np.array([v for v in vals if v is not None], dtype=np.float64)
            return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4)} if len(arr) else None

        return {
            "n_seeds": len(m_list),
            "pooled_within_gene_demeaned_all44_rho": _ms([m["pooled_within_gene_demeaned_all44_rho"] for m in m_list]),
            "pooled_within_gene_demeaned_nonbrain32_rho": _ms([m["pooled_within_gene_demeaned_nonbrain32_rho"] for m in m_list]),
            "double_centered_interaction_all44_rho": _ms([m["double_centered_interaction_all44_rho"] for m in m_list]),
            "cross_organ_pairs_all": {
                "mean_offset_mae": _ms([m["cross_organ_pairs_all"]["mean_offset_mae"] for m in m_list]),
                "mean_dir_acc_all": _ms([m["cross_organ_pairs_all"]["mean_dir_acc_all"] for m in m_list]),
                "gene_residual_mean_spearman_rho": _ms([m["cross_organ_pairs_all"]["gene_residual_mean_spearman_rho"] for m in m_list]),
            },
            "cross_organ_pairs_nonbrain": {
                "mean_offset_mae": _ms([m["cross_organ_pairs_nonbrain"]["mean_offset_mae"] for m in m_list]),
                "mean_dir_acc_all": _ms([m["cross_organ_pairs_nonbrain"]["mean_dir_acc_all"] for m in m_list]),
                "gene_residual_mean_spearman_rho": _ms([m["cross_organ_pairs_nonbrain"]["gene_residual_mean_spearman_rho"] for m in m_list]),
            },
        }

    # ------------------------------------------------------------------
    # Evaluate ALL Models on Overall chr18-19
    # ------------------------------------------------------------------
    print("\n--- [Eval] Computing Overall chr18-19 LOO Metrics & Cluster Bootstrap 95% CIs ---", flush=True)
    model_metadata = {
        "expr_ridge_mean_only": {"is_true_loo": True, "diagnostic_role": "true_loo_gene_constant_tissue_mean_baseline_all_7864_chr1_17"},
        "loo_global_len_softmax": {"is_true_loo": True, "diagnostic_role": "true_loo_global_length_scalar_through_sbase_softmax_no_rbp_binding"},
        "diagonal_phi_ridge_loo": {"is_true_loo": True, "diagnostic_role": "true_loo_diagonal_phi_by_expr_control_over_mean"},
        "diagonal_phi_over_glsoftmax_loo": {"is_true_loo": True, "diagnostic_role": "true_loo_diagonal_phi_by_expr_control_over_glsoftmax"},
        "closedform_mean_plus_lowrank_r2": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r2_on_unified_phi_and_pbase"},
        "closedform_mean_plus_lowrank_r4": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r4_on_unified_phi_and_pbase"},
        "closedform_glsoftmax_plus_lowrank_r2": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r2_rbp_residual_over_glsoftmax"},
        "closedform_glsoftmax_plus_lowrank_r4": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r4_rbp_residual_over_glsoftmax"},
        "closedform_lowrank_r2_residual_only": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r2_gene_residual_component_only"},
        "closedform_lowrank_r4_residual_only": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r4_gene_residual_component_only"},
        "closedform_lowrank_r2_trained_exact_only": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r2_trained_strictly_on_exact_match_chr1_17"},
        "closedform_lowrank_r4_trained_exact_only": {"is_true_loo": True, "diagnostic_role": "true_loo_lowrank_r4_trained_strictly_on_exact_match_chr1_17"},
        "nonlinear_lowrank_r2": {"is_true_loo": True, "diagnostic_role": "true_loo_warmstarted_pytorch_softmax_logit_lowrank_r2_adapter"},
        "nonlinear_lowrank_r4": {"is_true_loo": True, "diagnostic_role": "true_loo_warmstarted_pytorch_softmax_logit_lowrank_r4_adapter"},
        "tissue_blind_mean_plus_lowrank_r2": {"is_true_loo": True, "diagnostic_role": "true_loo_100pct_gtex_blind_backbone_lowrank_r2"},
        "tissue_blind_mean_plus_lowrank_r4": {"is_true_loo": True, "diagnostic_role": "true_loo_100pct_gtex_blind_backbone_lowrank_r4"},
        "tissue_blind_rbp_only_lowrank_r2": {"is_true_loo": True, "diagnostic_role": "true_loo_100pct_gtex_blind_rbp_loc_wid_only_lowrank_r2"},
        "tissue_blind_rbp_only_lowrank_r4": {"is_true_loo": True, "diagnostic_role": "true_loo_100pct_gtex_blind_rbp_loc_wid_only_lowrank_r4"},
        "geom_bio_only_lowrank_r2": {"is_true_loo": True, "diagnostic_role": "true_loo_utr_geometry_and_bio_only_no_rbp_lowrank_r2"},
        "geom_bio_only_lowrank_r4": {"is_true_loo": True, "diagnostic_role": "true_loo_utr_geometry_and_bio_only_no_rbp_lowrank_r4"},
        "frozen_global_only_fold_z": {"is_true_loo": False, "diagnostic_role": "in_tissue_upper_bound_original_unified_ckpt_saw_44_tissues_fold_z"},
        "frozen_phi_only_fold_z": {"is_true_loo": False, "diagnostic_role": "in_tissue_upper_bound_original_unified_ckpt_saw_44_tissues_fold_z"},
        "frozen_both_fold_z": {"is_true_loo": False, "diagnostic_role": "in_tissue_upper_bound_original_unified_ckpt_saw_44_tissues_fold_z"},
        "frozen_global_only_default_z": {"is_true_loo": False, "diagnostic_role": "in_tissue_upper_bound_original_unified_ckpt_saw_44_tissues_default_z"},
        "frozen_phi_only_default_z": {"is_true_loo": False, "diagnostic_role": "in_tissue_upper_bound_original_unified_ckpt_saw_44_tissues_default_z"},
        "frozen_both_default_z": {"is_true_loo": False, "diagnostic_role": "in_tissue_upper_bound_original_unified_ckpt_saw_44_tissues_default_z"},
        "oracle_chr1_17_tissue_mean": {"is_true_loo": False, "diagnostic_role": "oracle_chr1_17_tissue_mean_scalar_ceiling_not_zeroshot"},
    }

    skip_2way_overall = {
        "closedform_lowrank_r2_residual_only",
        "closedform_lowrank_r4_residual_only",
        "frozen_global_only_default_z",
        "frozen_phi_only_default_z",
        "frozen_both_default_z",
    }
    part1_overall = {}
    for m_name, p_mat in model_preds.items():
        if np.isnan(p_mat).all():
            continue
        b2_n = 0 if m_name in skip_2way_overall else int(args.boot_2way_reps)
        res_m = evaluate_prediction_matrix(
            Y_va_44, p_mat, seen44_tissues, seen_organs,
            boot_organ_reps=int(args.boot_organ_reps),
            boot_2way_reps=b2_n,
            seed=args.seed,
        )
        res_m.update(model_metadata[m_name])
        part1_overall[m_name] = res_m
        gc.collect()
        ca = res_m["cross_organ_pairs_all"]
        cn = res_m["cross_organ_pairs_nonbrain"]
        print(
            f"  [{m_name:<40s}] dm_rho44={res_m['pooled_within_gene_demeaned_all44_rho']:+.4f} "
            f"dc_rho44={res_m['double_centered_interaction_all44_rho']:+.4f} | "
            f"all871: mae={ca['mean_offset_mae']:.4f} dir={ca['mean_dir_acc_all']*100:5.1f}% "
            f"res_rho={ca['gene_residual_mean_spearman_rho']:+.4f} {ca['gene_residual_2way_cluster_ci95']} | "
            f"nb487: res_rho={cn['gene_residual_mean_spearman_rho']:+.4f} {cn['gene_residual_2way_cluster_ci95']}",
            flush=True,
        )
    part1_overall["shuffled_expr_null_10seeds"] = _aggregate_null_metrics(null_seed_metrics_all)
    part1_overall["shuffled_expr_null_10seeds"]["is_true_loo"] = False
    part1_overall["shuffled_expr_null_10seeds"]["diagnostic_role"] = "permuted_tissue_expression_null_over_10_seeds"

    # Per-organ fold summary across key models
    per_organ_perf = {}
    key_org_models = [
        "expr_ridge_mean_only",
        "loo_global_len_softmax",
        "diagonal_phi_ridge_loo",
        "closedform_mean_plus_lowrank_r2",
        "closedform_glsoftmax_plus_lowrank_r2",
        "nonlinear_lowrank_r2",
        "tissue_blind_mean_plus_lowrank_r2",
        "frozen_global_only_fold_z",
        "frozen_phi_only_fold_z",
        "frozen_both_fold_z",
    ]
    for org_g in uniq_organs:
        ho_cols = np.array([i for i, o in enumerate(seen_organs) if o == org_g], dtype=np.int64)
        other_cols = np.array([i for i, o in enumerate(seen_organs) if o != org_g], dtype=np.int64)
        rec = {
            "n_tissues": int(len(ho_cols)),
            "tissues": [seen44_tissues[int(c)] for c in ho_cols],
            "models": {},
        }
        p_i_l = np.repeat(ho_cols, len(other_cols))
        p_j_l = np.tile(other_cols, len(ho_cols))
        dt = Y_va_44[:, p_i_l] - Y_va_44[:, p_j_l]
        for mn in key_org_models:
            pm = model_preds[mn]
            dp = pm[:, p_i_l] - pm[:, p_j_l]
            rhos = vectorized_masked_spearman(dt, dp, min_valid=10)
            ok = np.isfinite(rhos)
            pmask = np.isfinite(dt) & np.isfinite(dp)
            with np.errstate(all="ignore"):
                mo_t = np.nanmean(np.where(pmask, dt, np.nan), axis=0)
                mo_p = np.nanmean(np.where(pmask, dp, np.nan), axis=0)
            ok_m = np.isfinite(mo_t) & np.isfinite(mo_p)
            rec["models"][mn] = {
                "cross_organ_mean_offset_mae": round(float(np.mean(np.abs(mo_p[ok_m] - mo_t[ok_m]))), 5) if ok_m.any() else None,
                "cross_organ_mean_residual_rho": round(float(rhos[ok].mean()), 4) if ok.any() else None,
            }
        per_organ_perf[org_g] = rec

    # ------------------------------------------------------------------
    # Part 2B: Stratified LOO Metrics & Two-Way ANOVA by Event-Mapping Tier
    # ------------------------------------------------------------------
    print("\n--- [Part 2B] Stratifying LOO Metrics & Two-Way ANOVA by Event-Mapping Tier ---", flush=True)
    nonbrain_cols = np.array([i for i, o in enumerate(seen_organs) if o != "Brain"], dtype=np.int64)
    anova_results = {
        "overall_all44": compute_anova_and_svd(Y_va_44, "chr18_19_overall_all44"),
        "overall_nonbrain32": compute_anova_and_svd(Y_va_44[:, nonbrain_cols], "chr18_19_overall_nonbrain32"),
        "by_tier_all44": {},
        "by_tier_nonbrain32": {},
    }

    tier_masks = {
        "exact_match": va_tiers == "exact_match",
        "partial_match": va_tiers == "partial_match",
        "partial_both_pas_diluted_span": va_subtiers == "partial_both_pas_diluted_span",
        "partial_one_pas_only": va_subtiers == "partial_one_pas_only",
        "misaligned": va_tiers == "misaligned",
    }

    strat_models = [
        "expr_ridge_mean_only",
        "loo_global_len_softmax",
        "diagonal_phi_ridge_loo",
        "closedform_mean_plus_lowrank_r2",
        "closedform_mean_plus_lowrank_r4",
        "closedform_glsoftmax_plus_lowrank_r2",
        "closedform_glsoftmax_plus_lowrank_r4",
        "closedform_lowrank_r2_trained_exact_only",
        "closedform_lowrank_r4_trained_exact_only",
        "nonlinear_lowrank_r2",
        "nonlinear_lowrank_r4",
        "tissue_blind_mean_plus_lowrank_r2",
        "tissue_blind_mean_plus_lowrank_r4",
        "tissue_blind_rbp_only_lowrank_r2",
        "tissue_blind_rbp_only_lowrank_r4",
        "geom_bio_only_lowrank_r2",
        "geom_bio_only_lowrank_r4",
        "frozen_global_only_fold_z",
        "frozen_phi_only_fold_z",
        "frozen_both_fold_z",
        "oracle_chr1_17_tissue_mean",
    ]

    tier_2way_models = {
        "expr_ridge_mean_only",
        "loo_global_len_softmax",
        "diagonal_phi_ridge_loo",
        "closedform_mean_plus_lowrank_r2",
        "closedform_mean_plus_lowrank_r4",
        "closedform_lowrank_r2_trained_exact_only",
        "tissue_blind_mean_plus_lowrank_r4",
        "tissue_blind_rbp_only_lowrank_r4",
        "geom_bio_only_lowrank_r4",
        "frozen_global_only_fold_z",
        "frozen_phi_only_fold_z",
        "frozen_both_fold_z",
    }

    stratified_eval = {}
    for tname, tmask in tier_masks.items():
        n_t = int(tmask.sum())
        Y_sub = Y_va_44[tmask]
        anova_results["by_tier_all44"][tname] = compute_anova_and_svd(Y_sub, f"chr18_19_{tname}_all44")
        anova_results["by_tier_nonbrain32"][tname] = compute_anova_and_svd(Y_sub[:, nonbrain_cols], f"chr18_19_{tname}_nonbrain32")

        min_g = 5 if n_t < 60 else 10
        tier_res = {"n_loci": n_t, "models": {}}
        for mn in strat_models:
            pm = model_preds[mn]
            if np.isnan(pm).all():
                continue
            b2_tier = min(50, int(args.boot_2way_reps)) if mn in tier_2way_models else 0
            tier_res["models"][mn] = evaluate_prediction_matrix(
                Y_sub, pm[tmask], seen44_tissues, seen_organs,
                boot_organ_reps=int(args.boot_organ_reps),
                boot_2way_reps=b2_tier,
                min_pair_genes=min_g,
                seed=args.seed,
            )
            tier_res["models"][mn].update(model_metadata[mn])

        null_t_list = [
            evaluate_prediction_matrix(
                Y_sub, p_n[tmask], seen44_tissues, seen_organs,
                boot_organ_reps=0, boot_2way_reps=0, min_pair_genes=min_g, seed=args.seed + si,
            )
            for si, p_n in enumerate(null_seed_preds)
        ]
        tier_res["models"]["shuffled_expr_null_10seeds"] = _aggregate_null_metrics(null_t_list)
        stratified_eval[tname] = tier_res

        m_ex = tier_res["models"]
        print(
            f"  [Tier {tname:<30s} n={n_t:3d}] "
            f"mean_dm={m_ex['expr_ridge_mean_only']['pooled_within_gene_demeaned_all44_rho']:+.3f} | "
            f"gl_sm(all={m_ex['loo_global_len_softmax']['cross_organ_pairs_all']['gene_residual_mean_spearman_rho']:+.3f}, nb={m_ex['loo_global_len_softmax']['cross_organ_pairs_nonbrain']['gene_residual_mean_spearman_rho']:+.3f}) | "
            f"gl+lr2(all={m_ex['closedform_glsoftmax_plus_lowrank_r2']['cross_organ_pairs_all']['gene_residual_mean_spearman_rho']:+.3f}, nb={m_ex['closedform_glsoftmax_plus_lowrank_r2']['cross_organ_pairs_nonbrain']['gene_residual_mean_spearman_rho']:+.3f}) | "
            f"tb_r2(all={m_ex['tissue_blind_mean_plus_lowrank_r2']['cross_organ_pairs_all']['gene_residual_mean_spearman_rho']:+.3f}, nb={m_ex['tissue_blind_mean_plus_lowrank_r2']['cross_organ_pairs_nonbrain']['gene_residual_mean_spearman_rho']:+.3f}) | "
            f"frz_phi(all={m_ex['frozen_phi_only_fold_z']['cross_organ_pairs_all']['gene_residual_mean_spearman_rho']:+.3f}, nb={m_ex['frozen_phi_only_fold_z']['cross_organ_pairs_nonbrain']['gene_residual_mean_spearman_rho']:+.3f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part 2C: Zero-Parameter Event-Aligned 2-PAS Readout Diagnostic
    # ------------------------------------------------------------------
    print("\n--- [Part 2C] Zero-Parameter Matched-2PAS Readout Diagnostic (WUI vs Matched-2PAS) ---", flush=True)
    va_map_df = map_by_locus.loc[va_loci].reset_index(drop=True)
    both_pas_ok = (
        va_map_df["lifted_ok"].values
        & (va_map_df["d_near_p"].values <= 250)
        & (va_map_df["d_near_d"].values <= 250)
        & (va_map_df["k_prox"].values != va_map_df["k_dist"].values)
    )
    readout_diag = {}
    kappa_pos = float(F.softplus(torch.tensor(cal_kappa_u)).item())
    for subset_name, smask in [
        ("all_both_pas_matched", both_pas_ok),
        ("exact_match", both_pas_ok & (va_tiers == "exact_match")),
        ("partial_both_pas_diluted_span", both_pas_ok & (va_subtiers == "partial_both_pas_diluted_span")),
    ]:
        idxs = np.flatnonzero(smask)
        kp_arr = va_map_df["k_prox"].values[idxs].astype(np.int64)
        kd_arr = va_map_df["k_dist"].values[idxs].astype(np.int64)
        ar = np.arange(len(idxs))
        sub_out = {"n_loci": int(len(idxs))}
        for tag_l, l_arr, full_p in [
            ("frozen_both_fold_z", frozen_both_logits_va, model_preds["frozen_both_fold_z"]),
            ("frozen_phi_only_fold_z", frozen_phi_logits_va, model_preds["frozen_phi_only_fold_z"]),
        ]:
            l_sub = l_arr[idxs]
            lp = l_sub[ar, :, kp_arr]
            ld = l_sub[ar, :, kd_arr]
            p_2pas = 1.0 / (1.0 + np.exp(-np.clip(kappa_pos * (ld - lp) + cal_beta_u, -30.0, 30.0)))
            m_full = evaluate_prediction_matrix(
                Y_va_44[idxs], full_p[idxs], seen44_tissues, seen_organs,
                boot_organ_reps=200, boot_2way_reps=0, seed=args.seed,
            )
            m_2pas = evaluate_prediction_matrix(
                Y_va_44[idxs], p_2pas, seen44_tissues, seen_organs,
                boot_organ_reps=200, boot_2way_reps=0, seed=args.seed,
            )
            sub_out[tag_l] = {
                "full_locus_wui": {
                    "dm_rho44": m_full["pooled_within_gene_demeaned_all44_rho"],
                    "dc_rho44": m_full["double_centered_interaction_all44_rho"],
                    "all_pair_res_rho": m_full["cross_organ_pairs_all"]["gene_residual_mean_spearman_rho"],
                    "nonbrain_pair_res_rho": m_full["cross_organ_pairs_nonbrain"]["gene_residual_mean_spearman_rho"],
                },
                "matched_2pas_readout": {
                    "dm_rho44": m_2pas["pooled_within_gene_demeaned_all44_rho"],
                    "dc_rho44": m_2pas["double_centered_interaction_all44_rho"],
                    "all_pair_res_rho": m_2pas["cross_organ_pairs_all"]["gene_residual_mean_spearman_rho"],
                    "nonbrain_pair_res_rho": m_2pas["cross_organ_pairs_nonbrain"]["gene_residual_mean_spearman_rho"],
                },
            }
        readout_diag[subset_name] = sub_out
        fb_w = sub_out["frozen_both_fold_z"]["full_locus_wui"]
        fb_2 = sub_out["frozen_both_fold_z"]["matched_2pas_readout"]
        fp_w = sub_out["frozen_phi_only_fold_z"]["full_locus_wui"]
        fp_2 = sub_out["frozen_phi_only_fold_z"]["matched_2pas_readout"]
        print(
            f"  [{subset_name:<30s} n={len(idxs):3d}] "
            f"both: WUI(all={fb_w['all_pair_res_rho']:+.4f}, nb={fb_w['nonbrain_pair_res_rho']:+.4f}) -> 2PAS(all={fb_2['all_pair_res_rho']:+.4f}, nb={fb_2['nonbrain_pair_res_rho']:+.4f}) | "
            f"phi: WUI(all={fp_w['all_pair_res_rho']:+.4f}, nb={fp_w['nonbrain_pair_res_rho']:+.4f}) -> 2PAS(all={fp_2['all_pair_res_rho']:+.4f}, nb={fp_2['nonbrain_pair_res_rho']:+.4f})",
            flush=True,
        )

    out_payload = {
        "diagnostic_gate": "P0-C: GTEx 44-Seen-Tissue Leave-Organ-Out & PDUI Event-Mapping Audit",
        "zero_leakage_attestation": {
            "heldout_6_gtex_tissues_excluded": heldout_6,
            "n_seen_tissues_used": int(len(seen44_tissues)),
            "n_organ_groups": int(len(uniq_organs)),
            "splits_used": ["chr1-17 (split==0) for fitting", "chr18-19 (split==1) for evaluation"],
            "chr20_22_split2_touched": False,
            "heldout_6_tissues_touched": False,
            "frozen_unified_ckpt_caveat": (
                "checkpoints/causal_v2/immunoaso_unified_best_ema.pt was trained on all 44 seen GTEx "
                "tissues on chr1-17. Therefore frozen_* models evaluated on the 44 seen tissues are "
                "IN-TISSUE UPPER-BOUND DIAGNOSTICS (not true leave-organ-out). True leave-organ-out "
                "models are expr_ridge_mean_only, loo_global_len_softmax, diagonal_phi_*_loo, "
                "closedform_*_lowrank_*, nonlinear_lowrank_*, and the 100% GTEx-blind "
                "tissue_blind_mean_plus_lowrank_*."
            ),
            "n_train_loci_pdui_all": int(len(tr_loci_all)),
            "n_train_loci_backbone_probes": int(n_tr),
            "n_val_loci_all": int(n_va),
            "max_train_loci_cap": int(args.max_train_loci),
        },
        "organ_groups_26": {
            o: [seen44_tissues[i] for i in range(44) if seen_organs[i] == o]
            for o in uniq_organs
        },
        "part1_loo_overall_chr18_19": part1_overall,
        "part1_per_organ_fold_performance": per_organ_perf,
        "part1_fold_fit_diagnostics": fold_diagnostics,
        "part2_event_mapping_audit": mapping_audit,
        "part2_stratified_loo_by_mapping_tier": stratified_eval,
        "part2_matched_2pas_readout_diagnostic": readout_diag,
        "part2_pdui_two_way_anova_and_svd": anova_results,
        "runtime_sec": round(time.time() - t_global, 1),
    }

    out_clean = sanitize_json(out_payload)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(out_clean, indent=2, allow_nan=False)
    out_path.write_text(serialized, encoding="utf-8")
    print(f"\n=== [P0-C COMPLETE] Wrote strict RFC-8259 JSON ({len(serialized)/1024:.1f} KB) to {out_path} in {out_clean['runtime_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
