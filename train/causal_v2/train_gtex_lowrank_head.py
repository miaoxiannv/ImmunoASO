#!/usr/bin/env python3
"""
Route C: GTEx-Blind Low-Rank Tissue-APA Head Trainer & One-Shot Held-Out Evaluator
==================================================================================
Implements Codex-approved Option 3A for decoupled zero-shot GTEx cross-tissue PDUI:
  1. Extracts 100% GTEx-blind locus features across all 11,305 loci in
     `data/causal_v2/phase2_pack/phase2_endogenous_loci.h5` using ONLY:
       - Frozen `CisEncoderV2` (`causal_apa_v2_fcis_v2_best_ema.pt`, ZERO GTEx exposure)
       - Frozen `RBPFoundationEncoder1024` (`rbp126_v3_1024nt_backbone.pt`, ZERO GTEx exposure)
       - Matched-2PAS sidecar (`phase2_gtex_matched2pas.npz`, built strictly from 44 seen tissues)
     Produces:
       - `x_all`  (N, 263): static cis-softmax Cov(wui_w, rloc) [126], Cov(wui_w, rwid) [126],
                            Var(wui_w) [1], E[bio] [8], log1p(span_bp) [1], n_valid_pas [1].
       - `x_pair` (N, 264): directional dist - prox rloc [126], rwid [126], bio [8],
                            rel_pos_prox [1], rel_pos_dist [1], log1p(dist_bp) [1],
                            f_cis[dist] - f_cis[prox] [1].
  2. Performs strict 26-organ-group Leave-One-Organ-Out (LOO) model selection on
     `chr1-17` (split == 0) -> `chr18-19` (split == 1) strictly inside the 44 seen GTEx
     tissues (ZERO contact with `chr20-22` or the 6 held-out GTEx tissues):
       - Ablates `readout_space` in {"pdui", "logit_pdui"}, `rank` in {2, 4},
         `gene_ridge_lambda` in {500, 1500, 4000}, and routing in
         {"expr_ridge_mean_only", "all", "pair", "hybrid"}.
  3. Refits the dev-locked configuration ONCE on all 44 seen GTEx tissues (`chr1-17` only),
     integrates `gtex_lowrank_head` into the single unified checkpoint while keeping ALL
     pre-existing `ImmunoASOUnified` parameters and buffers bit-for-bit identical
     (`max_abs_diff == 0.0`), and verifies cold-start `strict=True` reload parity.
  4. Runs a ONE-SHOT held-out evaluation on `chr20-22` x 6 held-out GTEx tissues across
     3 strata (`ALL`, `both_matched` [T0+T1], `exact_match` [T0]) with full 15-pair
     breakdowns, gene-clustered bootstrap 95% CIs, fair `expr_ridge_mean_only`, legacy
     `get_gtex_activity(use_delta=False)`, and explicitly labeled non-zero-shot oracle.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.causal_apa_v2 import (
    CisEncoderV2,
    GTEX_ALL_FEATURE_SPEC,
    GTEX_LOWRANK_FEATURE_VERSION,
    GTEX_PAIR_FEATURE_SPEC,
    ImmunoASOUnified,
    build_gtex_all_locus_features,
    build_gtex_pair_features,
    load_unified_checkpoint,
)
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

MAX_K = 16
NON_SIBLING_HELDOUT_SET = {
    "Liver",
    "Lung",
    "Spleen",
    "Cells_EBV-transformed_lymphocytes",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_json(obj: Any) -> Any:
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
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    r = float(pearsonr(a, b)[0])
    return 0.0 if not math.isfinite(r) else r


def safe_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0, 1.0
    r, p = spearmanr(a, b)
    r_f = 0.0 if not math.isfinite(float(r)) else float(r)
    p_f = 1.0 if not math.isfinite(float(p)) else float(p)
    return r_f, p_f


def organ_balanced_weights(organ_ids: np.ndarray) -> np.ndarray:
    """Inverse organ-group-size weights normalized to mean 1.0."""
    uniq, counts = np.unique(organ_ids, return_counts=True)
    cnt_map = {int(u): int(c) for u, c in zip(uniq, counts)}
    w = np.array([1.0 / cnt_map[int(o)] for o in organ_ids], dtype=np.float64)
    return w / max(float(w.mean()), 1e-12)


def fit_two_way_additive_als(
    Y: np.ndarray,
    col_weights: np.ndarray | None = None,
    n_iter: int = 80,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact alternating least squares for unbalanced two-way additive model:
        Y_{i,t} ~ mu + a_i + b_t
    subject to weighted zero-mean tissue effects sum_t w_t b_t = 0.
    """
    N, T = Y.shape
    M = np.isfinite(Y)
    w = np.ones(T, dtype=np.float64) if col_weights is None else np.asarray(col_weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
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


def compute_within_gene_demeaned_corr(yt_mat: np.ndarray, yp_mat: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(yt_mat) & np.isfinite(yp_mat)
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
    return safe_pearson(yt_v, yp_v), safe_spearman(yt_v, yp_v)[0]


def compute_double_centered_corr(yt_mat: np.ndarray, yp_mat: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(yt_mat) & np.isfinite(yp_mat)
    if int(mask.sum()) < 20:
        return 0.0, 0.0
    yt_m = np.where(mask, yt_mat.astype(np.float64), np.nan)
    yp_m = np.where(mask, yp_mat.astype(np.float64), np.nan)
    _, _, _, rt = fit_two_way_additive_als(yt_m, n_iter=60)
    _, _, _, rp = fit_two_way_additive_als(yp_m, n_iter=60)
    v_t = rt[mask]
    v_p = rp[mask]
    return safe_pearson(v_t, v_p), safe_spearman(v_t, v_p)[0]


def vectorized_masked_spearman(A: np.ndarray, B: np.ndarray, min_valid: int = 10, chunk_cols: int = 64) -> np.ndarray:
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


def fit_weighted_ridge_nested_organ_loo(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    organ_ids_tr: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
) -> tuple[float, np.ndarray, float, float]:
    """
    Weighted ridge regression with unpenalized intercept and nested inner
    leave-one-organ-group-out CV strictly inside training tissues.
    """
    n, d = X_tr.shape
    w = organ_balanced_weights(organ_ids_tr)
    uniq_orgs = np.unique(organ_ids_tr)
    I_d = np.eye(d, dtype=np.float64)

    def _solve(Xm: np.ndarray, ym: np.ndarray, wm: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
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

    best_alpha = float(alphas[0])
    best_mse = float("inf")
    for alpha in alphas:
        sq_errs = []
        for o in uniq_orgs:
            ho = organ_ids_tr == o
            tr = ~ho
            if int(tr.sum()) < 3:
                continue
            b0, b = _solve(X_tr[tr], y_tr[tr], organ_balanced_weights(organ_ids_tr[tr]), alpha)
            pred_ho = b0 + X_tr[ho] @ b
            sq_errs.append(float(np.mean((pred_ho - y_tr[ho]) ** 2)))
        mse = float(np.mean(sq_errs)) if sq_errs else float("inf")
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)

    inter_f, coef_f = _solve(X_tr, y_tr, w, best_alpha)
    return inter_f, coef_f, best_alpha, best_mse


def fit_gene_baseline_ridge(
    X_norm: np.ndarray,
    y_gene: np.ndarray,
    valid_mask: np.ndarray,
    lam: float = 1000.0,
) -> tuple[float, np.ndarray]:
    """Fit static GTEx-blind gene-baseline ridge predictor on chr1-17 ALS gene means."""
    ok = valid_mask & np.isfinite(y_gene)
    Xo = X_norm[ok].astype(np.float64)
    yo = y_gene[ok].astype(np.float64)
    if len(yo) < 20:
        return 0.5, np.zeros(X_norm.shape[1], dtype=np.float64)
    x_mu = Xo.mean(axis=0, keepdims=True)
    y_mu = float(yo.mean())
    Xc = Xo - x_mu
    yc = yo - y_mu
    D = Xo.shape[1]
    A = Xc.T @ Xc + float(lam) * np.eye(D, dtype=np.float64)
    w = np.linalg.solve(A, Xc.T @ yc)
    b0 = y_mu - float((x_mu[0] @ w))
    return float(b0), w


def transform_target_space(Y: np.ndarray, readout_space: str, logit_eps: float = 0.02) -> np.ndarray:
    if readout_space == "pdui":
        return Y.astype(np.float64, copy=True)
    if readout_space == "logit_pdui":
        Yc = np.clip(Y.astype(np.float64), logit_eps, 1.0 - logit_eps)
        return np.where(np.isfinite(Y), np.log(Yc / (1.0 - Yc)), np.nan)
    raise ValueError(f"Unsupported readout_space: {readout_space}")


def inverse_target_space(S: np.ndarray, readout_space: str, clamp_pdui: bool = True) -> np.ndarray:
    if readout_space == "pdui":
        return np.clip(S, 0.0, 1.0) if clamp_pdui else S
    if readout_space == "logit_pdui":
        return 1.0 / (1.0 + np.exp(-np.clip(S, -30.0, 30.0)))
    raise ValueError(f"Unsupported readout_space: {readout_space}")


def standardize_features_fit_apply(
    X_tr_raw: np.ndarray,
    X_eval_raw: np.ndarray | None = None,
    x_clip: float = 8.0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Fit mean/std strictly on training loci, impute non-finite to train mean, clip to [-x_clip, x_clip]."""
    Xf = X_tr_raw.astype(np.float64)
    finite = np.isfinite(Xf)
    with np.errstate(all="ignore"):
        mu = np.nanmean(np.where(finite, Xf, np.nan), axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    X_imp = np.where(finite, Xf, mu[None, :])
    sd = np.maximum(X_imp.std(axis=0), 1e-6)
    X_tr_n = np.clip((X_imp - mu[None, :]) / sd[None, :], -x_clip, x_clip)
    X_ev_n = None
    if X_eval_raw is not None:
        Xe = X_eval_raw.astype(np.float64)
        Xe_imp = np.where(np.isfinite(Xe), Xe, mu[None, :])
        X_ev_n = np.clip((Xe_imp - mu[None, :]) / sd[None, :], -x_clip, x_clip)
    return X_tr_n, X_ev_n, mu, sd


class PrecomputedGeneGrams:
    """Precompute per-tissue masked Gram matrices X_t^T X_t across seen-44 tissues for fast 26-fold LOO."""

    def __init__(self, X_tr_raw: np.ndarray, X_va_raw: np.ndarray, Y_tr_44: np.ndarray, x_clip: float = 8.0):
        self.X_tr, self.X_va, self.x_mu, self.x_sd = standardize_features_fit_apply(
            X_tr_raw, X_va_raw, x_clip=x_clip
        )
        self.N_tr, self.D = self.X_tr.shape
        self.XtX_full = self.X_tr.T @ self.X_tr
        self.M_44 = np.isfinite(Y_tr_44)
        self.T = Y_tr_44.shape[1]
        self.XtX_per_t = np.zeros((self.T, self.D, self.D), dtype=np.float64)
        for t in range(self.T):
            ok = self.M_44[:, t]
            if int(ok.sum()) >= 10:
                Xt = self.X_tr[ok]
                self.XtX_per_t[t] = Xt.T @ Xt


def fit_closedform_lowrank_params(
    grams: PrecomputedGeneGrams,
    tr_cols: np.ndarray,
    E_tr: np.ndarray,
    Z_tr: np.ndarray,
    organ_ids_tr: np.ndarray,
    max_rank: int,
    gene_ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Exact closed-form Reduced-Rank Bilinear Ridge:
      1. Per-tissue gene ridge W_gene[:, t] = (X_t^T X_t + lam_eff I)^-1 X_t^T E_t
      2. Organ-balanced weighted SVD of X_tr W_gene -> gene loadings U (D, r) and tissue scores B (T_tr, r)
      3. Nested-organ-LOO weighted ridge from Z_tr -> B[:, j] yielding V (126, r) and factor_bias (r,)
    """
    D = grams.D
    T_tr = len(tr_cols)
    w_tr = organ_balanced_weights(organ_ids_tr)
    I_d = np.eye(D, dtype=np.float64)

    W_gene = np.zeros((D, T_tr), dtype=np.float64)
    M_tr = np.isfinite(E_tr)
    for k_t, t_glob in enumerate(tr_cols):
        ok = M_tr[:, k_t]
        n_ok = int(ok.sum())
        if n_ok < 10:
            continue
        lam_eff = float(gene_ridge_lambda) * (n_ok / max(float(grams.N_tr), 1.0))
        rhs = grams.X_tr[ok].T @ E_tr[ok, k_t]
        W_gene[:, k_t] = np.linalg.solve(grams.XtX_per_t[int(t_glob)] + lam_eff * I_d, rhs)

    sw = np.sqrt(w_tr)
    G_mat = (sw[:, None] * (W_gene.T @ grams.XtX_full @ W_gene)) * sw[None, :]
    G_mat = 0.5 * (G_mat + G_mat.T)
    eigvals, eigvecs = np.linalg.eigh(G_mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    B_full = eigvecs[:, :max_rank] / sw[:, None]           # (T_tr, max_rank)
    U_full = W_gene @ (w_tr[:, None] * B_full)             # (D, max_rank)

    V_full = np.zeros((Z_tr.shape[1], max_rank), dtype=np.float64)
    fb_full = np.zeros(max_rank, dtype=np.float64)
    factor_alphas = []
    for j in range(max_rank):
        fb0, fcoef, falpha, _ = fit_weighted_ridge_nested_organ_loo(Z_tr, B_full[:, j], organ_ids_tr)
        fb_full[j] = float(fb0)
        V_full[:, j] = fcoef
        factor_alphas.append(float(falpha))

    diag = {
        "factor_ridge_alphas": factor_alphas,
        "top_svd_var_frac": [
            round(float(eigvals[j] / max(float(eigvals.sum()), 1e-12)), 4)
            for j in range(min(4, len(eigvals)))
        ],
    }
    return U_full, V_full, fb_full, diag


def evaluate_dev_44_matrix(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    organ_ids_44: np.ndarray,
    brain_organ_id: int,
    min_pair_genes: int = 10,
) -> dict[str, Any]:
    """Evaluate a (N_loci, 44) dev LOO prediction matrix on chr18-19."""
    N, T = Y_true.shape
    nonbrain_cols = np.flatnonzero(organ_ids_44 != brain_organ_id)

    dm_r_all, dm_rho_all = compute_within_gene_demeaned_corr(Y_true, Y_pred)
    dm_r_nb, dm_rho_nb = compute_within_gene_demeaned_corr(Y_true[:, nonbrain_cols], Y_pred[:, nonbrain_cols])
    dc_r_all, dc_rho_all = compute_double_centered_corr(Y_true, Y_pred)
    dc_r_nb, dc_rho_nb = compute_double_centered_corr(Y_true[:, nonbrain_cols], Y_pred[:, nonbrain_cols])

    pair_i, pair_j, pair_is_nb = [], [], []
    for i in range(T):
        for j in range(i + 1, T):
            if organ_ids_44[i] != organ_ids_44[j]:
                pair_i.append(i)
                pair_j.append(j)
                pair_is_nb.append((organ_ids_44[i] != brain_organ_id) and (organ_ids_44[j] != brain_organ_id))
    pair_i = np.array(pair_i, dtype=np.int64)
    pair_j = np.array(pair_j, dtype=np.int64)
    pair_is_nb = np.array(pair_is_nb, dtype=bool)

    diff_t = Y_true[:, pair_i] - Y_true[:, pair_j]
    diff_p = Y_pred[:, pair_i] - Y_pred[:, pair_j]
    pm = np.isfinite(diff_t) & np.isfinite(diff_p)
    valid_p = pm.sum(axis=0) >= min_pair_genes
    with np.errstate(all="ignore"):
        to = np.where(valid_p, np.nanmean(np.where(pm, diff_t, np.nan), axis=0), np.nan)
        po = np.where(valid_p, np.nanmean(np.where(pm, diff_p, np.nan), axis=0), np.nan)
    rhos = vectorized_masked_spearman(diff_t, diff_p, min_valid=min_pair_genes)

    def _sub(sel_mask: np.ndarray) -> dict[str, Any]:
        sel = sel_mask & valid_p
        n_p = int(sel.sum())
        if n_p == 0:
            return {"n_pairs": 0}
        to_s, po_s = to[sel], po[sel]
        mae = float(np.abs(po_s - to_s).mean())
        nz = np.abs(to_s) > 1e-12
        dir_acc = float((np.sign(po_s[nz]) == np.sign(to_s[nz])).mean()) if nz.any() else 0.0
        rv = rhos[sel]
        rv_ok = rv[np.isfinite(rv)]
        return {
            "n_pairs": n_p,
            "mean_offset_mae": round(mae, 5),
            "mean_dir_acc": round(dir_acc, 4),
            "gene_residual_mean_rho": round(float(rv_ok.mean()), 4) if len(rv_ok) else 0.0,
            "gene_residual_median_rho": round(float(np.median(rv_ok)), 4) if len(rv_ok) else 0.0,
            "gene_residual_frac_pos": round(float((rv_ok > 0.0).mean()), 4) if len(rv_ok) else 0.0,
        }

    return {
        "n_loci": int(N),
        "demeaned_all44_r": round(dm_r_all, 4),
        "demeaned_all44_rho": round(dm_rho_all, 4),
        "demeaned_nonbrain32_r": round(dm_r_nb, 4),
        "demeaned_nonbrain32_rho": round(dm_rho_nb, 4),
        "double_centered_all44_r": round(dc_r_all, 4),
        "double_centered_all44_rho": round(dc_rho_all, 4),
        "double_centered_nonbrain32_r": round(dc_r_nb, 4),
        "double_centered_nonbrain32_rho": round(dc_rho_nb, 4),
        "cross_organ_all": _sub(np.ones(len(pair_i), dtype=bool)),
        "cross_organ_nonbrain": _sub(pair_is_nb),
    }


def compute_dev_selection_score(metrics: dict[str, Any], baseline_mae: float) -> float:
    """
    Pre-specified leakage-free dev selection score on chr18-19 26-organ LOO:
    balances all-pair residual rho, non-brain residual rho, within-gene demeaned rho,
    and double-centered interaction rho while guarding against tissue-mean MAE drift.
    """
    ca = metrics["cross_organ_all"]
    cn = metrics["cross_organ_nonbrain"]
    mae_pen = max(0.0, float(ca["mean_offset_mae"]) - float(baseline_mae) - 0.002)
    return float(
        0.40 * float(ca["gene_residual_mean_rho"])
        + 0.30 * float(cn["gene_residual_mean_rho"])
        + 0.20 * float(metrics["demeaned_all44_rho"])
        + 0.10 * float(metrics["double_centered_all44_rho"])
        - 5.0 * mae_pen
    )


def evaluate_heldout6_matrix(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    heldout_names: list[str],
    n_boot: int = 1000,
    seed: int = 20261206,
    min_pair_genes: int = 10,
) -> dict[str, Any]:
    """
    Comprehensive one-shot evaluation on chr20-22 x 6 held-out GTEx tissues:
      - All 15 tissue pairs with paired valid n, true/pred mean diff, MAE, direction acc,
        and gene-specific residual Spearman rho.
      - Aggregate demeaned rho, double-centered r/rho, all-15-pair mean residual rho +
        gene-clustered bootstrap 95% CI, and non-sibling 6-pair mean residual rho + 95% CI.
    """
    N, T = Y_true.shape
    assert T == len(heldout_names) == 6
    ns_cols = np.array([i for i, t in enumerate(heldout_names) if t in NON_SIBLING_HELDOUT_SET], dtype=np.int64)

    dm_r_6, dm_rho_6 = compute_within_gene_demeaned_corr(Y_true, Y_pred)
    dm_r_ns, dm_rho_ns = compute_within_gene_demeaned_corr(Y_true[:, ns_cols], Y_pred[:, ns_cols])
    dc_r_6, dc_rho_6 = compute_double_centered_corr(Y_true, Y_pred)
    dc_r_ns, dc_rho_ns = compute_double_centered_corr(Y_true[:, ns_cols], Y_pred[:, ns_cols])

    pair_records = []
    pair_i, pair_j, pair_is_ns = [], [], []
    for i in range(T):
        for j in range(i + 1, T):
            pair_i.append(i)
            pair_j.append(j)
            is_ns = (heldout_names[i] in NON_SIBLING_HELDOUT_SET) and (heldout_names[j] in NON_SIBLING_HELDOUT_SET)
            pair_is_ns.append(is_ns)
            dt = Y_true[:, i] - Y_true[:, j]
            dp = Y_pred[:, i] - Y_pred[:, j]
            ok = np.isfinite(dt) & np.isfinite(dp)
            n_ok = int(ok.sum())
            if n_ok >= 3:
                dt_v, dp_v = dt[ok], dp[ok]
                t_mu = float(dt_v.mean())
                p_mu = float(dp_v.mean())
                mae_p = abs(p_mu - t_mu)
                dir_ok = bool(np.sign(p_mu) == np.sign(t_mu)) if abs(t_mu) > 1e-12 else None
                res_rho, res_p = safe_spearman(dt_v, dp_v)
                ge010 = np.abs(dt_v) >= 0.10
                ge010_n = int(ge010.sum())
                ge010_acc = round(float((np.sign(dp_v[ge010]) == np.sign(dt_v[ge010])).mean()), 4) if ge010_n >= 1 else None
            else:
                t_mu = p_mu = mae_p = None
                dir_ok = None
                res_rho, res_p = 0.0, 1.0
                ge010_n, ge010_acc = 0, None
            pair_records.append({
                "pair": f"{heldout_names[i]}_vs_{heldout_names[j]}",
                "tissue_a": heldout_names[i],
                "tissue_b": heldout_names[j],
                "is_non_sibling": bool(is_ns),
                "n_valid_paired": n_ok,
                "true_mean_diff": round(t_mu, 5) if t_mu is not None else None,
                "pred_mean_diff": round(p_mu, 5) if p_mu is not None else None,
                "mean_diff_abs_err": round(mae_p, 5) if mae_p is not None else None,
                "mean_direction_correct": dir_ok,
                "gene_residual_spearman_rho": round(res_rho, 4),
                "gene_residual_spearman_p": float(res_p),
                "n_abs_diff_ge_010": ge010_n,
                "dir_acc_abs_diff_ge_010": ge010_acc,
            })

    pair_i_arr = np.array(pair_i, dtype=np.int64)
    pair_j_arr = np.array(pair_j, dtype=np.int64)
    pair_is_ns_arr = np.array(pair_is_ns, dtype=bool)
    diff_t = Y_true[:, pair_i_arr] - Y_true[:, pair_j_arr]
    diff_p = Y_pred[:, pair_i_arr] - Y_pred[:, pair_j_arr]

    # Gene-clustered bootstrap 95% CIs across the 15 pairs and 6 non-sibling pairs
    rng = np.random.default_rng(seed)
    boot_all15 = []
    boot_ns6 = []
    pred_is_const = bool(np.nanmax(np.nanstd(diff_p, axis=0)) < 1e-12)
    if n_boot > 0 and N >= min_pair_genes:
        if pred_is_const:
            boot_all15 = [0.0] * n_boot
            boot_ns6 = [0.0] * n_boot
        else:
            for _ in range(n_boot):
                g_draw = rng.integers(0, N, size=N)
                rhos_b = vectorized_masked_spearman(diff_t[g_draw], diff_p[g_draw], min_valid=min_pair_genes, chunk_cols=15)
                ok_a = np.isfinite(rhos_b)
                if ok_a.any():
                    boot_all15.append(float(rhos_b[ok_a].mean()))
                ok_n = np.isfinite(rhos_b[pair_is_ns_arr])
                if ok_n.any():
                    boot_ns6.append(float(rhos_b[pair_is_ns_arr][ok_n].mean()))

    def _agg(sub_recs: list[dict], boot_vals: list[float]) -> dict[str, Any]:
        maes = [r["mean_diff_abs_err"] for r in sub_recs if r["mean_diff_abs_err"] is not None]
        dirs = [r["mean_direction_correct"] for r in sub_recs if r["mean_direction_correct"] is not None]
        rhos = [r["gene_residual_spearman_rho"] for r in sub_recs if r["n_valid_paired"] >= min_pair_genes]
        ci95 = None
        if len(boot_vals) >= 20:
            lo, hi = np.quantile(boot_vals, [0.025, 0.975])
            ci95 = [round(float(lo), 4), round(float(hi), 4)]
        return {
            "n_pairs": len(sub_recs),
            "mean_offset_mae": round(float(np.mean(maes)), 5) if maes else None,
            "mean_dir_acc": round(float(np.mean(dirs)), 4) if dirs else None,
            "mean_dir_hits": int(sum(1 for d in dirs if d)),
            "mean_residual_rho": round(float(np.mean(rhos)), 4) if rhos else 0.0,
            "median_residual_rho": round(float(np.median(rhos)), 4) if rhos else 0.0,
            "frac_pairs_positive_rho": round(float(np.mean([r > 0.0 for r in rhos])), 4) if rhos else 0.0,
            "gene_clustered_boot95_ci": ci95,
        }

    return {
        "n_loci": int(N),
        "n_obs": int((np.isfinite(Y_true) & np.isfinite(Y_pred)).sum()),
        "demeaned_6heldout_r": round(dm_r_6, 4),
        "demeaned_6heldout_rho": round(dm_rho_6, 4),
        "demeaned_4nonsibling_r": round(dm_r_ns, 4),
        "demeaned_4nonsibling_rho": round(dm_rho_ns, 4),
        "double_centered_6heldout_r": round(dc_r_6, 4),
        "double_centered_6heldout_rho": round(dc_rho_6, 4),
        "double_centered_4nonsibling_r": round(dc_r_ns, 4),
        "double_centered_4nonsibling_rho": round(dc_rho_ns, 4),
        "all_15_pairs": _agg(pair_records, boot_all15),
        "non_sibling_6_pairs": _agg([r for r in pair_records if r["is_non_sibling"]], boot_ns6),
        "per_pair_15": pair_records,
    }


@torch.no_grad()
def _build_gtex_feature_cache_manifest(
    h5_path: Path,
    sidecar_path: Path,
    fcis_ckpt_path: Path,
    rbp_ckpt_path: Path,
) -> dict[str, Any]:
    """Build deterministic provenance manifest hashing full H5, sidecar, and both frozen checkpoints."""
    with h5py.File(h5_path, "r") as hf:
        n_loci = int(len(hf["locus_slices"]))
        n_pas = int(len(hf["pas_coords"]))
    return {
        "feature_version": int(GTEX_LOWRANK_FEATURE_VERSION),
        "n_loci": n_loci,
        "n_pas": n_pas,
        "h5_size_bytes": int(h5_path.stat().st_size),
        "h5_sha256": sha256_file(h5_path),
        "sidecar_sha256": sha256_file(sidecar_path),
        "fcis_ckpt_sha256": sha256_file(fcis_ckpt_path),
        "rbp_ckpt_sha256": sha256_file(rbp_ckpt_path),
    }


def extract_or_load_gtex_blind_features(
    h5_path: Path,
    sidecar_path: Path,
    fcis_ckpt_path: Path,
    rbp_ckpt_path: Path,
    cache_path: Path | None,
    device: torch.device,
    batch_size_rbp: int = 256,
    batch_size_cis: int = 512,
) -> dict[str, Any]:
    """
    Extract 100% GTEx-blind features (`x_all` [N, 263], `x_pair` [N, 264]) across ALL
    11,305 loci using ONLY frozen MPRA `CisEncoderV2` + frozen ENCODE eCLIP
    `RBPFoundationEncoder1024`. ZERO GTEx-trained weights are loaded or consulted!
    """
    expected_manifest = _build_gtex_feature_cache_manifest(h5_path, sidecar_path, fcis_ckpt_path, rbp_ckpt_path)
    expected_manifest_json = json.dumps(expected_manifest, sort_keys=True)
    if cache_path is not None and cache_path.exists():
        loaded = dict(np.load(cache_path, allow_pickle=False))
        cached_manifest_raw = loaded.get("provenance_manifest_json")
        cached_manifest_str = str(cached_manifest_raw.item()) if cached_manifest_raw is not None else ""
        if (
            int(loaded.get("feature_version", np.array(0)).item()) == GTEX_LOWRANK_FEATURE_VERSION
            and cached_manifest_str == expected_manifest_json
        ):
            print(f"  [Cache HIT] Verified provenance manifest & loaded GTEx-blind features from {cache_path}", flush=True)
            loaded["provenance_manifest"] = expected_manifest
            loaded["cache_hit_verified"] = True
            return loaded
        print(f"  [Cache MISS] Provenance manifest mismatch or missing in {cache_path}; re-extracting cold...", flush=True)

    t0 = time.time()
    sc = dict(np.load(sidecar_path, allow_pickle=False))
    with h5py.File(h5_path, "r") as hf:
        slices = hf["locus_slices"][:]
        u1024 = hf["pas_1024_u8"][:]
        u205 = hf["pas_205_u8"][:]
        bio_f = hf["pas_bio"][:]
        coords_f = hf["pas_coords"][:].astype(np.int64)
        wui_w_f = hf["pas_wui_weights"][:]

    N_loci = len(slices)
    N_pas = len(u205)
    print(f"  [Extract GTEx-Blind] {N_loci:,} loci ({N_pas:,} PAS) on {device} (strict float32, TF32=OFF)...", flush=True)

    # 1. Frozen ENCODE eCLIP RBPFoundationEncoder1024 (ZERO GTEx exposure)
    ck_rbp = torch.load(rbp_ckpt_path, map_location="cpu", weights_only=False)
    rbp_model = RBPFoundationEncoder1024(
        n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])
    ).to(device, dtype=torch.float32).eval()
    rbp_model.load_state_dict(ck_rbp["model"], strict=True)

    rloc_flat = np.empty((N_pas, 126), dtype=np.float32)
    rwid_flat = np.empty((N_pas, 126), dtype=np.float32)
    for i in range(0, N_pas, batch_size_rbp):
        j = min(N_pas, i + batch_size_rbp)
        x1024 = F.one_hot(torch.from_numpy(u1024[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].contiguous().to(device, dtype=torch.float32)
        _, pl, pw = rbp_model.extract_embedding(x1024)
        rloc_flat[i:j] = pl.float().cpu().numpy()
        rwid_flat[i:j] = pw.float().cpu().numpy()
    del rbp_model, ck_rbp, u1024
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Frozen MPRA-only CisEncoderV2 (ZERO GTEx exposure)
    ck_fc = torch.load(fcis_ckpt_path, map_location="cpu", weights_only=False)
    fcis_model = CisEncoderV2(**ck_fc["config"]).to(device, dtype=torch.float32).eval()
    fcis_model.load_state_dict(ck_fc["model_state_dict"], strict=True)

    fcis_flat = np.empty(N_pas, dtype=np.float32)
    for i in range(0, N_pas, batch_size_cis):
        j = min(N_pas, i + batch_size_cis)
        x205 = F.one_hot(torch.from_numpy(u205[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].permute(0, 2, 1).contiguous().to(device, dtype=torch.float32)
        fcis_flat[i:j] = fcis_model.forward(x205, lib_ids=None)["f_cis"].float().cpu().numpy()
    del fcis_model, ck_fc, u205
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Pad loci & build exact x_all (263) and x_pair (264) using shared causal_apa_v2 builders
    fc_p = np.zeros((N_loci, MAX_K), dtype=np.float32)
    bio_p = np.zeros((N_loci, MAX_K, 8), dtype=np.float32)
    rloc_p = np.zeros((N_loci, MAX_K, 126), dtype=np.float32)
    rwid_p = np.zeros((N_loci, MAX_K, 126), dtype=np.float32)
    coords_p = np.zeros((N_loci, MAX_K), dtype=np.int64)
    wui_w_p = np.zeros((N_loci, MAX_K), dtype=np.float32)
    vm_p = np.zeros((N_loci, MAX_K), dtype=bool)

    for li in range(N_loci):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        s1 = s0 + K
        fc_p[li, :K] = fcis_flat[s0:s1]
        bio_p[li, :K] = bio_f[s0:s1]
        rloc_p[li, :K] = rloc_flat[s0:s1]
        rwid_p[li, :K] = rwid_flat[s0:s1]
        coords_p[li, :K] = coords_f[s0:s1]
        wui_w_p[li, :K] = wui_w_f[s0:s1]
        vm_p[li, :K] = True

    prox_idx = torch.from_numpy(sc["prox_pas_idx"].astype(np.int64))
    dist_idx = torch.from_numpy(sc["dist_pas_idx"].astype(np.int64))
    has_pair = torch.from_numpy(sc["has_valid_pair"].astype(bool))

    x_all_t = build_gtex_all_locus_features(
        torch.from_numpy(fc_p),
        torch.from_numpy(bio_p),
        torch.from_numpy(rloc_p),
        torch.from_numpy(rwid_p),
        torch.from_numpy(coords_p),
        torch.from_numpy(wui_w_p),
        torch.from_numpy(vm_p),
    )
    x_pair_t = build_gtex_pair_features(
        torch.from_numpy(fc_p),
        torch.from_numpy(bio_p),
        torch.from_numpy(rloc_p),
        torch.from_numpy(rwid_p),
        torch.from_numpy(coords_p),
        torch.from_numpy(wui_w_p),
        prox_idx,
        dist_idx,
        has_valid_pair=has_pair,
    )

    out = {
        "feature_version": np.array(GTEX_LOWRANK_FEATURE_VERSION, dtype=np.int64),
        "provenance_manifest_json": np.array(expected_manifest_json),
        "x_all": x_all_t.numpy().astype(np.float32),
        "x_pair": x_pair_t.numpy().astype(np.float32),
        "f_cis_mpra_padded": fc_p,
        "rbp_loc_padded": rloc_p,
        "rbp_wid_padded": rwid_p,
    }
    print(
        f"  [Extract Done] x_all={out['x_all'].shape}, x_pair={out['x_pair'].shape} in {time.time() - t0:.1f}s",
        flush=True,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **out)
        print(f"  [Cache SAVED] {cache_path} (manifest bound)", flush=True)
    out["provenance_manifest"] = expected_manifest
    out["cache_hit_verified"] = False
    return out


@torch.no_grad()
def compute_legacy_gtex_predictions(
    unified_model: ImmunoASOUnified,
    h5_path: Path,
    rloc_padded: np.ndarray,
    rwid_padded: np.ndarray,
    loci_idx: np.ndarray,
    rbp_z_tissues: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Run legacy `ImmunoASOUnified.get_gtex_activity(..., use_delta=False)` on `loci_idx`."""
    unified_model.eval()
    with h5py.File(h5_path, "r") as hf:
        slices = hf["locus_slices"][:]
        u205_all = hf["pas_205_u8"][:]
        geo_all = hf["pas_geo"][:]
        bio_all = hf["pas_bio"][:]
        coords_all = hf["pas_coords"][:].astype(np.int64)
        wui_w_all = hf["pas_wui_weights"][:]

    N = len(loci_idx)
    u205_p = np.full((N, MAX_K, 205), 4, dtype=np.uint8)
    geo_p = np.zeros((N, MAX_K, 9), dtype=np.float32)
    bio_p = np.zeros((N, MAX_K, 8), dtype=np.float32)
    coords_p = np.zeros((N, MAX_K), dtype=np.int64)
    wui_w_p = np.zeros((N, MAX_K), dtype=np.float32)
    vm_p = np.zeros((N, MAX_K), dtype=bool)
    for bi, li in enumerate(loci_idx):
        s0, K = int(slices[int(li), 0]), int(slices[int(li), 1])
        s1 = s0 + K
        u205_p[bi, :K] = u205_all[s0:s1]
        geo_p[bi, :K] = geo_all[s0:s1]
        bio_p[bi, :K] = bio_all[s0:s1]
        coords_p[bi, :K] = coords_all[s0:s1]
        wui_w_p[bi, :K] = wui_w_all[s0:s1]
        vm_p[bi, :K] = True

    rloc_sub = rloc_padded[loci_idx]
    rwid_sub = rwid_padded[loci_idx]
    z_t = torch.from_numpy(rbp_z_tissues.astype(np.float32)).to(device)
    a_gz, gl_gz = unified_model.get_gtex_activity(z_t, tissue_ids=None, use_delta=False)

    preds = np.empty((N, rbp_z_tissues.shape[0]), dtype=np.float64)
    for i in range(0, N, 128):
        j = min(N, i + 128)
        bs = j - i
        vm = torch.from_numpy(vm_p[i:j]).to(device)
        ww = torch.from_numpy(wui_w_p[i:j]).to(device)
        fc, fcb = unified_model.encode_cis_loci(torch.from_numpy(u205_p[i:j]).to(device), vm)
        base = unified_model.compute_locus_base_terms(
            fc,
            fcb,
            torch.from_numpy(geo_p[i:j]).to(device),
            torch.from_numpy(bio_p[i:j]).to(device),
            None,
            torch.from_numpy(rloc_sub[i:j]).to(device),
            torch.from_numpy(rwid_sub[i:j]).to(device),
            torch.from_numpy(coords_p[i:j]).to(device),
            vm,
        )
        o_gz = unified_model.compose_state_logits(
            base,
            vm,
            ww,
            a_gz.unsqueeze(0).expand(bs, -1, -1),
            gl_gz.unsqueeze(0).expand(bs, -1),
        )
        p_gz = unified_model.calibrate_wui_to_pdui(o_gz["wui"], "gtex")
        preds[i:j] = p_gz.float().cpu().numpy().astype(np.float64)
    return preds


def run_26organ_loo_dev_selection(
    x_all: np.ndarray,
    x_pair: np.ndarray,
    gtex_pdui_44: np.ndarray,
    A_log2_44: np.ndarray,
    organ_ids_44: np.ndarray,
    organ_names_26: list[str],
    sc: dict[str, np.ndarray],
    ranks: tuple[int, ...] = (2, 4),
    lambdas: tuple[float, ...] = (500.0, 1500.0, 4000.0),
    modes: tuple[str, ...] = ("pdui_const_base", "pdui_gene_base", "logit_pdui"),
    logit_eps: float = 0.02,
    x_clip: float = 8.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Strict 26-organ-group LOO model selection on chr1-17 -> chr18-19 (44 seen tissues only).
    ZERO contact with chr20-22 or the 6 held-out GTEx tissues.
    """
    split = sc["locus_split"]
    has_gtex = sc["has_gtex_pdui"].astype(bool)
    train_mask_all = sc["gtex_train_mask"].astype(bool)
    has_pair_all = sc["has_valid_pair"].astype(bool)
    tier = sc["mapping_tier"]

    tr_all_idx = np.flatnonzero((split == 0) & train_mask_all)
    tr_pair_idx = np.flatnonzero((split == 0) & has_pair_all)
    va_all_idx = np.flatnonzero((split == 1) & has_gtex)
    assert np.all(split[tr_all_idx] == 0) and np.all(split[tr_pair_idx] == 0)
    assert np.all(split[va_all_idx] == 1)
    assert len(va_all_idx) == 630

    va_has_pair = has_pair_all[va_all_idx]
    va_exact = tier[va_all_idx] == 0
    va_part1 = tier[va_all_idx] == 2
    brain_oid = organ_names_26.index("Brain")
    uniq_orgs = np.unique(organ_ids_44)
    assert len(uniq_orgs) == 26

    Y_va_44 = gtex_pdui_44[va_all_idx].astype(np.float64)
    Y_tr_all_raw = gtex_pdui_44[tr_all_idx].astype(np.float64)
    Y_tr_pair_raw = gtex_pdui_44[tr_pair_idx].astype(np.float64)

    grams_all = PrecomputedGeneGrams(x_all[tr_all_idx], x_all[va_all_idx], Y_tr_all_raw, x_clip=x_clip)
    grams_pair = PrecomputedGeneGrams(x_pair[tr_pair_idx], x_pair[va_all_idx], Y_tr_pair_raw, x_clip=x_clip)

    n_va = len(va_all_idx)
    max_r = max(ranks)

    # Pre-allocate LOO predictions across all candidates
    mean_only_preds: dict[str, np.ndarray] = {m: np.full((n_va, 44), np.nan, dtype=np.float64) for m in modes}
    all_preds: dict[tuple[str, float, int], np.ndarray] = {}
    pair_preds: dict[tuple[str, float, int], np.ndarray] = {}
    for m in modes:
        for lam in lambdas:
            for r in ranks:
                all_preds[(m, lam, r)] = np.full((n_va, 44), np.nan, dtype=np.float64)
                pair_preds[(m, lam, r)] = np.full((n_va, 44), np.nan, dtype=np.float64)

    t0 = time.time()
    for sp in ("pdui", "logit_pdui"):
        Y_tr_all_sp = transform_target_space(Y_tr_all_raw, sp, logit_eps=logit_eps)
        Y_tr_pair_sp = transform_target_space(Y_tr_pair_raw, sp, logit_eps=logit_eps)

        for fi, org_id in enumerate(uniq_orgs):
            ho_cols = np.flatnonzero(organ_ids_44 == org_id)
            tr_cols = np.flatnonzero(organ_ids_44 != org_id)
            org_tr = organ_ids_44[tr_cols]
            w_tr = organ_balanced_weights(org_tr)

            # Strictly fold-local RBP expression standardization
            mu_f = A_log2_44[tr_cols].mean(axis=0, keepdims=True)
            sd_f = A_log2_44[tr_cols].std(axis=0, keepdims=True) + 1e-6
            Z_tr = (A_log2_44[tr_cols] - mu_f) / sd_f
            Z_ho = (A_log2_44[ho_cols] - mu_f) / sd_f

            # Two-way ALS on chr1-17 & training organs (ALL mask drops tier 3 misaligned)
            mu_all, a_all, b_all, E_all = fit_two_way_additive_als(
                Y_tr_all_sp[:, tr_cols], col_weights=w_tr, n_iter=80
            )
            mb0_all, mw_all, _, _ = fit_weighted_ridge_nested_organ_loo(Z_tr, b_all, org_tr)
            mu_ho_all = mb0_all + Z_ho @ mw_all  # (T_ho,)

            obs_all_rows = np.isfinite(Y_tr_all_sp[:, tr_cols]).sum(axis=1) > 0
            gb0_all, gw_all = fit_gene_baseline_ridge(
                grams_all.X_tr, mu_all + a_all, obs_all_rows, lam=1500.0
            )
            base_va_all = gb0_all + grams_all.X_va @ gw_all
            base_va_all = np.clip(base_va_all, 0.05, 0.95) if sp == "pdui" else np.clip(base_va_all, -4.0, 4.0)

            pred_mo = inverse_target_space(
                np.broadcast_to((mu_all + mu_ho_all)[None, :], (n_va, len(ho_cols))),
                sp,
                clamp_pdui=True,
            )
            if sp == "pdui":
                mean_only_preds["pdui_const_base"][:, ho_cols] = pred_mo
                mean_only_preds["pdui_gene_base"][:, ho_cols] = pred_mo
            else:
                mean_only_preds["logit_pdui"][:, ho_cols] = pred_mo

            # Two-way ALS on chr1-17 has_valid_pair (T0+T1) for PAIR path
            mu_pair, a_pair, b_pair, E_pair = fit_two_way_additive_als(
                Y_tr_pair_sp[:, tr_cols], col_weights=w_tr, n_iter=80
            )
            mb0_pair, mw_pair, _, _ = fit_weighted_ridge_nested_organ_loo(Z_tr, b_pair, org_tr)
            mu_ho_pair = mb0_pair + Z_ho @ mw_pair

            obs_pair_rows = np.isfinite(Y_tr_pair_sp[:, tr_cols]).sum(axis=1) > 0
            gb0_pair, gw_pair = fit_gene_baseline_ridge(
                grams_pair.X_tr, mu_pair + a_pair, obs_pair_rows, lam=1500.0
            )
            base_va_pair = gb0_pair + grams_pair.X_va @ gw_pair
            base_va_pair = np.clip(base_va_pair, 0.05, 0.95) if sp == "pdui" else np.clip(base_va_pair, -4.0, 4.0)

            for lam in lambdas:
                U_a, V_a, fb_a, _ = fit_closedform_lowrank_params(
                    grams_all, tr_cols, E_all, Z_tr, org_tr, max_rank=max_r, gene_ridge_lambda=lam
                )
                U_p, V_p, fb_p, _ = fit_closedform_lowrank_params(
                    grams_pair, tr_cols, E_pair, Z_tr, org_tr, max_rank=max_r, gene_ridge_lambda=lam
                )
                for r in ranks:
                    int_a = (grams_all.X_va @ U_a[:, :r]) @ (Z_ho @ V_a[:, :r] + fb_a[None, :r]).T
                    int_p = (grams_pair.X_va @ U_p[:, :r]) @ (Z_ho @ V_p[:, :r] + fb_p[None, :r]).T
                    if sp == "pdui":
                        all_preds[("pdui_const_base", lam, r)][:, ho_cols] = inverse_target_space(
                            mu_all + mu_ho_all[None, :] + int_a, "pdui", clamp_pdui=True
                        )
                        pair_preds[("pdui_const_base", lam, r)][:, ho_cols] = inverse_target_space(
                            mu_pair + mu_ho_pair[None, :] + int_p, "pdui", clamp_pdui=True
                        )
                        all_preds[("pdui_gene_base", lam, r)][:, ho_cols] = inverse_target_space(
                            base_va_all[:, None] + mu_ho_all[None, :] + int_a, "pdui", clamp_pdui=True
                        )
                        pair_preds[("pdui_gene_base", lam, r)][:, ho_cols] = inverse_target_space(
                            base_va_pair[:, None] + mu_ho_pair[None, :] + int_p, "pdui", clamp_pdui=True
                        )
                    else:
                        all_preds[("logit_pdui", lam, r)][:, ho_cols] = inverse_target_space(
                            base_va_all[:, None] + mu_ho_all[None, :] + int_a, "logit_pdui", clamp_pdui=True
                        )
                        pair_preds[("logit_pdui", lam, r)][:, ho_cols] = inverse_target_space(
                            base_va_pair[:, None] + mu_ho_pair[None, :] + int_p, "logit_pdui", clamp_pdui=True
                        )

        print(f"  [Dev LOO] Finished 26-organ LOO sweep for target_space='{sp}' ({time.time() - t0:.1f}s)", flush=True)

    # Evaluate every candidate across ALL (630), both_matched (307), exact_match (185), partial_one (278)
    dev_table: dict[str, Any] = {
        "expr_ridge_mean_only": {},
        "all_path_grid": {},
        "pair_path_grid": {},
        "hybrid_grid": {},
    }

    baseline_mae_all_pdui = None
    for m_mode in modes:
        m_all = evaluate_dev_44_matrix(Y_va_44, mean_only_preds[m_mode], organ_ids_44, brain_oid)
        m_bm = evaluate_dev_44_matrix(Y_va_44[va_has_pair], mean_only_preds[m_mode][va_has_pair], organ_ids_44, brain_oid)
        m_ex = evaluate_dev_44_matrix(Y_va_44[va_exact], mean_only_preds[m_mode][va_exact], organ_ids_44, brain_oid)
        dev_table["expr_ridge_mean_only"][m_mode] = {
            "ALL_630": m_all,
            "both_matched_307": m_bm,
            "exact_match_185": m_ex,
        }
        if m_mode == "pdui_const_base":
            baseline_mae_all_pdui = float(m_all["cross_organ_all"]["mean_offset_mae"])
    assert baseline_mae_all_pdui is not None

    # 1. Select best ALL-path (mode, lambda, rank) on chr18-19 ALL_630
    best_all_key = None
    best_all_score = -1e9
    for m_mode in modes:
        for lam in lambdas:
            for r in ranks:
                tag = f"{m_mode}_lam{int(lam)}_r{r}"
                p_mat = all_preds[(m_mode, lam, r)]
                m_all = evaluate_dev_44_matrix(Y_va_44, p_mat, organ_ids_44, brain_oid)
                m_bm = evaluate_dev_44_matrix(Y_va_44[va_has_pair], p_mat[va_has_pair], organ_ids_44, brain_oid)
                m_ex = evaluate_dev_44_matrix(Y_va_44[va_exact], p_mat[va_exact], organ_ids_44, brain_oid)
                m_p1 = evaluate_dev_44_matrix(Y_va_44[va_part1], p_mat[va_part1], organ_ids_44, brain_oid)
                sc_val = compute_dev_selection_score(m_all, baseline_mae_all_pdui)
                dev_table["all_path_grid"][tag] = {
                    "readout_mode": m_mode,
                    "readout_space": "logit_pdui" if m_mode == "logit_pdui" else "pdui",
                    "use_gene_base_ridge": m_mode != "pdui_const_base",
                    "gene_ridge_lambda": float(lam),
                    "rank": int(r),
                    "dev_selection_score": round(sc_val, 5),
                    "ALL_630": m_all,
                    "both_matched_307": m_bm,
                    "exact_match_185": m_ex,
                    "partial_one_278": m_p1,
                }
                print(
                    f"  [ALL  {tag:<30s}] score={sc_val:+.4f} | ALL: dm={m_all['demeaned_all44_rho']:+.4f} dc={m_all['double_centered_all44_rho']:+.4f} "
                    f"mae={m_all['cross_organ_all']['mean_offset_mae']:.4f} rho_all={m_all['cross_organ_all']['gene_residual_mean_rho']:+.4f} "
                    f"rho_nb={m_all['cross_organ_nonbrain']['gene_residual_mean_rho']:+.4f} | "
                    f"BM_rho={m_bm['cross_organ_all']['gene_residual_mean_rho']:+.4f} EX_rho={m_ex['cross_organ_all']['gene_residual_mean_rho']:+.4f}",
                    flush=True,
                )
                if sc_val > best_all_score:
                    best_all_score = sc_val
                    best_all_key = (m_mode, lam, r)

    assert best_all_key is not None
    win_mode, win_lam_all, win_rank_all = best_all_key
    win_space = "logit_pdui" if win_mode == "logit_pdui" else "pdui"
    win_use_gene_base = (win_mode != "pdui_const_base")

    # 2. Select best PAIR-path (lambda, rank) in the SAME locked readout_mode on both_matched_307
    base_bm_mae = float(dev_table["expr_ridge_mean_only"][win_mode]["both_matched_307"]["cross_organ_all"]["mean_offset_mae"])
    best_pair_key = None
    best_pair_score = -1e9
    for m_mode in modes:
        for lam in lambdas:
            for r in ranks:
                tag = f"{m_mode}_lam{int(lam)}_r{r}"
                p_mat = pair_preds[(m_mode, lam, r)]
                m_bm = evaluate_dev_44_matrix(Y_va_44[va_has_pair], p_mat[va_has_pair], organ_ids_44, brain_oid)
                m_ex = evaluate_dev_44_matrix(Y_va_44[va_exact], p_mat[va_exact], organ_ids_44, brain_oid)
                sc_val = compute_dev_selection_score(m_bm, base_bm_mae)
                dev_table["pair_path_grid"][tag] = {
                    "readout_mode": m_mode,
                    "readout_space": "logit_pdui" if m_mode == "logit_pdui" else "pdui",
                    "use_gene_base_ridge": m_mode != "pdui_const_base",
                    "gene_ridge_lambda": float(lam),
                    "rank": int(r),
                    "dev_selection_score_bm": round(sc_val, 5),
                    "both_matched_307": m_bm,
                    "exact_match_185": m_ex,
                }
                print(
                    f"  [PAIR {tag:<30s}] score_bm={sc_val:+.4f} | BM(307): dm={m_bm['demeaned_all44_rho']:+.4f} dc={m_bm['double_centered_all44_rho']:+.4f} "
                    f"mae={m_bm['cross_organ_all']['mean_offset_mae']:.4f} rho_all={m_bm['cross_organ_all']['gene_residual_mean_rho']:+.4f} "
                    f"rho_nb={m_bm['cross_organ_nonbrain']['gene_residual_mean_rho']:+.4f} | "
                    f"EX(185): rho_all={m_ex['cross_organ_all']['gene_residual_mean_rho']:+.4f} rho_nb={m_ex['cross_organ_nonbrain']['gene_residual_mean_rho']:+.4f}",
                    flush=True,
                )
                if m_mode == win_mode and sc_val > best_pair_score:
                    best_pair_score = sc_val
                    best_pair_key = (m_mode, lam, r)

    assert best_pair_key is not None
    _, win_lam_pair, win_rank_pair = best_pair_key

    # 3. Evaluate Hybrid (PAIR on has_valid_pair, ALL elsewhere) vs ALL-only on ALL_630
    best_all_mat = all_preds[(win_mode, win_lam_all, win_rank_all)]
    best_pair_mat = pair_preds[(win_mode, win_lam_pair, win_rank_pair)]
    hybrid_mat = np.where(va_has_pair[:, None], best_pair_mat, best_all_mat)

    m_hyb_all = evaluate_dev_44_matrix(Y_va_44, hybrid_mat, organ_ids_44, brain_oid)
    m_hyb_bm = evaluate_dev_44_matrix(Y_va_44[va_has_pair], hybrid_mat[va_has_pair], organ_ids_44, brain_oid)
    m_hyb_ex = evaluate_dev_44_matrix(Y_va_44[va_exact], hybrid_mat[va_exact], organ_ids_44, brain_oid)
    sc_hyb = compute_dev_selection_score(m_hyb_all, baseline_mae_all_pdui)

    dev_table["hybrid_grid"]["selected_mode_hybrid"] = {
        "readout_mode": win_mode,
        "readout_space": win_space,
        "use_gene_base_ridge": win_use_gene_base,
        "all_lam": float(win_lam_all),
        "all_rank": int(win_rank_all),
        "pair_lam": float(win_lam_pair),
        "pair_rank": int(win_rank_pair),
        "dev_selection_score": round(sc_hyb, 5),
        "ALL_630": m_hyb_all,
        "both_matched_307": m_hyb_bm,
        "exact_match_185": m_hyb_ex,
    }

    all_bm_score = compute_dev_selection_score(
        dev_table["all_path_grid"][f"{win_mode}_lam{int(win_lam_all)}_r{win_rank_all}"]["both_matched_307"],
        base_bm_mae,
    )
    default_route = "hybrid" if (sc_hyb >= best_all_score and best_pair_score >= all_bm_score) else "all"

    print(
        f"\n  [HYBRID ({win_mode}, ALL=lam{int(win_lam_all)}/r{win_rank_all}, PAIR=lam{int(win_lam_pair)}/r{win_rank_pair})] "
        f"score={sc_hyb:+.4f} vs ALL_score={best_all_score:+.4f} (PAIR_bm={best_pair_score:+.4f} vs ALL_bm={all_bm_score:+.4f}) "
        f"=> LOCKED default_route='{default_route}'",
        flush=True,
    )

    locked_cfg = {
        "readout_mode": win_mode,
        "readout_space": win_space,
        "use_gene_base_ridge": win_use_gene_base,
        "rank_all": int(win_rank_all),
        "lam_all": float(win_lam_all),
        "rank_pair": int(win_rank_pair),
        "lam_pair": float(win_lam_pair),
        "default_route": default_route,
        "logit_eps": float(logit_eps),
        "x_clip": float(x_clip),
        "dev_all_score": round(best_all_score, 5),
        "dev_hybrid_score": round(sc_hyb, 5),
        "dev_all_bm_score": round(all_bm_score, 5),
        "dev_pair_bm_score": round(best_pair_score, 5),
    }
    return dev_table, locked_cfg


def fit_final_head_on_all44_seen(
    x_all: np.ndarray,
    x_pair: np.ndarray,
    gtex_pdui_44: np.ndarray,
    A_log2_44: np.ndarray,
    organ_ids_44: np.ndarray,
    sc: dict[str, np.ndarray],
    locked_cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Refit the dev-locked GTExLowRankHead ONCE strictly on all 44 seen GTEx tissues
    and chr1-17 (split == 0) loci. ZERO contact with chr18-22 or 6 held-out tissues!
    """
    split = sc["locus_split"]
    tr_all_idx = np.flatnonzero((split == 0) & sc["gtex_train_mask"].astype(bool))
    tr_pair_idx = np.flatnonzero((split == 0) & sc["has_valid_pair"].astype(bool))
    assert np.all(split[tr_all_idx] == 0) and np.all(split[tr_pair_idx] == 0)

    sp = str(locked_cfg["readout_space"])
    use_gene_base = bool(locked_cfg.get("use_gene_base_ridge", True))
    logit_eps = float(locked_cfg["logit_eps"])
    x_clip = float(locked_cfg["x_clip"])
    rank_all = int(locked_cfg["rank_all"])
    lam_all = float(locked_cfg["lam_all"])
    rank_pair = int(locked_cfg["rank_pair"])
    lam_pair = float(locked_cfg["lam_pair"])

    # Seen-44 RBP expression standardization (verified identical to sidecar rbp_z_seen44_std)
    rbp_mu = A_log2_44.mean(axis=0)
    rbp_sd = A_log2_44.std(axis=0) + 1e-6
    Z_44 = (A_log2_44 - rbp_mu[None, :]) / rbp_sd[None, :]
    w_44 = organ_balanced_weights(organ_ids_44)
    cols_44 = np.arange(44, dtype=np.int64)

    # ALL-path fit on chr1-17 & gtex_train_mask
    Y_tr_all_sp = transform_target_space(gtex_pdui_44[tr_all_idx], sp, logit_eps=logit_eps)
    grams_all = PrecomputedGeneGrams(x_all[tr_all_idx], x_all[tr_all_idx[:2]], Y_tr_all_sp, x_clip=x_clip)
    mu_all, a_all, b_all, E_all = fit_two_way_additive_als(Y_tr_all_sp, col_weights=w_44, n_iter=100)
    mb0_all, mw_all, m_alpha_all, m_mse_all = fit_weighted_ridge_nested_organ_loo(Z_44, b_all, organ_ids_44)
    obs_all_rows = np.isfinite(Y_tr_all_sp).sum(axis=1) > 0
    if use_gene_base:
        gb0_all, gw_all = fit_gene_baseline_ridge(grams_all.X_tr, mu_all + a_all, obs_all_rows, lam=1500.0)
    else:
        gb0_all, gw_all = float(mu_all), np.zeros(grams_all.D, dtype=np.float64)
    U_all, V_all, fb_all, diag_all = fit_closedform_lowrank_params(
        grams_all, cols_44, E_all, Z_44, organ_ids_44, max_rank=rank_all, gene_ridge_lambda=lam_all
    )

    # PAIR-path fit on chr1-17 & has_valid_pair
    Y_tr_pair_sp = transform_target_space(gtex_pdui_44[tr_pair_idx], sp, logit_eps=logit_eps)
    grams_pair = PrecomputedGeneGrams(x_pair[tr_pair_idx], x_pair[tr_pair_idx[:2]], Y_tr_pair_sp, x_clip=x_clip)
    mu_pair, a_pair, b_pair, E_pair = fit_two_way_additive_als(Y_tr_pair_sp, col_weights=w_44, n_iter=100)
    mb0_pair, mw_pair, m_alpha_pair, m_mse_pair = fit_weighted_ridge_nested_organ_loo(Z_44, b_pair, organ_ids_44)
    obs_pair_rows = np.isfinite(Y_tr_pair_sp).sum(axis=1) > 0
    if use_gene_base:
        gb0_pair, gw_pair = fit_gene_baseline_ridge(grams_pair.X_tr, mu_pair + a_pair, obs_pair_rows, lam=1500.0)
    else:
        gb0_pair, gw_pair = float(mu_pair), np.zeros(grams_pair.D, dtype=np.float64)
    U_pair, V_pair, fb_pair, diag_pair = fit_closedform_lowrank_params(
        grams_pair, cols_44, E_pair, Z_44, organ_ids_44, max_rank=rank_pair, gene_ridge_lambda=lam_pair
    )

    return {
        "n_train_all_loci": int(len(tr_all_idx)),
        "n_train_pair_loci": int(len(tr_pair_idx)),
        "rbp_z_mean": rbp_mu,
        "rbp_z_std": rbp_sd,
        "x_all_mean": grams_all.x_mu,
        "x_all_std": grams_all.x_sd,
        "x_pair_mean": grams_pair.x_mu,
        "x_pair_std": grams_pair.x_sd,
        "als_mu_all": float(mu_all),
        "als_mu_pair": float(mu_pair),
        "mean_bias_all": float(mb0_all),
        "mean_w_all": mw_all,
        "mean_bias_pair": float(mb0_pair),
        "mean_w_pair": mw_pair,
        "base_bias_all": float(gb0_all),
        "base_w_all": gw_all,
        "base_bias_pair": float(gb0_pair),
        "base_w_pair": gw_pair,
        "U_all": U_all,
        "V_all": V_all,
        "factor_bias_all": fb_all,
        "U_pair": U_pair,
        "V_pair": V_pair,
        "factor_bias_pair": fb_pair,
        "fit_diagnostics": {
            "all_mean_ridge_alpha": float(m_alpha_all),
            "all_mean_inner_loo_mse": round(float(m_mse_all), 6),
            "all_lowrank_diag": diag_all,
            "pair_mean_ridge_alpha": float(m_alpha_pair),
            "pair_mean_inner_loo_mse": round(float(m_mse_pair), 6),
            "pair_lowrank_diag": diag_pair,
        },
    }


def populate_gtex_head_weights(model: ImmunoASOUnified, fit_dict: dict[str, Any]) -> None:
    """Copy closed-form fitted tensors into `model.gtex_lowrank_head` without touching any other parameter."""
    head = model.gtex_lowrank_head
    with torch.no_grad():
        head.rbp_z_mean.copy_(torch.from_numpy(fit_dict["rbp_z_mean"].astype(np.float32)))
        head.rbp_z_std.copy_(torch.from_numpy(fit_dict["rbp_z_std"].astype(np.float32)))
        head.x_all_mean.copy_(torch.from_numpy(fit_dict["x_all_mean"].astype(np.float32)))
        head.x_all_std.copy_(torch.from_numpy(fit_dict["x_all_std"].astype(np.float32)))
        head.x_pair_mean.copy_(torch.from_numpy(fit_dict["x_pair_mean"].astype(np.float32)))
        head.x_pair_std.copy_(torch.from_numpy(fit_dict["x_pair_std"].astype(np.float32)))

        head.mean_bias.copy_(torch.tensor(fit_dict["mean_bias_all"], dtype=torch.float32))
        head.mean_w.copy_(torch.from_numpy(fit_dict["mean_w_all"].astype(np.float32)))
        head.mean_bias_pair.copy_(torch.tensor(fit_dict["mean_bias_pair"], dtype=torch.float32))
        head.mean_w_pair.copy_(torch.from_numpy(fit_dict["mean_w_pair"].astype(np.float32)))

        head.base_bias_all.copy_(torch.tensor(fit_dict["base_bias_all"], dtype=torch.float32))
        head.base_w_all.copy_(torch.from_numpy(fit_dict["base_w_all"].astype(np.float32)))
        head.base_bias_pair.copy_(torch.tensor(fit_dict["base_bias_pair"], dtype=torch.float32))
        head.base_w_pair.copy_(torch.from_numpy(fit_dict["base_w_pair"].astype(np.float32)))

        head.U_all.copy_(torch.from_numpy(fit_dict["U_all"].astype(np.float32)))
        head.V_all.copy_(torch.from_numpy(fit_dict["V_all"].astype(np.float32)))
        head.factor_bias_all.copy_(torch.from_numpy(fit_dict["factor_bias_all"].astype(np.float32)))

        head.U_pair.copy_(torch.from_numpy(fit_dict["U_pair"].astype(np.float32)))
        head.V_pair.copy_(torch.from_numpy(fit_dict["V_pair"].astype(np.float32)))
        head.factor_bias_pair.copy_(torch.from_numpy(fit_dict["factor_bias_pair"].astype(np.float32)))

        head.cal_scale_all.fill_(1.0)
        head.cal_shift_all.fill_(0.0)
        head.cal_scale_pair.fill_(1.0)
        head.cal_shift_pair.fill_(0.0)

        head.feature_schema_version.fill_(GTEX_LOWRANK_FEATURE_VERSION)
        head.is_fitted.fill_(True)
        head.has_pair_path.fill_(True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Route C: Train GTExLowRankHead & Evaluate Held-Out 6 Tissues")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--feature-cache", default=str(ROOT / "runs" / "route_c_gtex_blind_features.npz"))
    parser.add_argument("--base-ckpt", default=str(ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt.bak_pre_route_ac"))
    parser.add_argument("--out-ckpt", default=str(ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"))
    parser.add_argument("--out-json", default=str(ROOT / "results" / "route_c_gtex_lowrank_eval.json"))
    parser.add_argument("--boot-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    t_global = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    print(f"=== [Route C: GTExLowRankHead Trainer & One-Shot Held-Out Eval | device={device} | TF32=OFF] ===", flush=True)

    p2_dir = ROOT / "data" / "causal_v2" / "phase2_pack"
    p2_raw = ROOT / "data" / "causal_v2" / "pillar2_multitissue"
    h5_path = p2_dir / "phase2_endogenous_loci.h5"
    meta_path = p2_dir / "phase2_endogenous_meta.json"
    sidecar_path = p2_dir / "phase2_gtex_matched2pas.npz"
    fcis_ckpt_path = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
    rbp_ckpt_path = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"

    base_ckpt_path = Path(args.base_ckpt)
    out_ckpt_path = Path(args.out_ckpt)
    if not base_ckpt_path.exists():
        assert out_ckpt_path.exists(), f"Neither {base_ckpt_path} nor {out_ckpt_path} exists!"
        shutil.copy2(out_ckpt_path, base_ckpt_path)
        print(f"  [Backup] Created pre-Route-C backup at {base_ckpt_path}", flush=True)

    meta2 = json.loads(meta_path.read_text(encoding="utf-8"))
    sc = dict(np.load(sidecar_path, allow_pickle=False))
    gtex_tissues_50 = list(meta2["gtex_tissues"])
    seen44_idx = sc["gtex_seen44_indices"].astype(np.int64)
    held6_idx = sc["gtex_heldout6_indices"].astype(np.int64)
    seen44_names = [gtex_tissues_50[int(i)] for i in seen44_idx]
    held6_names = [gtex_tissues_50[int(i)] for i in held6_idx]
    organ_ids_44 = sc["organ_group_ids_seen44"].astype(np.int64)
    organ_names_26 = [str(x) for x in sc["organ_group_names_26"].tolist()]
    assert len(seen44_idx) == 44 and len(held6_idx) == 6
    assert len(set(seen44_names) & set(held6_names)) == 0

    with h5py.File(h5_path, "r") as hf:
        gtex_pdui_50 = hf["gtex_pdui_mat"][:]
        gtex_rbp_z_50 = hf["gtex_rbp_z"][:]

    tpm_df = pd.read_parquet(p2_raw / "gtex_v10_126rbp_tpm.parquet")
    assert list(tpm_df.index) == gtex_tissues_50
    A_log2_50 = np.log2(tpm_df.values.astype(np.float64) + 1.0)
    A_log2_44 = A_log2_50[seen44_idx]
    A_log2_6 = A_log2_50[held6_idx]
    gtex_pdui_44 = gtex_pdui_50[:, seen44_idx]
    gtex_pdui_6 = gtex_pdui_50[:, held6_idx]

    # Step 1: 100% GTEx-blind feature extraction
    print("\n--- [Step 1] Extracting 100% GTEx-Blind Features (MPRA CisEncoderV2 + eCLIP RBP126) ---", flush=True)
    cache_p = Path(args.feature_cache) if args.feature_cache else None
    feats = extract_or_load_gtex_blind_features(
        h5_path, sidecar_path, fcis_ckpt_path, rbp_ckpt_path, cache_p, device=device
    )
    x_all = feats["x_all"]
    x_pair = feats["x_pair"]

    # Step 2: 26-Organ LOO Dev Selection on chr1-17 -> chr18-19 (44 seen tissues only)
    print("\n--- [Step 2] 26-Organ-Group LOO Model Selection (chr1-17 -> chr18-19, 44 seen tissues) ---", flush=True)
    dev_ablation, locked_cfg = run_26organ_loo_dev_selection(
        x_all=x_all,
        x_pair=x_pair,
        gtex_pdui_44=gtex_pdui_44,
        A_log2_44=A_log2_44,
        organ_ids_44=organ_ids_44,
        organ_names_26=organ_names_26,
        sc=sc,
        ranks=(2, 4),
        lambdas=(500.0, 1500.0, 4000.0),
        modes=("pdui_const_base", "pdui_gene_base", "logit_pdui"),
        logit_eps=0.02,
        x_clip=8.0,
    )

    # Step 3: Final 44-Seen-Tissue Fit & Single-Checkpoint Integration
    print("\n--- [Step 3] Final 44-Seen-Tissue Fit (chr1-17) & Single-Checkpoint Integration ---", flush=True)
    fit_final = fit_final_head_on_all44_seen(
        x_all=x_all,
        x_pair=x_pair,
        gtex_pdui_44=gtex_pdui_44,
        A_log2_44=A_log2_44,
        organ_ids_44=organ_ids_44,
        sc=sc,
        locked_cfg=locked_cfg,
    )

    # Verify seen-44 standardization matches sidecar rbp_z_seen44_std
    z50_recomp = ((A_log2_50 - fit_final["rbp_z_mean"][None, :]) / fit_final["rbp_z_std"][None, :]).astype(np.float32)
    z_parity_err = float(np.max(np.abs(z50_recomp - sc["rbp_z_seen44_std"])))
    assert z_parity_err < 1e-4, f"RBP z-score mismatch vs sidecar: {z_parity_err}"
    print(f"  Verified seen-44 RBP standardization parity vs sidecar: max_abs_diff={z_parity_err:.2e}", flush=True)

    # Load pre-upgrade checkpoint, keep ALL pre-existing weights frozen and bit-exact
    ck_base = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    base_sd = ck_base["model_state_dict"]
    head_cfg = {
        "n_rbps": 126,
        "d_all": int(x_all.shape[1]),
        "d_pair": int(x_pair.shape[1]),
        "rank_all": int(locked_cfg["rank_all"]),
        "rank_pair": int(locked_cfg["rank_pair"]),
        "x_clip": float(locked_cfg["x_clip"]),
        "readout_space": str(locked_cfg["readout_space"]),
        "default_route": str(locked_cfg["default_route"]),
        "logit_eps": float(locked_cfg["logit_eps"]),
    }
    upgraded_cfg = dict(ck_base["config"])
    upgraded_cfg["gtex_lowrank_config"] = head_cfg

    model = ImmunoASOUnified(**upgraded_cfg).float().eval()
    load_unified_checkpoint(model, base_ckpt_path, map_location="cpu", allow_legacy_gtex_head_migration=True)
    for p in model.parameters():
        p.requires_grad_(False)
    populate_gtex_head_weights(model, fit_final)
    model.eval()

    # Verify shape, dtype, and numerical parity separately across EVERY pre-existing key!
    new_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    max_frozen_diff = 0.0
    n_frozen_checked = 0
    n_frozen_dtype_exact = 0
    bn_counter_dtype_migrated: list[str] = []
    for k, v_old in base_sd.items():
        if k.startswith("gtex_lowrank_head."):
            continue
        assert k in new_sd, f"Missing pre-existing state_dict key: {k}"
        v_new = new_sd[k]
        assert v_new.shape == v_old.shape, f"Shape mismatch on {k}: {v_new.shape} vs {v_old.shape}"
        if v_new.dtype == v_old.dtype:
            diff = float((v_new - v_old).abs().max().item()) if v_old.is_floating_point() else float((v_new != v_old).sum().item())
            assert diff == 0.0, f"Pre-existing tensor {k} modified! max_abs_diff={diff}"
            assert v_new.numpy().tobytes() == v_old.numpy().tobytes(), f"Raw byte mismatch on {k}"
            n_frozen_dtype_exact += 1
        elif k.endswith("num_batches_tracked") and v_old.dtype == torch.float32 and v_new.dtype == torch.int64:
            # BatchNorm counter migrated strictly float32 -> int64 while preserving exact integer batch count
            diff = float((v_new.to(torch.float64) - v_old.to(torch.float64)).abs().max().item())
            assert diff == 0.0, f"BatchNorm counter {k} value changed! diff={diff}"
            bn_counter_dtype_migrated.append(k)
        else:
            raise AssertionError(f"Unexpected dtype change on frozen key {k}: {v_old.dtype} -> {v_new.dtype}")
        max_frozen_diff = max(max_frozen_diff, diff)
        n_frozen_checked += 1
    print(
        f"  Verified frozen parity across {n_frozen_checked} pre-existing keys: "
        f"max_abs_diff={max_frozen_diff:.1f} ({n_frozen_dtype_exact} byte-exact, "
        f"{len(bn_counter_dtype_migrated)} BN num_batches_tracked dtype-migrated float32->int64)",
        flush=True,
    )

    # Save single unified checkpoint
    base_sha = sha256_file(base_ckpt_path)
    upgraded_ckpt = dict(ck_base)
    upgraded_ckpt["config"] = upgraded_cfg
    upgraded_ckpt["model_state_dict"] = new_sd
    upgraded_ckpt["n_parameters"] = int(model.count_parameters())
    upgraded_ckpt["gtex_lowrank_metadata"] = sanitize_json({
        "route": "Route C Option 3A Decoupled GTExLowRankHead",
        "feature_schema_version": GTEX_LOWRANK_FEATURE_VERSION,
        "feature_spec_all": list(GTEX_ALL_FEATURE_SPEC),
        "feature_spec_pair": list(GTEX_PAIR_FEATURE_SPEC),
        "locked_config": locked_cfg,
        "fit_diagnostics": fit_final["fit_diagnostics"],
        "n_train_all_loci": fit_final["n_train_all_loci"],
        "n_train_pair_loci": fit_final["n_train_pair_loci"],
        "seen44_tissues": seen44_names,
        "heldout6_tissues_excluded": held6_names,
        "pre_upgrade_ckpt_sha256": base_sha,
        "frozen_backbone_max_abs_diff": max_frozen_diff,
    })
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(upgraded_ckpt, out_ckpt_path)
    out_sha = sha256_file(out_ckpt_path)
    print(f"  Saved upgraded single checkpoint -> {out_ckpt_path} (sha256={out_sha[:16]}..., params={model.count_parameters():,})", flush=True)

    # Cold-start strict=True reload verification
    ck_reload = torch.load(out_ckpt_path, map_location="cpu", weights_only=False)
    model_reload = ImmunoASOUnified(**ck_reload["config"]).float().eval()
    model_reload.load_state_dict(ck_reload["model_state_dict"], strict=True)
    model_reload_dev = model_reload.to(device).eval()

    # Step 4: ONE-SHOT Held-Out Evaluation on chr20-22 x 6 Held-Out GTEx Tissues
    print("\n--- [Step 4] ONE-SHOT Held-Out Evaluation: chr20-22 x 6 Held-Out GTEx Tissues ---", flush=True)
    split = sc["locus_split"]
    tier = sc["mapping_tier"]
    has_gtex_seen44 = sc["has_gtex_pdui"].astype(bool)
    has_gtex_held6 = ~np.isnan(gtex_pdui_6).all(axis=1)
    # Use chr20-22 loci with observed GTEx PDUI (consistent with sidecar ALL=583 and any heldout6-only check)
    te_all_idx = np.flatnonzero((split == 2) & has_gtex_seen44)
    n_te_held6_only = int(((split == 2) & has_gtex_held6 & (~has_gtex_seen44)).sum())
    print(
        f"  chr20-22 GTEx loci: ALL={len(te_all_idx)} (held6-only extra={n_te_held6_only}), "
        f"both_matched={int(sc['has_valid_pair'][te_all_idx].sum())}, "
        f"exact_match={int((tier[te_all_idx] == 0).sum())}",
        flush=True,
    )

    Y_te_6 = gtex_pdui_6[te_all_idx].astype(np.float64)
    x_all_te_t = torch.from_numpy(x_all[te_all_idx]).to(device)
    x_pair_te_t = torch.from_numpy(x_pair[te_all_idx]).to(device)
    has_pair_te_t = torch.from_numpy(sc["has_valid_pair"][te_all_idx].astype(bool)).to(device)
    z_held6_t = torch.from_numpy(sc["rbp_z_seen44_std"][held6_idx]).to(device)
    log2_held6_t = torch.from_numpy(A_log2_6.astype(np.float32)).to(device)

    with torch.no_grad():
        out_hyb = model_reload_dev.predict_gtex_pdui(
            z_held6_t, x_all=x_all_te_t, x_pair=x_pair_te_t, has_valid_pair=has_pair_te_t,
            input_is_standardized=True, route="hybrid", clamp_pdui=True,
        )
        out_hyb_from_log2 = model_reload_dev.predict_gtex_pdui(
            log2_held6_t, x_all=x_all_te_t, x_pair=x_pair_te_t, has_valid_pair=has_pair_te_t,
            input_is_standardized=False, route="hybrid", clamp_pdui=True,
        )
        raw_vs_z_diff = float((out_hyb["pdui"] - out_hyb_from_log2["pdui"]).abs().max().item())
        assert raw_vs_z_diff < 1e-5, f"log2(TPM+1) vs rbp_z mismatch: {raw_vs_z_diff}"

        out_all = model_reload_dev.predict_gtex_pdui(
            z_held6_t, x_all=x_all_te_t, input_is_standardized=True, route="all", clamp_pdui=True,
        )
        out_pair = model_reload_dev.predict_gtex_pdui(
            z_held6_t, x_pair=x_pair_te_t, input_is_standardized=True, route="pair", clamp_pdui=True,
        )
        out_mean = model_reload_dev.predict_gtex_pdui(
            z_held6_t, x_all=x_all_te_t, input_is_standardized=True, route="mean_only", clamp_pdui=True,
        )

    pred_hyb_6 = out_hyb["pdui"].float().cpu().numpy().astype(np.float64)
    pred_all_6 = out_all["pdui"].float().cpu().numpy().astype(np.float64)
    pred_pair_6 = out_pair["pdui"].float().cpu().numpy().astype(np.float64)
    pred_mean_6 = out_mean["pdui"].float().cpu().numpy().astype(np.float64)

    # Legacy get_gtex_activity (use_delta=False) on exact same chr20-22 loci
    pred_legacy_6 = compute_legacy_gtex_predictions(
        model_reload_dev,
        h5_path,
        feats["rbp_loc_padded"],
        feats["rbp_wid_padded"],
        te_all_idx,
        gtex_rbp_z_50[held6_idx],
        device=device,
    )

    # Non-zero-shot oracle references (explicitly labeled as non-zero-shot!)
    tr_gtex_idx = np.flatnonzero((split == 0) & has_gtex_seen44)
    oracle_chr1_17_means = np.nanmean(gtex_pdui_6[tr_gtex_idx], axis=0)
    pred_oracle_tr = np.broadcast_to(oracle_chr1_17_means[None, :], Y_te_6.shape).astype(np.float64)
    oracle_te_means = np.nanmean(Y_te_6, axis=0)
    pred_oracle_emp = np.broadcast_to(oracle_te_means[None, :], Y_te_6.shape).astype(np.float64)

    strata_masks = {
        "ALL": np.ones(len(te_all_idx), dtype=bool),
        "both_matched": sc["has_valid_pair"][te_all_idx].astype(bool),
        "exact_match": tier[te_all_idx] == 0,
    }

    heldout_eval: dict[str, Any] = {}
    for s_name, s_mask in strata_masks.items():
        Y_sub = Y_te_6[s_mask]
        models_to_eval: list[tuple[str, np.ndarray, dict[str, Any]]] = [
            ("route_c_hybrid", pred_hyb_6[s_mask], {"is_zeroshot": True, "role": "primary_route_c_hybrid"}),
            ("route_c_all_path", pred_all_6[s_mask], {"is_zeroshot": True, "role": "route_c_all_locus_path"}),
        ]
        if s_name in ("both_matched", "exact_match"):
            models_to_eval.append(
                ("route_c_pair_path", pred_pair_6[s_mask], {"is_zeroshot": True, "role": "route_c_matched2pas_pair_path"})
            )
        models_to_eval.extend([
            ("expr_ridge_mean_only", pred_mean_6[s_mask], {"is_zeroshot": True, "role": "fair_zeroshot_gene_constant_tissue_mean_baseline"}),
            ("legacy_get_gtex_activity", pred_legacy_6[s_mask], {"is_zeroshot": True, "role": "pre_route_c_legacy_get_gtex_activity_use_delta_false"}),
            ("oracle_tissue_mean_chr1_17_non_zeroshot", pred_oracle_tr[s_mask], {"is_zeroshot": False, "role": "non_zeroshot_oracle_reference_uses_heldout_tissue_labels_on_chr1_17"}),
            ("oracle_tissue_mean_empirical_non_zeroshot", pred_oracle_emp[s_mask], {"is_zeroshot": False, "role": "non_zeroshot_oracle_reference_uses_heldout_chr20_22_tissue_means"}),
        ])

        s_res = {"n_loci": int(s_mask.sum()), "models": {}}
        print(f"\n  === Held-Out chr20-22 Stratum: {s_name} (n={int(s_mask.sum())}) ===", flush=True)
        for m_name, p_sub, m_meta in models_to_eval:
            ev = evaluate_heldout6_matrix(
                Y_sub, p_sub, held6_names, n_boot=int(args.boot_reps), seed=int(args.seed)
            )
            ev.update(m_meta)
            s_res["models"][m_name] = ev
            a15 = ev["all_15_pairs"]
            ns6 = ev["non_sibling_6_pairs"]
            print(
                f"    {m_name:<42s} | dm6={ev['demeaned_6heldout_rho']:+.4f} dc6_r={ev['double_centered_6heldout_r']:+.4f} | "
                f"all15: mae={a15['mean_offset_mae']:.4f} dir={a15['mean_dir_hits']:2d}/15 rho={a15['mean_residual_rho']:+.4f} {a15['gene_clustered_boot95_ci']} | "
                f"ns6: rho={ns6['mean_residual_rho']:+.4f} {ns6['gene_clustered_boot95_ci']}",
                flush=True,
            )
        heldout_eval[s_name] = s_res

    report = {
        "meta": {
            "task": "Route C Option 3A Decoupled GTExLowRankHead Training & One-Shot Held-Out Evaluation",
            "zero_leakage_contract": (
                "100% GTEx-blind features from frozen MPRA CisEncoderV2 + frozen ENCODE eCLIP "
                "RBPFoundationEncoder1024; 26-organ LOO model selection strictly on chr1-17 -> chr18-19 "
                "across 44 seen GTEx tissues; final refit strictly on chr1-17 x 44 seen tissues; "
                "one-shot held-out evaluation on chr20-22 x 6 held-out GTEx tissues."
            ),
            "feature_schema_version": GTEX_LOWRANK_FEATURE_VERSION,
            "feature_spec_all": list(GTEX_ALL_FEATURE_SPEC),
            "feature_spec_pair": list(GTEX_PAIR_FEATURE_SPEC),
            "seen44_tissues": seen44_names,
            "heldout6_tissues": held6_names,
            "non_sibling_heldout_tissues": sorted(NON_SIBLING_HELDOUT_SET),
            "pre_upgrade_ckpt_sha256": base_sha,
            "upgraded_ckpt_sha256": out_sha,
            "frozen_backbone_keys_checked": n_frozen_checked,
            "frozen_backbone_dtype_and_bytes_exact": n_frozen_dtype_exact,
            "frozen_backbone_bn_counter_dtype_migrated": len(bn_counter_dtype_migrated),
            "frozen_backbone_parity_note": (
                f"{n_frozen_dtype_exact}/{n_frozen_checked} core tensors match identically in shape, dtype, and raw bytes; "
                f"{len(bn_counter_dtype_migrated)}/{n_frozen_checked} BatchNorm num_batches_tracked counters migrated "
                f"float32->int64 at identical integer value (max_abs_diff={max_frozen_diff:.1f})."
            ),
            "frozen_backbone_max_abs_diff": max_frozen_diff,
            "feature_provenance_manifest": feat_pack.get("provenance_manifest"),
            "raw_log2_vs_rbp_z_max_abs_diff": raw_vs_z_diff,
            "n_parameters_unified": int(model.count_parameters()),
            "n_parameters_gtex_lowrank_head": int(sum(p.numel() for p in model.gtex_lowrank_head.parameters())),
            "device": str(device),
            "elapsed_s": round(time.time() - t_global, 1),
        },
        "locked_config_from_chr18_19_dev": locked_cfg,
        "final_44seen_fit_diagnostics": fit_final["fit_diagnostics"],
        "dev_chr18_19_26organ_loo_ablation": dev_ablation,
        "heldout_chr20_22_6tissues_oneshot": heldout_eval,
    }

    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    clean_rep = sanitize_json(report)
    serialized = json.dumps(clean_rep, indent=2, allow_nan=False)
    out_json_path.write_text(serialized, encoding="utf-8")
    print(f"\n=== [ROUTE C COMPLETE] Wrote {out_json_path} ({len(serialized)/1024:.1f} KB) in {report['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
