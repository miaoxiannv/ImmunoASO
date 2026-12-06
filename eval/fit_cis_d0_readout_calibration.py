#!/usr/bin/env python3
"""
Route A Dev-Only Frozen-Trunk Cis Distal Anchor (d0) Readout Calibration
========================================================================
Fits the 1-scalar library-free distal anchor `d0` for `CisEncoderV2` / `ImmunoASOUnified`
calibrated band readout (`score_cis_band_calibrated`):
    z(x; band, d0) = logsumexp(l[b0:b1]) - logsumexp([l[:b0], l[b1:205], d0])

Strict Zero-Leakage Contract:
  - Fitting split: STRICTLY `data/causal_v2/pillar1_mpra/mpra_random_train.h5` +
    `mpra_random_train_cuts205.npz` (deterministic stratified subsample across all 12
    libraries with `total_count >= 50`).
  - Evaluation split: STRICTLY `data/causal_v2/pillar1_mpra/mpra_random_val.h5` +
    `mpra_random_val_cuts205.npz` (held-out dev validation split + dev-only synthetic SNV ISM).
  - ZERO contact with `mpra_measured_variants_test.parquet`, `mpra_random_test.h5`,
    `literature_apa_aso_benchmark.csv`, or any chr20-22 held-out loci.
  - Frozen trunk: ZERO weights of `ImmunoASOUnified` / `CisEncoderV2` are modified.

Outputs:
  `results/route_a_cis_d0_calibration.json`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import h5py
import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp as sp_logsumexp
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.causal_apa_v2 import ImmunoASOUnified
from immunoaso.models.external_sota import ExactAPARENT2, u8_to_onehot_ncl

P1_DIR = ROOT / "data" / "causal_v2" / "pillar1_mpra"
TRAIN_H5 = P1_DIR / "mpra_random_train.h5"
TRAIN_CUTS = P1_DIR / "mpra_random_train_cuts205.npz"
VAL_H5 = P1_DIR / "mpra_random_val.h5"
VAL_CUTS = P1_DIR / "mpra_random_val_cuts205.npz"
LIB_VOCAB_JSON = P1_DIR / "mpra_library_vocab.json"

UNIFIED_CKPT = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
AP2_H5 = (
    ROOT
    / "data"
    / "public_benchmarks"
    / "aparent2_official"
    / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
)
DEFAULT_OUT_JSON = ROOT / "results" / "route_a_cis_d0_calibration.json"

SEED = 20261206
LOGIT_CLAMP = 16.118095  # Matches log(1e-7 / (1 - 1e-7)), encode_cis_205, and ExactAPARENT2
BANDS: dict[str, tuple[int, int]] = {
    "band_80_110": (80, 110),
    "band_77_127": (77, 127),
}


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and replace non-finite floats with None."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    return obj


def safe_pearson(y: np.ndarray, x: np.ndarray) -> float | None:
    if len(y) < 3 or float(np.std(y)) < 1e-12 or float(np.std(x)) < 1e-12:
        return None
    r = float(pearsonr(y, x)[0])
    return r if math.isfinite(r) else None


def safe_spearman(y: np.ndarray, x: np.ndarray) -> float | None:
    if len(y) < 3 or float(np.std(y)) < 1e-12 or float(np.std(x)) < 1e-12:
        return None
    rho = float(spearmanr(y, x)[0])
    return rho if math.isfinite(rho) else None


def demean_by_group(arr: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Subtract each library's mean in float64 to isolate pure within-library variation."""
    out = np.asarray(arr, dtype=np.float64).copy()
    for g in np.unique(group_ids):
        m = group_ids == g
        out[m] -= float(np.mean(out[m]))
    return out


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute float64 Pearson r, Spearman rho, OLS calibration slope/intercept, MAE, RMSE, and stds."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[ok]
    yp = yp[ok]
    n = int(len(yt))
    if n < 3:
        return {
            "n": n,
            "pearson_r": None,
            "spearman_rho": None,
            "ols_slope": None,
            "ols_intercept": None,
            "mae": None,
            "rmse": None,
            "pred_std": None,
            "target_std": None,
            "std_ratio_pred_over_target": None,
        }
    r = safe_pearson(yt, yp)
    rho = safe_spearman(yt, yp)
    yp_mean = float(np.mean(yp))
    yt_mean = float(np.mean(yt))
    yp_c = yp - yp_mean
    yt_c = yt - yt_mean
    var_p = float(np.dot(yp_c, yp_c))
    if var_p > 1e-15:
        slope = float(np.dot(yp_c, yt_c) / var_p)
        intercept = float(yt_mean - slope * yp_mean)
    else:
        slope = None
        intercept = None
    diff = yp - yt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    p_std = float(np.std(yp))
    t_std = float(np.std(yt))
    std_ratio = float(p_std / t_std) if t_std > 1e-12 else None
    return {
        "n": n,
        "pearson_r": round(r, 5) if r is not None else None,
        "spearman_rho": round(rho, 5) if rho is not None else None,
        "ols_slope": round(slope, 5) if slope is not None else None,
        "ols_intercept": round(intercept, 5) if intercept is not None else None,
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "pred_std": round(p_std, 5),
        "target_std": round(t_std, 5),
        "std_ratio_pred_over_target": round(std_ratio, 5) if std_ratio is not None else None,
    }


def fast_pearson(y: np.ndarray, x: np.ndarray) -> float:
    yc = y - y.mean()
    xc = x - x.mean()
    denom = math.sqrt(float(np.dot(yc, yc) * np.dot(xc, xc)))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(yc, xc) / denom)


def library_clustered_bootstrap_diff(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    lib_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
    within_library_demean: bool = True,
) -> dict[str, Any]:
    """Library-clustered bootstrap 95% CI for r(A) - r(B) (pooled/within-lib & macro-library)."""
    uniq_libs = np.unique(lib_ids)
    G = len(uniq_libs)
    n_c = np.zeros(G, dtype=np.float64)
    sy_c = np.zeros(G, dtype=np.float64)
    sy2_c = np.zeros(G, dtype=np.float64)
    sa_c = np.zeros(G, dtype=np.float64)
    sa2_c = np.zeros(G, dtype=np.float64)
    sya_c = np.zeros(G, dtype=np.float64)
    sb_c = np.zeros(G, dtype=np.float64)
    sb2_c = np.zeros(G, dtype=np.float64)
    syb_c = np.zeros(G, dtype=np.float64)
    per_lib_ra = np.zeros(G, dtype=np.float64)
    per_lib_rb = np.zeros(G, dtype=np.float64)
    per_lib_valid = np.zeros(G, dtype=bool)

    for gi, lid in enumerate(uniq_libs):
        m = lib_ids == lid
        yi = np.asarray(y[m], dtype=np.float64)
        ai = np.asarray(pred_a[m], dtype=np.float64)
        bi = np.asarray(pred_b[m], dtype=np.float64)
        if within_library_demean:
            yi = yi - yi.mean()
            ai = ai - ai.mean()
            bi = bi - bi.mean()
        n_c[gi] = float(len(yi))
        sy_c[gi] = float(yi.sum())
        sy2_c[gi] = float(np.dot(yi, yi))
        sa_c[gi] = float(ai.sum())
        sa2_c[gi] = float(np.dot(ai, ai))
        sya_c[gi] = float(np.dot(yi, ai))
        sb_c[gi] = float(bi.sum())
        sb2_c[gi] = float(np.dot(bi, bi))
        syb_c[gi] = float(np.dot(yi, bi))
        if len(yi) >= 3 and yi.std() > 1e-12 and ai.std() > 1e-12 and bi.std() > 1e-12:
            per_lib_ra[gi] = fast_pearson(yi, ai)
            per_lib_rb[gi] = fast_pearson(yi, bi)
            per_lib_valid[gi] = True

    def _r_from_weights(w: np.ndarray) -> tuple[float, float]:
        N = float(np.dot(w, n_c))
        SY = float(np.dot(w, sy_c))
        SY2 = float(np.dot(w, sy2_c))
        SA = float(np.dot(w, sa_c))
        SA2 = float(np.dot(w, sa2_c))
        SYA = float(np.dot(w, sya_c))
        SB = float(np.dot(w, sb_c))
        SB2 = float(np.dot(w, sb2_c))
        SYB = float(np.dot(w, syb_c))
        vy = max(SY2 - SY * SY / N, 0.0)
        va = max(SA2 - SA * SA / N, 0.0)
        vb = max(SB2 - SB * SB / N, 0.0)
        ra = (SYA - SY * SA / N) / math.sqrt(vy * va) if (vy > 1e-15 and va > 1e-15) else 0.0
        rb = (SYB - SY * SB / N) / math.sqrt(vy * vb) if (vy > 1e-15 and vb > 1e-15) else 0.0
        return ra, rb

    ones = np.ones(G, dtype=np.float64)
    ra_pt, rb_pt = _r_from_weights(ones)
    delta_pt = ra_pt - rb_pt
    macro_pt = float(np.mean(per_lib_ra[per_lib_valid] - per_lib_rb[per_lib_valid]))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    boot_delta = np.empty(n_boot, dtype=np.float64)
    boot_macro = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        w = np.bincount(draws[bi], minlength=G).astype(np.float64)
        ra_b, rb_b = _r_from_weights(w)
        boot_delta[bi] = ra_b - rb_b
        wv = w * per_lib_valid.astype(np.float64)
        boot_macro[bi] = float(np.dot(wv, per_lib_ra - per_lib_rb) / max(wv.sum(), 1.0))

    ci_lo, ci_hi = np.percentile(boot_delta, [2.5, 97.5])
    m_lo, m_hi = np.percentile(boot_macro, [2.5, 97.5])
    return {
        "n_clusters": int(G),
        "n_boot": int(n_boot),
        "r_a_point": round(float(ra_pt), 5),
        "r_b_point": round(float(rb_pt), 5),
        "delta_r_point": round(float(delta_pt), 5),
        "delta_r_ci95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "macro_delta_r_point": round(float(macro_pt), 5),
        "macro_delta_r_ci95": [round(float(m_lo), 5), round(float(m_hi), 5)],
        "macro_ci_excludes_zero": bool(m_lo > 0.0 or m_hi < 0.0),
    }


def select_stratified_indices(
    raw_lib: np.ndarray,
    tot: np.ndarray,
    raw_vocab: dict[str, str],
    cap_ge50: int,
    min_per_lib: int,
    strict_ge50_only: bool,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic library-stratified selection prioritizing `total_count >= 50`."""
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    lib_summary: dict[str, Any] = {}
    for rid_s, name in sorted(raw_vocab.items(), key=lambda x: int(x[0])):
        rid = int(rid_s)
        idx_all = np.flatnonzero(raw_lib == rid)
        idx_hi = idx_all[tot[idx_all] >= 50]
        if len(idx_hi) > cap_ge50:
            pick_hi = np.sort(rng.choice(idx_hi, size=cap_ge50, replace=False))
        else:
            pick_hi = idx_hi
        if strict_ge50_only:
            pick = pick_hi
        else:
            idx_lo = idx_all[tot[idx_all] < 50]
            need = max(0, min(len(idx_all), min_per_lib) - len(pick_hi))
            if need > 0 and len(idx_lo) > 0:
                pick_lo = np.sort(rng.choice(idx_lo, size=min(need, len(idx_lo)), replace=False))
                pick = np.sort(np.concatenate([pick_hi, pick_lo]))
            else:
                pick = pick_hi
        parts.append(pick)
        lib_summary[name] = {
            "raw_library_index": rid,
            "pool_total": int(len(idx_all)),
            "pool_tot_ge_50": int(len(idx_hi)),
            "selected_total": int(len(pick)),
            "selected_tot_ge_50": int(len(pick_hi)),
            "selected_median_tot": float(np.median(tot[pick])) if len(pick) > 0 else 0.0,
        }
    sel = np.sort(np.concatenate(parts))
    return sel, lib_summary


def load_mpra_subset(
    h5_path: Path,
    cuts_path: Path,
    raw_vocab: dict[str, str],
    raw_to_contig: np.ndarray,
    cap_ge50: int,
    min_per_lib: int,
    strict_ge50_only: bool,
    seed: int,
) -> dict[str, Any]:
    """Load a stratified subset from an MPRA HDF5 + sparse cuts205 NPZ pair."""
    with h5py.File(h5_path, "r") as hf:
        raw_lib_all = hf["library_index"][:].astype(np.int64)
        tot_all = hf["total_count"][:].astype(np.int64)
        sel_idx, lib_summary = select_stratified_indices(
            raw_lib_all,
            tot_all,
            raw_vocab,
            cap_ge50=cap_ge50,
            min_per_lib=min_per_lib,
            strict_ge50_only=strict_ge50_only,
            seed=seed,
        )
        seq_u8 = hf["seq_u8"][sel_idx]
        prox = hf["proximal_count"][sel_idx].astype(np.int64)
        dist = hf["distal_count"][sel_idx].astype(np.int64)
        tot = tot_all[sel_idx]
        raw_lib = raw_lib_all[sel_idx]

    contig_lib = raw_to_contig[raw_lib]
    assert (contig_lib >= 0).all()
    cuts_csr = sp.load_npz(cuts_path).tocsr()
    cuts_dense = cuts_csr[sel_idx].toarray().astype(np.int64)
    assert int(np.max(np.abs(cuts_dense.sum(axis=1) - prox))) == 0
    assert int(np.max(np.abs(prox + dist - tot))) == 0

    c_80_110 = cuts_dense[:, 80:110].sum(axis=1)
    c_77_127 = cuts_dense[:, 77:127].sum(axis=1)
    # Empirical band log-odds (Jeffreys +0.5 smoothing matching HDF5 isoform_logodds)
    y_all = np.log((prox + 0.5) / (dist + 0.5))
    y_band_80_110 = np.log((c_80_110 + 0.5) / ((tot - c_80_110) + 0.5))
    y_band_77_127 = np.log((c_77_127 + 0.5) / ((tot - c_77_127) + 0.5))
    return {
        "n": int(len(sel_idx)),
        "seq_u8": seq_u8,
        "contig_lib": contig_lib,
        "tot": tot,
        "prox": prox,
        "targets": {
            "band_80_110": y_band_80_110,
            "band_77_127": y_band_77_127,
            "y_all": y_all,
        },
        "lib_summary": lib_summary,
    }


@torch.no_grad()
def forward_cis_logits_206(
    unified: ImmunoASOUnified,
    seq_u8: np.ndarray,
    batch_size: int = 128,
    label: str = "split",
) -> tuple[np.ndarray, float]:
    """Run frozen `ImmunoASOUnified.cis_encoder(x, lib_ids=None)` in strict float32."""
    fcis = unified.cis_encoder
    N = len(seq_u8)
    l206 = np.empty((N, 206), dtype=np.float32)
    t0 = time.time()
    log_step = max(batch_size * 24, 3072)
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        xb = u8_to_onehot_ncl(torch.from_numpy(seq_u8[i:j]))
        l206[i:j] = fcis.forward(xb, lib_ids=None)["logits_206"].float().cpu().numpy()
        if j % log_step < batch_size or j == N:
            print(f"    [CisEncoderV2 {label}] {j:,}/{N:,} ({time.time() - t0:.1f}s)", flush=True)
    return l206, float(time.time() - t0)


@torch.no_grad()
def forward_ap2_logits_206(
    ap2: ExactAPARENT2,
    seq_u8: np.ndarray,
    batch_size: int = 128,
    label: str = "val",
) -> tuple[np.ndarray, float]:
    """Run frozen `ExactAPARENT2` (lib_idx=11) in strict float32."""
    N = len(seq_u8)
    l206 = np.empty((N, 206), dtype=np.float32)
    t0 = time.time()
    log_step = max(batch_size * 24, 3072)
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        xb = u8_to_onehot_ncl(torch.from_numpy(seq_u8[i:j])).unsqueeze(2)
        l206[i:j] = ap2.forward_logits_206(xb).float().cpu().numpy()
        if j % log_step < batch_size or j == N:
            print(f"    [ExactAPARENT2 {label}] {j:,}/{N:,} ({time.time() - t0:.1f}s)", flush=True)
    return l206, float(time.time() - t0)


def precompute_band_lse(l206: np.ndarray, band: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Precompute float64 `(lse_in, lse_out_prox)` for O(N) evaluation of arbitrary `d0`."""
    b0, b1 = int(band[0]), int(band[1])
    l205 = np.asarray(l206[:, :205], dtype=np.float64)
    lse_in = sp_logsumexp(l205[:, b0:b1], axis=1)
    l_out_prox = np.concatenate([l205[:, :b0], l205[:, b1:205]], axis=1)
    lse_out_prox = sp_logsumexp(l_out_prox, axis=1)
    return lse_in, lse_out_prox


def eval_band_d0(
    lse_in: np.ndarray,
    lse_out_prox: np.ndarray,
    d0: float,
    clip_val: float | None = None,
) -> np.ndarray:
    """Exact float64 `lse_in - logaddexp(lse_out_prox, d0)` matching `score_cis_band_calibrated`."""
    lse_out = np.logaddexp(lse_out_prox, float(d0))
    z = lse_in - lse_out
    if clip_val is not None:
        c = float(clip_val)
        z = np.clip(z, -c, c)
    return z


def eval_ap2_band(l206: np.ndarray, band: tuple[int, int], clip_val: float = 16.118095) -> np.ndarray:
    b0, b1 = int(band[0]), int(band[1])
    l64 = np.asarray(l206, dtype=np.float64)
    lse_in = sp_logsumexp(l64[:, b0:b1], axis=1)
    l_out = np.concatenate([l64[:, :b0], l64[:, b1:]], axis=1)
    lse_out = sp_logsumexp(l_out, axis=1)
    return np.clip(lse_in - lse_out, -clip_val, clip_val)


def fit_d0_objectives_on_train(
    lse_in: np.ndarray,
    lse_out_prox: np.ndarray,
    y_train: np.ndarray,
    lib_train: np.ndarray,
    clip_val: float | None = LOGIT_CLAMP,
) -> dict[str, Any]:
    """
    Fit scalar `d0` strictly on `mpra_random_train` under three clean, zero-leakage criteria:
      1. `min_demeaned_mse`: minimizes within-library demeaned MSE with unit slope (simultaneously
         optimizes correlation AND logit-scale calibration without any post-hoc slope rescale).
      2. `max_within_lib_r`: maximizes within-library demeaned Pearson r.
      3. `max_macro_lib_r`: maximizes unweighted macro-average Pearson r across all 12 libraries.
    Also records a dense 1D grid profile over `d0 in [-4.0, 10.0]` for transparency.
    """
    y_dm = demean_by_group(y_train, lib_train)
    uniq_libs = np.unique(lib_train)
    lib_masks = [lib_train == lid for lid in uniq_libs]
    y_per_lib = [y_train[m] for m in lib_masks]

    def _obj_demeaned_mse(d0: float) -> float:
        z = eval_band_d0(lse_in, lse_out_prox, d0, clip_val=clip_val)
        z_dm = demean_by_group(z, lib_train)
        diff = z_dm - y_dm
        return float(np.mean(diff * diff))

    def _obj_neg_within_lib_r(d0: float) -> float:
        z = eval_band_d0(lse_in, lse_out_prox, d0, clip_val=clip_val)
        z_dm = demean_by_group(z, lib_train)
        return -fast_pearson(y_dm, z_dm)

    def _obj_neg_macro_lib_r(d0: float) -> float:
        z = eval_band_d0(lse_in, lse_out_prox, d0, clip_val=clip_val)
        rs = [fast_pearson(yi, z[m]) for yi, m in zip(y_per_lib, lib_masks)]
        return -float(np.mean(rs))

    res_mse = minimize_scalar(_obj_demeaned_mse, bounds=(-6.0, 12.0), method="bounded", options={"xatol": 1e-4})
    res_wr = minimize_scalar(_obj_neg_within_lib_r, bounds=(-6.0, 12.0), method="bounded", options={"xatol": 1e-4})
    res_mr = minimize_scalar(_obj_neg_macro_lib_r, bounds=(-6.0, 12.0), method="bounded", options={"xatol": 1e-4})

    grid_vals = [-4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0]
    grid_profile = []
    for d_g in grid_vals:
        z = eval_band_d0(lse_in, lse_out_prox, d_g, clip_val=clip_val)
        z_dm = demean_by_group(z, lib_train)
        m_dm = compute_reg_metrics(y_dm, z_dm)
        macro_r = float(np.mean([fast_pearson(yi, z[m]) for yi, m in zip(y_per_lib, lib_masks)]))
        grid_profile.append({
            "d0": d_g,
            "train_demeaned_mse": round(float(np.mean((z_dm - y_dm) ** 2)), 5),
            "train_within_lib_r": m_dm["pearson_r"],
            "train_within_lib_ols_slope": m_dm["ols_slope"],
            "train_macro_lib_r": round(macro_r, 5),
        })

    return {
        "clip_val": clip_val,
        "min_demeaned_mse": {
            "d0": round(float(res_mse.x), 5),
            "train_objective_mse": round(float(res_mse.fun), 5),
        },
        "max_within_lib_r": {
            "d0": round(float(res_wr.x), 5),
            "train_objective_within_lib_r": round(float(-res_wr.fun), 5),
        },
        "max_macro_lib_r": {
            "d0": round(float(res_mr.x), 5),
            "train_objective_macro_lib_r": round(float(-res_mr.fun), 5),
        },
        "train_grid_profile": grid_profile,
    }


def evaluate_val_candidate(
    z_pred: np.ndarray,
    y_val: np.ndarray,
    lib_val: np.ndarray,
    contig_to_name: dict[int, str],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
) -> dict[str, Any]:
    """Comprehensive held-out `mpra_random_val` evaluation (within-lib, pooled, macro, doubledope, paired deltas)."""
    y_dm = demean_by_group(y_val, lib_val)
    z_dm = demean_by_group(z_pred, lib_val)

    per_lib: dict[str, Any] = {}
    lib_rs = []
    lib_rhos = []
    for cid in sorted(contig_to_name.keys()):
        lname = contig_to_name[cid]
        m = lib_val == cid
        mt = compute_reg_metrics(y_val[m], z_pred[m])
        per_lib[lname] = mt
        if mt["pearson_r"] is not None:
            lib_rs.append(mt["pearson_r"])
        if mt["spearman_rho"] is not None:
            lib_rhos.append(mt["spearman_rho"])

    dy = y_val[pair_j] - y_val[pair_i]
    dz = z_pred[pair_j] - z_pred[pair_i]

    return {
        "within_library_demeaned": compute_reg_metrics(y_dm, z_dm),
        "pooled_raw": compute_reg_metrics(y_val, z_pred),
        "macro_library_mean_r": round(float(np.mean(lib_rs)), 5) if lib_rs else None,
        "macro_library_mean_rho": round(float(np.mean(lib_rhos)), 5) if lib_rhos else None,
        "doubledope_pure_cis": per_lib.get("doubledope"),
        "within_library_paired_deltas": compute_reg_metrics(dy, dz),
        "per_library": per_lib,
    }


def run_dev_ism_check(
    unified: ImmunoASOUnified,
    ap2: ExactAPARENT2,
    val_pack: dict[str, Any],
    val_im_l206: np.ndarray,
    val_ap2_l206: np.ndarray,
    contig_to_name: dict[int, str],
    band_d0_map: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """
    Dev-only synthetic single-nucleotide point-mutation (ISM) sensitivity diagnostic on 60
    high-count `mpra_random_val` sequences (20 doubledope, 20 simple, 20 tomm5_up_n20c20_dn_c20)
    across 5 positional zones, specifically verifying whether calibrated `d0` shrinks the
    2.38x far-downstream `[126:204]` over-amplification relative to frozen `ExactAPARENT2`.
    """
    rng = np.random.default_rng(SEED + 303)
    seq_u8 = val_pack["seq_u8"]
    contig_lib = val_pack["contig_lib"]
    tot = val_pack["tot"]

    wt_indices: list[int] = []
    for target_lname in ("doubledope", "simple", "tomm5_up_n20c20_dn_c20"):
        cids = [c for c, nm in contig_to_name.items() if nm == target_lname]
        if not cids:
            continue
        pool = np.flatnonzero((contig_lib == cids[0]) & (tot >= 50))
        if len(pool) < 20:
            pool = np.flatnonzero(contig_lib == cids[0])
        pick = np.sort(rng.choice(pool, size=min(20, len(pool)), replace=False))
        wt_indices.extend(pick.tolist())

    zones = [
        ("far_up_0_44", 0, 45, 5),
        ("USE_45_69", 45, 70, 6),
        ("CSE_70_75", 70, 76, 6),
        ("DSE_76_125", 76, 126, 8),
        ("far_dn_126_204", 126, 205, 5),
    ]
    mut_seqs: list[np.ndarray] = []
    mut_ref_idx: list[int] = []
    mut_zone: list[str] = []
    for global_i in wt_indices:
        base_seq = seq_u8[global_i]
        for zname, lo, hi, n_pos in zones:
            positions = np.linspace(lo, hi - 1, num=min(n_pos, hi - lo), dtype=int)
            for pos in np.unique(positions):
                m_seq = base_seq.copy()
                m_seq[pos] = (int(m_seq[pos]) + 1 + int(rng.integers(0, 3))) % 4
                mut_seqs.append(m_seq)
                mut_ref_idx.append(global_i)
                mut_zone.append(zname)

    mut_arr = np.stack(mut_seqs, axis=0)
    mut_ref_arr = np.array(mut_ref_idx, dtype=np.int64)
    mut_zone_arr = np.array(mut_zone)

    mut_im_l206, t_im = forward_cis_logits_206(unified, mut_arr, batch_size=128, label="ism_dev")
    mut_ap2_l206, t_ap2 = forward_ap2_logits_206(ap2, mut_arr, batch_size=128, label="ism_dev")

    out_ism: dict[str, Any] = {
        "n_wt_sequences": len(wt_indices),
        "n_total_snvs": int(len(mut_arr)),
        "elapsed_s": round(t_im + t_ap2, 2),
        "by_band": {},
    }

    for bname, band in BANDS.items():
        ap2_wt = eval_ap2_band(val_ap2_l206, band)
        ap2_mut = eval_ap2_band(mut_ap2_l206, band)
        da = ap2_mut - ap2_wt[mut_ref_arr]

        lse_in_wt, lse_op_wt = precompute_band_lse(val_im_l206, band)
        lse_in_mut, lse_op_mut = precompute_band_lse(mut_im_l206, band)

        band_block: dict[str, Any] = {}
        for cname, d0_val in band_d0_map[bname].items():
            z_wt = eval_band_d0(lse_in_wt, lse_op_wt, d0_val, clip_val=LOGIT_CLAMP)
            z_mut = eval_band_d0(lse_in_mut, lse_op_mut, d0_val, clip_val=LOGIT_CLAMP)
            di = z_mut - z_wt[mut_ref_arr]

            def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
                di_s = di[mask]
                da_s = da[mask]
                m = compute_reg_metrics(di_s, da_s)
                nt = np.abs(da_s) >= 0.1
                sign_ok = float(np.mean(np.sign(di_s[nt]) == np.sign(da_s[nt]))) if int(nt.sum()) >= 5 else None
                mean_abs_im = float(np.mean(np.abs(di_s)))
                mean_abs_ap = float(np.mean(np.abs(da_s)))
                return {
                    "n_snvs": int(mask.sum()),
                    "pearson_r_vs_ap2": m["pearson_r"],
                    "spearman_rho_vs_ap2": m["spearman_rho"],
                    "ols_slope_immuno_on_ap2": m["ols_slope"],
                    "mean_abs_delta_immuno": round(mean_abs_im, 5),
                    "mean_abs_delta_ap2": round(mean_abs_ap, 5),
                    "abs_scale_ratio_immuno_over_ap2": round(mean_abs_im / max(mean_abs_ap, 1e-12), 5),
                    "sign_agreement_abs_ap2_ge_0p1": round(sign_ok, 5) if sign_ok is not None else None,
                }

            band_block[cname] = {
                "d0": round(float(d0_val), 5),
                "overall": _slice_stats(np.ones(len(mut_arr), dtype=bool)),
                "by_zone": {zname: _slice_stats(mut_zone_arr == zname) for zname, _, _, _ in zones},
            }
        out_ism["by_band"][bname] = band_block
    return out_ism


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit frozen-trunk cis d0 calibration strictly on MPRA train/val.")
    parser.add_argument("--train-cap-ge50", type=int, default=1250, help="Max total_count>=50 train seqs per library.")
    parser.add_argument("--val-cap-ge50", type=int, default=1200, help="Max total_count>=50 val seqs per library.")
    parser.add_argument("--val-min-per-lib", type=int, default=800, help="Min val seqs per library (matches P0-B).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print("=== [Route A Dev-Only Frozen-Trunk Cis d0 Calibration (MPRA train -> val)] ===", flush=True)
    raw_vocab: dict[str, str] = json.loads(LIB_VOCAB_JSON.read_text(encoding="utf-8"))
    sorted_raw_ids = sorted(int(k) for k in raw_vocab.keys())
    max_raw_id = max(sorted_raw_ids)
    raw_to_contig = np.full(max_raw_id + 1, -1, dtype=np.int64)
    contig_to_name: dict[int, str] = {}
    for cid, rid in enumerate(sorted_raw_ids):
        raw_to_contig[rid] = cid
        contig_to_name[cid] = raw_vocab[str(rid)]

    # Load frozen ImmunoASOUnified checkpoint (strict=True!) and frozen ExactAPARENT2
    ck = torch.load(UNIFIED_CKPT, map_location="cpu", weights_only=False)
    unified = ImmunoASOUnified(**ck["config"]).to(dtype=torch.float32).eval()
    unified.load_state_dict(ck["model_state_dict"], strict=True)
    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).to(dtype=torch.float32).eval()

    # 1. Load STRICTLY train & val splits (NEVER test / variants / blind ASOs!)
    train_pack = load_mpra_subset(
        TRAIN_H5,
        TRAIN_CUTS,
        raw_vocab,
        raw_to_contig,
        cap_ge50=args.train_cap_ge50,
        min_per_lib=0,
        strict_ge50_only=True,
        seed=SEED,
    )
    val_pack = load_mpra_subset(
        VAL_H5,
        VAL_CUTS,
        raw_vocab,
        raw_to_contig,
        cap_ge50=args.val_cap_ge50,
        min_per_lib=args.val_min_per_lib,
        strict_ge50_only=False,
        seed=20261205,  # Matches P0-B exact dev validation cohort
    )
    print(
        f"  Loaded train N={train_pack['n']:,} (all tot>=50) and val N={val_pack['n']:,} "
        f"(tot>=50: {int((val_pack['tot'] >= 50).sum()):,})",
        flush=True,
    )

    # 2. Run frozen CisEncoderV2 on train & val, plus ExactAPARENT2 on val
    train_im_l206, t_tr_im = forward_cis_logits_206(unified, train_pack["seq_u8"], args.batch_size, label="train")
    val_im_l206, t_va_im = forward_cis_logits_206(unified, val_pack["seq_u8"], args.batch_size, label="val")
    val_ap2_l206, t_va_ap2 = forward_ap2_logits_206(ap2, val_pack["seq_u8"], args.batch_size, label="val")

    # Verify exact numerical parity with ImmunoASOUnified.score_cis_band_calibrated
    with torch.no_grad():
        xb_chk = u8_to_onehot_ncl(torch.from_numpy(val_pack["seq_u8"][:256]))
        sc_mod = unified.score_cis_band_calibrated(xb_chk, band=(80, 110), d0=2.75, clip_val=LOGIT_CLAMP).cpu().numpy()
    lse_in_chk, lse_op_chk = precompute_band_lse(val_im_l206[:256], (80, 110))
    sc_np = eval_band_d0(lse_in_chk, lse_op_chk, 2.75, clip_val=LOGIT_CLAMP)
    parity_max_diff = float(np.max(np.abs(sc_mod - sc_np)))
    assert parity_max_diff < 1e-6, f"Parity check failed: max_diff={parity_max_diff}"
    print(f"  Method parity check (`score_cis_band_calibrated` vs float64 formula): max_abs_diff={parity_max_diff:.2e}", flush=True)

    # Build deterministic within-library paired indices on val (1,000 pairs/library = 12,000 pairs)
    rng_p = np.random.default_rng(SEED + 202)
    pi_l, pj_l = [], []
    for cid in sorted(contig_to_name.keys()):
        pool = np.flatnonzero(val_pack["contig_lib"] == cid)
        i_idx = rng_p.integers(0, len(pool), size=1000)
        j_idx = (i_idx + rng_p.integers(1, len(pool), size=1000)) % len(pool)
        pi_l.append(pool[i_idx])
        pj_l.append(pool[j_idx])
    pair_i = np.concatenate(pi_l)
    pair_j = np.concatenate(pj_l)

    # 3. Fit d0 strictly on train and evaluate on held-out val for BOTH (80, 110) and (77, 127)
    calibration_by_band: dict[str, Any] = {}
    band_d0_for_ism: dict[str, dict[str, float]] = {}

    for bname, band in BANDS.items():
        print(f"\n--- [Calibrating {bname} = {band}] ---", flush=True)
        tr_lse_in, tr_lse_op = precompute_band_lse(train_im_l206, band)
        va_lse_in, va_lse_op = precompute_band_lse(val_im_l206, band)
        y_tr = train_pack["targets"][bname]
        y_va = val_pack["targets"][bname]

        # Fit d0 strictly UNCLIPPED (`clip_val=None`) on mpra_random_train to eliminate artificial
        # clamp-winsorization abuse (where huge d0 smashes weak sequences into the -16.118 floor).
        fit_res = fit_d0_objectives_on_train(tr_lse_in, tr_lse_op, y_tr, train_pack["contig_lib"], clip_val=None)
        d0_mse = float(fit_res["min_demeaned_mse"]["d0"])
        d0_wr = float(fit_res["max_within_lib_r"]["d0"])
        d0_mr = float(fit_res["max_macro_lib_r"]["d0"])

        candidates = {
            "baseline_d0_0": 0.0,
            "fitted_min_demeaned_mse": d0_mse,
            "fitted_max_within_lib_r": d0_wr,
            "fitted_max_macro_lib_r": d0_mr,
        }
        band_d0_for_ism[bname] = dict(candidates)

        # Evaluate on held-out mpra_random_val BOTH apples-to-apples clamped (16.118095, matching
        # ExactAPARENT2 and encode_cis_205) AND unclipped (pure log-odds sensitivity).
        val_preds: dict[str, np.ndarray] = {
            cname: eval_band_d0(va_lse_in, va_lse_op, d0_v, clip_val=LOGIT_CLAMP) for cname, d0_v in candidates.items()
        }
        val_preds_unclipped: dict[str, np.ndarray] = {
            cname: eval_band_d0(va_lse_in, va_lse_op, d0_v, clip_val=None) for cname, d0_v in candidates.items()
        }
        ap2_val_pred = eval_ap2_band(val_ap2_l206, band, clip_val=LOGIT_CLAMP)

        val_evals: dict[str, Any] = {
            cname: {
                "d0": round(float(d0_v), 5),
                "clip_val": LOGIT_CLAMP,
                **evaluate_val_candidate(val_preds[cname], y_va, val_pack["contig_lib"], contig_to_name, pair_i, pair_j),
            }
            for cname, d0_v in candidates.items()
        }
        val_evals["frozen_exact_aparent2"] = evaluate_val_candidate(
            ap2_val_pred, y_va, val_pack["contig_lib"], contig_to_name, pair_i, pair_j
        )
        val_evals_unclipped: dict[str, Any] = {
            cname: {
                "d0": round(float(d0_v), 5),
                "clip_val": None,
                **evaluate_val_candidate(val_preds_unclipped[cname], y_va, val_pack["contig_lib"], contig_to_name, pair_i, pair_j),
            }
            for cname, d0_v in candidates.items()
        }

        # Library-clustered bootstrap 95% CIs on val (each fitted d0 vs baseline d0=0 AND vs ExactAPARENT2)
        boot_vs_d0_0 = {}
        boot_vs_ap2 = {}
        for bi, cname in enumerate(("fitted_min_demeaned_mse", "fitted_max_within_lib_r", "fitted_max_macro_lib_r")):
            boot_vs_d0_0[cname] = library_clustered_bootstrap_diff(
                y_va,
                val_preds[cname],
                val_preds["baseline_d0_0"],
                val_pack["contig_lib"],
                n_boot=2000,
                seed=SEED + 100 + bi,
                within_library_demean=True,
            )
            boot_vs_ap2[cname] = library_clustered_bootstrap_diff(
                y_va,
                val_preds[cname],
                ap2_val_pred,
                val_pack["contig_lib"],
                n_boot=2000,
                seed=SEED + 200 + bi,
                within_library_demean=True,
            )
        boot_vs_ap2["baseline_d0_0"] = library_clustered_bootstrap_diff(
            y_va,
            val_preds["baseline_d0_0"],
            ap2_val_pred,
            val_pack["contig_lib"],
            n_boot=2000,
            seed=SEED + 250,
            within_library_demean=True,
        )

        # Print concise summary for this band
        for cname in ("baseline_d0_0", "fitted_min_demeaned_mse", "fitted_max_within_lib_r", "fitted_max_macro_lib_r", "frozen_exact_aparent2"):
            ev = val_evals[cname]
            wl = ev["within_library_demeaned"]
            dd = ev["doubledope_pure_cis"]
            d0_str = f"d0={ev['d0']:+6.3f}" if "d0" in ev else "APARENT2  "
            print(
                f"  {cname:<24s} ({d0_str}) | val within-lib r={wl['pearson_r']:.5f} rho={wl['spearman_rho']:.5f} "
                f"slope={wl['ols_slope']:.4f} rmse={wl['rmse']:.4f} | macro_r={ev['macro_library_mean_r']:.5f} | "
                f"doubledope r={dd['pearson_r']:.5f} slope={dd['ols_slope']:.4f}",
                flush=True,
            )

        calibration_by_band[bname] = {
            "band": list(band),
            "fit_clip_val": None,
            "eval_clip_val_primary": LOGIT_CLAMP,
            "train_fit": fit_res,
            "val_evaluation": val_evals,
            "val_evaluation_unclipped_sensitivity": val_evals_unclipped,
            "val_bootstrap_vs_d0_0_within_lib": boot_vs_d0_0,
            "val_bootstrap_vs_ap2_within_lib": boot_vs_ap2,
        }

    # 4. Dev-only Synthetic SNV ISM check (does calibrated d0 shrink far_dn_126_204 2.38x over-amplification?)
    print("\n--- [Dev-Only Synthetic SNV ISM Amplitude Ratio Check vs ExactAPARENT2] ---", flush=True)
    ism_report = run_dev_ism_check(
        unified,
        ap2,
        val_pack,
        val_im_l206,
        val_ap2_l206,
        contig_to_name,
        band_d0_for_ism,
    )
    for bname in ("band_80_110", "band_77_127"):
        print(f"  ISM {bname}:", flush=True)
        for cname, blk in ism_report["by_band"][bname].items():
            ov = blk["overall"]
            fdn = blk["by_zone"]["far_dn_126_204"]
            print(
                f"    {cname:<24s} (d0={blk['d0']:+6.3f}) | overall r={ov['pearson_r_vs_ap2']:.4f} "
                f"scale={ov['abs_scale_ratio_immuno_over_ap2']:.3f}x | "
                f"far_dn_126_204 r={fdn['pearson_r_vs_ap2']:.4f} scale={fdn['abs_scale_ratio_immuno_over_ap2']:.3f}x",
                flush=True,
            )

    # 5. Select recommended (band, d0) strictly from train-fitted / val-verified criteria:
    #    Primary recommendation uses `band_80_110` (canonical APARENT2 cut-band) with `fitted_min_demeaned_mse`
    #    (optimizes both within-library r and physical logit slope calibration without affine rescaling).
    rec_band_key = "band_80_110"
    rec_obj_key = "fitted_min_demeaned_mse"
    rec_d0 = float(calibration_by_band[rec_band_key]["train_fit"]["min_demeaned_mse"]["d0"])
    rec_val = calibration_by_band[rec_band_key]["val_evaluation"][rec_obj_key]
    base_val = calibration_by_band[rec_band_key]["val_evaluation"]["baseline_d0_0"]
    rec_ism_fdn = ism_report["by_band"][rec_band_key][rec_obj_key]["by_zone"]["far_dn_126_204"]
    base_ism_fdn = ism_report["by_band"][rec_band_key]["baseline_d0_0"]["by_zone"]["far_dn_126_204"]

    rec_band77_d0 = float(calibration_by_band["band_77_127"]["train_fit"]["min_demeaned_mse"]["d0"])

    payload = {
        "meta": {
            "task": "Route A Frozen-Trunk Cis Distal Anchor (d0) Calibration",
            "checkpoint": "checkpoints/causal_v2/immunoaso_unified_best_ema.pt",
            "zero_leakage_contract": (
                "Fitted strictly on mpra_random_train.h5 + mpra_random_train_cuts205.npz; "
                "evaluated strictly on mpra_random_val.h5 + mpra_random_val_cuts205.npz; "
                "ZERO contact with mpra_measured_variants_test.parquet, mpra_random_test.h5, "
                "or literature_apa_aso_benchmark.csv."
            ),
            "encode_cis_205_unchanged": True,
            "method_parity_max_abs_diff": parity_max_diff,
            "train_subset_n": train_pack["n"],
            "train_subset_all_tot_ge_50": True,
            "val_subset_n": val_pack["n"],
            "timing_s": {
                "train_cis_forward": round(t_tr_im, 2),
                "val_cis_forward": round(t_va_im, 2),
                "val_ap2_forward": round(t_va_ap2, 2),
                "total_elapsed": round(time.time() - t0, 2),
            },
        },
        "recommended_calibration": {
            "primary_band": [80, 110],
            "primary_d0": round(rec_d0, 5),
            "primary_clip_val": LOGIT_CLAMP,
            "selection_criterion": "min_demeaned_mse_unclipped_on_mpra_random_train",
            "secondary_wide_band": [77, 127],
            "secondary_wide_d0": round(rec_band77_d0, 5),
            "secondary_wide_clip_val": LOGIT_CLAMP,
            "val_summary_primary_vs_d0_0": {
                "within_lib_r_d0_0": base_val["within_library_demeaned"]["pearson_r"],
                "within_lib_r_fitted": rec_val["within_library_demeaned"]["pearson_r"],
                "within_lib_rho_d0_0": base_val["within_library_demeaned"]["spearman_rho"],
                "within_lib_rho_fitted": rec_val["within_library_demeaned"]["spearman_rho"],
                "within_lib_ols_slope_d0_0": base_val["within_library_demeaned"]["ols_slope"],
                "within_lib_ols_slope_fitted": rec_val["within_library_demeaned"]["ols_slope"],
                "within_lib_rmse_d0_0": base_val["within_library_demeaned"]["rmse"],
                "within_lib_rmse_fitted": rec_val["within_library_demeaned"]["rmse"],
                "doubledope_r_d0_0": base_val["doubledope_pure_cis"]["pearson_r"],
                "doubledope_r_fitted": rec_val["doubledope_pure_cis"]["pearson_r"],
                "doubledope_ols_slope_d0_0": base_val["doubledope_pure_cis"]["ols_slope"],
                "doubledope_ols_slope_fitted": rec_val["doubledope_pure_cis"]["ols_slope"],
                "ism_far_dn_126_204_scale_ratio_d0_0": base_ism_fdn["abs_scale_ratio_immuno_over_ap2"],
                "ism_far_dn_126_204_scale_ratio_fitted": rec_ism_fdn["abs_scale_ratio_immuno_over_ap2"],
                "ism_far_dn_126_204_r_d0_0": base_ism_fdn["pearson_r_vs_ap2"],
                "ism_far_dn_126_204_r_fitted": rec_ism_fdn["pearson_r_vs_ap2"],
            },
        },
        "train_library_summary": train_pack["lib_summary"],
        "val_library_summary": val_pack["lib_summary"],
        "calibration_by_band": calibration_by_band,
        "dev_ism_far_downstream_diagnostic": ism_report,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False)
    json.loads(text)
    out_p.write_text(text, encoding="utf-8")
    print(f"\n=== SAVED ROUTE A CIS d0 CALIBRATION -> {out_p} ({payload['meta']['timing_s']['total_elapsed']}s) ===", flush=True)


if __name__ == "__main__":
    main()
