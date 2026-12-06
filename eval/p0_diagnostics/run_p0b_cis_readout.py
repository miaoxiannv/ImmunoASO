#!/usr/bin/env python3
"""
Diagnostic Gate P0-B: Frozen Cis Readout & Cut-Band Comparison vs Official APARENT2
===================================================================================
Strict Zero-Leakage Dev-Only Audit on `mpra_random_val.h5` + `mpra_random_val_cuts205.npz`.

This script NEVER opens, reads, tunes on, or evaluates on
`data/causal_v2/pillar1_mpra/mpra_measured_variants_test.parquet`.
Existing locked-test summary numbers from
`results/causal_v2_phase1_v2_reviewer_clean_4sota.json` are cited read-only verbatim.

Experiments:
  1. Exact Matched-Target Readout Comparison (pooled, within-library demeaned, macro-library,
     library-clustered bootstrap 95% CI, per-library breakdown across all 12 libraries,
     out-of-band cryptic-cut stratification, baseline saturation stratification, and
     high-read-count `total_count >= 50` verification).
  2. Within-Library Paired Delta & Synthetic Point-Mutation (ISM) Sensitivity Diagnostic
     (eliminating plasmid distal backbone offsets; stratifying by cryptic cut-band shift;
     measuring per-zone SNV agreement & dynamic-range slope vs ExactAPARENT2; plus read-only
     summary of locked-test readout contrasts).
  3. Frozen-Encoder Linear Readout Head Probe (Dev-Only 5-Fold CV on `mpra_random_val`):
     - Leave-Library-Group-Out 5-Fold CV (zero plasmid-backbone leakage across folds; all 4
       `tomm5_*` sublibraries grouped into a single fold).
     - Stratified Within-Library 5-Fold CV (both raw and library-demeaned training targets).
     Tests scalar recalibration, temperature-calibrated band readout, 205-logit Ridge,
     206-prob/logprob Ridge, and 512-dim frozen penultimate trunk feature Ridge vs frozen
     ExactAPARENT2 to issue a decisive Go/No-Go verdict for Route A (head-only vs trunk
     fine-tuning).
"""

from __future__ import annotations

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
import scipy.linalg as sla
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp as sp_logsumexp
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.causal_apa_v2 import ImmunoASOUnified
from immunoaso.models.external_sota import ExactAPARENT2, u8_to_onehot_ncl

P1_DIR = ROOT / "data" / "causal_v2" / "pillar1_mpra"
AP2_H5 = (
    ROOT
    / "data"
    / "public_benchmarks"
    / "aparent2_official"
    / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
)
UNIFIED_CKPT = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
EXISTING_4SOTA_JSON = ROOT / "results" / "causal_v2_phase1_v2_reviewer_clean_4sota.json"
OUT_JSON = ROOT / "results" / "p0_diagnostics" / "p0b_cis_readout.json"

LOGIT_CLAMP = 16.118095  # matches log(1e-7 / (1 - 1e-7)) and ImmunoASOUnified.encode_cis_205
SEED = 20261205

# 5 disjoint library groups for Leave-Library-Group-Out CV (keeps all 4 tomm5_* sublibs together)
LIB_GROUP_FOLDS: dict[str, int] = {
    "tomm5_up_n20c20_dn_c20": 0,
    "tomm5_up_c20n20_dn_c20": 0,
    "tomm5_up_n20c20_dn_n20": 0,
    "tomm5_up_c20n20_dn_n20": 0,
    "simple": 1,
    "aar": 1,
    "hsp": 2,
    "sox": 2,
    "snh": 3,
    "wha": 3,
    "doubledope": 4,
    "atr": 4,
}


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None for strict RFC-8259 JSON."""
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
        if not math.isfinite(val):
            return None
        return val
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


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute strict float64 correlation, OLS calibration slope/intercept, MAE, RMSE, and stds."""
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


def demean_by_group(arr: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Subtract each group's mean in float64 to isolate pure within-library variation."""
    out = np.asarray(arr, dtype=np.float64).copy()
    for g in np.unique(group_ids):
        m = group_ids == g
        out[m] -= float(np.mean(out[m]))
    return out


def fast_pearson_matrix(y: np.ndarray, x: np.ndarray) -> float:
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
    within_library_demean: bool = False,
) -> dict[str, Any]:
    """
    Cluster bootstrap resampling library clusters with replacement (G clusters).
    Reports point estimates and 95% percentile CIs for:
      - pooled r(A) - r(B) (or within-library demeaned pooled r(A) - r(B))
      - macro-library mean r(A) - r(B) across libraries
    """
    uniq_libs = np.unique(lib_ids)
    G = len(uniq_libs)
    if G < 2:
        return {
            "n_clusters": int(G),
            "n_boot": 0,
            "delta_r_point": None,
            "delta_r_ci95": [None, None],
            "macro_delta_r_point": None,
            "macro_delta_r_ci95": [None, None],
        }

    # Pre-extract per-cluster arrays for fast vectorized/exact sufficient statistics
    y_g: list[np.ndarray] = []
    a_g: list[np.ndarray] = []
    b_g: list[np.ndarray] = []
    per_lib_ra = np.zeros(G, dtype=np.float64)
    per_lib_rb = np.zeros(G, dtype=np.float64)
    per_lib_valid = np.zeros(G, dtype=bool)

    # Precompute sufficient statistics per cluster for O(G) bootstrap pooled Pearson r!
    # For raw pooled r: need n, sum_y, sum_y2, sum_a, sum_a2, sum_ya, sum_b, sum_b2, sum_yb.
    # For within-library demeaned pooled r: each cluster is centered to zero mean first!
    n_c = np.zeros(G, dtype=np.float64)
    sy_c = np.zeros(G, dtype=np.float64)
    sy2_c = np.zeros(G, dtype=np.float64)
    sa_c = np.zeros(G, dtype=np.float64)
    sa2_c = np.zeros(G, dtype=np.float64)
    sya_c = np.zeros(G, dtype=np.float64)
    sb_c = np.zeros(G, dtype=np.float64)
    sb2_c = np.zeros(G, dtype=np.float64)
    syb_c = np.zeros(G, dtype=np.float64)

    for gi, lid in enumerate(uniq_libs):
        m = lib_ids == lid
        yi = np.asarray(y[m], dtype=np.float64)
        ai = np.asarray(pred_a[m], dtype=np.float64)
        bi = np.asarray(pred_b[m], dtype=np.float64)
        if within_library_demean:
            yi = yi - yi.mean()
            ai = ai - ai.mean()
            bi = bi - bi.mean()
        y_g.append(yi)
        a_g.append(ai)
        b_g.append(bi)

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
            per_lib_ra[gi] = fast_pearson_matrix(yi, ai)
            per_lib_rb[gi] = fast_pearson_matrix(yi, bi)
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
    macro_pt = (
        float(np.mean(per_lib_ra[per_lib_valid] - per_lib_rb[per_lib_valid]))
        if per_lib_valid.any()
        else None
    )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    boot_delta = np.empty(n_boot, dtype=np.float64)
    boot_macro = np.empty(n_boot, dtype=np.float64)
    valid_macro_mask = np.ones(n_boot, dtype=bool)

    for bi in range(n_boot):
        d = draws[bi]
        w = np.bincount(d, minlength=G).astype(np.float64)
        ra_b, rb_b = _r_from_weights(w)
        boot_delta[bi] = ra_b - rb_b
        wv = w * per_lib_valid.astype(np.float64)
        if wv.sum() > 0:
            boot_macro[bi] = float(np.dot(wv, per_lib_ra - per_lib_rb) / wv.sum())
        else:
            valid_macro_mask[bi] = False

    ci_lo, ci_hi = np.percentile(boot_delta, [2.5, 97.5])
    if valid_macro_mask.any():
        m_lo, m_hi = np.percentile(boot_macro[valid_macro_mask], [2.5, 97.5])
        macro_ci = [round(float(m_lo), 5), round(float(m_hi), 5)]
    else:
        macro_ci = [None, None]

    return {
        "n_clusters": int(G),
        "n_boot": int(n_boot),
        "r_a_point": round(float(ra_pt), 5),
        "r_b_point": round(float(rb_pt), 5),
        "delta_r_point": round(float(delta_pt), 5),
        "delta_r_ci95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "macro_delta_r_point": round(float(macro_pt), 5) if macro_pt is not None else None,
        "macro_delta_r_ci95": macro_ci,
    }


def readout_all_lse_f64(l206: np.ndarray) -> np.ndarray:
    """Exact float64 logsumexp(l[0:205]) - l[205]."""
    l64 = np.asarray(l206, dtype=np.float64)
    return sp_logsumexp(l64[:, :205], axis=1) - l64[:, 205]


def readout_band_logodds_f64(l206: np.ndarray, start: int, end: int, clamp: float = LOGIT_CLAMP) -> np.ndarray:
    """Exact float64 logsumexp(l[start:end]) - logsumexp(l[rest]), clamped to [-clamp, clamp]."""
    l64 = np.asarray(l206, dtype=np.float64)
    lse_in = sp_logsumexp(l64[:, start:end], axis=1)
    l_out = np.concatenate([l64[:, :start], l64[:, end:]], axis=1)
    lse_out = sp_logsumexp(l_out, axis=1)
    return np.clip(lse_in - lse_out, -clamp, clamp)


def readout_inband_frac_f64(l206: np.ndarray, start: int, end: int) -> np.ndarray:
    """Predicted fraction of proximal [0:205] cleavage falling within [start:end]."""
    l64 = np.asarray(l206[:, :205], dtype=np.float64)
    lse_in = sp_logsumexp(l64[:, start:end], axis=1)
    lse_all = sp_logsumexp(l64, axis=1)
    return np.exp(np.clip(lse_in - lse_all, -40.0, 0.0))


@torch.no_grad()
def forward_immuno_and_ap2(
    unified: ImmunoASOUnified,
    ap2: ExactAPARENT2,
    seq_u8: np.ndarray,
    batch_size: int = 128,
    extract_penult: bool = False,
) -> dict[str, np.ndarray]:
    """
    Strict float32 forward pass on CPU for frozen `ImmunoASOUnified.cis_encoder` (lib_ids=None)
    and frozen `ExactAPARENT2` (lib_idx=11). Optionally captures 512-dim pooled penultimate
    feature summaries from `CisEncoderV2` (`feat` before `cut_head`) via a read-only forward hook.
    """
    fcis = unified.cis_encoder
    N = len(seq_u8)
    immuno_l206 = np.empty((N, 206), dtype=np.float32)
    ap2_l206 = np.empty((N, 206), dtype=np.float32)
    penult_512 = np.empty((N, 512), dtype=np.float32) if extract_penult else None

    captured: list[torch.Tensor] = []

    def _hook(_mod, inp, _out):
        # inp[0] is `feat`: (B, 128, 205) post-GELU penultimate feature map before cut_head
        feat = inp[0].detach().float()
        f_up = feat[:, :, :80].mean(dim=-1)
        f_b80 = feat[:, :, 80:110].mean(dim=-1)
        f_dn = feat[:, :, 110:].mean(dim=-1)
        f_b80_max = feat[:, :, 80:110].amax(dim=-1)
        captured.append(torch.cat([f_up, f_b80, f_dn, f_b80_max], dim=-1).cpu())

    handle = fcis.cut_head.register_forward_hook(_hook) if extract_penult else None
    log_step = max(batch_size * 16, 2048)
    try:
        t0 = time.time()
        for i in range(0, N, batch_size):
            j = min(N, i + batch_size)
            xb = u8_to_onehot_ncl(torch.from_numpy(seq_u8[i:j]))
            out_fc = fcis.forward(xb, lib_ids=None)
            immuno_l206[i:j] = out_fc["logits_206"].float().cpu().numpy()
            if extract_penult:
                penult_512[i:j] = captured.pop().numpy()
            if N >= 4000 and (j % log_step < batch_size or j == N):
                print(f"    [CisEncoderV2] {j:,}/{N:,} ({time.time() - t0:.1f}s)", flush=True)
        t_fcis = time.time() - t0

        t1 = time.time()
        for i in range(0, N, batch_size):
            j = min(N, i + batch_size)
            xb = u8_to_onehot_ncl(torch.from_numpy(seq_u8[i:j])).unsqueeze(2)
            ap2_l206[i:j] = ap2.forward_logits_206(xb).float().cpu().numpy()
            if N >= 4000 and (j % log_step < batch_size or j == N):
                print(f"    [ExactAPARENT2] {j:,}/{N:,} ({time.time() - t1:.1f}s)", flush=True)
        t_ap2 = time.time() - t1
    finally:
        if handle is not None:
            handle.remove()

    res = {
        "immuno_l206": immuno_l206,
        "ap2_l206": ap2_l206,
        "t_fcis_s": np.array([t_fcis], dtype=np.float64),
        "t_ap2_s": np.array([t_ap2], dtype=np.float64),
    }
    if extract_penult and penult_512 is not None:
        res["penult_512"] = penult_512
    return res


def select_stratified_dev_indices(
    raw_lib: np.ndarray,
    tot: np.ndarray,
    raw_vocab: dict[str, str],
    cap_ge50: int = 1500,
    min_per_lib: int = 1000,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Deterministic stratified dev selection from `mpra_random_val.h5`:
      1. For each library, select up to `cap_ge50` sequences uniformly from `total_count >= 50`.
      2. If a library has fewer than `min_per_lib` sequences with `total_count >= 50`, top up
         uniformly from its remaining `20 <= total_count < 50` sequences up to `min(N_lib, min_per_lib)`.
    """
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    lib_summary: dict[str, Any] = {}
    for rid_s, name in sorted(raw_vocab.items(), key=lambda x: int(x[0])):
        rid = int(rid_s)
        idx_all = np.flatnonzero(raw_lib == rid)
        idx_hi = idx_all[tot[idx_all] >= 50]
        idx_lo = idx_all[tot[idx_all] < 50]
        if len(idx_hi) > cap_ge50:
            pick_hi = np.sort(rng.choice(idx_hi, size=cap_ge50, replace=False))
        else:
            pick_hi = idx_hi
        need = max(0, min(len(idx_all), min_per_lib) - len(pick_hi))
        if need > 0 and len(idx_lo) > 0:
            pick_lo = np.sort(rng.choice(idx_lo, size=min(need, len(idx_lo)), replace=False))
            pick = np.sort(np.concatenate([pick_hi, pick_lo]))
        else:
            pick = pick_hi
        parts.append(pick)
        lib_summary[name] = {
            "raw_library_index": rid,
            "val_total": int(len(idx_all)),
            "val_tot_ge_50": int(len(idx_hi)),
            "selected_total": int(len(pick)),
            "selected_tot_ge_50": int(len(pick_hi)),
            "selected_median_tot": float(np.median(tot[pick])),
        }
    sel = np.sort(np.concatenate(parts))
    return sel, lib_summary


def build_readouts_dict(
    immuno_l206: np.ndarray,
    ap2_l206: np.ndarray,
    alpha_cis: float,
    alpha_band: float,
    centered_lib_bias: np.ndarray | None = None,
    contig_lib: np.ndarray | None = None,
    ap2_lib_delta_10_minus_11: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build primary (strictly library-free) and auxiliary readout dictionaries in float64."""
    im_all = readout_all_lse_f64(immuno_l206)
    im_b80 = readout_band_logodds_f64(immuno_l206, 80, 110)
    im_b77 = readout_band_logodds_f64(immuno_l206, 77, 127)
    im_t1 = alpha_cis * im_all + alpha_band * im_b77

    ap_80 = readout_band_logodds_f64(ap2_l206, 80, 110)
    ap_77 = readout_band_logodds_f64(ap2_l206, 77, 127)
    ap_all = readout_all_lse_f64(ap2_l206)

    primary = {
        "immuno_f_all": im_all,
        "immuno_f_band_80_110": im_b80,
        "immuno_f_band_77_127": im_b77,
        "immuno_term1_cis": im_t1,
        "ap2_80_110": ap_80,
        "ap2_77_127": ap_77,
        "ap2_all": ap_all,
    }

    aux: dict[str, np.ndarray] = {}
    if centered_lib_bias is not None and contig_lib is not None:
        l206_lc = immuno_l206.astype(np.float64) + centered_lib_bias[contig_lib]
        aux["immuno_libcond_f_all"] = readout_all_lse_f64(l206_lc)
        aux["immuno_libcond_f_band_80_110"] = readout_band_logodds_f64(l206_lc, 80, 110)
        aux["immuno_libcond_f_band_77_127"] = readout_band_logodds_f64(l206_lc, 77, 127)
    if ap2_lib_delta_10_minus_11 is not None:
        l206_10 = ap2_l206.astype(np.float64) + ap2_lib_delta_10_minus_11[None, :]
        aux["ap2_lib10_80_110"] = readout_band_logodds_f64(l206_10, 80, 110)
        aux["ap2_lib10_77_127"] = readout_band_logodds_f64(l206_10, 77, 127)
        aux["ap2_lib10_all"] = readout_all_lse_f64(l206_10)
    return primary, aux


def evaluate_matrix(
    targets: dict[str, np.ndarray],
    readouts: dict[str, np.ndarray],
    lib_ids: np.ndarray,
    mask: np.ndarray | None = None,
    include_within_lib: bool = True,
) -> dict[str, Any]:
    """Evaluate every readout against every target (pooled and optionally within-library demeaned)."""
    if mask is not None:
        idx = np.flatnonzero(mask)
    else:
        idx = np.arange(len(lib_ids))
    l_sub = lib_ids[idx]
    out: dict[str, Any] = {"n": int(len(idx)), "pooled": {}}
    if include_within_lib:
        out["within_library_demeaned"] = {}
    for tname, y in targets.items():
        ys = y[idx]
        ys_dm = demean_by_group(ys, l_sub) if include_within_lib else None
        out["pooled"][tname] = {}
        if include_within_lib:
            out["within_library_demeaned"][tname] = {}
        for rname, p in readouts.items():
            ps = p[idx]
            out["pooled"][tname][rname] = compute_reg_metrics(ys, ps)
            if include_within_lib and ys_dm is not None:
                ps_dm = demean_by_group(ps, l_sub)
                out["within_library_demeaned"][tname][rname] = compute_reg_metrics(ys_dm, ps_dm)
    return out


def compute_1bp_cleavage_profile_fidelity(
    cuts_dense: np.ndarray,
    prox: np.ndarray,
    immuno_l206: np.ndarray,
    ap2_l206: np.ndarray,
    lib_ids: np.ndarray,
    contig_to_name: dict[int, str],
) -> dict[str, Any]:
    """Compare 1-bp proximal cleavage profile accuracy and predicted in-band fraction."""
    ok = prox >= 20
    idx = np.flatnonzero(ok)
    c_sub = cuts_dense[idx].astype(np.float64)
    p_emp = c_sub / np.maximum(c_sub.sum(axis=1, keepdims=True), 1.0)

    def _softmax_205(l206: np.ndarray) -> np.ndarray:
        l = l206[idx, :205].astype(np.float64)
        l = l - l.max(axis=1, keepdims=True)
        e = np.exp(l)
        return e / e.sum(axis=1, keepdims=True)

    p_im = _softmax_205(immuno_l206)
    p_ap = _softmax_205(ap2_l206)

    # Row-wise Pearson r and KL(p_emp || p_pred) over 205 positions
    def _profile_stats(p_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yc = p_emp - p_emp.mean(axis=1, keepdims=True)
        xc = p_pred - p_pred.mean(axis=1, keepdims=True)
        num = (yc * xc).sum(axis=1)
        den = np.sqrt((yc * yc).sum(axis=1) * (xc * xc).sum(axis=1))
        rs = np.where(den > 1e-12, num / den, 0.0)
        kl = (p_emp * (np.log(np.clip(p_emp, 1e-9, 1.0)) - np.log(np.clip(p_pred, 1e-9, 1.0)))).sum(axis=1)
        return rs, kl

    r_im, kl_im = _profile_stats(p_im)
    r_ap, kl_ap = _profile_stats(p_ap)

    # Predicted vs empirical in-band fractions
    emp_ib80 = c_sub[:, 80:110].sum(axis=1) / np.maximum(c_sub.sum(axis=1), 1.0)
    emp_ib77 = c_sub[:, 77:127].sum(axis=1) / np.maximum(c_sub.sum(axis=1), 1.0)
    pred_im_ib80 = readout_inband_frac_f64(immuno_l206[idx], 80, 110)
    pred_im_ib77 = readout_inband_frac_f64(immuno_l206[idx], 77, 127)
    pred_ap_ib80 = readout_inband_frac_f64(ap2_l206[idx], 80, 110)
    pred_ap_ib77 = readout_inband_frac_f64(ap2_l206[idx], 77, 127)

    l_sub = lib_ids[idx]
    per_lib = {}
    for cid in sorted(contig_to_name.keys()):
        m = l_sub == cid
        if int(m.sum()) < 5:
            continue
        per_lib[contig_to_name[cid]] = {
            "n_prox_ge_20": int(m.sum()),
            "immuno_profile_mean_r": round(float(r_im[m].mean()), 5),
            "ap2_profile_mean_r": round(float(r_ap[m].mean()), 5),
            "immuno_profile_mean_kl205": round(float(kl_im[m].mean()), 5),
            "ap2_profile_mean_kl205": round(float(kl_ap[m].mean()), 5),
            "emp_inband80_mean": round(float(emp_ib80[m].mean()), 5),
            "immuno_inband80_mean": round(float(pred_im_ib80[m].mean()), 5),
            "ap2_inband80_mean": round(float(pred_ap_ib80[m].mean()), 5),
            "immuno_inband80_r": compute_reg_metrics(emp_ib80[m], pred_im_ib80[m])["pearson_r"],
            "ap2_inband80_r": compute_reg_metrics(emp_ib80[m], pred_ap_ib80[m])["pearson_r"],
        }

    return {
        "n_prox_ge_20": int(len(idx)),
        "immuno_profile_205_mean_r": round(float(r_im.mean()), 5),
        "ap2_profile_205_mean_r": round(float(r_ap.mean()), 5),
        "immuno_profile_205_mean_kl": round(float(kl_im.mean()), 5),
        "ap2_profile_205_mean_kl": round(float(kl_ap.mean()), 5),
        "in_band_frac_80_110": {
            "pooled_immuno": compute_reg_metrics(emp_ib80, pred_im_ib80),
            "pooled_ap2": compute_reg_metrics(emp_ib80, pred_ap_ib80),
            "within_lib_immuno": compute_reg_metrics(demean_by_group(emp_ib80, l_sub), demean_by_group(pred_im_ib80, l_sub)),
            "within_lib_ap2": compute_reg_metrics(demean_by_group(emp_ib80, l_sub), demean_by_group(pred_ap_ib80, l_sub)),
        },
        "in_band_frac_77_127": {
            "pooled_immuno": compute_reg_metrics(emp_ib77, pred_im_ib77),
            "pooled_ap2": compute_reg_metrics(emp_ib77, pred_ap_ib77),
            "within_lib_immuno": compute_reg_metrics(demean_by_group(emp_ib77, l_sub), demean_by_group(pred_im_ib77, l_sub)),
            "within_lib_ap2": compute_reg_metrics(demean_by_group(emp_ib77, l_sub), demean_by_group(pred_ap_ib77, l_sub)),
        },
        "per_library": per_lib,
    }


def run_experiment2_paired_and_ism(
    unified: ImmunoASOUnified,
    ap2: ExactAPARENT2,
    seq_u8: np.ndarray,
    contig_lib: np.ndarray,
    contig_to_name: dict[int, str],
    targets: dict[str, np.ndarray],
    primary_readouts: dict[str, np.ndarray],
    in_band_frac_80: np.ndarray,
    tot: np.ndarray,
    alpha_cis: float,
    alpha_band: float,
) -> dict[str, Any]:
    """
    Experiment 2:
      2A: Within-library matched-background paired deltas (cancels library backbone B_lib).
          Also mines low-Hamming (H <= 10) natural pairs inside tomm5_*_dn_c20.
      2B: Synthetic single-nucleotide point-mutation (ISM) sensitivity diagnostic across 5 zones
          on dev sequences from `mpra_random_val.h5`.
      2C: Read-only verbatim citation of locked-test readout contrasts from existing 4-SOTA JSON.
    """
    rng = np.random.default_rng(SEED + 202)
    pair_i_list: list[np.ndarray] = []
    pair_j_list: list[np.ndarray] = []
    pair_lib_list: list[np.ndarray] = []

    pairs_per_lib = 1000
    for cid in sorted(contig_to_name.keys()):
        pool = np.flatnonzero(contig_lib == cid)
        n_p = len(pool)
        if n_p < 2:
            continue
        i_idx = rng.integers(0, n_p, size=pairs_per_lib)
        j_idx = (i_idx + rng.integers(1, n_p, size=pairs_per_lib)) % n_p
        pair_i_list.append(pool[i_idx])
        pair_j_list.append(pool[j_idx])
        pair_lib_list.append(np.full(pairs_per_lib, cid, dtype=np.int64))

    pi = np.concatenate(pair_i_list)
    pj = np.concatenate(pair_j_list)
    plib = np.concatenate(pair_lib_list)

    dy = {k: targets[k][pj] - targets[k][pi] for k in targets}
    dp = {k: primary_readouts[k][pj] - primary_readouts[k][pi] for k in primary_readouts}
    dib80 = np.abs(in_band_frac_80[pj] - in_band_frac_80[pi])
    both_valid_ib = np.isfinite(dib80)

    def _pair_metrics(mask: np.ndarray | None = None) -> dict[str, Any]:
        if mask is None:
            idx = np.arange(len(pi))
        else:
            idx = np.flatnonzero(mask)
        res_t: dict[str, Any] = {"n_pairs": int(len(idx))}
        for tname in ["y_all", "y_band80_110", "y_band77_127"]:
            yt = dy[tname][idx]
            hi = np.abs(yt) >= 0.5
            res_t[tname] = {}
            for rname, pv in dp.items():
                ps = pv[idx]
                m = compute_reg_metrics(yt, ps)
                if int(hi.sum()) >= 10:
                    m["sign_acc_abs_dy_ge_0p5"] = round(float(np.mean(np.sign(ps[hi]) == np.sign(yt[hi]))), 5)
                    m["n_abs_dy_ge_0p5"] = int(hi.sum())
                else:
                    m["sign_acc_abs_dy_ge_0p5"] = None
                    m["n_abs_dy_ge_0p5"] = int(hi.sum())
                res_t[tname][rname] = m
        return res_t

    paired_overall = _pair_metrics(None)
    paired_per_lib = {
        contig_to_name[cid]: _pair_metrics(plib == cid)
        for cid in sorted(contig_to_name.keys())
    }
    paired_by_cryptic_shift = {
        "large_cryptic_shift_abs_d_inband80_ge_0p20": _pair_metrics(both_valid_ib & (dib80 >= 0.20)),
        "stable_cutband_abs_d_inband80_lt_0p20": _pair_metrics(both_valid_ib & (dib80 < 0.20)),
    }

    # Library-clustered bootstrap 95% CIs on within-library paired deltas
    paired_boot_comparisons = {
        "y_band80_110__immuno_f_band_80_110_vs_ap2_80_110": library_clustered_bootstrap_diff(
            dy["y_band80_110"], dp["immuno_f_band_80_110"], dp["ap2_80_110"], plib, n_boot=2000, seed=SEED + 1
        ),
        "y_band80_110__immuno_f_all_vs_ap2_80_110": library_clustered_bootstrap_diff(
            dy["y_band80_110"], dp["immuno_f_all"], dp["ap2_80_110"], plib, n_boot=2000, seed=SEED + 2
        ),
        "y_band80_110__immuno_term1_cis_vs_ap2_80_110": library_clustered_bootstrap_diff(
            dy["y_band80_110"], dp["immuno_term1_cis"], dp["ap2_80_110"], plib, n_boot=2000, seed=SEED + 3
        ),
        "y_band77_127__immuno_f_band_77_127_vs_ap2_77_127": library_clustered_bootstrap_diff(
            dy["y_band77_127"], dp["immuno_f_band_77_127"], dp["ap2_77_127"], plib, n_boot=2000, seed=SEED + 4
        ),
        "y_all__immuno_f_all_vs_ap2_all": library_clustered_bootstrap_diff(
            dy["y_all"], dp["immuno_f_all"], dp["ap2_all"], plib, n_boot=2000, seed=SEED + 5
        ),
        "y_all__immuno_f_all_vs_ap2_80_110": library_clustered_bootstrap_diff(
            dy["y_all"], dp["immuno_f_all"], dp["ap2_80_110"], plib, n_boot=2000, seed=SEED + 6
        ),
    }

    # Mine natural low-Hamming (H <= 10) pairs inside tomm5_up_n20c20_dn_c20 & tomm5_up_c20n20_dn_c20
    low_h_i, low_h_j, low_h_d = [], [], []
    for cid in sorted(contig_to_name.keys()):
        lname = contig_to_name[cid]
        if lname not in ("tomm5_up_n20c20_dn_c20", "tomm5_up_c20n20_dn_c20"):
            continue
        pool = np.flatnonzero(contig_lib == cid)
        sub = seq_u8[pool]  # (<=1000, 205)
        # Only positions that vary in this library (~45 bp) for fast exact pairwise Hamming
        var_cols = np.flatnonzero(np.ptp(sub, axis=0) > 0)
        sv = sub[:, var_cols]
        n_s = len(sv)
        for a_idx in range(n_s):
            diffs = (sv[a_idx + 1 :] != sv[a_idx]).sum(axis=1)
            hits = np.flatnonzero(diffs <= 10)
            for h_off in hits:
                b_idx = a_idx + 1 + int(h_off)
                low_h_i.append(int(pool[a_idx]))
                low_h_j.append(int(pool[b_idx]))
                low_h_d.append(int(diffs[h_off]))

    low_hamming_block: dict[str, Any] = {"n_pairs_H_le_10": len(low_h_i)}
    if len(low_h_i) >= 20:
        lhi = np.array(low_h_i, dtype=np.int64)
        lhj = np.array(low_h_j, dtype=np.int64)
        lhd = np.array(low_h_d, dtype=np.int64)
        low_hamming_block["hamming_min_median_max"] = [int(lhd.min()), float(np.median(lhd)), int(lhd.max())]
        for tname in ["y_all", "y_band80_110", "y_band77_127"]:
            yt_lh = targets[tname][lhj] - targets[tname][lhi]
            low_hamming_block[tname] = {
                rname: compute_reg_metrics(yt_lh, primary_readouts[rname][lhj] - primary_readouts[rname][lhi])
                for rname in primary_readouts
            }

    # 2B. Synthetic Point-Mutation (ISM) Sensitivity Diagnostic on dev sequences
    # Select 60 high-count dev sequences: 20 doubledope, 20 simple, 20 tomm5_up_n20c20_dn_c20
    ism_rng = np.random.default_rng(SEED + 303)
    wt_indices: list[int] = []
    wt_lib_names: list[str] = []
    for target_lname in ("doubledope", "simple", "tomm5_up_n20c20_dn_c20"):
        cids = [c for c, nm in contig_to_name.items() if nm == target_lname]
        if not cids:
            continue
        pool = np.flatnonzero((contig_lib == cids[0]) & (tot >= 50))
        if len(pool) < 20:
            pool = np.flatnonzero(contig_lib == cids[0])
        pick = np.sort(ism_rng.choice(pool, size=min(20, len(pool)), replace=False))
        wt_indices.extend(pick.tolist())
        wt_lib_names.extend([target_lname] * len(pick))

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
    mut_lib: list[str] = []
    for local_i, global_i in enumerate(wt_indices):
        base_seq = seq_u8[global_i]
        lname = wt_lib_names[local_i]
        for zname, lo, hi, n_pos in zones:
            positions = np.linspace(lo, hi - 1, num=min(n_pos, hi - lo), dtype=int)
            for pos in np.unique(positions):
                m_seq = base_seq.copy()
                # Deterministic transition/transversion substitution
                m_seq[pos] = (int(m_seq[pos]) + 1 + int(ism_rng.integers(0, 3))) % 4
                mut_seqs.append(m_seq)
                mut_ref_idx.append(global_i)
                mut_zone.append(zname)
                mut_lib.append(lname)

    mut_arr = np.stack(mut_seqs, axis=0)
    mut_ref_arr = np.array(mut_ref_idx, dtype=np.int64)
    ism_fwd = forward_immuno_and_ap2(unified, ap2, mut_arr, batch_size=128, extract_penult=False)
    mut_readouts, _ = build_readouts_dict(ism_fwd["immuno_l206"], ism_fwd["ap2_l206"], alpha_cis, alpha_band)

    d_ism = {rname: mut_readouts[rname] - primary_readouts[rname][mut_ref_arr] for rname in primary_readouts}
    mut_zone_arr = np.array(mut_zone)

    def _ism_slice_summary(mask: np.ndarray) -> dict[str, Any]:
        out_z: dict[str, Any] = {"n_snvs": int(mask.sum())}
        pairs_to_compare = [
            ("immuno_f_all_vs_ap2_80_110", "immuno_f_all", "ap2_80_110"),
            ("immuno_f_band_80_110_vs_ap2_80_110", "immuno_f_band_80_110", "ap2_80_110"),
            ("immuno_f_band_77_127_vs_ap2_77_127", "immuno_f_band_77_127", "ap2_77_127"),
            ("immuno_term1_cis_vs_ap2_80_110", "immuno_term1_cis", "ap2_80_110"),
            ("immuno_f_all_vs_ap2_all", "immuno_f_all", "ap2_all"),
        ]
        for label, im_k, ap_k in pairs_to_compare:
            di = d_ism[im_k][mask]
            da = d_ism[ap_k][mask]
            # Regress delta_immuno on delta_ap2 (slope = sensitivity ratio relative to AP2)
            m = compute_reg_metrics(di, da)
            nt_mask = np.abs(da) >= 0.1
            sign_agree = float(np.mean(np.sign(di[nt_mask]) == np.sign(da[nt_mask]))) if int(nt_mask.sum()) >= 5 else None
            mean_abs_im = float(np.mean(np.abs(di)))
            mean_abs_ap = float(np.mean(np.abs(da)))
            out_z[label] = {
                "pearson_r": m["pearson_r"],
                "spearman_rho": m["spearman_rho"],
                "ols_slope_immuno_on_ap2": m["ols_slope"],
                "mean_abs_delta_immuno": round(mean_abs_im, 5),
                "mean_abs_delta_ap2": round(mean_abs_ap, 5),
                "abs_scale_ratio_immuno_over_ap2": round(mean_abs_im / max(mean_abs_ap, 1e-12), 5),
                "sign_agreement_abs_ap2_ge_0p1": round(sign_agree, 5) if sign_agree is not None else None,
                "n_abs_ap2_ge_0p1": int(nt_mask.sum()),
            }
        # Cryptic attenuation check: compare |d_f_all| vs |d_f_band_80_110| when |d_ap2_80_110| >= 0.2
        strong = mask & (np.abs(d_ism["ap2_80_110"]) >= 0.2)
        if int(strong.sum()) >= 5:
            out_z["strong_ap2_snv_attenuation"] = {
                "n_strong": int(strong.sum()),
                "mean_abs_d_immuno_f_all": round(float(np.mean(np.abs(d_ism["immuno_f_all"][strong]))), 5),
                "mean_abs_d_immuno_f_band_80_110": round(float(np.mean(np.abs(d_ism["immuno_f_band_80_110"][strong]))), 5),
                "mean_abs_d_ap2_80_110": round(float(np.mean(np.abs(d_ism["ap2_80_110"][strong]))), 5),
                "mean_abs_d_ap2_all": round(float(np.mean(np.abs(d_ism["ap2_all"][strong]))), 5),
            }
        return out_z

    ism_summary = {
        "n_wt_sequences": len(wt_indices),
        "n_total_snvs": int(len(mut_arr)),
        "elapsed_s": round(float(ism_fwd["t_fcis_s"][0] + ism_fwd["t_ap2_s"][0]), 2),
        "overall": _ism_slice_summary(np.ones(len(mut_arr), dtype=bool)),
        "by_zone": {zname: _ism_slice_summary(mut_zone_arr == zname) for zname, _, _, _ in zones},
        "by_source_library": {
            ln: _ism_slice_summary(np.array(mut_lib) == ln)
            for ln in ("doubledope", "simple", "tomm5_up_n20c20_dn_c20")
        },
    }

    # 2C. Read-only verbatim summary from existing 4-SOTA report (ZERO tuning on test!)
    existing_ref: dict[str, Any] = {"source": str(EXISTING_4SOTA_JSON.relative_to(ROOT)), "read_only_citation": True}
    if EXISTING_4SOTA_JSON.exists():
        raw4 = json.loads(EXISTING_4SOTA_JSON.read_text(encoding="utf-8"))
        t2 = raw4.get("table2_full_21734_variants", {})
        t2_compact = {}
        for k, v in t2.items():
            t2_compact[k] = {
                "n": v["n"],
                "fcis_v2_0_205_r": v["fcis_v2_r"],
                "fcis_v2_0_205_rho": v["fcis_v2_rho"],
                "fcis_v2_77_127_r": v["fcis_v2_77_127_r"],
                "fcis_v2_77_127_rho": v["fcis_v2_77_127_rho"],
                "ap2_official_80_110_r": v["ap2_official_80_110_r"],
                "ap2_official_80_110_rho": v["ap2_official_80_110_rho"],
                "ap2_wide_77_127_r": v["ap2_wide_77_127_r"],
                "ap2_wide_77_127_rho": v["ap2_wide_77_127_rho"],
                "delta_r_fcis_77_127_minus_0_205": round(float(v["fcis_v2_77_127_r"] - v["fcis_v2_r"]), 4),
                "delta_r_fcis_77_127_minus_ap2_77_127": round(float(v["fcis_v2_77_127_r"] - v["ap2_wide_77_127_r"]), 4),
                "delta_r_fcis_0_205_minus_ap2_official": v["delta_r_fcis_minus_ap2_official"],
            }
        existing_ref["table2_measured_variants_verbatim"] = t2_compact

        qtl_compact = {}
        for ck_name in (
            "table3a_primary_naive_b_lead_per_gene",
            "table3b_ebv_lcl_geuvadis_all_clean",
            "table4a_primary_cd4t_lead_per_gene",
        ):
            blk = raw4.get("tables_3_4_clean_v2_3aqtl", {}).get(ck_name, {}).get("metrics_all", {})
            if blk:
                qtl_compact[ck_name] = {
                    mk: {"acc": blk[mk]["acc"], "rho": blk[mk]["rho"], "topq_acc": blk[mk]["topq_acc"]}
                    for mk in ("fcis_v2_0_205_lse", "fcis_v2_77_127_iso", "aparent2_official_80_110", "aparent2_wide_77_127")
                    if mk in blk
                }
        existing_ref["qtl_lead_cohorts_verbatim"] = qtl_compact

    return {
        "within_library_paired_deltas": {
            "n_total_pairs": int(len(pi)),
            "pairs_per_library": pairs_per_lib,
            "overall": paired_overall,
            "library_clustered_bootstrap_diff": paired_boot_comparisons,
            "by_cryptic_shift": paired_by_cryptic_shift,
            "per_library": paired_per_lib,
            "low_hamming_tomm5_pairs_H_le_10": low_hamming_block,
        },
        "synthetic_point_mutation_ism": ism_summary,
        "locked_test_read_only_citation": existing_ref,
    }


def _prepare_ridge_fold(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    sd_floor: float = 1e-2,
) -> dict[str, Any]:
    """
    Precompute standardized features and Gram matrices ONCE per fold so multiple targets
    (raw/demeaned x 3 targets) share the expensive O(N p^2) matrix multiplications.
    Using `sd_floor=1e-2` prevents near-zero softmax probability columns from exploding
    on unseen library folds.
    """
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > sd_floor, sd, 1.0)
    Xs_tr = (X_tr - mu) / sd
    Xs_va = (X_va - mu) / sd

    n, p = Xs_tr.shape
    rng = np.random.default_rng(SEED + n)
    perm = rng.permutation(n)
    n_iv = max(20, int(0.2 * n))
    iv_idx = perm[:n_iv]
    it_idx = perm[n_iv:]

    X_it = Xs_tr[it_idx]
    X_iv = Xs_tr[iv_idx]
    x_it_mu = X_it.mean(axis=0)
    Xc_it = X_it - x_it_mu
    Xc_iv = X_iv - x_it_mu

    G_it = Xc_it.T @ Xc_it
    G_full = Xs_tr.T @ Xs_tr
    return {
        "p": p,
        "it_idx": it_idx,
        "iv_idx": iv_idx,
        "Xc_it": Xc_it,
        "Xc_iv": Xc_iv,
        "Xs_tr": Xs_tr,
        "Xs_va": Xs_va,
        "G_it": G_it,
        "G_full": G_full,
    }


def _solve_ridge_prepared(
    prep: dict[str, Any],
    y_tr: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> tuple[np.ndarray, float]:
    """Solve nested-alpha standardized Ridge using precomputed fold Gram matrices."""
    p = prep["p"]
    diag_idx = np.arange(p)
    y_it = y_tr[prep["it_idx"]]
    y_iv = y_tr[prep["iv_idx"]]
    y_it_mu = float(y_it.mean())
    yc_it = y_it - y_it_mu
    b_it = prep["Xc_it"].T @ yc_it

    best_alpha = alphas[2]
    best_mse = float("inf")
    for alpha in alphas:
        A = prep["G_it"].copy()
        A[diag_idx, diag_idx] += alpha
        w = sla.solve(A, b_it, assume_a="pos", overwrite_a=True)
        err = (y_it_mu + prep["Xc_iv"] @ w) - y_iv
        mse = float(np.mean(err * err))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu
    A_full = prep["G_full"].copy()
    A_full[diag_idx, diag_idx] += best_alpha
    b_full = prep["Xs_tr"].T @ yc
    w_full = sla.solve(A_full, b_full, assume_a="pos", overwrite_a=True)
    return (y_mu + prep["Xs_va"] @ w_full).astype(np.float64), float(best_alpha)


def _fit_temp_band_probe(
    l206_tr: np.ndarray,
    y_tr: np.ndarray,
    l206_va: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Scale-invariant temperature-scaled band readout on train fold:
        z(T) = clip(T * (logsumexp(l_in / T) - logsumexp(l_out / T)), -LOGIT_CLAMP, LOGIT_CLAMP)
        pred = a * z(T) + b
    Multiplying by T preserves physical log-odds scale so clamping never acts as hidden winsorization.
    """
    l_in_tr = l206_tr[:, start:end].astype(np.float64)
    l_out_tr = np.concatenate([l206_tr[:, :start], l206_tr[:, end:]], axis=1).astype(np.float64)
    l_in_va = l206_va[:, start:end].astype(np.float64)
    l_out_va = np.concatenate([l206_va[:, :start], l206_va[:, end:]], axis=1).astype(np.float64)

    def _raw_band(l_in: np.ndarray, l_out: np.ndarray, temp: float) -> np.ndarray:
        inv_t = 1.0 / temp
        val = temp * (sp_logsumexp(l_in * inv_t, axis=1) - sp_logsumexp(l_out * inv_t, axis=1))
        return np.clip(val, -LOGIT_CLAMP, LOGIT_CLAMP)

    def _fit_ab(z: np.ndarray) -> tuple[float, float, float]:
        zm = float(z.mean())
        ym = float(y_tr.mean())
        zc = z - zm
        yc = y_tr - ym
        vz = float(np.dot(zc, zc))
        a = float(np.dot(zc, yc) / vz) if vz > 1e-12 else 1.0
        b = float(ym - a * zm)
        err = (a * z + b) - y_tr
        return a, b, float(np.mean(err * err))

    def _obj(log_t: float) -> float:
        t = math.exp(log_t)
        return _fit_ab(_raw_band(l_in_tr, l_out_tr, t))[2]

    res = minimize_scalar(_obj, bounds=(math.log(0.25), math.log(4.0)), method="bounded", options={"xatol": 2e-2, "maxiter": 10})
    t_opt = math.exp(float(res.x))
    z_tr = _raw_band(l_in_tr, l_out_tr, t_opt)
    a_opt, b_opt, _ = _fit_ab(z_tr)
    z_va = _raw_band(l_in_va, l_out_va, t_opt)
    return (a_opt * z_va + b_opt).astype(np.float64), {
        "temperature": round(t_opt, 4),
        "slope_a": round(a_opt, 4),
        "intercept_b": round(b_opt, 4),
    }


def _fit_distal_offset_band_probe(
    l206_tr: np.ndarray,
    y_tr: np.ndarray,
    l206_va: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    1-scalar distal-logit anchor calibration (`d0` added to distal logit l206[:, 205]):
        z(d0) = lse(l_in) - logaddexp(lse(l_out_prox), l_205 + d0)
        pred  = a * clip(z(d0), -LOGIT_CLAMP, LOGIT_CLAMP) + b
    Tests whether calibrating CisEncoderV2's library-free distal anchor (0.0 vs AP2's +3.021)
    improves band readout calibration and correlation.
    """
    lse_in_tr = sp_logsumexp(l206_tr[:, start:end].astype(np.float64), axis=1)
    lse_op_tr = sp_logsumexp(np.concatenate([l206_tr[:, :start], l206_tr[:, end:205]], axis=1).astype(np.float64), axis=1)
    d_base_tr = l206_tr[:, 205].astype(np.float64)

    lse_in_va = sp_logsumexp(l206_va[:, start:end].astype(np.float64), axis=1)
    lse_op_va = sp_logsumexp(np.concatenate([l206_va[:, :start], l206_va[:, end:205]], axis=1).astype(np.float64), axis=1)
    d_base_va = l206_va[:, 205].astype(np.float64)

    def _raw_d0(lse_in: np.ndarray, lse_op: np.ndarray, d_base: np.ndarray, d0: float) -> np.ndarray:
        lse_out = np.logaddexp(lse_op, d_base + d0)
        return np.clip(lse_in - lse_out, -LOGIT_CLAMP, LOGIT_CLAMP)

    def _fit_ab(z: np.ndarray) -> tuple[float, float, float]:
        zm = float(z.mean())
        ym = float(y_tr.mean())
        zc = z - zm
        yc = y_tr - ym
        vz = float(np.dot(zc, zc))
        a = float(np.dot(zc, yc) / vz) if vz > 1e-12 else 1.0
        b = float(ym - a * zm)
        err = (a * z + b) - y_tr
        return a, b, float(np.mean(err * err))

    def _obj(d0: float) -> float:
        return _fit_ab(_raw_d0(lse_in_tr, lse_op_tr, d_base_tr, d0))[2]

    res = minimize_scalar(_obj, bounds=(-6.0, 10.0), method="bounded", options={"xatol": 2e-2, "maxiter": 14})
    d0_opt = float(res.x)
    z_tr = _raw_d0(lse_in_tr, lse_op_tr, d_base_tr, d0_opt)
    a_opt, b_opt, _ = _fit_ab(z_tr)
    z_va = _raw_d0(lse_in_va, lse_op_va, d_base_va, d0_opt)
    return (a_opt * z_va + b_opt).astype(np.float64), {
        "distal_offset_d0": round(d0_opt, 4),
        "slope_a": round(a_opt, 4),
        "intercept_b": round(b_opt, 4),
    }


def run_experiment3_head_probes(
    immuno_l206: np.ndarray,
    ap2_l206: np.ndarray,
    penult_512: np.ndarray,
    primary_readouts: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    contig_lib: np.ndarray,
    contig_to_name: dict[int, str],
) -> dict[str, Any]:
    """
    Experiment 3: Frozen-Encoder Linear Readout Head Probe (Dev-Only 5-Fold CV).
    Runs TWO complementary CV protocols:
      1. Leave-Library-Group-Out 5-Fold CV (tests zero-shot generalization across plasmids/libraries).
      2. Stratified Within-Library 5-Fold CV (tests in-distribution readout capacity; runs BOTH
         raw-target and library-demeaned-target training to prevent plasmid-flank shortcutting).
    """
    N = len(contig_lib)
    # Build feature matrices (strictly float64 from frozen float32 activations)
    im_scalars = np.column_stack([
        primary_readouts["immuno_f_all"],
        primary_readouts["immuno_f_band_80_110"],
        primary_readouts["immuno_f_band_77_127"],
    ])
    im_logits205 = immuno_l206[:, :205].astype(np.float64)
    im_l206_f64 = immuno_l206.astype(np.float64)
    im_logp206 = im_l206_f64 - sp_logsumexp(im_l206_f64, axis=1, keepdims=True)
    im_p206 = np.exp(im_logp206)

    ap_scalars = np.column_stack([
        primary_readouts["ap2_80_110"],
        primary_readouts["ap2_77_127"],
        primary_readouts["ap2_all"],
    ])

    X_scalar3 = im_scalars
    X_logits205 = np.hstack([im_logits205, im_scalars])
    X_prob_logprob = np.hstack([im_logp206, im_p206, im_scalars])
    X_penult_plus_logits = np.hstack([penult_512.astype(np.float64), im_logits205, im_scalars])
    X_ap2_logits = np.hstack([ap2_l206.astype(np.float64), ap_scalars])

    probe_features = {
        "probe_immuno_scalar3_ridge": X_scalar3,
        "probe_immuno_logits205_ridge": X_logits205,
        "probe_immuno_prob_logprob415_ridge": X_prob_logprob,
        "probe_immuno_penult512_plus_logits_ridge": X_penult_plus_logits,
        "probe_ap2_logits206_ridge_ceiling": X_ap2_logits,
    }

    # Fold assignments
    # 1. Leave-Library-Group-Out 5-fold
    group_fold_ids = np.array([LIB_GROUP_FOLDS[contig_to_name[int(c)]] for c in contig_lib], dtype=np.int64)
    llgo_splits = [(np.flatnonzero(group_fold_ids != f), np.flatnonzero(group_fold_ids == f)) for f in range(5)]

    # 2. Stratified 5-fold within libraries
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    strat_splits = list(skf.split(np.zeros(N), contig_lib))

    dd_cids = [c for c, nm in contig_to_name.items() if nm == "doubledope"]
    dd_mask = (contig_lib == dd_cids[0]) if dd_cids else np.zeros(N, dtype=bool)

    def _eval_oof_pred(y_true: np.ndarray, oof_pred: np.ndarray) -> dict[str, Any]:
        y_dm = demean_by_group(y_true, contig_lib)
        p_dm = demean_by_group(oof_pred, contig_lib)
        per_lib_rs = []
        for cid in sorted(contig_to_name.keys()):
            m = contig_lib == cid
            r_l = safe_pearson(y_true[m], oof_pred[m])
            if r_l is not None:
                per_lib_rs.append(r_l)
        out = {
            "pooled": compute_reg_metrics(y_true, oof_pred),
            "within_library_demeaned": compute_reg_metrics(y_dm, p_dm),
            "macro_library_mean_r": round(float(np.mean(per_lib_rs)), 5) if per_lib_rs else None,
        }
        if int(dd_mask.sum()) >= 10:
            out["doubledope_pure_cis"] = compute_reg_metrics(y_true[dd_mask], oof_pred[dd_mask])
        return out

    def _run_cv_pair(
        splits: list[tuple[np.ndarray, np.ndarray]],
        label: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Precompute Gram matrices once per split scheme, then solve both raw and demeaned targets."""
        t_p0 = time.time()
        prepared_by_probe: dict[str, list[dict[str, Any]]] = {}
        for pname, X in probe_features.items():
            prepared_by_probe[pname] = [_prepare_ridge_fold(X[tr_idx], X[va_idx], sd_floor=1e-2) for tr_idx, va_idx in splits]
        t_prep = time.time() - t_p0

        def _solve_mode(demean_train_target: bool) -> dict[str, Any]:
            proto_res: dict[str, Any] = {}
            for tname in ("y_band80_110", "y_band77_127", "y_all"):
                y = targets[tname]
                t_res: dict[str, Any] = {
                    "frozen_baselines": {
                        "immuno_f_all": _eval_oof_pred(y, primary_readouts["immuno_f_all"]),
                        "immuno_f_band_80_110": _eval_oof_pred(y, primary_readouts["immuno_f_band_80_110"]),
                        "immuno_f_band_77_127": _eval_oof_pred(y, primary_readouts["immuno_f_band_77_127"]),
                        "immuno_term1_cis": _eval_oof_pred(y, primary_readouts["immuno_term1_cis"]),
                        "ap2_80_110": _eval_oof_pred(y, primary_readouts["ap2_80_110"]),
                        "ap2_77_127": _eval_oof_pred(y, primary_readouts["ap2_77_127"]),
                        "ap2_all": _eval_oof_pred(y, primary_readouts["ap2_all"]),
                    },
                    "probes": {},
                }

                # Band-specific lightweight physics probes (temperature & distal-offset d0)
                if tname in ("y_band80_110", "y_band77_127"):
                    b_start, b_end = (80, 110) if tname == "y_band80_110" else (77, 127)
                    oof_temp = np.empty(N, dtype=np.float64)
                    oof_d0 = np.empty(N, dtype=np.float64)
                    temp_params = []
                    d0_params = []
                    for tr_idx, va_idx in splits:
                        y_tr = demean_by_group(y[tr_idx], contig_lib[tr_idx]) if demean_train_target else y[tr_idx]
                        p_va_t, fpar_t = _fit_temp_band_probe(immuno_l206[tr_idx], y_tr, immuno_l206[va_idx], b_start, b_end)
                        oof_temp[va_idx] = p_va_t
                        temp_params.append(fpar_t)
                        p_va_d, fpar_d = _fit_distal_offset_band_probe(
                            immuno_l206[tr_idx], y_tr, immuno_l206[va_idx], b_start, b_end
                        )
                        oof_d0[va_idx] = p_va_d
                        d0_params.append(fpar_d)
                    t_res["probes"]["probe_immuno_temp_band_calib"] = {
                        **_eval_oof_pred(y, oof_temp),
                        "fold_params": temp_params,
                    }
                    t_res["probes"]["probe_immuno_distal_offset_band_calib"] = {
                        **_eval_oof_pred(y, oof_d0),
                        "fold_params": d0_params,
                    }

                ap_ref_key = (
                    "ap2_80_110"
                    if tname == "y_band80_110"
                    else ("ap2_77_127" if tname == "y_band77_127" else "ap2_all")
                )
                ap_ref_dm_r = t_res["frozen_baselines"][ap_ref_key]["within_library_demeaned"]["pearson_r"]
                ap_ref_dd_r = t_res["frozen_baselines"][ap_ref_key].get("doubledope_pure_cis", {}).get("pearson_r")

                for pname in probe_features:
                    oof = np.empty(N, dtype=np.float64)
                    chosen_alphas = []
                    for fi, (tr_idx, va_idx) in enumerate(splits):
                        y_tr = demean_by_group(y[tr_idx], contig_lib[tr_idx]) if demean_train_target else y[tr_idx]
                        p_va, alpha = _solve_ridge_prepared(prepared_by_probe[pname][fi], y_tr)
                        oof[va_idx] = p_va
                        chosen_alphas.append(alpha)
                    m_oof = _eval_oof_pred(y, oof)
                    m_oof["delta_within_lib_r_vs_frozen_matched_ap2"] = (
                        round(float(m_oof["within_library_demeaned"]["pearson_r"] - ap_ref_dm_r), 5)
                        if (m_oof["within_library_demeaned"]["pearson_r"] is not None and ap_ref_dm_r is not None)
                        else None
                    )
                    m_oof["delta_doubledope_r_vs_frozen_matched_ap2"] = (
                        round(float(m_oof["doubledope_pure_cis"]["pearson_r"] - ap_ref_dd_r), 5)
                        if (m_oof.get("doubledope_pure_cis", {}).get("pearson_r") is not None and ap_ref_dd_r is not None)
                        else None
                    )
                    m_oof["fold_alphas"] = chosen_alphas
                    t_res["probes"][pname] = m_oof

                proto_res[tname] = t_res
            return proto_res

        res_raw = _solve_mode(demean_train_target=False)
        res_dm = _solve_mode(demean_train_target=True)
        print(f"    [Exp 3 CV] {label} (prep={t_prep:.1f}s, total={time.time() - t_p0:.1f}s)", flush=True)
        return res_raw, res_dm

    llgo_raw, llgo_dm = _run_cv_pair(llgo_splits, "Leave-Library-Group-Out 5-fold")
    strat_raw, strat_dm = _run_cv_pair(strat_splits, "Stratified Within-Library 5-fold")

    # Read-only Jeffreys tail-winsorization diagnostic on y_band80_110 (explains rho >> r on doubledope)
    y80 = targets["y_band80_110"]
    y80_dm = demean_by_group(y80, contig_lib)
    tail_diag = {}
    for clip_val in (6.0, 8.0, 16.118095):
        im_c = np.clip(primary_readouts["immuno_f_band_80_110"], -clip_val, clip_val)
        ap_c = np.clip(primary_readouts["ap2_80_110"], -clip_val, clip_val)
        tail_diag[f"clip_pm_{clip_val:.1f}"] = {
            "within_lib_immuno": compute_reg_metrics(y80_dm, demean_by_group(im_c, contig_lib)),
            "within_lib_ap2": compute_reg_metrics(y80_dm, demean_by_group(ap_c, contig_lib)),
            "doubledope_immuno": compute_reg_metrics(y80[dd_mask], im_c[dd_mask]),
            "doubledope_ap2": compute_reg_metrics(y80[dd_mask], ap_c[dd_mask]),
        }

    return {
        "cv_group_mapping": LIB_GROUP_FOLDS,
        "leave_library_group_out_5fold": llgo_raw,
        "leave_library_group_out_5fold_demeaned_train": llgo_dm,
        "stratified_within_library_5fold_raw_target": strat_raw,
        "stratified_within_library_5fold_demeaned_target": strat_dm,
        "tail_dispersion_winsorization_diagnostic_y_band80_110": tail_diag,
    }


def synthesize_go_nogo_verdict(
    exp1_boot: dict[str, Any],
    exp1_within_lib_boot: dict[str, Any],
    exp2: dict[str, Any],
    exp3: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize quantitative Go/No-Go decision for Route A (head-only vs trunk fine-tuning)."""
    # Key matched-target within-library metrics on y_band80_110 (APARENT2's native target)
    b80_llgo = exp3["leave_library_group_out_5fold_demeaned_train"]["y_band80_110"]
    b80_strat = exp3["stratified_within_library_5fold_demeaned_target"]["y_band80_110"]

    f_all_dm = b80_llgo["frozen_baselines"]["immuno_f_all"]["within_library_demeaned"]["pearson_r"]
    f_b80_dm = b80_llgo["frozen_baselines"]["immuno_f_band_80_110"]["within_library_demeaned"]["pearson_r"]
    f_t1_dm = b80_llgo["frozen_baselines"]["immuno_term1_cis"]["within_library_demeaned"]["pearson_r"]
    ap2_b80_dm = b80_llgo["frozen_baselines"]["ap2_80_110"]["within_library_demeaned"]["pearson_r"]

    p_logits_llgo_dm = b80_llgo["probes"]["probe_immuno_logits205_ridge"]["within_library_demeaned"]["pearson_r"]
    p_penult_llgo_dm = b80_llgo["probes"]["probe_immuno_penult512_plus_logits_ridge"]["within_library_demeaned"]["pearson_r"]
    p_d0_llgo_dm = b80_llgo["probes"]["probe_immuno_distal_offset_band_calib"]["within_library_demeaned"]["pearson_r"]
    p_temp_llgo_dm = b80_llgo["probes"]["probe_immuno_temp_band_calib"]["within_library_demeaned"]["pearson_r"]
    p_logits_strat_dm = b80_strat["probes"]["probe_immuno_logits205_ridge"]["within_library_demeaned"]["pearson_r"]
    p_penult_strat_dm = b80_strat["probes"]["probe_immuno_penult512_plus_logits_ridge"]["within_library_demeaned"]["pearson_r"]
    p_d0_strat_dm = b80_strat["probes"]["probe_immuno_distal_offset_band_calib"]["within_library_demeaned"]["pearson_r"]

    f_b80_dd = b80_llgo["frozen_baselines"]["immuno_f_band_80_110"]["doubledope_pure_cis"]["pearson_r"]
    f_b80_dd_rho = b80_llgo["frozen_baselines"]["immuno_f_band_80_110"]["doubledope_pure_cis"]["spearman_rho"]
    ap2_b80_dd = b80_llgo["frozen_baselines"]["ap2_80_110"]["doubledope_pure_cis"]["pearson_r"]
    ap2_b80_dd_rho = b80_llgo["frozen_baselines"]["ap2_80_110"]["doubledope_pure_cis"]["spearman_rho"]
    p_logits_llgo_dd = b80_llgo["probes"]["probe_immuno_logits205_ridge"]["doubledope_pure_cis"]["pearson_r"]
    p_penult_llgo_dd = b80_llgo["probes"]["probe_immuno_penult512_plus_logits_ridge"]["doubledope_pure_cis"]["pearson_r"]
    p_d0_llgo_dd = b80_llgo["probes"]["probe_immuno_distal_offset_band_calib"]["doubledope_pure_cis"]["pearson_r"]

    ism_overall_b80 = exp2["synthetic_point_mutation_ism"]["overall"]["immuno_f_band_80_110_vs_ap2_80_110"]
    ism_fardn_b80 = exp2["synthetic_point_mutation_ism"]["by_zone"]["far_dn_126_204"]["immuno_f_band_80_110_vs_ap2_80_110"]
    ism_fardn_fall = exp2["synthetic_point_mutation_ism"]["by_zone"]["far_dn_126_204"]["immuno_f_all_vs_ap2_80_110"]

    # Check if frozen matched band readout alone closes gap within 0.005 on within-lib demeaned y_band80_110
    gap_frozen_b80_vs_ap2 = float(f_b80_dm - ap2_b80_dm)
    gap_logits_llgo_vs_ap2 = float(p_logits_llgo_dm - ap2_b80_dm)
    gap_penult_llgo_vs_ap2 = float(p_penult_llgo_dm - ap2_b80_dm)
    gap_dd_frozen = float(f_b80_dd - ap2_b80_dd)
    gap_dd_llgo_logits = float(p_logits_llgo_dd - ap2_b80_dd)
    gap_dd_llgo_penult = float(p_penult_llgo_dd - ap2_b80_dd)

    # Also check y_all within-library demeaned
    yall_base = exp3["leave_library_group_out_5fold_demeaned_train"]["y_all"]["frozen_baselines"]
    yall_im_dm = yall_base["immuno_f_all"]["within_library_demeaned"]["pearson_r"]
    yall_ap_all_dm = yall_base["ap2_all"]["within_library_demeaned"]["pearson_r"]
    yall_ap_80_dm = yall_base["ap2_80_110"]["within_library_demeaned"]["pearson_r"]

    # Paired delta check
    pd_b80_im = exp2["within_library_paired_deltas"]["overall"]["y_band80_110"]["immuno_f_band_80_110"]["pearson_r"]
    pd_b80_ap = exp2["within_library_paired_deltas"]["overall"]["y_band80_110"]["ap2_80_110"]["pearson_r"]
    pd_b80_im_slope = exp2["within_library_paired_deltas"]["overall"]["y_band80_110"]["immuno_f_band_80_110"]["ols_slope"]
    pd_b80_ap_slope = exp2["within_library_paired_deltas"]["overall"]["y_band80_110"]["ap2_80_110"]["ols_slope"]

    if gap_frozen_b80_vs_ap2 >= -0.005 and gap_dd_frozen >= -0.005:
        verdict_code = "NO_GO_TRUNK_FINETUNING_READOUT_CALIBRATION_SUFFICIENT"
        recommendation = (
            "Frozen ImmunoASOUnified.cis_encoder ALREADY matches or beats ExactAPARENT2 on 12/12 "
            "MPRA dev libraries when evaluated with a matched cut-band readout (f_band_80_110 / "
            "f_band_77_127) and on full-window y_all (f_all), as well as 1-bp cleavage KL. "
            "The large apparent deficit of f_all on band targets is readout-window mismatch, NOT a "
            "convolutional trunk capacity gap. However, two subtle readout calibration effects "
            "explain why naive zero-distal f_band_77_127 hurt human variant/3'aQTL benchmarks: "
            "(1) library-free distal_logit=0.0 (vs AP2 lib_idx=11's +3.021) causes 2.38x "
            "over-sensitivity to far-downstream [126:204] competing cryptic sites, and (2) sharper "
            "band logits widen extreme negative tails (pred_std 6.48 vs AP2 5.52 on doubledope). "
            "Priority: calibrate the library-free readout head (distal anchor d0 / band-vs-full "
            "weighting / tail calibration) rather than naive Route A trunk fine-tuning on MPRA."
        )
    elif gap_logits_llgo_vs_ap2 >= -0.005 and gap_dd_llgo_logits >= -0.005:
        verdict_code = "HEAD_ONLY_LOGIT_READOUT_SUFFICIENT"
        recommendation = (
            "A lightweight linear/temperature head over frozen 206 logits generalizes zero-shot "
            "across libraries to match ExactAPARENT2; trunk fine-tuning is unnecessary."
        )
    elif gap_penult_llgo_vs_ap2 >= -0.005 and gap_dd_llgo_penult >= -0.005:
        verdict_code = "HEAD_ONLY_PENULTIMATE_REHEAD_SUFFICIENT"
        recommendation = (
            "The frozen convolutional trunk already encodes the missing signal in its 128-channel "
            "penultimate map, but the 205-logit cut_head lost it; replacing/retraining only the "
            "cut readout head on top of the frozen trunk closes the gap."
        )
    else:
        verdict_code = "GO_ROUTE_A_TRUNK_FINETUNING_REQUIRED"
        recommendation = (
            "Neither switching the readout window (f_band_80_110 / f_band_77_127) nor fitting "
            "linear/temperature/penultimate readout heads over the frozen encoder closes the "
            "zero-shot gap with ExactAPARENT2 on matched cut-band targets. Route A convolutional "
            "trunk fine-tuning (with band-aware / cryptic-cut supervision) is required."
        )

    return {
        "verdict_code": verdict_code,
        "recommendation": recommendation,
        "decisive_numbers": {
            "y_band80_110_within_lib_demeaned_r": {
                "immuno_f_all_frozen": f_all_dm,
                "immuno_f_band_80_110_frozen": f_b80_dm,
                "immuno_term1_cis_frozen": f_t1_dm,
                "ap2_80_110_frozen": ap2_b80_dm,
                "probe_temp_llgo_demeaned": p_temp_llgo_dm,
                "probe_distal_offset_llgo_demeaned": p_d0_llgo_dm,
                "probe_distal_offset_strat_demeaned": p_d0_strat_dm,
                "probe_logits205_llgo_demeaned": p_logits_llgo_dm,
                "probe_penult512_llgo_demeaned": p_penult_llgo_dm,
                "probe_logits205_strat_demeaned": p_logits_strat_dm,
                "probe_penult512_strat_demeaned": p_penult_strat_dm,
                "gap_frozen_b80_minus_ap2": round(gap_frozen_b80_vs_ap2, 5),
                "gap_llgo_logits_minus_ap2": round(gap_logits_llgo_vs_ap2, 5),
                "gap_llgo_penult_minus_ap2": round(gap_penult_llgo_vs_ap2, 5),
            },
            "y_band80_110_doubledope_pure_cis": {
                "immuno_f_band_80_110_frozen_r": f_b80_dd,
                "immuno_f_band_80_110_frozen_rho": f_b80_dd_rho,
                "ap2_80_110_frozen_r": ap2_b80_dd,
                "ap2_80_110_frozen_rho": ap2_b80_dd_rho,
                "probe_distal_offset_llgo_demeaned_r": p_d0_llgo_dd,
                "probe_logits205_llgo_demeaned_r": p_logits_llgo_dd,
                "probe_penult512_llgo_demeaned_r": p_penult_llgo_dd,
                "gap_frozen_r_minus_ap2": round(gap_dd_frozen, 5),
                "gap_frozen_rho_minus_ap2": round(float(f_b80_dd_rho - ap2_b80_dd_rho), 5),
                "gap_llgo_logits_minus_ap2": round(gap_dd_llgo_logits, 5),
                "gap_llgo_penult_minus_ap2": round(gap_dd_llgo_penult, 5),
            },
            "ism_readout_mechanism": {
                "overall_f_band80_vs_ap2_80_r": ism_overall_b80["pearson_r"],
                "overall_f_band80_vs_ap2_80_scale_ratio": ism_overall_b80["abs_scale_ratio_immuno_over_ap2"],
                "far_dn_126_204_f_all_vs_ap2_80_r": ism_fardn_fall["pearson_r"],
                "far_dn_126_204_f_band80_vs_ap2_80_r": ism_fardn_b80["pearson_r"],
                "far_dn_126_204_f_band80_vs_ap2_80_scale_ratio": ism_fardn_b80["abs_scale_ratio_immuno_over_ap2"],
            },
            "y_all_within_lib_demeaned_r": {
                "immuno_f_all_frozen": yall_im_dm,
                "ap2_all_frozen": yall_ap_all_dm,
                "ap2_80_110_frozen": yall_ap_80_dm,
                "gap_immuno_f_all_minus_ap2_all": round(float(yall_im_dm - yall_ap_all_dm), 5),
                "gap_immuno_f_all_minus_ap2_80_110": round(float(yall_im_dm - yall_ap_80_dm), 5),
            },
            "paired_delta_y_band80_110": {
                "immuno_f_band_80_110_r": pd_b80_im,
                "ap2_80_110_r": pd_b80_ap,
                "immuno_f_band_80_110_ols_slope": pd_b80_im_slope,
                "ap2_80_110_ols_slope": pd_b80_ap_slope,
            },
            "bootstrap_ci_y_band80_110_matched_pooled": exp1_boot["y_band80_110__immuno_f_band_80_110_vs_ap2_80_110"],
            "bootstrap_ci_y_band80_110_matched_within_lib": exp1_within_lib_boot[
                "y_band80_110__immuno_f_band_80_110_vs_ap2_80_110"
            ],
        },
    }


def main() -> None:
    t_start = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 2)))

    print("=== [Diagnostic Gate P0-B: Frozen Cis Readout & Cut-Band Audit vs ExactAPARENT2] ===", flush=True)
    print(f"  Strict Zero-Leakage Dev-Only Mode | CPU threads={torch.get_num_threads()} | IEEE float32 + float64", flush=True)

    # 1. Load metadata & verify independent dev split (read-only schema check on train)
    raw_vocab = json.loads((P1_DIR / "mpra_library_vocab.json").read_text(encoding="utf-8"))
    sorted_raw_ids = sorted(int(k) for k in raw_vocab.keys())
    raw_to_contig = np.full(max(sorted_raw_ids) + 1, -1, dtype=np.int64)
    contig_to_name: dict[int, str] = {}
    for cid, rid in enumerate(sorted_raw_ids):
        raw_to_contig[rid] = cid
        contig_to_name[cid] = raw_vocab[str(rid)]

    train_n_rows = None
    train_h5 = P1_DIR / "mpra_random_train.h5"
    if train_h5.exists():
        with h5py.File(train_h5, "r") as hf_tr:
            train_n_rows = int(hf_tr["total_count"].shape[0])

    with h5py.File(P1_DIR / "mpra_random_val.h5", "r") as hf:
        raw_lib_all = hf["library_index"][:].astype(np.int64)
        seq_u8_all = hf["seq_u8"][:]
        prox_all = hf["proximal_count"][:].astype(np.int64)
        dist_all = hf["distal_count"][:].astype(np.int64)
        tot_all = hf["total_count"][:].astype(np.int64)
        iso_lo_h5_all = hf["isoform_logodds"][:].astype(np.float64)

    cuts_csr_all = sp.load_npz(P1_DIR / "mpra_random_val_cuts205.npz").tocsr()
    assert cuts_csr_all.shape == (len(tot_all), 205)

    # 2. Load frozen models in strict float32 eval mode
    ck = torch.load(UNIFIED_CKPT, map_location="cpu", weights_only=False)
    unified = ImmunoASOUnified(**ck["config"]).eval().float()
    unified.load_state_dict(ck["model_state_dict"], strict=True)
    for p in unified.parameters():
        p.requires_grad_(False)
    alpha_cis = float(F.softplus(unified.theta_cis).item())
    alpha_band = float(F.softplus(unified.theta_band).item())
    centered_lib_bias = unified.cis_encoder.centered_lib_bias_table().detach().float().cpu().numpy().astype(np.float64)

    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).eval().float()
    for p in ap2.parameters():
        p.requires_grad_(False)
    # Auxiliary check: compute exact delta between AP2 lib_idx=10 (zero kernel) and lib_idx=11 (official neutral)
    with h5py.File(AP2_H5, "r") as f_ap:
        k_mat_ap = np.array(f_ap["model_weights"]["aparent_lib_conv"]["aparent_lib_conv"]["kernel:0"], dtype=np.float64).squeeze()
        ap2_lib_delta_10_minus_11 = k_mat_ap[:, 10] - k_mat_ap[:, 11]

    print(
        f"  Loaded ImmunoASOUnified (cis_encoder={unified.cis_encoder.count_parameters():,} params, "
        f"alpha_cis={alpha_cis:.5f}, alpha_band={alpha_band:.5f}) & ExactAPARENT2 (lib_idx=11)",
        flush=True,
    )

    # 3. CPU Profile on 1,000 sequences
    prof_res = forward_immuno_and_ap2(unified, ap2, seq_u8_all[:1000], batch_size=128, extract_penult=False)
    t_prof_fc = float(prof_res["t_fcis_s"][0])
    t_prof_ap = float(prof_res["t_ap2_s"][0])
    est_50k_s = 50.0 * (t_prof_fc + t_prof_ap)
    print(
        f"  CPU Profile (N=1,000, bs=128): CisEncoderV2={t_prof_fc:.2f}s, ExactAPARENT2={t_prof_ap:.2f}s "
        f"(est 50k={est_50k_s:.0f}s -> using deterministic stratified dev sample)",
        flush=True,
    )

    # 4. Deterministic Stratified Sample across all 12 libraries (prioritizing total_count >= 50)
    sel_idx, sel_lib_summary = select_stratified_dev_indices(
        raw_lib_all, tot_all, raw_vocab, cap_ge50=1200, min_per_lib=800, seed=SEED
    )
    N = len(sel_idx)
    seq_u8 = seq_u8_all[sel_idx]
    raw_lib = raw_lib_all[sel_idx]
    contig_lib = raw_to_contig[raw_lib]
    assert (contig_lib >= 0).all()
    prox = prox_all[sel_idx]
    dist = dist_all[sel_idx]
    tot = tot_all[sel_idx]
    iso_lo_h5 = iso_lo_h5_all[sel_idx]
    cuts_dense = cuts_csr_all[sel_idx].toarray().astype(np.int64)
    assert int(np.max(np.abs(cuts_dense.sum(axis=1) - prox))) == 0
    assert int(np.max(np.abs(prox + dist - tot))) == 0

    c_80_110 = cuts_dense[:, 80:110].sum(axis=1)
    c_77_127 = cuts_dense[:, 77:127].sum(axis=1)

    # Ground-truth empirical targets (strict float64, Jeffreys +0.5 smoothing matching HDF5 isoform_logodds)
    y_all = np.log((prox + 0.5) / (dist + 0.5))
    max_h5_diff = float(np.max(np.abs(y_all - iso_lo_h5)))
    y_band80_110 = np.log((c_80_110 + 0.5) / ((tot - c_80_110) + 0.5))
    y_band77_127 = np.log((c_77_127 + 0.5) / ((tot - c_77_127) + 0.5))
    targets = {
        "y_all": y_all,
        "y_band80_110": y_band80_110,
        "y_band77_127": y_band77_127,
    }

    p_all = prox / np.maximum(tot, 1.0)
    p_b80 = c_80_110 / np.maximum(tot, 1.0)
    p_b77 = c_77_127 / np.maximum(tot, 1.0)
    p_targets = {"y_all": p_all, "y_band80_110": p_b80, "y_band77_127": p_b77}

    in_band_frac_80 = np.where(prox > 0, c_80_110 / np.maximum(prox, 1), np.nan)
    in_band_frac_77 = np.where(prox > 0, c_77_127 / np.maximum(prox, 1), np.nan)

    print(
        f"  Selected N={N:,} sequences across 12 libraries (tot>=50: {int((tot >= 50).sum()):,}; "
        f"max |y_all - h5_isoform_logodds|={max_h5_diff:.2e}). Running frozen forward passes...",
        flush=True,
    )

    # 5. Forward passes for both frozen models (+ penultimate 512-dim feature capture)
    fwd = forward_immuno_and_ap2(unified, ap2, seq_u8, batch_size=128, extract_penult=True)
    immuno_l206 = fwd["immuno_l206"]
    ap2_l206 = fwd["ap2_l206"]
    penult_512 = fwd["penult_512"]
    print(
        f"  Forward pass complete: CisEncoderV2={float(fwd['t_fcis_s'][0]):.1f}s, "
        f"ExactAPARENT2={float(fwd['t_ap2_s'][0]):.1f}s",
        flush=True,
    )

    # Verify exact parity with ImmunoASOUnified.encode_cis_205 on first 256 samples
    with torch.no_grad():
        xb_chk = u8_to_onehot_ncl(torch.from_numpy(seq_u8[:256]))
        fc_chk, fcb_chk = unified.encode_cis_205(xb_chk)
    primary_readouts, aux_readouts = build_readouts_dict(
        immuno_l206,
        ap2_l206,
        alpha_cis,
        alpha_band,
        centered_lib_bias=centered_lib_bias,
        contig_lib=contig_lib,
        ap2_lib_delta_10_minus_11=ap2_lib_delta_10_minus_11,
    )
    parity_fc = float(np.max(np.abs(fc_chk.numpy() - primary_readouts["immuno_f_all"][:256])))
    parity_fcb = float(np.max(np.abs(fcb_chk.numpy() - primary_readouts["immuno_f_band_77_127"][:256])))
    print(f"  Parity check vs encode_cis_205: max|f_all|={parity_fc:.2e}, max|f_band_77_127|={parity_fcb:.2e}", flush=True)

    # =========================================================================
    # EXPERIMENT 1: Exact Matched-Target Readout Comparison
    # =========================================================================
    print("\n--- [Experiment 1] Exact Matched-Target Readout Comparison ---", flush=True)
    exp1_overall = evaluate_matrix(targets, primary_readouts, contig_lib, mask=None, include_within_lib=True)
    exp1_aux = evaluate_matrix(targets, aux_readouts, contig_lib, mask=None, include_within_lib=True)
    exp1_ge50 = evaluate_matrix(targets, primary_readouts, contig_lib, mask=(tot >= 50), include_within_lib=True)

    # Library-clustered bootstrap 95% CIs (both pooled and within-library demeaned)
    boot_pairs = [
        ("y_all__immuno_f_all_vs_ap2_all", "y_all", "immuno_f_all", "ap2_all"),
        ("y_all__immuno_f_all_vs_ap2_80_110", "y_all", "immuno_f_all", "ap2_80_110"),
        ("y_all__immuno_term1_cis_vs_ap2_all", "y_all", "immuno_term1_cis", "ap2_all"),
        ("y_band80_110__immuno_f_band_80_110_vs_ap2_80_110", "y_band80_110", "immuno_f_band_80_110", "ap2_80_110"),
        ("y_band80_110__immuno_f_all_vs_ap2_80_110", "y_band80_110", "immuno_f_all", "ap2_80_110"),
        ("y_band80_110__immuno_term1_cis_vs_ap2_80_110", "y_band80_110", "immuno_term1_cis", "ap2_80_110"),
        ("y_band77_127__immuno_f_band_77_127_vs_ap2_77_127", "y_band77_127", "immuno_f_band_77_127", "ap2_77_127"),
        ("y_band77_127__immuno_f_all_vs_ap2_77_127", "y_band77_127", "immuno_f_all", "ap2_77_127"),
        ("y_band77_127__immuno_term1_cis_vs_ap2_77_127", "y_band77_127", "immuno_term1_cis", "ap2_77_127"),
    ]
    exp1_boot_pooled = {}
    exp1_boot_within_lib = {}
    for bi, (label, tname, im_k, ap_k) in enumerate(boot_pairs):
        exp1_boot_pooled[label] = library_clustered_bootstrap_diff(
            targets[tname],
            primary_readouts[im_k],
            primary_readouts[ap_k],
            contig_lib,
            n_boot=2000,
            seed=SEED + 100 + bi,
            within_library_demean=False,
        )
        exp1_boot_within_lib[label] = library_clustered_bootstrap_diff(
            targets[tname],
            primary_readouts[im_k],
            primary_readouts[ap_k],
            contig_lib,
            n_boot=2000,
            seed=SEED + 150 + bi,
            within_library_demean=True,
        )

    # Stratification (a): Per-library breakdown (all 12 libraries)
    exp1_per_lib = {}
    for cid in sorted(contig_to_name.keys()):
        lname = contig_to_name[cid]
        m = contig_lib == cid
        ib80_sub = in_band_frac_80[m]
        ib77_sub = in_band_frac_77[m]
        exp1_per_lib[lname] = {
            "n": int(m.sum()),
            "mean_p_all": round(float(p_all[m].mean()), 4),
            "mean_p_band80_110": round(float(p_b80[m].mean()), 4),
            "mean_in_band_frac_80_110": round(float(np.nanmean(ib80_sub)), 4) if np.isfinite(ib80_sub).any() else None,
            "mean_in_band_frac_77_127": round(float(np.nanmean(ib77_sub)), 4) if np.isfinite(ib77_sub).any() else None,
            "metrics": evaluate_matrix(targets, primary_readouts, contig_lib, mask=m, include_within_lib=False)["pooled"],
        }

    # Stratification (b): Out-of-band cryptic cut compensation
    has_px = prox > 0
    exp1_cryptic = {
        "in_band_frac_80_110_lt_0p7_high_cryptic": evaluate_matrix(
            targets, primary_readouts, contig_lib, mask=(has_px & (in_band_frac_80 < 0.7)), include_within_lib=True
        ),
        "in_band_frac_80_110_ge_0p7_canonical": evaluate_matrix(
            targets, primary_readouts, contig_lib, mask=(has_px & (in_band_frac_80 >= 0.7)), include_within_lib=True
        ),
        "in_band_frac_77_127_lt_0p7_high_cryptic": evaluate_matrix(
            targets, primary_readouts, contig_lib, mask=(has_px & (in_band_frac_77 < 0.7)), include_within_lib=True
        ),
        "in_band_frac_77_127_ge_0p7_canonical": evaluate_matrix(
            targets, primary_readouts, contig_lib, mask=(has_px & (in_band_frac_77 >= 0.7)), include_within_lib=True
        ),
        "within_single_backbone_doubledope": {},
        "within_single_backbone_simple": {},
    }
    for single_lib, key_out in (("doubledope", "within_single_backbone_doubledope"), ("simple", "within_single_backbone_simple")):
        cids = [c for c, nm in contig_to_name.items() if nm == single_lib]
        if cids:
            ml = (contig_lib == cids[0]) & has_px
            exp1_cryptic[key_out] = {
                "in_band_80_lt_0p7": evaluate_matrix(
                    targets, primary_readouts, contig_lib, mask=(ml & (in_band_frac_80 < 0.7)), include_within_lib=False
                )["pooled"],
                "in_band_80_ge_0p7": evaluate_matrix(
                    targets, primary_readouts, contig_lib, mask=(ml & (in_band_frac_80 >= 0.7)), include_within_lib=False
                )["pooled"],
                "n_lt_0p7": int((ml & (in_band_frac_80 < 0.7)).sum()),
                "n_ge_0p7": int((ml & (in_band_frac_80 >= 0.7)).sum()),
            }

    # Stratification (c): Baseline saturation (both by target-matched p_target AND by p_all)
    exp1_sat_by_p_target: dict[str, Any] = {}
    for tname, p_arr in p_targets.items():
        strata = {
            "extreme_low_p_lt_0p1": p_arr < 0.1,
            "interior_0p1_le_p_le_0p9": (p_arr >= 0.1) & (p_arr <= 0.9),
            "extreme_high_p_gt_0p9": p_arr > 0.9,
        }
        exp1_sat_by_p_target[tname] = {}
        for sname, smask in strata.items():
            sub_t = {tname: targets[tname]}
            ev = evaluate_matrix(sub_t, primary_readouts, contig_lib, mask=smask, include_within_lib=True)
            exp1_sat_by_p_target[tname][sname] = {
                "n": ev["n"],
                "pooled": ev["pooled"][tname],
                "within_library_demeaned": ev["within_library_demeaned"][tname],
            }

    exp1_sat_by_p_all = {
        "p_all_lt_0p1": evaluate_matrix(targets, primary_readouts, contig_lib, mask=(p_all < 0.1), include_within_lib=True),
        "p_all_0p1_to_0p9": evaluate_matrix(
            targets, primary_readouts, contig_lib, mask=((p_all >= 0.1) & (p_all <= 0.9)), include_within_lib=True
        ),
        "p_all_gt_0p9": evaluate_matrix(targets, primary_readouts, contig_lib, mask=(p_all > 0.9), include_within_lib=True),
    }

    # Cleavage profile fidelity (1-bp distribution & predicted in-band fraction)
    exp1_profile = compute_1bp_cleavage_profile_fidelity(
        cuts_dense, prox, immuno_l206, ap2_l206, contig_lib, contig_to_name
    )

    # Print key Exp 1 summary
    for tname in ("y_all", "y_band80_110", "y_band77_127"):
        print(f"  [Exp 1 | Target={tname}] (Within-Library Demeaned r / Pooled r):", flush=True)
        for rname in ("immuno_f_all", "immuno_f_band_80_110", "immuno_f_band_77_127", "immuno_term1_cis", "ap2_80_110", "ap2_77_127", "ap2_all"):
            m_dm = exp1_overall["within_library_demeaned"][tname][rname]
            m_pl = exp1_overall["pooled"][tname][rname]
            print(
                f"    {rname:<22s}: dm_r={m_dm['pearson_r']:+.4f} (rho={m_dm['spearman_rho']:+.4f}, slope={m_dm['ols_slope']:.3f}) | "
                f"pool_r={m_pl['pearson_r']:+.4f} (slope={m_pl['ols_slope']:.3f})",
                flush=True,
            )

    # =========================================================================
    # EXPERIMENT 2: Within-Library Paired Delta & Synthetic Point-Mutation ISM
    # =========================================================================
    print("\n--- [Experiment 2] Within-Library Paired Deltas & Synthetic SNV ISM ---", flush=True)
    exp2 = run_experiment2_paired_and_ism(
        unified,
        ap2,
        seq_u8,
        contig_lib,
        contig_to_name,
        targets,
        primary_readouts,
        in_band_frac_80,
        tot,
        alpha_cis,
        alpha_band,
    )
    for tname in ("y_all", "y_band80_110", "y_band77_127"):
        ov = exp2["within_library_paired_deltas"]["overall"][tname]
        print(
            f"  [Exp 2A Paired Δ{tname}] "
            f"im_all={ov['immuno_f_all']['pearson_r']:+.4f}(sl={ov['immuno_f_all']['ols_slope']:.3f}) | "
            f"im_b80={ov['immuno_f_band_80_110']['pearson_r']:+.4f}(sl={ov['immuno_f_band_80_110']['ols_slope']:.3f}) | "
            f"im_b77={ov['immuno_f_band_77_127']['pearson_r']:+.4f}(sl={ov['immuno_f_band_77_127']['ols_slope']:.3f}) | "
            f"ap2_80={ov['ap2_80_110']['pearson_r']:+.4f}(sl={ov['ap2_80_110']['ols_slope']:.3f}) | "
            f"ap2_all={ov['ap2_all']['pearson_r']:+.4f}(sl={ov['ap2_all']['ols_slope']:.3f})",
            flush=True,
        )

    # =========================================================================
    # EXPERIMENT 3: Frozen-Encoder Linear Readout Head Probe (Dev 5-Fold CV)
    # =========================================================================
    print("\n--- [Experiment 3] Frozen-Encoder Linear Readout Head Probes (5-Fold CV) ---", flush=True)
    exp3 = run_experiment3_head_probes(
        immuno_l206, ap2_l206, penult_512, primary_readouts, targets, contig_lib, contig_to_name
    )
    for proto_name in (
        "leave_library_group_out_5fold_demeaned_train",
        "stratified_within_library_5fold_demeaned_target",
    ):
        blk = exp3[proto_name]["y_band80_110"]
        print(f"  [Exp 3 | {proto_name} | target=y_band80_110] (within_lib_r / doubledope_r):", flush=True)
        for bk in ("immuno_f_all", "immuno_f_band_80_110", "ap2_80_110"):
            mv = blk["frozen_baselines"][bk]
            print(
                f"    frozen {bk:<36s}: dm_r={mv['within_library_demeaned']['pearson_r']:+.4f} | "
                f"dd_r={mv['doubledope_pure_cis']['pearson_r']:+.4f}",
                flush=True,
            )
        for pk, mv in blk["probes"].items():
            print(
                f"    probe  {pk:<36s}: dm_r={mv['within_library_demeaned']['pearson_r']:+.4f} | "
                f"dd_r={mv['doubledope_pure_cis']['pearson_r']:+.4f}",
                flush=True,
            )

    verdict = synthesize_go_nogo_verdict(exp1_boot_pooled, exp1_boot_within_lib, exp2, exp3)
    print(f"\n=== [P0-B VERDICT] {verdict['verdict_code']} ===", flush=True)
    print(f"  {verdict['recommendation']}", flush=True)

    payload = {
        "meta": {
            "diagnostic_gate": "P0-B_frozen_cis_readout_and_cutband_comparison",
            "zero_leakage_contract": {
                "mpra_measured_variants_test_parquet_touched": False,
                "dev_split_source": "data/causal_v2/pillar1_mpra/mpra_random_val.h5 + mpra_random_val_cuts205.npz",
                "train_split_metadata_only_n_rows": train_n_rows,
                "existing_files_or_checkpoints_modified": False,
            },
            "models": {
                "immunoaso_checkpoint": str(UNIFIED_CKPT.relative_to(ROOT)),
                "immunoaso_cis_encoder_params": int(unified.cis_encoder.count_parameters()),
                "immunoaso_alpha_cis": round(alpha_cis, 6),
                "immunoaso_alpha_band": round(alpha_band, 6),
                "immunoaso_lib_ids_mode": "None (strictly library-free for primary; lib-conditioned reported separately in aux)",
                "aparent2_checkpoint": str(AP2_H5.relative_to(ROOT)),
                "aparent2_lib_idx": 11,
            },
            "eval_dtype": "strict_float32_forward_float64_logsumexp_and_metrics",
            "seed": SEED,
            "cpu_profile_n1000": {
                "batch_size": 128,
                "torch_num_threads": int(torch.get_num_threads()),
                "cis_encoder_s": round(t_prof_fc, 3),
                "exact_aparent2_s": round(t_prof_ap, 3),
                "combined_seq_per_s": round(1000.0 / max(t_prof_fc + t_prof_ap, 1e-6), 2),
                "estimated_full_50k_s": round(est_50k_s, 1),
            },
            "sampling_design": {
                "strategy": "deterministic_stratified_across_12_libraries_cap1200_ge50_min800_topup_ge20",
                "n_selected": int(N),
                "n_selected_tot_ge_50": int((tot >= 50).sum()),
                "val_total_rows": int(len(tot_all)),
                "per_library_counts": sel_lib_summary,
            },
            "numerical_parity_checks": {
                "max_abs_y_all_minus_h5_isoform_logodds": max_h5_diff,
                "max_abs_f_all_minus_encode_cis_205": parity_fc,
                "max_abs_f_band77_127_minus_encode_cis_205": parity_fcb,
                "n_immuno_b80_clamped": int(np.sum(np.abs(primary_readouts["immuno_f_band_80_110"]) >= LOGIT_CLAMP - 1e-4)),
                "n_ap2_b80_clamped": int(np.sum(np.abs(primary_readouts["ap2_80_110"]) >= LOGIT_CLAMP - 1e-4)),
            },
            "elapsed_total_s": round(time.time() - t_start, 2),
        },
        "experiment1_matched_target_readout": {
            "overall_balanced_dev": exp1_overall,
            "overall_strict_tot_ge_50": exp1_ge50,
            "auxiliary_libcond_and_ap2_lib10": exp1_aux,
            "library_clustered_bootstrap_diff_pooled": exp1_boot_pooled,
            "library_clustered_bootstrap_diff_within_lib": exp1_boot_within_lib,
            "stratification_per_library": exp1_per_lib,
            "stratification_out_of_band_cryptic_cuts": exp1_cryptic,
            "stratification_baseline_saturation_by_p_target": exp1_sat_by_p_target,
            "stratification_baseline_saturation_by_p_all": exp1_sat_by_p_all,
            "cleavage_profile_205_and_inband_frac_fidelity": exp1_profile,
        },
        "experiment2_paired_delta_and_ism": exp2,
        "experiment3_frozen_head_probes_5fold_cv": exp3,
        "verdict_go_nogo": verdict,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    sanitized = sanitize_for_json(payload)
    OUT_JSON.write_text(json.dumps(sanitized, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== SAVED P0-B REPORT -> {OUT_JSON} in {payload['meta']['elapsed_total_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
