#!/usr/bin/env python3
"""
CausalAPA-v2 Phase 3: Pearl do(RBP_r = 0) Causal RBP Knockdown Anchoring & Gate-3 Evaluation
=============================================================================================
Strict Zero-Leakage & Top-Journal Scientific Integrity:
  1. Genomic split: chr1-17 train, chr18-19 val (early stopping ONLY on seen RBPs & seen tissues!),
     chr20-22 blind test.
  2. ZERO Pillar 4 wet-lab APA-ASO genes (permanently excluded).
  3. ZERO 3'aQTL SNP contact during training or validation (`post_hoc_sign_flipping = False`).
  4. 20 COMPLETELY UNSEEN 2D ZERO-SHOT eCLIP-126 RBPs (`KHSRP`, `PTBP1`, `U2AF1`, `XRN2` + 16 diverse
     LABRAT RBPs): 100% masked out of BOTH TREND-DB AND LABRAT training; `kd_res_*[heldout_20] == 0.0`
     hard-asserted after training!
  5. 6 GTEx tissues + 4 PolyASite 2.0 tissues 100% masked out of training (`delta = 0` strictly!).
  6. Solves BOTH Phase 2 diagnostics mechanistically:
     - [DIAG 1] Organ-group balanced GTEx tissue weights (prevents 12 Brain sub-tissues from dominating
       44 GTEx tissues) + 50x stronger ridge shrinkage on `global_len_gamma` + causal KD anchoring.
     - [DIAG 2] First-principles synthetic counterfactual cis-monotonicity regularizer on chr1-17
       training loci + causal RBP anchoring (eliminates observational Core-PAS noise without touching 3'aQTLs!).
  7. Strict float32 evaluation with 1:1 (TPM, UTR_span, n_pas) covariate-matched AUROC (`MWU p > 0.58`),
     Phase 2 baseline comparison, Core CPA 10+4 subunit audit (incl. NUDT21/UGUA interpretability),
     2D unseen-RBP & 2D unseen-tissue zero-shot tests, and zero-shot `v2_clean` 3'aQTL transfer.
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
from sklearn.metrics import roc_auc_score

WORK_DIR = Path(os.environ.get("CAUSAL_V2_P3_WORK", "/tmp/causal_v2_phase3"))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from immunoaso.models.causal_apa_v2 import CisEncoderV2, CausalAPAv2Endogenous, CausalAPAv2Interventional
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_K = 16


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


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    ok = np.isfinite(y_score) & np.isfinite(y_true)
    if ok.sum() < 4:
        return None
    yt, ys = y_true[ok], y_score[ok]
    if len(np.unique(yt)) < 2:
        return None
    v = float(roc_auc_score(yt, ys))
    return None if np.isnan(v) else round(v, 4)


def u8_to_onehot_ncl(u8_t: torch.Tensor) -> torch.Tensor:
    oh = F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


def u8_to_onehot_nlc(u8_t: torch.Tensor) -> torch.Tensor:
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


def compute_organ_balanced_gtex_weights(gtex_tissues: list[str], train_indices: np.ndarray) -> torch.Tensor:
    """
    [DIAG 1] Fix GTEx anatomical sampling bias: 12 Brain sub-tissues out of 44 training tissues
    otherwise command 27% of all GTEx gradients, causing non-Brain solid organ (Liver) extrapolation overshoot!
    Weight each seen tissue inversely by organ-group multiplicity (normalized to mean 1.0).
    """
    def _organ(name: str) -> str:
        for pref in ("Brain_", "Artery_", "Esophagus_", "Adipose_", "Heart_", "Skin_", "Colon_", "Cells_"):
            if name.startswith(pref):
                return pref.rstrip("_")
        return name

    organs = [_organ(gtex_tissues[int(i)]) for i in train_indices]
    counts: dict[str, int] = {}
    for o in organs:
        counts[o] = counts.get(o, 0) + 1
    w = np.array([1.0 / counts[o] for o in organs], dtype=np.float32)
    w = w / w.mean()
    return torch.from_numpy(w)


class PairedKDSampler:
    """
    Draws balanced (affected, same-RBP-and-cell-line control) pairs STRICTLY from chr1-17 train rows
    and STRICTLY excluding all 20 heldout 2D unseen RBPs!
    """

    def __init__(
        self,
        locus_idx: np.ndarray,
        rbp_idx: np.ndarray,       # eclip_idx (0..125) or cpa_idx (0..9)
        cell_id: np.ndarray,
        is_aff: np.ndarray,
        direction: np.ndarray,
        signed_len: np.ndarray,
        valid_train_mask: np.ndarray,
    ):
        idx = np.flatnonzero(valid_train_mask)
        self.locus_idx = locus_idx[idx]
        self.rbp_idx = rbp_idx[idx]
        self.cell_id = cell_id[idx]
        self.is_aff = is_aff[idx]
        self.direction = direction[idx]
        self.signed_len = signed_len[idx]

        self.aff_pos = np.flatnonzero(self.is_aff == 1)
        # Index controls by (rbp_idx, cell_id) for exact within-RBP paired ranking!
        self.ctrl_by_grp: dict[tuple[int, int], np.ndarray] = {}
        ctrl_pos = np.flatnonzero(self.is_aff == 0)
        for p in ctrl_pos:
            key = (int(self.rbp_idx[p]), int(self.cell_id[p]))
            self.ctrl_by_grp.setdefault(key, []).append(int(p))
        self.ctrl_by_grp = {k: np.array(v, dtype=np.int32) for k, v in self.ctrl_by_grp.items()}
        # Filter affected to those with >=1 same-group control
        self.aff_pos = np.array([
            p for p in self.aff_pos
            if (int(self.rbp_idx[p]), int(self.cell_id[p])) in self.ctrl_by_grp
        ], dtype=np.int32)
        assert len(self.aff_pos) > 0, "No valid paired affected samples!"

    def sample_pairs(self, rng: np.random.Generator, n_pairs: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        pos_sel = rng.choice(self.aff_pos, size=n_pairs, replace=(n_pairs > len(self.aff_pos)))
        neg_sel = np.empty(n_pairs, dtype=np.int32)
        for i, p in enumerate(pos_sel):
            pool = self.ctrl_by_grp[(int(self.rbp_idx[p]), int(self.cell_id[p]))]
            neg_sel[i] = pool[int(rng.integers(0, len(pool)))]

        def _pack(sel):
            return {
                "locus_idx": self.locus_idx[sel],
                "rbp_idx": self.rbp_idx[sel],
                "cell_id": self.cell_id[sel],
                "direction": self.direction[sel],
                "signed_len": self.signed_len[sel],
            }
        return _pack(pos_sel), _pack(neg_sel)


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
def predict_kd_rows_fast(
    model: CausalAPAv2Interventional,
    base_all: dict[str, torch.Tensor],   # precomputed on CPU for all 11,305 loci!
    padded: dict[str, torch.Tensor],     # CPU tensors for all 11,305 loci
    locus_idx: np.ndarray,
    eclip_idx: np.ndarray,
    cpa_idx: np.ndarray,
    cell_id: np.ndarray,
    use_res_eclip: bool,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ultra-fast vectorized strict-float32 KD inference across arbitrary (locus, rbp, cell) rows
    using precomputed `base_all`! Returns (delta_wui, kl_shift, aff_logit).
    """
    N = len(locus_idx)
    dwui = np.zeros(N, dtype=np.float32)
    kl_s = np.zeros(N, dtype=np.float32)
    aff_l = np.zeros(N, dtype=np.float32)

    # Split into eCLIP-126 rows and Core-CPA-10 rows
    m_ec = eclip_idx >= 0
    m_cp = (~m_ec) & (cpa_idx >= 0)

    for mask, is_ec in [(m_ec, True), (m_cp, False)]:
        pos = np.flatnonzero(mask)
        for i in range(0, len(pos), batch_size):
            sl = pos[i:i + batch_size]
            li = torch.from_numpy(locus_idx[sl]).long()
            b_sub = {k: v[li].to(DEVICE) for k, v in base_all.items()}
            vm = padded["valid_mask"][li].to(DEVICE)
            ww = padded["wui_w"][li].to(DEVICE)
            rl = padded["rbp_loc"][li].to(DEVICE)
            rw = padded["rbp_wid"][li].to(DEVICE)
            ci = torch.from_numpy(cell_id[sl]).long().to(DEVICE)
            if is_ec:
                ri = torch.from_numpy(eclip_idx[sl]).long().to(DEVICE)
                o = model.predict_eclip_kd(b_sub, rl, rw, vm, ww, ri, ci, use_res=use_res_eclip, res_drop_p=0.0)
            else:
                cp = torch.from_numpy(cpa_idx[sl]).long().to(DEVICE)
                o = model.predict_cpa_kd(
                    b_sub, padded["f_cis"][li].to(DEVICE), padded["f_cis_band"][li].to(DEVICE),
                    padded["bio"][li].to(DEVICE), rl, rw, vm, ww, cp, ci,
                )
            dwui[sl] = o["delta_wui"].float().cpu().numpy()
            kl_s[sl] = o["kl_shift"].float().cpu().numpy()
            aff_l[sl] = o["aff_logit"].float().cpu().numpy()
    return dwui, kl_s, aff_l


def summarize_kd_subgroup(
    dwui: np.ndarray,
    aff_logit: np.ndarray,
    is_aff: np.ndarray,
    direction: np.ndarray,
    signed_len: np.ndarray,
    row_mask: np.ndarray,
    match_aff_global: np.ndarray | None = None,
    match_ctrl_global: np.ndarray | None = None,
    strong_thr: float | None = None,
) -> dict:
    idx = np.flatnonzero(row_mask)
    y_aff = is_aff[idx]
    sc_aff = aff_logit[idx]
    sc_abs_dwui = np.abs(dwui[idx])
    aff_sub = idx[is_aff[idx] == 1]

    out = {
        "n_rows": int(len(idx)),
        "n_affected": int(len(aff_sub)),
        "unmatched_auroc_affhead": safe_auroc(y_aff, sc_aff),
        "unmatched_auroc_abs_dwui": safe_auroc(y_aff, sc_abs_dwui),
    }

    if len(aff_sub) >= 5:
        yp = dwui[aff_sub]
        yd = direction[aff_sub]
        ysl = signed_len[aff_sub]
        hits = int((np.sign(yp) == np.sign(yd)).sum())
        n_a = int(len(aff_sub))
        bp = float(binomtest(hits, n_a, 0.5, alternative="greater").pvalue)
        rho, sp_p = safe_spearman(ysl, yp)
        out["direction_all_aff"] = {
            "n": n_a, "hits": hits, "acc": round(hits / n_a, 4),
            "binom_p": bp, "rho": round(rho, 4), "spearman_p": sp_p,
        }
        # Shortening vs Lengthening balanced recall
        m_s, m_l = yd == -1, yd == 1
        out["short_recall"] = round(float((np.sign(yp[m_s]) == -1).mean()), 4) if m_s.sum() else None
        out["long_recall"] = round(float((np.sign(yp[m_l]) == 1).mean()), 4) if m_l.sum() else None
        if strong_thr is not None:
            ms = np.abs(ysl) >= strong_thr
            if ms.sum() >= 5:
                hs = int((np.sign(yp[ms]) == np.sign(yd[ms])).sum())
                ns = int(ms.sum())
                out[f"direction_strong_ge_{strong_thr}"] = {
                    "n": ns, "hits": hs, "acc": round(hs / ns, 4),
                    "binom_p": float(binomtest(hs, ns, 0.5, alternative="greater").pvalue),
                    "rho": round(safe_spearman(ysl[ms], yp[ms])[0], 4),
                }

    # Strict 1:1 (TPM, UTR_span, n_pas) covariate-matched AUROC + paired win-rate!
    if match_aff_global is not None and match_ctrl_global is not None and len(match_aff_global) >= 5:
        sa = aff_logit[match_aff_global]
        sc = aff_logit[match_ctrl_global]
        da = np.abs(dwui[match_aff_global])
        dc = np.abs(dwui[match_ctrl_global])
        n_p = int(len(match_aff_global))
        wins_h = int((sa > sc).sum())
        wins_d = int((da > dc).sum())
        y_m = np.concatenate([np.ones(n_p, dtype=np.int32), np.zeros(n_p, dtype=np.int32)])
        out["cov_matched_1to1"] = {
            "n_pairs": n_p,
            "auroc_affhead": safe_auroc(y_m, np.concatenate([sa, sc])),
            "paired_win_rate_affhead": round(wins_h / n_p, 4),
            "paired_binom_p_affhead": float(binomtest(wins_h, n_p, 0.5, alternative="greater").pvalue),
            "auroc_abs_dwui": safe_auroc(y_m, np.concatenate([da, dc])),
            "paired_win_rate_abs_dwui": round(wins_d / n_p, 4),
            "paired_binom_p_abs_dwui": float(binomtest(wins_d, n_p, 0.5, alternative="greater").pvalue),
        }
    return out


@torch.no_grad()
def evaluate_phase3_kd_suite(
    model: CausalAPAv2Interventional,
    base_all: dict[str, torch.Tensor],
    padded: dict[str, torch.Tensor],
    kd_npz: dict[str, np.ndarray],
    meta3: dict,
    split_id: int = 2,
) -> dict:
    """Comprehensive Gate-3 Causal KD evaluation across TREND-DB (1D, 2D, Core CPA) & LABRAT (1D, 2D)."""
    model.eval()
    rbp126 = meta3["rbp_126_names"]
    cpa10 = meta3["core_cpa_10_subunits"]
    res_all = {}

    for tag, strong_thr in [("trend", 1.0), ("labrat", 0.10)]:
        sp = kd_npz[f"{tag}_split"]
        is_h = kd_npz[f"{tag}_is_heldout_rbp"]
        ec = kd_npz[f"{tag}_eclip_idx"]
        cp = kd_npz[f"{tag}_cpa_idx"]
        li = kd_npz[f"{tag}_locus_idx"]
        cl = kd_npz[f"{tag}_cell_id"]
        ia = kd_npz[f"{tag}_is_affected"]
        dr = kd_npz[f"{tag}_direction"]
        sl = kd_npz[f"{tag}_signed_lengthening"]

        # Predict seen rows with use_res=True, and 2D UNSEEN rows strictly with use_res=False!
        dwui = np.zeros(len(li), dtype=np.float32)
        aff_l = np.zeros(len(li), dtype=np.float32)
        m_sp = sp == split_id
        for h_flag, use_r in [(False, True), (True, False)]:
            sub_m = m_sp & (is_h == h_flag)
            idx_s = np.flatnonzero(sub_m)
            if len(idx_s) == 0:
                continue
            d_s, _, a_s = predict_kd_rows_fast(
                model, base_all, padded,
                li[idx_s], ec[idx_s], cp[idx_s], cl[idx_s], use_res_eclip=use_r,
            )
            dwui[idx_s] = d_s
            aff_l[idx_s] = a_s

        # Also compute ZERO-SHOT-ONLY (use_res=False) on seen eCLIP rows to measure pure GTEx->KD transfer!
        m_seen_ec = m_sp & (~is_h) & (ec >= 0)
        idx_sec = np.flatnonzero(m_seen_ec)
        dwui_nores = np.zeros(len(li), dtype=np.float32)
        aff_nores = np.zeros(len(li), dtype=np.float32)
        if len(idx_sec) > 0:
            d_nr, _, a_nr = predict_kd_rows_fast(
                model, base_all, padded,
                li[idx_sec], ec[idx_sec], cp[idx_sec], cl[idx_sec], use_res_eclip=False,
            )
            dwui_nores[idx_sec] = d_nr
            aff_nores[idx_sec] = a_nr

        def _get_match(sname):
            if split_id != 2:
                return None, None
            ka, kc = f"{tag}_match_{sname}_aff", f"{tag}_match_{sname}_ctrl"
            if ka in kd_npz and kc in kd_npz:
                return kd_npz[ka], kd_npz[kc]
            return None, None

        sub_out = {}
        ma, mc = _get_match("seen_eclip")
        sub_out["1d_seen_eclip"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_seen_ec, ma, mc, strong_thr)
        sub_out["1d_seen_eclip_pure_gtex_shared_nores"] = summarize_kd_subgroup(dwui_nores, aff_nores, ia, dr, sl, m_seen_ec, ma, mc, strong_thr)

        m_unseen = m_sp & is_h & (ec >= 0)
        ma, mc = _get_match("unseen_2d_eclip")
        sub_out["2d_unseen_eclip_zeroshot"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_unseen, ma, mc, strong_thr)

        if tag == "trend":
            m_cpa10 = m_sp & (cp >= 0)
            ma, mc = _get_match("core_cpa_10")
            sub_out["1d_core_cpa_10_subunits"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_cpa10, ma, mc, strong_thr)

            # All 14 Core CPA subunits (10 non-eCLIP + CPSF6, CSTF2, CSTF2T, PABPN1)
            cpa4_ec = {rbp126.index(r) for r in ("CPSF6", "CSTF2", "CSTF2T", "PABPN1")}
            m_cpa14 = m_cpa10 | (m_sp & np.isin(ec, list(cpa4_ec)))
            ma, mc = _get_match("core_cpa_all14")
            sub_out["1d_core_cpa_all14"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_cpa14, ma, mc, strong_thr)

            # Per-subunit highlight on blind chr20-22 (NUDT21, CPSF6, CPSF1, CSTF3, FIP1L1, CSTF1, CPSF4)
            if split_id == 2:
                per_sub = {}
                for rname in ["NUDT21", "CPSF6", "CPSF1", "CSTF3", "FIP1L1", "CSTF1", "CPSF4", "CPSF3L"]:
                    if rname in cpa10:
                        rm = m_sp & (cp == cpa10.index(rname))
                    else:
                        rm = m_sp & (ec == rbp126.index(rname))
                    per_sub[rname] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, rm, None, None, strong_thr)
                sub_out["per_core_cpa_subunit"] = per_sub
                # Per-RBP on the 4 canonical 2D unseen TREND-DB RBPs
                per_h4 = {}
                for rname in ["KHSRP", "PTBP1", "U2AF1", "XRN2"]:
                    rm = m_sp & (ec == rbp126.index(rname))
                    per_h4[rname] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, rm, None, None, strong_thr)
                sub_out["per_2d_unseen_4rbp"] = per_h4
        else:
            m_cpa2 = m_sp & (cp >= 0)
            ma, mc = _get_match("core_cpa_2")
            sub_out["1d_core_cpa_2_subunits"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_cpa2, ma, mc, strong_thr)
            if split_id == 2:
                per_2d = {}
                for rname in ["TARDBP", "PTBP1", "RBFOX2", "MBNL1", "HNRNPC", "HNRNPK", "MATR3", "PUM1", "PCBP1", "XRN2", "KHSRP", "U2AF1"]:
                    rm = m_sp & (ec == rbp126.index(rname))
                    per_2d[rname] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, rm, None, None, strong_thr)
                sub_out["per_2d_unseen_highlight_rbps"] = per_2d

        res_all[tag] = sub_out
    return res_all


@torch.no_grad()
def evaluate_endogenous_nonregression(
    model: CausalAPAv2Endogenous,
    base_sub: dict[str, torch.Tensor],
    padded: dict[str, torch.Tensor],
    split_idx: np.ndarray,
    ps_wui_dense: np.ndarray,
    ps_pau_dense: np.ndarray,
    gtex_pdui_mat: np.ndarray,
    im_pdui_mat: np.ndarray,
    gtex_rbp_z_t: torch.Tensor,
    ps_to_gtex_t: torch.Tensor,
    wb_idx: int,
    meta2: dict,
    include_heldout_tissues: bool = True,
) -> dict:
    """Evaluates Phase 2 non-regression + [DIAG 1] 6-unseen GTEx tissue check (incl. Liver vs Spleen!)."""
    model.eval()
    vm = padded["valid_mask"][split_idx]
    wui_w = padded["wui_w"][split_idx]
    N_sub = len(split_idx)

    # Static PolyASite 2.0 v2
    ps_wui_sub = ps_wui_dense[split_idx]
    ps_pau_sub = ps_pau_dense[split_idx]
    ps_tissues = meta2["ps_tissues"]
    ps_held_set = set(meta2["ps_heldout_tissues"])
    pred_ps_wui = np.zeros((N_sub, len(ps_tissues)), dtype=np.float32)
    pred_ps_pau = np.zeros((N_sub, len(ps_tissues), MAX_K), dtype=np.float32)
    for ti, tname in enumerate(ps_tissues):
        tid_t = torch.tensor([ti], device=DEVICE)
        a_t, gl_t = model.get_ps_activity(tid_t, gtex_rbp_z_t, ps_to_gtex_t, use_delta=(tname not in ps_held_set))
        o_t = model.compose_state_logits(base_sub, vm, wui_w, a_t.cpu().expand(N_sub, -1), gl_t.cpu().expand(N_sub))
        pred_ps_wui[:, ti] = o_t["wui"].numpy()
        pred_ps_pau[:, ti, :] = o_t["probs"].numpy()

    obs_ok = ~np.isnan(ps_wui_sub)
    y_w_flat = ps_wui_sub[obs_ok]
    p_full_flat = pred_ps_wui[obs_ok]
    pau_t_l, pau_p_l, kl_l = [], [], []
    vm_np = vm.numpy()
    for li in range(N_sub):
        K = int(vm_np[li].sum())
        for ti in np.flatnonzero(obs_ok[li]):
            pt = ps_pau_sub[li, ti, :K]
            if pt.sum() < 0.9:
                continue
            pt = pt / pt.sum()
            pf = np.clip(pred_ps_pau[li, ti, :K], 1e-7, 1.0)
            pau_t_l.append(pt); pau_p_l.append(pf)
            kl_l.append(float(np.sum(pt * np.log(np.clip(pt, 1e-7, 1.0))) - np.sum(pt * np.log(pf))))
    static_full = {
        "wui_r": round(safe_pearson(y_w_flat, p_full_flat)[0], 4),
        "wui_rho": round(safe_spearman(y_w_flat, p_full_flat)[0], 4),
        "pau_r": round(safe_pearson(np.concatenate(pau_t_l), np.concatenate(pau_p_l))[0], 4),
        "mean_kl": round(float(np.mean(kl_l)), 4),
    }

    # NatComm 2023 Primary Immune Dynamic PDUI
    im_sub = im_pdui_mat[split_idx]
    a_im, gl_im = model.get_immune_activity(torch.arange(3, device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
    o_im = model.compose_state_logits(base_sub, vm, wui_w, a_im.cpu().unsqueeze(0).expand(N_sub, -1, -1), gl_im.cpu().unsqueeze(0).expand(N_sub, -1))
    pred_im = model.calibrate_wui_to_pdui(o_im["wui"], "immune").numpy()
    im_dyn = {
        "CD4_N_STIM_vs_CD4_NAIVE": eval_contrast_metrics(im_sub[:, 1] - im_sub[:, 0], pred_im[:, 1] - pred_im[:, 0]),
        "Naive_CD4T_vs_Naive_B": eval_contrast_metrics(im_sub[:, 0] - im_sub[:, 2], pred_im[:, 0] - pred_im[:, 2]),
        "CD4_N_STIM_vs_Naive_B": eval_contrast_metrics(im_sub[:, 1] - im_sub[:, 2], pred_im[:, 1] - pred_im[:, 2]),
    }

    # GTEx Seen & 2D Unseen 6 Held-Out Tissues (pure E(c), delta=0!)
    gtex_tissues = meta2["gtex_tissues"]
    g_t2i = {t: i for i, t in enumerate(gtex_tissues)}
    g_sub = gtex_pdui_mat[split_idx]
    a_gz, gl_gz = model.get_gtex_activity(gtex_rbp_z_t, tissue_ids=None, use_delta=False)
    o_gz = model.compose_state_logits(base_sub, vm, wui_w, a_gz.cpu().unsqueeze(0).expand(N_sub, -1, -1), gl_gz.cpu().unsqueeze(0).expand(N_sub, -1))
    pred_gz = model.calibrate_wui_to_pdui(o_gz["wui"], "gtex").numpy()

    # Seen GTEx demeaned rho (used for val early stopping — ZERO peeking at 6 heldout tissues!)
    seen_t_idx = [i for i, t in enumerate(gtex_tissues) if t not in set(meta2["gtex_heldout_6_tissues"])]
    yt_s, yp_s = g_sub[:, seen_t_idx], pred_gz[:, seen_t_idx]
    vs = ~np.isnan(yt_s)
    ys_dm, ps_dm = [], []
    for ri in np.flatnonzero(vs.sum(axis=1) >= 2):
        okc = vs[ri]
        ys_dm.append(yt_s[ri, okc] - yt_s[ri, okc].mean())
        ps_dm.append(yp_s[ri, okc] - yp_s[ri, okc].mean())
    seen44_zeroshot_rho = round(safe_spearman(np.concatenate(ys_dm), np.concatenate(ps_dm))[0], 4)

    out = {
        "static_polyasite2_full": static_full,
        "natcomm2023_immune_dynamic": im_dyn,
        "gtex_seen44_ec_only_demeaned_rho": seen44_zeroshot_rho,
    }

    if include_heldout_tissues:
        h_idx = [g_t2i[t] for t in meta2["gtex_heldout_6_tissues"]]
        yt_h, yp_h = g_sub[:, h_idx], pred_gz[:, h_idx]
        vh = ~np.isnan(yt_h)
        yt_dm, yp_dm = [], []
        for ri in np.flatnonzero(vh.sum(axis=1) >= 2):
            okc = vh[ri]
            yt_dm.append(yt_h[ri, okc] - yt_h[ri, okc].mean())
            yp_dm.append(yp_h[ri, okc] - yp_h[ri, okc].mean())
        u6_r, _ = safe_pearson(np.concatenate(yt_dm), np.concatenate(yp_dm))
        u6_rho, _ = safe_spearman(np.concatenate(yt_dm), np.concatenate(yp_dm))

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
        pairs_out = {}
        for tA, tB in held_pairs:
            iA, iB = g_t2i[tA], g_t2i[tB]
            pairs_out[f"{tA}_vs_{tB}"] = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_gz[:, iA] - pred_gz[:, iB])
        # Diagnostic check of predicted global_len(c) vs empirical mean PDUI for all 6 heldout tissues!
        gl_diag = {}
        for ht in meta2["gtex_heldout_6_tissues"]:
            hi = g_t2i[ht]
            gl_diag[ht] = {
                "emp_mean_pdui": round(float(np.nanmean(g_sub[:, hi])), 4),
                "pred_global_len": round(float(gl_gz[hi].item()), 4),
            }
        out["gtex_2d_unseen_6tissues_zeroshot"] = {
            "demeaned_6heldout_r": round(u6_r, 4),
            "demeaned_6heldout_rho": round(u6_rho, 4),
            "global_len_diagnostic": gl_diag,
            "pairs": pairs_out,
        }
    return out


@torch.no_grad()
def evaluate_zeroshot_clean_3aqtl_p1_vs_p2_vs_p3(
    p3_model: CausalAPAv2Interventional,
    p2_model: CausalAPAv2Endogenous,
    fcis_model: CisEncoderV2,
    rbp_model: RBPFoundationEncoder1024,
    qtl_dir: Path,
    pack_dir: Path,
    gtex_rbp_z_t: torch.Tensor,
    meta2: dict,
    wb_idx: int,
) -> dict:
    """
    Zero-Shot Transfer to `v2_clean` Human Immune 3'aQTLs (ZERO 3'aQTL Training Contact!).
    Strict a-priori physical_sign = +1.0 (ZERO post-hoc sign flipping!).
    Reports side-by-side: Phase 1 f_cis | Phase 2 Full | Phase 3 Term1+2 | Phase 3 Full | Phase 3 Causal (Δf_cis + ΔRBP)!
    """
    p3_model.eval()
    p2_model.eval()
    g_t2i = {t: i for i, t in enumerate(meta2["gtex_tissues"])}
    lcl_idx = g_t2i["Cells_EBV-transformed_lymphocytes"]

    def _get_states(m):
        ab, gb = m.get_immune_activity(torch.tensor([2], device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
        at, gt = m.get_immune_activity(torch.tensor([0], device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
        al, gl = m.get_gtex_activity(gtex_rbp_z_t[lcl_idx:lcl_idx + 1], tissue_ids=None, use_delta=False)
        return {"naive_b_lead": (ab, gb), "cd4t_lead": (at, gt), "lcl_lead": (al, gl)}

    st_p2 = _get_states(p2_model)
    st_p3 = _get_states(p3_model)

    def _m_vec(pred: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray]:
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
        return {"a_only_wins": a_only, "b_only_wins": b_only, "mcnemar_p": p}

    out_all = {}
    for tag, qfn, mode in [
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui"),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui"),
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas"),
    ]:
        df = pd.read_parquet(qtl_dir / qfn)
        with h5py.File(pack_dir / f"qtl_v2clean_{tag}_pack.h5", "r") as hf:
            r1024, a1024 = hf["ref_1024_u8"][:], hf["alt_1024_u8"][:]
            r205, a205 = hf["ref_205_u8"][:], hf["alt_205_u8"][:]
            bio_r, bio_a = hf["bio_ref"][:], hf["bio_alt"][:]
            geo_f, slices = hf["geo"][:], hf["slices"][:]

        fr = extract_frozen_backbone_features(fcis_model, rbp_model, r205, r1024, batch_size=256, label=f"{tag}_ref")
        fa = extract_frozen_backbone_features(fcis_model, rbp_model, a205, a1024, batch_size=256, label=f"{tag}_alt")
        coords, wui_w_f, zones = [], [], []
        for i in range(len(df)):
            coords.extend(json.loads(df.iloc[i]["pas_coords_json"]))
            wui_w_f.extend(json.loads(df.iloc[i]["wui_weights_json"]))
            wr, wa = json.loads(df.iloc[i]["ref_windows_json"]), json.loads(df.iloc[i]["alt_windows_json"])
            pos_l = [p for sr_, sa_ in zip(wr, wa) if sr_ != sa_ for p, (c1, c2) in enumerate(zip(sr_, sa_)) if c1 != c2]
            zones.append("Core_PAS_45_125" if any(45 <= p <= 125 for p in pos_l) else "Far_flank")
        coords = np.array(coords, dtype=np.int32)
        wui_w_f = np.array(wui_w_f, dtype=np.float32)
        zones = np.array(zones)

        pad_r = pad_loci_tensors(slices, fr, geo_f, bio_r, coords, wui_w_f)
        pad_a = pad_loci_tensors(slices, fa, geo_f, bio_a, coords, wui_w_f)
        idx_all = np.arange(len(df))
        vm, ww = pad_r["valid_mask"], pad_r["wui_w"]
        N = len(df)
        y = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)

        def _delta(pr_t, pa_t):
            if mode == "wui":
                return ((pa_t * ww).sum(dim=-1) - (pr_t * ww).sum(dim=-1)).numpy()
            k_arr = df["tx_pas_idx"].values.astype(np.int64)
            return (pa_t[np.arange(N), k_arr] - pr_t[np.arange(N), k_arr]).numpy()

        # P1 pure f_cis
        d_p1 = _delta(F.softmax(pad_r["f_cis"].masked_fill(~vm, -1e9), dim=-1), F.softmax(pad_a["f_cis"].masked_fill(~vm, -1e9), dim=-1))

        # P2 Full
        b2_r = compute_base_for_subset(p2_model, pad_r, idx_all)
        b2_a = compute_base_for_subset(p2_model, pad_a, idx_all)
        a2, g2 = st_p2[tag]
        o2_r = p2_model.compose_state_logits(b2_r, vm, ww, a2.cpu().expand(N, -1), g2.cpu().expand(N))
        o2_a = p2_model.compose_state_logits(b2_a, vm, ww, a2.cpu().expand(N, -1), g2.cpu().expand(N))
        d_p2 = _delta(o2_r["probs"], o2_a["probs"])

        # P3 Term1+2, P3 Full, and P3 Causal-Delta (static h_1kb fixed at ref, Δf_cis + Δgeo_kin + ΔRBP active!)
        b3_r = compute_base_for_subset(p3_model, pad_r, idx_all)
        b3_a = compute_base_for_subset(p3_model, pad_a, idx_all)
        pad_a_noh1k = dict(pad_a)
        pad_a_noh1k["h_1kb"] = pad_r["h_1kb"]
        b3_a_noh1k = compute_base_for_subset(p3_model, pad_a_noh1k, idx_all)

        a3, g3 = st_p3[tag]
        o3_12_r = p3_model.compose_state_logits(b3_r, vm, ww, a_rbp=None)
        o3_12_a = p3_model.compose_state_logits(b3_a, vm, ww, a_rbp=None)
        o3_f_r = p3_model.compose_state_logits(b3_r, vm, ww, a3.cpu().expand(N, -1), g3.cpu().expand(N))
        o3_f_a = p3_model.compose_state_logits(b3_a, vm, ww, a3.cpu().expand(N, -1), g3.cpu().expand(N))
        o3_nh_a = p3_model.compose_state_logits(b3_a_noh1k, vm, ww, a3.cpu().expand(N, -1), g3.cpu().expand(N))

        d_p3_12 = _delta(o3_12_r["probs"], o3_12_a["probs"])
        d_p3_full = _delta(o3_f_r["probs"], o3_f_a["probs"])
        d_p3_noh1k = _delta(o3_f_r["probs"], o3_nh_a["probs"])

        m_p1, h_p1 = _m_vec(d_p1, y)
        m_p2, h_p2 = _m_vec(d_p2, y)
        m_p3_12, _ = _m_vec(d_p3_12, y)
        m_p3, h_p3 = _m_vec(d_p3_full, y)
        m_p3_nh, h_p3_nh = _m_vec(d_p3_noh1k, y)

        cm, fm = zones == "Core_PAS_45_125", zones == "Far_flank"
        out_all[tag] = {
            "phase1_pure_fcis": m_p1,
            "phase2_full_immune_state": m_p2,
            "phase3_term12_geo": m_p3_12,
            "phase3_full_immune_state": m_p3,
            "phase3_causal_delta_ref_h1kb": m_p3_nh,
            "mcnemar_p3full_vs_p2full": _mcnemar(h_p3, h_p2),
            "mcnemar_p3full_vs_p1fcis": _mcnemar(h_p3, h_p1),
            "core_pas_45_125": {
                "n": int(cm.sum()),
                "p1_acc": round(float(h_p1[cm].mean()), 4),
                "p2_acc": round(float(h_p2[cm].mean()), 4),
                "p3_full_acc": round(float(h_p3[cm].mean()), 4),
                "p3_ref_h1kb_acc": round(float(h_p3_nh[cm].mean()), 4),
            },
            "far_flank_outside_45_125": {
                "n": int(fm.sum()),
                "p1_acc": round(float(h_p1[fm].mean()), 4) if fm.sum() else None,
                "p2_acc": round(float(h_p2[fm].mean()), 4) if fm.sum() else None,
                "p3_full_acc": round(float(h_p3[fm].mean()), 4) if fm.sum() else None,
                "p3_ref_h1kb_acc": round(float(h_p3_nh[fm].mean()), 4) if fm.sum() else None,
            },
        }
        print(
            f"  [3'aQTL {tag:<12s}] P1={m_p1['acc']*100:5.1f}% -> P2={m_p2['acc']*100:5.1f}% -> "
            f"P3 Full={m_p3['acc']*100:5.1f}% (ρ={m_p3['rho']:+.3f}, TopQ={m_p3['topq_acc']*100:5.1f}%) | "
            f"P3 ref_h1kb={m_p3_nh['acc']*100:5.1f}% | Core: {h_p2[cm].mean()*100:4.1f}%->{h_p3[cm].mean()*100:4.1f}% | "
            f"Far({int(fm.sum())}): {h_p1[fm].mean()*100:4.1f}%->{h_p3[fm].mean()*100:4.1f}%",
            flush=True,
        )
    return out_all


def main():
    t0 = time.time()
    torch.manual_seed(20261204)
    np.random.seed(20261204)

    print(f"=== [CausalAPA-v2 Phase 3: Pearl do(RBP_r=0) Causal Knockdown Anchoring | device={DEVICE}] ===", flush=True)
    p2_dir = WORK_DIR / "phase2_pack"
    p3_dir = WORK_DIR / "phase3_pack"
    qtl_dir = WORK_DIR / "v2_clean"
    out_dir = WORK_DIR / "phase3_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta2 = json.loads((p2_dir / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    meta3 = json.loads((p3_dir / "phase3_kd_meta.json").read_text(encoding="utf-8"))
    kd_npz = dict(np.load(p3_dir / "phase3_kd_pack.npz"))

    with h5py.File(p2_dir / "phase2_endogenous_loci.h5", "r") as hf:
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
    n_ps_t = len(meta2["ps_tissues"])
    n_gtex_t = len(meta2["gtex_tissues"])
    wb_idx = meta2["gtex_tissues"].index("Whole_Blood")
    rbp126 = meta2["rbp_126_names"]
    assert list(rbp126) == list(meta3["rbp_126_names"]), "RBP-126 ordering mismatch!"
    cpa_partner_idx = tuple(rbp126.index(r) for r in ("CPSF6", "CSTF2", "CSTF2T", "PABPN1"))
    heldout_20_idx = list(meta3["heldout_20_eclip_indices"])

    # Load frozen Phase 1 v2 CisEncoderV2 & frozen 1,024-nt RBPFoundationEncoder1024
    ck_fc = torch.load(WORK_DIR / "backbones" / "causal_apa_v2_fcis_v2_best_ema.pt", map_location=DEVICE, weights_only=False)
    fcis_frozen = CisEncoderV2(**ck_fc["config"]).to(DEVICE).float().eval()
    fcis_frozen.load_state_dict(ck_fc["model_state_dict"], strict=True)
    for p in fcis_frozen.parameters():
        p.requires_grad_(False)

    ck_rbp = torch.load(WORK_DIR / "backbones" / "rbp126_v3_1024nt_backbone.pt", map_location=DEVICE, weights_only=False)
    rbp_frozen = RBPFoundationEncoder1024(n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])).to(DEVICE).float().eval()
    rbp_frozen.load_state_dict(ck_rbp["model"], strict=True)
    for p in rbp_frozen.parameters():
        p.requires_grad_(False)
    assert list(ck_rbp["rbps"]) == list(rbp126)

    feats = extract_frozen_backbone_features(fcis_frozen, rbp_frozen, u205, u1024, batch_size=256, label="endogenous_51k")
    del u205, u1024
    gc.collect()
    padded = pad_loci_tensors(slices, feats, geo_flat, bio_flat, coords_flat, wui_w_flat)
    del feats, geo_flat, bio_flat, coords_flat, wui_w_flat
    gc.collect()

    ps_wui_dense = np.full((N_loci, n_ps_t), np.nan, dtype=np.float32)
    ps_tpm_dense = np.zeros((N_loci, n_ps_t), dtype=np.float32)
    ps_pau_dense = np.zeros((N_loci, n_ps_t, MAX_K), dtype=np.float32)
    ps_wui_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_wui
    ps_tpm_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_tpm
    ps_pau_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_pau

    tr_idx = np.flatnonzero(locus_split == 0)
    va_idx = np.flatnonzero(locus_split == 1)
    te_idx = np.flatnonzero(locus_split == 2)
    ps_train_tissues = np.flatnonzero(~ps_is_heldout)
    gtex_train_tissues = np.flatnonzero(~gtex_is_heldout)

    gtex_rbp_z_t = torch.from_numpy(gtex_rbp_z).to(DEVICE)
    ps_to_gtex_t = torch.from_numpy(ps_to_gtex_idx).to(DEVICE)
    ps_tr_t_tensor = torch.from_numpy(ps_train_tissues).long().to(DEVICE)
    gtex_tr_t_tensor = torch.from_numpy(gtex_train_tissues).long().to(DEVICE)
    im_ids_tensor = torch.arange(3, device=DEVICE)
    # [DIAG 1] Organ-group balanced weights over the 44 seen GTEx tissues!
    gtex_organ_w = compute_organ_balanced_gtex_weights(meta2["gtex_tissues"], gtex_train_tissues).to(DEVICE)  # (44,)

    # Load Phase 2 EMA checkpoint for BOTH warm-start AND apples-to-apples Phase 2 baseline comparison!
    ck_p2 = torch.load(WORK_DIR / "backbones" / "causal_apa_v2_phase2_best_ema.pt", map_location=DEVICE, weights_only=False)
    p2_baseline = CausalAPAv2Endogenous(**ck_p2["config"]).to(DEVICE).float().eval()
    p2_baseline.load_state_dict(ck_p2["model_state_dict"], strict=True)

    model_cfg = {
        **ck_p2["config"],
        "n_kd_cells": 3,
        "n_core_cpa": len(meta3["core_cpa_10_subunits"]),
        "cpa_partner_indices": cpa_partner_idx,
    }
    model = CausalAPAv2Interventional(**model_cfg).to(DEVICE).float()
    missing_k, unexpected_k = model.load_state_dict(ck_p2["model_state_dict"], strict=False)
    assert len(unexpected_k) == 0, f"Unexpected keys when warm-starting from Phase 2: {unexpected_k}"
    print(f"  Warm-started CausalAPAv2Interventional ({model.count_parameters():,} params) from Phase 2 EMA ep={ck_p2['best_epoch']} (new KD param tensors={len(missing_k)})", flush=True)

    # Evaluate Phase 2 Untrained-on-KD Zero-Shot Baseline on blind chr20-22 BEFORE Phase 3 training!
    p2_as_p3 = copy.deepcopy(model).eval()
    all_idx = np.arange(N_loci)
    base_all_p2 = compute_base_for_subset(p2_as_p3, padded, all_idx)
    p2_kd_baseline_test = evaluate_phase3_kd_suite(p2_as_p3, base_all_p2, padded, kd_npz, meta3, split_id=2)
    del p2_as_p3, base_all_p2
    print(
        f"  [Phase 2 Zero-KD Baseline chr20-22] "
        f"TREND seen dir={p2_kd_baseline_test['trend']['1d_seen_eclip']['direction_all_aff']['acc']*100:.1f}% "
        f"unseen2D dir={p2_kd_baseline_test['trend']['2d_unseen_eclip_zeroshot']['direction_all_aff']['acc']*100:.1f}% | "
        f"LABRAT seen dir={p2_kd_baseline_test['labrat']['1d_seen_eclip']['direction_all_aff']['acc']*100:.1f}% "
        f"unseen2D dir={p2_kd_baseline_test['labrat']['2d_unseen_eclip_zeroshot']['direction_all_aff']['acc']*100:.1f}%",
        flush=True,
    )

    # Build strict chr1-17 paired KD samplers (ZERO heldout-20 RBPs, ZERO val/test genes!)
    tr_ec_sampler = PairedKDSampler(
        kd_npz["trend_locus_idx"], kd_npz["trend_eclip_idx"], kd_npz["trend_cell_id"],
        kd_npz["trend_is_affected"], kd_npz["trend_direction"], kd_npz["trend_signed_lengthening"],
        (kd_npz["trend_split"] == 0) & (~kd_npz["trend_is_heldout_rbp"]) & (kd_npz["trend_eclip_idx"] >= 0),
    )
    tr_cpa_sampler = PairedKDSampler(
        kd_npz["trend_locus_idx"], kd_npz["trend_cpa_idx"], kd_npz["trend_cell_id"],
        kd_npz["trend_is_affected"], kd_npz["trend_direction"], kd_npz["trend_signed_lengthening"],
        (kd_npz["trend_split"] == 0) & (kd_npz["trend_cpa_idx"] >= 0),
    )
    lb_ec_sampler = PairedKDSampler(
        kd_npz["labrat_locus_idx"], kd_npz["labrat_eclip_idx"], kd_npz["labrat_cell_id"],
        kd_npz["labrat_is_affected"], kd_npz["labrat_direction"], kd_npz["labrat_signed_lengthening"],
        (kd_npz["labrat_split"] == 0) & (~kd_npz["labrat_is_heldout_rbp"]) & (kd_npz["labrat_eclip_idx"] >= 0),
    )
    lb_cpa_sampler = PairedKDSampler(
        kd_npz["labrat_locus_idx"], kd_npz["labrat_cpa_idx"], kd_npz["labrat_cell_id"],
        kd_npz["labrat_is_affected"], kd_npz["labrat_direction"], kd_npz["labrat_signed_lengthening"],
        (kd_npz["labrat_split"] == 0) & (kd_npz["labrat_cpa_idx"] >= 0),
    )
    print(
        f"  Paired chr1-17 KD Samplers (ZERO heldout-20 RBPs): "
        f"TREND_eCLIP={len(tr_ec_sampler.aff_pos):,} | TREND_CPA10={len(tr_cpa_sampler.aff_pos):,} | "
        f"LABRAT_eCLIP={len(lb_ec_sampler.aff_pos):,} | LABRAT_CPA2={len(lb_cpa_sampler.aff_pos):,}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Differential LR: gentle fine-tune on converged endogenous geometry trunk, full LR on RBP & causal KD operators!
    trunk_prefixes = ("theta_cis", "ctx_1kb", "geo_in", "geo_blocks", "geo_head", "cal_")
    trunk_params, causal_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(trunk_prefixes):
            trunk_params.append(p)
        else:
            causal_params.append(p)

    EPOCHS = int(os.environ.get("PHASE3_EPOCHS", "45"))
    BATCH_SIZE = 128
    LR_TRUNK = 3.0e-4
    LR_CAUSAL = 1.8e-3
    MIN_LR_RATIO = 0.05
    EMA_DECAY = 0.990
    optimizer = torch.optim.AdamW([
        {"params": trunk_params, "lr": LR_TRUNK, "weight_decay": 1e-2},
        {"params": causal_params, "lr": LR_CAUSAL, "weight_decay": 5e-3},
    ])
    rng = np.random.default_rng(20261204)

    def _kd_pair_loss(pos_d: dict, neg_d: dict, is_eclip: bool, is_trend: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact causal KD supervision: direction BCE + magnitude SmoothL1 + within-RBP paired ranking!"""
        li_cat = np.concatenate([pos_d["locus_idx"], neg_d["locus_idx"]])
        r_cat = np.concatenate([pos_d["rbp_idx"], neg_d["rbp_idx"]])
        c_cat = np.concatenate([pos_d["cell_id"], neg_d["cell_id"]])
        n_p = len(pos_d["locus_idx"])

        # Compute base terms ONLY once per unique locus in this KD mini-batch (2x faster!)
        uniq_li, inv = np.unique(li_cat, return_inverse=True)
        bu = slice_batch(padded, uniq_li)
        base_u = model.compute_locus_base_terms(
            bu["f_cis"], bu["f_cis_band"], bu["geo"], bu["bio"], bu["h_1kb"],
            bu["rbp_loc"], bu["rbp_wid"], bu["coords"], bu["valid_mask"],
        )
        inv_t = torch.from_numpy(inv).long().to(DEVICE)
        base_cat = {k: (v[inv_t] if v.ndim > 0 else v) for k, v in base_u.items()}
        rl_cat = bu["rbp_loc"][inv_t]
        rw_cat = bu["rbp_wid"][inv_t]
        vm_cat = bu["valid_mask"][inv_t]
        ww_cat = bu["wui_w"][inv_t]
        r_t = torch.from_numpy(r_cat).long().to(DEVICE)
        c_t = torch.from_numpy(c_cat).long().to(DEVICE)

        if is_eclip:
            out = model.predict_eclip_kd(base_cat, rl_cat, rw_cat, vm_cat, ww_cat, r_t, c_t, use_res=True, res_drop_p=0.50)
        else:
            out = model.predict_cpa_kd(
                base_cat, bu["f_cis"][inv_t], bu["f_cis_band"][inv_t], bu["bio"][inv_t],
                rl_cat, rw_cat, vm_cat, ww_cat, r_t, c_t,
            )

        dw_pos = out["delta_wui"][:n_p]
        dw_neg = out["delta_wui"][n_p:]
        af_pos = out["aff_logit"][:n_p]
        af_neg = out["aff_logit"][n_p:]

        y_dir = (torch.from_numpy(pos_d["direction"]).to(DEVICE) > 0).float()
        y_sl = torch.from_numpy(pos_d["signed_len"]).float().to(DEVICE)
        if is_trend:
            y_mag = torch.tanh(y_sl / 2.0)
            mag_sc = F.softplus(model.kd_trend_mag_raw)
        else:
            y_mag = y_sl.clamp(-0.6, 0.6)
            mag_sc = F.softplus(model.kd_labrat_mag_raw)

        dir_temp = F.softplus(model.kd_dir_temp_raw) + 2.0
        loss_dir = F.binary_cross_entropy_with_logits(dir_temp * dw_pos, y_dir)
        # Magnitude loss on affected + zero-anchoring on unaffected controls!
        loss_mag = F.smooth_l1_loss(mag_sc * dw_pos, y_mag, beta=0.05) + 0.35 * F.smooth_l1_loss(mag_sc * dw_neg, torch.zeros_like(dw_neg), beta=0.03)
        # Direct within-RBP pairwise ranking loss for covariate-deconfounded AUROC!
        loss_rank = F.softplus(-(af_pos - af_neg)).mean() + 0.25 * F.softplus(-((dw_pos.abs() - dw_neg.abs()) * 8.0)).mean()
        return loss_dir, loss_mag, loss_rank

    best_score = -1e9
    best_epoch = -1
    best_ckpt = out_dir / "causal_apa_v2_phase3_best_ema.pt"
    history = []

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        prog = (ep - 1) / max(EPOCHS - 1, 1)
        cos_f = MIN_LR_RATIO + 0.5 * (1.0 - MIN_LR_RATIO) * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = LR_TRUNK * cos_f
        optimizer.param_groups[1]["lr"] = LR_CAUSAL * cos_f

        acc_tot, acc_endog, acc_kd_dir, acc_kd_rank, acc_mono = 0.0, 0.0, 0.0, 0.0, 0.0
        n_steps = 0

        for i in range(0, len(perm), BATCH_SIZE):
            b_idx = perm[i:i + BATCH_SIZE]
            if len(b_idx) < 32:
                continue
            B = len(b_idx)
            b = slice_batch(padded, b_idx)
            optimizer.zero_grad(set_to_none=True)

            # ---- (1) Endogenous Replay (PolyASite 2.0 + Organ-Balanced GTEx + NatComm Immune) ----
            base = model.compute_locus_base_terms(
                b["f_cis"], b["f_cis_band"], b["geo"], b["bio"], b["h_1kb"],
                b["rbp_loc"], b["rbp_wid"], b["coords"], b["valid_mask"],
            )
            # PolyASite 2.0 (49 train tissues)
            a_ps, gl_ps = model.get_ps_activity(ps_tr_t_tensor, gtex_rbp_z_t, ps_to_gtex_t, use_delta=True)
            o_ps = model.compose_state_logits(base, b["valid_mask"], b["wui_w"], a_ps.unsqueeze(0).expand(B, -1, -1), gl_ps.unsqueeze(0).expand(B, -1))
            y_ps_w = torch.from_numpy(ps_wui_dense[b_idx][:, ps_train_tissues]).to(DEVICE)
            y_ps_tpm = torch.from_numpy(ps_tpm_dense[b_idx][:, ps_train_tissues]).to(DEVICE)
            y_ps_pau = torch.from_numpy(ps_pau_dense[b_idx][:, ps_train_tissues]).to(DEVICE)
            m_ps = ~torch.isnan(y_ps_w)
            mf_ps = m_ps.float()
            log_p_ps = F.log_softmax(o_ps["logits"], dim=-1)
            kl_bt = (y_ps_pau * (torch.log(y_ps_pau.clamp_min(1e-7)) - log_p_ps) * b["valid_mask"].unsqueeze(1).float()).sum(dim=-1)
            w_tpm = torch.log1p(y_ps_tpm.clamp_min(0.0)) * mf_ps
            loss_ps_kl = (kl_bt * w_tpm).sum() / w_tpm.sum().clamp_min(1.0)
            loss_ps_wui = (F.smooth_l1_loss(o_ps["wui"], torch.nan_to_num(y_ps_w, 0.0), reduction="none", beta=0.05) * mf_ps).sum() / mf_ps.sum().clamp_min(1.0)
            cnt_ps = mf_ps.sum(dim=-1, keepdim=True)
            has_dps = (cnt_ps >= 2.0).float()
            y_ps_0 = torch.nan_to_num(y_ps_w, 0.0) * mf_ps
            y_ps_dm = (y_ps_0 - y_ps_0.sum(dim=-1, keepdim=True) / cnt_ps.clamp_min(1.0)) * mf_ps * has_dps
            p_ps_dm = (o_ps["wui"] - (o_ps["wui"] * mf_ps).sum(dim=-1, keepdim=True) / cnt_ps.clamp_min(1.0)) * mf_ps * has_dps
            loss_ps_dyn = (F.smooth_l1_loss(p_ps_dm, y_ps_dm, reduction="none", beta=0.04) * mf_ps * has_dps).sum() / (mf_ps * has_dps).sum().clamp_min(1.0)

            # [DIAG 1 FIX] Organ-Group Balanced APAatlas GTEx (44 train tissues, 50% delta dropout!)
            a_gx, gl_gx = model.get_gtex_activity(gtex_rbp_z_t[gtex_tr_t_tensor], tissue_ids=gtex_tr_t_tensor, use_delta=True, delta_drop_p=0.50)
            o_gx = model.compose_state_logits(base, b["valid_mask"], b["wui_w"], a_gx.unsqueeze(0).expand(B, -1, -1), gl_gx.unsqueeze(0).expand(B, -1))
            p_gx = model.calibrate_wui_to_pdui(o_gx["wui"], "gtex")
            y_gx = torch.from_numpy(gtex_pdui_mat[b_idx][:, gtex_train_tissues]).to(DEVICE)
            m_gx = ~torch.isnan(y_gx)
            mf_gx = m_gx.float()
            ow_gx = mf_gx * gtex_organ_w.unsqueeze(0)  # (B, 44) organ-balanced mask weights!
            y_gx_0 = torch.nan_to_num(y_gx, 0.0) * mf_gx
            loss_gx_stat = (F.smooth_l1_loss(p_gx, y_gx_0, reduction="none", beta=0.05) * ow_gx).sum() / ow_gx.sum().clamp_min(1.0)
            w_sum_gx = ow_gx.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            has_dgx = (mf_gx.sum(dim=-1, keepdim=True) >= 2.0).float()
            y_gx_dm = (y_gx_0 - (y_gx_0 * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dgx
            p_gx_dm = (p_gx - (p_gx * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dgx
            loss_gx_dyn = (F.smooth_l1_loss(p_gx_dm, y_gx_dm, reduction="none", beta=0.04) * ow_gx * has_dgx).sum() / (ow_gx * has_dgx).sum().clamp_min(1.0)

            # NatComm 2023 Primary Immune
            a_im, gl_im = model.get_immune_activity(im_ids_tensor, gtex_rbp_z_t[wb_idx], use_delta=True)
            o_im = model.compose_state_logits(base, b["valid_mask"], b["wui_w"], a_im.unsqueeze(0).expand(B, -1, -1), gl_im.unsqueeze(0).expand(B, -1))
            p_im = model.calibrate_wui_to_pdui(o_im["wui"], "immune")
            y_im = torch.from_numpy(im_pdui_mat[b_idx]).to(DEVICE)
            m_im = ~torch.isnan(y_im)
            mf_im = m_im.float()
            y_im_0 = torch.nan_to_num(y_im, 0.0) * mf_im
            loss_im_stat = (F.smooth_l1_loss(p_im, y_im_0, reduction="none", beta=0.05) * mf_im).sum() / mf_im.sum().clamp_min(1.0)
            m_stim = (m_im[:, 1] & m_im[:, 0]).float()
            m_lin = (m_im[:, 0] & m_im[:, 2]).float()
            loss_im_dyn = 0.5 * (
                (F.smooth_l1_loss(p_im[:, 1] - p_im[:, 0], torch.nan_to_num(y_im[:, 1] - y_im[:, 0], 0.0), reduction="none", beta=0.04) * m_stim).sum() / m_stim.sum().clamp_min(1.0)
                + (F.smooth_l1_loss(p_im[:, 0] - p_im[:, 2], torch.nan_to_num(y_im[:, 0] - y_im[:, 2], 0.0), reduction="none", beta=0.04) * m_lin).sum() / m_lin.sum().clamp_min(1.0)
            )
            loss_endog = 0.8 * loss_ps_kl + 0.8 * loss_ps_wui + 4.0 * loss_ps_dyn + 0.5 * loss_gx_stat + 5.0 * loss_gx_dyn + 0.4 * loss_im_stat + 3.5 * loss_im_dyn

            # ---- (2) [DIAG 2 FIX] First-Principles Synthetic Counterfactual Cis-Monotonicity on chr1-17! ----
            B_m = min(32, B)
            vm_m = b["valid_mask"][:B_m]
            k_cnt = vm_m.long().sum(dim=-1)  # (B_m,)
            k_star = (torch.rand(B_m, device=DEVICE) * k_cnt.float()).long().clamp_min(0)
            sgn_m = torch.where(torch.rand(B_m, device=DEVICE) > 0.5, 1.0, -1.0)
            mag_m = 0.35 + 1.15 * torch.rand(B_m, device=DEVICE)
            delta_v = sgn_m * mag_m
            oh_k = F.one_hot(k_star, num_classes=MAX_K).float() * delta_v.unsqueeze(-1)
            base_p = model.compute_locus_base_terms(
                b["f_cis"][:B_m] + oh_k, b["f_cis_band"][:B_m] + oh_k,
                b["geo"][:B_m], b["bio"][:B_m], b["h_1kb"][:B_m],
                b["rbp_loc"][:B_m], b["rbp_wid"][:B_m], b["coords"][:B_m], vm_m,
            )
            s_orig = base["term1_cis"][:B_m] + base["term2_geo"][:B_m]
            s_pert = base_p["term1_cis"] + base_p["term2_geo"]
            vm_mf = vm_m.float()
            nv_m = vm_mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
            s_orig_rel = s_orig - (s_orig * vm_mf).sum(dim=-1, keepdim=True) / nv_m
            s_pert_rel = s_pert - (s_pert * vm_mf).sum(dim=-1, keepdim=True) / nv_m
            ar_m = torch.arange(B_m, device=DEVICE)
            actual_ds = s_pert_rel[ar_m, k_star] - s_orig_rel[ar_m, k_star]
            expected_cis = base_p["alpha_cis"] * delta_v * (1.0 - 1.0 / k_cnt.float().clamp_min(2.0))
            loss_mono = (F.relu(0.92 * expected_cis.abs() - sgn_m * actual_ds) ** 2).mean()

            # ---- (3) Pearl do(RBP_r = 0) Causal Knockdown Supervision (TREND-DB + Core CPA + LABRAT) ----
            p_te, n_te = tr_ec_sampler.sample_pairs(rng, 48)
            ld_te, lm_te, lr_te = _kd_pair_loss(p_te, n_te, is_eclip=True, is_trend=True)

            p_tc, n_tc = tr_cpa_sampler.sample_pairs(rng, 48)
            ld_tc, lm_tc, lr_tc = _kd_pair_loss(p_tc, n_tc, is_eclip=False, is_trend=True)

            p_le, n_le = lb_ec_sampler.sample_pairs(rng, 96)
            ld_le, lm_le, lr_le = _kd_pair_loss(p_le, n_le, is_eclip=True, is_trend=False)

            p_lc, n_lc = lb_cpa_sampler.sample_pairs(rng, 16)
            ld_lc, lm_lc, lr_lc = _kd_pair_loss(p_lc, n_lc, is_eclip=False, is_trend=False)

            loss_kd_dir = 0.30 * ld_te + 0.25 * ld_tc + 0.35 * ld_le + 0.10 * ld_lc
            loss_kd_mag = 0.30 * lm_te + 0.25 * lm_tc + 0.35 * lm_le + 0.10 * lm_lc
            loss_kd_rank = 0.30 * lr_te + 0.25 * lr_tc + 0.35 * lr_le + 0.10 * lr_lc

            total_loss = (
                loss_endog
                + 2.0 * loss_mono
                + 1.6 * loss_kd_dir
                + 2.5 * loss_kd_mag
                + 1.2 * loss_kd_rank
                + model.phase3_regularization_loss()
            )
            assert torch.isfinite(total_loss), f"Non-finite total_loss at ep={ep} step={n_steps}!"
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            # Hard guarantee: zero gradients/weights on heldout-20 RBP-specific KD residuals at every step!
            with torch.no_grad():
                model.kd_res_loc[heldout_20_idx] = 0.0
                model.kd_res_wid[heldout_20_idx] = 0.0
                model.kd_res_pos[heldout_20_idx] = 0.0
                model.kd_res_gl[heldout_20_idx] = 0.0
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(EMA_DECAY).add_(pc.data, alpha=1.0 - EMA_DECAY)

            acc_tot += float(total_loss.item())
            acc_endog += float(loss_endog.item())
            acc_kd_dir += float(loss_kd_dir.item())
            acc_kd_rank += float(loss_kd_rank.item())
            acc_mono += float(loss_mono.item())
            n_steps += 1

        if ep in (1, 5, 10, 15, 20, 25, 30, 35, 40, 45) or ep == EPOCHS:
            # Strict validation on chr18-19 ONLY, ZERO peeking at 6 heldout tissues or 20 heldout RBPs!
            base_all_val = compute_base_for_subset(ema_model, padded, all_idx)
            base_va = {k: v[va_idx] for k, v in base_all_val.items()}
            val_endog = evaluate_endogenous_nonregression(
                ema_model, base_va, padded, va_idx, ps_wui_dense, ps_pau_dense,
                gtex_pdui_mat, im_pdui_mat, gtex_rbp_z_t, ps_to_gtex_t, wb_idx, meta2,
                include_heldout_tissues=False,
            )
            val_kd = evaluate_phase3_kd_suite(ema_model, base_all_val, padded, kd_npz, meta3, split_id=1)
            del base_all_val

            v_wui = val_endog["static_polyasite2_full"]["wui_r"]
            v_g44 = val_endog["gtex_seen44_ec_only_demeaned_rho"]
            v_im = val_endog["natcomm2023_immune_dynamic"]["CD4_N_STIM_vs_CD4_NAIVE"].get("rho_all", 0.0)
            v_tr_d = val_kd["trend"]["1d_seen_eclip"]["direction_all_aff"]["acc"]
            v_cpa_d = val_kd["trend"]["1d_core_cpa_10_subunits"]["direction_all_aff"]["acc"]
            v_lb_d = val_kd["labrat"]["1d_seen_eclip"]["direction_all_aff"]["acc"]
            v_lb_auc = val_kd["labrat"]["1d_seen_eclip"]["unmatched_auroc_affhead"] or 0.5
            v_tr_auc = val_kd["trend"]["1d_seen_eclip"]["unmatched_auroc_affhead"] or 0.5

            sc = (
                0.20 * v_wui
                + 0.15 * max(0.0, v_g44)
                + 0.10 * max(0.0, v_im)
                + 0.15 * v_tr_d
                + 0.10 * v_cpa_d
                + 0.15 * v_lb_d
                + 0.15 * (0.5 * v_tr_auc + 0.5 * v_lb_auc)
            )
            imp = sc > best_score
            if imp:
                best_score = sc
                best_epoch = ep
                torch.save({
                    "model_class": "CausalAPAv2Interventional",
                    "model_state_dict": {k: v.float().cpu() for k, v in ema_model.state_dict().items()},
                    "config": model_cfg,
                    "rbp_126_names": rbp126,
                    "core_cpa_10_subunits": meta3["core_cpa_10_subunits"],
                    "heldout_20_unseen_rbps": meta3["heldout_20_unseen_rbps"],
                    "ps_tissues": meta2["ps_tissues"],
                    "gtex_tissues": meta2["gtex_tissues"],
                    "gtex_heldout_6_tissues": meta2["gtex_heldout_6_tissues"],
                    "immune_states": meta2["immune_states"],
                    "best_epoch": ep,
                    "best_val_score": round(sc, 5),
                    "n_parameters": model.count_parameters(),
                }, best_ckpt)

            print(
                f"  [Ep {ep:02d}/{EPOCHS}] tot={acc_tot/n_steps:.3f} (end={acc_endog/n_steps:.3f} kd_d={acc_kd_dir/n_steps:.3f} kd_r={acc_kd_rank/n_steps:.3f} mono={acc_mono/n_steps:.4f}) | "
                f"VAL(chr18-19 seen-only): WUI={v_wui:.4f} G44={v_g44:+.3f} TR_d={v_tr_d*100:4.1f}% CPA_d={v_cpa_d*100:4.1f}% LB_d={v_lb_d*100:4.1f}% AUC={0.5*(v_tr_auc+v_lb_auc):.3f} sel={sc:.4f} ({time.time()-ep_t0:.1f}s) {'*BEST*' if imp else ''}",
                flush=True,
            )
            history.append({
                "epoch": ep, "loss": round(acc_tot / n_steps, 4), "val_wui_r": v_wui,
                "val_g44_rho": v_g44, "val_trend_seen_dir": v_tr_d, "val_cpa10_dir": v_cpa_d,
                "val_labrat_seen_dir": v_lb_d, "val_kd_auc": round(0.5 * (v_tr_auc + v_lb_auc), 4),
                "val_sel": round(sc, 5),
            })

    # =========================================================================
    # FINAL GATE-3 BLIND TEST EVALUATION (chr20-22 + 2D Unseen RBPs + 2D Unseen Tissues + 3'aQTL)
    # =========================================================================
    ck_best = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
    best_model = CausalAPAv2Interventional(**ck_best["config"]).to(DEVICE).float().eval()
    best_model.load_state_dict(ck_best["model_state_dict"], strict=True)

    # Hard Zero-Leakage Assertion: heldout-20 RBP-specific residuals MUST BE IDENTICALLY ZERO!
    max_h_res = float(max(
        best_model.kd_res_loc[heldout_20_idx].abs().max().item(),
        best_model.kd_res_wid[heldout_20_idx].abs().max().item(),
        best_model.kd_res_pos[heldout_20_idx].abs().max().item(),
        best_model.kd_res_gl[heldout_20_idx].abs().max().item(),
    ))
    assert max_h_res == 0.0, f"LEAKAGE ERROR: heldout-20 KD residual non-zero ({max_h_res})!"
    print(f"\n=== [GATE-3 BLIND TEST (chr20-22, strict float32) | Best EMA ep={ck_best['best_epoch']} | heldout20_max_res={max_h_res}] ===", flush=True)

    base_all_best = compute_base_for_subset(best_model, padded, all_idx)
    p3_kd_test = evaluate_phase3_kd_suite(best_model, base_all_best, padded, kd_npz, meta3, split_id=2)

    print("\n--- [G3-1A/B/C] Blind chr20-22 Causal RBP Knockdown Summary (with 1:1 Covariate-Matched AUROC!) ---", flush=True)
    for tag in ("trend", "labrat"):
        for sname, m in p3_kd_test[tag].items():
            if not isinstance(m, dict) or "direction_all_aff" not in m:
                continue
            da = m["direction_all_aff"]
            cm = m.get("cov_matched_1to1", {})
            print(
                f"  {tag.upper():<6s} {sname:<34s}: Dir={da['acc']*100:5.1f}% ({da['hits']}/{da['n']}, p={da['binom_p']:.1e}, ρ={da['rho']:+.3f}) | "
                f"1:1 Matched({cm.get('n_pairs',0):3d}): AUROC={cm.get('auroc_affhead')} Win={cm.get('paired_win_rate_affhead',0)*100:4.1f}% (p={cm.get('paired_binom_p_affhead',1):.1e})",
                flush=True,
            )

    print("\n--- [G3-2] Blind chr20-22 Endogenous Non-Regression & [DIAG 1] 6 Held-Out GTEx Tissues ---", flush=True)
    base_te = {k: v[te_idx] for k, v in base_all_best.items()}
    p3_endog_test = evaluate_endogenous_nonregression(
        best_model, base_te, padded, te_idx, ps_wui_dense, ps_pau_dense,
        gtex_pdui_mat, im_pdui_mat, gtex_rbp_z_t, ps_to_gtex_t, wb_idx, meta2,
        include_heldout_tissues=True,
    )
    st = p3_endog_test["static_polyasite2_full"]
    im_s = p3_endog_test["natcomm2023_immune_dynamic"]["CD4_N_STIM_vs_CD4_NAIVE"]
    im_l = p3_endog_test["natcomm2023_immune_dynamic"]["Naive_CD4T_vs_Naive_B"]
    u6 = p3_endog_test["gtex_2d_unseen_6tissues_zeroshot"]
    ls = u6["pairs"]["Liver_vs_Spleen"]
    print(f"  Static PolyASite 2.0: WUI r={st['wui_r']:.4f} rho={st['wui_rho']:.4f} PAU r={st['pau_r']:.4f} KL={st['mean_kl']:.4f}", flush=True)
    print(f"  NatComm Immune: CD4Stim |Δ|>=0.10 Acc={im_s.get('ge010',{}).get('dir_acc',0)*100:.1f}% (ρ={im_s.get('rho_all',0):+.3f}) | NaiveT_vs_B Acc={im_l.get('ge010',{}).get('dir_acc',0)*100:.1f}%", flush=True)
    print(f"  2D 6-Heldout GTEx: demeaned r={u6['demeaned_6heldout_r']:+.4f} rho={u6['demeaned_6heldout_rho']:+.4f} | Liver_vs_Spleen rho={ls.get('rho_all',0):+.4f} |Δ|>=0.10 Acc={ls.get('ge010',{}).get('dir_acc',0)*100:.1f}%", flush=True)

    print("\n--- [G3-3] ZERO-SHOT TRANSFER TO v2_clean HUMAN IMMUNE 3'aQTLs (P1 vs P2 vs P3) ---", flush=True)
    qtl_cmp = evaluate_zeroshot_clean_3aqtl_p1_vs_p2_vs_p3(
        best_model, p2_baseline, fcis_frozen, rbp_frozen, qtl_dir, pack_dir=p2_dir,
        gtex_rbp_z_t=gtex_rbp_z_t, meta2=meta2, wb_idx=wb_idx,
    )

    # ---- [G3-4] Biophysical Interpretability Audit (NUDT21/CFIm25 UGUA+CPSF6 + Causal RBP Slopes!) ----
    cpa_feat_names = [
        "f_cis", "f_cis_band",
        "bio_CSE", "bio_up_TGTA", "bio_far_TGTA", "bio_DSE_T", "bio_DSE_GT", "bio_A_rich", "bio_up_GC", "bio_dn_GC",
        "rel_pos",
        "loc_CPSF6", "loc_CSTF2", "loc_CSTF2T", "loc_PABPN1",
        "wid_CPSF6", "wid_CSTF2", "wid_CSTF2T", "wid_PABPN1",
    ]
    cpa_interp = {}
    wf_np = best_model.cpa_feat_w.detach().cpu().numpy()
    wp_np = best_model.cpa_pos_w.detach().cpu().numpy()
    gl_np = best_model.cpa_global_len.detach().cpu().numpy()
    for mi, sname in enumerate(meta3["core_cpa_10_subunits"]):
        cpa_interp[sname] = {
            "global_len_kd": round(float(gl_np[mi]), 4),
            "top_feat_w": sorted(
                [(cpa_feat_names[j], round(float(wf_np[mi, j]), 4)) for j in range(len(cpa_feat_names))],
                key=lambda x: -abs(x[1]),
            )[:6],
            "top_pos_w": sorted(
                [(cpa_feat_names[j], round(float(wp_np[mi, j]), 4)) for j in range(len(cpa_feat_names))],
                key=lambda x: -abs(x[1]),
            )[:6],
        }

    gamma_np = best_model.gamma_rbp.detach().cpu().numpy()
    gl_rbp_np = best_model.global_len_gamma.detach().cpu().numpy()
    w_tot_np = (F.softplus(best_model.w_rbp_loc_raw) + F.softplus(best_model.w_rbp_wid_raw)).detach().cpu().numpy()
    eff_g = gamma_np * w_tot_np
    interp_out = {
        "alpha_cis_learned": round(float(F.softplus(best_model.theta_cis).item()), 4),
        "ctx_1kb_gate_learned": round(float(best_model.ctx_1kb_gate.item()), 4),
        "kd_gamma_scale": round(float(F.softplus(best_model.kd_gamma_scale_raw).item()), 4),
        "kd_gl_scale": round(float(F.softplus(best_model.kd_gl_scale_raw).item()), 4),
        "top_causal_gamma_pos": [(rbp126[j], round(float(eff_g[j]), 4)) for j in np.argsort(-eff_g)[:10]],
        "top_causal_gamma_neg": [(rbp126[j], round(float(eff_g[j]), 4)) for j in np.argsort(eff_g)[:10]],
        "top_causal_global_len_pos": [(rbp126[j], round(float(gl_rbp_np[j]), 4)) for j in np.argsort(-gl_rbp_np)[:10]],
        "top_causal_global_len_neg": [(rbp126[j], round(float(gl_rbp_np[j]), 4)) for j in np.argsort(gl_rbp_np)[:10]],
        "core_cpa_10_biophysical_weights": cpa_interp,
    }
    print(f"\n--- [G3-4] NUDT21 (CFIm25) Learned Biophysical Weights ---\n  {cpa_interp['NUDT21']}", flush=True)

    report = {
        "meta": {
            "phase": "Phase 3 (Pearl do(RBP_r=0) Causal Knockdown Anchoring + [DIAG 1/2] Fixes)",
            "trainable_params": int(model.count_parameters()),
            "best_epoch": int(ck_best["best_epoch"]),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "eval_dtype": "strict_float32",
            "post_hoc_sign_flipping": False,
            "pillar4_genes_excluded": int(meta2["n_pillar4_excluded"]),
            "heldout_20_unseen_rbps": meta3["heldout_20_unseen_rbps"],
            "heldout_20_max_residual_asserted": max_h_res,
            "gtex_6_heldout_tissues": meta2["gtex_heldout_6_tissues"],
            "elapsed_s": round(time.time() - t0, 1),
        },
        "training_history": history,
        "phase2_zero_kd_baseline_chr20_22": p2_kd_baseline_test,
        "gate3_1_causal_kd_chr20_22": p3_kd_test,
        "gate3_2_endogenous_nonregression_chr20_22": p3_endog_test,
        "gate3_3_zeroshot_v2clean_3aqtl_p1_vs_p2_vs_p3": qtl_cmp,
        "gate3_4_biophysical_interpretability": interp_out,
    }
    res_path = out_dir / "phase3_gate3_complete_results.json"
    res_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== PHASE 3 COMPLETE! Saved {res_path} & {best_ckpt} in {report['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
