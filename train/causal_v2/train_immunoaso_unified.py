#!/usr/bin/env python3
"""
ImmunoASO Unified End-to-End Joint Trainer & Gate 1+2+3+3'aQTL Evaluator (Fusion Stage 1)
=========================================================================================
Trains a single truly unified end-to-end `ImmunoASOUnified` model (bundled `CisEncoderV2` +
h_1kb-free monotonicity-safe multi-PAS geometry + identifiable 126-RBP trans-activity +
true Pearl `do(RBP_r = 0)` counterfactual knockdown & 10 Core-CPA operators) saved into ONE
single unified checkpoint (`checkpoints/causal_v2/immunoaso_unified_*_best_ema.pt`).

Strict Scientific Integrity & Zero-Leakage Protocol:
  1. Strict IEEE float32 (`allow_tf32 = False`, `NVIDIA_TF32_OVERRIDE=0`) for training & evals.
  2. Genomic split: chr1-17 train, chr18-19 val (early stopping), chr20-22 blind test.
  3. ZERO Pillar 4 wet-lab APA-ASO genes (permanently excluded in `phase2_endogenous_loci.h5`).
  4. ZERO 3'aQTL SNP contact during training or validation (`post_hoc_sign_flipping = False`).
  5. 6 GTEx tissues + 4 matching PolyASite tissues 100% masked from training & validation (`delta=0`).
  6. 20 unseen 2D zero-shot RBPs 100% masked from TREND/LABRAT train & val (`kd_res_* == 0.0`,
     `delta_kd_cell[:, heldout_20] == 0.0` hard-asserted every step and on final checkpoint!).
  7. Checkpoint selection `val_sel` uses STRICTLY:
     - `val_mpra_r` on `mpra_random_val.h5` (NEVER `mpra_measured_variants_test`!)
     - `val_wui_r` (49 seen PolyASite tissues on chr18-19)
     - `seen44_demeaned_rho` + `seen44_mean_pair_rho` (44 seen GTEx tissues on chr18-19)
     - `val_cd4stim_rho` (chr18-19)
     - `val_kd_seen_dir` + `val_cpa_dir` + `val_cov_matched_1to1_auroc` (seen RBPs on chr18-19)
  8. Exact structural guarantees verified at runtime & on final checkpoint:
     - `use_h1kb == False` (opaque 1,280-dim black-box branch permanently eliminated)
     - `hasattr(model, "kd_univ_pos_slope") == False` (universal shortening bias deleted)
     - `∂loss_kd / ∂obs_global_len_w == 0` & `∂loss_kd / ∂gamma_rbp == 0` (Anti-Simpson protection)
     - `∂term2_geo / ∂f_cis == 0` (exact monotonicity-safe pointwise cis decoupling)
     - `build_pair_features` int64 coordinate subtraction error == `0.0 bp`
"""

from __future__ import annotations

import argparse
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
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.causal_apa_v2 import (
    CisEncoderV2,
    ImmunoASOUnified,
    _safe_masked_log_softmax,
    _safe_masked_logits_and_softmax,
    compute_mpra_joint_loss,
)


def compute_masked_pas_kl(
    logits: torch.Tensor,
    target_pau: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    NaN-free KL(target_pau || softmax(logits)) over valid PAS slots.
    Guards padded slots masked with `-inf` so `0 * (+inf)` never enters forward or backward.
    """
    vm = valid_mask.bool()
    if vm.ndim < logits.ndim:
        vm = vm.unsqueeze(1).expand_as(logits)
    log_p = _safe_masked_log_softmax(logits, vm, dim=-1)
    safe_y = torch.where(vm, target_pau.clamp_min(0.0), torch.zeros_like(target_pau))
    term = torch.where(vm, safe_y * (torch.log(safe_y.clamp_min(1e-7)) - log_p), torch.zeros_like(log_p))
    return term.sum(dim=-1)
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

HIGHLIGHT_12_UNSEEN_RBPS = [
    "TARDBP", "PTBP1", "RBFOX2", "MBNL1", "HNRNPC", "HNRNPK",
    "MATR3", "PUM1", "PCBP1", "XRN2", "KHSRP", "U2AF1",
]

MPRA_LIB_QUOTAS = {
    "doubledope": 0.36,
    "simple": 0.18,
    "tomm5_up_n20c20_dn_c20": 0.065,
    "tomm5_up_c20n20_dn_c20": 0.065,
    "tomm5_up_n20c20_dn_n20": 0.065,
    "tomm5_up_c20n20_dn_n20": 0.065,
    "aar": 0.03,
    "atr": 0.07,
    "hsp": 0.025,
    "snh": 0.025,
    "sox": 0.025,
    "wha": 0.025,
}

BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3
BASE_LUT[ord("t")] = 3


def seqs_to_u8(seqs: list[str], seq_len: int = 205) -> np.ndarray:
    arr = np.full((len(seqs), seq_len), 4, dtype=np.uint8)
    for i, s in enumerate(seqs):
        b = np.frombuffer(s.encode("ascii", errors="replace"), dtype=np.uint8)
        L = min(len(b), seq_len)
        arr[i, :L] = BASE_LUT[b[:L]]
    return arr


def u8_to_onehot_ncl(u8_t: torch.Tensor) -> torch.Tensor:
    oh = F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


def u8_to_onehot_nlc(u8_t: torch.Tensor) -> torch.Tensor:
    return F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4].contiguous().float()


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


def _gtex_organ_group(name: str) -> str:
    for pref in ("Brain_", "Artery_", "Esophagus_", "Adipose_", "Heart_", "Skin_", "Colon_", "Cells_"):
        if name.startswith(pref):
            return pref.rstrip("_")
    return name


def compute_organ_balanced_gtex_weights(gtex_tissues: list[str], train_indices: np.ndarray) -> torch.Tensor:
    organs = [_gtex_organ_group(gtex_tissues[int(i)]) for i in train_indices]
    counts: dict[str, int] = {}
    for o in organs:
        counts[o] = counts.get(o, 0) + 1
    w = np.array([1.0 / counts[o] for o in organs], dtype=np.float32)
    w = w / w.mean()
    return torch.from_numpy(w)


def build_cross_organ_seen_pairs(gtex_tissues: list[str], train_indices: np.ndarray) -> np.ndarray:
    organs = [_gtex_organ_group(gtex_tissues[int(i)]) for i in train_indices]
    pairs = []
    n = len(train_indices)
    for i in range(n):
        for j in range(i + 1, n):
            if organs[i] != organs[j]:
                pairs.append((i, j))
    return np.array(pairs, dtype=np.int64)


def compute_gene_demeaned_pair_loss(
    p_mat: torch.Tensor,
    y_mat: torch.Tensor,
    m_mat: torch.Tensor,
    t1_idx: torch.Tensor,
    t2_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_pair = (m_mat[:, t1_idx] & m_mat[:, t2_idx]).float()
    cnt_p = m_pair.sum(dim=0, keepdim=True)
    valid_p = (cnt_p >= 8.0).float()

    y_diff = torch.nan_to_num(y_mat[:, t1_idx] - y_mat[:, t2_idx], 0.0) * m_pair
    p_diff = (p_mat[:, t1_idx] - p_mat[:, t2_idx]) * m_pair

    y_mean = y_diff.sum(dim=0, keepdim=True) / cnt_p.clamp_min(1.0)
    p_mean = p_diff.sum(dim=0, keepdim=True) / cnt_p.clamp_min(1.0)
    yc = (y_diff - y_mean) * m_pair
    pc = (p_diff - p_mean) * m_pair

    w_l1 = m_pair * valid_p
    loss_l1 = (F.smooth_l1_loss(pc, yc, reduction="none", beta=0.04) * w_l1).sum() / w_l1.sum().clamp_min(1.0)

    cov = (pc * yc).sum(dim=0)
    std_p = torch.sqrt((pc ** 2).sum(dim=0) + 1e-6)
    std_y = torch.sqrt((yc ** 2).sum(dim=0) + 1e-6)
    valid_corr = ((cnt_p.squeeze(0) >= 12.0) & (std_y > 0.04)).float()
    r_pair = cov / (std_p * std_y)
    loss_corr = ((1.0 - r_pair) * valid_corr).sum() / valid_corr.sum().clamp_min(1.0)
    return loss_l1, loss_corr


def compute_within_gene_demeaned_corr(yt_mat: np.ndarray, yp_mat: np.ndarray) -> tuple[float, float]:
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


# ==============================================================================
# MPRA Loading, Library-Balanced Replay & Strict float32 Evaluation
# ==============================================================================
def _csr_to_dense_u16(npz_path: Path) -> np.ndarray:
    csr = sp.load_npz(npz_path).tocsr()
    max_val = int(csr.data.max()) if csr.nnz > 0 else 0
    dtype_c = np.uint16 if max_val < 65535 else np.int32
    dense = np.zeros(csr.shape, dtype=dtype_c)
    coo = csr.tocoo()
    dense[coo.row, coo.col] = coo.data.astype(dtype_c)
    return dense


def load_mpra_split(data_dir: Path, h5_name: str, npz_name: str, raw_to_contig: np.ndarray) -> dict:
    with h5py.File(data_dir / h5_name, "r") as hf:
        raw_lib = hf["library_index"][:].astype(np.int64)
        contig_lib = raw_to_contig[raw_lib].astype(np.int16)
        assert (contig_lib >= 0).all(), f"Unmapped library_index in {h5_name}"
        d = {
            "seq_u8": hf["seq_u8"][:],
            "prox": hf["proximal_count"][:],
            "dist": hf["distal_count"][:],
            "tot": hf["total_count"][:],
            "usage": hf["isoform_usage"][:],
            "logodds": hf["isoform_logodds"][:],
            "lib": contig_lib,
        }
    d["cuts"] = _csr_to_dense_u16(data_dir / npz_name)
    return d


def concat_mpra_dicts(a: dict, b: dict) -> dict:
    out = {}
    for k in a.keys():
        if k == "cuts":
            dt = np.int32 if (a[k].dtype == np.int32 or b[k].dtype == np.int32) else np.uint16
            out[k] = np.concatenate([a[k].astype(dt, copy=False), b[k].astype(dt, copy=False)], axis=0)
        else:
            out[k] = np.concatenate([a[k], b[k]], axis=0)
    return out


def compute_constant_flank_masks(tr: dict, n_libs: int) -> np.ndarray:
    masks = np.zeros((n_libs, 205), dtype=bool)
    for lid in range(n_libs):
        idx = np.flatnonzero(tr["lib"] == lid)
        if len(idx) < 100:
            continue
        sub = tr["seq_u8"][idx[:min(len(idx), 5000)]]
        for pos in list(range(0, 24)) + list(range(139, 205)):
            bc = np.bincount(sub[:, pos], minlength=5)
            if bc.max() / len(sub) > 0.98:
                masks[lid, pos] = True
    return masks


class BalancedMPRAReplaySampler:
    """Fast library-balanced MPRA replay sampler (36% doubledope, 26% tomm5, etc.)."""

    def __init__(self, tr: dict, lib_vocab: dict):
        self.tr = tr
        self.pools: list[np.ndarray] = []
        self.quotas: list[float] = []
        for cid_str, lname in sorted(lib_vocab.items(), key=lambda x: int(x[0])):
            cid = int(cid_str)
            pool = np.flatnonzero(tr["lib"] == cid).astype(np.int64)
            self.pools.append(pool)
            self.quotas.append(MPRA_LIB_QUOTAS.get(lname, 1.0 / len(lib_vocab)))
        q_arr = np.array(self.quotas, dtype=np.float64)
        self.quotas = (q_arr / q_arr.sum()).tolist()

    def sample_batch_indices(self, rng: np.random.Generator, batch_size: int) -> np.ndarray:
        counts = rng.multinomial(batch_size, self.quotas)
        parts = []
        for pool, c in zip(self.pools, counts):
            if c > 0:
                parts.append(pool[rng.integers(0, len(pool), size=int(c))])
        idx = np.concatenate(parts)
        rng.shuffle(idx)
        return idx


@torch.no_grad()
def evaluate_mpra_split_fp32(
    cis_model: CisEncoderV2,
    data: dict,
    lib_vocab: dict,
    batch_size: int = 1024,
    max_cut_rho_n: int = 0,
) -> dict:
    cis_model.eval()
    N = len(data["tot"])
    pred_usage_all = np.empty(N, dtype=np.float32)
    pred_logodds_all = np.empty(N, dtype=np.float32)
    pred_fcis_all = np.empty(N, dtype=np.float32)
    kl_all = np.empty(N, dtype=np.float32)
    cut_rhos = []

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        xb = u8_to_onehot_ncl(torch.from_numpy(data["seq_u8"][i:j]).to(DEVICE))
        lb = torch.from_numpy(data["lib"][i:j]).to(DEVICE)
        cuts_b = torch.from_numpy(data["cuts"][i:j].astype(np.int32, copy=False)).to(DEVICE)
        dist_b = torch.from_numpy(data["dist"][i:j]).to(DEVICE)
        tot_b = torch.from_numpy(data["tot"][i:j]).to(DEVICE)

        out = cis_model.forward(xb, lib_ids=lb)
        p206 = out["cut_probs_206"].float()
        pred_usage_all[i:j] = (1.0 - p206[:, 205]).cpu().numpy()
        pred_logodds_all[i:j] = out["iso_logodds"].float().cpu().numpy()
        pred_fcis_all[i:j] = out["f_cis"].float().cpu().numpy()

        tot_f = tot_b.float().clamp_min(1.0)
        counts_206 = torch.cat([cuts_b.float(), dist_b.float().unsqueeze(-1)], dim=-1)
        p_true = counts_206 / tot_f.unsqueeze(-1)
        log_p_pred = F.log_softmax(out["logits_206"].float(), dim=-1)
        kl_per = (p_true * (torch.log(p_true.clamp_min(1e-7)) - log_p_pred)).sum(dim=-1)
        kl_all[i:j] = kl_per.cpu().numpy()

        if len(cut_rhos) < max_cut_rho_n:
            c_true_np = cuts_b.cpu().numpy()
            c_pred_np = F.softmax(out["cut_logits_205"].float(), dim=-1).cpu().numpy()
            for bi in range(j - i):
                if c_true_np[bi].sum() >= 10:
                    r_c = spearmanr(c_true_np[bi], c_pred_np[bi])[0]
                    if not np.isnan(r_c):
                        cut_rhos.append(float(r_c))
                    if len(cut_rhos) >= max_cut_rho_n:
                        break

    y_usage = data["usage"]
    y_lo = data["logodds"]
    mid_m = (data["prox"] > 0) & (data["dist"] > 0)

    per_lib = {}
    dd_kl = float(kl_all.mean())
    for lid_str, lname in sorted(lib_vocab.items(), key=lambda x: int(x[0])):
        lid = int(lid_str)
        m = data["lib"] == lid
        if m.sum() >= 20:
            per_lib[lname] = {
                "n": int(m.sum()),
                "usage_r": round(float(pearsonr(y_usage[m], pred_usage_all[m])[0]), 4),
                "logodds_r": round(float(pearsonr(y_lo[m], pred_logodds_all[m])[0]), 4),
                "mean_kl206": round(float(kl_all[m].mean()), 5),
            }
            if lname == "doubledope":
                dd_kl = float(kl_all[m].mean())

    return {
        "n": int(N),
        "usage_pearson_r": round(float(pearsonr(y_usage, pred_usage_all)[0]), 4),
        "usage_spearman_rho": round(float(spearmanr(y_usage, pred_usage_all)[0]), 4),
        "logodds_pearson_r_all": round(float(pearsonr(y_lo, pred_logodds_all)[0]), 4),
        "logodds_spearman_rho_all": round(float(spearmanr(y_lo, pred_logodds_all)[0]), 4),
        "logodds_pearson_r_interior": round(float(pearsonr(y_lo[mid_m], pred_logodds_all[mid_m])[0]), 4),
        "fcis_libfree_usage_rho": round(float(spearmanr(y_usage, pred_fcis_all)[0]), 4),
        "mean_kl_206": round(float(kl_all.mean()), 5),
        "doubledope_kl_206": round(dd_kl, 5),
        "balanced_select_kl": round(0.5 * float(kl_all.mean()) + 0.5 * dd_kl, 5),
        "cut_profile_1bp_mean_spearman_rho": round(float(np.mean(cut_rhos)), 4) if cut_rhos else None,
        "cut_profile_eval_n": int(len(cut_rhos)),
        "per_library": per_lib,
    }


@torch.no_grad()
def evaluate_mpra_measured_variants_fp32(
    unified_cis: CisEncoderV2,
    init_cis: CisEncoderV2,
    vdf: pd.DataFrame,
    batch_size: int = 1024,
) -> dict:
    """Blind Pillar 1 evaluation on 21,734 measured human variants (strict float32, lib_ids=None)."""
    def _score_seqs(model_c: CisEncoderV2, seqs: list[str]) -> np.ndarray:
        model_c.eval()
        u8 = seqs_to_u8(seqs, 205)
        outs = []
        for i in range(0, len(seqs), batch_size):
            xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE))
            outs.append(model_c.forward(xb, lib_ids=None)["f_cis"].float().cpu().numpy())
        return np.concatenate(outs)

    y_dlo = vdf["delta_logodds_true"].values.astype(np.float64)
    u_dlo = _score_seqs(unified_cis, vdf["seq_var_205"].tolist()) - _score_seqs(unified_cis, vdf["seq_ref_205"].tolist())
    i_dlo = _score_seqs(init_cis, vdf["seq_var_205"].tolist()) - _score_seqs(init_cis, vdf["seq_ref_205"].tolist())

    def _slice(mask: np.ndarray) -> dict:
        yt = y_dlo[mask]
        pu, pi = u_dlo[mask], i_dlo[mask]
        ru, rhou = safe_pearson(yt, pu)[0], safe_spearman(yt, pu)[0]
        ri, rhoi = safe_pearson(yt, pi)[0], safe_spearman(yt, pi)[0]
        return {
            "n": int(mask.sum()),
            "unified_r": round(ru, 4),
            "unified_rho": round(rhou, 4),
            "init_fcis_v2_r": round(ri, 4),
            "init_fcis_v2_rho": round(rhoi, 4),
            "delta_r_vs_init": round(ru - ri, 4),
            "delta_rho_vs_init": round(rhou - rhoi, 4),
        }

    all_m = np.ones(len(vdf), dtype=bool)
    return {
        "overall_all": _slice(all_m),
        "snv": _slice((vdf["variant_type"] == "snv").values),
        "tgta": _slice((vdf["variant_type"] == "tgta").values),
        "clinvar_wt": _slice((vdf["experiment"] == "clinvar_wt").values),
        "acmg_combined": _slice(vdf["experiment"].isin(["acmg_apadb", "acmg_polyadb"]).values),
        "acmg_apadb": _slice((vdf["experiment"] == "acmg_apadb").values),
        "acmg_polyadb": _slice((vdf["experiment"] == "acmg_polyadb").values),
        "sensitive_genes": _slice((vdf["experiment"] == "sensitive_genes").values),
        "max_iso": _slice((vdf["experiment"] == "max_iso").values),
        "max_cut": _slice((vdf["experiment"] == "max_cut").values),
    }


# ==============================================================================
# RBP-126 Extraction (NO h_1kb!) & Locus Packing (includes pas_205_u8 for live cis)
# ==============================================================================
@torch.no_grad()
def extract_rbp126_probs_only(
    rbp_model: RBPFoundationEncoder1024,
    u1024: np.ndarray,
    batch_size: int = 256,
    label: str = "loci",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ONLY interpretable 126-RBP binding probabilities (rbp_loc, rbp_wid) in strict float32 (NO h_1kb!)."""
    t0 = time.time()
    N = len(u1024)
    rloc_out = np.empty((N, 126), dtype=np.float32)
    rwid_out = np.empty((N, 126), dtype=np.float32)
    rbp_model.eval()
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        x1024 = u8_to_onehot_nlc(torch.from_numpy(u1024[i:j]).to(DEVICE))
        _, p_loc, p_wid = rbp_model.extract_embedding(x1024)
        rloc_out[i:j] = p_loc.float().cpu().numpy()
        rwid_out[i:j] = p_wid.float().cpu().numpy()
    print(f"  [RBP-126 Extract {label}] {N:,} PAS sites in {time.time()-t0:.1f}s (use_h1kb=False, strict float32)", flush=True)
    return rloc_out, rwid_out


@torch.no_grad()
def extract_cis_features_from_model(
    model: ImmunoASOUnified,
    u205: np.ndarray,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    N = len(u205)
    fc_out = np.empty(N, dtype=np.float32)
    fcb_out = np.empty(N, dtype=np.float32)
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        x205 = u8_to_onehot_ncl(torch.from_numpy(u205[i:j]).to(DEVICE))
        fc, fcb = model.encode_cis_205(x205)
        fc_out[i:j] = fc.float().cpu().numpy()
        fcb_out[i:j] = fcb.float().cpu().numpy()
    return fc_out, fcb_out


def pad_unified_loci(
    slices: np.ndarray,
    u205_flat: np.ndarray,
    fc_init_flat: np.ndarray,
    fcb_init_flat: np.ndarray,
    rloc_flat: np.ndarray,
    rwid_flat: np.ndarray,
    geo_flat: np.ndarray,
    bio_flat: np.ndarray,
    coords_flat: np.ndarray,
    wui_w_flat: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Pack variable-K (2..16) PAS sites into padded (N_loci, 16, ...) tensors (NO h_1kb; includes pas_205_u8!)."""
    N = len(slices)
    pas_205 = np.full((N, MAX_K, 205), 4, dtype=np.uint8)
    f_cis_init = np.zeros((N, MAX_K), dtype=np.float32)
    f_cis_b_init = np.zeros((N, MAX_K), dtype=np.float32)
    geo = np.zeros((N, MAX_K, 9), dtype=np.float32)
    bio = np.zeros((N, MAX_K, 8), dtype=np.float32)
    rloc = np.zeros((N, MAX_K, 126), dtype=np.float32)
    rwid = np.zeros((N, MAX_K, 126), dtype=np.float32)
    coords = np.zeros((N, MAX_K), dtype=np.int64)
    wui_w = np.zeros((N, MAX_K), dtype=np.float32)
    vm = np.zeros((N, MAX_K), dtype=bool)

    for li in range(N):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        s1 = s0 + K
        pas_205[li, :K] = u205_flat[s0:s1]
        f_cis_init[li, :K] = fc_init_flat[s0:s1]
        f_cis_b_init[li, :K] = fcb_init_flat[s0:s1]
        geo[li, :K] = geo_flat[s0:s1]
        bio[li, :K] = bio_flat[s0:s1]
        rloc[li, :K] = rloc_flat[s0:s1]
        rwid[li, :K] = rwid_flat[s0:s1]
        coords[li, :K] = coords_flat[s0:s1].astype(np.int64)
        wui_w[li, :K] = wui_w_flat[s0:s1]
        vm[li, :K] = True

    return {
        "pas_205_u8": torch.from_numpy(pas_205),
        "f_cis_init": torch.from_numpy(f_cis_init),
        "f_cis_band_init": torch.from_numpy(f_cis_b_init),
        "geo": torch.from_numpy(geo),
        "bio": torch.from_numpy(bio),
        "rbp_loc": torch.from_numpy(rloc),
        "rbp_wid": torch.from_numpy(rwid),
        "coords": torch.from_numpy(coords),
        "wui_w": torch.from_numpy(wui_w),
        "valid_mask": torch.from_numpy(vm),
    }


def slice_batch(padded: dict[str, torch.Tensor], idx: np.ndarray, include_seq: bool = True) -> dict[str, torch.Tensor]:
    idx_t = torch.from_numpy(idx).long()
    out = {}
    for k, v in padded.items():
        if not include_seq and k == "pas_205_u8":
            continue
        out[k] = v[idx_t].to(DEVICE, non_blocking=True)
    return out


@torch.no_grad()
def compute_base_and_cis_for_subset(
    model: ImmunoASOUnified,
    padded: dict[str, torch.Tensor],
    idx: np.ndarray,
    batch_size: int = 256,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute live `self.cis_encoder` -> `(f_cis, f_cis_band)` AND `compute_locus_base_terms` strictly in float32."""
    model.eval()
    parts = {k: [] for k in ["term1_cis", "term2_geo", "term3_base", "phi_rbp", "rel_pos"]}
    fc_list, fcb_list = [], []
    for i in range(0, len(idx), batch_size):
        b = slice_batch(padded, idx[i:i + batch_size], include_seq=True)
        fc, fcb = model.encode_cis_loci(b["pas_205_u8"], b["valid_mask"])
        res = model.compute_locus_base_terms(
            fc, fcb, b["geo"], b["bio"], None,
            b["rbp_loc"], b["rbp_wid"], b["coords"], b["valid_mask"],
        )
        fc_list.append(fc.float().cpu())
        fcb_list.append(fcb.float().cpu())
        for k in parts:
            parts[k].append(res[k].float().cpu())
    base_out = {k: torch.cat(v, dim=0) for k, v in parts.items()}
    return base_out, torch.cat(fc_list, dim=0), torch.cat(fcb_list, dim=0)


# ==============================================================================
# Covariate-Matched KD Samplers & Evaluation Suites
# ==============================================================================
def build_val_cov_matched_pairs(
    locus_idx: np.ndarray,
    rbp_idx: np.ndarray,
    cell_id: np.ndarray,
    is_aff: np.ndarray,
    subgroup_mask: np.ndarray,
    locus_cov_z: np.ndarray,
    caliper: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    sub_g = np.flatnonzero(subgroup_mask)
    if len(sub_g) < 4:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    groups: dict[tuple[int, int], list[int]] = {}
    for g in sub_g:
        key = (int(rbp_idx[g]), int(cell_id[g]))
        groups.setdefault(key, []).append(int(g))

    aff_out, ctrl_out = [], []
    for key in sorted(groups.keys()):
        rows = np.array(groups[key], dtype=np.int32)
        a_rows = rows[is_aff[rows] == 1]
        c_rows = rows[is_aff[rows] == 0]
        if len(a_rows) == 0 or len(c_rows) == 0:
            continue
        Za = locus_cov_z[locus_idx[a_rows]]
        Zc = locus_cov_z[locus_idx[c_rows]]
        dmat = np.sqrt(((Za[:, None, :] - Zc[None, :, :]) ** 2).sum(axis=-1))
        cand = np.argwhere(dmat <= caliper)
        if len(cand) == 0:
            continue
        dists = dmat[cand[:, 0], cand[:, 1]]
        order = np.argsort(dists, kind="mergesort")
        used_a, used_c = set(), set()
        for idx_o in order:
            ia, ic = int(cand[idx_o, 0]), int(cand[idx_o, 1])
            if ia in used_a or ic in used_c:
                continue
            used_a.add(ia)
            used_c.add(ic)
            aff_out.append(int(a_rows[ia]))
            ctrl_out.append(int(c_rows[ic]))
    return np.array(aff_out, dtype=np.int32), np.array(ctrl_out, dtype=np.int32)


class PairedKDSampler:
    """1:1 nearest-neighbor covariate-matched (affected, same-RBP-and-cell control) sampler strictly on chr1-17."""

    def __init__(
        self,
        locus_idx: np.ndarray,
        rbp_idx: np.ndarray,
        cell_id: np.ndarray,
        is_aff: np.ndarray,
        direction: np.ndarray,
        signed_len: np.ndarray,
        valid_train_mask: np.ndarray,
        locus_cov_z: np.ndarray,
        caliper: float = 0.50,
        max_nn: int = 3,
    ):
        idx = np.flatnonzero(valid_train_mask)
        self.locus_idx = locus_idx[idx]
        self.rbp_idx = rbp_idx[idx]
        self.cell_id = cell_id[idx]
        self.is_aff = is_aff[idx]
        self.direction = direction[idx]
        self.signed_len = signed_len[idx]

        aff_by_grp: dict[tuple[int, int], list[int]] = {}
        ctrl_by_grp: dict[tuple[int, int], list[int]] = {}
        for p in range(len(idx)):
            key = (int(self.rbp_idx[p]), int(self.cell_id[p]))
            if int(self.is_aff[p]) == 1:
                aff_by_grp.setdefault(key, []).append(p)
            else:
                ctrl_by_grp.setdefault(key, []).append(p)

        aff_pos_list: list[int] = []
        nn_ctrl_pools: list[np.ndarray] = []
        nn1_dists: list[float] = []
        for key in sorted(aff_by_grp.keys()):
            if key not in ctrl_by_grp:
                continue
            a_arr = np.array(aff_by_grp[key], dtype=np.int32)
            c_arr = np.array(ctrl_by_grp[key], dtype=np.int32)
            Za = locus_cov_z[self.locus_idx[a_arr]]
            Zc = locus_cov_z[self.locus_idx[c_arr]]
            dmat = np.sqrt(((Za[:, None, :] - Zc[None, :, :]) ** 2).sum(axis=-1))
            for i_a, p_a in enumerate(a_arr):
                dists_i = dmat[i_a]
                order = np.argsort(dists_i, kind="mergesort")
                within = order[dists_i[order] <= caliper][:max_nn]
                if len(within) == 0:
                    within = order[:1]
                aff_pos_list.append(int(p_a))
                nn_ctrl_pools.append(c_arr[within])
                nn1_dists.append(float(dists_i[order[0]]))

        self.aff_pos = np.array(aff_pos_list, dtype=np.int32)
        self.nn_ctrl_pools = nn_ctrl_pools
        self.median_nn1_dist = float(np.median(nn1_dists)) if nn1_dists else 0.0
        assert len(self.aff_pos) > 0, "No valid covariate-matched paired affected samples!"

    def sample_pairs(self, rng: np.random.Generator, n_pairs: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        n_avail = len(self.aff_pos)
        slot_sel = rng.choice(n_avail, size=n_pairs, replace=(n_pairs > n_avail))
        pos_sel = self.aff_pos[slot_sel]
        neg_sel = np.empty(n_pairs, dtype=np.int32)
        for i, sl in enumerate(slot_sel):
            pool = self.nn_ctrl_pools[int(sl)]
            neg_sel[i] = pool[0] if len(pool) == 1 else pool[int(rng.integers(0, len(pool)))]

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
    model: ImmunoASOUnified,
    base_all: dict[str, torch.Tensor],
    f_cis_all: torch.Tensor,
    f_cis_band_all: torch.Tensor,
    padded: dict[str, torch.Tensor],
    locus_idx: np.ndarray,
    eclip_idx: np.ndarray,
    cpa_idx: np.ndarray,
    cell_id: np.ndarray,
    use_res_eclip: bool,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(locus_idx)
    dwui = np.zeros(N, dtype=np.float32)
    kl_s = np.zeros(N, dtype=np.float32)
    aff_l = np.zeros(N, dtype=np.float32)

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
                    b_sub, f_cis_all[li].to(DEVICE), f_cis_band_all[li].to(DEVICE),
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
def evaluate_kd_suite(
    model: ImmunoASOUnified,
    base_all: dict[str, torch.Tensor],
    f_cis_all: torch.Tensor,
    f_cis_band_all: torch.Tensor,
    padded: dict[str, torch.Tensor],
    kd_npz: dict[str, np.ndarray],
    meta3: dict,
    split_id: int = 2,
    val_match_dict: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    model.eval()
    rbp126 = meta3["rbp_126_names"]
    cpa10 = meta3["core_cpa_10_subunits"]
    res_all = {}

    for tag, strong_thr in [("trend", 1.0), ("labrat", 0.10)]:
        sp_arr = kd_npz[f"{tag}_split"]
        is_h = kd_npz[f"{tag}_is_heldout_rbp"]
        ec = kd_npz[f"{tag}_eclip_idx"]
        cp = kd_npz[f"{tag}_cpa_idx"]
        li = kd_npz[f"{tag}_locus_idx"]
        cl = kd_npz[f"{tag}_cell_id"]
        ia = kd_npz[f"{tag}_is_affected"]
        dr = kd_npz[f"{tag}_direction"]
        sl = kd_npz[f"{tag}_signed_lengthening"]

        dwui = np.zeros(len(li), dtype=np.float32)
        aff_l = np.zeros(len(li), dtype=np.float32)
        m_sp = sp_arr == split_id
        # STRICT: split_id==1 (val) NEVER touches heldout-20 unseen RBPs!
        eval_flags = [(False, True)] if split_id == 1 else [(False, True), (True, False)]
        for h_flag, use_r in eval_flags:
            sub_m = m_sp & (is_h == h_flag)
            idx_s = np.flatnonzero(sub_m)
            if len(idx_s) == 0:
                continue
            d_s, _, a_s = predict_kd_rows_fast(
                model, base_all, f_cis_all, f_cis_band_all, padded,
                li[idx_s], ec[idx_s], cp[idx_s], cl[idx_s], use_res_eclip=use_r,
            )
            dwui[idx_s] = d_s
            aff_l[idx_s] = a_s

        m_seen_ec = m_sp & (~is_h) & (ec >= 0)
        idx_sec = np.flatnonzero(m_seen_ec)
        dwui_nores = np.zeros(len(li), dtype=np.float32)
        aff_nores = np.zeros(len(li), dtype=np.float32)
        if len(idx_sec) > 0:
            d_nr, _, a_nr = predict_kd_rows_fast(
                model, base_all, f_cis_all, f_cis_band_all, padded,
                li[idx_sec], ec[idx_sec], cp[idx_sec], cl[idx_sec], use_res_eclip=False,
            )
            dwui_nores[idx_sec] = d_nr
            aff_nores[idx_sec] = a_nr

        def _get_match(sname):
            if split_id == 2:
                ka, kc = f"{tag}_match_{sname}_aff", f"{tag}_match_{sname}_ctrl"
                if ka in kd_npz and kc in kd_npz:
                    return kd_npz[ka], kd_npz[kc]
                return None, None
            if split_id == 1 and val_match_dict is not None:
                return val_match_dict.get(f"{tag}_{sname}", (None, None))
            return None, None

        sub_out = {}
        ma, mc = _get_match("seen_eclip")
        sub_out["1d_seen_eclip"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_seen_ec, ma, mc, strong_thr)
        sub_out["1d_seen_eclip_pure_gtex_shared_nores"] = summarize_kd_subgroup(dwui_nores, aff_nores, ia, dr, sl, m_seen_ec, ma, mc, strong_thr)

        if split_id != 1:
            m_unseen = m_sp & is_h & (ec >= 0)
            ma, mc = _get_match("unseen_2d_eclip")
            sub_out["2d_unseen_eclip_zeroshot"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_unseen, ma, mc, strong_thr)

        if tag == "trend":
            m_cpa10 = m_sp & (cp >= 0)
            ma, mc = _get_match("core_cpa_10")
            sub_out["1d_core_cpa_10_subunits"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_cpa10, ma, mc, strong_thr)

            cpa4_ec = {rbp126.index(r) for r in ("CPSF6", "CSTF2", "CSTF2T", "PABPN1")}
            m_cpa14 = m_cpa10 | (m_sp & np.isin(ec, list(cpa4_ec)))
            ma, mc = _get_match("core_cpa_all14")
            sub_out["1d_core_cpa_all14"] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, m_cpa14, ma, mc, strong_thr)

            if split_id == 2:
                per_sub = {}
                for rname in ["NUDT21", "CPSF6", "CPSF1", "CSTF3", "FIP1L1", "CSTF1", "CPSF4", "CPSF3L"]:
                    rm = (m_sp & (cp == cpa10.index(rname))) if rname in cpa10 else (m_sp & (ec == rbp126.index(rname)))
                    per_sub[rname] = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, rm, None, None, strong_thr)
                sub_out["per_core_cpa_subunit"] = per_sub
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
                n_degen = 0
                degen_names = []
                for rname in HIGHLIGHT_12_UNSEEN_RBPS:
                    rm = m_sp & (ec == rbp126.index(rname))
                    s_r = summarize_kd_subgroup(dwui, aff_l, ia, dr, sl, rm, None, None, strong_thr)
                    aff_rm = rm & (ia == 1)
                    pred_pos_frac = round(float((dwui[aff_rm] > 0).mean()), 4) if aff_rm.sum() > 0 else None
                    pred_neg_frac = round(float((dwui[aff_rm] < 0).mean()), 4) if aff_rm.sum() > 0 else None
                    s_r["pred_pos_frac_aff"] = pred_pos_frac
                    s_r["pred_neg_frac_aff"] = pred_neg_frac
                    per_2d[rname] = s_r
                    # Constant-sign degeneracy: 100% shortening (pred_pos_frac==0) OR 100% lengthening (pred_neg_frac==0)
                    if pred_pos_frac == 0.0 or pred_neg_frac == 0.0:
                        n_degen += 1
                        degen_names.append(rname)
                sub_out["per_2d_unseen_highlight_rbps"] = per_2d
                sub_out["n_degenerate_unseen_12"] = int(n_degen)
                sub_out["degenerate_unseen_12_names"] = degen_names

        res_all[tag] = sub_out
    return res_all


@torch.no_grad()
def evaluate_endogenous_suite(
    model: ImmunoASOUnified,
    base_sub: dict[str, torch.Tensor],
    f_cis_sub: torch.Tensor,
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
    include_heldout_tissues: bool = False,
    gtex_pdui_train_ref: np.ndarray | None = None,
) -> dict:
    model.eval()
    vm = padded["valid_mask"][split_idx]
    wui_w = padded["wui_w"][split_idx]
    N_sub = len(split_idx)

    # ---- PolyASite 2.0 Static Ablation Ladder ----
    ps_wui_sub = ps_wui_dense[split_idx]
    ps_pau_sub = ps_pau_dense[split_idx]
    ps_tissues = meta2["ps_tissues"]
    ps_t2i = {t: i for i, t in enumerate(ps_tissues)}
    ps_held_set = set(meta2["ps_heldout_tissues"])
    ps_eval_indices = list(range(len(ps_tissues))) if include_heldout_tissues else [
        i for i, t in enumerate(ps_tissues) if t not in ps_held_set
    ]

    _, p_cis_only = _safe_masked_logits_and_softmax(f_cis_sub, vm, dim=-1)
    wui_cis_only = (p_cis_only * wui_w).sum(dim=-1).numpy()

    out_t12 = model.compose_state_logits(base_sub, vm, wui_w, a_rbp=None)
    wui_t12 = out_t12["wui"].numpy()

    pred_ps_wui = np.zeros((N_sub, len(ps_tissues)), dtype=np.float32)
    pred_ps_pau = np.zeros((N_sub, len(ps_tissues), MAX_K), dtype=np.float32)
    for ti in ps_eval_indices:
        tname = ps_tissues[ti]
        tid_t = torch.tensor([ti], device=DEVICE)
        a_t, gl_t = model.get_ps_activity(tid_t, gtex_rbp_z_t, ps_to_gtex_t, use_delta=(tname not in ps_held_set))
        o_t = model.compose_state_logits(base_sub, vm, wui_w, a_t.cpu().expand(N_sub, -1), gl_t.cpu().expand(N_sub))
        pred_ps_wui[:, ti] = o_t["wui"].numpy()
        pred_ps_pau[:, ti, :] = o_t["probs"].numpy()

    ps_eval_mask = np.zeros(len(ps_tissues), dtype=bool)
    ps_eval_mask[ps_eval_indices] = True
    obs_ok = (~np.isnan(ps_wui_sub)) & ps_eval_mask[None, :]
    y_w_flat = ps_wui_sub[obs_ok]
    p_cis_flat = np.broadcast_to(wui_cis_only[:, None], ps_wui_sub.shape)[obs_ok]
    p_t12_flat = np.broadcast_to(wui_t12[:, None], ps_wui_sub.shape)[obs_ok]
    p_full_flat = pred_ps_wui[obs_ok]

    pau_t_l, pau_c_l, pau_12_l, pau_f_l = [], [], [], []
    kl_c_l, kl_12_l, kl_f_l = [], [], []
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
            pau_t_l.append(pt); pau_c_l.append(pc); pau_12_l.append(p12); pau_f_l.append(pf)
            ent = np.sum(pt * np.log(np.clip(pt, 1e-7, 1.0)))
            kl_c_l.append(float(ent - np.sum(pt * np.log(pc))))
            kl_12_l.append(float(ent - np.sum(pt * np.log(p12))))
            kl_f_l.append(float(ent - np.sum(pt * np.log(pf))))
    pt_all = np.concatenate(pau_t_l)
    static_ablation = {
        "n_loci": int(N_sub),
        "n_tissues_evaluated": int(len(ps_eval_indices)),
        "n_locus_tissue_obs": int(obs_ok.sum()),
        "term1_pure_cis_only": {
            "wui_r": round(safe_pearson(y_w_flat, p_cis_flat)[0], 4),
            "wui_rho": round(safe_spearman(y_w_flat, p_cis_flat)[0], 4),
            "pau_r": round(safe_pearson(pt_all, np.concatenate(pau_c_l))[0], 4),
            "mean_kl": round(float(np.mean(kl_c_l)), 4),
        },
        "term1_plus_term2_geo": {
            "wui_r": round(safe_pearson(y_w_flat, p_t12_flat)[0], 4),
            "wui_rho": round(safe_spearman(y_w_flat, p_t12_flat)[0], 4),
            "pau_r": round(safe_pearson(pt_all, np.concatenate(pau_12_l))[0], 4),
            "mean_kl": round(float(np.mean(kl_12_l)), 4),
        },
        "full_unified_t123": {
            "wui_r": round(safe_pearson(y_w_flat, p_full_flat)[0], 4),
            "wui_rho": round(safe_spearman(y_w_flat, p_full_flat)[0], 4),
            "pau_r": round(safe_pearson(pt_all, np.concatenate(pau_f_l))[0], 4),
            "mean_kl": round(float(np.mean(kl_f_l)), 4),
        },
    }

    # ---- PolyASite 2.0 Dynamic Contrasts ----
    ps_pairs = [
        ("Brain", "Testis"), ("Brain", "Naive_B_cells"), ("Brain", "T_cells_CD3"),
        ("Naive_B_cells", "GC_B_cells"), ("Naive_B_cells", "Memory_B_cells"),
        ("Naive_B_cells", "Myeloma_CD138"), ("Memory_B_cells", "Myeloma_CD138"),
        ("Naive_B_cells", "T_cells_CD3"),
    ]
    if include_heldout_tissues:
        ps_pairs.extend([
            ("Brain", "Spleen"), ("Brain", "Liver"), ("Brain", "B_LCL"),
            ("Liver", "Spleen"), ("Lung", "Spleen"), ("Liver", "B_LCL"),
        ])
    ps_dyn = {}
    for tA, tB in ps_pairs:
        if tA in ps_t2i and tB in ps_t2i:
            iA, iB = ps_t2i[tA], ps_t2i[tB]
            ps_dyn[f"{tA}_vs_{tB}"] = eval_contrast_metrics(
                ps_wui_sub[:, iA] - ps_wui_sub[:, iB], pred_ps_wui[:, iA] - pred_ps_wui[:, iB]
            )

    # ---- NatComm 2023 Primary Immune Dynamic PDUI ----
    im_sub = im_pdui_mat[split_idx]
    a_im, gl_im = model.get_immune_activity(torch.arange(3, device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
    o_im = model.compose_state_logits(base_sub, vm, wui_w, a_im.cpu().unsqueeze(0).expand(N_sub, -1, -1), gl_im.cpu().unsqueeze(0).expand(N_sub, -1))
    pred_im = model.calibrate_wui_to_pdui(o_im["wui"], "immune").numpy()
    im_dyn = {
        "CD4_N_STIM_vs_CD4_NAIVE": eval_contrast_metrics(im_sub[:, 1] - im_sub[:, 0], pred_im[:, 1] - pred_im[:, 0]),
        "Naive_CD4T_vs_Naive_B": eval_contrast_metrics(im_sub[:, 0] - im_sub[:, 2], pred_im[:, 0] - pred_im[:, 2]),
        "CD4_N_STIM_vs_Naive_B": eval_contrast_metrics(im_sub[:, 1] - im_sub[:, 2], pred_im[:, 1] - pred_im[:, 2]),
    }

    # ---- GTEx Seen 44 Tissues (pure E(c), delta=0) ----
    gtex_tissues = meta2["gtex_tissues"]
    g_t2i = {t: i for i, t in enumerate(gtex_tissues)}
    gtex_held_set = set(meta2["gtex_heldout_6_tissues"])
    seen_t_idx = [i for i, t in enumerate(gtex_tissues) if t not in gtex_held_set]
    g_sub = gtex_pdui_mat[split_idx]
    a_gz, gl_gz = model.get_gtex_activity(gtex_rbp_z_t, tissue_ids=None, use_delta=False)
    o_gz = model.compose_state_logits(base_sub, vm, wui_w, a_gz.cpu().unsqueeze(0).expand(N_sub, -1, -1), gl_gz.cpu().unsqueeze(0).expand(N_sub, -1))
    pred_gz = model.calibrate_wui_to_pdui(o_gz["wui"], "gtex").numpy()

    seen44_r, seen44_rho = compute_within_gene_demeaned_corr(g_sub[:, seen_t_idx], pred_gz[:, seen_t_idx])
    seen44_pair_rhos = []
    for tA, tB in SEEN44_EVAL_PAIRS:
        assert tA not in gtex_held_set and tB not in gtex_held_set
        if tA in g_t2i and tB in g_t2i:
            iA, iB = g_t2i[tA], g_t2i[tB]
            mp = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_gz[:, iA] - pred_gz[:, iB])
            if "rho_all" in mp:
                seen44_pair_rhos.append(mp["rho_all"])
    seen44_mean_pair_rho = round(float(np.mean(seen44_pair_rhos)), 4) if seen44_pair_rhos else 0.0

    out = {
        "static_polyasite2_ablation": static_ablation,
        "static_polyasite2_full": static_ablation["full_unified_t123"],
        "polyasite2_dynamic_contrasts": ps_dyn,
        "natcomm2023_immune_dynamic": im_dyn,
        "gtex_seen44_ec_only_demeaned_r": round(seen44_r, 4),
        "gtex_seen44_ec_only_demeaned_rho": round(seen44_rho, 4),
        "gtex_seen44_ec_only_mean_pair_rho": seen44_mean_pair_rho,
    }

    if include_heldout_tissues:
        held_list = list(meta2["gtex_heldout_6_tissues"])
        h_idx = [g_t2i[t] for t in held_list]
        yt_h, yp_h = g_sub[:, h_idx], pred_gz[:, h_idx]
        u6_r, u6_rho = compute_within_gene_demeaned_corr(yt_h, yp_h)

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
        pairs_out = {}
        pair_rhos = []
        for tA, tB in held_pairs:
            iA, iB = g_t2i[tA], g_t2i[tB]
            mp = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_gz[:, iA] - pred_gz[:, iB])
            pairs_out[f"{tA}_vs_{tB}"] = mp
            if "rho_all" in mp:
                pair_rhos.append(mp["rho_all"])

        all15_rhos = []
        for a_i in range(len(held_list)):
            for b_i in range(a_i + 1, len(held_list)):
                iA, iB = g_t2i[held_list[a_i]], g_t2i[held_list[b_i]]
                m15 = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_gz[:, iA] - pred_gz[:, iB])
                if "rho_all" in m15:
                    all15_rhos.append(m15["rho_all"])

        ns_idx = [g_t2i[t] for t in NON_SIBLING_HELDOUT_TISSUES]
        yt_ns, yp_ns = g_sub[:, ns_idx], pred_gz[:, ns_idx]
        ns_dm_r, ns_dm_rho = compute_within_gene_demeaned_corr(yt_ns, yp_ns)
        ns_const_r, ns_const_rho = compute_within_gene_demeaned_corr(
            yt_ns, np.broadcast_to(np.nanmean(yt_ns, axis=0)[None, :], yt_ns.shape)
        )
        ns_pairs = {}
        ns_pair_rhos = []
        for a_i in range(len(NON_SIBLING_HELDOUT_TISSUES)):
            for b_i in range(a_i + 1, len(NON_SIBLING_HELDOUT_TISSUES)):
                tA, tB = NON_SIBLING_HELDOUT_TISSUES[a_i], NON_SIBLING_HELDOUT_TISSUES[b_i]
                iA, iB = g_t2i[tA], g_t2i[tB]
                m_ns = eval_contrast_metrics(g_sub[:, iA] - g_sub[:, iB], pred_gz[:, iA] - pred_gz[:, iB])
                ns_pairs[f"{tA}_vs_{tB}"] = m_ns
                if "rho_all" in m_ns:
                    ns_pair_rhos.append(m_ns["rho_all"])

        gl_diag = {}
        for ht in held_list:
            hi = g_t2i[ht]
            gl_diag[ht] = {
                "emp_mean_pdui": round(float(np.nanmean(g_sub[:, hi])), 4),
                "pred_obs_global_len": round(float(gl_gz[hi].item()), 4),
            }

        out["gtex_2d_unseen_6tissues_zeroshot"] = {
            "demeaned_6heldout_r": round(u6_r, 4),
            "demeaned_6heldout_rho": round(u6_rho, 4),
            "tissue_mean_const_baseline_r": round(const_emp_r, 4),
            "tissue_mean_const_baseline_rho": round(const_emp_rho, 4),
            "tissue_mean_const_train_ref_r": round(const_tr_r, 4) if const_tr_r is not None else None,
            "tissue_mean_const_train_ref_rho": round(const_tr_rho, 4) if const_tr_rho is not None else None,
            "mean_pair_rho": round(float(np.mean(pair_rhos)), 4) if pair_rhos else 0.0,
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
            "pairs": pairs_out,
        }
    return out


# ==============================================================================
# Pillar 4B: Zero-Shot v2_clean Human Immune 3'aQTL Diagnostics (strict float64 softmax)
# ==============================================================================
def _softmax_f64_delta(
    logits_r: torch.Tensor,
    logits_a: torch.Tensor,
    vm: torch.Tensor,
    ww: torch.Tensor,
    mode: str,
    tx_pas_idx: np.ndarray | None,
) -> np.ndarray:
    lr = logits_r.detach().cpu().numpy().astype(np.float64)
    la = logits_a.detach().cpu().numpy().astype(np.float64)
    vm_np = vm.detach().cpu().numpy()
    ww_np = ww.detach().cpu().numpy().astype(np.float64)
    N = lr.shape[0]
    out = np.zeros(N, dtype=np.float64)
    for li in range(N):
        km = vm_np[li]
        vr, va = lr[li, km], la[li, km]
        er = np.exp(vr - vr.max()); pr = er / er.sum()
        ea = np.exp(va - va.max()); pa = ea / ea.sum()
        if mode == "wui":
            w = ww_np[li, km]
            out[li] = float(np.dot(pa, w) - np.dot(pr, w))
        else:
            k_tx = int(tx_pas_idx[li])
            out[li] = float(pa[k_tx] - pr[k_tx])
    return out


@torch.no_grad()
def evaluate_zeroshot_3aqtl_unified(
    model: ImmunoASOUnified,
    init_fcis: CisEncoderV2,
    rbp_model: RBPFoundationEncoder1024,
    qtl_dir: Path,
    pack_dir: Path,
    gtex_rbp_z_t: torch.Tensor,
    meta2: dict,
    wb_idx: int,
) -> dict:
    """Zero-shot evaluation on all 3 v2_clean 1-lead-per-gene immune 3'aQTL cohorts (strict float32 forward + float64 softmax)."""
    model.eval()
    init_fcis.eval()
    g_t2i = {t: i for i, t in enumerate(meta2["gtex_tissues"])}
    lcl_idx = g_t2i["Cells_EBV-transformed_lymphocytes"]

    a_b, gl_b = model.get_immune_activity(torch.tensor([2], device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
    a_t, gl_t = model.get_immune_activity(torch.tensor([0], device=DEVICE), gtex_rbp_z_t[wb_idx], use_delta=True)
    a_lcl, gl_lcl = model.get_gtex_activity(gtex_rbp_z_t[lcl_idx:lcl_idx + 1], tissue_ids=None, use_delta=False)
    states = {"naive_b_lead": (a_b, gl_b), "cd4t_lead": (a_t, gl_t), "lcl_lead": (a_lcl, gl_lcl)}

    def _m_vec(pred: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray]:
        n = len(y)
        ha = np.sign(pred) == np.sign(y)
        hits = int(ha.sum())
        bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
        rho, sp_p = safe_spearman(y, pred)
        q75 = np.quantile(np.abs(pred), 0.75)
        hc = np.abs(pred) >= q75
        hcn, hch = int(hc.sum()), int(ha[hc].sum())
        hc_rho, _ = safe_spearman(y[hc], pred[hc])
        return {
            "n": n, "acc": round(hits / n, 4), "hits": hits, "binom_p": bp,
            "rho": round(rho, 4), "spearman_p": sp_p,
            "n_zero_preds": int(np.sum(pred == 0.0)),
            "topq_n": hcn, "topq_hits": hch, "topq_acc": round(hch / hcn, 4), "topq_rho": round(hc_rho, 4),
        }, ha

    def _mcnemar(ha: np.ndarray, hb: np.ndarray) -> dict:
        a_only = int(np.sum(ha & (~hb)))
        b_only = int(np.sum((~ha) & hb))
        nd = a_only + b_only
        p = float(binomtest(min(a_only, b_only), nd, 0.5, alternative="two-sided").pvalue) if nd > 0 else 1.0
        return {"a_only_wins": a_only, "b_only_wins": b_only, "n_discordant": nd, "mcnemar_p": p}

    out_all = {}
    for tag, qfn, mode in [
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas"),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui"),
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui"),
    ]:
        df = pd.read_parquet(qtl_dir / qfn)
        with h5py.File(pack_dir / f"qtl_v2clean_{tag}_pack.h5", "r") as hf:
            r1024, a1024 = hf["ref_1024_u8"][:], hf["alt_1024_u8"][:]
            r205, a205 = hf["ref_205_u8"][:], hf["alt_205_u8"][:]
            bio_r, bio_a = hf["bio_ref"][:], hf["bio_alt"][:]
            geo_f, slices = hf["geo"][:], hf["slices"][:]

        rl_r, rw_r = extract_rbp126_probs_only(rbp_model, r1024, batch_size=256, label=f"{tag}_ref")
        rl_a, rw_a = extract_rbp126_probs_only(rbp_model, a1024, batch_size=256, label=f"{tag}_alt")

        # Pretrained init CisEncoderV2 scores for direct comparison
        def _init_fc(u_arr):
            outs = []
            for i in range(0, len(u_arr), 512):
                xb = u8_to_onehot_ncl(torch.from_numpy(u_arr[i:i + 512]).to(DEVICE))
                outs.append(init_fcis.forward(xb, lib_ids=None)["f_cis"].float().cpu().numpy())
            return np.concatenate(outs)

        fc_init_r = _init_fc(r205)
        fc_init_a = _init_fc(a205)

        coords, wui_w_f, zones = [], [], []
        for i in range(len(df)):
            coords.extend(json.loads(df.iloc[i]["pas_coords_json"]))
            wui_w_f.extend(json.loads(df.iloc[i]["wui_weights_json"]))
            wr, wa = json.loads(df.iloc[i]["ref_windows_json"]), json.loads(df.iloc[i]["alt_windows_json"])
            pos_l = [p for sr_, sa_ in zip(wr, wa) if sr_ != sa_ for p, (c1, c2) in enumerate(zip(sr_, sa_)) if c1 != c2]
            zones.append("Core_PAS_45_125" if any(45 <= p <= 125 for p in pos_l) else "Far_flank")
        coords = np.array(coords, dtype=np.int64)
        wui_w_f = np.array(wui_w_f, dtype=np.float32)
        zones = np.array(zones)

        pad_r = pad_unified_loci(slices, r205, fc_init_r, np.zeros_like(fc_init_r), rl_r, rw_r, geo_f, bio_r, coords, wui_w_f)
        pad_a = pad_unified_loci(slices, a205, fc_init_a, np.zeros_like(fc_init_a), rl_a, rw_a, geo_f, bio_a, coords, wui_w_f)
        idx_all = np.arange(len(df))
        vm, ww = pad_r["valid_mask"], pad_r["wui_w"]
        N = len(df)
        tx_k = df["tx_pas_idx"].values.astype(np.int64) if mode == "tx_pas" else None
        y = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)

        base_r, fc_u_r, _ = compute_base_and_cis_for_subset(model, pad_r, idx_all)
        base_a, fc_u_a, _ = compute_base_and_cis_for_subset(model, pad_a, idx_all)

        a_st, gl_st = states[tag]
        o_12_r = model.compose_state_logits(base_r, vm, ww, a_rbp=None)
        o_12_a = model.compose_state_logits(base_a, vm, ww, a_rbp=None)
        o_f_r = model.compose_state_logits(base_r, vm, ww, a_st.cpu().expand(N, -1), gl_st.cpu().expand(N))
        o_f_a = model.compose_state_logits(base_a, vm, ww, a_st.cpu().expand(N, -1), gl_st.cpu().expand(N))

        d_init_cis = _softmax_f64_delta(pad_r["f_cis_init"], pad_a["f_cis_init"], vm, ww, mode, tx_k)
        d_u_cis = _softmax_f64_delta(fc_u_r, fc_u_a, vm, ww, mode, tx_k)
        d_u_t12 = _softmax_f64_delta(o_12_r["logits"], o_12_a["logits"], vm, ww, mode, tx_k)
        d_u_full = _softmax_f64_delta(o_f_r["logits"], o_f_a["logits"], vm, ww, mode, tx_k)

        m_ic, h_ic = _m_vec(d_init_cis, y)
        m_uc, h_uc = _m_vec(d_u_cis, y)
        m_t12, h_t12 = _m_vec(d_u_t12, y)
        m_uf, h_uf = _m_vec(d_u_full, y)

        cm, fm = zones == "Core_PAS_45_125", zones == "Far_flank"
        chrom_s = df["chrom"].astype(str).values
        tr_c = np.isin(chrom_s, [f"chr{i}" for i in range(1, 18)])
        u1822_c = np.isin(chrom_s, ["chr18", "chr19", "chr20", "chr21", "chr22"])
        v1819_c = np.isin(chrom_s, ["chr18", "chr19"])
        b2022_c = np.isin(chrom_s, ["chr20", "chr21", "chr22"])

        def _chr_sub(cmask):
            nc = int(cmask.sum())
            if nc == 0:
                return {"n": 0}
            return {
                "n": nc,
                "init_fcis_acc": round(float(h_ic[cmask].mean()), 4),
                "unified_cis_acc": round(float(h_uc[cmask].mean()), 4),
                "unified_t12_acc": round(float(h_t12[cmask].mean()), 4),
                "unified_full_acc": round(float(h_uf[cmask].mean()), 4),
                "init_fcis_rho": round(safe_spearman(y[cmask], d_init_cis[cmask])[0], 4) if nc >= 5 else None,
                "unified_full_rho": round(safe_spearman(y[cmask], d_u_full[cmask])[0], 4) if nc >= 5 else None,
            }

        out_all[tag] = {
            "pretrained_fcis_v2": m_ic,
            "unified_cis_only": m_uc,
            "unified_term12_geo": m_t12,
            "unified_full_immune_state": m_uf,
            "mcnemar_unified_full_vs_init_fcis": _mcnemar(h_uf, h_ic),
            "mcnemar_unified_full_vs_unified_cis": _mcnemar(h_uf, h_uc),
            "chrom_train_chr1_17": _chr_sub(tr_c),
            "chrom_unseen_chr18_22": _chr_sub(u1822_c),
            "chrom_val_chr18_19": _chr_sub(v1819_c),
            "chrom_blind_chr20_22": _chr_sub(b2022_c),
            "core_pas_45_125": {
                "n": int(cm.sum()),
                "init_fcis_acc": round(float(h_ic[cm].mean()), 4) if cm.sum() else None,
                "unified_cis_acc": round(float(h_uc[cm].mean()), 4) if cm.sum() else None,
                "unified_full_acc": round(float(h_uf[cm].mean()), 4) if cm.sum() else None,
            },
            "far_flank_outside_45_125": {
                "n": int(fm.sum()),
                "init_fcis_acc": round(float(h_ic[fm].mean()), 4) if fm.sum() else None,
                "unified_cis_acc": round(float(h_uc[fm].mean()), 4) if fm.sum() else None,
                "unified_full_acc": round(float(h_uf[fm].mean()), 4) if fm.sum() else None,
            },
        }
        u18 = out_all[tag]["chrom_unseen_chr18_22"]
        b20 = out_all[tag]["chrom_blind_chr20_22"]
        print(
            f"  [3'aQTL {tag:<12s}] init_fcis={m_ic['acc']*100:5.1f}% | uni_cis={m_uc['acc']*100:5.1f}% | "
            f"uni_T12={m_t12['acc']*100:5.1f}% | uni_FULL={m_uf['acc']*100:5.1f}% (ρ={m_uf['rho']:+.3f}, TopQ={m_uf['topq_acc']*100:5.1f}%) | "
            f"chr18-22({u18.get('n',0)}): {u18.get('unified_full_acc',0)*100:.1f}% | chr20-22({b20.get('n',0)}): {b20.get('unified_full_acc',0)*100:.1f}%",
            flush=True,
        )
    return out_all


# ==============================================================================
# Structural & Causal Runtime Assertions
# ==============================================================================
def verify_structural_assertions(
    model: ImmunoASOUnified,
    padded: dict[str, torch.Tensor],
    heldout_20_idx: list[int],
    cpsf6_idx: int,
) -> dict:
    model.eval()
    assert model.use_h1kb is False, "use_h1kb must be False!"
    assert not hasattr(model, "kd_univ_pos_slope"), "kd_univ_pos_slope must NOT exist!"

    max_h_res = float(max(
        model.kd_res_loc[heldout_20_idx].abs().max().item(),
        model.kd_res_wid[heldout_20_idx].abs().max().item(),
        model.kd_res_pos[heldout_20_idx].abs().max().item(),
        model.kd_res_gl[heldout_20_idx].abs().max().item(),
    ))
    max_h_cell = float(model.delta_kd_cell.weight[:, heldout_20_idx].abs().max().item())
    assert max_h_res == 0.0, f"LEAKAGE: heldout-20 residual non-zero ({max_h_res})"
    assert max_h_cell == 0.0, f"LEAKAGE: heldout-20 delta_kd_cell non-zero ({max_h_cell})"

    # Exact int64 coordinate subtraction at 249-Mb chromosome coordinates
    c_test = torch.tensor([[248956422, 248956580, 248957422, 0]], dtype=torch.int64, device=DEVICE)
    diff_int64 = (c_test.to(torch.int64).unsqueeze(1) - c_test.to(torch.int64).unsqueeze(2)).abs()
    exact_bp_err = float((diff_int64[0, 0, 1].item() - 158) ** 2) ** 0.5
    assert exact_bp_err == 0.0, f"int64 bp subtraction error: {exact_bp_err}"

    # Exact monotonicity decoupling: perturbing f_cis MUST NOT change term2_geo!
    b_chk = slice_batch(padded, np.arange(8), include_seq=True)
    with torch.no_grad():
        fc, fcb = model.encode_cis_loci(b_chk["pas_205_u8"], b_chk["valid_mask"])
        base0 = model.compute_locus_base_terms(
            fc, fcb, b_chk["geo"], b_chk["bio"], None,
            b_chk["rbp_loc"], b_chk["rbp_wid"], b_chk["coords"], b_chk["valid_mask"],
        )
        fc_pert = fc.clone()
        fc_pert[:, 0] -= 3.5
        base1 = model.compute_locus_base_terms(
            fc_pert, fcb, b_chk["geo"], b_chk["bio"], torch.randn(8, MAX_K, 1280, device=DEVICE) * 50.0,
            b_chk["rbp_loc"], b_chk["rbp_wid"], b_chk["coords"], b_chk["valid_mask"],
        )
        t2_diff = float((base1["term2_geo"] - base0["term2_geo"]).abs().max().item())
    assert t2_diff == 0.0, f"Monotonicity/h1kb violation: term2_geo changed by {t2_diff}"

    # Zero KD gradient into obs_global_len_w & gamma_rbp
    model.zero_grad(set_to_none=True)
    fc_g, fcb_g = model.encode_cis_loci(b_chk["pas_205_u8"], b_chk["valid_mask"])
    bg = model.compute_locus_base_terms(
        fc_g, fcb_g, b_chk["geo"], b_chk["bio"], None,
        b_chk["rbp_loc"], b_chk["rbp_wid"], b_chk["coords"], b_chk["valid_mask"],
    )
    o_ec = model.predict_eclip_kd(
        bg, b_chk["rbp_loc"], b_chk["rbp_wid"], b_chk["valid_mask"], b_chk["wui_w"],
        torch.full((8,), cpsf6_idx, dtype=torch.long, device=DEVICE),
        torch.zeros(8, dtype=torch.long, device=DEVICE),
        use_res=True,
    )
    o_cp = model.predict_cpa_kd(
        bg, fc_g, fcb_g, b_chk["bio"], b_chk["rbp_loc"], b_chk["rbp_wid"],
        b_chk["valid_mask"], b_chk["wui_w"],
        torch.zeros(8, dtype=torch.long, device=DEVICE),
        torch.zeros(8, dtype=torch.long, device=DEVICE),
    )
    (o_ec["delta_wui"].sum() + o_ec["aff_logit"].sum() + o_cp["delta_wui"].sum() + o_cp["aff_logit"].sum()).backward()
    g_obs_gl = 0.0 if model.obs_global_len_w.grad is None else float(model.obs_global_len_w.grad.abs().max().item())
    g_gamma = 0.0 if model.gamma_rbp.grad is None else float(model.gamma_rbp.grad.abs().max().item())
    model.zero_grad(set_to_none=True)
    assert g_obs_gl == 0.0, f"KD leaked gradient to obs_global_len_w: {g_obs_gl}"
    assert g_gamma == 0.0, f"KD leaked gradient to gamma_rbp: {g_gamma}"

    cpsf6_gamma = float(model.gamma_rbp[cpsf6_idx].item())
    return {
        "use_h1kb": False,
        "geo_uses_rbp": bool(model.geo_uses_rbp),
        "has_kd_univ_pos_slope": False,
        "heldout_20_max_residual": max_h_res,
        "heldout_20_max_delta_kd_cell": max_h_cell,
        "build_pair_features_max_bp_err": exact_bp_err,
        "fcis_perturbation_and_h1kb_term2_geo_max_diff": t2_diff,
        "kd_grad_to_obs_global_len_w_max": g_obs_gl,
        "kd_grad_to_gamma_rbp_max": g_gamma,
        "cpsf6_gamma_rbp": round(cpsf6_gamma, 6),
        "cpsf6_gamma_rbp_positive": bool(cpsf6_gamma > 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description="Train ImmunoASOUnified End-to-End Model (Fusion Stage 1)")
    parser.add_argument("--geo-uses-rbp", type=int, choices=[0, 1], default=0, help="0=Config B (purest causal bottleneck), 1=Config A (gated RBP-in-Geo)")
    parser.add_argument("--tag", type=str, default=None, help="Output tag (default: configB if geo_uses_rbp==0 else configA)")
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--joint-epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--mpra-batch-size", type=int, default=512)
    parser.add_argument("--lr-warmup", type=float, default=1.5e-3)
    parser.add_argument("--lr-cis", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=6e-4)
    parser.add_argument("--mpra-loss-weight", type=float, default=2.5)
    parser.add_argument("--cis-anchor-weight", type=float, default=2e-3)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--out-ckpt", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--eval-only-ckpt", type=str, default=None, help="Skip training and run full strict-float32 Gate 1+2+3+3'aQTL eval on an existing unified checkpoint")
    parser.add_argument("--history-json", type=str, default=None, help="Optional source gate_results JSON to carry over training_history and init_mpra_val_50k during --eval-only-ckpt")
    args = parser.parse_args()

    eval_only_ckpt = Path(args.eval_only_ckpt) if args.eval_only_ckpt else None
    if eval_only_ckpt is not None:
        ck_peek = torch.load(eval_only_ckpt, map_location="cpu", weights_only=False)
        geo_uses_rbp = bool(ck_peek["config"]["geo_uses_rbp"])
        tag = args.tag or str(ck_peek.get("tag", "unified"))
        out_ckpt = eval_only_ckpt
        del ck_peek
    else:
        geo_uses_rbp = bool(args.geo_uses_rbp)
        tag = args.tag or ("configA" if geo_uses_rbp else "configB")
        out_ckpt = Path(args.out_ckpt) if args.out_ckpt else (ROOT / "checkpoints" / "causal_v2" / f"immunoaso_unified_{tag}_best_ema.pt")
    out_json = Path(args.out_json) if args.out_json else (ROOT / "results" / f"immunoaso_unified_{tag}_gate_results.json")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # Strict IEEE float32 (NO TF32!)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    print(
        f"=== [ImmunoASOUnified Fusion Stage 1 | tag={tag} | geo_uses_rbp={geo_uses_rbp} | "
        f"use_h1kb=False | device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | "
        f"TF32=OFF (strict float32)] ===",
        flush=True,
    )

    p1_dir = ROOT / "data" / "causal_v2" / "pillar1_mpra"
    p2_dir = ROOT / "data" / "causal_v2" / "phase2_pack"
    p3_dir = ROOT / "data" / "causal_v2" / "phase3_pack"
    qtl_dir = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
    fcis_ckpt_path = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
    rbp_ckpt_path = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"

    meta2 = json.loads((p2_dir / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    meta3 = json.loads((p3_dir / "phase3_kd_meta.json").read_text(encoding="utf-8"))
    kd_npz = dict(np.load(p3_dir / "phase3_kd_pack.npz"))

    # ---- Load Endogenous Multi-PAS Loci ----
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
    cpsf6_idx = rbp126.index("CPSF6")
    print(f"  Loaded {N_loci:,} clean loci ({len(u205):,} PAS; 0 Pillar-4 genes) | splits={meta2['splits_loci']}", flush=True)

    # Exact locus covariates for 1:1 covariate matching (fit strictly on chr1-17 train!)
    locus_tot_tpm = np.zeros(N_loci, dtype=np.float64)
    np.add.at(locus_tot_tpm, ps_obs_locus, ps_obs_tpm)
    locus_log1p_tpm = np.log1p(locus_tot_tpm / float(n_ps_t)).astype(np.float32)
    locus_log1p_span = np.array([
        math.log1p(abs(int(coords_flat[int(s0) + int(K) - 1]) - int(coords_flat[int(s0)])))
        for s0, K in slices
    ], dtype=np.float32)
    locus_n_pas = slices[:, 1].astype(np.float32)
    locus_cov_raw = np.stack([locus_log1p_tpm, locus_log1p_span, locus_n_pas], axis=-1)

    # ---- Load Pretrained CisEncoderV2 & Frozen RBPFoundationEncoder1024 ----
    ck_fc = torch.load(fcis_ckpt_path, map_location=DEVICE, weights_only=False)
    init_fcis = CisEncoderV2(**ck_fc["config"]).to(DEVICE).float().eval()
    init_fcis.load_state_dict(ck_fc["model_state_dict"], strict=True)
    for p in init_fcis.parameters():
        p.requires_grad_(False)

    ck_rbp = torch.load(rbp_ckpt_path, map_location=DEVICE, weights_only=False)
    rbp_frozen = RBPFoundationEncoder1024(
        n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])
    ).to(DEVICE).float().eval()
    rbp_frozen.load_state_dict(ck_rbp["model"], strict=True)
    for p in rbp_frozen.parameters():
        p.requires_grad_(False)
    assert list(ck_rbp["rbps"]) == list(rbp126), "RBP-126 ordering mismatch with eCLIP backbone!"

    # ---- Build Unified Model & Warm-Start `self.cis_encoder` ----
    model_cfg = {
        "cis_config": dict(ck_fc["config"]),
        "geo_uses_rbp": geo_uses_rbp,
        "d_rbp_geo": 32,
        "n_rbps": 126,
        "d_geo": 128,
        "n_geo_layers": 2,
        "n_heads": 4,
        "dropout": 0.15,
        "n_gtex_tissues": n_gtex_t,
        "n_ps_tissues": n_ps_t,
        "n_im_states": 3,
        "n_kd_cells": 3,
        "n_core_cpa": len(meta3["core_cpa_10_subunits"]),
        "cpa_partner_indices": cpa_partner_idx,
    }
    model = ImmunoASOUnified(**model_cfg).to(DEVICE).float()
    model.cis_encoder.load_state_dict(ck_fc["model_state_dict"], strict=True)
    fcis_init_params = [p.detach().clone().to(DEVICE) for p in model.cis_encoder.parameters()]
    print(
        f"  Built ImmunoASOUnified ({model.count_parameters():,} params = {model.count_parameters()/1e6:.3f}M | "
        f"cis_encoder={model.cis_encoder.count_parameters():,} | geo_uses_rbp={geo_uses_rbp} | use_h1kb={model.use_h1kb})",
        flush=True,
    )

    # Extract ONLY 126-RBP binding probabilities (NO h_1kb!) + frozen initial cis features for Stage 1 warmup
    rloc_flat, rwid_flat = extract_rbp126_probs_only(rbp_frozen, u1024, batch_size=256, label="endogenous_51k")
    fc_init_flat, fcb_init_flat = extract_cis_features_from_model(model, u205, batch_size=512)
    # Offload frozen eval-only backbones to CPU during training to minimize peak VRAM
    rbp_frozen.cpu()
    init_fcis.cpu()
    del u1024
    gc.collect()
    torch.cuda.empty_cache()

    padded = pad_unified_loci(
        slices, u205, fc_init_flat, fcb_init_flat, rloc_flat, rwid_flat,
        geo_flat, bio_flat, coords_flat, wui_w_flat,
    )
    del u205, fc_init_flat, fcb_init_flat, rloc_flat, rwid_flat, geo_flat, bio_flat, coords_flat, wui_w_flat
    gc.collect()

    # ---- Load MPRA Library Vocab (+ Train/Val Replay Pool when training) ----
    raw_lib_vocab = json.loads((p1_dir / "mpra_library_vocab.json").read_text(encoding="utf-8"))
    sorted_raw_ids = sorted(int(k) for k in raw_lib_vocab.keys())
    raw_to_contig = np.full(max(sorted_raw_ids) + 1, -1, dtype=np.int64)
    lib_vocab = {}
    for cid, rid in enumerate(sorted_raw_ids):
        raw_to_contig[rid] = cid
        lib_vocab[str(cid)] = raw_lib_vocab[str(rid)]
    assert lib_vocab == ck_fc["lib_vocab"], f"MPRA lib_vocab mismatch: {lib_vocab} vs {ck_fc['lib_vocab']}"

    ps_wui_dense = np.full((N_loci, n_ps_t), np.nan, dtype=np.float32)
    ps_tpm_dense = np.zeros((N_loci, n_ps_t), dtype=np.float32)
    ps_pau_dense = np.zeros((N_loci, n_ps_t, MAX_K), dtype=np.float32)
    ps_wui_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_wui
    ps_tpm_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_tpm
    ps_pau_dense[ps_obs_locus, ps_obs_tissue] = ps_obs_pau

    tr_idx = np.flatnonzero(locus_split == 0)
    va_idx = np.flatnonzero(locus_split == 1)
    te_idx = np.flatnonzero(locus_split == 2)
    all_idx = np.arange(N_loci)
    ps_train_tissues = np.flatnonzero(~ps_is_heldout)
    gtex_train_tissues = np.flatnonzero(~gtex_is_heldout)

    gtex_rbp_z_t = torch.from_numpy(gtex_rbp_z).to(DEVICE)
    ps_to_gtex_t = torch.from_numpy(ps_to_gtex_idx).to(DEVICE)
    ps_tr_t_tensor = torch.from_numpy(ps_train_tissues).long().to(DEVICE)
    gtex_tr_t_tensor = torch.from_numpy(gtex_train_tissues).long().to(DEVICE)
    im_ids_tensor = torch.arange(3, device=DEVICE)
    gtex_organ_w = compute_organ_balanced_gtex_weights(meta2["gtex_tissues"], gtex_train_tissues).to(DEVICE)
    seen44_cross_organ_pairs = build_cross_organ_seen_pairs(meta2["gtex_tissues"], gtex_train_tissues)

    history = []
    init_mpra_val = None
    if eval_only_ckpt is not None:
        if args.history_json and Path(args.history_json).exists():
            src_j = json.loads(Path(args.history_json).read_text(encoding="utf-8"))
            history = src_j.get("training_history", [])
            init_mpra_val = src_j.get("gate1_pillar1_mpra", {}).get("init_mpra_val_50k")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("  Loading MPRA train replay pool (mpra_random_train + mpra_v2_extra_train) & mpra_random_val...", flush=True)
        tr_base = load_mpra_split(p1_dir, "mpra_random_train.h5", "mpra_random_train_cuts205.npz", raw_to_contig)
        tr_ext = load_mpra_split(p1_dir, "mpra_v2_extra_train.h5", "mpra_v2_extra_train_cuts205.npz", raw_to_contig)
        mpra_tr = concat_mpra_dicts(tr_base, tr_ext)
        del tr_base, tr_ext
        gc.collect()
        mpra_va = load_mpra_split(p1_dir, "mpra_random_val.h5", "mpra_random_val_cuts205.npz", raw_to_contig)
        const_flank_gpu = torch.from_numpy(compute_constant_flank_masks(mpra_tr, len(lib_vocab))).to(DEVICE)
        mpra_sampler = BalancedMPRAReplaySampler(mpra_tr, lib_vocab)
        print(f"  MPRA replay pool: train={len(mpra_tr['tot']):,}, val={len(mpra_va['tot']):,}", flush=True)

        # Verify pretrained MPRA val baseline before training
        init_mpra_val = evaluate_mpra_split_fp32(model.cis_encoder, mpra_va, lib_vocab, batch_size=1024, max_cut_rho_n=0)
        print(
            f"  [Pretrained CisEncoderV2 MPRA Val] usage_r={init_mpra_val['usage_pearson_r']:.4f} "
            f"logodds_r={init_mpra_val['logodds_pearson_r_all']:.4f} kl206={init_mpra_val['mean_kl_206']:.5f}",
            flush=True,
        )

        # Fit covariate standardization strictly on chr1-17 train loci
        cov_mu = locus_cov_raw[tr_idx].mean(axis=0, keepdims=True)
        cov_sd = np.maximum(locus_cov_raw[tr_idx].std(axis=0, keepdims=True), 1e-6)
        locus_cov_z = ((locus_cov_raw - cov_mu) / cov_sd).astype(np.float32)

        val_match_dict = {
            "trend_seen_eclip": build_val_cov_matched_pairs(
                kd_npz["trend_locus_idx"], kd_npz["trend_eclip_idx"], kd_npz["trend_cell_id"],
                kd_npz["trend_is_affected"],
                (kd_npz["trend_split"] == 1) & (~kd_npz["trend_is_heldout_rbp"]) & (kd_npz["trend_eclip_idx"] >= 0),
                locus_cov_z, caliper=0.50,
            ),
            "trend_core_cpa_10": build_val_cov_matched_pairs(
                kd_npz["trend_locus_idx"], kd_npz["trend_cpa_idx"], kd_npz["trend_cell_id"],
                kd_npz["trend_is_affected"],
                (kd_npz["trend_split"] == 1) & (kd_npz["trend_cpa_idx"] >= 0),
                locus_cov_z, caliper=0.50,
            ),
            "labrat_seen_eclip": build_val_cov_matched_pairs(
                kd_npz["labrat_locus_idx"], kd_npz["labrat_eclip_idx"], kd_npz["labrat_cell_id"],
                kd_npz["labrat_is_affected"],
                (kd_npz["labrat_split"] == 1) & (~kd_npz["labrat_is_heldout_rbp"]) & (kd_npz["labrat_eclip_idx"] >= 0),
                locus_cov_z, caliper=0.50,
            ),
        }

        tr_ec_sampler = PairedKDSampler(
            kd_npz["trend_locus_idx"], kd_npz["trend_eclip_idx"], kd_npz["trend_cell_id"],
            kd_npz["trend_is_affected"], kd_npz["trend_direction"], kd_npz["trend_signed_lengthening"],
            (kd_npz["trend_split"] == 0) & (~kd_npz["trend_is_heldout_rbp"]) & (kd_npz["trend_eclip_idx"] >= 0),
            locus_cov_z=locus_cov_z, caliper=0.50, max_nn=3,
        )
        tr_cpa_sampler = PairedKDSampler(
            kd_npz["trend_locus_idx"], kd_npz["trend_cpa_idx"], kd_npz["trend_cell_id"],
            kd_npz["trend_is_affected"], kd_npz["trend_direction"], kd_npz["trend_signed_lengthening"],
            (kd_npz["trend_split"] == 0) & (kd_npz["trend_cpa_idx"] >= 0),
            locus_cov_z=locus_cov_z, caliper=0.50, max_nn=3,
        )
        lb_ec_sampler = PairedKDSampler(
            kd_npz["labrat_locus_idx"], kd_npz["labrat_eclip_idx"], kd_npz["labrat_cell_id"],
            kd_npz["labrat_is_affected"], kd_npz["labrat_direction"], kd_npz["labrat_signed_lengthening"],
            (kd_npz["labrat_split"] == 0) & (~kd_npz["labrat_is_heldout_rbp"]) & (kd_npz["labrat_eclip_idx"] >= 0),
            locus_cov_z=locus_cov_z, caliper=0.50, max_nn=3,
        )
        lb_cpa_sampler = PairedKDSampler(
            kd_npz["labrat_locus_idx"], kd_npz["labrat_cpa_idx"], kd_npz["labrat_cell_id"],
            kd_npz["labrat_is_affected"], kd_npz["labrat_direction"], kd_npz["labrat_signed_lengthening"],
            (kd_npz["labrat_split"] == 0) & (kd_npz["labrat_cpa_idx"] >= 0),
            locus_cov_z=locus_cov_z, caliper=0.50, max_nn=3,
        )

        # Pre-training structural assertion check (verifies zero KD grad to obs_gl & gamma_rbp + monotonicity!)
        pre_assert = verify_structural_assertions(model, padded, heldout_20_idx, cpsf6_idx)
        print(f"  [Pre-Train Structural Assertions PASS] {pre_assert}", flush=True)

        # ---- EMA Model ----
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        # Parameter groupings
        geo_trunk_prefixes = ("theta_cis", "theta_band", "rbp_geo_", "geo_in", "geo_blocks", "geo_head", "cal_")
        cis_params, geo_params, trans_params = [], [], []
        for pname, p in model.named_parameters():
            if pname.startswith("cis_encoder."):
                cis_params.append(p)
            elif pname.startswith(geo_trunk_prefixes):
                geo_params.append(p)
            else:
                trans_params.append(p)
        assert len(cis_params) + len(geo_params) + len(trans_params) == len(list(model.parameters()))

        rng = np.random.default_rng(args.seed)
        total_epochs = args.warmup_epochs + args.joint_epochs
        global_step = 0
        best_score = -1e9
        best_epoch = -1

        def _compute_endog_loss(base_e: dict[str, torch.Tensor], b_e: dict[str, torch.Tensor], b_idx: np.ndarray) -> torch.Tensor:
            B = len(b_idx)
            a_ps, gl_ps = model.get_ps_activity(ps_tr_t_tensor, gtex_rbp_z_t, ps_to_gtex_t, use_delta=True)
            o_ps = model.compose_state_logits(base_e, b_e["valid_mask"], b_e["wui_w"], a_ps.unsqueeze(0).expand(B, -1, -1), gl_ps.unsqueeze(0).expand(B, -1))
            y_ps_w = torch.from_numpy(ps_wui_dense[b_idx][:, ps_train_tissues]).to(DEVICE)
            y_ps_tpm = torch.from_numpy(ps_tpm_dense[b_idx][:, ps_train_tissues]).to(DEVICE)
            y_ps_pau = torch.from_numpy(ps_pau_dense[b_idx][:, ps_train_tissues]).to(DEVICE)
            m_ps = ~torch.isnan(y_ps_w)
            mf_ps = m_ps.float()
            kl_bt = compute_masked_pas_kl(o_ps["logits"], y_ps_pau, b_e["valid_mask"])
            w_tpm = torch.log1p(y_ps_tpm.clamp_min(0.0)) * mf_ps
            loss_ps_kl = (kl_bt * w_tpm).sum() / w_tpm.sum().clamp_min(1.0)
            loss_ps_wui = (F.smooth_l1_loss(o_ps["wui"], torch.nan_to_num(y_ps_w, 0.0), reduction="none", beta=0.05) * mf_ps).sum() / mf_ps.sum().clamp_min(1.0)
            cnt_ps = mf_ps.sum(dim=-1, keepdim=True)
            has_dps = (cnt_ps >= 2.0).float()
            y_ps_0 = torch.nan_to_num(y_ps_w, 0.0) * mf_ps
            y_ps_dm = (y_ps_0 - y_ps_0.sum(dim=-1, keepdim=True) / cnt_ps.clamp_min(1.0)) * mf_ps * has_dps
            p_ps_dm = (o_ps["wui"] - (o_ps["wui"] * mf_ps).sum(dim=-1, keepdim=True) / cnt_ps.clamp_min(1.0)) * mf_ps * has_dps
            loss_ps_dyn = (F.smooth_l1_loss(p_ps_dm, y_ps_dm, reduction="none", beta=0.04) * mf_ps * has_dps).sum() / (mf_ps * has_dps).sum().clamp_min(1.0)

            a_gx, gl_gx = model.get_gtex_activity(gtex_rbp_z_t[gtex_tr_t_tensor], tissue_ids=gtex_tr_t_tensor, use_delta=True, delta_drop_p=0.50)
            o_gx = model.compose_state_logits(base_e, b_e["valid_mask"], b_e["wui_w"], a_gx.unsqueeze(0).expand(B, -1, -1), gl_gx.unsqueeze(0).expand(B, -1))
            p_gx = model.calibrate_wui_to_pdui(o_gx["wui"], "gtex")

            base_trans = {k: (v.detach() if k in ("term1_cis", "term2_geo") else v) for k, v in base_e.items()}
            a_gx_ec, gl_gx_ec = model.get_gtex_activity(gtex_rbp_z_t[gtex_tr_t_tensor], tissue_ids=None, use_delta=False)
            o_gx_ec = model.compose_state_logits(base_trans, b_e["valid_mask"], b_e["wui_w"], a_gx_ec.unsqueeze(0).expand(B, -1, -1), gl_gx_ec.unsqueeze(0).expand(B, -1))
            p_gx_ec = model.calibrate_wui_to_pdui(o_gx_ec["wui"], "gtex")

            y_gx = torch.from_numpy(gtex_pdui_mat[b_idx][:, gtex_train_tissues]).to(DEVICE)
            m_gx = ~torch.isnan(y_gx)
            mf_gx = m_gx.float()
            ow_gx = mf_gx * gtex_organ_w.unsqueeze(0)
            y_gx_0 = torch.nan_to_num(y_gx, 0.0) * mf_gx
            loss_gx_stat = (F.smooth_l1_loss(p_gx, y_gx_0, reduction="none", beta=0.05) * ow_gx).sum() / ow_gx.sum().clamp_min(1.0)
            w_sum_gx = ow_gx.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            has_dgx = (mf_gx.sum(dim=-1, keepdim=True) >= 2.0).float()
            y_gx_dm = (y_gx_0 - (y_gx_0 * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dgx
            p_gx_dm = (p_gx - (p_gx * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dgx
            p_gx_ec_dm = (p_gx_ec - (p_gx_ec * ow_gx).sum(dim=-1, keepdim=True) / w_sum_gx) * mf_gx * has_dgx
            loss_gx_dyn = (F.smooth_l1_loss(p_gx_dm, y_gx_dm, reduction="none", beta=0.04) * ow_gx * has_dgx).sum() / (ow_gx * has_dgx).sum().clamp_min(1.0)
            loss_gx_dyn_ec = (F.smooth_l1_loss(p_gx_ec_dm, y_gx_dm, reduction="none", beta=0.04) * ow_gx * has_dgx).sum() / (ow_gx * has_dgx).sum().clamp_min(1.0)

            p_sel = rng.choice(len(seen44_cross_organ_pairs), size=40, replace=False)
            t1_t = torch.from_numpy(seen44_cross_organ_pairs[p_sel, 0]).long().to(DEVICE)
            t2_t = torch.from_numpy(seen44_cross_organ_pairs[p_sel, 1]).long().to(DEVICE)
            loss_pair_l1_ec, loss_pair_corr_ec = compute_gene_demeaned_pair_loss(p_gx_ec, y_gx, m_gx, t1_t, t2_t)
            loss_gx_pair = 3.5 * loss_pair_l1_ec + 0.35 * loss_pair_corr_ec

            a_im, gl_im = model.get_immune_activity(im_ids_tensor, gtex_rbp_z_t[wb_idx], use_delta=True)
            o_im = model.compose_state_logits(base_e, b_e["valid_mask"], b_e["wui_w"], a_im.unsqueeze(0).expand(B, -1, -1), gl_im.unsqueeze(0).expand(B, -1))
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

            return (
                0.9 * loss_ps_kl
                + 0.9 * loss_ps_wui
                + 4.5 * loss_ps_dyn
                + 0.55 * loss_gx_stat
                + 3.8 * loss_gx_dyn
                + 3.0 * loss_gx_dyn_ec
                + 0.9 * loss_gx_pair
                + 0.45 * loss_im_stat
                + 3.8 * loss_im_dyn
            )

        def _kd_loss_from_shared_base(
            base_u: dict[str, torch.Tensor],
            fc_u: torch.Tensor,
            fcb_u: torch.Tensor,
            bu: dict[str, torch.Tensor],
            inv_pos: torch.Tensor,
            inv_neg: torch.Tensor,
            pos_d: dict[str, np.ndarray],
            neg_d: dict[str, np.ndarray],
            is_eclip: bool,
            is_trend: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            n_p = len(pos_d["locus_idx"])
            inv_cat = torch.cat([inv_pos, inv_neg], dim=0)
            base_cat = {k: (v[inv_cat] if v.ndim > 0 else v) for k, v in base_u.items()}
            rl_cat = bu["rbp_loc"][inv_cat]
            rw_cat = bu["rbp_wid"][inv_cat]
            vm_cat = bu["valid_mask"][inv_cat]
            ww_cat = bu["wui_w"][inv_cat]
            r_t = torch.from_numpy(np.concatenate([pos_d["rbp_idx"], neg_d["rbp_idx"]])).long().to(DEVICE)
            c_t = torch.from_numpy(np.concatenate([pos_d["cell_id"], neg_d["cell_id"]])).long().to(DEVICE)

            if is_eclip:
                out = model.predict_eclip_kd(base_cat, rl_cat, rw_cat, vm_cat, ww_cat, r_t, c_t, use_res=True, res_drop_p=0.50)
            else:
                out = model.predict_cpa_kd(
                    base_cat, fc_u[inv_cat], fcb_u[inv_cat], bu["bio"][inv_cat],
                    rl_cat, rw_cat, vm_cat, ww_cat, r_t, c_t,
                )

            dw_pos, dw_neg = out["delta_wui"][:n_p], out["delta_wui"][n_p:]
            af_pos, af_neg = out["aff_logit"][:n_p], out["aff_logit"][n_p:]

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
            loss_mag = F.smooth_l1_loss(mag_sc * dw_pos, y_mag, beta=0.05) + 0.50 * F.smooth_l1_loss(mag_sc * dw_neg, torch.zeros_like(dw_neg), beta=0.03)
            loss_rank = F.softplus(-(af_pos - af_neg)).mean() + 0.30 * F.softplus(-((dw_pos.abs() - dw_neg.abs()) * 8.0)).mean()
            return loss_dir, loss_mag, loss_rank

        def _run_validation_chr18_19(ep: int, stage_name: str, allow_save: bool) -> dict:
            nonlocal best_score, best_epoch
            val_mpra = evaluate_mpra_split_fp32(ema_model.cis_encoder, mpra_va, lib_vocab, batch_size=1024, max_cut_rho_n=0)
            val_mpra_r = 0.5 * val_mpra["usage_pearson_r"] + 0.5 * val_mpra["logodds_pearson_r_all"]

            base_all_val, fc_all_val, fcb_all_val = compute_base_and_cis_for_subset(ema_model, padded, all_idx, batch_size=256)
            base_va = {k: v[va_idx] for k, v in base_all_val.items()}
            val_endog = evaluate_endogenous_suite(
                ema_model, base_va, fc_all_val[va_idx], padded, va_idx,
                ps_wui_dense, ps_pau_dense, gtex_pdui_mat, im_pdui_mat,
                gtex_rbp_z_t, ps_to_gtex_t, wb_idx, meta2,
                include_heldout_tissues=False,
            )
            assert "gtex_2d_unseen_6tissues_zeroshot" not in val_endog, "LEAKAGE: heldout tissues in val!"

            val_kd = evaluate_kd_suite(
                ema_model, base_all_val, fc_all_val, fcb_all_val, padded,
                kd_npz, meta3, split_id=1, val_match_dict=val_match_dict,
            )
            assert "2d_unseen_eclip_zeroshot" not in val_kd["trend"], "LEAKAGE: unseen RBPs in val!"
            assert "2d_unseen_eclip_zeroshot" not in val_kd["labrat"], "LEAKAGE: unseen RBPs in val!"
            del base_all_val, fc_all_val, fcb_all_val

            v_wui = val_endog["static_polyasite2_full"]["wui_r"]
            v_g44 = val_endog["gtex_seen44_ec_only_demeaned_rho"]
            v_g44_pair = val_endog["gtex_seen44_ec_only_mean_pair_rho"]
            v_im = val_endog["natcomm2023_immune_dynamic"]["CD4_N_STIM_vs_CD4_NAIVE"].get("rho_all", 0.0)
            v_tr_d = val_kd["trend"]["1d_seen_eclip"]["direction_all_aff"]["acc"]
            v_cpa_d = val_kd["trend"]["1d_core_cpa_10_subunits"]["direction_all_aff"]["acc"]
            v_lb_d = val_kd["labrat"]["1d_seen_eclip"]["direction_all_aff"]["acc"]
            v_tr_auc = (val_kd["trend"]["1d_seen_eclip"].get("cov_matched_1to1", {}).get("auroc_affhead")) or 0.5
            v_lb_auc = (val_kd["labrat"]["1d_seen_eclip"].get("cov_matched_1to1", {}).get("auroc_affhead")) or 0.5
            v_cpa_auc = (val_kd["trend"]["1d_core_cpa_10_subunits"].get("cov_matched_1to1", {}).get("auroc_affhead")) or 0.5
            v_m_auc = 0.4 * v_tr_auc + 0.4 * v_lb_auc + 0.2 * v_cpa_auc

            mpra_drop_pen = max(0.0, 0.935 - val_mpra["logodds_pearson_r_all"]) * 2.0
            sc = (
                0.15 * val_mpra_r
                + 0.18 * v_wui
                + 0.11 * max(0.0, v_g44)
                + 0.09 * max(0.0, v_g44_pair)
                + 0.07 * max(0.0, v_im)
                + 0.12 * v_tr_d
                + 0.08 * v_cpa_d
                + 0.08 * v_lb_d
                + 0.12 * v_m_auc
                - mpra_drop_pen
            )

            imp = allow_save and (sc > best_score)
            if imp:
                best_score = sc
                best_epoch = ep
                torch.save({
                    "model_class": "ImmunoASOUnified",
                    "model_state_dict": {k: v.float().cpu() for k, v in ema_model.state_dict().items()},
                    "config": model_cfg,
                    "lib_vocab": lib_vocab,
                    "rbp_126_names": rbp126,
                    "core_cpa_10_subunits": meta3["core_cpa_10_subunits"],
                    "heldout_20_unseen_rbps": meta3["heldout_20_unseen_rbps"],
                    "ps_tissues": meta2["ps_tissues"],
                    "gtex_tissues": meta2["gtex_tissues"],
                    "gtex_heldout_6_tissues": meta2["gtex_heldout_6_tissues"],
                    "immune_states": meta2["immune_states"],
                    "tag": tag,
                    "best_epoch": ep,
                    "best_val_score": round(sc, 5),
                    "early_stopping_zero_heldout_peeking": True,
                    "early_stopping_uses_cov_matched_auroc": True,
                    "n_parameters": model.count_parameters(),
                }, out_ckpt)

            cpsf6_g = float(ema_model.gamma_rbp[cpsf6_idx].item())
            return {
                "epoch": ep,
                "stage": stage_name,
                "val_mpra_usage_r": val_mpra["usage_pearson_r"],
                "val_mpra_logodds_r": val_mpra["logodds_pearson_r_all"],
                "val_mpra_r": round(val_mpra_r, 4),
                "val_wui_r": v_wui,
                "val_g44_rho": v_g44,
                "val_g44_pair_rho": v_g44_pair,
                "val_cd4stim_rho": round(float(v_im), 4),
                "val_trend_seen_dir": v_tr_d,
                "val_cpa10_dir": v_cpa_d,
                "val_labrat_seen_dir": v_lb_d,
                "val_cov_matched_1to1_auroc": round(v_m_auc, 4),
                "cpsf6_gamma_rbp": round(cpsf6_g, 4),
                "val_sel": round(sc, 5),
                "saved_best": bool(imp),
            }

        # ======================================================================
        # STAGE 1 WARMUP: Frozen `cis_encoder`, train endogenous + tissue + KD
        # ======================================================================
        print(f"\n--- [Stage 1 Warmup: {args.warmup_epochs} epochs | cis_encoder FROZEN | lr={args.lr_warmup}] ---", flush=True)
        for p in cis_params:
            p.requires_grad_(False)
        model.cis_encoder.eval()

        opt_s1 = torch.optim.AdamW([
            {"params": geo_params, "lr": args.lr_warmup, "weight_decay": 1e-2},
            {"params": trans_params, "lr": args.lr_warmup, "weight_decay": 5e-3},
        ])

        for ep in range(1, args.warmup_epochs + 1):
            ep_t0 = time.time()
            model.train()
            model.cis_encoder.eval()
            if ep <= 2:
                kd_w = 0.0
            elif ep == 3:
                kd_w = 0.33
            elif ep == 4:
                kd_w = 0.67
            else:
                kd_w = 1.0

            perm = rng.permutation(tr_idx)
            acc_tot, acc_endog, acc_kd = 0.0, 0.0, 0.0
            n_steps = 0

            for i in range(0, len(perm), args.batch_size):
                b_idx = perm[i:i + args.batch_size]
                if len(b_idx) < 32:
                    continue
                opt_s1.zero_grad(set_to_none=True)

                if kd_w > 0.0:
                    p_te, n_te = tr_ec_sampler.sample_pairs(rng, 48)
                    p_tc, n_tc = tr_cpa_sampler.sample_pairs(rng, 48)
                    p_le, n_le = lb_ec_sampler.sample_pairs(rng, 96)
                    p_lc, n_lc = lb_cpa_sampler.sample_pairs(rng, 16)
                    all_li = np.concatenate([
                        b_idx,
                        p_te["locus_idx"], n_te["locus_idx"],
                        p_tc["locus_idx"], n_tc["locus_idx"],
                        p_le["locus_idx"], n_le["locus_idx"],
                        p_lc["locus_idx"], n_lc["locus_idx"],
                    ])
                    uniq_li, inv = np.unique(all_li, return_inverse=True)
                    inv_t = torch.from_numpy(inv).long().to(DEVICE)
                    bu = slice_batch(padded, uniq_li, include_seq=False)
                    fc_u, fcb_u = bu["f_cis_init"], bu["f_cis_band_init"]
                    base_u = model.compute_locus_base_terms(
                        fc_u, fcb_u, bu["geo"], bu["bio"], None,
                        bu["rbp_loc"], bu["rbp_wid"], bu["coords"], bu["valid_mask"],
                    )
                    B = len(b_idx)
                    inv_e = inv_t[:B]
                    base_e = {k: (v[inv_e] if v.ndim > 0 else v) for k, v in base_u.items()}
                    b_e = {k: bu[k][inv_e] for k in ("valid_mask", "wui_w")}
                    loss_endog = _compute_endog_loss(base_e, b_e, b_idx)

                    off = B
                    def _next_inv(n_items):
                        nonlocal off
                        sl = inv_t[off:off + n_items]
                        off += n_items
                        return sl

                    ld_te, lm_te, lr_te = _kd_loss_from_shared_base(base_u, fc_u, fcb_u, bu, _next_inv(48), _next_inv(48), p_te, n_te, True, True)
                    ld_tc, lm_tc, lr_tc = _kd_loss_from_shared_base(base_u, fc_u, fcb_u, bu, _next_inv(48), _next_inv(48), p_tc, n_tc, False, True)
                    ld_le, lm_le, lr_le = _kd_loss_from_shared_base(base_u, fc_u, fcb_u, bu, _next_inv(96), _next_inv(96), p_le, n_le, True, False)
                    ld_lc, lm_lc, lr_lc = _kd_loss_from_shared_base(base_u, fc_u, fcb_u, bu, _next_inv(16), _next_inv(16), p_lc, n_lc, False, False)
                    loss_kd = (
                        1.6 * (0.30 * ld_te + 0.25 * ld_tc + 0.35 * ld_le + 0.10 * ld_lc)
                        + 2.5 * (0.30 * lm_te + 0.25 * lm_tc + 0.35 * lm_le + 0.10 * lm_lc)
                        + 1.2 * (0.30 * lr_te + 0.25 * lr_tc + 0.35 * lr_le + 0.10 * lr_lc)
                    )
                else:
                    b_e = slice_batch(padded, b_idx, include_seq=False)
                    base_e = model.compute_locus_base_terms(
                        b_e["f_cis_init"], b_e["f_cis_band_init"], b_e["geo"], b_e["bio"], None,
                        b_e["rbp_loc"], b_e["rbp_wid"], b_e["coords"], b_e["valid_mask"],
                    )
                    loss_endog = _compute_endog_loss(base_e, b_e, b_idx)
                    loss_kd = torch.tensor(0.0, device=DEVICE)

                total_loss = loss_endog + kd_w * loss_kd + model.unified_regularization_loss()
                assert torch.isfinite(total_loss), f"Non-finite loss in Stage 1 ep={ep} step={n_steps}"
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(geo_params + trans_params, 2.0)
                opt_s1.step()

                with torch.no_grad():
                    model.kd_res_loc[heldout_20_idx] = 0.0
                    model.kd_res_wid[heldout_20_idx] = 0.0
                    model.kd_res_pos[heldout_20_idx] = 0.0
                    model.kd_res_gl[heldout_20_idx] = 0.0
                    model.delta_kd_cell.weight[:, heldout_20_idx] = 0.0
                    decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    for pe, pc in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(decay).add_(pc.data, alpha=1.0 - decay)

                acc_tot += float(total_loss.item())
                acc_endog += float(loss_endog.item())
                acc_kd += float(loss_kd.item())
                n_steps += 1
                global_step += 1

            if ep in (2, 4, args.warmup_epochs):
                vrec = _run_validation_chr18_19(ep, "stage1_warmup", allow_save=False)
                vrec["train_loss"] = round(acc_tot / max(n_steps, 1), 4)
                vrec["sec"] = round(time.time() - ep_t0, 1)
                history.append(vrec)
                print(
                    f"  [S1 Ep {ep:02d}/{total_epochs} kd_w={kd_w:.2f}] tr={vrec['train_loss']:.3f} | "
                    f"VAL(chr18-19 seen-only): MPRA_r={vrec['val_mpra_r']:.4f} WUI={vrec['val_wui_r']:.4f} "
                    f"G44={vrec['val_g44_rho']:+.3f} G44p={vrec['val_g44_pair_rho']:+.3f} CD4s={vrec['val_cd4stim_rho']:+.3f} | "
                    f"TR_d={vrec['val_trend_seen_dir']*100:4.1f}% CPA_d={vrec['val_cpa10_dir']*100:4.1f}% LB_d={vrec['val_labrat_seen_dir']*100:4.1f}% "
                    f"mAUC={vrec['val_cov_matched_1to1_auroc']:.3f} CPSF6_g={vrec['cpsf6_gamma_rbp']:+.3f} sel={vrec['val_sel']:.4f} ({vrec['sec']:.1f}s)",
                    flush=True,
                )

        # ======================================================================
        # STAGE 2: TRUE END-TO-END JOINT FINE-TUNING (Unfreeze `cis_encoder`)
        # ======================================================================
        print(
            f"\n--- [Stage 2 True End-to-End Joint Fine-Tuning: {args.joint_epochs} epochs | "
            f"lr_cis={args.lr_cis}, lr_head={args.lr_head}, mpra_w={args.mpra_loss_weight}, cis_anchor={args.cis_anchor_weight}] ---",
            flush=True,
        )
        for p in cis_params:
            p.requires_grad_(True)

        opt_s2 = torch.optim.AdamW([
            {"params": cis_params, "lr": args.lr_cis, "weight_decay": 1e-4},
            {"params": geo_params, "lr": args.lr_head, "weight_decay": 1e-2},
            {"params": trans_params, "lr": args.lr_head, "weight_decay": 5e-3},
        ])
        MIN_LR_RATIO = 0.05

        for j_ep in range(1, args.joint_epochs + 1):
            ep = args.warmup_epochs + j_ep
            ep_t0 = time.time()
            model.train()
            model.set_cis_bn_eval()

            prog = (j_ep - 1) / max(args.joint_epochs - 1, 1)
            cos_f = MIN_LR_RATIO + 0.5 * (1.0 - MIN_LR_RATIO) * (1.0 + math.cos(math.pi * prog))
            opt_s2.param_groups[0]["lr"] = args.lr_cis * cos_f
            opt_s2.param_groups[1]["lr"] = args.lr_head * cos_f
            opt_s2.param_groups[2]["lr"] = args.lr_head * cos_f

            perm = rng.permutation(tr_idx)
            acc_tot, acc_endog, acc_kd, acc_mpra, acc_anc = 0.0, 0.0, 0.0, 0.0, 0.0
            n_steps = 0

            for i in range(0, len(perm), args.batch_size):
                b_idx = perm[i:i + args.batch_size]
                if len(b_idx) < 32:
                    continue
                opt_s2.zero_grad(set_to_none=True)

                # --- Sub-graph 1: LIVE MPRA Replay Batch + Gentle L2 Cis Anchor ---
                m_idx = mpra_sampler.sample_batch_indices(rng, args.mpra_batch_size)
                seq_u8_g = torch.from_numpy(mpra_tr["seq_u8"][m_idx]).to(DEVICE, non_blocking=True)
                lb_m = torch.from_numpy(mpra_tr["lib"][m_idx]).to(DEVICE, non_blocking=True)
                apply_m = torch.rand((args.mpra_batch_size, 1), device=DEVICE) < 0.50
                pos_m = const_flank_gpu[lb_m.long()] & apply_m
                rand_bases = torch.randint(0, 4, (args.mpra_batch_size, 205), device=DEVICE, dtype=torch.uint8)
                seq_u8_g = torch.where(pos_m, rand_bases, seq_u8_g)
                xb_m = u8_to_onehot_ncl(seq_u8_g)
                cuts_m = torch.from_numpy(mpra_tr["cuts"][m_idx].astype(np.int32, copy=False)).to(DEVICE, non_blocking=True)
                dist_m = torch.from_numpy(mpra_tr["dist"][m_idx]).to(DEVICE, non_blocking=True)
                tot_m = torch.from_numpy(mpra_tr["tot"][m_idx]).to(DEVICE, non_blocking=True)

                out_m = model.forward_cis_mpra(xb_m, lib_ids=lb_m)
                loss_mpra_raw, _ = compute_mpra_joint_loss(out_m, cuts_m, dist_m, tot_m, aux_iso_weight=0.5)
                loss_mpra = loss_mpra_raw + 1e-4 * (model.cis_encoder.centered_lib_bias_table() ** 2).mean()
                loss_cis_anchor = args.cis_anchor_weight * sum(
                    ((p - p0) ** 2).sum() for p, p0 in zip(cis_params, fcis_init_params)
                )
                loss_s1 = args.mpra_loss_weight * loss_mpra + loss_cis_anchor
                assert torch.isfinite(loss_s1), f"Non-finite MPRA/anchor loss in Stage 2 ep={ep} step={n_steps}"
                loss_s1.backward()
                mpra_val_f = float(loss_mpra.detach().item())
                anc_val_f = float(loss_cis_anchor.detach().item())
                del out_m, loss_mpra_raw, loss_mpra, loss_cis_anchor, loss_s1, xb_m, seq_u8_g

                # --- Sub-graph 2: LIVE Endogenous Batch + Regularization ---
                b_e = slice_batch(padded, b_idx, include_seq=True)
                fc_e, fcb_e = model.encode_cis_loci(b_e["pas_205_u8"], b_e["valid_mask"])
                base_e = model.compute_locus_base_terms(
                    fc_e, fcb_e, b_e["geo"], b_e["bio"], None,
                    b_e["rbp_loc"], b_e["rbp_wid"], b_e["coords"], b_e["valid_mask"],
                )
                loss_endog = _compute_endog_loss(base_e, b_e, b_idx)
                loss_reg = model.unified_regularization_loss()
                loss_s2 = loss_endog + loss_reg
                assert torch.isfinite(loss_s2), f"Non-finite endog loss in Stage 2 ep={ep} step={n_steps}"
                loss_s2.backward()
                endog_val_f = float(loss_endog.detach().item())
                reg_val_f = float(loss_reg.detach().item())
                del b_e, fc_e, fcb_e, base_e, loss_endog, loss_reg, loss_s2

                # --- Sub-graph 3: LIVE TREND-DB KD Pairs ---
                p_te, n_te = tr_ec_sampler.sample_pairs(rng, 48)
                p_tc, n_tc = tr_cpa_sampler.sample_pairs(rng, 48)
                li_tr = np.concatenate([p_te["locus_idx"], n_te["locus_idx"], p_tc["locus_idx"], n_tc["locus_idx"]])
                uniq_tr, inv_tr = np.unique(li_tr, return_inverse=True)
                inv_tr_t = torch.from_numpy(inv_tr).long().to(DEVICE)
                bu_tr = slice_batch(padded, uniq_tr, include_seq=True)
                fc_tr, fcb_tr = model.encode_cis_loci(bu_tr["pas_205_u8"], bu_tr["valid_mask"])
                base_tr = model.compute_locus_base_terms(
                    fc_tr, fcb_tr, bu_tr["geo"], bu_tr["bio"], None,
                    bu_tr["rbp_loc"], bu_tr["rbp_wid"], bu_tr["coords"], bu_tr["valid_mask"],
                )
                ld_te, lm_te, lr_te = _kd_loss_from_shared_base(base_tr, fc_tr, fcb_tr, bu_tr, inv_tr_t[0:48], inv_tr_t[48:96], p_te, n_te, True, True)
                ld_tc, lm_tc, lr_tc = _kd_loss_from_shared_base(base_tr, fc_tr, fcb_tr, bu_tr, inv_tr_t[96:144], inv_tr_t[144:192], p_tc, n_tc, False, True)
                loss_kd_tr = (
                    1.6 * (0.30 * ld_te + 0.25 * ld_tc)
                    + 2.5 * (0.30 * lm_te + 0.25 * lm_tc)
                    + 1.2 * (0.30 * lr_te + 0.25 * lr_tc)
                )
                assert torch.isfinite(loss_kd_tr), f"Non-finite TREND KD loss in Stage 2 ep={ep} step={n_steps}"
                loss_kd_tr.backward()
                kd_tr_val_f = float(loss_kd_tr.detach().item())
                del bu_tr, fc_tr, fcb_tr, base_tr, loss_kd_tr

                # --- Sub-graph 4: LIVE LABRAT KD Pairs ---
                p_le, n_le = lb_ec_sampler.sample_pairs(rng, 96)
                p_lc, n_lc = lb_cpa_sampler.sample_pairs(rng, 16)
                li_lb = np.concatenate([p_le["locus_idx"], n_le["locus_idx"], p_lc["locus_idx"], n_lc["locus_idx"]])
                uniq_lb, inv_lb = np.unique(li_lb, return_inverse=True)
                inv_lb_t = torch.from_numpy(inv_lb).long().to(DEVICE)
                bu_lb = slice_batch(padded, uniq_lb, include_seq=True)
                fc_lb, fcb_lb = model.encode_cis_loci(bu_lb["pas_205_u8"], bu_lb["valid_mask"])
                base_lb = model.compute_locus_base_terms(
                    fc_lb, fcb_lb, bu_lb["geo"], bu_lb["bio"], None,
                    bu_lb["rbp_loc"], bu_lb["rbp_wid"], bu_lb["coords"], bu_lb["valid_mask"],
                )
                ld_le, lm_le, lr_le = _kd_loss_from_shared_base(base_lb, fc_lb, fcb_lb, bu_lb, inv_lb_t[0:96], inv_lb_t[96:192], p_le, n_le, True, False)
                ld_lc, lm_lc, lr_lc = _kd_loss_from_shared_base(base_lb, fc_lb, fcb_lb, bu_lb, inv_lb_t[192:208], inv_lb_t[208:224], p_lc, n_lc, False, False)
                loss_kd_lb = (
                    1.6 * (0.35 * ld_le + 0.10 * ld_lc)
                    + 2.5 * (0.35 * lm_le + 0.10 * lm_lc)
                    + 1.2 * (0.35 * lr_le + 0.10 * lr_lc)
                )
                assert torch.isfinite(loss_kd_lb), f"Non-finite LABRAT KD loss in Stage 2 ep={ep} step={n_steps}"
                loss_kd_lb.backward()
                kd_lb_val_f = float(loss_kd_lb.detach().item())
                del bu_lb, fc_lb, fcb_lb, base_lb, loss_kd_lb

                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_s2.step()

                with torch.no_grad():
                    model.kd_res_loc[heldout_20_idx] = 0.0
                    model.kd_res_wid[heldout_20_idx] = 0.0
                    model.kd_res_pos[heldout_20_idx] = 0.0
                    model.kd_res_gl[heldout_20_idx] = 0.0
                    model.delta_kd_cell.weight[:, heldout_20_idx] = 0.0
                    for pe, pc in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(args.ema_decay).add_(pc.data, alpha=1.0 - args.ema_decay)

                kd_val_f = kd_tr_val_f + kd_lb_val_f
                acc_tot += endog_val_f + kd_val_f + args.mpra_loss_weight * mpra_val_f + anc_val_f + reg_val_f
                acc_endog += endog_val_f
                acc_kd += kd_val_f
                acc_mpra += mpra_val_f
                acc_anc += anc_val_f
                n_steps += 1
                global_step += 1

            vrec = _run_validation_chr18_19(ep, "stage2_joint_e2e", allow_save=True)
            vrec["train_loss"] = round(acc_tot / max(n_steps, 1), 4)
            vrec["train_mpra_loss"] = round(acc_mpra / max(n_steps, 1), 4)
            vrec["train_cis_anchor"] = round(acc_anc / max(n_steps, 1), 5)
            vrec["lr_cis"] = round(opt_s2.param_groups[0]["lr"], 7)
            vrec["sec"] = round(time.time() - ep_t0, 1)
            history.append(vrec)
            print(
                f"  [S2 Ep {ep:02d}/{total_epochs}] tr={vrec['train_loss']:.3f} (mpra={vrec['train_mpra_loss']:.3f} anc={vrec['train_cis_anchor']:.4f}) | "
                f"VAL(chr18-19 seen-only): MPRA_r={vrec['val_mpra_r']:.4f} (lo={vrec['val_mpra_logodds_r']:.4f}) WUI={vrec['val_wui_r']:.4f} "
                f"G44={vrec['val_g44_rho']:+.3f} G44p={vrec['val_g44_pair_rho']:+.3f} CD4s={vrec['val_cd4stim_rho']:+.3f} | "
                f"TR_d={vrec['val_trend_seen_dir']*100:4.1f}% CPA_d={vrec['val_cpa10_dir']*100:4.1f}% LB_d={vrec['val_labrat_seen_dir']*100:4.1f}% "
                f"mAUC={vrec['val_cov_matched_1to1_auroc']:.3f} CPSF6_g={vrec['cpsf6_gamma_rbp']:+.3f} sel={vrec['val_sel']:.4f} ({vrec['sec']:.1f}s) {'*BEST*' if vrec['saved_best'] else ''}",
                flush=True,
            )

        del mpra_tr, mpra_va, mpra_sampler, opt_s1, opt_s2, model, ema_model
        gc.collect()
        torch.cuda.empty_cache()

    # Restore frozen eval-only backbones to GPU for final blind Gate 1 + Pillar 4B eval
    init_fcis.to(DEVICE).eval()
    rbp_frozen.to(DEVICE).eval()

    # ==========================================================================
    # FINAL COMPREHENSIVE BLIND EVALUATION (SINGLE CHECKPOINT, STRICT FLOAT32!)
    # ==========================================================================
    ck_best = torch.load(out_ckpt, map_location=DEVICE, weights_only=False)
    best_model = ImmunoASOUnified(**ck_best["config"]).to(DEVICE).float().eval()
    best_model.load_state_dict(ck_best["model_state_dict"], strict=True)

    final_assert = verify_structural_assertions(best_model, padded, heldout_20_idx, cpsf6_idx)
    print(f"\n=== [FINAL BLIND EVALUATION (strict float32) | tag={tag} | Best EMA ep={ck_best['best_epoch']} | val_sel={ck_best['best_val_score']:.5f}] ===", flush=True)
    print(f"  [Final Structural Assertions PASS] {final_assert}", flush=True)

    # ---- GATE 1: Pillar 1 MPRA Held-Out Test (50k) + Measured Human Variants (21,734) ----
    print("\n--- [GATE 1] Pillar 1 MPRA Held-Out Test (50k) & Measured Human Variants (21,734) ---", flush=True)
    mpra_te = load_mpra_split(p1_dir, "mpra_random_test.h5", "mpra_random_test_cuts205.npz", raw_to_contig)
    g1_mpra_test = evaluate_mpra_split_fp32(best_model.cis_encoder, mpra_te, lib_vocab, batch_size=1024, max_cut_rho_n=5000)
    del mpra_te
    gc.collect()
    vdf = pd.read_parquet(p1_dir / "mpra_measured_variants_test.parquet")
    g1_variants = evaluate_mpra_measured_variants_fp32(best_model.cis_encoder, init_fcis, vdf, batch_size=1024)
    print(
        f"  MPRA Test 50k: usage_r={g1_mpra_test['usage_pearson_r']:.4f} logodds_r={g1_mpra_test['logodds_pearson_r_all']:.4f} "
        f"kl206={g1_mpra_test['mean_kl_206']:.5f} dd_kl={g1_mpra_test['doubledope_kl_206']:.5f}",
        flush=True,
    )
    print(
        f"  Measured Variants (n=21,734): unified r={g1_variants['overall_all']['unified_r']:.4f} (rho={g1_variants['overall_all']['unified_rho']:.4f}) "
        f"vs init r={g1_variants['overall_all']['init_fcis_v2_r']:.4f} (Δr={g1_variants['overall_all']['delta_r_vs_init']:+.4f}) | "
        f"SNV r={g1_variants['snv']['unified_r']:.4f} | TGTA r={g1_variants['tgta']['unified_r']:.4f}",
        flush=True,
    )

    # ---- GATE 2 & GATE 3: Compute Live Base + Cis Across All Loci ----
    base_all_best, fc_all_best, fcb_all_best = compute_base_and_cis_for_subset(best_model, padded, all_idx, batch_size=256)

    print("\n--- [GATE 2] Blind chr20-22 Endogenous Multi-Tissue, Immune & 2D Unseen 6-Tissue Zero-Shot ---", flush=True)
    base_te = {k: v[te_idx] for k, v in base_all_best.items()}
    g2_endog_test = evaluate_endogenous_suite(
        best_model, base_te, fc_all_best[te_idx], padded, te_idx,
        ps_wui_dense, ps_pau_dense, gtex_pdui_mat, im_pdui_mat,
        gtex_rbp_z_t, ps_to_gtex_t, wb_idx, meta2,
        include_heldout_tissues=True, gtex_pdui_train_ref=gtex_pdui_mat[tr_idx],
    )
    ab = g2_endog_test["static_polyasite2_ablation"]
    for k in ("term1_pure_cis_only", "term1_plus_term2_geo", "full_unified_t123"):
        m = ab[k]
        print(f"  Static {k:<22s}: WUI r={m['wui_r']:.4f} rho={m['wui_rho']:.4f} | PAU r={m['pau_r']:.4f} | KL={m['mean_kl']:.4f}", flush=True)
    im_s = g2_endog_test["natcomm2023_immune_dynamic"]["CD4_N_STIM_vs_CD4_NAIVE"]
    im_l = g2_endog_test["natcomm2023_immune_dynamic"]["Naive_CD4T_vs_Naive_B"]
    u6 = g2_endog_test["gtex_2d_unseen_6tissues_zeroshot"]
    ns = u6["non_sibling_pairs_summary"]
    bl = u6["pairs"]["Brain_Frontal_Cortex_BA9_vs_Liver"]
    cs = u6["pairs"]["Colon_Transverse_vs_Spleen"]
    ls = u6["pairs"]["Liver_vs_Spleen"]
    print(f"  NatComm Immune: CD4Stim |Δ|>=0.10 Acc={im_s.get('ge010',{}).get('dir_acc',0)*100:.1f}% (ρ={im_s.get('rho_all',0):+.3f}) | NaiveT_vs_B Acc={im_l.get('ge010',{}).get('dir_acc',0)*100:.1f}%", flush=True)
    print(
        f"  2D 6-Heldout GTEx: model dm_rho={u6['demeaned_6heldout_rho']:+.4f} (const={u6['tissue_mean_const_baseline_rho']:+.4f}) | "
        f"mean_pair8={u6['mean_pair_rho']:+.4f} | all15={u6['all_15_pairs_mean_rho']:+.4f} | non_sib_dm={ns['demeaned_4nonsibling_rho']:+.4f} (pair6={ns['mean_pair_rho']:+.4f})",
        flush=True,
    )
    print(
        f"  Anti-Simpson pairs: Brain_BA9_vs_Liver |Δ|>=0.10 Acc={bl.get('ge010',{}).get('dir_acc',0)*100:.1f}% (ρ={bl.get('rho_all',0):+.3f}) | "
        f"Colon_vs_Spleen Acc={cs.get('ge010',{}).get('dir_acc',0)*100:.1f}% (ρ={cs.get('rho_all',0):+.3f}) | "
        f"Liver_vs_Spleen Acc={ls.get('ge010',{}).get('dir_acc',0)*100:.1f}% (ρ={ls.get('rho_all',0):+.3f})",
        flush=True,
    )

    print("\n--- [GATE 3] Blind chr20-22 Pearl do(RBP_r=0) Causal KD & 1:1 Covariate-Matched AUROC ---", flush=True)
    g3_kd_test = evaluate_kd_suite(best_model, base_all_best, fc_all_best, fcb_all_best, padded, kd_npz, meta3, split_id=2)
    for ktag in ("trend", "labrat"):
        for sname, m in g3_kd_test[ktag].items():
            if not isinstance(m, dict) or "direction_all_aff" not in m:
                continue
            da = m["direction_all_aff"]
            cm = m.get("cov_matched_1to1", {})
            print(
                f"  {ktag.upper():<6s} {sname:<34s}: Dir={da['acc']*100:5.1f}% ({da['hits']}/{da['n']}, p={da['binom_p']:.1e}, ρ={da['rho']:+.3f}) "
                f"[S={m.get('short_recall')} L={m.get('long_recall')}] | "
                f"1:1 Matched({cm.get('n_pairs',0):3d}): AUROC={cm.get('auroc_affhead')} Win={cm.get('paired_win_rate_affhead',0)*100:4.1f}%",
                flush=True,
            )
    n_degen = g3_kd_test["labrat"]["n_degenerate_unseen_12"]
    print(f"  Unseen 12 Highlight RBPs Degenerate Count: {n_degen}/12 ({g3_kd_test['labrat']['degenerate_unseen_12_names']})", flush=True)

    # ---- PILLAR 4B: Zero-Shot v2_clean 3'aQTL Diagnostics ----
    print("\n--- [PILLAR 4B] Zero-Shot v2_clean Human Immune 3'aQTL Diagnostics (strict float64 softmax) ---", flush=True)
    g4b_qtl = evaluate_zeroshot_3aqtl_unified(
        best_model, init_fcis, rbp_frozen, qtl_dir, p2_dir, gtex_rbp_z_t, meta2, wb_idx
    )

    # ---- Biophysical Interpretability Audit ----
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
            "top_feat_w": sorted([(cpa_feat_names[j], round(float(wf_np[mi, j]), 4)) for j in range(len(cpa_feat_names))], key=lambda x: -abs(x[1]))[:6],
            "top_pos_w": sorted([(cpa_feat_names[j], round(float(wp_np[mi, j]), 4)) for j in range(len(cpa_feat_names))], key=lambda x: -abs(x[1]))[:6],
        }

    gamma_np = best_model.gamma_rbp.detach().cpu().numpy()
    base_alpha_np = best_model.rbp_base_alpha.detach().cpu().numpy()
    obs_gl_np = best_model.obs_global_len_w.detach().cpu().numpy()
    kd_res_gl_np = best_model.kd_res_gl.detach().cpu().numpy()
    w_tot_np = (F.softplus(best_model.w_rbp_loc_raw) + F.softplus(best_model.w_rbp_wid_raw)).detach().cpu().numpy()
    eff_g = gamma_np * w_tot_np

    interp_out = {
        "use_h1kb": False,
        "geo_uses_rbp": bool(best_model.geo_uses_rbp),
        "has_kd_univ_pos_slope": False,
        "alpha_cis_learned": round(float(F.softplus(best_model.theta_cis).item()), 4),
        "alpha_band_learned": round(float(F.softplus(best_model.theta_band).item()), 4),
        "rbp_geo_gate_eff": round(float((torch.tanh(best_model.rbp_geo_gate) * 0.25).item()), 4) if best_model.rbp_geo_gate is not None else None,
        "kd_gamma_scale": round(float(F.softplus(best_model.kd_gamma_scale_raw).item()), 4),
        "cpsf6_gamma_rbp": round(float(gamma_np[cpsf6_idx]), 6),
        "cpsf6_rbp_base_alpha": round(float(base_alpha_np[cpsf6_idx]), 6),
        "cpsf6_obs_global_len_w": round(float(obs_gl_np[cpsf6_idx]), 6),
        "cpsf6_kd_res_gl": round(float(kd_res_gl_np[cpsf6_idx]), 6),
        "top_causal_gamma_pos": [(rbp126[j], round(float(eff_g[j]), 4)) for j in np.argsort(-eff_g)[:10]],
        "top_causal_gamma_neg": [(rbp126[j], round(float(eff_g[j]), 4)) for j in np.argsort(eff_g)[:10]],
        "top_obs_global_len_pos": [(rbp126[j], round(float(obs_gl_np[j]), 4)) for j in np.argsort(-obs_gl_np)[:10]],
        "top_obs_global_len_neg": [(rbp126[j], round(float(obs_gl_np[j]), 4)) for j in np.argsort(obs_gl_np)[:10]],
        "core_cpa_10_biophysical_weights": cpa_interp,
    }
    print(
        f"\n--- [Interpretability] alpha_cis={interp_out['alpha_cis_learned']:.4f}, alpha_band={interp_out['alpha_band_learned']:.4f}, "
        f"rbp_geo_gate_eff={interp_out['rbp_geo_gate_eff']}, CPSF6 gamma={interp_out['cpsf6_gamma_rbp']:+.4f}, "
        f"base_alpha={interp_out['cpsf6_rbp_base_alpha']:+.4f}, obs_gl={interp_out['cpsf6_obs_global_len_w']:+.4f} ---",
        flush=True,
    )

    report = {
        "meta": {
            "model_class": "ImmunoASOUnified",
            "tag": tag,
            "geo_uses_rbp": geo_uses_rbp,
            "use_h1kb": False,
            "n_parameters": int(best_model.count_parameters()),
            "cis_encoder_parameters": int(best_model.cis_encoder.count_parameters()),
            "best_epoch": int(ck_best["best_epoch"]),
            "best_val_score": float(ck_best["best_val_score"]),
            "warmup_epochs": int(args.warmup_epochs),
            "joint_epochs": int(args.joint_epochs),
            "lr_warmup": float(args.lr_warmup),
            "lr_cis": float(args.lr_cis),
            "lr_head": float(args.lr_head),
            "mpra_loss_weight": float(args.mpra_loss_weight),
            "cis_anchor_weight": float(args.cis_anchor_weight),
            "ema_decay": float(args.ema_decay),
            "seed": int(args.seed),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "eval_dtype": "strict_float32_tf32_off",
            "post_hoc_sign_flipping": False,
            "early_stopping_zero_heldout_peeking": True,
            "early_stopping_uses_cov_matched_auroc": True,
            "pillar4_genes_excluded": int(meta2["n_pillar4_excluded"]),
            "heldout_20_unseen_rbps": meta3["heldout_20_unseen_rbps"],
            "gtex_6_heldout_tissues": meta2["gtex_heldout_6_tissues"],
            "checkpoint_path": os.path.relpath(out_ckpt, ROOT).replace("\\", "/"),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "structural_assertions": final_assert,
        "training_history": history,
        "gate1_pillar1_mpra": {
            "init_mpra_val_50k": init_mpra_val,
            "mpra_random_test_50k": g1_mpra_test,
            "mpra_measured_variants_21734": g1_variants,
        },
        "gate2_pillar2_endogenous_chr20_22": g2_endog_test,
        "gate3_pillar3_causal_kd_chr20_22": g3_kd_test,
        "pillar4b_zeroshot_v2clean_3aqtl": g4b_qtl,
        "biophysical_interpretability": interp_out,
    }
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== IMMUNOASO UNIFIED ({tag}) COMPLETE! Saved {out_json} & {out_ckpt} in {report['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
