#!/usr/bin/env python3
"""Phase 1B: CausalAPA v4 Trainer & Zero-Leakage Evaluator (ESM-2 + GEARS GNN + RBP263 Spatial).

Trains and evaluates `CausalAPAv4` strictly on finite non-NA GSE290282 tandem-3'UTR
knockdown perturbation data (33 QC-pass RBPs with >=50% KD efficiency):
  - Zero-leakage data hygiene:
      * Strict chromosome split: train=chr1..17, val=chr18..19, test=chr20..22.
      * Pillar-4 blind holdout genes (+/-10 kb) excluded from train & val.
      * Ensembl chr20-22 paralogs (perc_id >= 30%) excluded from train.
      * RBPFoundationEncoder263 run strictly with `extract_intrinsic()` (assay_bias=0).
      * CisEncoderV2 run strictly with `lib_ids=None`.
      * RBP-RBP CLIP co-occupancy graph computed strictly on train (chr1-17) genes.
  - Evaluates 3 mandatory Route I experiments:
      A. Primary Sequence-Only Benchmark (chr20-22 unseen genes, all 33 QC-pass RBPs +
         8-covered-RBP apples-to-apples comparison against locked Phase 0 baselines).
      B. Double Zero-Shot (5-Fold Leave-RBP-Out AND Strict Paralog-Family Holdout on
         chr20-22 unseen genes with `use_seen_residual=False`), plus ESM-2 / GNN ablation.
      C. Optional Basal-WUI-Anchored Ablation (when baseline control WUI is known).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from immunoaso.models.causal_apa_v2 import CisEncoderV2
from immunoaso.models.causal_apa_v4 import (
    CORE_APA_CONTEXT_RBPS,
    CausalAPAv4,
    N_ZONES,
    compute_causal_apa_v4_loss,
    pool_spatial_zones,
)
from immunoaso.models.rbp_encoder_263 import RBPFoundationEncoder263


BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3
BASE_LUT[ord("t")] = 3
COMP_STR = str.maketrans("ACGTNacgtn", "TGCANtgcan")

CSE_HEXAMERS = (
    "AATAAA", "ATTAAA", "TATAAA", "AGTAAA", "AATACA", "CATAAA",
    "AATATA", "GATAAA", "AATGAA", "AATAAG", "ACTAAA", "AAGAAA",
)

# Biological paralog/complex clusters for strict Leave-Family-Out zero-shot validation
RBP_FAMILY_CLUSTERS = {
    "NUDT21": "CFIm",
    "CPSF6": "CFIm",
    "MBNL1": "MBNL",
    "MBNL2": "MBNL",
    "PCBP1": "PCBP",
    "PCBP3": "PCBP",
    "HNRNPF": "HNRNPFH",
    "HNRNPH2": "HNRNPFH",
    "RBM4": "RBM_FAM",
    "RBM5": "RBM_FAM",
    "RBM10": "RBM_FAM",
    "RBM11": "RBM_FAM",
    "RBM22": "RBM_FAM",
    "RBM42": "RBM_FAM",
    "LSM1": "LSM",
    "LSM10": "LSM",
}


def fetch_oriented_seq(tb, chrom: str, center: int, strand: str, length: int) -> str:
    """Fetch strand-oriented DNA of exact `length` centered at `center` (N-padded at edges)."""
    half = length // 2
    s = center - half
    e = s + length
    clen = tb.chroms()[chrom]
    pad_l = max(0, -s)
    pad_r = max(0, e - clen)
    seq = tb.sequence(chrom, max(0, s), min(clen, e)).upper()
    if pad_l or pad_r:
        seq = ("N" * pad_l) + seq + ("N" * pad_r)
    if strand == "-":
        seq = seq.translate(COMP_STR)[::-1]
    if len(seq) != length:
        seq = (seq + "N" * length)[:length]
    return seq


def seq_str_to_onehot_nl4(seq: str) -> np.ndarray:
    """Strict N -> [0, 0, 0, 0] one-hot (L, 4) float32."""
    arr = BASE_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    oh = np.zeros((len(arr), 4), dtype=np.float32)
    for b in range(4):
        oh[arr == b, b] = 1.0
    return oh


def align_205_cse(seq_1024: str) -> tuple[np.ndarray, float, float]:
    """Align 205-nt CisEncoderV2 input so canonical CSE hexamer starts at index 70.

    Returns:
      oh_4x205: (4, 205) float32 one-hot (N -> [0,0,0,0])
      has_aataaa: 1.0 if canonical AATAAA in [-45, -5] upstream of cleavage center (512)
      has_attaaa: 1.0 if ATTAAA in [-45, -5] upstream of cleavage center
    """
    center = 512
    # Search window [-45, -5] upstream of cleavage site
    up_win = seq_1024[center - 45 : center - 5]
    has_aataaa = 1.0 if "AATAAA" in up_win else 0.0
    has_attaaa = 1.0 if "ATTAAA" in up_win else 0.0

    cse_pos = None
    for hexamer in CSE_HEXAMERS:
        idx = up_win.rfind(hexamer)
        if idx >= 0:
            cse_pos = (center - 45) + idx
            break
    if cse_pos is None:
        cse_pos = center - 20

    s205 = cse_pos - 70
    e205 = s205 + 205
    if s205 < 0:
        sub = ("N" * (-s205)) + seq_1024[:e205]
    elif e205 > len(seq_1024):
        sub = seq_1024[s205:] + ("N" * (e205 - len(seq_1024)))
    else:
        sub = seq_1024[s205:e205]
    oh = seq_str_to_onehot_nl4(sub).T  # (4, 205)
    return oh, has_aataaa, has_attaaa


def load_cis_encoder_v2(ckpt_path: Path, device: torch.device) -> CisEncoderV2:
    """Load frozen CisEncoderV2 from checkpoint cleanly."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict") or ckpt.get("ema_state_dict") or ckpt.get("state_dict") or ckpt
    # Infer channels & dilations if stored in config
    cfg = ckpt.get("config", {})
    channels = int(cfg.get("channels", sd["stem.weight"].shape[0]))
    n_libs = int(cfg.get("n_libraries", sd["lib_bias_206.weight"].shape[0]))
    model = CisEncoderV2(channels=channels, n_libraries=n_libs)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_rbp263_encoder(ckpt_path: Path, device: torch.device) -> tuple[RBPFoundationEncoder263, list[str]]:
    """Load frozen Phase 1A RBPFoundationEncoder263 checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = RBPFoundationEncoder263(
        n_rbps=int(cfg["n_rbps"]),
        n_assays=int(cfg["n_assays"]),
        d_model=int(cfg["d_model"]),
        seq_len=int(cfg["seq_len"]),
        n_spatial_bins=int(cfg["n_spatial_bins"]),
        dropout=float(cfg.get("dropout", 0.12)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, list(ckpt["rbps"])


@torch.no_grad()
def precompute_gene_features(
    unique_genes_df: pd.DataFrame,
    twobit_path: Path,
    rbp_enc: RBPFoundationEncoder263,
    clip_rbps: list[str],
    cis_enc: CisEncoderV2,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Extract frozen RBPFoundationEncoder263 intrinsic spatial features + CisEncoderV2 + DNA geometry."""
    t0 = time.time()
    tb = py2bit.open(str(twobit_path))
    n_genes = len(unique_genes_df)

    prox_1024_list = []
    dist_1024_list = []
    prox_205_list = []
    dist_205_list = []
    geom_base = np.zeros((n_genes, 14), dtype=np.float32)

    try:
        for i, row in enumerate(unique_genes_df.itertuples(index=False)):
            ch = str(row.chrom)
            st = str(row.strand)
            p_coord = int(row.proximal_coord)
            d_coord = int(row.distal_coord)
            span = max(1, int(row.utr_span_bp))

            s_prox = fetch_oriented_seq(tb, ch, p_coord, st, 1024)
            s_dist = fetch_oriented_seq(tb, ch, d_coord, st, 1024)
            prox_1024_list.append(seq_str_to_onehot_nl4(s_prox))
            dist_1024_list.append(seq_str_to_onehot_nl4(s_dist))

            oh_p205, p_aa, p_at = align_205_cse(s_prox)
            oh_d205, d_aa, d_at = align_205_cse(s_dist)
            prox_205_list.append(oh_p205)
            dist_205_list.append(oh_d205)

            # Sequence motifs around proximal & distal PAS (100% DNA-only!)
            p_use = s_prox[512 - 100 : 512 - 25]
            d_use = s_dist[512 - 100 : 512 - 25]
            p_dse = s_prox[512 + 5 : 512 + 60]
            d_dse = s_dist[512 + 5 : 512 + 60]
            p_mid = s_prox[512 - 100 : 512 + 100]
            d_mid = s_dist[512 - 100 : 512 + 100]

            geom_base[i, 0] = math.log1p(span) / 10.0
            # Slots 1, 2, 3 filled by f_cis_prox, f_cis_dist, delta_cis below
            geom_base[i, 4] = p_aa
            geom_base[i, 5] = p_at
            geom_base[i, 6] = d_aa
            geom_base[i, 7] = d_at
            geom_base[i, 8] = p_use.count("TGTA") / 3.0
            geom_base[i, 9] = d_use.count("TGTA") / 3.0
            geom_base[i, 10] = (p_dse.count("T") + 0.5 * p_dse.count("GT")) / max(1, len(p_dse))
            geom_base[i, 11] = (d_dse.count("T") + 0.5 * d_dse.count("GT")) / max(1, len(d_dse))
            geom_base[i, 12] = (p_mid.count("G") + p_mid.count("C")) / max(1, len(p_mid))
            geom_base[i, 13] = (d_mid.count("G") + d_mid.count("C")) / max(1, len(d_mid))
    finally:
        tb.close()

    n_rbps_clip = rbp_enc.n_rbps
    p_loc_prox = np.zeros((n_genes, n_rbps_clip), dtype=np.float32)
    p_wid_prox = np.zeros((n_genes, n_rbps_clip), dtype=np.float32)
    str_prox = np.zeros((n_genes, n_rbps_clip), dtype=np.float32)
    z_prox = np.zeros((n_genes, n_rbps_clip, N_ZONES * 2), dtype=np.float32)

    p_loc_dist = np.zeros((n_genes, n_rbps_clip), dtype=np.float32)
    p_wid_dist = np.zeros((n_genes, n_rbps_clip), dtype=np.float32)
    str_dist = np.zeros((n_genes, n_rbps_clip), dtype=np.float32)
    z_dist = np.zeros((n_genes, n_rbps_clip, N_ZONES * 2), dtype=np.float32)

    for s in range(0, n_genes, batch_size):
        e = min(n_genes, s + batch_size)
        xp = torch.from_numpy(np.stack(prox_1024_list[s:e])).to(device)
        xd = torch.from_numpy(np.stack(dist_1024_list[s:e])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            op = rbp_enc.extract_intrinsic(xp)
            od = rbp_enc.extract_intrinsic(xd)
        p_loc_prox[s:e] = op["p_local"].float().cpu().numpy()
        p_wid_prox[s:e] = op["p_wide"].float().cpu().numpy()
        str_prox[s:e] = op["strength"].float().cpu().numpy()
        z_prox[s:e] = pool_spatial_zones(op["p_spatial"].float()).cpu().numpy()

        p_loc_dist[s:e] = od["p_local"].float().cpu().numpy()
        p_wid_dist[s:e] = od["p_wide"].float().cpu().numpy()
        str_dist[s:e] = od["strength"].float().cpu().numpy()
        z_dist[s:e] = pool_spatial_zones(od["p_spatial"].float()).cpu().numpy()

        # CisEncoderV2 strictly in float32, lib_ids=None
        cp = torch.from_numpy(np.stack(prox_205_list[s:e])).to(device).float()
        cd = torch.from_numpy(np.stack(dist_205_list[s:e])).to(device).float()
        fc_p = cis_enc(cp, lib_ids=None)["f_cis"].cpu().numpy()
        fc_d = cis_enc(cd, lib_ids=None)["f_cis"].cpu().numpy()
        geom_base[s:e, 1] = fc_p / 5.0
        geom_base[s:e, 2] = fc_d / 5.0
        geom_base[s:e, 3] = (fc_d - fc_p) / 5.0

    # Per-gene 15-dim target binding profile per CLIP RBP: [zones_12, p_loc, p_wid, strength]
    bind_prox_clip = np.concatenate(
        [z_prox, p_loc_prox[:, :, None], p_wid_prox[:, :, None], str_prox[:, :, None]], axis=-1
    )  # (G, 263, 15)
    bind_dist_clip = np.concatenate(
        [z_dist, p_loc_dist[:, :, None], p_wid_dist[:, :, None], str_dist[:, :, None]], axis=-1
    )  # (G, 263, 15)

    # Curated low-noise core CPA/APA RBP context (20 RBPs x 2 sites = 40 dims, avoids 1,052-d overfitting!)
    clip_to_i = {r: i for i, r in enumerate(clip_rbps)}
    ctx_idx = [clip_to_i[r] for r in CORE_APA_CONTEXT_RBPS if r in clip_to_i]
    gene_ctx = np.concatenate([p_loc_prox[:, ctx_idx], p_loc_dist[:, ctx_idx]], axis=-1).astype(np.float32)

    print(
        f"[PRECOMP] Extracted RBP263 + CisEncoderV2 + geom for {n_genes} unique genes "
        f"(curated CPA ctx={len(ctx_idx)}x2={gene_ctx.shape[1]}d) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "bind_prox_clip": bind_prox_clip,
        "bind_dist_clip": bind_dist_clip,
        "p_loc_prox": p_loc_prox,
        "p_loc_dist": p_loc_dist,
        "gene_ctx": gene_ctx,
        "ctx_idx": np.asarray(ctx_idx, dtype=np.int64),
        "geom": geom_base,
    }


def build_rbp_graph_and_imputation(
    all_rbps: list[str],
    clip_rbps: list[str],
    esm_l2: np.ndarray,
    train_gene_ploc: np.ndarray,
    top_k: int = 8,
    impute_k: int = 6,
    impute_temp: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct leak-free RBP-RBP graph (ESM-2 + train-chr CLIP co-binding) & non-CLIP imputation weights."""
    n_all = len(all_rbps)
    n_clip = len(clip_rbps)
    all_to_idx = {r: i for i, r in enumerate(all_rbps)}
    clip_to_all = np.asarray([all_to_idx[r] for r in clip_rbps], dtype=np.int64)
    all_to_clip = np.full(n_all, -1, dtype=np.int64)
    for c_i, a_i in enumerate(clip_to_all):
        all_to_clip[a_i] = c_i

    # 1. ESM-2 protein cosine similarity graph (strictly sequence-only, zero labels!)
    sim_esm = np.clip(esm_l2 @ esm_l2.T, 0.0, 1.0)
    np.fill_diagonal(sim_esm, 0.0)
    A_esm = np.zeros((n_all, n_all), dtype=np.float32)
    for i in range(n_all):
        nn_idx = np.argpartition(sim_esm[i], -top_k)[-top_k:]
        A_esm[i, nn_idx] = sim_esm[i, nn_idx]
    A_esm = 0.5 * (A_esm + A_esm.T)

    # 2. Train-chromosome-only CLIP co-binding correlation graph across 263 CLIP RBPs
    X = train_gene_ploc - train_gene_ploc.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(X, axis=0, keepdims=True) + 1e-8
    Xn = X / norms
    corr_clip = np.clip(Xn.T @ Xn, 0.0, 1.0)
    np.fill_diagonal(corr_clip, 0.0)
    A_clip = np.zeros((n_all, n_all), dtype=np.float32)
    for ci in range(n_clip):
        ai = clip_to_all[ci]
        nn_c = np.argpartition(corr_clip[ci], -top_k)[-top_k:]
        for cj in nn_c:
            aj = clip_to_all[cj]
            A_clip[ai, aj] = corr_clip[ci, cj]
    A_clip = 0.5 * (A_clip + A_clip.T)

    # Fuse and symmetrically normalize: D^{-1/2} (I + 0.65*A_esm + 0.35*A_clip) D^{-1/2}
    A = np.eye(n_all, dtype=np.float32) + 0.65 * A_esm + 0.35 * A_clip
    deg = A.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
    adj_norm = (d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]).astype(np.float32)

    # 3. Non-CLIP RBP spatial binding imputation matrix: (n_all, n_clip)
    #    For CLIP RBPs -> exact one-hot on own CLIP track; for non-CLIP -> ESM-2 top-k softmax over CLIP RBPs
    impute_w = np.zeros((n_all, n_clip), dtype=np.float32)
    has_clip = np.zeros(n_all, dtype=np.float32)
    for ai in range(n_all):
        ci = all_to_clip[ai]
        if ci >= 0:
            impute_w[ai, ci] = 1.0
            has_clip[ai] = 1.0
        else:
            sims_to_clip = sim_esm[ai, clip_to_all]
            top_c = np.argpartition(sims_to_clip, -impute_k)[-impute_k:]
            logits = impute_temp * sims_to_clip[top_c]
            logits -= logits.max()
            w = np.exp(logits)
            w /= w.sum()
            impute_w[ai, top_c] = w.astype(np.float32)

    return adj_norm, impute_w, has_clip, all_to_clip


def assemble_pair_tensors(
    df: pd.DataFrame,
    gene_to_idx: dict[str, int],
    rbp_to_all_idx: dict[str, int],
    gene_feats: dict[str, np.ndarray],
    impute_w: np.ndarray,
    has_clip_vec: np.ndarray,
    include_basal_wui: bool = False,
) -> dict[str, np.ndarray]:
    """Assemble exact (N, ...) pair arrays for a subset of GSE290282 rows."""
    g_idx = np.asarray([gene_to_idx[g] for g in df["ensg"].astype(str)], dtype=np.int64)
    r_idx = np.asarray([rbp_to_all_idx[r] for r in df["rbp"].astype(str)], dtype=np.int64)

    # Compute target-RBP binding features (N, 45) = [prox_15, dist_15, dist - prox]
    # Uses exact CLIP track when has_clip=1, else ESM-2 top-k CLIP-neighbor attention imputation!
    bp = gene_feats["bind_prox_clip"]  # (G, 263, 15)
    bd = gene_feats["bind_dist_clip"]  # (G, 263, 15)
    N = len(df)
    target_bind = np.zeros((N, 45), dtype=np.float32)
    for r_unique in np.unique(r_idx):
        mask = r_idx == r_unique
        gi_sub = g_idx[mask]
        w = impute_w[r_unique]  # (263,)
        nz = np.where(w > 1e-6)[0]
        if len(nz) == 1:
            c0 = int(nz[0])
            p15 = bp[gi_sub, c0, :]
            d15 = bd[gi_sub, c0, :]
        else:
            wnz = w[nz][None, :, None]
            p15 = (bp[gi_sub][:, nz, :] * wnz).sum(axis=1)
            d15 = (bd[gi_sub][:, nz, :] * wnz).sum(axis=1)
        target_bind[mask, :15] = p15
        target_bind[mask, 15:30] = d15
        target_bind[mask, 30:45] = d15 - p15

    geom = gene_feats["geom"][g_idx]
    if include_basal_wui:
        wui_nt = df["wui_nt"].to_numpy(dtype=np.float32)[:, None]
        geom = np.concatenate([geom, wui_nt], axis=-1)

    return {
        "g_idx": g_idx,
        "r_idx": r_idx,
        "gene_ctx": gene_feats["gene_ctx"][g_idx],
        "geom": geom.astype(np.float32),
        "target_bind": target_bind,
        "has_clip": has_clip_vec[r_idx].astype(np.float32),
        "wui_nt": df["wui_nt"].to_numpy(dtype=np.float32),
        "y": df["delta_wui"].to_numpy(dtype=np.float32),
        "is_sig": df["sig_apa_shift"].to_numpy(dtype=np.bool_),
        "rbp_names": df["rbp"].astype(str).to_numpy(),
        "ensg": df["ensg"].astype(str).to_numpy(),
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_sig: np.ndarray,
    rbp_names: np.ndarray,
    sigma: np.ndarray | None = None,
) -> dict:
    """Compute exact Phase 0-aligned metrics + within-RBP Pearson/Spearman + calibration."""
    r_all = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8 else 0.0
    rho_all = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8 else 0.0
    mse_all = float(np.mean((y_true - y_pred) ** 2))

    sig = is_sig.astype(bool)
    n_sig = int(sig.sum())
    if n_sig > 0:
        sign_acc = float(np.mean(np.sign(y_pred[sig]) == np.sign(y_true[sig])))
        focused_mse = float(np.mean((y_true[sig] - y_pred[sig]) ** 2))
    else:
        sign_acc = 0.0
        focused_mse = 0.0

    # Within-RBP correlations (where trivial RBP-Mean baseline = 0.0000!)
    within_r = []
    within_rho = []
    per_rbp = {}
    for rbp in sorted(set(rbp_names.tolist())):
        m = rbp_names == rbp
        yt = y_true[m]
        yp = y_pred[m]
        ms = sig[m]
        pr = float(pearsonr(yt, yp)[0]) if len(yt) >= 5 and np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0
        sr = float(spearmanr(yt, yp)[0]) if len(yt) >= 5 and np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0
        within_r.append(pr)
        within_rho.append(sr)
        per_rbp[rbp] = {
            "n_pairs": int(m.sum()),
            "n_sig": int(ms.sum()),
            "pearson_r": pr,
            "spearman_rho": sr,
            "mse_all": float(np.mean((yt - yp) ** 2)),
            "active_sign_acc": float(np.mean(np.sign(yp[ms]) == np.sign(yt[ms]))) if ms.sum() > 0 else None,
            "active_focused_mse": float(np.mean((yt[ms] - yp[ms]) ** 2)) if ms.sum() > 0 else None,
            "pred_mean": float(yp.mean()),
            "true_mean": float(yt.mean()),
        }

    out = {
        "n_pairs": int(len(y_true)),
        "n_sig_active": n_sig,
        "pearson_r": r_all,
        "spearman_rho": rho_all,
        "within_rbp_mean_r": float(np.mean(within_r)) if within_r else 0.0,
        "within_rbp_mean_rho": float(np.mean(within_rho)) if within_rho else 0.0,
        "mse_all": mse_all,
        "active_sign_acc": sign_acc,
        "active_focused_mse": focused_mse,
        "per_rbp": per_rbp,
    }
    if sigma is not None and len(sigma) == len(y_true):
        abs_err = np.abs(y_true - y_pred)
        cal_rho = float(spearmanr(sigma, abs_err)[0]) if np.std(sigma) > 1e-8 else 0.0
        out["uncertainty_error_spearman"] = cal_rho
        # Selective prediction: top 50% highest-confidence (|mu| / sigma) among active events
        if n_sig >= 10:
            z_conf = np.abs(y_pred[sig]) / np.maximum(sigma[sig], 1e-4)
            med_c = np.median(z_conf)
            top_m = z_conf >= med_c
            out["top50pct_confident_sign_acc"] = float(
                np.mean(np.sign(y_pred[sig][top_m]) == np.sign(y_true[sig][top_m]))
            )
    return out


def train_single_model(
    tr_data: dict[str, np.ndarray],
    va_data: dict[str, np.ndarray],
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    epochs: int = 60,
    batch_size: int = 1024,
    lr: float = 2.0e-3,
    use_seen_res_eval: bool = True,
    zero_shot_only: bool = False,
    use_known_wui_nt: bool = False,
) -> tuple[CausalAPAv4, dict]:
    """Train one low-variance thermodynamic CausalAPAv4 entirely GPU-resident (~1-2s per model)."""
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
    ).to(device)

    # Keep the entire compact (~25 MB) training split resident on GPU for 50x faster epochs!
    r_tr = torch.from_numpy(tr_data["r_idx"]).to(device)
    gc_tr = torch.from_numpy(tr_data["gene_ctx"]).to(device)
    gm_tr = torch.from_numpy(tr_data["geom"]).to(device)
    tb_tr = torch.from_numpy(tr_data["target_bind"]).to(device)
    hc_tr = torch.from_numpy(tr_data["has_clip"]).to(device)
    wnt_tr = torch.from_numpy(tr_data["wui_nt"]).to(device)
    y_tr = torch.from_numpy(tr_data["y"]).to(device)
    sig_tr = torch.from_numpy(tr_data["is_sig"]).to(device)
    n_tr = len(r_tr)

    # Exempt 1-scalar-per-RBP `seen_prior_bias` from weight decay so per-RBP means stay unbiased!
    no_decay_params = [p for n, p in model.named_parameters() if "seen_prior_bias" in n]
    decay_params = [p for n, p in model.named_parameters() if "seen_prior_bias" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 3e-2},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_score = -1e9
    best_sd = copy.deepcopy(model.state_dict())
    best_val_m = {}
    bad = 0
    patience = 12

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            kw = wnt_tr[idx].clamp(0.05, 0.95) if use_known_wui_nt else None
            opt.zero_grad(set_to_none=True)
            out = model(
                r_tr[idx], esm_all_t, adj_norm_t,
                gc_tr[idx], gm_tr[idx], tb_tr[idx], hc_tr[idx],
                use_seen_residual=(not zero_shot_only),
                known_wui_nt=kw,
            )
            loss, _ = compute_causal_apa_v4_loss(
                out, y_tr[idx], sig_tr[idx], model,
                wui_nt_true=wnt_tr[idx],
                dual_gnn_weight=(0.0 if zero_shot_only else 0.15),
                focused_mse_weight=0.06,
                sign_weight=0.01,
                basal_wui_weight=0.35,
                unc_weight=0.05,
                seen_res_l2=3e-2,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_mu, va_sig, _ = predict_model(
            model, va_data, esm_all_t, adj_norm_t, device,
            use_seen_residual=use_seen_res_eval,
            use_known_wui_nt=use_known_wui_nt,
        )
        va_m = compute_metrics(va_data["y"], va_mu, va_data["is_sig"], va_data["rbp_names"], va_sig)
        score = (
            1.2 * va_m["pearson_r"]
            + 1.0 * va_m["within_rbp_mean_r"]
            + 0.25 * va_m["active_sign_acc"]
            - 25.0 * va_m["mse_all"]
            - 2.0 * va_m["active_focused_mse"]
        )
        if score > best_score + 1e-4:
            best_score = score
            best_sd = copy.deepcopy(model.state_dict())
            best_val_m = {k: v for k, v in va_m.items() if k != "per_rbp"}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_sd)
    return model, best_val_m


@torch.no_grad()
def predict_model(
    model: CausalAPAv4,
    data: dict[str, np.ndarray],
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    use_seen_residual: bool = True,
    use_known_wui_nt: bool = False,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference returning (mu, sigma, wui_wt_hat) numpy arrays."""
    model.eval()
    N = len(data["y"])
    mus = np.zeros(N, dtype=np.float32)
    sigs = np.zeros(N, dtype=np.float32)
    wuts = np.zeros(N, dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        kw = torch.from_numpy(data["wui_nt"][s:e]).to(device).clamp(0.05, 0.95) if use_known_wui_nt else None
        out = model(
            torch.from_numpy(data["r_idx"][s:e]).to(device),
            esm_all_t,
            adj_norm_t,
            torch.from_numpy(data["gene_ctx"][s:e]).to(device),
            torch.from_numpy(data["geom"][s:e]).to(device),
            torch.from_numpy(data["target_bind"][s:e]).to(device),
            torch.from_numpy(data["has_clip"][s:e]).to(device),
            use_seen_residual=use_seen_residual,
            known_wui_nt=kw,
        )
        mus[s:e] = out["mu"].cpu().numpy()
        sigs[s:e] = out["sigma"].cpu().numpy()
        wuts[s:e] = out["wui_wt_hat"].cpu().numpy()
    return mus, sigs, wuts


def run_leave_rbp_out(
    df_qc: pd.DataFrame,
    qc_rbps: list[str],
    gene_to_idx: dict[str, int],
    rbp_to_all_idx: dict[str, int],
    gene_feats: dict[str, np.ndarray],
    impute_w: np.ndarray,
    has_clip_vec: np.ndarray,
    esm_all_t: torch.Tensor,
    adj_norm_t: torch.Tensor,
    device: torch.device,
    family_clustered: bool = False,
    n_folds: int = 5,
    epochs: int = 35,
) -> dict:
    """Strict Double Zero-Shot (Unseen RBP x Unseen chr20-22 Gene) evaluation with use_seen_residual=False."""
    if family_clustered:
        # Group paralog families into identical folds so NO close paralog leaks across train/test!
        groups: dict[str, list[str]] = defaultdict(list)
        for r in qc_rbps:
            groups[RBP_FAMILY_CLUSTERS.get(r, r)].append(r)
        sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        folds: list[list[str]] = [[] for _ in range(n_folds)]
        for _, members in sorted_groups:
            # Assign to currently smallest fold
            target_f = min(range(n_folds), key=lambda f: len(folds[f]))
            folds[target_f].extend(members)
    else:
        folds = [qc_rbps[i::n_folds] for i in range(n_folds)]

    all_y = []
    all_mu = []
    all_sig = []
    all_is_sig = []
    all_rbp = []

    for fi, held_rbps in enumerate(folds):
        held_set = set(held_rbps)
        df_tr = df_qc[(df_qc["split"] == "train") & (~df_qc["rbp"].isin(held_set))]
        df_va = df_qc[(df_qc["split"] == "val") & (~df_qc["rbp"].isin(held_set))]
        df_te = df_qc[(df_qc["split"] == "test") & (df_qc["rbp"].isin(held_set))]

        tr_d = assemble_pair_tensors(df_tr, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec)
        va_d = assemble_pair_tensors(df_va, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec)
        te_d = assemble_pair_tensors(df_te, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec)

        # Strict zero-shot mode: zero_shot_only=True forces ESM-2 + GNN to do 100% of work!
        model, _ = train_single_model(
            tr_d, va_d, esm_all_t, adj_norm_t, device,
            seed=100 + fi, epochs=epochs,
            use_seen_res_eval=False, zero_shot_only=True,
        )
        mu, sig, _ = predict_model(model, te_d, esm_all_t, adj_norm_t, device, use_seen_residual=False)
        all_y.append(te_d["y"])
        all_mu.append(mu)
        all_sig.append(sig)
        all_is_sig.append(te_d["is_sig"])
        all_rbp.append(te_d["rbp_names"])

    y_cat = np.concatenate(all_y)
    mu_cat = np.concatenate(all_mu)
    sig_cat = np.concatenate(all_sig)
    is_sig_cat = np.concatenate(all_is_sig)
    rbp_cat = np.concatenate(all_rbp)
    return compute_metrics(y_cat, mu_cat, is_sig_cat, rbp_cat, sig_cat)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and audit Phase 1B CausalAPA v4 on HPC GPU")
    parser.add_argument("--rbp-ckpt", type=str, default="checkpoints/v4/rbp263_v4_spatial_best_ema.pt")
    parser.add_argument("--cis-ckpt", type=str, default="checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--out-dir", type=str, default="runs/v4_causal_apa")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/v4/causal_apa_v4_ensemble.pt")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Phase 1B CausalAPA v4 | Device: {device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===",
        flush=True,
    )

    clean_dir = REPO_ROOT / "data/rbp_clip_expansion/rbp263_clean_pack"
    causal_dir = REPO_ROOT / "data/rbp_clip_expansion/unified_causal_apa"
    twobit_path = REPO_ROOT / "data_raw/hg38.2bit"
    out_dir = REPO_ROOT / args.out_dir
    out_ckpt = REPO_ROOT / args.out_ckpt
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load GSE290282 non-NA tandem-3'UTR dataset & filter strictly to 33 QC-pass RBPs (KD >= 50%)
    df_all = pd.read_parquet(causal_dir / "gse290282_tandem3utr_delta_apa.parquet")
    qc_df = pd.read_csv(causal_dir / "gse290282_kd_efficiency_qc.tsv", sep="\t")
    qc_rbps = sorted(qc_df.loc[qc_df["kd_qc_pass_gt50pct"].astype(bool), "rbp"].astype(str).unique().tolist())

    df_qc = df_all[
        df_all["rbp"].isin(qc_rbps)
        & df_all["split"].isin(["train", "val", "test"])
        & np.isfinite(df_all["delta_wui"])
    ].copy()
    df_qc["ensg_clean"] = df_qc["ensg"].astype(str).str.split(".").str[0]

    # Strict zero-leakage purge on train & val (keep test split 100% identical to Phase 0 baseline!)
    blind_df = pd.read_csv(clean_dir / "HOLDOUT_BLIND_GENES_GRCH38.tsv", sep="\t")
    blind_ensgs = set(blind_df["ensg"].astype(str).str.split(".").str[0])
    para_df = pd.read_csv(clean_dir / "ensembl_chr20_22_paralogs.tsv", sep="\t")
    para_ensgs = set(
        para_df.loc[para_df["perc_id"] >= 30.0, "paralog_ensg"].astype(str).str.split(".").str[0]
    )

    n_before = len(df_qc)
    drop_blind = df_qc["split"].isin(["train", "val"]) & df_qc["ensg_clean"].isin(blind_ensgs)
    drop_para = (df_qc["split"] == "train") & df_qc["ensg_clean"].isin(para_ensgs)
    df_qc = df_qc[~(drop_blind | drop_para)].copy().reset_index(drop=True)
    print(
        f"[DATA] 33 QC-pass RBPs: {n_before} -> {len(df_qc)} rows "
        f"(purged blind={int(drop_blind.sum())}, train_chr20_22_paralogs={int(drop_para.sum())}) | "
        f"split counts={df_qc['split'].value_counts().to_dict()}",
        flush=True,
    )

    # 2. Load frozen ESM-2 (650M), frozen RBPFoundationEncoder263, and frozen CisEncoderV2
    esm_pack = torch.load(clean_dir / "esm2_650m_rbp284_embeddings.pt", map_location="cpu", weights_only=False)
    all_rbps = list(esm_pack["rbps"])
    rbp_to_all_idx = {r: i for i, r in enumerate(all_rbps)}
    # Mean-center raw ESM-2 embeddings across the 284-RBP proteome before L2 normalization to remove
    # Transformer representation anisotropy (raw off-diagonal cosine ~0.87 -> centered ~0.00,
    # giving sharp paralog separation for GEARS GNN edges and non-CLIP binding imputation).
    esm_raw_np = esm_pack["embeddings_raw"].float().numpy()
    esm_centered = esm_raw_np - esm_raw_np.mean(axis=0, keepdims=True)
    esm_l2_np = (esm_centered / (np.linalg.norm(esm_centered, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    esm_all_t = torch.from_numpy(esm_l2_np).to(device)

    cos_c = esm_l2_np @ esm_l2_np.T
    chk_pairs = [
        ("MBNL1", "MBNL2"),
        ("HNRNPF", "HNRNPH2"),
        ("PCBP3", "PCBP1"),
        ("CPSF6", "CPSF7"),
        ("NUDT21", "CPSF6"),
    ]
    pair_str = " ".join(
        f"{a}-{b}={cos_c[rbp_to_all_idx[a], rbp_to_all_idx[b]]:.3f}"
        for a, b in chk_pairs
        if a in rbp_to_all_idx and b in rbp_to_all_idx
    )
    print(
        f"[ESM2-CENTERED] offdiag mean={cos_c[~np.eye(len(all_rbps), dtype=bool)].mean():.4f} | {pair_str}",
        flush=True,
    )

    missing_qc = [r for r in qc_rbps if r not in rbp_to_all_idx]
    assert not missing_qc, f"Missing ESM-2 embeddings for QC RBPs: {missing_qc}"

    rbp_enc, clip_rbps = load_rbp263_encoder(REPO_ROOT / args.rbp_ckpt, device)
    cis_enc = load_cis_encoder_v2(REPO_ROOT / args.cis_ckpt, device)

    # 3. Precompute gene-level intrinsic features (unique genes across all 3 splits)
    unique_genes = (
        df_qc[["ensg", "chrom", "strand", "proximal_coord", "distal_coord", "utr_span_bp", "split"]]
        .drop_duplicates(subset=["ensg"])
        .reset_index(drop=True)
    )
    gene_to_idx = {g: i for i, g in enumerate(unique_genes["ensg"].astype(str))}
    gene_feats = precompute_gene_features(unique_genes, twobit_path, rbp_enc, clip_rbps, cis_enc, device)

    # 4. Build strictly leak-free RBP-RBP graph (ESM-2 + train-chr CLIP co-binding ONLY!)
    train_gene_mask = (unique_genes["split"] == "train").to_numpy()
    train_ploc = np.concatenate(
        [gene_feats["p_loc_prox"][train_gene_mask], gene_feats["p_loc_dist"][train_gene_mask]], axis=0
    )
    adj_norm_np, impute_w, has_clip_vec, _ = build_rbp_graph_and_imputation(
        all_rbps=all_rbps,
        clip_rbps=clip_rbps,
        esm_l2=esm_l2_np,
        train_gene_ploc=train_ploc,
    )
    adj_norm_t = torch.from_numpy(adj_norm_np).to(device)

    n_qc_direct_clip = sum(int(has_clip_vec[rbp_to_all_idx[r]] > 0.5) for r in qc_rbps)
    print(
        f"[GRAPH] 284x284 RBP graph ready | QC-pass 33 RBPs: {n_qc_direct_clip} direct CLIP + "
        f"{len(qc_rbps) - n_qc_direct_clip} ESM-2 graph-imputed",
        flush=True,
    )

    # =========================================================================
    # EXPERIMENT A: Primary Strict Sequence-Only Benchmark (chr20-22 Unseen Genes, 33 QC RBPs)
    # =========================================================================
    print("\n=== [EXP A] Primary Sequence-Only CausalAPAv4 (3-seed ensemble, chr20-22 test) ===", flush=True)
    df_tr = df_qc[df_qc["split"] == "train"]
    df_va = df_qc[df_qc["split"] == "val"]
    df_te = df_qc[df_qc["split"] == "test"]

    tr_d = assemble_pair_tensors(df_tr, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec, False)
    va_d = assemble_pair_tensors(df_va, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec, False)
    te_d = assemble_pair_tensors(df_te, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec, False)

    seeds = [42, 137, 2026]
    ens_models = []
    ens_mus = []
    ens_vars = []
    ens_wuts = []
    for sd in seeds:
        m, vm = train_single_model(
            tr_d, va_d, esm_all_t, adj_norm_t, device,
            seed=sd, epochs=args.epochs, use_seen_res_eval=True, zero_shot_only=False,
        )
        mu, sig, wut = predict_model(m, te_d, esm_all_t, adj_norm_t, device, use_seen_residual=True)
        ens_models.append(m)
        ens_mus.append(mu)
        ens_vars.append(sig ** 2)
        ens_wuts.append(wut)
        tm_s = compute_metrics(te_d["y"], mu, te_d["is_sig"], te_d["rbp_names"], sig)
        basal_r = float(pearsonr(te_d["wui_nt"], wut)[0])
        print(
            f"  [Seed {sd}] chr20-22: r={tm_s['pearson_r']:.4f} rho={tm_s['spearman_rho']:.4f} "
            f"within_r={tm_s['within_rbp_mean_r']:.4f} mse={tm_s['mse_all']:.5f} "
            f"sign={tm_s['active_sign_acc']:.4f} fmse={tm_s['active_focused_mse']:.5f} "
            f"basal_wui_r={basal_r:.4f}",
            flush=True,
        )

    mu_ens = np.mean(ens_mus, axis=0)
    wut_ens = np.mean(ens_wuts, axis=0)
    # Law of total variance: aleatoric (mean sigma^2) + epistemic (var of mu across ensemble)
    sig_ens = np.sqrt(np.mean(ens_vars, axis=0) + np.var(ens_mus, axis=0))
    exp_a_all33 = compute_metrics(te_d["y"], mu_ens, te_d["is_sig"], te_d["rbp_names"], sig_ens)
    exp_a_all33["seq_only_basal_wui_r"] = float(pearsonr(te_d["wui_nt"], wut_ens)[0])

    # Exact 8-covered-RBP subset matching Phase 0 ImmunoASO v2 scoreboard
    cov8 = {"CPSF6", "MBNL1", "NUDT21", "PCBP1", "PRPF4", "RBM22", "RBM5", "YWHAG"}
    m8 = np.isin(te_d["rbp_names"], list(cov8))
    exp_a_cov8 = compute_metrics(
        te_d["y"][m8], mu_ens[m8], te_d["is_sig"][m8], te_d["rbp_names"][m8], sig_ens[m8]
    )

    # Direct-CLIP vs Graph-Imputed 17-RBP breakdown
    m_direct = te_d["has_clip"] > 0.5
    exp_a_direct = compute_metrics(
        te_d["y"][m_direct], mu_ens[m_direct], te_d["is_sig"][m_direct], te_d["rbp_names"][m_direct], sig_ens[m_direct]
    )
    exp_a_imputed = compute_metrics(
        te_d["y"][~m_direct], mu_ens[~m_direct], te_d["is_sig"][~m_direct], te_d["rbp_names"][~m_direct], sig_ens[~m_direct]
    )

    # Biological covariance audit on chr20-22 test genes (NUDT21 vs CPSF6, MBNL1 vs MBNL2)
    def pair_cov_audit(rbp_a: str, rbp_b: str) -> dict:
        df_p = pd.DataFrame({"ensg": te_d["ensg"], "rbp": te_d["rbp_names"], "y": te_d["y"], "mu": mu_ens})
        da = df_p[df_p["rbp"] == rbp_a].set_index("ensg")
        db = df_p[df_p["rbp"] == rbp_b].set_index("ensg")
        common = da.index.intersection(db.index)
        if len(common) < 5:
            return {"n_common": int(len(common))}
        return {
            "n_common": int(len(common)),
            "empirical_r": float(pearsonr(da.loc[common, "y"], db.loc[common, "y"])[0]),
            "predicted_r": float(pearsonr(da.loc[common, "mu"], db.loc[common, "mu"])[0]),
        }

    bio_cov = {
        "NUDT21_vs_CPSF6": pair_cov_audit("NUDT21", "CPSF6"),
        "MBNL1_vs_MBNL2": pair_cov_audit("MBNL1", "MBNL2"),
        "HNRNPF_vs_HNRNPH2": pair_cov_audit("HNRNPF", "HNRNPH2"),
    }

    print(
        f"  [ENSEMBLE ALL-33] r={exp_a_all33['pearson_r']:.4f} rho={exp_a_all33['spearman_rho']:.4f} "
        f"within_r={exp_a_all33['within_rbp_mean_r']:.4f} mse={exp_a_all33['mse_all']:.5f} "
        f"sign={exp_a_all33['active_sign_acc']:.4f} fmse={exp_a_all33['active_focused_mse']:.5f} "
        f"top50_sign={exp_a_all33.get('top50pct_confident_sign_acc', 0.0):.4f} "
        f"cal_rho={exp_a_all33.get('uncertainty_error_spearman', 0.0):.4f}",
        flush=True,
    )
    print(
        f"  [ENSEMBLE COV-8 ] r={exp_a_cov8['pearson_r']:.4f} rho={exp_a_cov8['spearman_rho']:.4f} "
        f"mse={exp_a_cov8['mse_all']:.5f} sign={exp_a_cov8['active_sign_acc']:.4f} "
        f"fmse={exp_a_cov8['active_focused_mse']:.5f}",
        flush=True,
    )
    print(f"  [BIO COVARIANCE ] {json.dumps(bio_cov)}", flush=True)

    # Save primary ensemble checkpoint
    torch.save(
        {
            "model_state_dicts": [m.state_dict() for m in ens_models],
            "config": {
                "n_rbps_total": len(all_rbps),
                "esm_dim": int(esm_all_t.size(1)),
                "gene_ctx_dim": int(tr_d["gene_ctx"].shape[1]),
                "geom_dim": int(tr_d["geom"].shape[1]),
                "d_rbp": 64,
                "d_gene": 32,
                "dropout": 0.25,
            },
            "ctx_idx": gene_feats["ctx_idx"],
            "all_rbps": all_rbps,
            "clip_rbps": clip_rbps,
            "qc_rbps": qc_rbps,
            "adj_norm": adj_norm_np,
            "impute_w": impute_w,
            "has_clip_vec": has_clip_vec,
        },
        out_ckpt,
    )

    # =========================================================================
    # EXPERIMENT B: Double Zero-Shot (5-Fold Leave-RBP-Out & Leave-Family-Out on chr20-22)
    # =========================================================================
    print("\n=== [EXP B] Double Zero-Shot (Unseen RBP x Unseen chr20-22 Gene) ===", flush=True)
    lro_full = run_leave_rbp_out(
        df_qc, qc_rbps, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec,
        esm_all_t, adj_norm_t, device, family_clustered=False, n_folds=5, epochs=35,
    )
    print(
        f"  [5-Fold Leave-RBP-Out (ESM-2+GNN)] r={lro_full['pearson_r']:.4f} "
        f"within_r={lro_full['within_rbp_mean_r']:.4f} sign={lro_full['active_sign_acc']:.4f} "
        f"fmse={lro_full['active_focused_mse']:.5f} mse={lro_full['mse_all']:.5f}",
        flush=True,
    )

    lfo_full = run_leave_rbp_out(
        df_qc, qc_rbps, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec,
        esm_all_t, adj_norm_t, device, family_clustered=True, n_folds=5, epochs=35,
    )
    print(
        f"  [Strict Leave-Family-Out (ESM-2+GNN)] r={lfo_full['pearson_r']:.4f} "
        f"within_r={lfo_full['within_rbp_mean_r']:.4f} sign={lfo_full['active_sign_acc']:.4f} "
        f"fmse={lfo_full['active_focused_mse']:.5f} mse={lfo_full['mse_all']:.5f}",
        flush=True,
    )

    # Ablation 1: ESM-2 only (identity adjacency = no GNN propagation)
    eye_adj_t = torch.eye(len(all_rbps), device=device, dtype=torch.float32)
    lro_no_gnn = run_leave_rbp_out(
        df_qc, qc_rbps, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec,
        esm_all_t, eye_adj_t, device, family_clustered=False, n_folds=5, epochs=35,
    )
    print(
        f"  [Ablation: ESM-2 No-GNN (I adj)] r={lro_no_gnn['pearson_r']:.4f} "
        f"sign={lro_no_gnn['active_sign_acc']:.4f} fmse={lro_no_gnn['active_focused_mse']:.5f}",
        flush=True,
    )

    # Ablation 2: Random RBP embeddings (no ESM-2 protein foundation, no graph)
    rng_ab = np.random.default_rng(999)
    rand_emb = rng_ab.standard_normal(esm_l2_np.shape).astype(np.float32)
    rand_emb /= np.linalg.norm(rand_emb, axis=1, keepdims=True) + 1e-8
    lro_rand = run_leave_rbp_out(
        df_qc, qc_rbps, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec,
        torch.from_numpy(rand_emb).to(device), eye_adj_t, device,
        family_clustered=False, n_folds=5, epochs=35,
    )
    print(
        f"  [Ablation: Random RBP Emb (No ESM-2)] r={lro_rand['pearson_r']:.4f} "
        f"sign={lro_rand['active_sign_acc']:.4f} fmse={lro_rand['active_focused_mse']:.5f}",
        flush=True,
    )

    # =========================================================================
    # EXPERIMENT C: Optional Basal-WUI-Anchored Mode (trained with known wui_nt!)
    # =========================================================================
    print("\n=== [EXP C] Optional Basal-WUI-Anchored Mode (chr20-22 test, known baseline wui_nt) ===", flush=True)
    tr_c = assemble_pair_tensors(df_tr, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec, True)
    va_c = assemble_pair_tensors(df_va, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec, True)
    te_c = assemble_pair_tensors(df_te, gene_to_idx, rbp_to_all_idx, gene_feats, impute_w, has_clip_vec, True)
    c_mus, c_vars = [], []
    for sd in seeds:
        mc, _ = train_single_model(
            tr_c, va_c, esm_all_t, adj_norm_t, device,
            seed=sd, epochs=args.epochs, use_seen_res_eval=True, zero_shot_only=False, use_known_wui_nt=True,
        )
        mu_c, sig_c, _ = predict_model(
            mc, te_c, esm_all_t, adj_norm_t, device, use_seen_residual=True, use_known_wui_nt=True
        )
        c_mus.append(mu_c)
        c_vars.append(sig_c ** 2)
    mu_c_ens = np.mean(c_mus, axis=0)
    sig_c_ens = np.sqrt(np.mean(c_vars, axis=0) + np.var(c_mus, axis=0))
    exp_c_all33 = compute_metrics(te_c["y"], mu_c_ens, te_c["is_sig"], te_c["rbp_names"], sig_c_ens)
    print(
        f"  [BASAL-ANCHORED ALL-33] r={exp_c_all33['pearson_r']:.4f} rho={exp_c_all33['spearman_rho']:.4f} "
        f"within_r={exp_c_all33['within_rbp_mean_r']:.4f} mse={exp_c_all33['mse_all']:.5f} "
        f"sign={exp_c_all33['active_sign_acc']:.4f} fmse={exp_c_all33['active_focused_mse']:.5f}",
        flush=True,
    )

    # Load Phase 0 locked baselines for unified side-by-side comparison JSON
    phase0_path = clean_dir / "PHASE0_ZERO_LEAKAGE_BASELINES.json"
    phase0_baselines = json.loads(phase0_path.read_text(encoding="utf-8")) if phase0_path.exists() else {}

    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "phase0_locked_baselines": phase0_baselines.get("overall_results", []),
        "exp_a_seq_only_all33": exp_a_all33,
        "exp_a_seq_only_cov8": exp_a_cov8,
        "exp_a_seq_only_direct_clip_16": {k: v for k, v in exp_a_direct.items() if k != "per_rbp"},
        "exp_a_seq_only_esm2_imputed_17": {k: v for k, v in exp_a_imputed.items() if k != "per_rbp"},
        "biological_covariance_chr20_22": bio_cov,
        "exp_b_double_zeroshot_5fold_lro_esm2_gnn": lro_full,
        "exp_b_double_zeroshot_leave_family_out_esm2_gnn": lfo_full,
        "exp_b_ablation_esm2_no_gnn": {k: v for k, v in lro_no_gnn.items() if k != "per_rbp"},
        "exp_b_ablation_random_emb_no_esm2": {k: v for k, v in lro_rand.items() if k != "per_rbp"},
        "exp_c_basal_wui_anchored_all33": {k: v for k, v in exp_c_all33.items() if k != "per_rbp"},
    }
    report_path = out_dir / "causal_apa_v4_zero_leakage_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full Phase 1B report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
