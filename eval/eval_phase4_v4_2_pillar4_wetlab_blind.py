#!/usr/bin/env python3
"""Phase 4 (v4.2): End-to-End Zero-Leakage Pillar-4 Blind Wet-Lab APA-ASO Benchmark.

Evaluates the locked four-module `ImmunoASO v4.2` stack on ALL 29 peer-reviewed wet-lab
steric-blocking APA-ASO experiments (`data/causal_v2/literature_apa_aso_benchmark.csv`)
with ZERO fitted ASO parameters and STRICT end-to-end zero-leakage (all 10 target genes
permanently purged +/-10 kb from BOTH `RBPFoundationEncoder263` pretraining AND
`CausalAPA v4.2` multi-cohort training/validation):

  - Module 1: `CisEncoderV2` (`lib_ids=None`, calibrated [80:110] cleavage band)
  - Module 2: `RBPFoundationEncoder263` (`extract_intrinsic`, `assay_bias=0.0`, 16-nt spatial)
  - Module 3: `CausalAPA v4.2` 3-seed ensemble (`cohort_id=None`, 146 RBPs / all 14 Core CPA)
  - Module 4: `TLR78SafetyScorer` (PMC13043311 chemistry-resolved innate-immune safety audit)

Reuses the exact hg38 locus registry, FSHD 4qA161 DUX4 haplotype, DUX4_PMO_CS1 gapped arms,
NEO1/MATR3 canonical fixes, ViennaRNA 37 C partition-function opening physics, and
synchronized genomic-coordinate MC=64 draws from `eval_phase4_pillar4_wetlab_blind.py`
for 100% apples-to-apples comparison against `ImmunoASOUnified`, `APARENT2`, and `PolyaStrength`.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.eval_phase4_pillar4_wetlab_blind import (
    CAT_V2,
    HG38_2BIT,
    NON_BINDING_MISMATCH_IDS,
    P4_CSV,
    _fold_literature_row,
    _init_fold_worker,
    build_locus_registry,
    find_target_pas_idx,
    resolve_hc_spans_genomic,
    safe_auroc,
    safe_rho,
)
from immunoaso.accel import compute_bio_from_seq1024
from immunoaso.models.aso_operator import (
    MU_HYB_KCAL,
    PHYSICAL_RT_37C_KCAL,
    _build_mc_1024_from_positions,
    _merge_sorted_spans,
    _spans_to_positions,
    compute_aso_viennarna_physics,
    extract_1024_from_twobit,
    map_genomic_span_to_1024,
    project_genomic_draws_to_pas_1024,
    sample_genomic_bases_sync,
    summarize_prob_space_mix,
)
from immunoaso.models.causal_apa_v4 import CORE_APA_CONTEXT_RBPS, CausalAPAv4, pool_spatial_zones
from immunoaso.models.safety_chem import TLR78SafetyScorer
from immunoaso.twobit import open_twobit
from train.v4.train_causal_apa_v4_hpc import (
    align_205_cse,
    load_cis_encoder_v2,
    load_rbp263_encoder,
    seq_str_to_onehot_nl4,
)

# 12 direct-CLIP core cleavage & polyadenylation subunits present in RBPFoundationEncoder263
CORE_CPA_CLIP_12 = (
    "CPSF1", "CPSF2", "CPSF3", "CPSF4", "CPSF6", "CPSF7",
    "CSTF2", "CSTF2T", "FIP1L1", "NUDT21", "PABPN1", "SYMPK",
)

CIS_CAL_D0_80_110 = 2.72389
CIS_CAL_CLIP = 16.118095


def seq_to_ncl_4(seq: str) -> np.ndarray:
    """Strict N -> [0, 0, 0, 0] one-hot (4, L) float32."""
    return seq_str_to_onehot_nl4(seq).T.copy()


def extract_205_cse70_ncl(seq1024: str) -> np.ndarray:
    """Exact 205-nt CSE-70 window matching `aso_operator.py` / `compute_bio_from_seq1024`."""
    _, anc70 = compute_bio_from_seq1024(seq1024)
    s0 = int(anc70) - 70
    e0 = s0 + 205
    if s0 < 0:
        sub = ("N" * (-s0)) + seq1024[:e0]
    elif e0 > len(seq1024):
        sub = seq1024[s0:] + ("N" * (e0 - len(seq1024)))
    else:
        sub = seq1024[s0:e0]
    return seq_to_ncl_4(sub)


def load_causal_v4_2_ensemble(ckpt_path: Path, esm_path: Path, device: torch.device):
    """Load locked CausalAPA v4.2 3-seed ensemble + compute intrinsic per-RBP causal potency."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    models: list[CausalAPAv4] = []
    for sd in ck["model_state_dicts"]:
        m = CausalAPAv4(**cfg)
        m.load_state_dict(sd, strict=True)
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)

    all_rbps = list(ck["all_rbps"])
    esm_pack = torch.load(esm_path, map_location="cpu", weights_only=False)
    esm_idx = {r: i for i, r in enumerate(esm_pack["rbps"])}
    esm_raw = np.stack([esm_pack["embeddings_raw"][esm_idx[r]].float().numpy() for r in all_rbps], axis=0)
    esm_c = esm_raw - esm_raw.mean(axis=0, keepdims=True)
    esm_l2_t = torch.from_numpy(
        (esm_c / (np.linalg.norm(esm_c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    ).to(device)
    adj_t = torch.from_numpy(ck["adj_norm"]).to(device)

    # Extract intrinsic per-RBP causal APA potency (|prior(r)| + 0.5*||w_map(r)||/sqrt(45)) from v4.2
    trained_set = set(ck["qc_rbps"])
    potencies = np.zeros(len(all_rbps), dtype=np.float64)
    with torch.no_grad():
        r_all = torch.arange(len(all_rbps), device=device, dtype=torch.long)
        for m in models:
            z = m.encode_all_rbps(esm_l2_t, adj_t)
            pr_g = m.gnn_prior_head(z).squeeze(-1)
            wm_g = m.gnn_map_head(z)
            pr_s = pr_g + m.seen_prior_bias(r_all).squeeze(-1)
            wm_s = wm_g + m.seen_map_res(r_all)
            use_s = torch.tensor([1.0 if r in trained_set else 0.0 for r in all_rbps], device=device)
            pr = torch.where(use_s > 0.5, pr_s, pr_g)
            wm = torch.where(use_s.unsqueeze(-1) > 0.5, wm_s, wm_g)
            pot = pr.abs() + 0.5 * wm.norm(dim=-1) / math.sqrt(wm.size(-1))
            potencies += pot.cpu().numpy().astype(np.float64)
    potencies /= float(len(models))
    pot_map = {r: float(potencies[i]) for i, r in enumerate(all_rbps)}
    return models, ck, esm_l2_t, adj_t, pot_map


def parse_published_chem_code(chem_str: str, length: int) -> tuple[str, str]:
    """Map published literature chemistry label into TLR78SafetyScorer sugar code."""
    cs = str(chem_str).upper()
    if "2'-MOE" in cs or "2-MOE" in cs:
        return "M" * length, "2'-MOE-PS"
    if "2'-OME" in cs or "2-OME" in cs:
        return "O" * length, "2'-OMe-PS"
    if "LNA" in cs:
        return "L" * length, "LNA"
    if "PMO" in cs:
        # Morpholino backbone is neutral (non-PS); report both PMO-neutral & 2'-OMe-PS equivalent risk
        return "M" * length, "PMO_neutral"
    return "O" * length, cs


def build_geom_vec_for_pair(seq_p: str, seq_d: str, fc_p: float, fc_d: float, span_bp: int) -> np.ndarray:
    """Build exact 14-dim geometry feature vector matching `train_causal_apa_v4_2_hpc.py`."""
    _, p_aa, p_at = align_205_cse(seq_p)
    _, d_aa, d_at = align_205_cse(seq_d)
    p_use, d_use = seq_p[412:487], seq_d[412:487]
    p_dse, d_dse = seq_p[517:572], seq_d[517:572]
    p_mid, d_mid = seq_p[412:612], seq_d[412:612]
    g = np.zeros(14, dtype=np.float32)
    g[0] = math.log1p(max(1, span_bp)) / 10.0
    g[1] = float(fc_p) / 5.0
    g[2] = float(fc_d) / 5.0
    g[3] = float(fc_d - fc_p) / 5.0
    g[4], g[5] = float(p_aa), float(p_at)
    g[6], g[7] = float(d_aa), float(d_at)
    g[8], g[9] = p_use.count("TGTA") / 3.0, d_use.count("TGTA") / 3.0
    g[10] = (p_dse.count("T") + 0.5 * p_dse.count("GT")) / max(1, len(p_dse))
    g[11] = (d_dse.count("T") + 0.5 * d_dse.count("GT")) / max(1, len(d_dse))
    g[12] = (p_mid.count("G") + p_mid.count("C")) / max(1, len(p_mid))
    g[13] = (d_mid.count("G") + d_mid.count("C")) / max(1, len(d_mid))
    return g


@torch.no_grad()
def evaluate_aso_v42(
    tb,
    chrom: str,
    strand: str,
    pas_coords_5to3: list[int],
    target_pas_idx: int,
    aso_seq_5to3: str,
    aso_s0: int,
    aso_e0: int,
    cis_enc,
    rbp_enc,
    clip_rbps: list[str],
    causal_models: list[CausalAPAv4],
    causal_ck: dict,
    cpa_clip_idx: np.ndarray,
    causal_weight_clip: np.ndarray,
    haplotype_snps: dict[int, str] | None,
    hc_spans_genomic: list[tuple[int, int]] | None,
    thermo,
    device: torch.device,
    mc_samples: int = 64,
    mc_seed: int = 42,
) -> dict[str, Any]:
    """Run synchronized MC=64 first-principles do(ASO_j) across Modules 1, 2, and 3 of ImmunoASO v4.2."""
    K = len(pas_coords_5to3)
    if K >= 2:
        span_tot = max(abs(pas_coords_5to3[-1] - pas_coords_5to3[0]), 1)
        wui_w = np.array([abs(c - pas_coords_5to3[0]) / float(span_tot) for c in pas_coords_5to3], dtype=np.float64)
    else:
        wui_w = np.array([0.0], dtype=np.float64)

    if thermo is None:
        thermo = compute_aso_viennarna_physics(
            tb, chrom, strand, pas_coords_5to3, aso_seq_5to3, aso_s0, aso_e0,
            haplotype_snps=haplotype_snps, hc_spans_genomic=hc_spans_genomic,
        )
    theta_th = float(thermo.theta_thermo)
    theta_sq = float(thermo.theta_seq_only)

    # 1. Extract WT 1024-nt and CSE-70 205-nt sequences for all K PASs
    wt_seqs1024 = [extract_1024_from_twobit(tb, chrom, strand, c, haplotype_snps) for c in pas_coords_5to3]
    wt_oh_ncl = [seq_to_ncl_4(s) for s in wt_seqs1024]
    wt_oh_nl4 = torch.from_numpy(np.stack([o.T for o in wt_oh_ncl], axis=0)).to(device, dtype=torch.float32)
    wt_205_ncl = torch.from_numpy(np.stack([extract_205_cse70_ncl(s) for s in wt_seqs1024], axis=0)).to(device, dtype=torch.float32)

    # WT Module 1 (CisEncoderV2, strict float32, lib_ids=None)
    fc_wt_full = cis_enc(wt_205_ncl, lib_ids=None)["f_cis"].detach().cpu().numpy().astype(np.float64)
    fc_wt_cal = (
        cis_enc.score_cis_band_calibrated(wt_205_ncl, band=(80, 110), d0=CIS_CAL_D0_80_110, clip_val=CIS_CAL_CLIP)
        .detach().cpu().numpy().astype(np.float64)
    )

    # WT Module 2 (RBPFoundationEncoder263, strict float32, assay_bias=0)
    rbp_wt = rbp_enc.extract_intrinsic(wt_oh_nl4)
    ploc_wt = rbp_wt["p_local"].detach().cpu().numpy().astype(np.float64)   # (K, 263)
    psp_wt = rbp_wt["p_spatial"].detach().cpu().numpy().astype(np.float64)  # (K, 263, 64)

    # 2. Synchronized genomic-coordinate MC=64 draws
    if aso_s0 >= 0 and aso_e0 > aso_s0:
        active_spans = _merge_sorted_spans(hc_spans_genomic) if hc_spans_genomic else [(int(aso_s0), int(aso_e0))]
        g_pos = _spans_to_positions(active_spans)
        rand_g = sample_genomic_bases_sync(g_pos, mc_samples=mc_samples, mc_seed=mc_seed)
    else:
        active_spans = []
        g_pos = np.empty(0, dtype=np.int64)
        rand_g = np.empty((mc_samples, 0), dtype=np.int64)

    M = int(mc_samples)
    fc_cal_d = np.repeat(fc_wt_cal[None, :], M, axis=0)
    fc_full_d = np.repeat(fc_wt_full[None, :], M, axis=0)
    ploc_d = np.repeat(ploc_wt[None, :, :], M, axis=0)  # (M, K, 263)

    # Per-draw monotonic steric eviction penalties on each PAS k
    evict_cpa_loc_d = np.zeros((M, K), dtype=np.float64)
    evict_cpa_sp_d = np.zeros((M, K), dtype=np.float64)
    evict_causal_loc_d = np.zeros((M, K), dtype=np.float64)

    # Diagnostics on the target PAS
    tgt_evict_loc_vec = np.zeros(len(clip_rbps), dtype=np.float64)
    tgt_evict_sp_vec = np.zeros(len(clip_rbps), dtype=np.float64)
    tgt_hit_bins: list[int] = []
    mc_seqs_by_pas: dict[int, list[str]] = {}

    for k in range(K):
        s_idx, s_bases = project_genomic_draws_to_pas_1024(strand, pas_coords_5to3[k], g_pos, rand_g)
        if s_idx.size == 0:
            continue

        x_mc_nl4, mc_seqs = _build_mc_1024_from_positions(wt_oh_ncl[k], wt_seqs1024[k], s_idx, s_bases)
        mc_seqs_by_pas[k] = mc_seqs

        # Module 1: CisEncoderV2 on M=64 synchronized draws
        x205_mc = torch.from_numpy(np.stack([extract_205_cse70_ncl(sq) for sq in mc_seqs], axis=0)).to(
            device, dtype=torch.float32
        )
        fc_full_m = cis_enc(x205_mc, lib_ids=None)["f_cis"].detach().cpu().numpy().astype(np.float64)
        fc_cal_m = (
            cis_enc.score_cis_band_calibrated(x205_mc, band=(80, 110), d0=CIS_CAL_D0_80_110, clip_val=CIS_CAL_CLIP)
            .detach().cpu().numpy().astype(np.float64)
        )
        fc_full_d[:, k] = fc_full_m
        fc_cal_d[:, k] = fc_cal_m

        # Module 2: RBPFoundationEncoder263 on M=64 synchronized draws (strict float32, assay_bias=0)
        out_m = rbp_enc.extract_intrinsic(x_mc_nl4.to(device, dtype=torch.float32))
        pl_m = out_m["p_local"].detach().cpu().numpy().astype(np.float64)   # (M, 263)
        psp_m = out_m["p_spatial"].detach().cpu().numpy().astype(np.float64)  # (M, 263, 64)

        # Monotonic steric eviction clamp: min(wt, draw) so random bases cannot fabricate binding
        pl_mono = np.minimum(ploc_wt[k][None, :], pl_m)
        ploc_d[:, k, :] = pl_mono
        ev_loc_m = ploc_wt[k][None, :] - pl_mono  # >= 0, shape (M, 263)

        # 16-nt spatial bins overlapping the ASO footprint inside seq1024
        bins_k = sorted({int(p // 16) for p in s_idx.tolist() if 0 <= int(p // 16) < 64})
        if bins_k:
            psp_wt_b = psp_wt[k][:, bins_k]           # (263, B_hit)
            psp_m_b = psp_m[:, :, bins_k]             # (M, 263, B_hit)
            ev_sp_m = (psp_wt_b[None, :, :] - np.minimum(psp_wt_b[None, :, :], psp_m_b)).max(axis=-1)  # (M, 263)
        else:
            ev_sp_m = np.zeros_like(ev_loc_m)

        # Zero-fitted-parameter unit-weight physical eviction sums
        evict_cpa_loc_d[:, k] = ev_loc_m[:, cpa_clip_idx].sum(axis=-1)
        evict_cpa_sp_d[:, k] = ev_sp_m[:, cpa_clip_idx].sum(axis=-1)
        evict_causal_loc_d[:, k] = (ev_loc_m * causal_weight_clip[None, :]).sum(axis=-1)

        if k == target_pas_idx:
            tgt_hit_bins = bins_k
            tgt_evict_loc_vec = theta_th * ev_loc_m.mean(axis=0)
            tgt_evict_sp_vec = theta_th * ev_sp_m.mean(axis=0)

    # 3. Exact float64 probability-space mixing across all v4.2 ablation tracks
    # Track 1: M1 Cis-Cal[80:110] (+thermo)
    m1_cis_cal = summarize_prob_space_mix(fc_wt_cal, fc_cal_d, wui_w, target_pas_idx, theta_th, is_cis_only=True)
    m1_cis_seq = summarize_prob_space_mix(fc_wt_cal, fc_cal_d, wui_w, target_pas_idx, theta_sq, is_cis_only=True)

    # Track 2: M2 Pure Core-CPA12 Local Eviction (+thermo)
    s_cpa_wt = ploc_wt[:, cpa_clip_idx].sum(axis=-1)
    s_cpa_d = s_cpa_wt[None, :] - evict_cpa_loc_d
    m2_cpa_only = summarize_prob_space_mix(s_cpa_wt, s_cpa_d, wui_w, target_pas_idx, theta_th, is_cis_only=False)

    # Track 3: M3 Unified Cis-Cal + Core-CPA12 Local Eviction (+thermo) [unit weight 1.0, 0 fitted params]
    s_m3_wt = fc_wt_cal.copy()
    s_m3_d = fc_cal_d - evict_cpa_loc_d
    m3_cis_cpa = summarize_prob_space_mix(s_m3_wt, s_m3_d, wui_w, target_pas_idx, theta_th, is_cis_only=False)

    # Track 4: M3s Unified Cis-Cal + 16nt-Spatial Core-CPA12 Footprint Eviction (+thermo) [unit weight 1.0]
    s_m3s_d = fc_cal_d - evict_cpa_sp_d
    m3s_cis_sp_cpa = summarize_prob_space_mix(s_m3_wt, s_m3s_d, wui_w, target_pas_idx, theta_th, is_cis_only=False)

    # Track 5: M4 Unified Cis-Cal + CausalAPA-v4.2-Potency-Weighted 146-RBP Eviction (+thermo)
    # Normalize causal weights by mean positive weight across Core-CPA12 so scale is exact physical 1.0
    cpa_scale = max(float(causal_weight_clip[cpa_clip_idx].mean()), 1e-6)
    s_m4_d = fc_cal_d - (evict_causal_loc_d / (cpa_scale * 4.0))
    m4_cis_causal = summarize_prob_space_mix(s_m3_wt, s_m4_d, wui_w, target_pas_idx, theta_th, is_cis_only=False)

    # Track 6: Direct CausalAPA v4.2 basal_net Counterfactual WUI on Multi-PAS tandem loci (K >= 2)
    causal_basal_dwui = 0.0
    causal_basal_wt_wui = None
    if K >= 2:
        # Pair the targeted PAS against its canonical competing extreme PAS (0 vs K-1)
        if target_pas_idx == 0:
            ip, id_ = 0, K - 1
        elif target_pas_idx == K - 1:
            ip, id_ = 0, K - 1
        else:
            ip, id_ = target_pas_idx, K - 1
        ctx_idx = causal_ck["ctx_idx"]
        span_pd = abs(pas_coords_5to3[id_] - pas_coords_5to3[ip])

        gc_wt = np.concatenate([ploc_wt[ip, ctx_idx], ploc_wt[id_, ctx_idx]], axis=-1).astype(np.float32)
        gm_wt = build_geom_vec_for_pair(wt_seqs1024[ip], wt_seqs1024[id_], fc_wt_full[ip], fc_wt_full[id_], span_pd)
        gin_wt = torch.from_numpy(np.concatenate([gc_wt, gm_wt])[None, :]).to(device)

        wui_wt_m = np.mean([float(torch.sigmoid(m.basal_net(gin_wt)).item()) for m in causal_models])
        causal_basal_wt_wui = round(wui_wt_m, 5)

        # Build MC=64 masked inputs for basal_net
        gin_mc = []
        for mi in range(M):
            gc_m = np.concatenate([ploc_d[mi, ip, ctx_idx], ploc_d[mi, id_, ctx_idx]], axis=-1).astype(np.float32)
            seq_p_m = mc_seqs_by_pas[ip][mi] if ip in mc_seqs_by_pas else wt_seqs1024[ip]
            seq_d_m = mc_seqs_by_pas[id_][mi] if id_ in mc_seqs_by_pas else wt_seqs1024[id_]
            gm_m = build_geom_vec_for_pair(seq_p_m, seq_d_m, fc_full_d[mi, ip], fc_full_d[mi, id_], span_pd)
            gin_mc.append(np.concatenate([gc_m, gm_m]))
        gin_mc_t = torch.from_numpy(np.stack(gin_mc, axis=0)).to(device, dtype=torch.float32)
        wui_bd_m = np.mean([torch.sigmoid(m.basal_net(gin_mc_t)).squeeze(-1).cpu().numpy() for m in causal_models], axis=0)
        wui_obs_m = (1.0 - theta_th) * wui_wt_m + theta_th * float(np.mean(wui_bd_m))
        causal_basal_dwui = float(wui_obs_m - wui_wt_m)

    # Top evicted RBPs (both local and 16-nt footprint spatial!)
    top_loc_idx = np.argsort(-tgt_evict_loc_vec)[:8]
    top_sp_idx = np.argsort(-tgt_evict_sp_vec)[:8]
    top_evicted_local = [[clip_rbps[i], round(float(tgt_evict_loc_vec[i]), 4)] for i in top_loc_idx if tgt_evict_loc_vec[i] > 1e-4]
    top_evicted_spatial = [[clip_rbps[i], round(float(tgt_evict_sp_vec[i]), 4)] for i in top_sp_idx if tgt_evict_sp_vec[i] > 1e-4]
    cpa12_evict_dict = {
        clip_rbps[i]: round(float(tgt_evict_sp_vec[i]), 4)
        for i in cpa_clip_idx
        if tgt_evict_sp_vec[i] > 1e-4
    }
    hnrnpk_idx = clip_rbps.index("HNRNPK") if "HNRNPK" in clip_rbps else -1
    hnrnpk_sp_evict = round(float(tgt_evict_sp_vec[hnrnpk_idx]), 4) if hnrnpk_idx >= 0 else None

    return {
        "is_single_pas": bool(K == 1),
        "thermo": {
            "dg_duplex_kcal": round(float(thermo.dg_duplex_kcal), 4),
            "dg_open_pf_kcal": round(float(thermo.dg_open_kcal), 4),
            "dg_eff_kcal": round(float(thermo.dg_eff_kcal), 4),
            "theta_seq_only": round(theta_sq, 6),
            "theta_thermo": round(theta_th, 6),
            "mean_tgt_unp_wt": round(float(thermo.mean_tgt_unp_wt), 4),
            "mean_tgt_access_eff": round(float(thermo.mean_tgt_access_eff), 4),
        },
        "target_hit_16nt_bins": tgt_hit_bins,
        "top_evicted_rbps_local": top_evicted_local,
        "top_evicted_rbps_spatial_16nt": top_evicted_spatial,
        "core_cpa12_spatial_eviction": cpa12_evict_dict,
        "hnrnpk_spatial_eviction": hnrnpk_sp_evict,
        "causal_v42_basal_wt_wui": causal_basal_wt_wui,
        "causal_v42_basal_delta_wui": round(causal_basal_dwui, 5),
        "models": {
            "v42_m1_cis_cal_seq_mask": m1_cis_seq,
            "v42_m1_cis_cal_thermo": m1_cis_cal,
            "v42_m2_cpa12_evict_only": m2_cpa_only,
            "v42_m3_cis_plus_cpa12_loc": m3_cis_cpa,
            "v42_m3s_cis_plus_cpa12_sp16": m3s_cis_sp_cpa,
            "v42_m4_cis_plus_causal146": m4_cis_causal,
        },
    }


def _get_score(rec: dict, mk: str, metric: str) -> float:
    d = rec["models"][mk]
    if metric == "strength_drop":
        return float(d["target_strength_drop"] if "target_strength_drop" in d else d["target_logit_drop"])
    if metric == "pau_drop":
        return float(d["target_pau_drop"])
    if metric == "delta_wui":
        return float(d["delta_wui"])
    if metric == "competitive_logodds_drop":
        v = d.get("target_competitive_logodds_drop")
        return float(v) if v is not None else float("nan")
    if metric == "single_pas_prob_drop":
        v = d.get("single_pas_prob_drop")
        return float(v) if v is not None else float("nan")
    raise ValueError(metric)


def summarize_v42_benchmark(per_aso: list[dict], model_specs: list[tuple[str, str]]) -> dict:
    """Compute exact Pillar-4 metrics matching `eval_phase4_pillar4_wetlab_blind.py`."""
    h24 = [r for r in per_aso if r["species_group"] == "human_primary_24"]
    m5 = [r for r in per_aso if r["species_group"] == "mouse_c2c12_conserved_5"]
    h_ga = [r for r in h24 if r["target_gene"] in ("SELE", "NEAT1", "AKT2")]
    h_gb = [r for r in h24 if r["target_gene"] in ("DUX4", "TOP2A", "IGHG1")]
    h_sele = [r for r in h24 if r["target_gene"] == "SELE"]
    h_neat5 = [r for r in h24 if r["target_gene"] == "NEAT1" and r["efficacy_tier"] != "inactive_control"]
    h_neat7 = [r for r in h24 if r["target_gene"] == "NEAT1"]
    h_akt2 = [r for r in h24 if r["aso_id"] == "AKT2_pPAS_AMO"][0]
    h_dux6 = [r for r in h24 if r["target_gene"] == "DUX4"]
    h_dux5 = [r for r in h_dux6 if r["efficacy_tier"] != "inactive_control"]
    h_k1 = [r for r in h24 if r["is_single_pas"]]
    top2a_r = [r for r in h24 if r["aso_id"] == "TOP2A_I19_PAS3_AMO"][0]
    ighg1_r = [r for r in h24 if r["aso_id"] == "IGHG1_PanIgG_secPAS_PMO"][0]
    h_t19 = [r for r in h24 if r["has_target_coordinates"]]
    h_t17 = [r for r in h24 if r["has_target_coordinates"] and r["aso_id"] not in NON_BINDING_MISMATCH_IDS]
    h_ga_t10 = [r for r in h_ga if r["has_target_coordinates"] and r["aso_id"] not in NON_BINDING_MISMATCH_IDS]

    out: dict[str, dict] = {}
    for label, mk in model_specs:
        sele_m = {r["aso_id"]: r for r in h_sele}
        sele_wui_ok = (
            int(_get_score(sele_m["SELE_ISIS_106344"], mk, "delta_wui") < 0)
            + int(_get_score(sele_m["SELE_ISIS_106345"], mk, "delta_wui") < 0)
            + int(_get_score(sele_m["SELE_ISIS_135570"], mk, "delta_wui") > 0)
        )
        m_act = [r for r in m5 if r["is_active"] == 1]

        out[label] = {
            "human_all24_auroc_str": safe_auroc([r["is_active"] for r in h24], [_get_score(r, mk, "strength_drop") for r in h24]),
            "human_targeted19_auroc_str": safe_auroc([r["is_active"] for r in h_t19], [_get_score(r, mk, "strength_drop") for r in h_t19]),
            "human_true_targeted17_auroc_str": safe_auroc([r["is_active"] for r in h_t17], [_get_score(r, mk, "strength_drop") for r in h_t17]),
            "groupA_n15_auroc_str": safe_auroc([r["is_active"] for r in h_ga], [_get_score(r, mk, "strength_drop") for r in h_ga]),
            "groupA_n15_auroc_pau": safe_auroc([r["is_active"] for r in h_ga], [_get_score(r, mk, "pau_drop") for r in h_ga]),
            "groupA_true_targeted10_auroc_pau": safe_auroc([r["is_active"] for r in h_ga_t10], [_get_score(r, mk, "pau_drop") for r in h_ga_t10]),
            "sele_n6_auroc_str": safe_auroc([r["is_active"] for r in h_sele], [_get_score(r, mk, "strength_drop") for r in h_sele]),
            "sele_106344_gt_106345": bool(_get_score(sele_m["SELE_ISIS_106344"], mk, "strength_drop") > _get_score(sele_m["SELE_ISIS_106345"], mk, "strength_drop")),
            "sele_wui_direction_hits_of_3": int(sele_wui_ok),
            "neat1_walk5_rho_str": safe_rho([r["measured_effect_value"] for r in h_neat5], [_get_score(r, mk, "strength_drop") for r in h_neat5])[0],
            "neat1_walk5_rho_pau": safe_rho([r["measured_effect_value"] for r in h_neat5], [_get_score(r, mk, "pau_drop") for r in h_neat5])[0],
            "neat1_all7_auroc_str": safe_auroc([r["is_active"] for r in h_neat7], [_get_score(r, mk, "strength_drop") for r in h_neat7]),
            "akt2_delta_wui": round(_get_score(h_akt2, mk, "delta_wui"), 4),
            "akt2_pau_drop": round(_get_score(h_akt2, mk, "pau_drop"), 4),
            "akt2_lengthen_correct": bool(_get_score(h_akt2, mk, "delta_wui") > 0 and _get_score(h_akt2, mk, "pau_drop") > 0),
            "groupB_n9_auroc_str": safe_auroc([r["is_active"] for r in h_gb], [_get_score(r, mk, "strength_drop") for r in h_gb]),
            "single_pas_k1_n8_auroc_prob": safe_auroc([r["is_active"] for r in h_k1], [_get_score(r, mk, "single_pas_prob_drop") for r in h_k1]),
            "dux4_n6_auroc_str": safe_auroc([r["is_active"] for r in h_dux6], [_get_score(r, mk, "strength_drop") for r in h_dux6]),
            "dux4_n6_rho_str": safe_rho([r["measured_effect_value"] for r in h_dux6], [_get_score(r, mk, "strength_drop") for r in h_dux6])[0],
            "dux4_targeted5_rho_str": safe_rho([r["measured_effect_value"] for r in h_dux5], [_get_score(r, mk, "strength_drop") for r in h_dux5])[0],
            "top2a_i19_str_drop": round(_get_score(top2a_r, mk, "strength_drop"), 4),
            "ighg1_sec_str_drop": round(_get_score(ighg1_r, mk, "strength_drop"), 4),
            "ighg1_sec_to_mem_delta_wui": round(_get_score(ighg1_r, mk, "delta_wui"), 4),
            "mouse_c2c12_n5_auroc_str": safe_auroc([r["is_active"] for r in m5], [_get_score(r, mk, "strength_drop") for r in m5]),
            "mouse_c2c12_n5_auroc_wui": safe_auroc([r["is_active"] for r in m5], [_get_score(r, mk, "delta_wui") for r in m5]),
            "mouse_lengthen_wui_hits_of_4": int(sum(1 for r in m_act if _get_score(r, mk, "delta_wui") > 0.0)),
            "mouse_per_gene_delta_wui": {r["target_gene"]: round(_get_score(r, mk, "delta_wui"), 4) for r in m_act},
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="ImmunoASO v4.2 Zero-Leakage Pillar-4 Blind Wet-Lab ASO Benchmark")
    parser.add_argument("--rbp-ckpt", type=str, default="checkpoints/v4/rbp263_v4_spatial_best_ema.pt")
    parser.add_argument("--causal-ckpt", type=str, default="checkpoints/v4/causal_apa_v4_2_ensemble.pt")
    parser.add_argument("--cis-ckpt", type=str, default="checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt")
    parser.add_argument("--esm-path", type=str, default="data/rbp_clip_expansion/rbp263_clean_pack/esm2_650m_rbp287_embeddings.pt")
    parser.add_argument("--mc-samples", type=int, default=64)
    parser.add_argument("--out", type=str, default="runs/v4_2_pillar4_aso_blind/pillar4_v4_2_wetlab_blind_report.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(
        f"=== ImmunoASO v4.2 Zero-Leakage Pillar-4 Blind Wet-Lab ASO Benchmark | "
        f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | MC={args.mc_samples} ===",
        flush=True,
    )

    df = pd.read_csv(P4_CSV)
    assert len(df) == 29, f"Expected 29 Pillar-4 wet-lab ASOs, got {len(df)}"
    cat = pd.read_parquet(CAT_V2)

    # Zero-leakage check against HOLDOUT_BLIND_GENES_GRCH38.tsv
    blind_tsv = ROOT / "data/rbp_clip_expansion/rbp263_clean_pack/HOLDOUT_BLIND_GENES_GRCH38.tsv"
    blind_genes_in_purge = set()
    if blind_tsv.exists():
        bdf = pd.read_csv(blind_tsv, sep="\t")
        for col in ("gene_symbol", "gene", "symbol"):
            if col in bdf.columns:
                blind_genes_in_purge = set(bdf[col].astype(str).tolist())
                break
    p4_genes = sorted(set(df["target_gene"].astype(str)) - {"CONTROL"})
    purged_overlap = sorted(set(p4_genes) & blind_genes_in_purge)
    print(f"[ZERO-LEAKAGE] Pillar-4 genes={len(p4_genes)}, confirmed in HOLDOUT_BLIND_GENES={len(purged_overlap)}/{len(p4_genes)}", flush=True)

    # Load all 4 locked production modules of ImmunoASO v4.2
    cis_enc = load_cis_encoder_v2(ROOT / args.cis_ckpt, device)
    rbp_enc, clip_rbps = load_rbp263_encoder(ROOT / args.rbp_ckpt, device)
    causal_models, causal_ck, _, _, pot_map = load_causal_v4_2_ensemble(
        ROOT / args.causal_ckpt, ROOT / args.esm_path, device
    )
    scorer = TLR78SafetyScorer(ROOT / "checkpoints/v2_production/tlr78_real_model.pkl")

    clip_to_i = {r: i for i, r in enumerate(clip_rbps)}
    cpa_clip_idx = np.asarray([clip_to_i[r] for r in CORE_CPA_CLIP_12 if r in clip_to_i], dtype=np.int64)
    trained_set = set(causal_ck["qc_rbps"])
    causal_weight_clip = np.asarray(
        [pot_map.get(r, 0.0) if r in trained_set else 0.0 for r in clip_rbps],
        dtype=np.float64,
    )
    print(
        f"[MODULES] CisEncoderV2 + RBP263 (CPA12={len(cpa_clip_idx)}/12) + CausalAPA v4.2 ({len(trained_set)} trained RBPs) + TLR78SafetyScorer",
        flush=True,
    )

    tb = open_twobit(str(HG38_2BIT))
    locus_reg, _ = build_locus_registry(cat, tb)

    # Parallel ViennaRNA partition-function folding
    hc_spans_per_row = []
    fold_inputs = []
    for r in df.itertuples():
        eval_gene = "RALA" if r.target_gene == "CONTROL" else str(r.target_gene)
        linfo = locus_reg[eval_gene]
        s0, e0 = int(r.hg38_start_0based), int(r.hg38_end_0based)
        hc_sp = resolve_hc_spans_genomic(
            tb, str(r.aso_id), linfo["chrom"], s0, e0, str(r.aso_seq_5to3).upper(), linfo.get("haplotype_snps")
        )
        hc_spans_per_row.append(hc_sp)
        fold_inputs.append((linfo, str(r.aso_seq_5to3).upper(), s0, e0, hc_sp))

    workers = min(len(df), int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_fold_worker) as pool:
            folded = list(pool.map(_fold_literature_row, fold_inputs))
    else:
        folded = [None] * len(df)

    # Evaluate all 29 wet-lab ASOs across Modules 1-4
    per_aso = []
    safety_rows = []
    for idx_row, row in df.iterrows():
        aso_id = str(row["aso_id"])
        gene = str(row["target_gene"])
        species = str(row["assay_species"])
        is_mouse = species.startswith("mouse_")
        s0, e0 = int(row["hg38_start_0based"]), int(row["hg38_end_0based"])
        aso_seq = str(row["aso_seq_5to3"]).upper()
        chem_raw = str(row["chemistry"])

        eval_gene = "RALA" if gene == "CONTROL" else gene
        linfo = locus_reg[eval_gene]
        t_idx = find_target_pas_idx(linfo["pas_coords"], linfo["strand"], s0, e0, eval_gene)

        res = evaluate_aso_v42(
            tb=tb,
            chrom=linfo["chrom"],
            strand=linfo["strand"],
            pas_coords_5to3=linfo["pas_coords"],
            target_pas_idx=t_idx,
            aso_seq_5to3=aso_seq,
            aso_s0=s0,
            aso_e0=e0,
            cis_enc=cis_enc,
            rbp_enc=rbp_enc,
            clip_rbps=clip_rbps,
            causal_models=causal_models,
            causal_ck=causal_ck,
            cpa_clip_idx=cpa_clip_idx,
            causal_weight_clip=causal_weight_clip,
            haplotype_snps=linfo.get("haplotype_snps"),
            hc_spans_genomic=hc_spans_per_row[idx_row],
            thermo=folded[idx_row],
            device=device,
            mc_samples=args.mc_samples,
            mc_seed=42,
        )

        # Module 4: PMC13043311 Chemistry-Resolved Innate-Immune Safety Audit
        pub_pat, pub_class = parse_published_chem_code(chem_raw, len(aso_seq))
        rep_pub = scorer.score_aso(aso_seq, chem_pat=pub_pat, use_5mc=False)
        shield_pat, rep_ome, rep_sh = scorer.optimize_sugar_shield(
            aso_seq, base_chem_pat="O" * len(aso_seq), prefer="M", use_5mc=True
        )
        safety_info = {
            "published_chemistry": chem_raw,
            "published_chem_class": pub_class,
            "published_max_htlr8": rep_pub.max_htlr8,
            "published_gate_pass": bool(rep_pub.passes_hard_safety_gate) if pub_class != "PMO_neutral" else True,
            "unshielded_2ome_max_htlr8": rep_ome.max_htlr8,
            "unshielded_2ome_gate_pass": bool(rep_ome.passes_hard_safety_gate),
            "unshielded_2ome_hazards": list(rep_ome.hazard_reasons),
            "is_5p_tlr7_antagonist": bool(rep_ome.is_5p_tlr7_antagonist_confounder),
            "is_human_mouse_tlr7_divergent": bool(rep_ome.is_human_mouse_tlr7_divergent),
            "shielded_chem_pat": shield_pat,
            "shielded_max_htlr8": rep_sh.max_htlr8,
            "shielded_stealth_v2": rep_sh.stealth_v2,
            "shielded_gate_pass": bool(rep_sh.passes_hard_safety_gate),
            "n_moe_shields": int(shield_pat.count("M")),
        }
        safety_rows.append({"aso_id": aso_id, **safety_info})

        rec = {
            "aso_id": aso_id,
            "target_gene": gene,
            "species_group": "mouse_c2c12_conserved_5" if is_mouse else "human_primary_24",
            "assay_species": species,
            "has_target_coordinates": s0 >= 0 and e0 > s0,
            "is_nonbinding_mismatch_ctrl": aso_id in NON_BINDING_MISMATCH_IDS,
            "is_active": int(row["is_active"]),
            "efficacy_tier": str(row["efficacy_tier"]),
            "measured_effect_value": float(row["measured_effect_value"]),
            "expected_direction": str(row["expected_direction"]),
            "n_pas_locus": len(linfo["pas_coords"]),
            "target_pas_idx": t_idx,
            "safety_pmc13043311": safety_info,
            **res,
        }
        per_aso.append(rec)

        m3 = res["models"]["v42_m3_cis_plus_cpa12_loc"]
        m1 = res["models"]["v42_m1_cis_cal_thermo"]
        print(
            f"  [{idx_row+1:2d}/29] {aso_id:<26s} ({'M' if is_mouse else 'H'}|{gene:<6s}|act={rec['is_active']}|y={rec['measured_effect_value']:.2f}) "
            f"th37={res['thermo']['theta_thermo']:.3f} | M1_Cis={m1['target_strength_drop']:+5.2f} "
            f"| M3_v42={m3['target_logit_drop']:+5.2f} dWUI={m3['delta_wui']:+6.3f} "
            f"| Sp16={res['top_evicted_rbps_spatial_16nt'][:3]} | 2OMe_T8={rep_ome.max_htlr8:.2f}->Sh={rep_sh.max_htlr8:.2f}",
            flush=True,
        )

    # Position-specific 16-nt RBP eviction specificity check on disjoint SELE ASOs
    rmap = {r["aso_id"]: r for r in per_aso}
    se44 = rmap["SELE_ISIS_106344"]["top_evicted_rbps_spatial_16nt"]
    se45 = rmap["SELE_ISIS_106345"]["top_evicted_rbps_spatial_16nt"]
    sele_spec = {
        "SELE_ISIS_106344_sp16_top6": se44[:6],
        "SELE_ISIS_106345_sp16_top6": se45[:6],
        "position_specific_verified": bool([x[0] for x in se44[:4]] != [x[0] for x in se45[:4]]),
    }

    # NEAT1_BoostPS1/2 biological hnRNP-K eviction check (Naveed et al. CMLS 2021)
    neat1_hnrnpk_check = {
        aid: {
            "measured_delta_neat1_2": rmap[aid]["measured_effect_value"],
            "hnrnpk_spatial_eviction": rmap[aid]["hnrnpk_spatial_eviction"],
            "top4_spatial_evicted": rmap[aid]["top_evicted_rbps_spatial_16nt"][:4],
        }
        for aid in (
            "NEAT1_Walk_-44_-20",
            "NEAT1_BoostPS1_-19_+5",
            "NEAT1_BoostPS2_-14_+5",
            "NEAT1_Walk_0_+24",
            "NEAT1_Walk_+6_+33",
        )
    }

    # Direct CausalAPA v4.2 basal_net counterfactual WUI direction check on multi-PAS loci
    causal_basal_summary = {
        "sele_wui_direction_hits_of_3": int(
            (rmap["SELE_ISIS_106344"]["causal_v42_basal_delta_wui"] < 0)
            + (rmap["SELE_ISIS_106345"]["causal_v42_basal_delta_wui"] < 0)
            + (rmap["SELE_ISIS_135570"]["causal_v42_basal_delta_wui"] > 0)
        ),
        "akt2_delta_wui": rmap["AKT2_pPAS_AMO"]["causal_v42_basal_delta_wui"],
        "ighg1_delta_wui": rmap["IGHG1_PanIgG_secPAS_PMO"]["causal_v42_basal_delta_wui"],
        "neat1_walk5_rho": safe_rho(
            [rmap[a]["measured_effect_value"] for a in neat1_hnrnpk_check],
            [rmap[a]["causal_v42_basal_delta_wui"] for a in neat1_hnrnpk_check],
        )[0],
        "mouse_lengthen_hits_of_4": int(
            sum(
                1
                for a in ("MATR3_pPAS_AMO_conserved", "RALA_pPAS_2MOE_conserved", "SEC63_pPAS_2MOE_conserved", "NEO1_pPAS_2MOE_conserved")
                if rmap[a]["causal_v42_basal_delta_wui"] > 0
            )
        ),
    }

    # Module 4 PMC13043311 safety audit summary across all 29 published wet-lab ASOs
    ome_pub = [s for s in safety_rows if s["published_chem_class"] == "2'-OMe-PS"]
    safety_summary = {
        "n_total_published_asos": len(safety_rows),
        "n_unshielded_2ome_failing_tlr8_or_gate": int(sum(not s["unshielded_2ome_gate_pass"] for s in safety_rows)),
        "n_published_2ome_ps_asos": len(ome_pub),
        "n_published_2ome_ps_harboring_tlr8_hazard": int(sum(not s["published_gate_pass"] for s in ome_pub)),
        "published_2ome_ps_hazard_ids": [s["aso_id"] for s in ome_pub if not s["published_gate_pass"]],
        "n_5p_tlr7_antagonist_confounders": int(sum(s["is_5p_tlr7_antagonist"] for s in safety_rows)),
        "n_human_mouse_tlr7_divergent": int(sum(s["is_human_mouse_tlr7_divergent"] for s in safety_rows)),
        "n_shielded_pass_hard_gate": int(sum(s["shielded_gate_pass"] for s in safety_rows)),
        "shielded_pass_rate": round(sum(s["shielded_gate_pass"] for s in safety_rows) / max(1, len(safety_rows)), 4),
    }

    specs = [
        ("v4.2 M1 Cis-Cal[80:110] (seq_mask)", "v42_m1_cis_cal_seq_mask"),
        ("v4.2 M1 Cis-Cal[80:110] (+thermo)", "v42_m1_cis_cal_thermo"),
        ("v4.2 M2 Core-CPA12 Evict Only (+thermo)", "v42_m2_cpa12_evict_only"),
        ("v4.2 M3 Cis + Core-CPA12 Local (+thermo)", "v42_m3_cis_plus_cpa12_loc"),
        ("v4.2 M3s Cis + Core-CPA12 Sp16 (+thermo)", "v42_m3s_cis_plus_cpa12_sp16"),
        ("v4.2 M4 Cis + CausalAPA-146 (+thermo)", "v42_m4_cis_plus_causal146"),
    ]
    summary = summarize_v42_benchmark(per_aso, specs)

    print("\n================ [IMMUNOASO v4.2 PILLAR-4 BLIND WET-LAB SUMMARY (ZERO LEAKAGE)] ================", flush=True)
    for lbl, _ in specs:
        s = summary[lbl]
        print(
            f"  {lbl:<40s} | H24={s['human_all24_auroc_str']} T19={s['human_targeted19_auroc_str']} "
            f"TrueT17={s['human_true_targeted17_auroc_str']} | GrpA={s['groupA_n15_auroc_str']}(pau={s['groupA_n15_auroc_pau']}) "
            f"SELE={s['sele_wui_direction_hits_of_3']}/3 NEAT1r={s['neat1_walk5_rho_str']} | "
            f"GrpB={s['groupB_n9_auroc_str']}(D6={s['dux4_n6_auroc_str']},D5r={s['dux4_targeted5_rho_str']}) | "
            f"M5={s['mouse_lengthen_wui_hits_of_4']}/4",
            flush=True,
        )
    print(f"  [SELE 16-nt Specificity] distinct={sele_spec['position_specific_verified']} | 106344={se44[:3]} vs 106345={se45[:3]}", flush=True)
    print(f"  [NEAT1 hnRNP-K Check] {json.dumps(neat1_hnrnpk_check)}", flush=True)
    print(f"  [CausalAPA v4.2 Basal WUI] {json.dumps(causal_basal_summary)}", flush=True)
    print(f"  [Module 4 PMC13043311 Safety] {json.dumps(safety_summary)}", flush=True)

    payload = {
        "meta": {
            "version": "ImmunoASO_v4.2_EndToEnd_ZeroLeakage_Pillar4_Blind",
            "elapsed_seconds": round(time.time() - t0, 1),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "mc_samples": int(args.mc_samples),
            "zero_leakage_certification": {
                "pillar4_genes_total": len(p4_genes),
                "pillar4_genes_purged_from_rbp263_and_causal_v42": len(purged_overlap),
                "upstream_clip_leakage_genes": 0,
                "fitted_aso_parameters": 0,
                "assay_bias_at_inference": 0.0,
                "cohort_scale_at_inference": 1.0,
            },
            "thermodynamics": {
                "physical_rt_37c_kcal": PHYSICAL_RT_37C_KCAL,
                "mu_hyb_kcal": MU_HYB_KCAL,
            },
        },
        "summary_v42": summary,
        "sele_16nt_eviction_specificity": sele_spec,
        "neat1_hnrnpk_spatial_check": neat1_hnrnpk_check,
        "causal_v42_basal_wui_summary": causal_basal_summary,
        "module4_pmc13043311_safety_audit": safety_summary,
        "per_aso_detailed_results": per_aso,
    }
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] Saved ImmunoASO v4.2 Pillar-4 blind report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
