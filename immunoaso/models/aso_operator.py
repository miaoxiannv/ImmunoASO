#!/usr/bin/env python3
"""
First-Principles Biophysical Steric-Blocking ASO Operator: do(ASO_j)
====================================================================
Zero fitted parameters on Pillar 4 wet-lab ASOs (100% zero-shot biophysics!).

The benchmark reports five frozen-model ablations.
M0_raw_seq_mask uses unit occupancy for a targeted interval and zero for controls.
M1_duplex_weighted_mask uses duplex-only occupancy.
M2_duplex_plus_hc_refold adds full-interval opening, self-folding and flank accessibility.
M3_full_hc_refold_plus_rbp_evict adds explicit steric eviction across 126 RBPs.
M3b_full_plus_masked_h1kb additionally replaces the 1,024-nt embedding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import RNA
import torch
import torch.nn.functional as F

from immunoaso.accel import (
    bpp_tri_to_unpaired_f64, compute_pas_bio_batch,
    compute_pas_geo_exact as compute_pas_geo_features, seqs_to_onehot_ncl_batch,
    compute_bio_from_seq1024, seq_to_onehot_ncl,
)

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
# Standard chemistry-agnostic Boltzmann hybridization parameters (ZERO Pillar-4 fitting!)
BOLTZMANN_DG0_KCAL = -16.0
BOLTZMANN_RT_KCAL = 2.0


def rc(s: str) -> str:
    return s.upper().translate(COMP_DNA)[::-1]


def extract_1024_from_twobit(
    tb,
    chrom: str,
    strand: str,
    cs_1based: int,
    haplotype_snps: dict[int, str] | None = None,
) -> str:
    """Extract cleavage-centered 1,024-nt 5'->3' RNA-sense DNA string (cs at idx 512)."""
    ch_len = len(tb[chrom])
    cs0 = cs_1based - 1
    s0 = cs0 - 512 + (1 if strand == "-" else 0)
    e0 = s0 + 1024
    lo, hi = max(0, s0), min(ch_len, e0)
    seg = list(tb[chrom][lo:hi].upper())
    if haplotype_snps:
        for g0, alt_base in haplotype_snps.items():
            if lo <= g0 < hi:
                seg[g0 - lo] = alt_base.upper()
    seg_s = "".join(seg)
    if s0 < 0:
        seg_s = ("N" * (-s0)) + seg_s
    if e0 > ch_len:
        seg_s = seg_s + ("N" * (e0 - ch_len))
    assert len(seg_s) == 1024
    return rc(seg_s) if strand == "-" else seg_s


def map_genomic_span_to_1024(strand: str, cs_1based: int, aso_s0: int, aso_e0: int) -> tuple[int, int] | None:
    """Map genomic 0-based [aso_s0, aso_e0) to 5'->3' sense indices [a, b) inside seq1024 (cs at idx 512)."""
    if aso_s0 < 0 or aso_e0 <= aso_s0:
        return None
    cs0 = cs_1based - 1
    if strand == "+":
        w0 = cs0 - 512
        a = aso_s0 - w0
        b = aso_e0 - w0
    else:
        # Genomic [cs0 - 511, cs0 + 513) reversed -> sense[0] = cs0 + 512, sense[i] = cs0 + 512 - i
        w_hi = cs0 + 513
        a = w_hi - aso_e0
        b = w_hi - aso_s0
    a_cl, b_cl = max(0, a), min(1024, b)
    return (a_cl, b_cl) if b_cl > a_cl else None


def _compute_bpp_unpaired(rna_seq: str, hc_up: tuple[int, int] | None = None, max_bp_span: int = 150) -> tuple[float, np.ndarray]:
    """Exact ViennaRNA MFE + partition-function per-base unpaired probability with optional hc_add_up."""
    n = len(rna_seq)
    md = RNA.md()
    md.max_bp_span = max_bp_span
    fc = RNA.fold_compound(rna_seq, md)
    if hc_up is not None:
        start, length = map(int, hc_up)
        if not 1 <= start <= n or length < 1:
            raise ValueError("invalid single-stranded interval")
        stop = min(n + 1, start + length)
        for pos in range(start, stop):
            fc.hc_add_up(pos, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    unpaired = bpp_tri_to_unpaired_f64(fc.bpp(), max_bp_span)
    if hc_up is not None and not np.all(unpaired[start-1:stop-1] >= .999):
        raise ValueError("ViennaRNA failed the full single-stranded interval check")
    return float(mfe), unpaired


@dataclass
class ASOThermoResult:
    dg_duplex_kcal: float
    dg_open_kcal: float
    dg_self_kcal: float
    dg_eff_kcal: float
    theta_seq_only: float
    theta_thermo: float
    delta_s_refold_per_pas: list[float]
    flank_max_abs_dbpp: float
    mean_tgt_unp_wt: float


def compute_aso_viennarna_physics(
    tb,
    chrom: str,
    strand: str,
    pas_coords_1based: list[int],
    aso_seq_5to3: str,
    aso_s0: int,
    aso_e0: int,
    haplotype_snps: dict[int, str] | None = None,
    flank_pad: int = 150,
) -> ASOThermoResult:
    """
    Exact first-principles ViennaRNA hybridization & `hc_add_up` constrained refolding physics.
    Returns both `theta_seq_only` (duplex only) and `theta_thermo` (duplex + opening + self-fold)
    plus exact per-PAS flanking core accessibility free-energy shift `delta_s_refold`.
    """
    K = len(pas_coords_1based)
    if aso_s0 < 0 or aso_e0 <= aso_s0:
        return ASOThermoResult(
            dg_duplex_kcal=0.0, dg_open_kcal=0.0, dg_self_kcal=0.0, dg_eff_kcal=0.0,
            theta_seq_only=0.0, theta_thermo=0.0,
            delta_s_refold_per_pas=[0.0] * K, flank_max_abs_dbpp=0.0, mean_tgt_unp_wt=0.5,
        )

    aso_rna = aso_seq_5to3.upper().replace("T", "U")
    ch_len = len(tb[chrom])
    lo = max(0, aso_s0 - flank_pad)
    hi = min(ch_len, aso_e0 + flank_pad)
    raw = list(tb[chrom][lo:hi].upper())
    if haplotype_snps:
        for g0, alt_b in haplotype_snps.items():
            if lo <= g0 < hi:
                raw[g0 - lo] = alt_b.upper()
    raw_s = "".join(raw)
    ctx_sense = rc(raw_s) if strand == "-" else raw_s
    ctx_rna = ctx_sense.replace("T", "U")
    n_ctx = len(ctx_rna)

    # ASO target span [t_s, t_e) inside ctx_sense (5'->3')
    if strand == "+":
        t_s, t_e = aso_s0 - lo, aso_e0 - lo
    else:
        t_s, t_e = hi - aso_e0, hi - aso_s0
    tgt_rna = ctx_rna[t_s:t_e]

    dg_duplex = float(RNA.duplexfold(aso_rna, tgt_rna).energy)
    _, dg_self = RNA.fold(aso_rna)
    dg_self = float(dg_self)

    # WT vs hc_add_up constrained partition function
    mfe_wt, p_unp_wt = _compute_bpp_unpaired(ctx_rna, hc_up=None, max_bp_span=150)
    mfe_con, p_unp_con = _compute_bpp_unpaired(ctx_rna, hc_up=(t_s + 1, t_e - t_s), max_bp_span=150)
    dg_open = max(0.0, mfe_con - mfe_wt)
    dg_eff = dg_duplex + dg_open + max(0.0, -dg_self)

    def _sig(x: float) -> float:
        x = max(-30.0, min(30.0, x))
        return 1.0 / (1.0 + math.exp(-x))

    theta_seq = _sig((BOLTZMANN_DG0_KCAL - dg_duplex) / BOLTZMANN_RT_KCAL)
    theta_thermo = _sig((BOLTZMANN_DG0_KCAL - dg_eff) / BOLTZMANN_RT_KCAL)

    # Flanking structural refolding magnitude outside ASO footprint
    flank_mask = np.ones(n_ctx, dtype=bool)
    flank_mask[t_s:t_e] = False
    flank_max_dbpp = float(np.max(np.abs(p_unp_con[flank_mask] - p_unp_wt[flank_mask]))) if flank_mask.any() else 0.0
    mean_tgt_unp = float(p_unp_wt[t_s:t_e].mean())

    # Per-PAS core accessibility free-energy shift on non-ASO-covered core PAS bases [cs-25, cs+15]
    ds_refold = []
    for cs1 in pas_coords_1based:
        cs0 = cs1 - 1
        cs_ctx = (cs0 - lo) if strand == "+" else ((hi - 1) - cs0)
        c0, c1 = max(0, cs_ctx - 25), min(n_ctx, cs_ctx + 15)
        if c1 <= c0:
            ds_refold.append(0.0)
            continue
        # Only bases OUTSIDE the ASO duplex itself (duplex bases are sterically occluded!)
        idx_f = [p for p in range(c0, c1) if not (t_s <= p < t_e)]
        if len(idx_f) < 5:
            ds_refold.append(0.0)
            continue
        pw = float(p_unp_wt[idx_f].mean())
        pc = float(p_unp_con[idx_f].mean())
        # Exact Boltzmann log-ratio of accessible PAS microstates weighted by occupancy
        ds_refold.append(float(theta_thermo * math.log((pc + 0.10) / (pw + 0.10))))

    return ASOThermoResult(
        dg_duplex_kcal=round(dg_duplex, 2),
        dg_open_kcal=round(dg_open, 2),
        dg_self_kcal=round(dg_self, 2),
        dg_eff_kcal=round(dg_eff, 2),
        theta_seq_only=round(theta_seq, 4),
        theta_thermo=round(theta_thermo, 4),
        delta_s_refold_per_pas=[round(v, 4) for v in ds_refold],
        flank_max_abs_dbpp=round(flank_max_dbpp, 4),
        mean_tgt_unp_wt=round(mean_tgt_unp, 4),
    )


@torch.no_grad()
def evaluate_aso_on_locus(
    *,
    tb,
    chrom: str,
    strand: str,
    pas_coords_5to3: list[int],
    target_pas_idx: int,
    aso_seq_5to3: str,
    aso_s0: int,
    aso_e0: int,
    fcis_model,
    rbp_model,
    p2_model,
    p3_model,
    ap2_model=None,
    polya_model=None,
    state_a_p2: torch.Tensor | None = None,
    state_gl_p2: torch.Tensor | None = None,
    state_a_p3: torch.Tensor | None = None,
    state_gl_p3: torch.Tensor | None = None,
    rbp_names: list[str] | None = None,
    haplotype_snps: dict[int, str] | None = None,
    thermo: ASOThermoResult | None = None,
    device: torch.device = torch.device("cpu"),
    mask_mode: str = "mc16",
    mc_samples: int = 16,
    mc_seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate ONE ASO on a multi-PAS or single-PAS locus across five models and the M0–M3b causal-model ablations:
      - ExactAPARENT2 (official [80:110] and official variant-scoring [77:127] log-odds)
      - ExactPolyaStrength (240-nt)
      - Phase 1 CisEncoderV2 (`f_cis`)
      - Phase 2 `CausalAPAv2Endogenous` (M0 raw mask, M1 duplex-weighted mask, M2 +hc_refold, M3 +explicit_126rbp_evict)
      - Phase 3 `CausalAPAv2Interventional` (M0 raw mask, M1 duplex-weighted mask, M2 +hc_refold, M3 +explicit_126rbp_evict, M3b +masked_h1kb)

    `mask_mode`:
      - `"mc16"` (default, fair on-manifold Scrambler marginalization): replaces occluded ASO spans with
        `mc_samples` discrete uniform random nucleotides (L1=1 one-hot simplex, zero BatchNorm OOD) and mixes
        `(1 - theta) * f(WT) + theta * E_rand[f(occluded)]` for EVERY model identically.
      - `"unif025"`: soft simplex interpolation `(1 - theta) * oh + theta * 0.25`.
      - `"zero"`: legacy zero-vector masking `(1 - theta) * oh` (causes BatchNorm OOD collapse in APARENT2).
    """
    K = len(pas_coords_5to3)
    assert 1 <= K <= 16 and 0 <= target_pas_idx < K
    # Exact genomic relative distance WUI weights
    if K == 1:
        wui_w = np.array([1.0], dtype=np.float32)
    else:
        span = max(abs(pas_coords_5to3[-1] - pas_coords_5to3[0]), 1)
        wui_w = np.array([abs(c - pas_coords_5to3[0]) / span for c in pas_coords_5to3], dtype=np.float32)
    geo = compute_pas_geo_features(pas_coords_5to3)

    # 1. Exact ViennaRNA physics (both theta_seq_only & theta_thermo + hc_add_up refolding!)
    if thermo is None:
        thermo = compute_aso_viennarna_physics(
            tb, chrom, strand, pas_coords_5to3, aso_seq_5to3, aso_s0, aso_e0, haplotype_snps=haplotype_snps
        )

    # 2. Extract WT windows & ASO footprints per PAS
    seqs1024, spans1024, spans205, spans240 = [], [], [], []
    for k, cs1 in enumerate(pas_coords_5to3):
        s1024 = extract_1024_from_twobit(tb, chrom, strand, cs1, haplotype_snps=haplotype_snps)
        sp1024 = map_genomic_span_to_1024(strand, cs1, aso_s0, aso_e0)
        seqs1024.append(s1024)
        spans1024.append(sp1024)

    theta_raw = float(aso_s0 >= 0 and aso_e0 > aso_s0)
    bio_wt_l, anchors70 = compute_pas_bio_batch(seqs1024)
    bio_m0_l, _ = compute_pas_bio_batch(seqs1024, spans1024, theta_raw)
    bio_m1_l, _ = compute_pas_bio_batch(seqs1024, spans1024, thermo.theta_seq_only)
    bio_m2_l, _ = compute_pas_bio_batch(seqs1024, spans1024, thermo.theta_thermo)
    for sp1024, anc70 in zip(spans1024, anchors70):
        # Map ASO footprint into 205-nt CSE-70 window [anc70-70, anc70+135) and 240-nt window [512-120, 512+120)
        if sp1024 is not None:
            a205 = max(0, sp1024[0] - (anc70 - 70))
            b205 = min(205, sp1024[1] - (anc70 - 70))
            spans205.append((a205, b205) if b205 > a205 else None)
            a240 = max(0, sp1024[0] - (512 - 120))
            b240 = min(240, sp1024[1] - (512 - 120))
            spans240.append((a240, b240) if b240 > a240 else None)
        else:
            spans205.append(None)
            spans240.append(None)

    if mask_mode not in ("mc16", "unif025", "zero"):
        raise ValueError(f"Unsupported mask_mode: {mask_mode}")

    def _build_masked_oh(seqs: list[str], spans: list[tuple[int, int] | None], theta: float) -> torch.Tensor:
        arr = seqs_to_onehot_ncl_batch(seqs)  # (K, 4, L)
        if theta > 0.0:
            for k, sp in enumerate(spans):
                if sp is not None:
                    if mask_mode == "unif025":
                        arr[k, :, sp[0]:sp[1]] = (1.0 - theta) * arr[k, :, sp[0]:sp[1]] + (theta * 0.25)
                    else:
                        arr[k, :, sp[0]:sp[1]] *= (1.0 - theta)
        return torch.from_numpy(arr).to(device)

    def _mc_random_batches(wt_np: np.ndarray, spans: list[tuple[int, int] | None], seed_offset: int) -> tuple[list[int], torch.Tensor | None]:
        """Build concatenated (n_aff * mc_samples, 4, L) discrete simplex random-masked batch."""
        aff_ks = [k for k, sp in enumerate(spans) if sp is not None]
        if not aff_ks:
            return [], None
        chunks = []
        for k in aff_ks:
            a, b = spans[k]
            rng = np.random.default_rng(mc_seed + seed_offset + k * 997)
            batch_k = np.repeat(wt_np[k:k + 1], mc_samples, axis=0)
            rand_bases = rng.integers(0, 4, size=(mc_samples, b - a))
            batch_k[:, :, a:b] = 0.0
            pos_idx = np.arange(a, b)
            for mi in range(mc_samples):
                batch_k[mi, rand_bases[mi], pos_idx] = 1.0
            chunks.append(batch_k)
        return aff_ks, torch.from_numpy(np.concatenate(chunks, axis=0)).to(device)

    seqs205 = [s[a - 70:a + 135] for s, a in zip(seqs1024, anchors70)]
    seqs240 = [s[512 - 120:512 + 120] for s in seqs1024]

    oh205_wt_np = seqs_to_onehot_ncl_batch(seqs205)
    oh1024_wt_np = seqs_to_onehot_ncl_batch(seqs1024)
    x205_wt = torch.from_numpy(oh205_wt_np).to(device)
    x1024_wt = torch.from_numpy(oh1024_wt_np).to(device).permute(0, 2, 1).contiguous()

    # 3. Frozen Backbone Forward: CisEncoderV2 & RBPFoundationEncoder1024
    def _run_fcis(x205):
        oc = fcis_model.forward(x205, lib_ids=None)
        fc = oc["f_cis"].float()
        pb = oc["cut_probs_206"].float()[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        fcb = torch.log(pb / (1.0 - pb))
        return fc, fcb

    fc_wt, fcb_wt = _run_fcis(x205_wt)
    emb_wt, rloc_wt, rwid_wt = rbp_model.extract_embedding(x1024_wt)
    h1k_wt = emb_wt[:, :1280].float()
    rloc_wt, rwid_wt = rloc_wt.float(), rwid_wt.float()

    if mask_mode == "mc16":
        aff205, x205_mc = _mc_random_batches(oh205_wt_np, spans205, seed_offset=205)
        fc_occ, fcb_occ = fc_wt.clone(), fcb_wt.clone()
        if x205_mc is not None:
            fc_b, fcb_b = _run_fcis(x205_mc)
            fc_b = fc_b.view(len(aff205), mc_samples).mean(dim=1)
            fcb_b = fcb_b.view(len(aff205), mc_samples).mean(dim=1)
            for j, k in enumerate(aff205):
                fc_occ[k] = fc_b[j]
                fcb_occ[k] = fcb_b[j]
        fc_m0 = (1.0 - theta_raw) * fc_wt + theta_raw * fc_occ
        fcb_m0 = (1.0 - theta_raw) * fcb_wt + theta_raw * fcb_occ
        fc_m1 = (1.0 - thermo.theta_seq_only) * fc_wt + thermo.theta_seq_only * fc_occ
        fcb_m1 = (1.0 - thermo.theta_seq_only) * fcb_wt + thermo.theta_seq_only * fcb_occ
        fc_m2 = (1.0 - thermo.theta_thermo) * fc_wt + thermo.theta_thermo * fc_occ
        fcb_m2 = (1.0 - thermo.theta_thermo) * fcb_wt + thermo.theta_thermo * fcb_occ

        aff1024, x1024_mc = _mc_random_batches(oh1024_wt_np, spans1024, seed_offset=1024)
        h1k_occ, rloc_occ, rwid_occ = h1k_wt.clone(), rloc_wt.clone(), rwid_wt.clone()
        if x1024_mc is not None:
            x1024_mc_nlc = x1024_mc.permute(0, 2, 1).contiguous()
            # Chunk by 32 to bound VRAM cleanly even if multiple PASs overlap
            embs_l, rl_l, rw_l = [], [], []
            for ci in range(0, x1024_mc_nlc.size(0), 32):
                e_, rl_, rw_ = rbp_model.extract_embedding(x1024_mc_nlc[ci:ci + 32])
                embs_l.append(e_[:, :1280].float())
                rl_l.append(rl_.float())
                rw_l.append(rw_.float())
            h_b = torch.cat(embs_l, dim=0).view(len(aff1024), mc_samples, -1).mean(dim=1)
            rl_b = torch.cat(rl_l, dim=0).view(len(aff1024), mc_samples, -1).mean(dim=1)
            rw_b = torch.cat(rw_l, dim=0).view(len(aff1024), mc_samples, -1).mean(dim=1)
            for j, k in enumerate(aff1024):
                h1k_occ[k] = h_b[j]
                rloc_occ[k] = rl_b[j]
                rwid_occ[k] = rw_b[j]
        h1k_m2 = (1.0 - thermo.theta_thermo) * h1k_wt + thermo.theta_thermo * h1k_occ
        rloc_m2_raw = (1.0 - thermo.theta_thermo) * rloc_wt + thermo.theta_thermo * rloc_occ
        rwid_m2_raw = (1.0 - thermo.theta_thermo) * rwid_wt + thermo.theta_thermo * rwid_occ
    else:
        x205_m0 = _build_masked_oh(seqs205, spans205, theta_raw)
        x205_m1 = _build_masked_oh(seqs205, spans205, thermo.theta_seq_only)
        x205_m2 = _build_masked_oh(seqs205, spans205, thermo.theta_thermo)
        x1024_m2 = _build_masked_oh(seqs1024, spans1024, thermo.theta_thermo).permute(0, 2, 1).contiguous()
        fc_m0, fcb_m0 = _run_fcis(x205_m0)
        fc_m1, fcb_m1 = _run_fcis(x205_m1)
        fc_m2, fcb_m2 = _run_fcis(x205_m2)
        emb_m2, rloc_m2_raw, rwid_m2_raw = rbp_model.extract_embedding(x1024_m2)
        h1k_m2 = emb_m2[:, :1280].float()
        rloc_m2_raw, rwid_m2_raw = rloc_m2_raw.float(), rwid_m2_raw.float()

    # Explicit physical steric eviction factor on top of masked 1,024-nt RBP prediction:
    # A rigid 20-30 nt duplex directly inside the PAS binding core [512-60, 512+60] sterically blocks ssRNA RBP access!
    rloc_evict = rloc_m2_raw.clone()
    rwid_evict = rwid_m2_raw.clone()
    for k, sp in enumerate(spans1024):
        if sp is not None and thermo.theta_thermo > 0.0:
            ov_core = max(0, min(sp[1], 512 + 60) - max(sp[0], 512 - 60))
            core_frac = min(1.0, ov_core / 40.0) * thermo.theta_thermo
            # Attenuate residual local binding that survived N-masking inside the sterically occupied core
            rloc_evict[k] = torch.minimum(rloc_m2_raw[k], rloc_wt[k] * (1.0 - 0.50 * core_frac))
            rwid_evict[k] = torch.minimum(rwid_m2_raw[k], rwid_wt[k] * (1.0 - 0.25 * core_frac))

    # Top evicted RBPs at the target PAS (for mechanistic interpretability!)
    evict_drop = (rloc_wt[target_pas_idx] - rloc_evict[target_pas_idx]).cpu().numpy()
    top_evicted = []
    if rbp_names is not None:
        for ri in np.argsort(-evict_drop)[:6]:
            if evict_drop[ri] > 1e-4:
                top_evicted.append((rbp_names[int(ri)], round(float(evict_drop[ri]), 4)))

    # 4. Helper to score CausalAPA-v2 Phase 2 or Phase 3 under all ablation modes
    def _pad16(t: torch.Tensor) -> torch.Tensor:
        pad_k = 16 - K
        if pad_k == 0:
            return t.unsqueeze(0)
        if t.ndim == 1:
            return F.pad(t, (0, pad_k)).unsqueeze(0)
        return F.pad(t, (0, 0, 0, pad_k)).unsqueeze(0)

    vm16 = torch.zeros((1, 16), dtype=torch.bool, device=device)
    vm16[0, :K] = True
    ww16 = _pad16(torch.from_numpy(wui_w).to(device))
    geo16 = _pad16(torch.from_numpy(geo).to(device))
    coords16 = _pad16(torch.tensor(pas_coords_5to3, dtype=torch.int32, device=device))
    ds_refold16 = _pad16(torch.tensor(thermo.delta_s_refold_per_pas, dtype=torch.float32, device=device))

    def _eval_causal_model(m, a_st, gl_st) -> dict[str, dict[str, float]]:
        def _run_one(fc, fcb, bio_l, h1k, rloc, rwid, add_refold: bool):
            bio_t = _pad16(torch.from_numpy(np.stack(bio_l, axis=0)).to(device))
            base = m.compute_locus_base_terms(
                _pad16(fc), _pad16(fcb), geo16, bio_t, _pad16(h1k),
                _pad16(rloc), _pad16(rwid), coords16, vm16,
            )
            if add_refold:
                base = dict(base)
                base["term2_geo"] = base["term2_geo"] + ds_refold16 * vm16.float()
            out = m.compose_state_logits(base, vm16, ww16, a_st, gl_st)
            logits = out["logits"][0, :K].cpu().numpy()
            probs = out["probs"][0, :K].cpu().numpy()
            wui = float(out["wui"][0].item())
            return logits, probs, wui

        l_wt, p_wt, w_wt = _run_one(fc_wt, fcb_wt, bio_wt_l, h1k_wt, rloc_wt, rwid_wt, add_refold=False)
        modes = {
            "M0_raw_seq_mask": _run_one(fc_m0, fcb_m0, bio_m0_l, h1k_wt, rloc_wt, rwid_wt, add_refold=False),
            "M1_duplex_weighted_mask": _run_one(fc_m1, fcb_m1, bio_m1_l, h1k_wt, rloc_wt, rwid_wt, add_refold=False),
            "M2_duplex_plus_hc_refold": _run_one(fc_m2, fcb_m2, bio_m2_l, h1k_wt, rloc_wt, rwid_wt, add_refold=True),
            "M3_full_hc_refold_plus_rbp_evict": _run_one(fc_m2, fcb_m2, bio_m2_l, h1k_wt, rloc_evict, rwid_evict, add_refold=True),
            "M3b_full_plus_masked_h1kb": _run_one(fc_m2, fcb_m2, bio_m2_l, h1k_m2, rloc_evict, rwid_evict, add_refold=True),
        }
        res = {}
        for mname, (l_a, p_a, w_a) in modes.items():
            # Target PAS intrinsic logit drop (positive = stronger blockade!), PAU drop, WUI shift
            res[mname] = {
                "wt_target_pau": round(float(p_wt[target_pas_idx]), 4),
                "aso_target_pau": round(float(p_a[target_pas_idx]), 4),
                "target_pau_drop": round(float(p_wt[target_pas_idx] - p_a[target_pas_idx]), 4),
                "target_logit_drop": round(float(l_wt[target_pas_idx] - l_a[target_pas_idx]), 4),
                "wt_wui": round(w_wt, 4),
                "aso_wui": round(w_a, 4),
                "delta_wui": round(w_a - w_wt, 4),
            }
        return res

    # 5. Pure cis baselines (Phase 1 f_cis, ExactAPARENT2, ExactPolyaStrength) with duplex-only or full thermodynamic occupancy.
    def _score_cis_vector(s_wt_np: np.ndarray, s_aso_np: np.ndarray) -> dict[str, float]:
        # Softmax competition across K PAS sites (for K=1, p_wt=p_aso=1, use sigmoid(s) readthrough drop!)
        if K >= 2:
            ew = np.exp(s_wt_np - s_wt_np.max()); pw = ew / ew.sum()
            ea = np.exp(s_aso_np - s_aso_np.max()); pa = ea / ea.sum()
            w_wt = float((pw * wui_w).sum()); w_a = float((pa * wui_w).sum())
            p_drop = float(pw[target_pas_idx] - pa[target_pas_idx])
        else:
            pw_s = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(s_wt_np[0])))))
            pa_s = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(s_aso_np[0])))))
            pw = np.array([pw_s]); pa = np.array([pa_s])
            w_wt, w_a = pw_s, pa_s
            p_drop = pw_s - pa_s
        return {
            "wt_target_score": round(float(s_wt_np[target_pas_idx]), 4),
            "aso_target_score": round(float(s_aso_np[target_pas_idx]), 4),
            "target_strength_drop": round(float(s_wt_np[target_pas_idx] - s_aso_np[target_pas_idx]), 4),
            "target_pau_drop": round(p_drop, 4),
            "delta_wui": round(w_a - w_wt, 4),
        }

    p1_seq = _score_cis_vector(fc_wt.cpu().numpy(), fc_m1.cpu().numpy())
    p1_thermo = _score_cis_vector(fc_wt.cpu().numpy(), fc_m2.cpu().numpy())

    out_models: dict[str, Any] = {
        "phase1_fcis_seq_mask": p1_seq,
        "phase1_fcis_hc_thermo": p1_thermo,
        "phase2_causal_apa_v2": _eval_causal_model(p2_model, state_a_p2, state_gl_p2),
        "phase3_causal_apa_v2": _eval_causal_model(p3_model, state_a_p3, state_gl_p3),
    }

    if ap2_model is not None:
        def _ap2_lo(l206, s_lo: int, s_hi: int):
            p = F.softmax(l206, dim=-1)[:, s_lo:s_hi].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
            return torch.log(p / (1.0 - p)).cpu().numpy()

        l206_wt = ap2_model.forward_logits_206(x205_wt.unsqueeze(2)).float()
        ap2_80_wt = _ap2_lo(l206_wt, 80, 110)
        ap2_77_wt = _ap2_lo(l206_wt, 77, 127)
        if mask_mode == "mc16":
            ap2_80_occ, ap2_77_occ = ap2_80_wt.copy(), ap2_77_wt.copy()
            if x205_mc is not None:
                l206_mc = ap2_model.forward_logits_206(x205_mc.unsqueeze(2)).float()
                v80 = _ap2_lo(l206_mc, 80, 110).reshape(len(aff205), mc_samples).mean(axis=1)
                v77 = _ap2_lo(l206_mc, 77, 127).reshape(len(aff205), mc_samples).mean(axis=1)
                for j, k in enumerate(aff205):
                    ap2_80_occ[k] = v80[j]
                    ap2_77_occ[k] = v77[j]
            ap2_80_m1 = (1.0 - thermo.theta_seq_only) * ap2_80_wt + thermo.theta_seq_only * ap2_80_occ
            ap2_80_m2 = (1.0 - thermo.theta_thermo) * ap2_80_wt + thermo.theta_thermo * ap2_80_occ
            ap2_77_m1 = (1.0 - thermo.theta_seq_only) * ap2_77_wt + thermo.theta_seq_only * ap2_77_occ
            ap2_77_m2 = (1.0 - thermo.theta_thermo) * ap2_77_wt + thermo.theta_thermo * ap2_77_occ
        else:
            l206_m1 = ap2_model.forward_logits_206(x205_m1.unsqueeze(2)).float()
            l206_m2 = ap2_model.forward_logits_206(x205_m2.unsqueeze(2)).float()
            ap2_80_m1, ap2_80_m2 = _ap2_lo(l206_m1, 80, 110), _ap2_lo(l206_m2, 80, 110)
            ap2_77_m1, ap2_77_m2 = _ap2_lo(l206_m1, 77, 127), _ap2_lo(l206_m2, 77, 127)
        out_models["aparent2_official_seq_mask"] = _score_cis_vector(ap2_80_wt, ap2_80_m1)
        out_models["aparent2_official_hc_thermo"] = _score_cis_vector(ap2_80_wt, ap2_80_m2)
        out_models["aparent2_narrow77_seq_mask"] = _score_cis_vector(ap2_77_wt, ap2_77_m1)
        out_models["aparent2_narrow77_hc_thermo"] = _score_cis_vector(ap2_77_wt, ap2_77_m2)

    if polya_model is not None:
        oh240_wt_np = seqs_to_onehot_ncl_batch(seqs240)
        x240_wt = torch.from_numpy(oh240_wt_np).to(device)
        ps_wt = polya_model(x240_wt).float().cpu().numpy()
        if mask_mode == "mc16":
            aff240, x240_mc = _mc_random_batches(oh240_wt_np, spans240, seed_offset=240)
            ps_occ = ps_wt.copy()
            if x240_mc is not None:
                ps_b = polya_model(x240_mc).float().cpu().numpy().reshape(len(aff240), mc_samples).mean(axis=1)
                for j, k in enumerate(aff240):
                    ps_occ[k] = ps_b[j]
            ps_m1 = (1.0 - thermo.theta_seq_only) * ps_wt + thermo.theta_seq_only * ps_occ
            ps_m2 = (1.0 - thermo.theta_thermo) * ps_wt + thermo.theta_thermo * ps_occ
        else:
            x240_m1 = _build_masked_oh(seqs240, spans240, thermo.theta_seq_only)
            x240_m2 = _build_masked_oh(seqs240, spans240, thermo.theta_thermo)
            ps_m1 = polya_model(x240_m1).float().cpu().numpy()
            ps_m2 = polya_model(x240_m2).float().cpu().numpy()
        out_models["polyastrength_seq_mask"] = _score_cis_vector(ps_wt, ps_m1)
        out_models["polyastrength_hc_thermo"] = _score_cis_vector(ps_wt, ps_m2)

    return {
        "mask_mode": mask_mode,
        "mc_samples": int(mc_samples) if mask_mode == "mc16" else 0,
        "thermo": {
            "dg_duplex_kcal": thermo.dg_duplex_kcal,
            "dg_open_kcal": thermo.dg_open_kcal,
            "dg_self_kcal": thermo.dg_self_kcal,
            "dg_eff_kcal": thermo.dg_eff_kcal,
            "theta_seq_only": thermo.theta_seq_only,
            "theta_thermo": thermo.theta_thermo,
            "target_delta_s_refold": thermo.delta_s_refold_per_pas[target_pas_idx],
            "flank_max_abs_dbpp": thermo.flank_max_abs_dbpp,
            "mean_tgt_unp_wt": thermo.mean_tgt_unp_wt,
        },
        "top_evicted_rbps": top_evicted,
        "models": out_models,
    }
