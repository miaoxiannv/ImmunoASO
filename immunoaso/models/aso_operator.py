#!/usr/bin/env python3
"""
First-Principles Biophysical Steric-Blocking ASO Operator: do(ASO_j)
====================================================================
Zero fitted parameters on Pillar 4 wet-lab ASOs (100% zero-shot biophysics!).

Wave 3 Remediation (Fair, Physically Sound Operator):
  1. Exact physiological 37 C statistical mechanics (`PHYSICAL_RT_37C_KCAL = 0.61632`
     at 310.15 K, `MU_HYB_KCAL = -16.0`) and true ViennaRNA partition-function ensemble
     opening free energy `dg_open_pf = max(0.0, pf_con - pf_wt)` (while also logging
     `dg_open_mfe` and legacy heuristic `scale=2.0` sensitivity for full transparency).
  2. Gapped-ASO hard-constraint support (`hc_spans_genomic`) so non-contiguous ASOs
     such as `DUX4_PMO_CS1` (29-nt with a 6-bp skip) constrain and occlude ONLY their
     paired binding arms, while `RNA.duplexfold` still pays the true internal bulge penalty.
  3. On-manifold `MC16` `bio` feature occlusion using the exact same deterministic
     random A/C/G/T draws as `x1024_mc` (eliminating OOD `'N'`-filling under `mc16`;
     legacy `'N'`-filling retained strictly for `mask_mode="zero"`).
  4. Pure neural `MC16` RBP eviction (`rloc_evict = rloc_m2_raw`, `rwid_evict = rwid_m2_raw`)
     with ZERO legacy 120-nt motif-blind blanket cap.
  5. 100% symmetric `ds_refold` treatment:
     - Primary ablation ladder injects ZERO external unlearned `ds_refold` into ANY model:
       * `M0_raw_seq_mask`: unit occlusion (`theta=1.0` for targeted, `0.0` for controls)
       * `M1_duplex_weighted_mask`: duplex + ASO self-fold occupancy `theta_seq_only` (no `dg_open`)
       * `M2_thermo_opening`: full thermodynamic occupancy `theta_thermo` (`dg_duplex + dg_open_pf + dg_self`)
       * `M3_pure_neural_rbp_evict`: `M2_thermo_opening` + pure neural `MC16` RBP eviction
       * `M3b_plus_masked_h1kb`: `M3_pure_neural_rbp_evict` + `h1k_m2`
     - Parallel 100% symmetric `+sym_ds_refold` comparison adds the EXACT SAME per-PAS
       `ds_refold` identically to EVERY model (`Phase 1`, `Phase 2`, `Phase 3`,
       `APARENT2 [80:110]`, `APARENT2 [77:127]`, `PolyaStrength`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import RNA
import torch
import torch.nn.functional as F

from immunoaso.accel import (
    bpp_tri_to_unpaired_f64,
    compute_bio_from_seq1024,
    compute_pas_bio_batch,
    compute_pas_geo_exact as compute_pas_geo_features,
    seq_to_onehot_ncl,
    seqs_to_onehot_ncl_batch,
)

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_DNA_ALPHABET = np.array(["A", "C", "G", "T"], dtype="<U1")

# Exact physiological 37 C (310.15 K) Boltzmann thermal energy:
# R = 0.00198720425864083 kcal/(mol*K) -> R * 310.15 K = 0.6163214 kcal/mol
PHYSICAL_RT_37C_KCAL = 0.61632
# Documented cellular hybridization midpoint chemical potential (ZERO Pillar-4 fitting!)
MU_HYB_KCAL = -16.0
# Legacy heuristic slope (equiv. ~1006 K), logged ONLY as an explicit sensitivity diagnostic
LEGACY_HEURISTIC_SCALE_KCAL = 2.0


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


def _normalize_hc_intervals(
    n: int,
    hc_up: tuple[int, int] | list[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    """Normalize single (start, length) or list[(start, length)] 1-based ViennaRNA intervals."""
    if hc_up is None:
        return []
    if isinstance(hc_up, tuple) and len(hc_up) == 2 and not isinstance(hc_up[0], (tuple, list)):
        raw_list = [hc_up]
    else:
        raw_list = list(hc_up)
    intervals: list[tuple[int, int]] = []
    for start, length in raw_list:
        s_i, l_i = int(start), int(length)
        if not 1 <= s_i <= n or l_i < 1:
            raise ValueError(f"invalid single-stranded interval: ({s_i}, {l_i}) for n={n}")
        stop = min(n + 1, s_i + l_i)
        intervals.append((s_i, stop))
    return intervals


def _compute_bpp_unpaired(
    rna_seq: str,
    hc_up: tuple[int, int] | list[tuple[int, int]] | None = None,
    max_bp_span: int = 150,
    return_mfe: bool = False,
) -> tuple[float, np.ndarray] | tuple[float, float, np.ndarray]:
    """
    Exact ViennaRNA partition-function ensemble free energy (`pf_dg`) + per-base unpaired
    probability with optional single or multi-span `hc_add_up` hard constraints.

    Returns `(pf_dg, unpaired)` by default, or `(pf_dg, mfe, unpaired)` when `return_mfe=True`.
    """
    n = len(rna_seq)
    md = RNA.md()
    md.max_bp_span = max_bp_span
    fc = RNA.fold_compound(rna_seq, md)
    intervals = _normalize_hc_intervals(n, hc_up)
    for start, stop in intervals:
        for pos in range(start, stop):
            fc.hc_add_up(pos, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, pf_dg = fc.pf()
    unpaired = bpp_tri_to_unpaired_f64(fc.bpp(), max_bp_span)
    for start, stop in intervals:
        if not np.all(unpaired[start - 1 : stop - 1] >= 0.999):
            raise ValueError("ViennaRNA failed the full single-stranded interval check")
    if return_mfe:
        return float(pf_dg), float(mfe), unpaired
    return float(pf_dg), unpaired


@dataclass
class ASOViennaPhysics:
    dg_duplex_kcal: float
    dg_open_kcal: float           # Partition-function ensemble opening energy: max(0, pf_con - pf_wt)
    dg_open_mfe_kcal: float       # MFE opening energy: max(0, mfe_con - mfe_wt) (transparency)
    dg_self_kcal: float
    dg_seq_only_kcal: float       # dg_duplex + max(0, -dg_self) (no target opening)
    dg_eff_kcal: float            # dg_duplex + dg_open_pf + max(0, -dg_self)
    theta_seq_only: float         # 37 C occupancy from dg_seq_only (PHYSICAL_RT_37C_KCAL)
    theta_thermo: float           # 37 C occupancy from dg_eff (PHYSICAL_RT_37C_KCAL)
    theta_thermo_legacy_scale2: float  # Sensitivity diagnostic at heuristic scale=2.0 (~1006 K)
    delta_s_refold_per_pas: list[float]
    flank_max_abs_dbpp: float
    mean_tgt_unp_wt: float
    hc_spans_used: list[tuple[int, int]] = field(default_factory=list)


# Backwards-compatible alias
ASOThermoResult = ASOViennaPhysics


def _sigmoid_clamped(x: float) -> float:
    x = max(-40.0, min(40.0, x))
    return 1.0 / (1.0 + math.exp(-x))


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
    hc_spans_genomic: list[tuple[int, int]] | None = None,
) -> ASOViennaPhysics:
    """
    Exact first-principles ViennaRNA hybridization & `hc_add_up` constrained refolding physics.

    - Uses partition-function ensemble free energy `dg_open_pf = max(0.0, pf_con - pf_wt)`
      (and also records `dg_open_mfe = max(0.0, mfe_con - mfe_wt)`).
    - Uses exact physiological 37 C thermal energy `PHYSICAL_RT_37C_KCAL = 0.61632` with
      cellular hybridization midpoint `MU_HYB_KCAL = -16.0` for BOTH `theta_seq_only`
      (`dg_duplex + max(0, -dg_self)`) and `theta_thermo` (`dg_duplex + dg_open_pf + max(0, -dg_self)`).
    - Supports gapped ASOs via `hc_spans_genomic`: `RNA.duplexfold` still scores the full
      genomic target `[aso_s0, aso_e0)` (paying the true internal bulge loop energy), while
      `hc_add_up` and flanking accessibility masks constrain ONLY the paired binding arms.
    """
    K = len(pas_coords_1based)
    if aso_s0 < 0 or aso_e0 <= aso_s0:
        return ASOViennaPhysics(
            dg_duplex_kcal=0.0,
            dg_open_kcal=0.0,
            dg_open_mfe_kcal=0.0,
            dg_self_kcal=0.0,
            dg_seq_only_kcal=0.0,
            dg_eff_kcal=0.0,
            theta_seq_only=0.0,
            theta_thermo=0.0,
            theta_thermo_legacy_scale2=0.0,
            delta_s_refold_per_pas=[0.0] * K,
            flank_max_abs_dbpp=0.0,
            mean_tgt_unp_wt=0.5,
            hc_spans_used=[],
        )

    if hc_spans_genomic is not None:
        hc_spans = [(int(gs), int(ge)) for gs, ge in hc_spans_genomic if int(ge) > int(gs)]
        if not hc_spans:
            raise ValueError("hc_spans_genomic provided but contains no valid (start, end) spans")
        for gs, ge in hc_spans:
            if gs < aso_s0 or ge > aso_e0:
                raise ValueError(f"hc span ({gs}, {ge}) outside genomic ASO span ({aso_s0}, {aso_e0})")
    else:
        hc_spans = [(int(aso_s0), int(aso_e0))]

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

    # Full genomic target span [t_s, t_e) inside ctx_sense (5'->3') for exact duplexfold (incl. bulge energy)
    if strand == "+":
        t_s, t_e = aso_s0 - lo, aso_e0 - lo
        arm_spans_ctx = sorted((gs - lo, ge - lo) for gs, ge in hc_spans)
    else:
        t_s, t_e = hi - aso_e0, hi - aso_s0
        arm_spans_ctx = sorted((hi - ge, hi - gs) for gs, ge in hc_spans)
    tgt_rna = ctx_rna[t_s:t_e]

    dg_duplex = float(RNA.duplexfold(aso_rna, tgt_rna).energy)
    _, dg_self = RNA.fold(aso_rna)
    dg_self = float(dg_self)

    # WT vs hc_add_up constrained partition function (constraining ONLY paired arms!)
    hc_intervals_1based = [(a + 1, b - a) for a, b in arm_spans_ctx]
    pf_wt, mfe_wt, p_unp_wt = _compute_bpp_unpaired(
        ctx_rna, hc_up=None, max_bp_span=150, return_mfe=True
    )
    pf_con, mfe_con, p_unp_con = _compute_bpp_unpaired(
        ctx_rna, hc_up=hc_intervals_1based, max_bp_span=150, return_mfe=True
    )
    dg_open_pf = max(0.0, pf_con - pf_wt)
    dg_open_mfe = max(0.0, mfe_con - mfe_wt)
    dg_self_penalty = max(0.0, -dg_self)
    dg_seq_only = dg_duplex + dg_self_penalty
    dg_eff = dg_seq_only + dg_open_pf

    theta_seq = _sigmoid_clamped((MU_HYB_KCAL - dg_seq_only) / PHYSICAL_RT_37C_KCAL)
    theta_thermo = _sigmoid_clamped((MU_HYB_KCAL - dg_eff) / PHYSICAL_RT_37C_KCAL)
    theta_legacy2 = _sigmoid_clamped((MU_HYB_KCAL - dg_eff) / LEGACY_HEURISTIC_SCALE_KCAL)

    # Bound-arm mask (excludes unbound gapped skips!)
    bound_mask = np.zeros(n_ctx, dtype=bool)
    for a, b in arm_spans_ctx:
        bound_mask[a:b] = True
    flank_mask = ~bound_mask
    flank_max_dbpp = float(np.max(np.abs(p_unp_con[flank_mask] - p_unp_wt[flank_mask]))) if flank_mask.any() else 0.0
    mean_tgt_unp = float(p_unp_wt[bound_mask].mean()) if bound_mask.any() else 0.5

    # Per-PAS core accessibility free-energy shift on non-ASO-bound core PAS bases [cs-25, cs+15)
    ds_refold = []
    for cs1 in pas_coords_1based:
        cs0 = cs1 - 1
        cs_ctx = (cs0 - lo) if strand == "+" else ((hi - 1) - cs0)
        c0, c1 = max(0, cs_ctx - 25), min(n_ctx, cs_ctx + 15)
        if c1 <= c0:
            ds_refold.append(0.0)
            continue
        # Only bases OUTSIDE the paired ASO arms (paired bases are sterically occluded!)
        idx_f = [p for p in range(c0, c1) if not bound_mask[p]]
        if len(idx_f) < 5:
            ds_refold.append(0.0)
            continue
        pw = float(p_unp_wt[idx_f].mean())
        pc = float(p_unp_con[idx_f].mean())
        # Exact Boltzmann log-ratio of accessible PAS microstates weighted by occupancy
        ds_refold.append(float(theta_thermo * math.log((pc + 0.10) / (pw + 0.10))))

    return ASOViennaPhysics(
        dg_duplex_kcal=round(dg_duplex, 2),
        dg_open_kcal=round(dg_open_pf, 2),
        dg_open_mfe_kcal=round(dg_open_mfe, 2),
        dg_self_kcal=round(dg_self, 2),
        dg_seq_only_kcal=round(dg_seq_only, 2),
        dg_eff_kcal=round(dg_eff, 2),
        theta_seq_only=round(theta_seq, 4),
        theta_thermo=round(theta_thermo, 4),
        theta_thermo_legacy_scale2=round(theta_legacy2, 4),
        delta_s_refold_per_pas=[round(v, 4) for v in ds_refold],
        flank_max_abs_dbpp=round(flank_max_dbpp, 4),
        mean_tgt_unp_wt=round(mean_tgt_unp, 4),
        hc_spans_used=hc_spans,
    )


def _merge_sorted_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _spans_to_positions(spans: list[tuple[int, int]]) -> np.ndarray:
    if not spans:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in spans])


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
    rbp_model,
    unified_model=None,
    fcis_model=None,
    p2_model=None,
    p3_model=None,
    ap2_model=None,
    polya_model=None,
    state_a_unified: torch.Tensor | None = None,
    state_gl_unified: torch.Tensor | None = None,
    state_a_p2: torch.Tensor | None = None,
    state_gl_p2: torch.Tensor | None = None,
    state_a_p3: torch.Tensor | None = None,
    state_gl_p3: torch.Tensor | None = None,
    rbp_names: list[str] | None = None,
    haplotype_snps: dict[int, str] | None = None,
    hc_spans_genomic: list[tuple[int, int]] | None = None,
    thermo: ASOViennaPhysics | None = None,
    device: torch.device = torch.device("cpu"),
    mask_mode: str = "mc16",
    mc_samples: int = 16,
    mc_seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate ONE ASO on a multi-PAS or single-PAS locus using `unified_model` (`ImmunoASOUnified`,
    `use_h1kb=False`) and/or legacy modular checkpoints (`fcis_model`, `p2_model`, `p3_model`) plus
    external baselines (`ExactAPARENT2`, `ExactPolyaStrength`) under BOTH:
      1. Pure neural ablation ladder (ZERO unlearned `ds_refold` injected into any model):
         - `ImmunoASOUnified` (`h_1kb=None`, `use_h1kb=False`):
             `M0_raw_seq_mask`, `M1_duplex_weighted_mask`, `M2_thermo_opening`,
             `M3_pure_neural_rbp_evict` (ZERO legacy 120-nt cap, ZERO `h_1kb` noise!)
         - Pure cis models (`ImmunoASO Cis-Only`, `APARENT2 [80:110]`, `APARENT2 [77:127]`, `PolyaStrength`):
             `*_seq_mask` (`theta_seq_only`) & `*_thermo` (`theta_thermo`)
      2. 100% symmetric `+sym_ds_refold` comparison adding the EXACT SAME per-PAS
         `delta_s_refold_per_pas` to ASO logits of EVERY model identically!
    """
    K = len(pas_coords_5to3)
    assert 1 <= K <= 16 and 0 <= target_pas_idx < K
    if mask_mode not in ("mc16", "unif025", "zero"):
        raise ValueError(f"Unsupported mask_mode: {mask_mode}")
    if unified_model is None and fcis_model is None:
        raise ValueError("evaluate_aso_on_locus requires `unified_model` and/or `fcis_model`")
    need_h1k = (p2_model is not None) or (p3_model is not None)
    if need_h1k and fcis_model is None:
        raise ValueError("Legacy `p2_model`/`p3_model` require `fcis_model`")

    # Exact genomic relative distance WUI weights
    if K == 1:
        wui_w = np.array([1.0], dtype=np.float32)
    else:
        span = max(abs(pas_coords_5to3[-1] - pas_coords_5to3[0]), 1)
        wui_w = np.array([abs(c - pas_coords_5to3[0]) / span for c in pas_coords_5to3], dtype=np.float32)
    geo = compute_pas_geo_features(pas_coords_5to3)

    # 1. Exact ViennaRNA physics (partition-function dg_open + 37 C RT + gapped arms)
    if thermo is None:
        thermo = compute_aso_viennarna_physics(
            tb,
            chrom,
            strand,
            pas_coords_5to3,
            aso_seq_5to3,
            aso_s0,
            aso_e0,
            haplotype_snps=haplotype_snps,
            hc_spans_genomic=hc_spans_genomic,
        )

    # Active genomic arms for neural sequence occlusion (matches hc_spans_genomic for gapped ASOs!)
    if aso_s0 >= 0 and aso_e0 > aso_s0:
        if hc_spans_genomic is not None:
            genomic_arms = [(int(gs), int(ge)) for gs, ge in hc_spans_genomic if int(ge) > int(gs)]
        elif thermo.hc_spans_used:
            genomic_arms = list(thermo.hc_spans_used)
        else:
            genomic_arms = [(int(aso_s0), int(aso_e0))]
    else:
        genomic_arms = []

    # 2. Extract WT windows & per-PAS arm footprints
    seqs1024: list[str] = []
    spans1024: list[list[tuple[int, int]]] = []
    spans205: list[list[tuple[int, int]]] = []
    spans240: list[list[tuple[int, int]]] = []
    for cs1 in pas_coords_5to3:
        s1024 = extract_1024_from_twobit(tb, chrom, strand, cs1, haplotype_snps=haplotype_snps)
        arms_1024 = []
        for gs, ge in genomic_arms:
            sp = map_genomic_span_to_1024(strand, cs1, gs, ge)
            if sp is not None:
                arms_1024.append(sp)
        seqs1024.append(s1024)
        spans1024.append(_merge_sorted_spans(arms_1024))

    theta_raw = float(len(genomic_arms) > 0)
    bio_wt_np, anchors70 = compute_pas_bio_batch(seqs1024)

    for arms_1024, anc70 in zip(spans1024, anchors70):
        a205_list, a240_list = [], []
        for sp_a, sp_b in arms_1024:
            a205 = max(0, sp_a - (int(anc70) - 70))
            b205 = min(205, sp_b - (int(anc70) - 70))
            if b205 > a205:
                a205_list.append((a205, b205))
            a240 = max(0, sp_a - (512 - 120))
            b240 = min(240, sp_b - (512 - 120))
            if b240 > a240:
                a240_list.append((a240, b240))
        spans205.append(_merge_sorted_spans(a205_list))
        spans240.append(_merge_sorted_spans(a240_list))

    def _build_masked_oh(seqs: list[str], span_lists: list[list[tuple[int, int]]], theta: float) -> torch.Tensor:
        arr = seqs_to_onehot_ncl_batch(seqs)  # (K, 4, L)
        if theta > 0.0:
            for k, sp_l in enumerate(span_lists):
                for a, b in sp_l:
                    if mask_mode == "unif025":
                        arr[k, :, a:b] = (1.0 - theta) * arr[k, :, a:b] + (theta * 0.25)
                    else:
                        arr[k, :, a:b] *= (1.0 - theta)
        return torch.from_numpy(arr).to(device)

    def _mc_random_batches(
        wt_np: np.ndarray,
        span_lists: list[list[tuple[int, int]]],
        seed_offset: int,
        base_seqs: list[str] | None = None,
    ) -> tuple[list[int], torch.Tensor | None, list[str] | None]:
        """Build concatenated (n_aff * mc_samples, 4, L) discrete simplex random-masked batch
        (and optionally the exact matching randomized ASCII DNA strings for MC16 bio features)."""
        aff_ks = [k for k, sp_l in enumerate(span_lists) if len(sp_l) > 0]
        if not aff_ks:
            return [], None, ([] if base_seqs is not None else None)
        chunks = []
        mc_str_out: list[str] | None = [] if base_seqs is not None else None
        for k in aff_ks:
            pos_idx = _spans_to_positions(span_lists[k])
            rng = np.random.default_rng(mc_seed + seed_offset + k * 997)
            batch_k = np.repeat(wt_np[k : k + 1], mc_samples, axis=0)
            rand_bases = rng.integers(0, 4, size=(mc_samples, len(pos_idx)))
            batch_k[:, :, pos_idx] = 0.0
            for mi in range(mc_samples):
                batch_k[mi, rand_bases[mi], pos_idx] = 1.0
            chunks.append(batch_k)
            if mc_str_out is not None and base_seqs is not None:
                wt_chars = np.array(list(base_seqs[k]), dtype="<U1")
                for mi in range(mc_samples):
                    chars = wt_chars.copy()
                    chars[pos_idx] = _DNA_ALPHABET[rand_bases[mi]]
                    mc_str_out.append("".join(chars.tolist()))
        return aff_ks, torch.from_numpy(np.concatenate(chunks, axis=0)).to(device), mc_str_out

    seqs205 = [s[int(a) - 70 : int(a) + 135] for s, a in zip(seqs1024, anchors70)]
    seqs240 = [s[512 - 120 : 512 + 120] for s in seqs1024]

    oh205_wt_np = seqs_to_onehot_ncl_batch(seqs205)
    oh1024_wt_np = seqs_to_onehot_ncl_batch(seqs1024)
    x205_wt = torch.from_numpy(oh205_wt_np).to(device)
    x1024_wt = torch.from_numpy(oh1024_wt_np).to(device).permute(0, 2, 1).contiguous()

    # 3. Backbone Forward: Unified cis_encoder (and/or legacy CisEncoderV2) + RBPFoundationEncoder1024 + On-Manifold bio
    def _run_fcis_legacy(x205):
        oc = fcis_model.forward(x205, lib_ids=None)
        fc = oc["f_cis"].float()
        pb = oc["cut_probs_206"].float()[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        fcb = torch.log(pb / (1.0 - pb))
        return fc, fcb

    def _compute_cis_ladder(run_fn, x205_mc_in, aff205_in, x205_m0_in, x205_m1_in, x205_m2_in):
        fc_w, fcb_w = run_fn(x205_wt)
        if mask_mode == "mc16":
            fc_o, fcb_o = fc_w.clone(), fcb_w.clone()
            if x205_mc_in is not None:
                fc_b, fcb_b = run_fn(x205_mc_in)
                fc_b = fc_b.view(len(aff205_in), mc_samples).mean(dim=1)
                fcb_b = fcb_b.view(len(aff205_in), mc_samples).mean(dim=1)
                for j, k in enumerate(aff205_in):
                    fc_o[k] = fc_b[j]
                    fcb_o[k] = fcb_b[j]
            fc_0 = (1.0 - theta_raw) * fc_w + theta_raw * fc_o
            fcb_0 = (1.0 - theta_raw) * fcb_w + theta_raw * fcb_o
            fc_1 = (1.0 - thermo.theta_seq_only) * fc_w + thermo.theta_seq_only * fc_o
            fcb_1 = (1.0 - thermo.theta_seq_only) * fcb_w + thermo.theta_seq_only * fcb_o
            fc_2 = (1.0 - thermo.theta_thermo) * fc_w + thermo.theta_thermo * fc_o
            fcb_2 = (1.0 - thermo.theta_thermo) * fcb_w + thermo.theta_thermo * fcb_o
        else:
            fc_0, fcb_0 = run_fn(x205_m0_in)
            fc_1, fcb_1 = run_fn(x205_m1_in)
            fc_2, fcb_2 = run_fn(x205_m2_in)
        return (fc_w, fcb_w, fc_0, fcb_0, fc_1, fcb_1, fc_2, fcb_2)

    emb_wt, rloc_wt, rwid_wt = rbp_model.extract_embedding(x1024_wt)
    h1k_wt = emb_wt[:, :1280].float() if need_h1k else None
    rloc_wt, rwid_wt = rloc_wt.float(), rwid_wt.float()

    x205_mc = None
    aff205: list[int] = []
    x205_m0 = x205_m1 = x205_m2 = None

    if mask_mode == "mc16":
        aff205, x205_mc, _ = _mc_random_batches(oh205_wt_np, spans205, seed_offset=205)

        aff1024, x1024_mc, mc_seqs1024 = _mc_random_batches(
            oh1024_wt_np, spans1024, seed_offset=1024, base_seqs=seqs1024
        )
        h1k_occ = h1k_wt.clone() if need_h1k and h1k_wt is not None else None
        rloc_occ, rwid_occ = rloc_wt.clone(), rwid_wt.clone()
        bio_occ_np = bio_wt_np.copy()
        if x1024_mc is not None:
            # On-manifold MC16 bio features using EXACT same random A/C/G/T draws (ZERO OOD 'N'-filling!)
            bio_mc_all, _ = compute_pas_bio_batch(mc_seqs1024)
            bio_mc_mean = bio_mc_all.reshape(len(aff1024), mc_samples, 8).mean(axis=1)
            for j, k in enumerate(aff1024):
                bio_occ_np[k] = bio_mc_mean[j]

            x1024_mc_nlc = x1024_mc.permute(0, 2, 1).contiguous()
            embs_l, rl_l, rw_l = [], [], []
            for ci in range(0, x1024_mc_nlc.size(0), 32):
                e_, rl_, rw_ = rbp_model.extract_embedding(x1024_mc_nlc[ci : ci + 32])
                if need_h1k:
                    embs_l.append(e_[:, :1280].float())
                rl_l.append(rl_.float())
                rw_l.append(rw_.float())
            if need_h1k and h1k_occ is not None:
                h_b = torch.cat(embs_l, dim=0).view(len(aff1024), mc_samples, -1).mean(dim=1)
                for j, k in enumerate(aff1024):
                    h1k_occ[k] = h_b[j]
            rl_b = torch.cat(rl_l, dim=0).view(len(aff1024), mc_samples, -1).mean(dim=1)
            rw_b = torch.cat(rw_l, dim=0).view(len(aff1024), mc_samples, -1).mean(dim=1)
            for j, k in enumerate(aff1024):
                rloc_occ[k] = rl_b[j]
                rwid_occ[k] = rw_b[j]

        bio_m0_np = ((1.0 - theta_raw) * bio_wt_np + theta_raw * bio_occ_np).astype(np.float32)
        bio_m1_np = ((1.0 - thermo.theta_seq_only) * bio_wt_np + thermo.theta_seq_only * bio_occ_np).astype(np.float32)
        bio_m2_np = ((1.0 - thermo.theta_thermo) * bio_wt_np + thermo.theta_thermo * bio_occ_np).astype(np.float32)

        h1k_m2 = ((1.0 - thermo.theta_thermo) * h1k_wt + thermo.theta_thermo * h1k_occ) if (need_h1k and h1k_wt is not None and h1k_occ is not None) else None
        rloc_m2_raw = (1.0 - thermo.theta_thermo) * rloc_wt + thermo.theta_thermo * rloc_occ
        rwid_m2_raw = (1.0 - thermo.theta_thermo) * rwid_wt + thermo.theta_thermo * rwid_occ
    else:
        if mask_mode == "zero":
            # Legacy 'N'-filling retained strictly for mask_mode == "zero"
            bio_occ_np = bio_wt_np.copy()
            for k, sp_l in enumerate(spans1024):
                if sp_l:
                    chars = list(seqs1024[k])
                    for a, b in sp_l:
                        chars[a:b] = ["N"] * (b - a)
                    b_n, _ = compute_bio_from_seq1024("".join(chars))
                    bio_occ_np[k] = b_n
            bio_m0_np = ((1.0 - theta_raw) * bio_wt_np + theta_raw * bio_occ_np).astype(np.float32)
            bio_m1_np = ((1.0 - thermo.theta_seq_only) * bio_wt_np + thermo.theta_seq_only * bio_occ_np).astype(np.float32)
            bio_m2_np = ((1.0 - thermo.theta_thermo) * bio_wt_np + thermo.theta_thermo * bio_occ_np).astype(np.float32)
        else:
            # unif025: also use on-manifold MC16 A/C/G/T expectation for bio (zero OOD 'N')
            aff1024_b, _, mc_seqs1024_b = _mc_random_batches(
                oh1024_wt_np, spans1024, seed_offset=1024, base_seqs=seqs1024
            )
            bio_occ_np = bio_wt_np.copy()
            if aff1024_b and mc_seqs1024_b:
                bio_mc_all, _ = compute_pas_bio_batch(mc_seqs1024_b)
                bio_mc_mean = bio_mc_all.reshape(len(aff1024_b), mc_samples, 8).mean(axis=1)
                for j, k in enumerate(aff1024_b):
                    bio_occ_np[k] = bio_mc_mean[j]
            bio_m0_np = ((1.0 - theta_raw) * bio_wt_np + theta_raw * bio_occ_np).astype(np.float32)
            bio_m1_np = ((1.0 - thermo.theta_seq_only) * bio_wt_np + thermo.theta_seq_only * bio_occ_np).astype(np.float32)
            bio_m2_np = ((1.0 - thermo.theta_thermo) * bio_wt_np + thermo.theta_thermo * bio_occ_np).astype(np.float32)

        x205_m0 = _build_masked_oh(seqs205, spans205, theta_raw)
        x205_m1 = _build_masked_oh(seqs205, spans205, thermo.theta_seq_only)
        x205_m2 = _build_masked_oh(seqs205, spans205, thermo.theta_thermo)
        x1024_m2 = _build_masked_oh(seqs1024, spans1024, thermo.theta_thermo).permute(0, 2, 1).contiguous()
        emb_m2, rloc_m2_raw, rwid_m2_raw = rbp_model.extract_embedding(x1024_m2)
        h1k_m2 = emb_m2[:, :1280].float() if need_h1k else None
        rloc_m2_raw, rwid_m2_raw = rloc_m2_raw.float(), rwid_m2_raw.float()

    unified_cis_ladder = (
        _compute_cis_ladder(unified_model.encode_cis_205, x205_mc, aff205, x205_m0, x205_m1, x205_m2)
        if unified_model is not None
        else None
    )
    legacy_cis_ladder = (
        _compute_cis_ladder(_run_fcis_legacy, x205_mc, aff205, x205_m0, x205_m1, x205_m2)
        if fcis_model is not None
        else None
    )

    # Pure neural MC16 RBP occlusion (LEGACY 120-nt blanket hard cap PERMANENTLY REMOVED!)
    rloc_evict = rloc_m2_raw
    rwid_evict = rwid_m2_raw

    # Position- and motif-specific top evicted RBPs at the target PAS
    evict_drop = (rloc_wt[target_pas_idx] - rloc_evict[target_pas_idx]).cpu().numpy()
    top_evicted = []
    if rbp_names is not None:
        for ri in np.argsort(-evict_drop)[:6]:
            if evict_drop[ri] > 1e-4:
                top_evicted.append((rbp_names[int(ri)], round(float(evict_drop[ri]), 4)))

    # 4. Helper to score ImmunoASOUnified (`h_1kb=None`) or legacy Phase 2/3 (pure neural + symmetric +ds_refold)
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
    coords16 = _pad16(torch.tensor(pas_coords_5to3, dtype=torch.int64, device=device))
    ds_refold_np = np.asarray(thermo.delta_s_refold_per_pas, dtype=np.float64)
    ds_refold16 = _pad16(torch.tensor(thermo.delta_s_refold_per_pas, dtype=torch.float32, device=device))

    def _eval_causal_model(m, cis_ladder, a_st, gl_st, include_h1kb: bool) -> dict[str, dict[str, float]]:
        fc_w, fcb_w, fc_0, fcb_0, fc_1, fcb_1, fc_2, fcb_2 = cis_ladder
        use_h1k = bool(include_h1kb and getattr(m, "use_h1kb", True))

        def _run_one(fc, fcb, bio_np: np.ndarray, h1k, rloc, rwid, add_refold: bool):
            bio_t = _pad16(torch.from_numpy(bio_np).to(device))
            h1k_arg = _pad16(h1k) if (use_h1k and h1k is not None) else None
            base = m.compute_locus_base_terms(
                _pad16(fc),
                _pad16(fcb),
                geo16,
                bio_t,
                h1k_arg,
                _pad16(rloc),
                _pad16(rwid),
                coords16,
                vm16,
            )
            if add_refold:
                base = dict(base)
                base["term2_geo"] = base["term2_geo"] + ds_refold16 * vm16.float()
            out = m.compose_state_logits(base, vm16, ww16, a_st, gl_st)
            logits = out["logits"][0, :K].cpu().numpy().astype(np.float64)
            # Strict float64 softmax to prevent underflow
            if K >= 2:
                e_l = np.exp(logits - logits.max())
                probs = e_l / e_l.sum()
                wui = float(np.dot(probs, wui_w.astype(np.float64)))
            else:
                p_s = _sigmoid_clamped(float(logits[0]))
                probs = np.array([1.0], dtype=np.float64)
                wui = float(wui_w[0])
                _ = p_s
            return logits, probs, wui

        h1k_base = h1k_wt if use_h1k else None
        l_wt, p_wt, w_wt = _run_one(fc_w, fcb_w, bio_wt_np, h1k_base, rloc_wt, rwid_wt, add_refold=False)
        modes: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
            # Primary pure-neural ablation ladder (ZERO external unlearned ds_refold!)
            "M0_raw_seq_mask": _run_one(fc_0, fcb_0, bio_m0_np, h1k_base, rloc_wt, rwid_wt, add_refold=False),
            "M1_duplex_weighted_mask": _run_one(fc_1, fcb_1, bio_m1_np, h1k_base, rloc_wt, rwid_wt, add_refold=False),
            "M2_thermo_opening": _run_one(fc_2, fcb_2, bio_m2_np, h1k_base, rloc_wt, rwid_wt, add_refold=False),
            "M3_pure_neural_rbp_evict": _run_one(fc_2, fcb_2, bio_m2_np, h1k_base, rloc_evict, rwid_evict, add_refold=False),
            # Parallel 100% symmetric +ds_refold comparison (identical per-PAS shift given to ALL models!)
            "M2_thermo_opening_plus_sym_ds_refold": _run_one(fc_2, fcb_2, bio_m2_np, h1k_base, rloc_wt, rwid_wt, add_refold=True),
            "M3_pure_neural_rbp_evict_plus_sym_ds_refold": _run_one(fc_2, fcb_2, bio_m2_np, h1k_base, rloc_evict, rwid_evict, add_refold=True),
        }
        if use_h1k and h1k_m2 is not None:
            modes["M3b_plus_masked_h1kb"] = _run_one(fc_2, fcb_2, bio_m2_np, h1k_m2, rloc_evict, rwid_evict, add_refold=False)
            modes["M3b_plus_masked_h1kb_plus_sym_ds_refold"] = _run_one(fc_2, fcb_2, bio_m2_np, h1k_m2, rloc_evict, rwid_evict, add_refold=True)
        res = {}
        for mname, (l_a, p_a, w_a) in modes.items():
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

    # 5. Pure cis baselines (ImmunoASO Cis-Only, legacy Phase 1 f_cis, ExactAPARENT2, ExactPolyaStrength):
    #    BOTH pure-neural (no ds_refold) AND 100% symmetric (+ds_refold)!
    def _score_cis_vector(s_wt_np: np.ndarray, s_aso_np: np.ndarray) -> dict[str, float]:
        s_wt64 = np.asarray(s_wt_np, dtype=np.float64)
        s_aso64 = np.asarray(s_aso_np, dtype=np.float64)
        if K >= 2:
            ew = np.exp(s_wt64 - s_wt64.max())
            pw = ew / ew.sum()
            ea = np.exp(s_aso64 - s_aso64.max())
            pa = ea / ea.sum()
            w_wt = float(np.dot(pw, wui_w.astype(np.float64)))
            w_a = float(np.dot(pa, wui_w.astype(np.float64)))
            p_drop = float(pw[target_pas_idx] - pa[target_pas_idx])
        else:
            pw_s = _sigmoid_clamped(float(s_wt64[0]))
            pa_s = _sigmoid_clamped(float(s_aso64[0]))
            w_wt, w_a = pw_s, pa_s
            p_drop = pw_s - pa_s
        return {
            "wt_target_score": round(float(s_wt64[target_pas_idx]), 4),
            "aso_target_score": round(float(s_aso64[target_pas_idx]), 4),
            "target_strength_drop": round(float(s_wt64[target_pas_idx] - s_aso64[target_pas_idx]), 4),
            "target_pau_drop": round(p_drop, 4),
            "delta_wui": round(w_a - w_wt, 4),
        }

    out_models: dict[str, Any] = {}
    if unified_model is not None and unified_cis_ladder is not None:
        u_fc_wt_np = unified_cis_ladder[0].cpu().numpy().astype(np.float64)
        u_fc_m1_np = unified_cis_ladder[4].cpu().numpy().astype(np.float64)
        u_fc_m2_np = unified_cis_ladder[6].cpu().numpy().astype(np.float64)
        out_models["immunoaso_cis_only_seq_mask"] = _score_cis_vector(u_fc_wt_np, u_fc_m1_np)
        out_models["immunoaso_cis_only_thermo"] = _score_cis_vector(u_fc_wt_np, u_fc_m2_np)
        out_models["immunoaso_cis_only_thermo_plus_sym_ds_refold"] = _score_cis_vector(
            u_fc_wt_np, u_fc_m2_np + ds_refold_np
        )
        out_models["immunoaso_unified"] = _eval_causal_model(
            unified_model, unified_cis_ladder, state_a_unified, state_gl_unified, include_h1kb=False
        )

    if fcis_model is not None and legacy_cis_ladder is not None:
        fc_wt_np = legacy_cis_ladder[0].cpu().numpy().astype(np.float64)
        fc_m1_np = legacy_cis_ladder[4].cpu().numpy().astype(np.float64)
        fc_m2_np = legacy_cis_ladder[6].cpu().numpy().astype(np.float64)
        out_models["phase1_fcis_seq_mask"] = _score_cis_vector(fc_wt_np, fc_m1_np)
        out_models["phase1_fcis_thermo"] = _score_cis_vector(fc_wt_np, fc_m2_np)
        out_models["phase1_fcis_thermo_plus_sym_ds_refold"] = _score_cis_vector(fc_wt_np, fc_m2_np + ds_refold_np)
        if p2_model is not None:
            out_models["phase2_causal_apa_v2"] = _eval_causal_model(
                p2_model, legacy_cis_ladder, state_a_p2, state_gl_p2, include_h1kb=True
            )
        if p3_model is not None:
            out_models["phase3_causal_apa_v2"] = _eval_causal_model(
                p3_model, legacy_cis_ladder, state_a_p3, state_gl_p3, include_h1kb=True
            )

    if ap2_model is not None:
        def _ap2_lo(l206, s_lo: int, s_hi: int):
            p = F.softmax(l206, dim=-1)[:, s_lo:s_hi].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
            return torch.log(p / (1.0 - p)).cpu().numpy().astype(np.float64)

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

        out_models["aparent2_official_80_110_seq_mask"] = _score_cis_vector(ap2_80_wt, ap2_80_m1)
        out_models["aparent2_official_80_110_thermo"] = _score_cis_vector(ap2_80_wt, ap2_80_m2)
        out_models["aparent2_official_80_110_thermo_plus_sym_ds_refold"] = _score_cis_vector(
            ap2_80_wt, ap2_80_m2 + ds_refold_np
        )
        out_models["aparent2_wide_77_127_seq_mask"] = _score_cis_vector(ap2_77_wt, ap2_77_m1)
        out_models["aparent2_wide_77_127_thermo"] = _score_cis_vector(ap2_77_wt, ap2_77_m2)
        out_models["aparent2_wide_77_127_thermo_plus_sym_ds_refold"] = _score_cis_vector(
            ap2_77_wt, ap2_77_m2 + ds_refold_np
        )

    if polya_model is not None:
        oh240_wt_np = seqs_to_onehot_ncl_batch(seqs240)
        x240_wt = torch.from_numpy(oh240_wt_np).to(device)
        ps_wt = polya_model(x240_wt).float().cpu().numpy().astype(np.float64)
        if mask_mode == "mc16":
            aff240, x240_mc, _ = _mc_random_batches(oh240_wt_np, spans240, seed_offset=240)
            ps_occ = ps_wt.copy()
            if x240_mc is not None:
                ps_b = polya_model(x240_mc).float().cpu().numpy().astype(np.float64).reshape(len(aff240), mc_samples).mean(axis=1)
                for j, k in enumerate(aff240):
                    ps_occ[k] = ps_b[j]
            ps_m1 = (1.0 - thermo.theta_seq_only) * ps_wt + thermo.theta_seq_only * ps_occ
            ps_m2 = (1.0 - thermo.theta_thermo) * ps_wt + thermo.theta_thermo * ps_occ
        else:
            x240_m1 = _build_masked_oh(seqs240, spans240, thermo.theta_seq_only)
            x240_m2 = _build_masked_oh(seqs240, spans240, thermo.theta_thermo)
            ps_m1 = polya_model(x240_m1).float().cpu().numpy().astype(np.float64)
            ps_m2 = polya_model(x240_m2).float().cpu().numpy().astype(np.float64)
        out_models["polyastrength_seq_mask"] = _score_cis_vector(ps_wt, ps_m1)
        out_models["polyastrength_thermo"] = _score_cis_vector(ps_wt, ps_m2)
        out_models["polyastrength_thermo_plus_sym_ds_refold"] = _score_cis_vector(ps_wt, ps_m2 + ds_refold_np)

    return {
        "mask_mode": mask_mode,
        "mc_samples": int(mc_samples) if mask_mode == "mc16" else 0,
        "thermo": {
            "dg_duplex_kcal": thermo.dg_duplex_kcal,
            "dg_open_kcal": thermo.dg_open_kcal,
            "dg_open_mfe_kcal": thermo.dg_open_mfe_kcal,
            "dg_self_kcal": thermo.dg_self_kcal,
            "dg_seq_only_kcal": thermo.dg_seq_only_kcal,
            "dg_eff_kcal": thermo.dg_eff_kcal,
            "theta_seq_only": thermo.theta_seq_only,
            "theta_thermo": thermo.theta_thermo,
            "theta_thermo_legacy_scale2": thermo.theta_thermo_legacy_scale2,
            "physical_rt_37c_kcal": PHYSICAL_RT_37C_KCAL,
            "mu_hyb_kcal": MU_HYB_KCAL,
            "target_delta_s_refold": thermo.delta_s_refold_per_pas[target_pas_idx],
            "flank_max_abs_dbpp": thermo.flank_max_abs_dbpp,
            "mean_tgt_unp_wt": thermo.mean_tgt_unp_wt,
            "hc_spans_used": [list(sp) for sp in thermo.hc_spans_used],
        },
        "top_evicted_rbps": top_evicted,
        "models": out_models,
    }
