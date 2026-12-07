#!/usr/bin/env python3
"""
First-Principles Biophysical Steric-Blocking ASO Operator: do(ASO_j)
====================================================================
Zero fitted parameters on Pillar 4 wet-lab ASOs (100% zero-shot biophysics).

Route A Biophysical Simulator Architecture:
  1. Exact physiological 37 C statistical mechanics (`PHYSICAL_RT_37C_KCAL = 0.61632`
     at 310.15 K, `MU_HYB_KCAL = -16.0`) and ViennaRNA partition-function ensemble
     opening free energy `dg_open_pf = max(0.0, pf_con - pf_wt)` (with `dg_open_mfe`
     and legacy heuristic `scale=2.0` sensitivity logged for full transparency).
  2. Gapped-ASO hard-constraint support (`hc_spans_genomic`) with sorted interval-union
     merging so overlapping spans are never double-constrained or double-mutated.
  3. Synchronized Genomic-Coordinate Probability-Space Monte Carlo (`simulator_mode="sync_prob"`,
     default `mc_samples=64`):
       - Takes the sorted union of active genomic ASO arms so each genomic coordinate is
         represented once.
       - Deterministically samples uniform A/C/G/T substitutions on the genomic '+' strand
         keyed strictly by `(mc_seed, draw_idx, genomic_coord)` via SplitMix64 mixing, then
         projects with exact strand complementation into every overlapping PAS window
         (1024-nt RBP, 205-nt cis/APARENT2, 240-nt PolyaStrength, 8-dim bio).
       - Evaluates neural models in strict IEEE float32 per draw (reusing WT tensors for
         unaffected PASs), then performs softmax/sigmoid normalization, `(1 - theta) * WT +
         theta * E_m[bound^(m)]` probability-space mixing, and all summary metrics in strict
         IEEE float64 with no premature 4-decimal rounding.
       - Reports shift-invariant competitive log-odds drop `target_competitive_logodds_drop`
         (Delta d_t) for multi-PAS loci (`K >= 2`) alongside backward-compatible
         `target_logit_drop = theta * (s_wt[t] - E_m[s_m[t]])`.
       - Fixes single-PAS (`K == 1`) scoring via exact float64 sigmoid probability-space
         mixing (`single_pas_prob_wt`, `single_pas_prob_obs`, `single_pas_prob_drop`),
         explicitly flagging `is_single_pas=True` and setting multi-PAS competitive fields
         (`target_competitive_logodds_drop`, `multipas_delta_wui`, `multipas_target_pau_drop`)
         to `None`.
  4. Monotonic Phi-Only RBP Eviction (`M3_monotonic_evict_phi_only`, also aliased under
     `M3_pure_neural_rbp_evict` for backward compatibility):
       - Clamps per-draw RBP binding to `min(rbp_wt, rbp_draw)` so random substitutions
         cannot fabricate spurious de novo RBP binding motifs.
       - Freezes `term2_geo` at WT RBP (`rbp_loc_geo=rloc_wt, rbp_wid_geo=rwid_wt`) and
         applies monotonic eviction strictly to explicit `phi_rbp` (`term3_base` +
         `term3_state`), guaranteeing `term2_geo(M3) == term2_geo(M2)` per draw.
  5. 100% Symmetric External Baselines & Optional `+sym_ds_refold`:
       - External cis models (`ImmunoASO Cis-Only`, `ExactAPARENT2`, `ExactPolyaStrength`)
         consume the exact same synchronized genomic-coordinate MC draws and float64
         probability-space mixing.
       - Optional `simulator_mode="legacy_premean"` retains pre-nonlinear feature averaging
         for direct convergence/approximation audits.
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
    immunoaso_sync_mc_project_and_bio,
    seqs_to_onehot_ncl_batch,
    softmax_prob_mix_summary_f64,
)
from immunoaso.models.causal_apa_v2 import CisEncoderV2, ImmunoASOUnified
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_DNA_ALPHABET = np.array(["A", "C", "G", "T"], dtype="<U1")

# Exact physiological 37 C (310.15 K) Boltzmann thermal energy:
# R = 0.00198720425864083 kcal/(mol*K) -> R * 310.15 K = 0.6163214 kcal/mol
PHYSICAL_RT_37C_KCAL = 0.61632
# Documented cellular hybridization midpoint chemical potential (zero Pillar-4 fitting)
MU_HYB_KCAL = -16.0
# Legacy heuristic slope (equiv. ~1006 K), logged strictly as an explicit sensitivity diagnostic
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
    if not rna_seq:
        raise ValueError("rna_seq must be non-empty")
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
    dg_open_kcal: float                # Partition-function ensemble opening energy: max(0, pf_con - pf_wt)
    dg_open_mfe_kcal: float            # MFE opening energy: max(0, mfe_con - mfe_wt)
    dg_self_kcal: float
    dg_seq_only_kcal: float            # dg_duplex + max(0, -dg_self) (no target opening)
    dg_eff_kcal: float                 # dg_duplex + dg_open_pf + max(0, -dg_self)
    theta_seq_only: float              # 37 C occupancy from dg_seq_only (PHYSICAL_RT_37C_KCAL)
    theta_thermo: float                # 37 C occupancy from dg_eff (PHYSICAL_RT_37C_KCAL)
    theta_thermo_legacy_scale2: float  # Sensitivity diagnostic at heuristic scale=2.0 (~1006 K)
    delta_s_refold_per_pas: list[float]
    flank_max_abs_dbpp: float
    mean_tgt_unp_wt: float
    hc_spans_used: list[tuple[int, int]] = field(default_factory=list)
    # Phase 0 duplex accessibility guard: effective ssRNA accessibility on hybridized ASO arms
    # (forces rigid A-form RNA:ASO duplex = 0.0 to ssRNA-binding RBPs, weighted by theta_thermo)
    mean_tgt_access_eff: float = 0.5
    delta_access_bound_mean: float = 0.0


def compute_effective_ssrna_accessibility(
    p_unp_wt: np.ndarray,
    p_unp_con: np.ndarray,
    bound_mask: np.ndarray,
    theta_thermo: float,
) -> np.ndarray:
    """Compute Boltzmann-weighted effective single-stranded RNA accessibility under do(ASO).

    ViennaRNA `hc_add_up` forces `p_unp_con[bound_mask] >= 0.999` (intramolecularly unpaired)
    to evaluate the exact opening free energy `dg_open_pf` and flanking refolding `p_unp_con[~bound_mask]`.
    However, when the ASO is hybridized, bases inside `bound_mask` form a rigid A-form RNA:ASO
    duplex that is sterically inaccessible (`0.0`) to single-stranded RBPs. This helper prevents
    feeding `hc_add_up = 1.0` directly into structure-gated RBP models.
    """
    p_wt = np.asarray(p_unp_wt, dtype=np.float64)
    p_con = np.asarray(p_unp_con, dtype=np.float64)
    bmask = np.asarray(bound_mask, dtype=bool)
    th = float(np.clip(theta_thermo, 0.0, 1.0))
    access_bound = p_con.copy()
    access_bound[bmask] = 0.0
    return (1.0 - th) * p_wt + th * access_bound


# Backwards-compatible alias
ASOThermoResult = ASOViennaPhysics


def _sigmoid_clamped(x: float) -> float:
    x = max(-40.0, min(40.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _merge_sorted_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted disjoint union of half-open integer intervals `[a, b)`."""
    valid = [(int(a), int(b)) for a, b in spans if int(b) > int(a)]
    if not valid:
        return []
    ordered = sorted(valid)
    merged = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _spans_to_positions(spans: list[tuple[int, int]]) -> np.ndarray:
    """Expand sorted disjoint half-open intervals `[a, b)` into unique ascending int64 coordinates."""
    if not spans:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in spans])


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
    - Supports gapped ASOs via `hc_spans_genomic` (automatically merged to sorted disjoint union):
      `RNA.duplexfold` still scores the full genomic target `[aso_s0, aso_e0)` (paying the true
      internal bulge loop energy), while `hc_add_up` and flanking accessibility masks constrain
      only the paired binding arms.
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
        raw_hc = [(int(gs), int(ge)) for gs, ge in hc_spans_genomic if int(ge) > int(gs)]
        if not raw_hc:
            raise ValueError("hc_spans_genomic provided but contains no valid (start, end) spans")
        for gs, ge in raw_hc:
            if gs < aso_s0 or ge > aso_e0:
                raise ValueError(f"hc span ({gs}, {ge}) outside genomic ASO span ({aso_s0}, {aso_e0})")
        hc_spans = _merge_sorted_spans(raw_hc)
    else:
        hc_spans = [(int(aso_s0), int(aso_e0))]

    aso_rna = aso_seq_5to3.upper().replace("T", "U")
    ch_len = len(tb[chrom])
    if aso_e0 > ch_len:
        raise ValueError(f"ASO span ({aso_s0}, {aso_e0}) exceeds chromosome {chrom} length {ch_len}")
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
        arm_spans_ctx = _merge_sorted_spans([(gs - lo, ge - lo) for gs, ge in hc_spans])
    else:
        t_s, t_e = hi - aso_e0, hi - aso_s0
        arm_spans_ctx = _merge_sorted_spans([(hi - ge, hi - gs) for gs, ge in hc_spans])
    tgt_rna = ctx_rna[t_s:t_e]

    dg_duplex = float(RNA.duplexfold(aso_rna, tgt_rna).energy)
    _, dg_self = RNA.fold(aso_rna)
    dg_self = float(dg_self)

    # WT vs hc_add_up constrained partition function (constraining only paired arms)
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

    # Bound-arm mask (excludes unbound gapped skips)
    bound_mask = np.zeros(n_ctx, dtype=bool)
    for a, b in arm_spans_ctx:
        bound_mask[a:b] = True
    flank_mask = ~bound_mask
    flank_max_dbpp = float(np.max(np.abs(p_unp_con[flank_mask] - p_unp_wt[flank_mask]))) if flank_mask.any() else 0.0
    mean_tgt_unp = float(p_unp_wt[bound_mask].mean()) if bound_mask.any() else 0.5
    access_eff = compute_effective_ssrna_accessibility(p_unp_wt, p_unp_con, bound_mask, theta_thermo)
    mean_tgt_access_eff = float(access_eff[bound_mask].mean()) if bound_mask.any() else 0.5
    delta_access_bound = float(mean_tgt_access_eff - mean_tgt_unp) if bound_mask.any() else 0.0

    # Per-PAS core accessibility free-energy shift on non-ASO-bound core PAS bases [cs-25, cs+15)
    ds_refold: list[float] = []
    for cs1 in pas_coords_1based:
        cs0 = cs1 - 1
        cs_ctx = (cs0 - lo) if strand == "+" else ((hi - 1) - cs0)
        c0, c1 = max(0, cs_ctx - 25), min(n_ctx, cs_ctx + 15)
        if c1 <= c0:
            ds_refold.append(0.0)
            continue
        idx_f = [p for p in range(c0, c1) if not bound_mask[p]]
        if len(idx_f) < 5:
            ds_refold.append(0.0)
            continue
        pw = float(p_unp_wt[idx_f].mean())
        pc = float(p_unp_con[idx_f].mean())
        ds_refold.append(float(theta_thermo * math.log((pc + 0.10) / (pw + 0.10))))

    return ASOViennaPhysics(
        dg_duplex_kcal=float(dg_duplex),
        dg_open_kcal=float(dg_open_pf),
        dg_open_mfe_kcal=float(dg_open_mfe),
        dg_self_kcal=float(dg_self),
        dg_seq_only_kcal=float(dg_seq_only),
        dg_eff_kcal=float(dg_eff),
        theta_seq_only=float(theta_seq),
        theta_thermo=float(theta_thermo),
        theta_thermo_legacy_scale2=float(theta_legacy2),
        delta_s_refold_per_pas=[float(v) for v in ds_refold],
        flank_max_abs_dbpp=float(flank_max_dbpp),
        mean_tgt_unp_wt=float(mean_tgt_unp),
        hc_spans_used=hc_spans,
        mean_tgt_access_eff=float(mean_tgt_access_eff),
        delta_access_bound_mean=float(delta_access_bound),
    )


# ==============================================================================
# Synchronized Genomic-Coordinate Sampling & Strict Float64 Probability Mixing
# ==============================================================================
def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Stateless 64-bit SplitMix64 bijective avalanche mixer for coordinate-keyed RNG."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def sample_genomic_bases_sync(
    genomic_positions: np.ndarray,
    mc_samples: int,
    mc_seed: int,
) -> np.ndarray:
    """
    Deterministically sample uniform A/C/G/T base indices in `{0, 1, 2, 3}` on the genomic
    `+` strand, keyed strictly by `(mc_seed, draw_idx, genomic_coord)`.

    Guarantees:
      - Invariant to interval ordering, overlapping span splitting/merging, and PAS order.
      - Prefix-nested across `mc_samples` (draw `m` is identical for MC=16, 64, 256).
      - Every overlapping PAS window and model branch sees the exact same base at `g0`.
    """
    n_pos = int(genomic_positions.shape[0])
    if mc_samples <= 0 or n_pos == 0:
        return np.empty((max(0, int(mc_samples)), n_pos), dtype=np.int64)
    m_idx = np.arange(int(mc_samples), dtype=np.uint64)[:, None]
    g_pos = np.asarray(genomic_positions, dtype=np.uint64)[None, :]
    seed_u = np.uint64(int(mc_seed) & 0xFFFFFFFFFFFFFFFF)
    h_m = _splitmix64(seed_u ^ _splitmix64(m_idx))
    h = _splitmix64(h_m ^ _splitmix64(g_pos))
    return ((h >> np.uint64(62)) & np.uint64(3)).astype(np.int64)


def project_genomic_draws_to_pas_1024(
    strand: str,
    cs_1based: int,
    genomic_positions: np.ndarray,
    rand_genomic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project genomic `+`-strand substitution draws `rand_genomic: (M, L_union)` onto a PAS's
    1,024-nt 5'->3' RNA-sense window (`cs_1based` at index 512).

    Returns `(sense_idx, sense_bases)` where:
      - `sense_idx`: strictly ascending unique int64 indices in `[0, 1023]`, shape `(n_hit,)`
      - `sense_bases`: int64 base indices in `{0, 1, 2, 3}`, shape `(M, n_hit)`
        (exact DNA complement `3 - b` on `-` strand: A<->T, C<->G).
    """
    M = int(rand_genomic.shape[0])
    if genomic_positions.size == 0:
        return np.empty(0, dtype=np.int64), np.empty((M, 0), dtype=np.int64)
    cs0 = int(cs_1based) - 1
    if strand == "+":
        w_lo = cs0 - 512
        w_hi = w_lo + 1024
        in_win = (genomic_positions >= w_lo) & (genomic_positions < w_hi)
        if not np.any(in_win):
            return np.empty(0, dtype=np.int64), np.empty((M, 0), dtype=np.int64)
        sense_idx = (genomic_positions[in_win] - w_lo).astype(np.int64)
        sense_bases = rand_genomic[:, in_win].astype(np.int64)
    elif strand == "-":
        w_lo = cs0 - 511
        w_hi = cs0 + 513
        in_win = (genomic_positions >= w_lo) & (genomic_positions < w_hi)
        if not np.any(in_win):
            return np.empty(0, dtype=np.int64), np.empty((M, 0), dtype=np.int64)
        sense_idx = ((w_hi - 1) - genomic_positions[in_win]).astype(np.int64)
        sense_bases = (3 - rand_genomic[:, in_win]).astype(np.int64)
    else:
        raise ValueError(f"Unsupported strand: {strand}")

    order = np.argsort(sense_idx)
    return sense_idx[order], sense_bases[:, order]


def _build_mc_1024_from_positions(
    wt_oh_ncl: np.ndarray,
    wt_seq: str,
    sense_idx: np.ndarray,
    sense_bases: np.ndarray,
) -> tuple[torch.Tensor, list[str]]:
    """Construct `(M, 1024, 4)` float32 tensor and matching ASCII DNA strings for mutated positions."""
    M = int(sense_bases.shape[0])
    batch_ncl = np.repeat(wt_oh_ncl[None, :, :], M, axis=0)
    batch_ncl[:, :, sense_idx] = 0.0
    rows = np.arange(M)[:, None]
    batch_ncl[rows, sense_bases, sense_idx[None, :]] = 1.0
    x_nlc = torch.from_numpy(batch_ncl).permute(0, 2, 1).contiguous()

    wt_chars = np.array(list(wt_seq), dtype="<U1")
    sub_chars = _DNA_ALPHABET[sense_bases]
    seqs: list[str] = []
    for m in range(M):
        chars = wt_chars.copy()
        chars[sense_idx] = sub_chars[m]
        seqs.append("".join(chars.tolist()))
    return x_nlc, seqs


def _logsumexp_f64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically exact IEEE float64 logsumexp along `axis`."""
    arr = np.asarray(x, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _softmax_f64_batch(logits: np.ndarray) -> np.ndarray:
    """Numerically exact IEEE float64 softmax along the last axis."""
    x = np.asarray(logits, dtype=np.float64)
    xm = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _sigmoid_f64(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable IEEE float64 logistic sigmoid without overflow."""
    arr = np.asarray(x, dtype=np.float64)
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return float(out) if np.ndim(x) == 0 else out


def competitive_log_odds_f64(logits: np.ndarray, target_idx: int) -> np.ndarray | float:
    """Exact shift-invariant competitive log-odds `d_t = s_t - logsumexp_{j != t}(s_j)` in float64."""
    x = np.asarray(logits, dtype=np.float64)
    K = int(x.shape[-1])
    if K < 2:
        raise ValueError(f"competitive_log_odds_f64 requires K >= 2, got K={K}")
    other_mask = np.ones(K, dtype=bool)
    other_mask[target_idx] = False
    lse_other = _logsumexp_f64(x[..., other_mask], axis=-1)
    res = x[..., target_idx] - lse_other
    return float(res) if x.ndim == 1 else res


def _format_prob_mix_row(row: np.ndarray, K: int, is_cis_only: bool) -> dict[str, Any]:
    """Format one 12-scalar float64 row from `softmax_prob_mix_summary_f64` into the canonical schema."""
    s_t_wt = float(row[0])
    s_t_obs = float(row[1])
    raw_logit_drop = float(row[2])
    wt_t_pau = float(row[3])
    aso_t_pau = float(row[4])
    pau_drop = float(row[5])
    if K == 1:
        if is_cis_only:
            return {
                "is_single_pas": True,
                "single_pas_prob_wt": wt_t_pau,
                "single_pas_prob_obs": aso_t_pau,
                "single_pas_prob_drop": pau_drop,
                "wt_target_score": s_t_wt,
                "aso_target_score": s_t_obs,
                "target_strength_drop": raw_logit_drop,
                "wt_target_pau": wt_t_pau,
                "aso_target_pau": aso_t_pau,
                "target_pau_drop": pau_drop,
                "wt_target_competitive_logodds": None,
                "aso_target_competitive_logodds": None,
                "target_competitive_logodds_drop": None,
                "delta_wui": 0.0,
                "multipas_delta_wui": None,
                "multipas_target_pau_drop": None,
            }
        return {
            "is_single_pas": True,
            "single_pas_prob_wt": wt_t_pau,
            "single_pas_prob_obs": aso_t_pau,
            "single_pas_prob_drop": pau_drop,
            "wt_target_pau": wt_t_pau,
            "aso_target_pau": aso_t_pau,
            "target_pau_drop": pau_drop,
            "target_logit_drop": raw_logit_drop,
            "wt_target_competitive_logodds": None,
            "aso_target_competitive_logodds": None,
            "target_competitive_logodds_drop": None,
            "wt_wui": 0.0,
            "aso_wui": 0.0,
            "delta_wui": 0.0,
            "multipas_delta_wui": None,
            "multipas_target_pau_drop": None,
        }

    d_t_wt = float(row[6])
    d_t_obs = float(row[7])
    delta_d_t = float(row[8])
    wui_wt = float(row[9])
    wui_obs = float(row[10])
    delta_wui = float(row[11])
    if is_cis_only:
        return {
            "is_single_pas": False,
            "single_pas_prob_wt": None,
            "single_pas_prob_obs": None,
            "single_pas_prob_drop": None,
            "wt_target_score": s_t_wt,
            "aso_target_score": s_t_obs,
            "target_strength_drop": raw_logit_drop,
            "wt_target_pau": wt_t_pau,
            "aso_target_pau": aso_t_pau,
            "target_pau_drop": pau_drop,
            "wt_target_competitive_logodds": d_t_wt,
            "aso_target_competitive_logodds": d_t_obs,
            "target_competitive_logodds_drop": delta_d_t,
            "delta_wui": delta_wui,
            "multipas_delta_wui": delta_wui,
            "multipas_target_pau_drop": pau_drop,
        }
    return {
        "is_single_pas": False,
        "single_pas_prob_wt": None,
        "single_pas_prob_obs": None,
        "single_pas_prob_drop": None,
        "wt_target_pau": wt_t_pau,
        "aso_target_pau": aso_t_pau,
        "target_pau_drop": pau_drop,
        "target_logit_drop": raw_logit_drop,
        "wt_target_competitive_logodds": d_t_wt,
        "aso_target_competitive_logodds": d_t_obs,
        "target_competitive_logodds_drop": delta_d_t,
        "wt_wui": wui_wt,
        "aso_wui": wui_obs,
        "delta_wui": delta_wui,
        "multipas_delta_wui": delta_wui,
        "multipas_target_pau_drop": pau_drop,
    }


def _summarize_prob_space_mix_multi(
    s_wt: np.ndarray,
    s_draws: np.ndarray,
    wui_w: np.ndarray,
    target_pas_idx: int,
    thetas: list[float],
    is_cis_only: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate multiple occupancy weights `thetas` in a single strict-float64 C++17 pass."""
    K = int(np.asarray(s_wt).shape[0])
    mat = softmax_prob_mix_summary_f64(s_wt, s_draws, wui_w, target_pas_idx, thetas)
    return [_format_prob_mix_row(mat[i], K, is_cis_only) for i in range(len(thetas))]


def summarize_prob_space_mix(
    s_wt: np.ndarray,
    s_draws: np.ndarray,
    wui_w: np.ndarray,
    target_pas_idx: int,
    theta: float,
    is_cis_only: bool = False,
) -> dict[str, Any]:
    """
    Exact IEEE float64 probability-space mixing between WT logits `s_wt: (K,)` and
    per-draw bound logits `s_draws: (M, K)` with occupancy weight `theta in [0, 1]`.

    - For multi-PAS loci (`K >= 2`):
        p_wt         = softmax_64(s_wt)
        p_bound_mean = mean_m softmax_64(s_draws[m])
        p_obs        = (1 - theta) * p_wt + theta * p_bound_mean
        wui_obs      = dot(p_obs, wui_w)
        delta_wui    = wui_obs - wui_wt
        d_t_wt       = s_wt[t] - logsumexp_{j != t}(s_wt[j])
        d_t_obs      = exact log-space logit(p_obs[t]) (matches log(p_obs[t]/(1-p_obs[t]))
                       with zero underflow and exact theta=0 / empty-span invariance)
        target_competitive_logodds_drop = d_t_wt - d_t_obs
        target_logit_drop = theta * (s_wt[t] - mean_m s_draws[m, t])

    - For single-PAS loci (`K == 1`):
        q_wt         = sigmoid_64(s_wt[0])
        q_bound_mean = mean_m sigmoid_64(s_draws[m, 0])
        q_obs        = (1 - theta) * q_wt + theta * q_bound_mean
        Reports `single_pas_prob_{wt,obs,drop}` and `is_single_pas=True`, sets competitive
        multi-PAS fields (`target_competitive_logodds_drop`, `multipas_delta_wui`,
        `multipas_target_pau_drop`) to `None`, and populates `target_pau_drop=q_wt - q_obs`
        and finite `delta_wui=0.0` so downstream legacy formatters never crash.
    """
    K = int(np.asarray(s_wt).shape[0])
    mat = softmax_prob_mix_summary_f64(s_wt, s_draws, wui_w, target_pas_idx, [float(theta)])
    return _format_prob_mix_row(mat[0], K, is_cis_only)


# ==============================================================================
# Exact Local-Patch Conv1d & Direct-SDPA Accelerators (Read-Only, Strict Float32)
# ==============================================================================
def _fold_conv1d_bn_readonly(conv: torch.nn.Conv1d, bn: torch.nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute read-only folded `(weight, bias)` for eval-mode `Conv1d -> BatchNorm1d` without mutating modules."""
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / std
    w = conv.weight * scale.view(-1, 1, 1)
    if conv.bias is not None:
        b0 = conv.bias
    else:
        b0 = torch.zeros(conv.out_channels, device=conv.weight.device, dtype=conv.weight.dtype)
    b = (b0 - bn.running_mean) * scale + bn.bias
    return w, b


def _conv1d_exact_patch(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    kernel_size: int,
    stride: int,
    dilation: int,
    x_patch: torch.Tensor,  # (B, C_in, hi - lo)
    lo: int,
    hi: int,
    wt_full: torch.Tensor,  # (1, C_in, L_in)
    L_in: int,
    use_s2b_full: bool = False,
) -> tuple[torch.Tensor, int, int]:
    """
    Exact IEEE float32 1D convolution over only the receptive-field dirty interval `[out_lo, out_hi)`,
    splicing untouched WT halo positions from `wt_full` and applying exact zero-padding strictly at
    true sequence boundaries `0` and `L_in`.
    """
    B = x_patch.size(0)
    r = ((kernel_size - 1) // 2) * dilation
    if stride == 1:
        out_lo = max(0, lo - r)
        out_hi = min(L_in, hi + r)
        if out_lo == 0 and out_hi == L_in and lo == 0 and hi == L_in:
            if use_s2b_full and dilation > 1 and (L_in % dilation == 0):
                C_in = x_patch.size(1)
                L_sub = L_in // dilation
                xs = x_patch.view(B, C_in, L_sub, dilation).permute(0, 3, 1, 2).reshape(B * dilation, C_in, L_sub)
                ys = F.conv1d(xs, weight, bias, stride=1, padding=(kernel_size - 1) // 2, dilation=1)
                C_out = ys.size(1)
                return ys.view(B, dilation, C_out, L_sub).permute(0, 2, 3, 1).reshape(B, C_out, L_in), 0, L_in
            return F.conv1d(x_patch, weight, bias, stride=1, padding=r, dilation=dilation), 0, L_in
        req_lo = out_lo - r
        req_hi = out_hi + r
        pad_l = max(0, -req_lo)
        pad_r = max(0, req_hi - L_in)
        in_lo = max(0, req_lo)
        in_hi = min(L_in, req_hi)
        if in_lo < lo or in_hi > hi:
            parts = []
            if in_lo < lo:
                parts.append(wt_full[:, :, in_lo:lo].expand(B, -1, -1))
            parts.append(x_patch[:, :, max(in_lo, lo) - lo : min(in_hi, hi) - lo])
            if in_hi > hi:
                parts.append(wt_full[:, :, hi:in_hi].expand(B, -1, -1))
            inp = torch.cat(parts, dim=2)
        else:
            inp = x_patch[:, :, in_lo - lo : in_hi - lo]
        if pad_l or pad_r:
            inp = F.pad(inp, (pad_l, pad_r))
        y = F.conv1d(inp, weight, bias, stride=1, padding=0, dilation=dilation)
        return y, out_lo, out_hi

    # Stride-2 downsampling conv (kernel_size=5, padding=2, dilation=1)
    L_out = (L_in + 2 * r - kernel_size) // stride + 1
    out_lo = max(0, (lo - r + 1) // 2)
    out_hi = min(L_out, (hi + r + 1) // 2)
    req_lo = 2 * out_lo - r
    req_hi = 2 * (out_hi - 1) + r + 1
    pad_l = max(0, -req_lo)
    pad_r = max(0, req_hi - L_in)
    in_lo = max(0, req_lo)
    in_hi = min(L_in, req_hi)
    if in_lo < lo or in_hi > hi:
        parts = []
        if in_lo < lo:
            parts.append(wt_full[:, :, in_lo:lo].expand(B, -1, -1))
        parts.append(x_patch[:, :, max(in_lo, lo) - lo : min(in_hi, hi) - lo])
        if in_hi > hi:
            parts.append(wt_full[:, :, hi:in_hi].expand(B, -1, -1))
        inp = torch.cat(parts, dim=2)
    else:
        inp = x_patch[:, :, in_lo - lo : in_hi - lo]
    if pad_l or pad_r:
        inp = F.pad(inp, (pad_l, pad_r))
    y = F.conv1d(inp, weight, bias, stride=stride, padding=0, dilation=dilation)
    return y, out_lo, out_hi


def _splice_wt_residual(
    x_patch: torch.Tensor,
    lo: int,
    hi: int,
    wt_full: torch.Tensor,
    lo_dst: int,
    hi_dst: int,
) -> torch.Tensor:
    """Assemble residual skip tensor over `[lo_dst, hi_dst)` from dirty patch `[lo, hi)` and WT `wt_full`."""
    if lo_dst >= lo and hi_dst <= hi:
        return x_patch[:, :, lo_dst - lo : hi_dst - lo]
    B = x_patch.size(0)
    parts = []
    if lo_dst < lo:
        parts.append(wt_full[:, :, lo_dst:lo].expand(B, -1, -1))
    parts.append(x_patch[:, :, max(lo_dst, lo) - lo : min(hi_dst, hi) - lo])
    if hi_dst > hi:
        parts.append(wt_full[:, :, hi:hi_dst].expand(B, -1, -1))
    return torch.cat(parts, dim=2)


def _drb_wt_cache(drb: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one eval-mode `DilatedResBlock` on WT tensor and return `(a1, a2, y)`."""
    a1 = F.gelu(drb.net[0](x))
    c1 = drb.net[2](a1)
    a2 = F.gelu(drb.net[3](c1))
    c2 = drb.net[6](a2)
    return a1, a2, x + c2


def _drb_exact_patch(
    drb: torch.nn.Module,
    x_patch: torch.Tensor,
    lo: int,
    hi: int,
    x_wt: torch.Tensor,
    a1_wt: torch.Tensor,
    a2_wt: torch.Tensor,
    L: int,
    use_s2b_full: bool = False,
) -> tuple[torch.Tensor, int, int]:
    """Exact local-patch forward through one eval-mode `DilatedResBlock`."""
    c1_mod = drb.net[2]
    c2_mod = drb.net[6]
    p1 = F.gelu(drb.net[0](x_patch))
    c1, lo1, hi1 = _conv1d_exact_patch(
        c1_mod.weight, c1_mod.bias, c1_mod.kernel_size[0], 1, c1_mod.dilation[0],
        p1, lo, hi, a1_wt, L, use_s2b_full=use_s2b_full,
    )
    p2 = F.gelu(drb.net[3](c1))
    c2, lo2, hi2 = _conv1d_exact_patch(
        c2_mod.weight, c2_mod.bias, c2_mod.kernel_size[0], 1, c2_mod.dilation[0],
        p2, lo1, hi1, a2_wt, L, use_s2b_full=use_s2b_full,
    )
    res_x = _splice_wt_residual(x_patch, lo, hi, x_wt, lo2, hi2)
    return res_x + c2, lo2, hi2


def _rbp1024_transformer_sdpa(
    rbp: RBPFoundationEncoder1024,
    x: torch.Tensor,
    lo_dirty: int = 0,
    hi_dirty: int = 256,
    l0_qkv_wt: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact eval-mode Transformer forward using direct `F.scaled_dot_product_attention`."""
    B, L, D = x.shape
    layers = rbp.transformer.layers
    for li, layer in enumerate(layers):
        sa = layer.self_attn
        H = sa.num_heads
        Dh = D // H
        if li == 0 and l0_qkv_wt is not None and (lo_dirty > 0 or hi_dirty < L):
            h_sub = layer.norm1(x[:, lo_dirty:hi_dirty, :])
            qkv_sub = F.linear(h_sub, sa.in_proj_weight, sa.in_proj_bias).view(
                B, hi_dirty - lo_dirty, 3, H, Dh
            )
            q_wt, k_wt, v_wt = l0_qkv_wt
            q = q_wt.expand(B, -1, -1, -1).clone()
            k = k_wt.expand(B, -1, -1, -1).clone()
            v = v_wt.expand(B, -1, -1, -1).clone()
            q[:, :, lo_dirty:hi_dirty, :] = qkv_sub[:, :, 0].transpose(1, 2)
            k[:, :, lo_dirty:hi_dirty, :] = qkv_sub[:, :, 1].transpose(1, 2)
            v[:, :, lo_dirty:hi_dirty, :] = qkv_sub[:, :, 2].transpose(1, 2)
        else:
            h = layer.norm1(x)
            qkv = F.linear(h, sa.in_proj_weight, sa.in_proj_bias).view(B, L, 3, H, Dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, L, D)
        x = x + F.linear(attn, sa.out_proj.weight, sa.out_proj.bias)
        h2 = layer.norm2(x)
        x.add_(layer.linear2(F.gelu(layer.linear1(h2))))
    if rbp.transformer.norm is not None:
        x = rbp.transformer.norm(x)
    return x


class _RBP1024LocalPatchRunner:
    """
    Exact read-only local-patch + folded-BN + direct-SDPA runner for eval-mode
    `RBPFoundationEncoder1024`. Computes WT embeddings and caches WT intermediate
    conv maps in a single batched pass, then evaluates MC draws by propagating strictly
    the receptive-field dirty slice through all Conv1d stages.
    """

    def __init__(self, rbp: RBPFoundationEncoder1024, x_wt_nlc: torch.Tensor):
        self.rbp = rbp
        self.d1_w, self.d1_b = _fold_conv1d_bn_readonly(rbp.down1[0], rbp.down1[1])
        self.d2_w, self.d2_b = _fold_conv1d_bn_readonly(rbp.down2[0], rbp.down2[1])

        x0_wt = x_wt_nlc.transpose(1, 2).contiguous()
        s0_wt = F.gelu(rbp.stem[0](x0_wt))
        s2_a1, s2_a2, s_wt = _drb_wt_cache(rbp.stem[2], s0_wt)
        d1_0 = F.gelu(F.conv1d(s_wt, self.d1_w, self.d1_b, stride=2, padding=2))
        d1_3_a1, d1_3_a2, d1_3 = _drb_wt_cache(rbp.down1[3], d1_0)
        d1_4_a1, d1_4_a2, d1_wt = _drb_wt_cache(rbp.down1[4], d1_3)
        d2_0 = F.gelu(F.conv1d(d1_wt, self.d2_w, self.d2_b, stride=2, padding=2))
        d2_3_a1, d2_3_a2, d2_3 = _drb_wt_cache(rbp.down2[3], d2_0)
        d2_4_a1, d2_4_a2, d2_4 = _drb_wt_cache(rbp.down2[4], d2_3)
        d2_5_a1, d2_5_a2, d2_5 = _drb_wt_cache(rbp.down2[5], d2_4)

        tf_in_wt = rbp.pre_tf_norm((d2_5 + rbp.pos_emb).transpose(1, 2))
        # Cache Layer-0 Q, K, V for WT so off-center dirty slices skip untouched tokens in Layer 0
        l0 = rbp.transformer.layers[0]
        sa0 = l0.self_attn
        K_n, L_t, D_t = tf_in_wt.shape
        H0, Dh0 = sa0.num_heads, D_t // sa0.num_heads
        qkv0 = F.linear(l0.norm1(tf_in_wt), sa0.in_proj_weight, sa0.in_proj_bias).view(K_n, L_t, 3, H0, Dh0)
        self.l0_q_wt = qkv0[:, :, 0].transpose(1, 2).contiguous()
        self.l0_k_wt = qkv0[:, :, 1].transpose(1, 2).contiguous()
        self.l0_v_wt = qkv0[:, :, 2].transpose(1, 2).contiguous()

        ht_wt = _rbp1024_transformer_sdpa(rbp, tf_in_wt)
        up_far = ht_wt[:, :96, :].mean(dim=1)
        core = ht_wt[:, 96:160, :].mean(dim=1)
        dn_far = ht_wt[:, 160:, :].mean(dim=1)
        feat_wt = rbp.norm(torch.cat([up_far, core, dn_far, ht_wt.mean(dim=1), ht_wt.max(dim=1).values], dim=-1))
        self.rloc_wt = torch.sigmoid(rbp.head_local(feat_wt)).float()
        self.rwid_wt = torch.sigmoid(rbp.head_wide(feat_wt)).float()
        self.emb_wt = torch.cat([feat_wt, self.rloc_wt, self.rwid_wt], dim=-1)

        self.cache = (
            x0_wt, s0_wt, s2_a1, s2_a2, s_wt,
            d1_0, d1_3_a1, d1_3_a2, d1_3, d1_4_a1, d1_4_a2, d1_wt,
            d2_0, d2_3_a1, d2_3_a2, d2_3, d2_4_a1, d2_4_a2, d2_4,
            d2_5_a1, d2_5_a2, d2_5, tf_in_wt,
        )

    def run_pas_mc(
        self,
        pas_idx: int,
        x_mc_nlc: torch.Tensor,
        a: int,
        b: int,
        need_emb: bool = False,
        chunk_size: int = 32,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Run exact local-patch + direct-SDPA forward for PAS `pas_idx` over mutated bounding span `[a, b)`."""
        rbp = self.rbp
        (
            x0_wt, s0_wt, s2_a1, s2_a2, s_wt,
            d1_0, d1_3_a1, d1_3_a2, d1_3, d1_4_a1, d1_4_a2, d1_wt,
            d2_0, d2_3_a1, d2_3_a2, d2_3, d2_4_a1, d2_4_a2, d2_4,
            d2_5_a1, d2_5_a2, d2_5, tf_in_wt,
        ) = self.cache
        k0, k1 = pas_idx, pas_idx + 1
        x0_k = x0_wt[k0:k1]
        s0_k, s2_a1_k, s2_a2_k, s_k = s0_wt[k0:k1], s2_a1[k0:k1], s2_a2[k0:k1], s_wt[k0:k1]
        d1_0_k, d1_3_a1_k, d1_3_a2_k, d1_3_k = d1_0[k0:k1], d1_3_a1[k0:k1], d1_3_a2[k0:k1], d1_3[k0:k1]
        d1_4_a1_k, d1_4_a2_k, d1_k = d1_4_a1[k0:k1], d1_4_a2[k0:k1], d1_wt[k0:k1]
        d2_0_k, d2_3_a1_k, d2_3_a2_k, d2_3_k = d2_0[k0:k1], d2_3_a1[k0:k1], d2_3_a2[k0:k1], d2_3[k0:k1]
        d2_4_a1_k, d2_4_a2_k, d2_4_k = d2_4_a1[k0:k1], d2_4_a2[k0:k1], d2_4[k0:k1]
        d2_5_a1_k, d2_5_a2_k, d2_5_k = d2_5_a1[k0:k1], d2_5_a2[k0:k1], d2_5[k0:k1]
        tf_in_k = tf_in_wt[k0:k1]
        l0_qkv_k = (self.l0_q_wt[k0:k1], self.l0_k_wt[k0:k1], self.l0_v_wt[k0:k1])
        stem0 = rbp.stem[0]

        N = x_mc_nlc.size(0)
        emb_l: list[torch.Tensor] = []
        rl_l: list[torch.Tensor] = []
        rw_l: list[torch.Tensor] = []

        for i0 in range(0, N, chunk_size):
            xb = x_mc_nlc[i0 : i0 + chunk_size]
            B = xb.size(0)
            xp = xb[:, a:b, :].transpose(1, 2).contiguous()
            y, lo, hi = _conv1d_exact_patch(
                stem0.weight, stem0.bias, stem0.kernel_size[0], 1, 1, xp, a, b, x0_k, 1024
            )
            y = F.gelu(y)
            y, lo, hi = _drb_exact_patch(rbp.stem[2], y, lo, hi, s0_k, s2_a1_k, s2_a2_k, 1024)
            y, lo, hi = _conv1d_exact_patch(self.d1_w, self.d1_b, 5, 2, 1, y, lo, hi, s_k, 1024)
            y = F.gelu(y)
            y, lo, hi = _drb_exact_patch(rbp.down1[3], y, lo, hi, d1_0_k, d1_3_a1_k, d1_3_a2_k, 512)
            y, lo, hi = _drb_exact_patch(rbp.down1[4], y, lo, hi, d1_3_k, d1_4_a1_k, d1_4_a2_k, 512)
            y, lo, hi = _conv1d_exact_patch(self.d2_w, self.d2_b, 5, 2, 1, y, lo, hi, d1_k, 512)
            y = F.gelu(y)
            y, lo, hi = _drb_exact_patch(rbp.down2[3], y, lo, hi, d2_0_k, d2_3_a1_k, d2_3_a2_k, 256)
            if (hi - lo) >= 72:
                h_full = d2_3_k.expand(B, -1, -1).clone()
                h_full[:, :, lo:hi] = y
                h_full = rbp.down2[5](rbp.down2[4](h_full))
                tf_in = rbp.pre_tf_norm((h_full + rbp.pos_emb).transpose(1, 2))
                lo, hi = 0, 256
            else:
                y, lo, hi = _drb_exact_patch(rbp.down2[4], y, lo, hi, d2_3_k, d2_4_a1_k, d2_4_a2_k, 256)
                if (hi - lo) >= 120:
                    h_full = d2_4_k.expand(B, -1, -1).clone()
                    h_full[:, :, lo:hi] = y
                    h_full = rbp.down2[5](h_full)
                    tf_in = rbp.pre_tf_norm((h_full + rbp.pos_emb).transpose(1, 2))
                    lo, hi = 0, 256
                else:
                    y, lo, hi = _drb_exact_patch(
                        rbp.down2[5], y, lo, hi, d2_4_k, d2_5_a1_k, d2_5_a2_k, 256, use_s2b_full=True
                    )
                    if lo == 0 and hi == 256:
                        tf_in = rbp.pre_tf_norm((y + rbp.pos_emb).transpose(1, 2))
                    else:
                        tf_in = tf_in_k.expand(B, -1, -1).clone()
                        tf_in[:, lo:hi, :] = rbp.pre_tf_norm((y + rbp.pos_emb[:, :, lo:hi]).transpose(1, 2))

            ht = _rbp1024_transformer_sdpa(rbp, tf_in, lo_dirty=lo, hi_dirty=hi, l0_qkv_wt=l0_qkv_k)
            up_far = ht[:, :96, :].mean(dim=1)
            core = ht[:, 96:160, :].mean(dim=1)
            dn_far = ht[:, 160:, :].mean(dim=1)
            feat = rbp.norm(torch.cat([up_far, core, dn_far, ht.mean(dim=1), ht.max(dim=1).values], dim=-1))
            rl = torch.sigmoid(rbp.head_local(feat)).float()
            rw = torch.sigmoid(rbp.head_wide(feat)).float()
            if need_emb:
                emb_l.append(torch.cat([feat, rl, rw], dim=-1)[:, :1280].float())
            rl_l.append(rl)
            rw_l.append(rw)

        emb_out = torch.cat(emb_l, dim=0) if need_emb else None
        return emb_out, torch.cat(rl_l, dim=0), torch.cat(rw_l, dim=0)


def _cis_readouts_from_cut_base(
    cut_base: torch.Tensor,  # (B, 205) float32
    d0: float,
    band: tuple[int, int] = (80, 110),
    clip_val: float = 16.118095,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Compute `(f_cis, f_cis_band, score_cis_band_calibrated)` from one `cut_base` tensor."""
    B = cut_base.size(0)
    dist_base = torch.zeros((B, 1), device=cut_base.device, dtype=torch.float32)
    l206 = torch.cat([cut_base, dist_base], dim=-1)
    f_cis = torch.logsumexp(cut_base, dim=-1)
    lse_in_77 = torch.logsumexp(l206[:, 77:127], dim=-1)
    lse_out_77 = torch.logsumexp(torch.cat([l206[:, :77], l206[:, 127:]], dim=-1), dim=-1)
    f_cis_band = (lse_in_77 - lse_out_77).clamp(-clip_val, clip_val)

    b0, b1 = int(band[0]), int(band[1])
    l205_64 = cut_base.to(torch.float64)
    d0_col = torch.full((B, 1), float(d0), device=cut_base.device, dtype=torch.float64)
    lse_in_cal = torch.logsumexp(l205_64[:, b0:b1], dim=-1)
    lse_out_cal = torch.logsumexp(torch.cat([l205_64[:, :b0], l205_64[:, b1:205], d0_col], dim=-1), dim=-1)
    cal = (lse_in_cal - lse_out_cal).clamp(-clip_val, clip_val).detach().cpu().numpy().astype(np.float64)
    return f_cis, f_cis_band, cal


class _CisV2LocalPatchRunner:
    """
    Exact read-only local-patch runner for eval-mode `CisEncoderV2` that computes
    `f_cis`, `f_cis_band`, AND `score_cis_band_calibrated` in a single forward pass.
    """

    def __init__(self, cis: CisEncoderV2, x205_wt: torch.Tensor, d0: float):
        self.cis = cis
        self.d0 = float(d0)
        self.x_wt = x205_wt.float()
        h_w = cis.stem(self.x_wt)
        self.stem_skip_wt = cis.stem_skip(h_w)
        skip_w = self.stem_skip_wt
        self.blk_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for blk in cis.blocks:
            a1 = F.gelu(blk.bn1(h_w))
            c1 = blk.conv1(a1)
            a2 = F.gelu(blk.bn2(c1))
            c2 = blk.conv2(a2)
            h_next = h_w + blk.res_scale * c2
            self.blk_cache.append((h_w, a1, a2, h_next))
            h_w = h_next
            skip_w = skip_w + h_w * blk.skip_gate
        self.cut_base_wt = (
            cis.cut_head(F.gelu(cis.head_bn(skip_w))).squeeze(1).float()
            + cis.base_pos_bias.float().unsqueeze(0)
        )
        self.fc_wt, self.fcb_wt, self.cal_wt = _cis_readouts_from_cut_base(self.cut_base_wt, self.d0)

    def run_pas_mc(
        self,
        pas_idx: int,
        x_mc_ncl: torch.Tensor,
        a: int,
        b: int,
        chunk_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Run exact local-patch CisEncoderV2 forward for PAS `pas_idx` over mutated bounding span `[a, b)`."""
        cis = self.cis
        L = cis.seq_len
        k0, k1 = pas_idx, pas_idx + 1
        x_wt_k = self.x_wt[k0:k1]
        stem_skip_k = self.stem_skip_wt[k0:k1]
        cut_wt_k = self.cut_base_wt[k0:k1]
        blk_k = [(hw_i[k0:k1], a1_i[k0:k1], a2_i[k0:k1], ho_i[k0:k1]) for hw_i, a1_i, a2_i, ho_i in self.blk_cache]

        N = x_mc_ncl.size(0)
        fc_l, fcb_l, cal_l = [], [], []
        patch_thresh = 80
        for i0 in range(0, N, chunk_size):
            xb = x_mc_ncl[i0 : i0 + chunk_size].float()
            B = xb.size(0)
            if (b - a) >= patch_thresh:
                h = cis.stem(xb)
                skip = cis.stem_skip(h)
                lo, hi = 0, L
            else:
                h, lo, hi = _conv1d_exact_patch(
                    cis.stem.weight, cis.stem.bias, cis.stem.kernel_size[0], 1, 1,
                    xb[:, :, a:b], a, b, x_wt_k, L,
                )
                # Accumulate skip in the exact same order as CisEncoderV2.forward (zero subtraction drift)
                skip = stem_skip_k.expand(B, -1, -1).clone()
                skip[:, :, lo:hi] = cis.stem_skip(h)
            for blk, (hw_in, a1_w, a2_w, hw_out) in zip(cis.blocks, blk_k):
                if lo == 0 and hi == L:
                    h, sk = blk(h)
                    skip = skip + sk
                elif (hi - lo) >= patch_thresh:
                    h_full = hw_in.expand(B, -1, -1).clone()
                    h_full[:, :, lo:hi] = h
                    h, sk = blk(h_full)
                    skip = skip + sk
                    lo, hi = 0, L
                else:
                    p1 = F.gelu(blk.bn1(h))
                    c1, lo1, hi1 = _conv1d_exact_patch(
                        blk.conv1.weight, blk.conv1.bias, blk.conv1.kernel_size[0], 1, blk.conv1.dilation[0],
                        p1, lo, hi, a1_w, L,
                    )
                    p2 = F.gelu(blk.bn2(c1))
                    c2, lo2, hi2 = _conv1d_exact_patch(
                        blk.conv2.weight, blk.conv2.bias, blk.conv2.kernel_size[0], 1, blk.conv2.dilation[0],
                        p2, lo1, hi1, a2_w, L,
                    )
                    res_x = _splice_wt_residual(h, lo, hi, hw_in, lo2, hi2)
                    h = res_x + blk.res_scale * c2
                    lo, hi = lo2, hi2
                    if lo > 0:
                        skip[:, :, :lo].add_(hw_out[:, :, :lo] * blk.skip_gate)
                    skip[:, :, lo:hi].add_(h * blk.skip_gate)
                    if hi < L:
                        skip[:, :, hi:].add_(hw_out[:, :, hi:] * blk.skip_gate)

            if lo == 0 and hi == L:
                cut_base = (
                    cis.cut_head(F.gelu(cis.head_bn(skip))).squeeze(1).float()
                    + cis.base_pos_bias.float().unsqueeze(0)
                )
            else:
                cut_base = cut_wt_k.expand(B, -1).clone()
                feat_p = F.gelu(cis.head_bn(skip[:, :, lo:hi]))
                cut_base[:, lo:hi] = (
                    cis.cut_head(feat_p).squeeze(1).float()
                    + cis.base_pos_bias.float()[lo:hi].unsqueeze(0)
                )
            fc_c, fcb_c, cal_c = _cis_readouts_from_cut_base(cut_base, self.d0)
            fc_l.append(fc_c)
            fcb_l.append(fcb_c)
            cal_l.append(cal_c)
        return torch.cat(fc_l, dim=0), torch.cat(fcb_l, dim=0), np.concatenate(cal_l, axis=0)


def _eval_unified_sync_fast(
    m: ImmunoASOUnified,
    fc_w: torch.Tensor,             # (K,)
    fcb_w: torch.Tensor,            # (K,)
    fc_d: torch.Tensor,             # (M, K)
    fcb_d: torch.Tensor,            # (M, K)
    geo_np: np.ndarray,             # (K, 9) float32
    bio_wt_np: np.ndarray,          # (K, 8) float32
    bio_draws_np: np.ndarray,       # (M, K, 8) float32
    rloc_wt: torch.Tensor,          # (K, 126)
    rwid_wt: torch.Tensor,          # (K, 126)
    rloc_evict_draws: torch.Tensor, # (M, K, 126)
    rwid_evict_draws: torch.Tensor, # (M, K, 126)
    pas_coords_5to3: list[int],
    a_st: torch.Tensor | None,
    gl_st: torch.Tensor | None,
    has_aff: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact fast-path for eval-mode `ImmunoASOUnified` synchronized MC evaluation:
      1. Runs `geo_blocks` unpadded at native `K` (mathematically identical to 16-slot masked padding).
      2. Hoists `rbp_geo_proj(WT)` and `build_pair_features` + `pair_bias` to `B=1`.
      3. Deduplicates identical `bio` rows across `[WT, 0..M-1]` and computes `term2_geo` ONCE,
         reusing it identically across WT, M0, M1, M2, and M3 (`term2_geo(M3) == term2_geo(M2)`).
      4. Reuses WT Term-3 across all `M` draws of M0/M1/M2 and computes M3 Term-3 in one matmul.
    """
    K = int(fc_w.shape[0])
    M = int(fc_d.shape[0])
    geo_1 = torch.from_numpy(geo_np).to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, K, 9)
    rel_pos = geo_1[..., 0]  # (1, K)

    # ---- Term 1 (strictly pointwise monotonic cis anchor) ----
    alpha_cis = F.softplus(m.theta_cis).float()
    alpha_band = F.softplus(m.theta_band).float()
    t1_wt = alpha_cis * fc_w.float().unsqueeze(0) + alpha_band * fcb_w.float().unsqueeze(0)  # (1, K)
    t1_d = alpha_cis * fc_d.float() + alpha_band * fcb_d.float() if has_aff else t1_wt       # (M, K)

    # ---- Term 2 (competitive geometry; identically 0 for K==1 by zero-centering!) ----
    if K == 1:
        t2_wt = torch.zeros((1, 1), device=device, dtype=torch.float32)
        t2_d = torch.zeros((M if has_aff else 1, 1), device=device, dtype=torch.float32)
    else:
        if has_aff:
            bio_all_np = np.empty((M + 1, K, 8), dtype=np.float32)
            bio_all_np[0] = bio_wt_np
            bio_all_np[1:] = bio_draws_np
            row_bytes = (
                np.ascontiguousarray(bio_all_np)
                .reshape(M + 1, K * 8)
                .view(np.dtype((np.void, K * 8 * 4)))
                .ravel()
            )
            _, uniq_idx, inv_idx = np.unique(row_bytes, return_index=True, return_inverse=True)
            bio_u = torch.from_numpy(np.ascontiguousarray(bio_all_np[uniq_idx])).to(device=device, dtype=torch.float32)
        else:
            bio_u = torch.from_numpy(np.ascontiguousarray(bio_wt_np[None, :, :])).to(device=device, dtype=torch.float32)
            inv_idx = None

        U = int(bio_u.size(0))
        if m.geo_uses_rbp and m.rbp_geo_proj is not None and m.rbp_geo_gate is not None:
            rbp_cat_1 = torch.cat([rloc_wt.float().unsqueeze(0), rwid_wt.float().unsqueeze(0)], dim=-1)
            h_rbp_1 = m.rbp_geo_proj(rbp_cat_1) * (torch.tanh(m.rbp_geo_gate) * 0.25)
            node_in = torch.cat([geo_1.expand(U, -1, -1), bio_u, h_rbp_1.expand(U, -1, -1)], dim=-1)
        else:
            node_in = torch.cat([geo_1.expand(U, -1, -1), bio_u], dim=-1)

        h = m.geo_in(node_in)
        coords_1 = torch.tensor(pas_coords_5to3, dtype=torch.int64, device=device).unsqueeze(0)
        pair_f_1 = m.build_pair_features(coords_1, rel_pos)  # (1, K, K, 5)
        for blk in m.geo_blocks:
            hn = blk.norm1(h)
            qkv = blk.qkv(hn).view(U, K, 3, blk.n_heads, blk.head_dim).permute(2, 0, 3, 1, 4)
            attn_logits = torch.matmul(qkv[0], qkv[1].transpose(-2, -1)) * (blk.head_dim ** -0.5)
            pb_1 = blk.pair_bias(pair_f_1).permute(0, 3, 1, 2)  # (1, H, K, K)
            attn = F.softmax(attn_logits + pb_1, dim=-1)
            out = torch.matmul(attn, qkv[2]).transpose(1, 2).contiguous().view(U, K, blk.d_model)
            h = h + blk.proj(out)
            h = h + blk.ffn(blk.norm2(h))
        g_raw = m.geo_head(h).squeeze(-1)
        t2_u = g_raw - g_raw.mean(dim=-1, keepdim=True)  # (U, K)

        if has_aff and inv_idx is not None:
            inv_t = torch.from_numpy(inv_idx.astype(np.int64, copy=False)).to(device=device)
            t2_wt = t2_u[inv_t[0 : 1]]
            t2_d = t2_u[inv_t[1:]]
        else:
            t2_wt = t2_u
            t2_d = t2_u

    # ---- Term 3 (identifiable 126-RBP axis; WT reused for M0/M1/M2, evicted applied only to M3) ----
    w_loc = F.softplus(m.w_rbp_loc_raw).view(1, 1, -1).float()
    w_wid = F.softplus(m.w_rbp_wid_raw).view(1, 1, -1).float()
    pos_mod = 1.0 + 0.5 * torch.tanh(m.eta_rbp_pos.view(1, 1, -1).float() * (rel_pos.unsqueeze(-1) - 0.5))
    r_base = m.rbp_base_alpha.float()
    a_vec = a_st.reshape(-1).to(device=device, dtype=torch.float32) if a_st is not None else None
    gl_term = (
        gl_st.reshape(1, 1).to(device=device, dtype=torch.float32) * (rel_pos - 0.5)
        if (a_st is not None and gl_st is not None)
        else 0.0
    )

    phi_wt = (w_loc * rloc_wt.float().unsqueeze(0) + w_wid * rwid_wt.float().unsqueeze(0)) * pos_mod
    t3_wt = torch.matmul(phi_wt, r_base)
    if a_vec is not None:
        t3_wt = t3_wt + torch.matmul(phi_wt, a_vec) + gl_term

    s_wt = (t1_wt + t2_wt + t3_wt)[0].detach().cpu().numpy().astype(np.float64)
    if not has_aff:
        return s_wt, s_wt[None, :], s_wt[None, :]

    s_m2_draws = (t1_d + t2_d + t3_wt).detach().cpu().numpy().astype(np.float64)
    phi_m3 = (w_loc * rloc_evict_draws.float() + w_wid * rwid_evict_draws.float()) * pos_mod
    t3_m3 = torch.matmul(phi_m3, r_base)
    if a_vec is not None:
        t3_m3 = t3_m3 + torch.matmul(phi_m3, a_vec) + gl_term
    s_m3_draws = (t1_d + t2_d + t3_m3).detach().cpu().numpy().astype(np.float64)
    return s_wt, s_m2_draws, s_m3_draws


def _pad_batch_16(t: torch.Tensor, K: int) -> torch.Tensor:
    """Pad batch tensor `(B, K)` or `(B, K, D)` along axis 1 to 16."""
    pad_k = 16 - K
    if pad_k == 0:
        return t
    if t.ndim == 2:
        return F.pad(t, (0, pad_k))
    if t.ndim == 3:
        return F.pad(t, (0, 0, 0, pad_k))
    raise ValueError(f"Unsupported tensor rank for _pad_batch_16: {t.ndim}")


def _ap2_band_logodds_f64(l206: torch.Tensor, s_lo: int, s_hi: int) -> np.ndarray:
    """Strict float64 APARENT2 band log-odds matching clamped log(p_band / (1 - p_band))."""
    l64 = l206.detach().cpu().numpy().astype(np.float64)
    lse_in = _logsumexp_f64(l64[:, s_lo:s_hi], axis=-1)
    l_out = np.concatenate([l64[:, :s_lo], l64[:, s_hi:]], axis=-1)
    lse_out = _logsumexp_f64(l_out, axis=-1)
    return np.clip(lse_in - lse_out, -16.118095, 16.118095)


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
    mask_mode: str = "mc64",
    mc_samples: int = 64,
    mc_seed: int = 42,
    simulator_mode: str = "sync_prob",
    cis_cal_d0_80_110: float = 2.72389,
) -> dict[str, Any]:
    """
    Evaluate ONE ASO on a multi-PAS or single-PAS locus using `unified_model` (`ImmunoASOUnified`,
    `use_h1kb=False`) and/or legacy modular checkpoints (`fcis_model`, `p2_model`, `p3_model`) plus
    external cis baselines (`ExactAPARENT2`, `ExactPolyaStrength`).

    Default simulator (`simulator_mode="sync_prob"`, `mask_mode="mc64"`, `mc_samples=64`;
    `mask_mode="mc16"` accepted as an alias):
      1. Synchronized genomic-coordinate random A/C/G/T draws on the sorted union of active ASO
         arms, projected consistently into every affected PAS window and every model branch.
      2. Strict IEEE float32 neural forward per draw (unaffected PASs reuse WT tensors), followed
         by strict IEEE float64 softmax/sigmoid probability-space mixing with occupancy `theta`.
      3. `M3_monotonic_evict_phi_only` (also aliased under `M3_pure_neural_rbp_evict`):
         per-draw monotonic eviction `min(rbp_wt, rbp_draw)` applied strictly to `phi_rbp`
         (`term3_base` + `term3_state`) while freezing `term2_geo` at WT RBP.
      4. Symmetric `+sym_ds_refold` diagnostic adding identical per-PAS `delta_s_refold_per_pas`
         to bound logits of every model.

    Optional `simulator_mode="legacy_premean"` (or deterministic `mask_mode in ("unif025", "zero")`)
    preserves pre-nonlinear feature averaging for convergence/approximation audit comparisons.
    """
    K = len(pas_coords_5to3)
    assert 1 <= K <= 16 and 0 <= target_pas_idx < K
    if mask_mode not in ("mc64", "mc16", "mc", "unif025", "zero"):
        raise ValueError(f"Unsupported mask_mode: {mask_mode}")
    if simulator_mode not in ("sync_prob", "legacy_premean"):
        raise ValueError(f"Unsupported simulator_mode: {simulator_mode}")
    if mc_samples < 1:
        raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")
    if unified_model is None and fcis_model is None:
        raise ValueError("evaluate_aso_on_locus requires `unified_model` and/or `fcis_model`")
    need_h1k = (p2_model is not None) or (p3_model is not None)
    if need_h1k and fcis_model is None:
        raise ValueError("Legacy `p2_model`/`p3_model` require `fcis_model`")

    is_mc_mode = mask_mode in ("mc64", "mc16", "mc")
    use_sync_prob = is_mc_mode and (simulator_mode == "sync_prob")

    # Exact genomic relative distance WUI weights in float64 (zero premature float32 truncation)
    if K == 1:
        wui_w = np.array([1.0], dtype=np.float64)
    else:
        diffs = [int(pas_coords_5to3[i + 1]) - int(pas_coords_5to3[i]) for i in range(K - 1)]
        if strand == "+":
            if any(d < 0 for d in diffs) or int(pas_coords_5to3[-1]) <= int(pas_coords_5to3[0]):
                raise ValueError(
                    f"Plus-strand pas_coords_5to3 must be monotonic ascending with positive span, got {pas_coords_5to3}"
                )
        elif strand == "-":
            if any(d > 0 for d in diffs) or int(pas_coords_5to3[0]) <= int(pas_coords_5to3[-1]):
                raise ValueError(
                    f"Minus-strand pas_coords_5to3 must be monotonic descending with positive span, got {pas_coords_5to3}"
                )
        span = abs(int(pas_coords_5to3[-1]) - int(pas_coords_5to3[0]))
        wui_w = np.array([abs(int(c) - int(pas_coords_5to3[0])) / span for c in pas_coords_5to3], dtype=np.float64)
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

    # Sorted disjoint union of active genomic ASO arms
    if aso_s0 >= 0 and aso_e0 > aso_s0:
        if hc_spans_genomic is not None:
            genomic_arms = _merge_sorted_spans([(int(gs), int(ge)) for gs, ge in hc_spans_genomic if int(ge) > int(gs)])
        elif thermo.hc_spans_used:
            genomic_arms = _merge_sorted_spans([(int(gs), int(ge)) for gs, ge in thermo.hc_spans_used if int(ge) > int(gs)])
        else:
            genomic_arms = [(int(aso_s0), int(aso_e0))]
    else:
        genomic_arms = []

    genomic_positions = _spans_to_positions(genomic_arms)
    theta_raw = float(genomic_positions.size > 0)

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

    seqs205 = [s[int(a) - 70 : int(a) + 135] for s, a in zip(seqs1024, anchors70)]
    seqs240 = [s[512 - 120 : 512 + 120] for s in seqs1024]

    oh205_wt_np = seqs_to_onehot_ncl_batch(seqs205)
    oh1024_wt_np = seqs_to_onehot_ncl_batch(seqs1024)
    x205_wt = torch.from_numpy(oh205_wt_np).to(device)
    x1024_wt = torch.from_numpy(oh1024_wt_np).to(device).permute(0, 2, 1).contiguous()

    # WT RBP backbone forward (strict float32; exact local-patch + SDPA runner when eval RBPFoundationEncoder1024)
    use_rbp_patch = (
        use_sync_prob
        and type(rbp_model) is RBPFoundationEncoder1024
        and (not rbp_model.training)
        and getattr(rbp_model, "seq_len", 1024) == 1024
    )
    rbp_runner: _RBP1024LocalPatchRunner | None = None
    if use_rbp_patch:
        rbp_runner = _RBP1024LocalPatchRunner(rbp_model, x1024_wt)
        emb_wt, rloc_wt, rwid_wt = rbp_runner.emb_wt, rbp_runner.rloc_wt, rbp_runner.rwid_wt
    else:
        emb_wt, rloc_wt, rwid_wt = rbp_model.extract_embedding(x1024_wt)
        rloc_wt, rwid_wt = rloc_wt.float(), rwid_wt.float()
    h1k_wt = emb_wt[:, :1280].float() if need_h1k else None

    def _run_fcis_legacy(x205: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        oc = fcis_model.forward(x205.float(), lib_ids=None)
        fc = oc["f_cis"].float()
        l206 = oc["logits_206"].float()
        lse_in = torch.logsumexp(l206[:, 77:127], dim=-1)
        lse_out = torch.logsumexp(torch.cat([l206[:, :77], l206[:, 127:]], dim=-1), dim=-1)
        fcb = (lse_in - lse_out).clamp(-16.118095, 16.118095)
        return fc, fcb

    def _run_chunked_205(run_fn, x205_in: torch.Tensor, chunk_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        fc_l, fcb_l = [], []
        for i0 in range(0, x205_in.size(0), chunk_size):
            fc_, fcb_ = run_fn(x205_in[i0 : i0 + chunk_size])
            fc_l.append(fc_.float())
            fcb_l.append(fcb_.float())
        return torch.cat(fc_l, dim=0), torch.cat(fcb_l, dim=0)

    # Shared padded static locus tensors (batch=1)
    vm16_1 = torch.zeros((1, 16), dtype=torch.bool, device=device)
    vm16_1[0, :K] = True
    ww16_1 = _pad_batch_16(torch.from_numpy(wui_w.astype(np.float32)).to(device).unsqueeze(0), K)
    geo16_1 = _pad_batch_16(torch.from_numpy(geo).to(device).unsqueeze(0), K)
    coords16_1 = _pad_batch_16(torch.tensor(pas_coords_5to3, dtype=torch.int64, device=device).unsqueeze(0), K)
    ds_refold_np = np.asarray(thermo.delta_s_refold_per_pas, dtype=np.float64)

    def _forward_causal_batch(
        m,
        fc_b: torch.Tensor,          # (B, K)
        fcb_b: torch.Tensor,         # (B, K)
        bio_b: torch.Tensor,         # (B, K, 8)
        h1k_b: torch.Tensor | None,  # (B, K, 1280) or None
        rloc_phi_b: torch.Tensor,    # (B, K, 126)
        rwid_phi_b: torch.Tensor,    # (B, K, 126)
        rloc_geo_b: torch.Tensor,    # (B, K, 126)
        rwid_geo_b: torch.Tensor,    # (B, K, 126)
        a_st: torch.Tensor | None,
        gl_st: torch.Tensor | None,
        include_h1kb: bool,
        chunk_size: int = 64,
    ) -> np.ndarray:
        """Batched strict-float32 forward through `ImmunoASOUnified` or legacy Phase 2/3 -> float64 `(B, K)` logits."""
        B = int(fc_b.size(0))
        use_h1k = bool(include_h1kb and getattr(m, "use_h1kb", True))
        supports_geo_rbp_split = hasattr(m, "geo_uses_rbp")
        out_logits = np.empty((B, K), dtype=np.float64)
        for i0 in range(0, B, chunk_size):
            i1 = min(B, i0 + chunk_size)
            cb = i1 - i0
            vm16 = vm16_1.expand(cb, -1)
            ww16 = ww16_1.expand(cb, -1)
            geo16 = geo16_1.expand(cb, -1, -1)
            coords16 = coords16_1.expand(cb, -1)
            h1k_arg = _pad_batch_16(h1k_b[i0:i1], K) if (use_h1k and h1k_b is not None) else None
            rl_phi_16 = _pad_batch_16(rloc_phi_b[i0:i1], K)
            rw_phi_16 = _pad_batch_16(rwid_phi_b[i0:i1], K)
            if supports_geo_rbp_split:
                base = m.compute_locus_base_terms(
                    _pad_batch_16(fc_b[i0:i1], K),
                    _pad_batch_16(fcb_b[i0:i1], K),
                    geo16,
                    _pad_batch_16(bio_b[i0:i1], K),
                    h1k_arg,
                    rl_phi_16,
                    rw_phi_16,
                    coords16,
                    vm16,
                    rbp_loc_geo=_pad_batch_16(rloc_geo_b[i0:i1], K),
                    rbp_wid_geo=_pad_batch_16(rwid_geo_b[i0:i1], K),
                )
            else:
                base = m.compute_locus_base_terms(
                    _pad_batch_16(fc_b[i0:i1], K),
                    _pad_batch_16(fcb_b[i0:i1], K),
                    geo16,
                    _pad_batch_16(bio_b[i0:i1], K),
                    h1k_arg,
                    rl_phi_16,
                    rw_phi_16,
                    coords16,
                    vm16,
                )
            a_arg = a_st.reshape(1, -1).expand(cb, -1).to(device) if a_st is not None else None
            gl_arg = gl_st.reshape(1).expand(cb).to(device) if gl_st is not None else None
            out = m.compose_state_logits(base, vm16, ww16, a_arg, gl_arg)
            out_logits[i0:i1] = out["logits"][:, :K].detach().cpu().numpy().astype(np.float64)
        return out_logits

    out_models: dict[str, Any] = {}
    top_evicted: list[tuple[str, float]] = []

    # ==========================================================================
    # PATH A (DEFAULT): Synchronized Genomic-Coordinate Probability-Space MC
    # ==========================================================================
    if use_sync_prob:
        M = int(mc_samples)
        # Fused C++17+OpenMP synchronized SplitMix64 draw + multi-PAS projection + one-hot + 8-dim bio
        proj = immunoaso_sync_mc_project_and_bio(
            seqs1024=seqs1024,
            pas_coords_1based=pas_coords_5to3,
            anchors70=anchors70,
            bio_wt=bio_wt_np,
            strand=strand,
            genomic_positions=genomic_positions,
            mc_samples=M,
            mc_seed=mc_seed,
            need_oh1024=True,
            need_oh205=True,
            need_oh240=(polya_model is not None),
        )
        bio_draws_np = proj["bio_draws"]  # (M, K, 8) float32
        aff1024: list[int] = proj["aff1024_ks"]
        aff205_ks: list[int] = proj["aff205_ks"]
        aff240_ks: list[int] = proj["aff240_ks"]
        oh1024_all = proj["oh1024_nlc"]
        oh205_all = proj["oh205_ncl"]
        oh240_all = proj["oh240_ncl"]
        spans1024_bounds: dict[int, tuple[int, int]] = proj["spans1024_bounds"]
        spans205_bounds: dict[int, tuple[int, int]] = proj["spans205_bounds"]

        # Allocate per-draw RBP tensors initialized to WT (unaffected PASs stay at WT with zero extra compute)
        rloc_draws = rloc_wt.unsqueeze(0).repeat(M, 1, 1)           # (M, K, 126)
        rwid_draws = rwid_wt.unsqueeze(0).repeat(M, 1, 1)           # (M, K, 126)
        h1k_draws = h1k_wt.unsqueeze(0).repeat(M, 1, 1) if (need_h1k and h1k_wt is not None) else None

        if aff1024 and oh1024_all is not None:
            for sl1024, k in enumerate(aff1024):
                x1024_k_dev = torch.from_numpy(oh1024_all[sl1024]).to(device)
                if rbp_runner is not None:
                    a_k, b_k = spans1024_bounds[k]
                    emb_k, rl_k, rw_k = rbp_runner.run_pas_mc(
                        k, x1024_k_dev, a_k, b_k, need_emb=need_h1k, chunk_size=32
                    )
                    if need_h1k and h1k_draws is not None and emb_k is not None:
                        h1k_draws[:, k, :] = emb_k
                    rloc_draws[:, k, :] = rl_k
                    rwid_draws[:, k, :] = rw_k
                else:
                    embs_l, rl_l, rw_l = [], [], []
                    for ci in range(0, M, 32):
                        e_, rl_, rw_ = rbp_model.extract_embedding(x1024_k_dev[ci : ci + 32])
                        if need_h1k:
                            embs_l.append(e_[:, :1280].float())
                        rl_l.append(rl_.float())
                        rw_l.append(rw_.float())
                    if need_h1k and h1k_draws is not None:
                        h1k_draws[:, k, :] = torch.cat(embs_l, dim=0)
                    rloc_draws[:, k, :] = torch.cat(rl_l, dim=0)
                    rwid_draws[:, k, :] = torch.cat(rw_l, dim=0)

        aff205_oh: dict[int, torch.Tensor] = {}
        if aff205_ks and oh205_all is not None:
            for sl205, k in enumerate(aff205_ks):
                aff205_oh[k] = torch.from_numpy(oh205_all[sl205]).to(device)

        aff240_oh: dict[int, torch.Tensor] = {}
        if aff240_ks and oh240_all is not None:
            for sl240, k in enumerate(aff240_ks):
                aff240_oh[k] = torch.from_numpy(oh240_all[sl240]).to(device)

        # Monotonic per-draw RBP eviction: strictly clamp <= WT so random draws never fabricate motifs
        rloc_wt_m = rloc_wt.unsqueeze(0).expand(M, -1, -1)
        rwid_wt_m = rwid_wt.unsqueeze(0).expand(M, -1, -1)
        rloc_evict_draws = torch.minimum(rloc_wt_m, rloc_draws)
        rwid_evict_draws = torch.minimum(rwid_wt_m, rwid_draws)

        # Occupancy-weighted non-negative evicted RBP summary at target PAS
        rloc_evict_mean = rloc_evict_draws.mean(dim=0)
        evict_drop = (
            float(thermo.theta_thermo) * (rloc_wt[target_pas_idx] - rloc_evict_mean[target_pas_idx])
        ).clamp_min(0.0).detach().cpu().numpy().astype(np.float64)
        if rbp_names is not None:
            for ri in np.argsort(-evict_drop)[:6]:
                if evict_drop[ri] > 1e-4:
                    top_evicted.append((rbp_names[int(ri)], round(float(evict_drop[ri]), 4)))

        bio_wt_t = torch.from_numpy(bio_wt_np).to(device).unsqueeze(0)     # (1, K, 8)
        bio_draws_t = torch.from_numpy(bio_draws_np).to(device)            # (M, K, 8)

        def _compute_sync_cis_draws(run_fn) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            fc_w, fcb_w = run_fn(x205_wt)
            fc_w, fcb_w = fc_w.float(), fcb_w.float()
            fc_d = fc_w.unsqueeze(0).repeat(M, 1)
            fcb_d = fcb_w.unsqueeze(0).repeat(M, 1)
            for k_aff, x_k in aff205_oh.items():
                fc_k, fcb_k = _run_chunked_205(run_fn, x_k)
                fc_d[:, k_aff] = fc_k
                fcb_d[:, k_aff] = fcb_k
            return fc_w, fcb_w, fc_d, fcb_d

        def _eval_causal_sync(
            m,
            fc_w: torch.Tensor,
            fcb_w: torch.Tensor,
            fc_d: torch.Tensor,
            fcb_d: torch.Tensor,
            a_st: torch.Tensor | None,
            gl_st: torch.Tensor | None,
            include_h1kb: bool,
        ) -> dict[str, dict[str, Any]]:
            use_h1k = bool(include_h1kb and getattr(m, "use_h1kb", True))
            if type(m) is ImmunoASOUnified and (not m.training):
                s_wt, s_m2_draws, s_m3_draws = _eval_unified_sync_fast(
                    m=m,
                    fc_w=fc_w,
                    fcb_w=fcb_w,
                    fc_d=fc_d,
                    fcb_d=fcb_d,
                    geo_np=geo,
                    bio_wt_np=bio_wt_np,
                    bio_draws_np=bio_draws_np,
                    rloc_wt=rloc_wt,
                    rwid_wt=rwid_wt,
                    rloc_evict_draws=rloc_evict_draws,
                    rwid_evict_draws=rwid_evict_draws,
                    pas_coords_5to3=pas_coords_5to3,
                    a_st=a_st,
                    gl_st=gl_st,
                    has_aff=bool(aff1024),
                    device=device,
                )
            else:
                h1k_w_1 = h1k_wt.unsqueeze(0) if (use_h1k and h1k_wt is not None) else None
                h1k_w_m = h1k_wt.unsqueeze(0).expand(M, -1, -1) if (use_h1k and h1k_wt is not None) else None

                # 1. Exact WT forward
                s_wt = _forward_causal_batch(
                    m,
                    fc_w.unsqueeze(0),
                    fcb_w.unsqueeze(0),
                    bio_wt_t,
                    h1k_w_1,
                    rloc_wt.unsqueeze(0),
                    rwid_wt.unsqueeze(0),
                    rloc_wt.unsqueeze(0),
                    rwid_wt.unsqueeze(0),
                    a_st,
                    gl_st,
                    include_h1kb=use_h1k,
                )[0]

                # 2. Bound M2 & M3 draws (fast-path to WT when no PAS window intersects active arms)
                if not aff1024:
                    s_m2_draws = s_wt[None, :]
                    s_m3_draws = s_wt[None, :]
                else:
                    # Bound M2 draws (cis + bio occluded, WT RBP in BOTH term2_geo and phi_rbp)
                    s_m2_draws = _forward_causal_batch(
                        m,
                        fc_d,
                        fcb_d,
                        bio_draws_t,
                        h1k_w_m,
                        rloc_wt_m,
                        rwid_wt_m,
                        rloc_wt_m,
                        rwid_wt_m,
                        a_st,
                        gl_st,
                        include_h1kb=use_h1k,
                    )

                    # Bound M3 draws (`M3_monotonic_evict_phi_only`):
                    # EXACT same cis + bio draws as M2; WT RBP frozen in term2_geo;
                    # monotonic `min(wt, draw)` RBP eviction applied strictly to phi_rbp (term3_base + term3_state)
                    s_m3_draws = _forward_causal_batch(
                        m,
                        fc_d,
                        fcb_d,
                        bio_draws_t,
                        h1k_w_m,
                        rloc_evict_draws,
                        rwid_evict_draws,
                        rloc_wt_m,
                        rwid_wt_m,
                        a_st,
                        gl_st,
                        include_h1kb=use_h1k,
                    )

            m0_res, m1_res, m2_res = _summarize_prob_space_mix_multi(
                s_wt,
                s_m2_draws,
                wui_w,
                target_pas_idx,
                [theta_raw, thermo.theta_seq_only, thermo.theta_thermo],
                is_cis_only=False,
            )
            m3_res = summarize_prob_space_mix(
                s_wt, s_m3_draws, wui_w, target_pas_idx, thermo.theta_thermo, is_cis_only=False
            )
            m3_sym_res = summarize_prob_space_mix(
                s_wt,
                s_m3_draws + ds_refold_np[None, :],
                wui_w,
                target_pas_idx,
                thermo.theta_thermo,
                is_cis_only=False,
            )

            res: dict[str, dict[str, Any]] = {
                "M0_raw_seq_mask": m0_res,
                "M1_duplex_weighted_mask": m1_res,
                "M2_thermo_opening": m2_res,
                "M3_monotonic_evict_phi_only": m3_res,
                # Backward-compatible alias for downstream scripts expecting the Wave-3 key name
                "M3_pure_neural_rbp_evict": dict(m3_res),
                "M2_thermo_opening_plus_sym_ds_refold": summarize_prob_space_mix(
                    s_wt,
                    s_m2_draws + ds_refold_np[None, :],
                    wui_w,
                    target_pas_idx,
                    thermo.theta_thermo,
                    is_cis_only=False,
                ),
                "M3_monotonic_evict_phi_only_plus_sym_ds_refold": m3_sym_res,
                "M3_pure_neural_rbp_evict_plus_sym_ds_refold": dict(m3_sym_res),
            }

            if use_h1k and h1k_draws is not None:
                s_m3b_draws = _forward_causal_batch(
                    m,
                    fc_d,
                    fcb_d,
                    bio_draws_t,
                    h1k_draws,
                    rloc_evict_draws,
                    rwid_evict_draws,
                    rloc_wt_m,
                    rwid_wt_m,
                    a_st,
                    gl_st,
                    include_h1kb=True,
                )
                res["M3b_plus_masked_h1kb"] = summarize_prob_space_mix(
                    s_wt, s_m3b_draws, wui_w, target_pas_idx, thermo.theta_thermo, is_cis_only=False
                )
                res["M3b_plus_masked_h1kb_plus_sym_ds_refold"] = summarize_prob_space_mix(
                    s_wt,
                    s_m3b_draws + ds_refold_np[None, :],
                    wui_w,
                    target_pas_idx,
                    thermo.theta_thermo,
                    is_cis_only=False,
                )
            return res

        def _populate_cis_sync(prefix: str, s_wt_np: np.ndarray, s_draws_np: np.ndarray) -> None:
            seq_res, th_res = _summarize_prob_space_mix_multi(
                s_wt_np,
                s_draws_np,
                wui_w,
                target_pas_idx,
                [thermo.theta_seq_only, thermo.theta_thermo],
                is_cis_only=True,
            )
            out_models[f"{prefix}_seq_mask"] = seq_res
            out_models[f"{prefix}_thermo"] = th_res
            out_models[f"{prefix}_thermo_plus_sym_ds_refold"] = summarize_prob_space_mix(
                s_wt_np,
                s_draws_np + ds_refold_np[None, :],
                wui_w,
                target_pas_idx,
                thermo.theta_thermo,
                is_cis_only=True,
            )

        if unified_model is not None:
            use_cis_fast = (
                type(unified_model) is ImmunoASOUnified
                and (not unified_model.training)
                and isinstance(unified_model.cis_encoder, CisEncoderV2)
            )
            if use_cis_fast:
                cis_runner = _CisV2LocalPatchRunner(
                    unified_model.cis_encoder, x205_wt, d0=float(cis_cal_d0_80_110)
                )
                u_fc_w, u_fcb_w, u_cal_w = cis_runner.fc_wt, cis_runner.fcb_wt, cis_runner.cal_wt
                u_fc_d = u_fc_w.unsqueeze(0).repeat(M, 1)
                u_fcb_d = u_fcb_w.unsqueeze(0).repeat(M, 1)
                u_cal_d = np.repeat(u_cal_w[None, :], M, axis=0)
                for k_aff, x_k in aff205_oh.items():
                    a205_k, b205_k = spans205_bounds[k_aff]
                    fc_k, fcb_k, cal_k = cis_runner.run_pas_mc(k_aff, x_k, a205_k, b205_k, chunk_size=32)
                    u_fc_d[:, k_aff] = fc_k
                    u_fcb_d[:, k_aff] = fcb_k
                    u_cal_d[:, k_aff] = cal_k
                _populate_cis_sync(
                    "immunoaso_cis_only",
                    u_fc_w.detach().cpu().numpy().astype(np.float64),
                    u_fc_d.detach().cpu().numpy().astype(np.float64),
                )
                _populate_cis_sync("immunoaso_cis_band80_110_d0cal", u_cal_w, u_cal_d)
            else:
                u_fc_w, u_fcb_w, u_fc_d, u_fcb_d = _compute_sync_cis_draws(unified_model.encode_cis_205)
                _populate_cis_sync(
                    "immunoaso_cis_only",
                    u_fc_w.detach().cpu().numpy().astype(np.float64),
                    u_fc_d.detach().cpu().numpy().astype(np.float64),
                )
                if hasattr(unified_model, "score_cis_band_calibrated"):
                    u_cal_w = (
                        unified_model.score_cis_band_calibrated(
                            x205_wt, band=(80, 110), d0=float(cis_cal_d0_80_110), clip_val=16.118095
                        )
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    u_cal_d = np.repeat(u_cal_w[None, :], M, axis=0)
                    for k_aff, x_k in aff205_oh.items():
                        cal_l = []
                        for ci in range(0, M, 64):
                            cal_l.append(
                                unified_model.score_cis_band_calibrated(
                                    x_k[ci : ci + 64],
                                    band=(80, 110),
                                    d0=float(cis_cal_d0_80_110),
                                    clip_val=16.118095,
                                )
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float64)
                            )
                        u_cal_d[:, k_aff] = np.concatenate(cal_l, axis=0)
                    _populate_cis_sync("immunoaso_cis_band80_110_d0cal", u_cal_w, u_cal_d)
            out_models["immunoaso_unified"] = _eval_causal_sync(
                unified_model,
                u_fc_w,
                u_fcb_w,
                u_fc_d,
                u_fcb_d,
                state_a_unified,
                state_gl_unified,
                include_h1kb=False,
            )

        if fcis_model is not None:
            l_fc_w, l_fcb_w, l_fc_d, l_fcb_d = _compute_sync_cis_draws(_run_fcis_legacy)
            _populate_cis_sync(
                "phase1_fcis",
                l_fc_w.detach().cpu().numpy().astype(np.float64),
                l_fc_d.detach().cpu().numpy().astype(np.float64),
            )
            if p2_model is not None:
                out_models["phase2_causal_apa_v2"] = _eval_causal_sync(
                    p2_model,
                    l_fc_w,
                    l_fcb_w,
                    l_fc_d,
                    l_fcb_d,
                    state_a_p2,
                    state_gl_p2,
                    include_h1kb=True,
                )
            if p3_model is not None:
                out_models["phase3_causal_apa_v2"] = _eval_causal_sync(
                    p3_model,
                    l_fc_w,
                    l_fcb_w,
                    l_fc_d,
                    l_fcb_d,
                    state_a_p3,
                    state_gl_p3,
                    include_h1kb=True,
                )

        if ap2_model is not None:
            l206_wt = ap2_model.forward_logits_206(x205_wt.unsqueeze(2)).float()
            ap2_80_wt = _ap2_band_logodds_f64(l206_wt, 80, 110)
            ap2_77_wt = _ap2_band_logodds_f64(l206_wt, 77, 127)
            ap2_80_draws = np.repeat(ap2_80_wt[None, :], M, axis=0)
            ap2_77_draws = np.repeat(ap2_77_wt[None, :], M, axis=0)
            for k_aff, x_k in aff205_oh.items():
                l80_l, l77_l = [], []
                for ci in range(0, M, 64):
                    l_b = ap2_model.forward_logits_206(x_k[ci : ci + 64].unsqueeze(2)).float()
                    l80_l.append(_ap2_band_logodds_f64(l_b, 80, 110))
                    l77_l.append(_ap2_band_logodds_f64(l_b, 77, 127))
                ap2_80_draws[:, k_aff] = np.concatenate(l80_l, axis=0)
                ap2_77_draws[:, k_aff] = np.concatenate(l77_l, axis=0)
            _populate_cis_sync("aparent2_official_80_110", ap2_80_wt, ap2_80_draws)
            _populate_cis_sync("aparent2_wide_77_127", ap2_77_wt, ap2_77_draws)

        if polya_model is not None:
            oh240_wt_np = seqs_to_onehot_ncl_batch(seqs240)
            x240_wt = torch.from_numpy(oh240_wt_np).to(device)
            ps_wt = polya_model(x240_wt).float().detach().cpu().numpy().astype(np.float64)
            ps_draws = np.repeat(ps_wt[None, :], M, axis=0)
            for k_aff, x_k in aff240_oh.items():
                ps_l = []
                for ci in range(0, M, 64):
                    ps_l.append(polya_model(x_k[ci : ci + 64]).float().detach().cpu().numpy().astype(np.float64))
                ps_draws[:, k_aff] = np.concatenate(ps_l, axis=0)
            _populate_cis_sync("polyastrength", ps_wt, ps_draws)

    # ==========================================================================
    # PATH B (AUDIT / LEGACY): Pre-Nonlinear Feature Averaging or Deterministic Mask
    # ==========================================================================
    else:
        def _build_masked_oh(seqs: list[str], span_lists: list[list[tuple[int, int]]], theta: float) -> torch.Tensor:
            arr = seqs_to_onehot_ncl_batch(seqs)
            if theta > 0.0:
                for k, sp_l in enumerate(span_lists):
                    for a, b in sp_l:
                        if mask_mode == "unif025":
                            arr[k, :, a:b] = (1.0 - theta) * arr[k, :, a:b] + (theta * 0.25)
                        else:
                            arr[k, :, a:b] *= (1.0 - theta)
            return torch.from_numpy(arr).to(device)

        def _legacy_mc_random_batches(
            wt_np: np.ndarray,
            span_lists: list[list[tuple[int, int]]],
            seed_offset: int,
            base_seqs: list[str] | None = None,
        ) -> tuple[list[int], torch.Tensor | None, list[str] | None]:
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

        def _compute_legacy_cis_ladder(run_fn, x205_mc_in, aff205_in, x205_m0_in, x205_m1_in, x205_m2_in):
            fc_w, fcb_w = run_fn(x205_wt)
            fc_w, fcb_w = fc_w.float(), fcb_w.float()
            if is_mc_mode:
                fc_o, fcb_o = fc_w.clone(), fcb_w.clone()
                if x205_mc_in is not None:
                    fc_b, fcb_b = _run_chunked_205(run_fn, x205_mc_in)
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

        x205_mc = None
        aff205: list[int] = []
        x205_m0 = x205_m1 = x205_m2 = None

        if is_mc_mode:
            aff205, x205_mc, _ = _legacy_mc_random_batches(oh205_wt_np, spans205, seed_offset=205)
            aff1024, x1024_mc, mc_seqs1024 = _legacy_mc_random_batches(
                oh1024_wt_np, spans1024, seed_offset=1024, base_seqs=seqs1024
            )
            h1k_occ = h1k_wt.clone() if (need_h1k and h1k_wt is not None) else None
            rloc_occ, rwid_occ = rloc_wt.clone(), rwid_wt.clone()
            bio_occ_np = bio_wt_np.copy()
            if x1024_mc is not None and mc_seqs1024 is not None:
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

            h1k_m2 = (
                ((1.0 - thermo.theta_thermo) * h1k_wt + thermo.theta_thermo * h1k_occ)
                if (need_h1k and h1k_wt is not None and h1k_occ is not None)
                else None
            )
            rloc_m2_raw = (1.0 - thermo.theta_thermo) * rloc_wt + thermo.theta_thermo * rloc_occ
            rwid_m2_raw = (1.0 - thermo.theta_thermo) * rwid_wt + thermo.theta_thermo * rwid_occ
        else:
            if mask_mode == "zero":
                bio_occ_np = bio_wt_np.copy()
                for k, sp_l in enumerate(spans1024):
                    if sp_l:
                        chars = list(seqs1024[k])
                        for a, b in sp_l:
                            chars[a:b] = ["N"] * (b - a)
                        b_n, _ = compute_bio_from_seq1024("".join(chars))
                        bio_occ_np[k] = b_n
            else:
                aff1024_b, _, mc_seqs1024_b = _legacy_mc_random_batches(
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

        rloc_evict_mono = torch.minimum(rloc_wt, rloc_m2_raw)
        rwid_evict_mono = torch.minimum(rwid_wt, rwid_m2_raw)

        evict_drop = (rloc_wt[target_pas_idx] - rloc_evict_mono[target_pas_idx]).clamp_min(0.0).detach().cpu().numpy().astype(np.float64)
        if rbp_names is not None:
            for ri in np.argsort(-evict_drop)[:6]:
                if evict_drop[ri] > 1e-4:
                    top_evicted.append((rbp_names[int(ri)], round(float(evict_drop[ri]), 4)))

        unified_cis_ladder = (
            _compute_legacy_cis_ladder(unified_model.encode_cis_205, x205_mc, aff205, x205_m0, x205_m1, x205_m2)
            if unified_model is not None
            else None
        )
        legacy_cis_ladder = (
            _compute_legacy_cis_ladder(_run_fcis_legacy, x205_mc, aff205, x205_m0, x205_m1, x205_m2)
            if fcis_model is not None
            else None
        )

        def _eval_causal_legacy(m, cis_ladder, a_st, gl_st, include_h1kb: bool) -> dict[str, dict[str, Any]]:
            fc_w, fcb_w, fc_0, fcb_0, fc_1, fcb_1, fc_2, fcb_2 = cis_ladder
            use_h1k = bool(include_h1kb and getattr(m, "use_h1kb", True))
            h1k_base = h1k_wt if use_h1k else None

            def _run_one(fc, fcb, bio_np: np.ndarray, h1k, rloc_phi, rwid_phi, rloc_geo, rwid_geo, add_refold: bool) -> np.ndarray:
                s = _forward_causal_batch(
                    m,
                    fc.unsqueeze(0),
                    fcb.unsqueeze(0),
                    torch.from_numpy(bio_np).to(device).unsqueeze(0),
                    h1k.unsqueeze(0) if (use_h1k and h1k is not None) else None,
                    rloc_phi.unsqueeze(0),
                    rwid_phi.unsqueeze(0),
                    rloc_geo.unsqueeze(0),
                    rwid_geo.unsqueeze(0),
                    a_st,
                    gl_st,
                    include_h1kb=use_h1k,
                )[0]
                if add_refold:
                    s = s + ds_refold_np
                return s

            s_wt = _run_one(fc_w, fcb_w, bio_wt_np, h1k_base, rloc_wt, rwid_wt, rloc_wt, rwid_wt, False)
            modes_s: dict[str, np.ndarray] = {
                "M0_raw_seq_mask": _run_one(fc_0, fcb_0, bio_m0_np, h1k_base, rloc_wt, rwid_wt, rloc_wt, rwid_wt, False),
                "M1_duplex_weighted_mask": _run_one(fc_1, fcb_1, bio_m1_np, h1k_base, rloc_wt, rwid_wt, rloc_wt, rwid_wt, False),
                "M2_thermo_opening": _run_one(fc_2, fcb_2, bio_m2_np, h1k_base, rloc_wt, rwid_wt, rloc_wt, rwid_wt, False),
                "M3_monotonic_evict_phi_only": _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_base, rloc_evict_mono, rwid_evict_mono, rloc_wt, rwid_wt, False
                ),
                "M3_pure_neural_rbp_evict": _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_base, rloc_m2_raw, rwid_m2_raw, rloc_m2_raw, rwid_m2_raw, False
                ),
                "M2_thermo_opening_plus_sym_ds_refold": _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_base, rloc_wt, rwid_wt, rloc_wt, rwid_wt, True
                ),
                "M3_monotonic_evict_phi_only_plus_sym_ds_refold": _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_base, rloc_evict_mono, rwid_evict_mono, rloc_wt, rwid_wt, True
                ),
                "M3_pure_neural_rbp_evict_plus_sym_ds_refold": _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_base, rloc_m2_raw, rwid_m2_raw, rloc_m2_raw, rwid_m2_raw, True
                ),
            }
            if use_h1k and h1k_m2 is not None:
                modes_s["M3b_plus_masked_h1kb"] = _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_m2, rloc_m2_raw, rwid_m2_raw, rloc_m2_raw, rwid_m2_raw, False
                )
                modes_s["M3b_plus_masked_h1kb_plus_sym_ds_refold"] = _run_one(
                    fc_2, fcb_2, bio_m2_np, h1k_m2, rloc_m2_raw, rwid_m2_raw, rloc_m2_raw, rwid_m2_raw, True
                )
            # In legacy pre-nonlinear mode, theta is already folded into the averaged inputs so mix with theta=1.0
            return {
                mname: summarize_prob_space_mix(s_wt, s_a[None, :], wui_w, target_pas_idx, 1.0, is_cis_only=False)
                for mname, s_a in modes_s.items()
            }

        def _score_cis_legacy(s_wt_np: np.ndarray, s_aso_np: np.ndarray) -> dict[str, Any]:
            return summarize_prob_space_mix(
                s_wt_np, np.asarray(s_aso_np, dtype=np.float64)[None, :], wui_w, target_pas_idx, 1.0, is_cis_only=True
            )

        if unified_model is not None and unified_cis_ladder is not None:
            u_fc_wt_np = unified_cis_ladder[0].detach().cpu().numpy().astype(np.float64)
            u_fc_m1_np = unified_cis_ladder[4].detach().cpu().numpy().astype(np.float64)
            u_fc_m2_np = unified_cis_ladder[6].detach().cpu().numpy().astype(np.float64)
            out_models["immunoaso_cis_only_seq_mask"] = _score_cis_legacy(u_fc_wt_np, u_fc_m1_np)
            out_models["immunoaso_cis_only_thermo"] = _score_cis_legacy(u_fc_wt_np, u_fc_m2_np)
            out_models["immunoaso_cis_only_thermo_plus_sym_ds_refold"] = _score_cis_legacy(
                u_fc_wt_np, u_fc_m2_np + ds_refold_np
            )
            out_models["immunoaso_unified"] = _eval_causal_legacy(
                unified_model, unified_cis_ladder, state_a_unified, state_gl_unified, include_h1kb=False
            )

        if fcis_model is not None and legacy_cis_ladder is not None:
            fc_wt_np = legacy_cis_ladder[0].detach().cpu().numpy().astype(np.float64)
            fc_m1_np = legacy_cis_ladder[4].detach().cpu().numpy().astype(np.float64)
            fc_m2_np = legacy_cis_ladder[6].detach().cpu().numpy().astype(np.float64)
            out_models["phase1_fcis_seq_mask"] = _score_cis_legacy(fc_wt_np, fc_m1_np)
            out_models["phase1_fcis_thermo"] = _score_cis_legacy(fc_wt_np, fc_m2_np)
            out_models["phase1_fcis_thermo_plus_sym_ds_refold"] = _score_cis_legacy(
                fc_wt_np, fc_m2_np + ds_refold_np
            )
            if p2_model is not None:
                out_models["phase2_causal_apa_v2"] = _eval_causal_legacy(
                    p2_model, legacy_cis_ladder, state_a_p2, state_gl_p2, include_h1kb=True
                )
            if p3_model is not None:
                out_models["phase3_causal_apa_v2"] = _eval_causal_legacy(
                    p3_model, legacy_cis_ladder, state_a_p3, state_gl_p3, include_h1kb=True
                )

        if ap2_model is not None:
            l206_wt = ap2_model.forward_logits_206(x205_wt.unsqueeze(2)).float()
            ap2_80_wt = _ap2_band_logodds_f64(l206_wt, 80, 110)
            ap2_77_wt = _ap2_band_logodds_f64(l206_wt, 77, 127)
            if is_mc_mode:
                ap2_80_occ, ap2_77_occ = ap2_80_wt.copy(), ap2_77_wt.copy()
                if x205_mc is not None:
                    l80_l, l77_l = [], []
                    for ci in range(0, x205_mc.size(0), 64):
                        l_b = ap2_model.forward_logits_206(x205_mc[ci : ci + 64].unsqueeze(2)).float()
                        l80_l.append(_ap2_band_logodds_f64(l_b, 80, 110))
                        l77_l.append(_ap2_band_logodds_f64(l_b, 77, 127))
                    v80 = np.concatenate(l80_l, axis=0).reshape(len(aff205), mc_samples).mean(axis=1)
                    v77 = np.concatenate(l77_l, axis=0).reshape(len(aff205), mc_samples).mean(axis=1)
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
                ap2_80_m1 = _ap2_band_logodds_f64(l206_m1, 80, 110)
                ap2_80_m2 = _ap2_band_logodds_f64(l206_m2, 80, 110)
                ap2_77_m1 = _ap2_band_logodds_f64(l206_m1, 77, 127)
                ap2_77_m2 = _ap2_band_logodds_f64(l206_m2, 77, 127)
            out_models["aparent2_official_80_110_seq_mask"] = _score_cis_legacy(ap2_80_wt, ap2_80_m1)
            out_models["aparent2_official_80_110_thermo"] = _score_cis_legacy(ap2_80_wt, ap2_80_m2)
            out_models["aparent2_official_80_110_thermo_plus_sym_ds_refold"] = _score_cis_legacy(
                ap2_80_wt, ap2_80_m2 + ds_refold_np
            )
            out_models["aparent2_wide_77_127_seq_mask"] = _score_cis_legacy(ap2_77_wt, ap2_77_m1)
            out_models["aparent2_wide_77_127_thermo"] = _score_cis_legacy(ap2_77_wt, ap2_77_m2)
            out_models["aparent2_wide_77_127_thermo_plus_sym_ds_refold"] = _score_cis_legacy(
                ap2_77_wt, ap2_77_m2 + ds_refold_np
            )

        if polya_model is not None:
            oh240_wt_np = seqs_to_onehot_ncl_batch(seqs240)
            x240_wt = torch.from_numpy(oh240_wt_np).to(device)
            ps_wt = polya_model(x240_wt).float().detach().cpu().numpy().astype(np.float64)
            if is_mc_mode:
                aff240, x240_mc, _ = _legacy_mc_random_batches(oh240_wt_np, spans240, seed_offset=240)
                ps_occ = ps_wt.copy()
                if x240_mc is not None:
                    ps_l = []
                    for ci in range(0, x240_mc.size(0), 64):
                        ps_l.append(polya_model(x240_mc[ci : ci + 64]).float().detach().cpu().numpy().astype(np.float64))
                    ps_b = np.concatenate(ps_l, axis=0).reshape(len(aff240), mc_samples).mean(axis=1)
                    for j, k in enumerate(aff240):
                        ps_occ[k] = ps_b[j]
                ps_m1 = (1.0 - thermo.theta_seq_only) * ps_wt + thermo.theta_seq_only * ps_occ
                ps_m2 = (1.0 - thermo.theta_thermo) * ps_wt + thermo.theta_thermo * ps_occ
            else:
                x240_m1 = _build_masked_oh(seqs240, spans240, thermo.theta_seq_only)
                x240_m2 = _build_masked_oh(seqs240, spans240, thermo.theta_thermo)
                ps_m1 = polya_model(x240_m1).float().detach().cpu().numpy().astype(np.float64)
                ps_m2 = polya_model(x240_m2).float().detach().cpu().numpy().astype(np.float64)
            out_models["polyastrength_seq_mask"] = _score_cis_legacy(ps_wt, ps_m1)
            out_models["polyastrength_thermo"] = _score_cis_legacy(ps_wt, ps_m2)
            out_models["polyastrength_thermo_plus_sym_ds_refold"] = _score_cis_legacy(
                ps_wt, ps_m2 + ds_refold_np
            )

    return {
        "mask_mode": mask_mode,
        "simulator_mode": simulator_mode if is_mc_mode else mask_mode,
        "mc_samples": int(mc_samples) if is_mc_mode else 0,
        "m3_protocol": "M3_monotonic_evict_phi_only",
        "is_single_pas": bool(K == 1),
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
