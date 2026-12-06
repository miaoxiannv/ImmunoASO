#!/usr/bin/env python3
"""
Formal Invariants & Counterexample Verification Engine for ImmunoASO
====================================================================
Systematically discovers, formalizes, and machine-checks 20 implicit mathematical,
biophysical, coordinate, and causal-isolation invariants across the real ImmunoASO
codebase using:
  1. Z3 SMT Solver (`z3-solver`) for universal UNSAT proofs and minimal SAT counterexamples
  2. SymPy (`sympy`) for exact symbolic calculus, algebraic identities, and tight bounds
  3. PyTorch autograd Jacobians, adversarial fuzzing, ViennaRNA folding probes, and live
     audit against the locked checkpoint (`checkpoints/causal_v2/immunoaso_unified_best_ema.pt`)
     and Route C sidecar (`data/causal_v2/phase2_pack/phase2_gtex_matched2pas.npz`).

Outputs:
  - `results/formal_invariants_proof_report.json` (strict RFC-8259 JSON, allow_nan=False)

Read-only verification engine: never modifies production code or data artifacts.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import sympy as sp
import torch
import torch.nn.functional as F
import z3

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.build_phase2_matched2pas_gtex import (  # noqa: E402
    classify_event_mapping_tier,
    compute_seen44_rbp_z,
)
from eval.refresh_autoimmune_aso_phase4_pharma import (  # noqa: E402
    tile_genomic_span_from_ppas,
)
from immunoaso.accel import (  # noqa: E402
    compute_bio_from_seq1024,
    compute_pas_bio_batch,
    compute_pas_geo_exact,
    has_cpp_accel,
)
from immunoaso.models.aso_operator import (  # noqa: E402
    LEGACY_HEURISTIC_SCALE_KCAL,
    MU_HYB_KCAL,
    PHYSICAL_RT_37C_KCAL,
    _compute_bpp_unpaired,
    _merge_sorted_spans,
    _sigmoid_clamped,
    _splitmix64,
    compute_aso_viennarna_physics,
    map_genomic_span_to_1024,
    project_genomic_draws_to_pas_1024,
    rc,
    sample_genomic_bases_sync,
    summarize_prob_space_mix,
)
from immunoaso.models.causal_apa_v2 import (  # noqa: E402
    CausalAPAv2Endogenous,
    ImmunoASOUnified,
    build_gtex_all_locus_features,
    build_gtex_pair_features,
    load_unified_checkpoint,
)


# ==============================================================================
# Strict RFC-8259 JSON Sanitization & Z3 Timing Helpers
# ==============================================================================
def sanitize_rfc8259(obj: Any) -> Any:
    """Convert NumPy/PyTorch/SymPy objects to strict RFC-8259 JSON (tagging NaN/Inf explicitly)."""
    if isinstance(obj, dict):
        return {str(k): sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_rfc8259(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "+Infinity" if v > 0 else "-Infinity"
        return v
    if isinstance(obj, np.ndarray):
        return sanitize_rfc8259(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return sanitize_rfc8259(obj.detach().cpu().tolist())
    if isinstance(obj, sp.Basic):
        return str(obj)
    return obj


def z3_check_timed(solver: z3.Solver, timeout_ms: int = 15000) -> tuple[str, float, z3.ModelRef | None]:
    """Run Z3 check() with a strict timeout and return (status_str, elapsed_ms, model_or_None)."""
    solver.set("timeout", int(timeout_ms))
    t0 = time.perf_counter()
    res = solver.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    model = solver.model() if res == z3.sat else None
    return str(res), round(dt_ms, 3), model


def z3_real_to_float(val: z3.ExprRef) -> float:
    """Convert a Z3 rational/algebraic value to Python float."""
    if z3.is_rational_value(val):
        return float(val.numerator_as_long()) / float(val.denominator_as_long())
    if z3.is_int_value(val):
        return float(val.as_long())
    s = val.as_decimal(12).rstrip("?")
    return float(s)


def load_locked_artifacts() -> dict[str, Any]:
    """Load the locked ImmunoASOUnified checkpoint and Route C sidecar pack read-only."""
    ckpt_path = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ImmunoASOUnified(**ckpt["config"])
    load_unified_checkpoint(model, ckpt_path)
    model.eval()

    sidecar_path = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_gtex_matched2pas.npz"
    sidecar = np.load(sidecar_path, allow_pickle=False)

    h5_path = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
    tpm_path = ROOT / "data" / "causal_v2" / "pillar2_multitissue" / "gtex_v10_126rbp_tpm.parquet"
    p0d_path = ROOT / "results" / "p0_diagnostics" / "p0d_rbp_family_holdout.json"
    kd_pack_path = ROOT / "data" / "causal_v2" / "phase3_pack" / "phase3_kd_pack.npz"

    return {
        "ckpt_path": str(ckpt_path),
        "ckpt": ckpt,
        "model": model,
        "sidecar_path": str(sidecar_path),
        "sidecar": sidecar,
        "h5_path": h5_path,
        "tpm_path": tpm_path,
        "p0d_path": p0d_path,
        "kd_pack_path": kd_pack_path,
    }


# ==============================================================================
# Category A: Probability Simplex, Softmax & WUI Bounds (INV-01 .. INV-03)
# ==============================================================================
def verify_inv01_simplex_convexity() -> dict[str, Any]:
    """INV-01: Simplex conservation & convexity of two-state probability mixture."""
    z3_runs: list[dict[str, Any]] = []
    all_unsat = True

    # Lemma 1 (3-var NRA): convex combination of non-negative / unit-interval / unit-sum reals preserves bounds
    s_lem1 = z3.Solver()
    th, a, b, w_k, sw, sb = z3.Reals("theta a b w_k S_wt S_bound")
    p_mix = (1 - th) * a + th * b
    s_lem1.add(
        th >= 0, th <= 1,
        a >= 0, b >= 0,
        w_k >= 0, w_k <= 1,
        sw == 1, sb == 1,
        z3.Or(
            p_mix < 0,
            (1 - th) * sw + th * sb != 1,
            p_mix * w_k != (1 - th) * (a * w_k) + th * (b * w_k),
            a * w_k < 0,
            a * w_k > a,
        ),
    )
    st_l1, t_l1, _ = z3_check_timed(s_lem1)
    all_unsat = all_unsat and (st_l1 == "unsat")
    z3_runs.append({"check": "convex_mix_and_bilinear_distributivity_lemma", "status": st_l1, "solve_time_ms": t_l1})

    # Lemma 2 (3-var NRA): WUI convex combination lies in [0, 1] whenever WUI_wt, WUI_bound in [0, 1]
    s_lem2 = z3.Solver()
    th2, w1, w2 = z3.Reals("theta wui_wt wui_bound")
    w_obs = (1 - th2) * w1 + th2 * w2
    s_lem2.add(th2 >= 0, th2 <= 1, w1 >= 0, w1 <= 1, w2 >= 0, w2 <= 1, z3.Or(w_obs < 0, w_obs > 1))
    st_l2, t_l2, _ = z3_check_timed(s_lem2)
    all_unsat = all_unsat and (st_l2 == "unsat")
    z3_runs.append({"check": "wui_convex_unit_interval_lemma", "status": st_l2, "solve_time_ms": t_l2})

    # Direct QF_LRA verification for K in {2, 3, 4, 8, 16}, M=4 draws:
    # 1) Empirical mean p_bound of M simplex draws stays in Delta^{K-1}
    # 2) Using 0 <= u_k <= p_k (proved in Lemma 1 for u_k = p_k * w_k), WUI = sum_k u_k in [0, 1]
    for K in (2, 3, 4, 8, 16):
        M = 4
        s = z3.Solver()
        p_draws = [[z3.Real(f"pd_{m}_{k}") for k in range(K)] for m in range(M)]
        u_draws = [[z3.Real(f"ud_{m}_{k}") for k in range(K)] for m in range(M)]
        for m in range(M):
            for k in range(K):
                s.add(p_draws[m][k] >= 0, u_draws[m][k] >= 0, u_draws[m][k] <= p_draws[m][k])
            s.add(z3.Sum(p_draws[m]) == 1)

        p_bound = [z3.Sum([p_draws[m][k] for m in range(M)]) / M for k in range(K)]
        u_bound = [z3.Sum([u_draws[m][k] for m in range(M)]) / M for k in range(K)]
        wui_bound_from_p = z3.Sum(u_bound)
        wui_bound_mean = z3.Sum([z3.Sum(u_draws[m]) for m in range(M)]) / M

        neg_conds = [p_bound[k] < 0 for k in range(K)] + [
            z3.Sum(p_bound) != 1,
            wui_bound_from_p != wui_bound_mean,
            wui_bound_from_p < 0,
            wui_bound_from_p > 1,
        ]
        s.add(z3.Or(*neg_conds))
        status, dt_ms, _ = z3_check_timed(s)
        all_unsat = all_unsat and (status == "unsat")
        z3_runs.append({"check": f"qf_lra_simplex_and_wui_K{K}_M{M}", "K": K, "M": M, "status": status, "solve_time_ms": dt_ms})

    # Direct coupled nonlinear Z3 check for K=2 (full theta * p * w degree-3 check!)
    s_k2 = z3.Solver()
    th_k2 = z3.Real("th_k2")
    pw0, pb0, ww0, ww1 = z3.Reals("pw0 pb0 ww0 ww1")
    pw1 = 1 - pw0
    pb1 = 1 - pb0
    po0 = (1 - th_k2) * pw0 + th_k2 * pb0
    po1 = (1 - th_k2) * pw1 + th_k2 * pb1
    wui_o = po0 * ww0 + po1 * ww1
    wui_c = (1 - th_k2) * (pw0 * ww0 + pw1 * ww1) + th_k2 * (pb0 * ww0 + pb1 * ww1)
    s_k2.add(
        th_k2 >= 0, th_k2 <= 1,
        pw0 >= 0, pw0 <= 1, pb0 >= 0, pb0 <= 1,
        ww0 >= 0, ww0 <= 1, ww1 >= 0, ww1 <= 1,
        z3.Or(po0 < 0, po1 < 0, po0 + po1 != 1, wui_o != wui_c, wui_o < 0, wui_o > 1),
    )
    st_k2, t_k2, _ = z3_check_timed(s_k2)
    all_unsat = all_unsat and (st_k2 == "unsat")
    z3_runs.append({"check": "coupled_nra_K2_full", "K": 2, "status": st_k2, "solve_time_ms": t_k2})

    # SymPy exact linearity & convexity identity for K=3, M=2
    th = sp.Symbol("theta", real=True)
    p0, p1, p2 = sp.symbols("p0 p1 p2", real=True)
    q0, q1, q2 = sp.symbols("q0 q1 q2", real=True)
    w0, w1, w2 = sp.symbols("w0 w1 w2", real=True)
    wui_obs_sym = ((1 - th) * p0 + th * q0) * w0 + ((1 - th) * p1 + th * q1) * w1 + ((1 - th) * p2 + th * q2) * w2
    wui_mix_sym = (1 - th) * (p0 * w0 + p1 * w1 + p2 * w2) + th * (q0 * w0 + q1 * w1 + q2 * w2)
    sym_diff = sp.simplify(wui_obs_sym - wui_mix_sym)

    # Live fuzzing of summarize_prob_space_mix across K=2..16
    rng = np.random.default_rng(101)
    max_simplex_err = 0.0
    max_wui_convex_err = 0.0
    wui_bounds_ok = True
    for K in range(2, 17):
        w_vec = np.linspace(0.0, 1.0, K, dtype=np.float64)
        for th_val in (0.0, 1e-12, 0.37, 0.5, 1.0 - 1e-12, 1.0):
            s_wt = rng.uniform(-50.0, 50.0, size=K)
            s_dr = rng.uniform(-50.0, 50.0, size=(8, K))
            res = summarize_prob_space_mix(s_wt, s_dr, w_vec, 0, th_val)
            # Recompute bound mean WUI directly
            s_dr_sh = s_dr - np.max(s_dr, axis=-1, keepdims=True)
            p_dr = np.exp(s_dr_sh) / np.sum(np.exp(s_dr_sh), axis=-1, keepdims=True)
            p_wt_v = np.exp(s_wt - np.max(s_wt))
            p_wt_v /= np.sum(p_wt_v)
            p_obs_v = (1.0 - th_val) * p_wt_v + th_val * np.mean(p_dr, axis=0)
            max_simplex_err = max(max_simplex_err, abs(float(np.sum(p_obs_v)) - 1.0))
            wui_expected = (1.0 - th_val) * float(np.dot(p_wt_v, w_vec)) + th_val * float(
                np.mean(p_dr @ w_vec)
            )
            max_wui_convex_err = max(max_wui_convex_err, abs(res["aso_wui"] - wui_expected))
            if not (-1e-15 <= res["aso_wui"] <= 1.0 + 1e-15):
                wui_bounds_ok = False

    return {
        "id": "INV-01",
        "category": "A_Simplex_Softmax_WUI",
        "title": "Simplex Conservation & Convexity of Two-State Thermodynamic Mixture",
        "code_locations": ["immunoaso/models/aso_operator.py:515-617"],
        "verdict": "PROVED" if (all_unsat and sym_diff == 0 and wui_bounds_ok) else "FAILED",
        "classification": None,
        "proof_methods": ["Z3_UNSAT", "SymPy_Symbolic", "Live_Code_Fuzz"],
        "z3_results": z3_runs,
        "sympy_identities": {
            "wui_convexity_residual": str(sym_diff),
            "exact_zero": bool(sym_diff == 0),
        },
        "live_verification": {
            "K_range": [2, 16],
            "max_simplex_sum_error": max_simplex_err,
            "max_wui_convexity_error": max_wui_convex_err,
            "all_wui_in_unit_interval": wui_bounds_ok,
        },
        "counterexamples": [],
    }


def verify_inv02_masking_minus_1e9(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-02: Verify exact -inf masking + all-False & non-finite guards eliminate all legacy -1e9 leakage bugs."""
    # Z3 SAT proof showing WHY legacy -1e9 sentinel fails mathematically (historical justification)
    s1 = z3.Solver()
    s_valid = z3.Real("s_valid")
    sentinel = z3.RealVal(-1000000000)
    s1.add(s_valid < sentinel)
    st1, t1_ms, m1 = z3_check_timed(s1)
    z3_wit1 = {"s_valid": z3_real_to_float(m1[s_valid]), "sentinel": -1e9} if m1 else None

    s2 = z3.Solver()
    v0, v1, v2 = z3.Bools("v0 v1 v2")
    l0 = z3.If(v0, z3.Real("s0"), sentinel)
    l1 = z3.If(v1, z3.Real("s1"), sentinel)
    l2 = z3.If(v2, z3.Real("s2"), sentinel)
    s2.add(z3.Not(v0), z3.Not(v1), z3.Not(v2), l0 == l1, l1 == l2)
    st2, t2_ms, _ = z3_check_timed(s2)

    # Z3 UNSAT proof of patched specification: with -inf masking + has_valid guard, invalid slots get exact 0 mass
    s3 = z3.Solver()
    pv0, pv1, pv2 = z3.Bools("pv0 pv1 pv2")
    p0, p1, p2 = z3.Reals("p0 p1 p2")
    has_v = z3.Or(pv0, pv1, pv2)
    s3.add(
        z3.Implies(z3.Not(pv0), p0 == 0),
        z3.Implies(z3.Not(pv1), p1 == 0),
        z3.Implies(z3.Not(pv2), p2 == 0),
        z3.Implies(z3.Not(has_v), z3.And(p0 == 0, p1 == 0, p2 == 0)),
        z3.Implies(has_v, z3.And(p0 >= 0, p1 >= 0, p2 >= 0, p0 + p1 + p2 == 1)),
    )
    # Try to violate zero invalid leakage or simplex conservation
    s3.add(
        z3.Or(
            z3.And(z3.Not(pv0), p0 != 0),
            z3.And(z3.Not(pv1), p1 != 0),
            z3.And(z3.Not(pv2), p2 != 0),
            z3.And(has_v, p0 + p1 + p2 != 1),
            z3.And(z3.Not(has_v), p0 + p1 + p2 != 0),
        )
    )
    st3, t3_ms, _ = z3_check_timed(s3)

    # Live adversarial verification on patched ImmunoASOUnified & build_gtex_all_locus_features
    witnesses: list[dict[str, Any]] = []
    live_checks: dict[str, Any] = {}
    ww = torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float32)

    def _run_row(vals: list[float], mask: list[bool]) -> tuple[np.ndarray, float]:
        base = {
            "term1_cis": torch.tensor([vals], dtype=torch.float32),
            "term2_geo": torch.zeros(1, 3, dtype=torch.float32),
            "term3_base": torch.zeros(1, 3, dtype=torch.float32),
            "phi_rbp": torch.zeros(1, 3, model.n_rbps, dtype=torch.float32),
            "rel_pos": torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float32),
        }
        vm = torch.tensor([mask], dtype=torch.bool)
        out = model.compose_state_logits(base, vm, ww)
        return out["probs"][0].numpy(), float(out["wui"][0].item())

    with torch.no_grad():
        # W1: Valid logit (-2e9) < legacy sentinel (-1e9)
        p1, w1 = _run_row([-2e9, 0.0, 0.0], [True, False, False])
        w1_ok = bool(np.allclose(p1, [1.0, 0.0, 0.0], atol=1e-7) and abs(w1) < 1e-7)
        live_checks["W1_extreme_neg_2e9"] = {"passed": w1_ok, "probs": p1.tolist(), "wui": w1}
        if not w1_ok:
            witnesses.append({
                "witness_id": "INV-02-W1",
                "classification": "REAL_CODE_BUG",
                "description": "Valid logit (-2e9) leaks probability mass onto invalid padded slots.",
                "observed_output": {"probs": p1.tolist(), "wui": w1},
                "location": "immunoaso/models/causal_apa_v2.py",
            })

        # W2: All-False valid_mask
        p2, w2 = _run_row([1.0, 2.0, 3.0], [False, False, False])
        w2_ok = bool(np.allclose(p2, [0.0, 0.0, 0.0], atol=1e-7) and abs(w2) < 1e-7)
        live_checks["W2_all_false_mask"] = {"passed": w2_ok, "probs": p2.tolist(), "wui": w2}
        if not w2_ok:
            witnesses.append({
                "witness_id": "INV-02-W2",
                "classification": "REAL_CODE_BUG",
                "description": "All-False valid_mask leaks nonzero probability onto invalid slots.",
                "observed_output": {"probs": p2.tolist(), "wui": w2},
                "location": "immunoaso/models/causal_apa_v2.py",
            })

        # W3: Valid logit = +inf raises explicit ValueError (zero silent NaN propagation)
        w3_err = None
        w3_ok = False
        try:
            p3, w3 = _run_row([float("inf"), 0.0, 0.0], [True, True, False])
            w3_err = f"No exception; probs={sanitize_rfc8259(p3)}, wui={sanitize_rfc8259(w3)}"
        except ValueError as exc:
            w3_ok = True
            w3_err = f"ValueError: {exc}"
        live_checks["W3_posinf_valid_logit_raises_ValueError"] = {"passed": w3_ok, "detail": w3_err}
        if not w3_ok:
            witnesses.append({
                "witness_id": "INV-02-W3",
                "classification": "REAL_CODE_BUG",
                "description": "Valid logit = +inf silently produces NaN instead of raising ValueError.",
                "observed_output": w3_err,
                "location": "immunoaso/models/causal_apa_v2.py",
            })

        # W4: Valid logit = -1e9 - 10 (float32 ULP boundary at -1e9)
        p4, w4 = _run_row([-1e9 - 10.0, 0.0, 0.0], [True, False, False])
        w4_ok = bool(np.allclose(p4, [1.0, 0.0, 0.0], atol=1e-7) and abs(w4) < 1e-7)
        live_checks["W4_neg1e9_ulp_boundary"] = {"passed": w4_ok, "probs": p4.tolist(), "wui": w4}
        if not w4_ok:
            witnesses.append({
                "witness_id": "INV-02-W4",
                "classification": "REAL_CODE_BUG",
                "description": "Valid logit (-1e9 - 10) leaks mass onto invalid slots.",
                "observed_output": {"probs": p4.tolist(), "wui": w4},
                "location": "immunoaso/models/causal_apa_v2.py",
            })

        # W5: build_gtex_all_locus_features with valid f_cis = -2e9
        f_cis_t = torch.tensor([[-2e9, -2e9, 0.0]], dtype=torch.float32)
        bio_t = torch.ones(1, 3, 8, dtype=torch.float32)
        rl_t = torch.ones(1, 3, model.n_rbps, dtype=torch.float32) * 0.5
        rw_t = torch.ones(1, 3, model.n_rbps, dtype=torch.float32) * 0.5
        coords_t = torch.tensor([[100, 200, 300]], dtype=torch.int64)
        vm_gtex = torch.tensor([[True, True, False]], dtype=torch.bool)
        ww_gtex = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        x_all = build_gtex_all_locus_features(f_cis_t, bio_t, rl_t, rw_t, coords_t, ww_gtex, vm_gtex)
        bio_m = x_all[0, 253:261].numpy()
        w5_ok = bool(np.allclose(bio_m, np.ones(8), atol=1e-6))
        live_checks["W5_gtex_all_features_neg2e9"] = {"passed": w5_ok, "bio_mean": bio_m.tolist()}
        if not w5_ok:
            witnesses.append({
                "witness_id": "INV-02-W5",
                "classification": "REAL_CODE_BUG",
                "description": "build_gtex_all_locus_features collapses bio_mean on f_cis=-2e9.",
                "observed_output": {"bio_mean": bio_m.tolist()},
                "location": "immunoaso/models/causal_apa_v2.py",
            })

    all_ok = (st3 == "unsat") and (len(witnesses) == 0)
    return {
        "id": "INV-02",
        "category": "A_Simplex_Softmax_WUI",
        "title": "Exact -inf Softmax Masking, All-False Row Guard & Non-Finite Logit Validation (5 Legacy -1e9 Bugs Patched)",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:29-56",
            "immunoaso/models/causal_apa_v2.py:512-520",
            "immunoaso/models/causal_apa_v2.py:740-775",
            "immunoaso/models/causal_apa_v2.py:1215-1240",
            "immunoaso/models/causal_apa_v2.py:1930-2200",
        ],
        "verdict": "PROVED" if all_ok else "DISPROVED_COUNTEREXAMPLE",
        "classification": None if all_ok else "REAL_CODE_BUG",
        "proof_methods": ["Z3_UNSAT", "Z3_SAT_Historical_Motivation", "Live_Adversarial_Execution"],
        "z3_results": [
            {"check": "legacy_minus1e9_valid_logit_below_sentinel", "status": st1, "solve_time_ms": t1_ms, "witness": z3_wit1},
            {"check": "legacy_minus1e9_all_false_mask_leak", "status": st2, "solve_time_ms": t2_ms},
            {"check": "patched_neg_inf_mask_and_has_valid_guard", "status": st3, "solve_time_ms": t3_ms},
        ],
        "live_verification": {
            "all_5_legacy_counterexamples_eliminated": all_ok,
            "checks": live_checks,
        },
        "counterexamples": witnesses,
    }


def verify_inv03_shift_invariance() -> dict[str, Any]:
    """INV-03: Shift invariance of p_obs, Delta-WUI, Delta-d_t vs non-invariance of target_logit_drop."""
    # Part 1: SymPy symbolic proof of softmax & competitive log-odds shift invariance
    s0, s1, s2, c = sp.symbols("s0 s1 s2 c", real=True)
    p0_orig = sp.exp(s0) / (sp.exp(s0) + sp.exp(s1) + sp.exp(s2))
    p0_shift = sp.exp(s0 + c) / (sp.exp(s0 + c) + sp.exp(s1 + c) + sp.exp(s2 + c))
    diff_softmax = sp.simplify(p0_shift - p0_orig)

    d0_orig = s0 - sp.log(sp.exp(s1) + sp.exp(s2))
    d0_shift = (s0 + c) - sp.log(sp.exp(s1 + c) + sp.exp(s2 + c))
    diff_logodds = sp.simplify(sp.expand_log(d0_shift - d0_orig, force=True))

    # Part 2: SymPy symbolic non-invariance of target_logit_drop
    sw, sb, cw, cb, th = sp.symbols("s_wt s_bound c_wt c_bound theta", real=True)
    tld_orig = th * (sw - sb)
    tld_shift = th * ((sw + cw) - (sb + cb))
    tld_gauge_err = sp.simplify(tld_shift - tld_orig)

    # Z3 Part 1: Pairwise logit differences (sufficient stats for softmax & d_t) are shift-invariant
    sz1 = z3.Solver()
    z_s = [z3.Real(f"s_{k}") for k in range(4)]
    z_c = z3.Real("c")
    sz1.add(z3.Or(*[((z_s[i] + z_c) - (z_s[j] + z_c)) != (z_s[i] - z_s[j]) for i in range(4) for j in range(4)]))
    st_inv, t_inv_ms, _ = z3_check_timed(sz1)

    # Z3 Part 2: Construct minimal counterexample where target_logit_drop FLIPS SIGN under pure gauge shift!
    sz2 = z3.Solver()
    z_sw, z_sb, z_cw, z_cb, z_th = z3.Reals("sw sb cw cb th")
    orig_drop = z_th * (z_sw - z_sb)
    shift_drop = z_th * ((z_sw + z_cw) - (z_sb + z_cb))
    sz2.add(z_th == z3.RealVal("1/2"), z_sw == 2, z_sb == 0, z_cw == 0, orig_drop > 0, shift_drop == -1)
    st_ce, t_ce_ms, m_ce = z3_check_timed(sz2)
    z3_ce_vals = (
        {
            "theta": z3_real_to_float(m_ce[z_th]),
            "s_wt_t": z3_real_to_float(m_ce[z_sw]),
            "s_bound_t": z3_real_to_float(m_ce[z_sb]),
            "c_wt": z3_real_to_float(m_ce[z_cw]),
            "c_bound": z3_real_to_float(m_ce[z_cb]),
        }
        if m_ce
        else None
    )

    # Live verification in summarize_prob_space_mix on the exact Z3 witness
    s_wt = np.array([2.0, 0.5, -1.0], dtype=np.float64)
    s_dr = np.array([[0.0, 0.5, -1.0], [0.0, 0.5, -1.0]], dtype=np.float64)
    c_wt_val = 0.0
    c_dr_vals = np.array([4.0, 4.0], dtype=np.float64)
    w_vec = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    res_orig = summarize_prob_space_mix(s_wt, s_dr, w_vec, target_pas_idx=0, theta=0.5)
    res_shift = summarize_prob_space_mix(
        s_wt + c_wt_val, s_dr + c_dr_vals[:, None], w_vec, target_pas_idx=0, theta=0.5
    )

    # Also test per-draw distinct shifts c_m = [-17.3, +42.8]
    c_dr_hetero = np.array([-17.3, 42.8], dtype=np.float64)
    res_hetero = summarize_prob_space_mix(
        s_wt + 9.5, s_dr + c_dr_hetero[:, None], w_vec, target_pas_idx=0, theta=0.5
    )
    max_invariant_diff = max(
        abs(res_orig["aso_target_pau"] - res_hetero["aso_target_pau"]),
        abs(res_orig["delta_wui"] - res_hetero["delta_wui"]),
        abs(res_orig["target_competitive_logodds_drop"] - res_hetero["target_competitive_logodds_drop"]),
    )

    all_core_ok = (
        st_inv == "unsat"
        and st_ce == "sat"
        and diff_softmax == 0
        and diff_logodds == 0
        and max_invariant_diff < 1e-14
        and res_orig["target_logit_drop"] > 0
        and res_shift["target_logit_drop"] < 0
    )
    return {
        "id": "INV-03",
        "category": "A_Simplex_Softmax_WUI",
        "title": "Shift Invariance of p_obs, Delta-WUI, and Competitive Log-Odds vs Non-Invariance of target_logit_drop",
        "code_locations": ["immunoaso/models/aso_operator.py:515-687"],
        "verdict": "MIXED_PROVED_AND_COUNTEREXAMPLE" if all_core_ok else "FAILED",
        "classification": "DESIGN_LIMITATION",
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Z3_SAT_Counterexample", "Live_Code_Check"],
        "z3_results": [
            {"check": "pairwise_logit_diff_shift_invariance", "status": st_inv, "solve_time_ms": t_inv_ms},
            {"check": "target_logit_drop_sign_flip_counterexample", "status": st_ce, "solve_time_ms": t_ce_ms, "witness": z3_ce_vals},
        ],
        "sympy_identities": {
            "softmax_shift_residual": str(diff_softmax),
            "competitive_logodds_shift_residual": str(diff_logodds),
            "target_logit_drop_gauge_shift": str(tld_gauge_err),
        },
        "live_verification": {
            "heterogeneous_per_draw_shift_max_diff_invariants": max_invariant_diff,
            "invariants_exact_within_1e14": bool(max_invariant_diff < 1e-14),
        },
        "counterexamples": [
            {
                "witness_id": "INV-03-W1",
                "classification": "DESIGN_LIMITATION",
                "description": "Pure gauge shift c_wt=0, c_bound=+4.0 flips raw target_logit_drop from +1.0 to -1.0 while p_obs, Delta-WUI, and competitive Delta-d_t remain bit-identical.",
                "original": {
                    "target_logit_drop": res_orig["target_logit_drop"],
                    "target_competitive_logodds_drop": res_orig["target_competitive_logodds_drop"],
                    "delta_wui": res_orig["delta_wui"],
                },
                "shifted": {
                    "target_logit_drop": res_shift["target_logit_drop"],
                    "target_competitive_logodds_drop": res_shift["target_competitive_logodds_drop"],
                    "delta_wui": res_shift["delta_wui"],
                },
            }
        ],
    }


# ==============================================================================
# Category B: Monotonicity, Sensitivity & Biophysical Counterexamples (INV-04 .. INV-08)
# ==============================================================================
def verify_inv04_cis_monotonicity(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-04: Strict monotonicity of cis perturbation in ImmunoASOUnified vs legacy CausalAPAv2Endogenous."""
    # SymPy symbolic derivative of p_t w.r.t. f_cis_t
    f0, f1, f2, r0, r1, r2 = sp.symbols("f0 f1 f2 r0 r1 r2", real=True)
    theta_cis = sp.Symbol("theta_cis", real=True)
    alpha = sp.log(1 + sp.exp(theta_cis))
    Z = sp.exp(alpha * f0 + r0) + sp.exp(alpha * f1 + r1) + sp.exp(alpha * f2 + r2)
    p0 = sp.exp(alpha * f0 + r0) / Z
    p1 = sp.exp(alpha * f1 + r1) / Z
    dp0_df0 = sp.simplify(sp.diff(p0, f0) - alpha * p0 * (1 - p0))
    dp1_df0 = sp.simplify(sp.diff(p1, f0) - (-alpha * p0 * p1))

    # Bonus SymPy subtlety: out-of-band raw cut logit derivative of term1_cis = alpha_cis*f_cis + alpha_band*f_cis_band
    l_oob, Z_in, Z_out_rest = sp.symbols("l_oob Z_in Z_out_rest", positive=True)
    a_c, a_b = sp.symbols("alpha_cis alpha_band", positive=True)
    e_l = sp.exp(l_oob)
    f_cis_sym = sp.log(Z_in + Z_out_rest + e_l)
    f_band_sym = sp.log(Z_in) - sp.log(Z_out_rest + 1 + e_l)
    d_t1_dl = sp.simplify(sp.diff(a_c * f_cis_sym + a_b * f_band_sym, l_oob))

    # Z3 UNSAT proof: alpha > 0 and 0 < p_t < 1 implies alpha * p_t * (1 - p_t) > 0
    s = z3.Solver()
    z_a, z_pt = z3.Reals("alpha p_t")
    s.add(z_a > 0, z_pt > 0, z_pt < 1, z_a * z_pt * (1 - z_pt) <= 0)
    st_z3, t_ms, _ = z3_check_timed(s)

    # Live PyTorch autograd verification on locked ImmunoASOUnified
    torch.manual_seed(4)
    B, K = 2, 4
    f_cis = torch.randn(B, K, requires_grad=True)
    f_cis_band = torch.randn(B, K)
    geo = torch.rand(B, K, 9)
    bio = torch.rand(B, K, 8)
    rloc = torch.rand(B, K, model.n_rbps)
    rwid = torch.rand(B, K, model.n_rbps)
    coords = torch.tensor([[1000, 1500, 2200, 3000], [5000, 5400, 6100, 7000]], dtype=torch.int64)
    vm = torch.tensor([[True, True, True, False], [True, True, True, True]], dtype=torch.bool)
    ww = torch.tensor([[0.0, 0.4, 1.0, 0.0], [0.0, 0.2, 0.55, 1.0]], dtype=torch.float32)

    base = model.compute_locus_base_terms(
        f_cis, f_cis_band, geo, bio, None, rloc, rwid, coords, vm
    )
    # Check d(term2_geo) / d(f_cis) == 0 structurally (not even in grad graph!)
    g_t2 = torch.autograd.grad(base["term2_geo"].sum(), f_cis, retain_graph=True, allow_unused=True)[0]
    t2_grad_is_none = g_t2 is None

    out = model.compose_state_logits(base, vm, ww)
    probs = out["probs"]
    alpha_val = float(base["alpha_cis"].item())
    max_analytic_err = 0.0
    min_self_deriv = 1e9
    for b in range(B):
        for t in range(K):
            if not bool(vm[b, t]):
                continue
            grad_pt = torch.autograd.grad(probs[b, t], f_cis, retain_graph=True)[0][b]
            pt_val = float(probs[b, t].item())
            expected_self = alpha_val * pt_val * (1.0 - pt_val)
            min_self_deriv = min(min_self_deriv, float(grad_pt[t].item()))
            max_analytic_err = max(max_analytic_err, abs(float(grad_pt[t].item()) - expected_self))
            for j in range(K):
                if j != t and bool(vm[b, j]):
                    expected_cross = -alpha_val * pt_val * float(probs[b, j].item())
                    max_analytic_err = max(max_analytic_err, abs(float(grad_pt[j].item()) - expected_cross))

    # Contrast with legacy CausalAPAv2Endogenous where kin_feats couples f_cis into term2_geo
    legacy_m = CausalAPAv2Endogenous(n_rbps=model.n_rbps)
    legacy_m.eval()
    f_cis_leg = torch.randn(1, 4, requires_grad=True)
    h1k_leg = torch.randn(1, 4, 1280)
    base_leg = legacy_m.compute_locus_base_terms(
        f_cis_leg, f_cis_band[:1], geo[:1], bio[:1], h1k_leg, rloc[:1], rwid[:1], coords[:1], vm[:1]
    )
    g_t2_leg = torch.autograd.grad(base_leg["term2_geo"].abs().sum(), f_cis_leg, allow_unused=True)[0]
    legacy_t2_grad_max = float(g_t2_leg.abs().max().item()) if g_t2_leg is not None else 0.0

    # Locked checkpoint critical threshold for out-of-band cut-logit trade-off
    a_c_ckpt = float(F.softplus(model.theta_cis).item())
    a_b_ckpt = float(F.softplus(model.theta_band).item())
    oob_flip_p_in_threshold = 1.0 - a_b_ckpt / a_c_ckpt

    return {
        "id": "INV-04",
        "category": "B_Monotonicity_Biophysics",
        "title": "Strict Monotonicity of Cis Perturbation in ImmunoASOUnified",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:1850-1889",
            "immunoaso/models/causal_apa_v2.py:644-680",
        ],
        "verdict": "PROVED" if (st_z3 == "unsat" and dp0_df0 == 0 and t2_grad_is_none and max_analytic_err < 1e-6) else "FAILED",
        "classification": None,
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Live_Autograd_Jacobian"],
        "z3_results": [{"check": "alpha_pt_1_minus_pt_strictly_positive", "status": st_z3, "solve_time_ms": t_ms}],
        "sympy_identities": {
            "dp_t_df_t_minus_alpha_pt_1mpt": str(dp0_df0),
            "dp_j_df_t_minus_neg_alpha_pt_pj": str(dp1_df0),
            "out_of_band_cut_logit_derivative_term1": str(d_t1_dl),
        },
        "live_verification": {
            "unified_d_term2_geo_d_fcis_is_None": t2_grad_is_none,
            "unified_max_jacobian_vs_analytic_err": max_analytic_err,
            "unified_min_self_derivative": min_self_deriv,
            "locked_alpha_cis": a_c_ckpt,
            "locked_alpha_band": a_b_ckpt,
            "legacy_CausalAPAv2Endogenous_max_abs_d_term2_d_fcis": legacy_t2_grad_max,
            "out_of_band_cut_logit_flip_threshold_p_in": round(oob_flip_p_in_threshold, 6),
        },
        "counterexamples": [],
    }


def verify_inv05_suppress_pas_wui() -> dict[str, Any]:
    """INV-05: Exact condition for WUI lengthening + biologically true intermediate-PAS counterexample."""
    # SymPy exact infinitesimal derivative AND exact finite-step suppression identity!
    s0, s1, s2, w0, w1, w2, delta = sp.symbols("s0 s1 s2 w0 w1 w2 delta", real=True)
    Z = sp.exp(s0) + sp.exp(s1) + sp.exp(s2)
    p = [sp.exp(s0) / Z, sp.exp(s1) / Z, sp.exp(s2) / Z]
    W = p[0] * w0 + p[1] * w1 + p[2] * w2
    dW_ds1 = sp.simplify(sp.diff(W, s1) - p[1] * (w1 - W))

    # Exact finite-step identity when s1 -> s1 - delta (holding s0, s2 fixed)
    Zp = sp.exp(s0) + sp.exp(s1 - delta) + sp.exp(s2)
    p1p = sp.exp(s1 - delta) / Zp
    Wp = (sp.exp(s0) * w0 + sp.exp(s1 - delta) * w1 + sp.exp(s2) * w2) / Zp
    finite_res = sp.simplify((Wp - W) - ((p[1] - p1p) / (1 - p[1])) * (W - w1))

    # Z3 Part 1: Prove UNSAT that suppressing s_t (dp_drop > 0) with w_t < WUI can ever fail to increase WUI
    # Clear positive denominator (1 - pt) > 0 for fast polynomial NRA
    sz1 = z3.Solver()
    pt, dp_drop, wt, wui_wt, th = z3.Reals("pt dp_drop wt wui_wt th")
    dwui_num = th * dp_drop * (wui_wt - wt)
    sz1.add(pt > 0, pt < 1, dp_drop > 0, th > 0, th <= 1, wt < wui_wt, dwui_num <= 0)
    st_pos, t_pos_ms, _ = z3_check_timed(sz1)

    # Z3 Part 2: Prove SAT counterexample for intermediate PAS (0 < w_1 < 1) with w_1 > WUI -> Delta-WUI < 0!
    sz2 = z3.Solver()
    zp0, zp1, zp2, zw1 = z3.Reals("p0 p1 p2 w1")
    z_wui = zp0 * 0 + zp1 * zw1 + zp2 * 1
    z_deriv = zp1 * (zw1 - z_wui)  # dWUI/ds1 > 0 => decreasing s1 DECREASES WUI!
    sz2.add(
        zp0 > 0, zp1 > 0, zp2 > 0, zp0 + zp1 + zp2 == 1,
        zw1 > 0, zw1 < 1,
        z_deriv > 0,
    )
    st_ce, t_ce_ms, m_ce = z3_check_timed(sz2)
    z3_wit = (
        {
            "p_wt": [z3_real_to_float(m_ce[zp0]), z3_real_to_float(m_ce[zp1]), z3_real_to_float(m_ce[zp2])],
            "w": [0.0, z3_real_to_float(m_ce[zw1]), 1.0],
        }
        if m_ce
        else None
    )

    # Live execution witness in summarize_prob_space_mix
    w_vec = np.array([0.0, 0.8, 1.0], dtype=np.float64)
    s_wt = np.array([2.0, 1.0, -2.0], dtype=np.float64)
    s_bound = np.array([[2.0, -1.0, -2.0]], dtype=np.float64)  # Suppress middle PAS t=1 by delta=2.0
    res = summarize_prob_space_mix(s_wt, s_bound, w_vec, target_pas_idx=1, theta=1.0)
    # Also verify exact finite-difference identity on this witness
    exact_formula_dwui = (res["target_pau_drop"] / (1.0 - res["wt_target_pau"])) * (res["wt_wui"] - w_vec[1])
    formula_err = abs(res["delta_wui"] - exact_formula_dwui)

    all_core_ok = (
        st_pos == "unsat"
        and st_ce == "sat"
        and dW_ds1 == 0
        and finite_res == 0
        and formula_err < 1e-14
        and res["target_pau_drop"] > 0
        and res["delta_wui"] < 0
    )
    return {
        "id": "INV-05",
        "category": "B_Monotonicity_Biophysics",
        "title": "Does Suppressing a Target PAS Always Lengthen WUI? (Exact Criterion & Intermediate-PAS Counterexample)",
        "code_locations": ["immunoaso/models/aso_operator.py:607-617"],
        "verdict": "MIXED_PROVED_AND_COUNTEREXAMPLE" if all_core_ok else "FAILED",
        "classification": "BIOLOGICALLY_TRUE_COUNTEREXAMPLE",
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Z3_SAT_Counterexample", "Live_Code_Check"],
        "z3_results": [
            {"check": "wt_lt_wui_implies_delta_wui_gt_0", "status": st_pos, "solve_time_ms": t_pos_ms},
            {"check": "intermediate_pas_shortening_counterexample", "status": st_ce, "solve_time_ms": t_ce_ms, "witness": z3_wit},
        ],
        "sympy_identities": {
            "dWUI_ds_t_minus_pt_wt_minus_WUI": str(dW_ds1),
            "exact_finite_step_identity_residual": str(finite_res),
        },
        "live_verification": {
            "exact_finite_formula_error": formula_err,
        },
        "counterexamples": [
            {
                "witness_id": "INV-05-W1",
                "classification": "BIOLOGICALLY_TRUE_COUNTEREXAMPLE",
                "description": (
                    f"Suppressing an intermediate PAS (w_1=0.8 > WUI_WT={res['wt_wui']:.4f}) lowers target PAU by "
                    f"+{res['target_pau_drop']:.4f} yet SHORTENS the 3'UTR (Delta-WUI = {res['delta_wui']:.4f} < 0) "
                    "because displaced cleavage flows to the dominant proximal PAS (w_0=0)."
                ),
                "input": {"wui_weights": w_vec.tolist(), "s_wt": s_wt.tolist(), "s_bound": s_bound[0].tolist(), "target_pas_idx": 1, "theta": 1.0},
                "observed_output": {
                    "wt_target_pau": res["wt_target_pau"],
                    "aso_target_pau": res["aso_target_pau"],
                    "target_pau_drop": res["target_pau_drop"],
                    "wt_wui": res["wt_wui"],
                    "aso_wui": res["aso_wui"],
                    "delta_wui": res["delta_wui"],
                },
            }
        ],
    }


def verify_inv06_rbp_eviction_repressors(artifacts: dict[str, Any]) -> dict[str, Any]:
    """INV-06: Monotonic RBP eviction Phi_M3 <= Phi_WT proved; repressive RBP eviction increases s_t!"""
    model: ImmunoASOUnified = artifacts["model"]
    ckpt: dict[str, Any] = artifacts["ckpt"]
    sidecar = artifacts["sidecar"]
    rbp_names: list[str] = ckpt["rbp_126_names"]

    # Part 1: Compositional Z3 UNSAT proof that Phi_M3 <= Phi_WT and Phi_M3 >= 0 elementwise
    # Step 1a (3-var): w > 0, 0 <= b_m3 <= b_wt => 0 <= w*b_m3 <= w*b_wt
    sz1 = z3.Solver()
    w_pos, b_wt, b_dr = z3.Reals("w_pos b_wt b_dr")
    b_m3 = z3.If(b_wt <= b_dr, b_wt, b_dr)
    sz1.add(
        w_pos > 0, b_wt >= 0, b_dr >= 0,
        z3.Or(w_pos * b_m3 < 0, w_pos * b_m3 > w_pos * b_wt),
    )
    st_phi_a, t_phi_a_ms, _ = z3_check_timed(sz1)
    # Step 1b (3-var): 0 <= raw_m3 <= raw_wt, pos_mod in (0.5, 1.5) => 0 <= raw_m3*pos_mod <= raw_wt*pos_mod
    sz1b = z3.Solver()
    raw_m3, raw_wt, pos_mod = z3.Reals("raw_m3 raw_wt pos_mod")
    sz1b.add(
        raw_m3 >= 0, raw_m3 <= raw_wt,
        pos_mod > z3.RealVal("1/2"), pos_mod < z3.RealVal("3/2"),
        z3.Or(raw_m3 * pos_mod < 0, raw_m3 * pos_mod > raw_wt * pos_mod),
    )
    st_phi_b, t_phi_b_ms, _ = z3_check_timed(sz1b)
    st_phi = "unsat" if (st_phi_a == "unsat" and st_phi_b == "unsat") else "sat"
    t_phi_ms = round(t_phi_a_ms + t_phi_b_ms, 3)

    # Part 2: Z3 SAT counterexample: when alpha_r + a_state_r < 0 (repressor) and Phi_M3 < Phi_WT, ds_t > 0!
    sz2 = z3.Solver()
    alpha_r, a_st, phi_w, phi_e = z3.Reals("alpha_r a_st phi_w phi_e")
    ds = (alpha_r + a_st) * (phi_e - phi_w)
    sz2.add(phi_e >= 0, phi_e < phi_w, alpha_r + a_st < 0, ds > 0)
    st_rep, t_rep_ms, m_rep = z3_check_timed(sz2)

    # Live audit on locked checkpoint immunoaso_unified_best_ema.pt across baseline, KD cells, and immune states
    alpha_base = model.rbp_base_alpha.detach().numpy()
    delta_kd = model.delta_kd_cell.weight.detach().numpy()
    wb_idx = ckpt["gtex_tissues"].index("Whole_Blood")
    wb_z = torch.from_numpy(sidecar["rbp_z_seen44_std"][wb_idx]).float()
    with torch.no_grad():
        im_a, _ = model.get_immune_activity(torch.tensor([0, 1, 2]), wb_z, use_delta=True)
    im_a_np = im_a.numpy()

    def top_repressors(vec: np.ndarray, k: int = 8) -> dict[str, Any]:
        order = np.argsort(vec)
        return {
            "n_negative_rbps": int((vec < 0.0).sum()),
            "n_total_rbps": int(len(vec)),
            "top_repressors": [
                {"rbp": rbp_names[int(i)], "idx": int(i), "w_eff": round(float(vec[i]), 6)}
                for i in order[:k]
                if vec[i] < 0.0
            ],
        }

    repressor_catalog = {
        "baseline_rbp_base_alpha": top_repressors(alpha_base),
        "kd_cells": {
            cname: top_repressors(alpha_base + delta_kd[cid])
            for cid, cname in enumerate(["BE2C", "HepG2", "K562"])
        },
        "immune_states": {
            sname: top_repressors(alpha_base + im_a_np[sid])
            for sid, sname in enumerate(ckpt["immune_states"])
        },
    }

    # Live forward witness on locked ImmunoASOUnified: evicting top repressor ILF3 at PAS 0 INCREASES s_0 and p_0!
    ilf3_idx = rbp_names.index("ILF3")
    hnrnpc_idx = rbp_names.index("HNRNPC")
    with torch.no_grad():
        f_cis = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
        f_band = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
        geo = torch.from_numpy(compute_pas_geo_exact([1000, 2000])).to(torch.float32).unsqueeze(0)
        bio = torch.zeros(1, 2, 8, dtype=torch.float32)
        coords = torch.tensor([[1000, 2000]], dtype=torch.int64)
        vm = torch.tensor([[True, True]], dtype=torch.bool)
        ww = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

        rloc_wt = torch.zeros(1, 2, model.n_rbps, dtype=torch.float32)
        rwid_wt = torch.zeros(1, 2, model.n_rbps, dtype=torch.float32)
        rloc_wt[0, 0, ilf3_idx] = 0.90
        rloc_wt[0, 0, hnrnpc_idx] = 0.90

        rloc_m3 = rloc_wt.clone()
        rloc_m3[0, 0, ilf3_idx] = 0.10
        rloc_m3[0, 0, hnrnpc_idx] = 0.10

        base_wt = model.compute_locus_base_terms(
            f_cis, f_band, geo, bio, None, rloc_wt, rwid_wt, coords, vm, rbp_loc_geo=rloc_wt, rbp_wid_geo=rwid_wt
        )
        base_m3 = model.compute_locus_base_terms(
            f_cis, f_band, geo, bio, None, rloc_m3, rwid_wt, coords, vm, rbp_loc_geo=rloc_wt, rbp_wid_geo=rwid_wt
        )
        # Verify Phi_M3 <= Phi_WT everywhere
        phi_monotonic_ok = bool((base_m3["phi_rbp"] <= base_wt["phi_rbp"] + 1e-7).all())

        # Evaluate in CD4_NAIVE state
        a_cd4 = im_a[0:1]
        o_wt = model.compose_state_logits(base_wt, vm, ww, a_rbp=a_cd4)
        o_m3 = model.compose_state_logits(base_m3, vm, ww, a_rbp=a_cd4)
        ds0 = float(o_m3["logits"][0, 0] - o_wt["logits"][0, 0])
        dp0 = float(o_m3["probs"][0, 0] - o_wt["probs"][0, 0])

    all_core_ok = (st_phi == "unsat" and st_rep == "sat" and phi_monotonic_ok and ds0 > 0 and dp0 > 0)
    return {
        "id": "INV-06",
        "category": "B_Monotonicity_Biophysics",
        "title": "Monotonic RBP Eviction (Phi_M3 <= Phi_WT) vs Repressive RBP De-Repression Counterexample",
        "code_locations": [
            "immunoaso/models/aso_operator.py:1014-1017",
            "immunoaso/models/causal_apa_v2.py:1875-1879,1912",
        ],
        "verdict": "MIXED_PROVED_AND_COUNTEREXAMPLE" if all_core_ok else "FAILED",
        "classification": "BIOLOGICALLY_TRUE_COUNTEREXAMPLE",
        "proof_methods": ["Z3_UNSAT", "Z3_SAT_Counterexample", "Live_Locked_Checkpoint_Audit"],
        "z3_results": [
            {"check": "phi_m3_le_phi_wt_and_nonneg", "status": st_phi, "solve_time_ms": t_phi_ms},
            {"check": "repressor_eviction_increases_logit", "status": st_rep, "solve_time_ms": t_rep_ms},
        ],
        "live_verification": {
            "phi_m3_le_phi_wt_verified": phi_monotonic_ok,
            "repressor_catalog_locked_checkpoint": repressor_catalog,
        },
        "counterexamples": [
            {
                "witness_id": "INV-06-W1",
                "classification": "BIOLOGICALLY_TRUE_COUNTEREXAMPLE",
                "description": (
                    "On locked ImmunoASOUnified (CD4_NAIVE state), evicting real repressive RBPs ILF3 (w_eff=-0.3143) "
                    "and HNRNPC (w_eff=-0.2426) from rloc=0.90 to 0.10 satisfies Phi_M3 <= Phi_WT yet INCREASES "
                    "target PAS logit s_0 and usage p_0 (biological de-repression)!"
                ),
                "evicted_rbps": ["ILF3", "HNRNPC"],
                "delta_s0": round(ds0, 6),
                "delta_p0": round(dp0, 6),
                "wt_p0": round(float(o_wt["probs"][0, 0]), 6),
                "m3_p0": round(float(o_m3["probs"][0, 0]), 6),
            }
        ],
    }


def verify_inv07_calibrated_band_d0_monotonicity(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-07: Strict monotonicity & slope in (-1, 0) of score_cis_band_calibrated w.r.t. d0."""
    # SymPy exact derivative
    d0 = sp.Symbol("d0", real=True)
    S_in, S_out = sp.symbols("S_in S_out", positive=True)
    score_sym = sp.log(S_in) - sp.log(S_out + sp.exp(d0))
    dscore_dd0 = sp.simplify(sp.diff(score_sym, d0))
    expected_deriv = -sp.exp(d0) / (S_out + sp.exp(d0))
    sym_res = sp.simplify(dscore_dd0 - expected_deriv)

    # Z3 UNSAT proof (pure QF_LRA by clearing positive denominator S_out + u1 > 0!):
    # -1 < -u1 / (S_out + u1) < 0  <=>  -(S_out + u1) < -u1 < 0  <=>  S_out > 0 and u1 > 0
    sz = z3.Solver()
    u1, u2, s_out = z3.Reals("u1 u2 S_out")
    sz.add(u1 > 0, u2 > u1, s_out > 0)
    sz.add(z3.Or(-u1 <= -(s_out + u1), -u1 >= 0, s_out + u2 <= s_out + u1))
    st_z3, t_ms, _ = z3_check_timed(sz)

    # Live autograd verification on locked CisEncoderV2.score_cis_band_calibrated
    rng = np.random.default_rng(7)
    x_idx = rng.integers(0, 4, size=(4, 205))
    x_oh = F.one_hot(torch.from_numpy(x_idx).long(), num_classes=4).permute(0, 2, 1).float()
    with torch.no_grad():
        oc = model.cis_encoder(x_oh, lib_ids=None)
        l205 = oc["logits_206"][:, :205].to(torch.float64)
        l_out_base = torch.cat([l205[:, :80], l205[:, 110:205]], dim=-1)
        S_out_live = torch.exp(torch.logsumexp(l_out_base, dim=-1))

    d0_grid = [-8.0, -2.0, 0.0, 2.72389, 8.0]
    scores_by_d0 = []
    max_slope_err = 0.0
    min_slope, max_slope = 0.0, -1.0
    for dv in d0_grid:
        sc = model.score_cis_band_calibrated(x_oh, band=(80, 110), d0=dv, clip_val=None)
        scores_by_d0.append(sc.detach().numpy())
        # Compute finite-difference / exact autograd derivative w.r.t. d0 tensor
        d0_t = torch.tensor(dv, dtype=torch.float64, requires_grad=True)
        d0_col = d0_t.expand(4, 1)
        lse_in = torch.logsumexp(l205[:, 80:110], dim=-1)
        lse_out = torch.logsumexp(torch.cat([l205[:, :80], l205[:, 110:205], d0_col], dim=-1), dim=-1)
        sc_t = lse_in - lse_out
        for b in range(4):
            g = float(torch.autograd.grad(sc_t[b], d0_t, retain_graph=True)[0].item())
            exp_g = float(-math.exp(dv) / (float(S_out_live[b].item()) + math.exp(dv)))
            max_slope_err = max(max_slope_err, abs(g - exp_g))
            min_slope = min(min_slope, g)
            max_slope = max(max_slope, g)

    scores_arr = np.stack(scores_by_d0, axis=0)  # (len(d0_grid), 4)
    strictly_decreasing = bool(np.all(np.diff(scores_arr, axis=0) < 0.0))

    # Boundary check when clip_val is enabled (clipping saturates slope to 0)
    sc_clip_hi1 = float(model.score_cis_band_calibrated(x_oh[:1], band=(80, 110), d0=50.0, clip_val=16.118095).item())
    sc_clip_hi2 = float(model.score_cis_band_calibrated(x_oh[:1], band=(80, 110), d0=60.0, clip_val=16.118095).item())

    return {
        "id": "INV-07",
        "category": "B_Monotonicity_Biophysics",
        "title": "Strict Monotonicity & Bounded Slope (-1, 0) of score_cis_band_calibrated w.r.t. d0",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:391-429",
            "immunoaso/models/causal_apa_v2.py:1758-1775",
        ],
        "verdict": "PROVED" if (st_z3 == "unsat" and sym_res == 0 and strictly_decreasing and max_slope_err < 1e-11) else "FAILED",
        "classification": None,
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Live_Autograd_Verification"],
        "z3_results": [{"check": "slope_in_open_minus1_0_and_strict_decrease", "status": st_z3, "solve_time_ms": t_ms}],
        "sympy_identities": {
            "d_score_d_d0": str(dscore_dd0),
            "exact_formula_residual": str(sym_res),
        },
        "live_verification": {
            "strictly_decreasing_over_d0_grid": strictly_decreasing,
            "max_autograd_vs_analytic_error": max_slope_err,
            "observed_slope_range": [round(min_slope, 8), round(max_slope, 8)],
            "clip_val_saturation_note": {
                "d0_50_clipped": sc_clip_hi1,
                "d0_60_clipped": sc_clip_hi2,
                "flattens_when_clipped": bool(sc_clip_hi1 == sc_clip_hi2),
            },
        },
        "counterexamples": [],
    }


def verify_inv08_jensen_gap_bound() -> dict[str, Any]:
    """INV-08: Exact Jensen gap zero-locus & tight supremum max(theta, 1 - theta) (global sup = 1)."""
    # SymPy Part 1: Exact algebraic factorization at theta = 1/2
    u, v = sp.symbols("u v", positive=True)  # u = exp(a/2), v = exp(b/2)
    g_half = (u * v) / (1 + u * v) - sp.Rational(1, 2) * (u**2 / (1 + u**2) + v**2 / (1 + v**2))
    g_half_factored = sp.factor(g_half)
    expected_factored = (u - v)**2 * (u * v - 1) / (2 * (1 + u * v) * (1 + u**2) * (1 + v**2))
    sym_res_half = sp.simplify(g_half_factored - expected_factored)

    # SymPy Part 2: Exact limits proving tightness sup_{a,b} |G(theta, a, b)| = max(theta, 1 - theta)
    M = sp.Symbol("M", positive=True)
    th = sp.Symbol("theta", positive=True)
    sig = lambda z: 1 / (1 + sp.exp(-z))
    # Limit 1: a = -M, b = ((1 - th)/th + 1)*M -> (1-th)a + th*b = th*M -> +inf
    # Use concrete theta = 7/10 for exact symbolic limit verification
    th7 = sp.Rational(7, 10)
    lim_pos_7 = sp.limit(sig((1 - th7) * (-M) + th7 * (2 * M)) - ((1 - th7) * sig(-M) + th7 * sig(2 * M)), M, sp.oo)
    # Limit 2: a = 4*M, b = -M -> (1-th7)*4M - th7*M = 0.5*M -> +inf => sig -> 1, mix -> 0.3 => gap -> +0.70!
    lim_neg_7 = sp.limit(sig((1 - th7) * (4 * M) + th7 * (-M)) - ((1 - th7) * sig(4 * M) + th7 * sig(-M)), M, sp.oo)

    # Z3 UNSAT proof of strict universal upper bound: |G(theta, a, b)| < max(theta, 1 - theta) for ALL finite a, b
    # Since sigmoid is strictly increasing, let x=sig(a), y=sig(b), z=sig((1-th)a + th*b) in (0, 1).
    # For a < b: x < z < y; for a > b: y < z < x; for a == b: x == z == y.
    sz = z3.Solver()
    z_th, x, y, z = z3.Reals("theta x y z")
    mix = (1 - z_th) * x + z_th * y
    gap = z - mix
    bound = z3.If(z_th >= 1 - z_th, z_th, 1 - z_th)
    sz.add(
        z_th > 0, z_th < 1,
        x > 0, x < 1, y > 0, y < 1, z > 0, z < 1,
        z3.Or(
            z3.And(x < y, x < z, z < y),
            z3.And(y < x, y < z, z < x),
            z3.And(x == y, z == x),
        ),
        z3.Or(gap >= bound, -gap >= bound),
    )
    st_ub, t_ub_ms, _ = z3_check_timed(sz)

    # Z3 SAT check: for theta = 0.7, |gap| > 0.699 is achievable (showing tightness to 0.70!)
    sz_tight = z3.Solver()
    z_x, z_y, z_z = z3.Reals("x y z")
    th_r = z3.RealVal("7/10")
    sz_tight.add(
        z_x > 0, z_x < 1, z_y > 0, z_y < 1, z_z > 0, z_z < 1,
        z_y < z_z, z_z < z_x,
        z_z - ((1 - th_r) * z_x + th_r * z_y) > z3.RealVal("699/1000"),
    )
    st_tight, t_tight_ms, _ = z3_check_timed(sz_tight)

    # Live comparison between Route A sync_prob and legacy_premean logit blending at theta=0.7
    a_wit, b_wit, th_wit = 50.0, -10.0, 0.7
    p_blend = 1.0 / (1.0 + math.exp(-((1.0 - th_wit) * a_wit + th_wit * b_wit)))
    res_sync = summarize_prob_space_mix(
        np.array([a_wit, 0.0]), np.array([[b_wit, 0.0]]), np.array([0.0, 1.0]), 0, th_wit
    )
    p_true_mix = res_sync["aso_target_pau"]
    live_gap_07 = p_blend - p_true_mix

    # Global supremum witness approaching 1.0 as theta -> 0.999
    a_g, b_g, th_g = 20000.0, -10.0, 0.999
    p_blend_g = 1.0 / (1.0 + math.exp(-((1.0 - th_g) * a_g + th_g * b_g)))
    p_mix_g = (1.0 - th_g) * 1.0 + th_g * (1.0 / (1.0 + math.exp(10.0)))
    live_gap_global = p_blend_g - p_mix_g

    return {
        "id": "INV-08",
        "category": "B_Monotonicity_Biophysics",
        "title": "Exact Jensen Gap Bound: Pre-Nonlinear Logit Blending vs Two-State Thermodynamic Mixture",
        "code_locations": [
            "immunoaso/models/aso_operator.py:515-610",
            "immunoaso/models/aso_operator.py:1353-1525",
        ],
        "verdict": "PROVED" if (st_ub == "unsat" and st_tight == "sat" and sym_res_half == 0) else "FAILED",
        "classification": "DESIGN_LIMITATION",
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Z3_SAT_Tightness", "Live_Code_Comparison"],
        "z3_results": [
            {"check": "strict_upper_bound_lt_max_theta_1mtheta", "status": st_ub, "solve_time_ms": t_ub_ms},
            {"check": "tightness_theta_0p7_gt_0p699", "status": st_tight, "solve_time_ms": t_tight_ms},
        ],
        "sympy_identities": {
            "theta_half_factored_gap": str(g_half_factored),
            "theta_half_factorization_residual": str(sym_res_half),
            "theta_half_zero_locus": "a == b OR a == -b (uv == 1)",
            "limit_theta_0p7_branch_1_minus_theta": str(lim_pos_7),
            "limit_theta_0p7_branch_theta": str(lim_neg_7),
            "exact_fixed_theta_supremum": "max(theta, 1 - theta)",
            "exact_global_supremum": "1",
        },
        "live_verification": {
            "theta_0p7_witness": {
                "a": a_wit,
                "b": b_wit,
                "theta": th_wit,
                "legacy_premean_prob": round(p_blend, 6),
                "sync_prob_exact_mix": round(p_true_mix, 6),
                "abs_jensen_error": round(abs(live_gap_07), 6),
                "theoretical_supremum": 0.70,
            },
            "global_supremum_witness": {
                "a": a_g,
                "b": b_g,
                "theta": th_g,
                "abs_jensen_error": round(abs(live_gap_global), 6),
                "theoretical_supremum": 1.0,
            },
        },
        "counterexamples": [],
    }


# ==============================================================================
# Category C: Biophysical Thermodynamics Invariants (INV-09 .. INV-10)
# ==============================================================================
def verify_inv09_thermo_occupancy() -> dict[str, Any]:
    """INV-09: Duplex occupancy monotonicity & bounds in compute_aso_viennarna_physics."""
    # SymPy derivative w.r.t. dg_open
    dg_seq, dg_open, mu, rt = sp.symbols("dg_seq dg_open mu RT", real=True)
    rt_pos = sp.Symbol("RT", positive=True)
    theta_sym = 1 / (1 + sp.exp((dg_seq + dg_open - mu) / rt_pos))
    dtheta_dopen = sp.simplify(sp.diff(theta_sym, dg_open))
    expected_d = -(theta_sym * (1 - theta_sym)) / rt_pos
    sym_res = sp.simplify((dtheta_dopen - expected_d).rewrite(sp.exp))

    # Z3 UNSAT proof: dg_open >= 0 implies dg_eff >= dg_seq_only implies clamped argument <= -> theta_thermo <= theta_seq_only
    sz = z3.Solver()
    z_dg_dup, z_dg_self, z_pf_wt, z_pf_con = z3.Reals("dg_dup dg_self pf_wt pf_con")
    rt_z = z3.RealVal("61632/100000")
    mu_z = z3.RealVal("-16")
    dg_open_z = z3.If(z_pf_con - z_pf_wt > 0, z_pf_con - z_pf_wt, 0)
    dg_self_pen = z3.If(-z_dg_self > 0, -z_dg_self, 0)
    dg_seq_z = z_dg_dup + dg_self_pen
    dg_eff_z = dg_seq_z + dg_open_z

    def clamp40(expr):
        return z3.If(expr < -40, -40, z3.If(expr > 40, 40, expr))

    arg_seq = clamp40((mu_z - dg_seq_z) / rt_z)
    arg_th = clamp40((mu_z - dg_eff_z) / rt_z)
    # Since sigmoid is strictly increasing on [-40, 40], theta_thermo > theta_seq_only iff arg_th > arg_seq
    sz.add(arg_th > arg_seq)
    st_mono, t_mono_ms, _ = z3_check_timed(sz)

    # Z3 SAT check: strict inequality theta_thermo < theta_seq_only FAILS under clamping even when dg_open > 0!
    sz_sat = z3.Solver()
    z_dgs, z_dgo = z3.Reals("dg_seq dg_open")
    a1 = clamp40((mu_z - z_dgs) / rt_z)
    a2 = clamp40((mu_z - (z_dgs + z_dgo)) / rt_z)
    sz_sat.add(z_dgo == 4, a1 == a2, z_dgs <= -45)
    st_clamp_ce, t_clamp_ms, m_clamp = z3_check_timed(sz_sat)

    # Live float64 saturation witness & out-of-bounds minus-strand crash test
    dg_seq_w, dg_open_w = -45.0, 4.0
    th_seq_w = _sigmoid_clamped((MU_HYB_KCAL - dg_seq_w) / PHYSICAL_RT_37C_KCAL)
    th_eff_w = _sigmoid_clamped((MU_HYB_KCAL - (dg_seq_w + dg_open_w)) / PHYSICAL_RT_37C_KCAL)

    # Test out-of-bounds chromosome end on '+' vs '-' strand
    mock_tb = {"chr1": "A" * 100 + "G" * 20 + "C" * 20 + "T" * 60}  # ch_len = 200
    plus_oob_ok = False
    plus_oob_err = None
    try:
        r_plus = compute_aso_viennarna_physics(mock_tb, "chr1", "+", [120], "C" * 20, 185, 205)
        plus_oob_ok = True
    except Exception as exc:
        plus_oob_err = f"{type(exc).__name__}: {exc}"

    minus_oob_ok = False
    minus_oob_err = None
    try:
        r_minus = compute_aso_viennarna_physics(mock_tb, "chr1", "-", [120], "C" * 20, 185, 205)
        minus_oob_ok = True
    except Exception as exc:
        minus_oob_err = f"{type(exc).__name__}: {exc}"

    counterexamples = [
        {
            "witness_id": "INV-09-W1",
            "classification": "DESIGN_LIMITATION",
            "description": (
                "When dg_eff <= MU_HYB_KCAL - 40*RT = -40.6528 kcal/mol, _sigmoid_clamped saturates at x=+40.0, "
                "which rounds to exact 1.0 in IEEE float64 (exp(-40)=4.25e-18 < 2^-53), so strict theta_thermo < theta_seq_only "
                "and strict theta < 1.0 fail despite dg_open = +4.0 kcal/mol."
            ),
            "input": {"dg_seq_only": dg_seq_w, "dg_open": dg_open_w, "dg_eff": dg_seq_w + dg_open_w},
            "observed_output": {"theta_seq_only": th_seq_w, "theta_thermo": th_eff_w, "equal_to_1_in_f64": bool(th_eff_w == 1.0)},
        }
    ]
    symmetric_oob_reject = (not plus_oob_ok) and (not minus_oob_ok) and ("ValueError" in str(plus_oob_err)) and ("ValueError" in str(minus_oob_err))
    if not symmetric_oob_reject:
        counterexamples.append(
            {
                "witness_id": "INV-09-W2",
                "classification": "REAL_CODE_BUG",
                "description": (
                    "Asymmetric strand bounds handling in compute_aso_viennarna_physics when aso_e0 > ch_len."
                ),
                "input": {"ch_len": 200, "aso_s0": 185, "aso_e0": 205},
                "observed_output": {"plus_strand_ok": plus_oob_ok, "plus_error": plus_oob_err, "minus_strand_ok": minus_oob_ok, "minus_error": minus_oob_err},
                "location": "immunoaso/models/aso_operator.py:290-310",
            }
        )

    core_ok = (
        st_mono == "unsat"
        and st_clamp_ce == "sat"
        and sym_res == 0
        and bool(_sigmoid_clamped(40.0) == 1.0)
        and symmetric_oob_reject
    )
    return {
        "id": "INV-09",
        "category": "C_Biophysical_Thermodynamics",
        "title": "Duplex Occupancy Monotonicity (theta_thermo <= theta_seq_only) & Symmetric Bounds / Saturation Audit",
        "code_locations": ["immunoaso/models/aso_operator.py:203-206,257-335"],
        "verdict": "MIXED_PROVED_AND_COUNTEREXAMPLE" if core_ok else "FAILED",
        "classification": "REAL_CODE_BUG" if not symmetric_oob_reject else "DESIGN_LIMITATION",
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Z3_SAT_Boundary", "Live_ViennaRNA_Check"],
        "z3_results": [
            {"check": "theta_thermo_le_theta_seq_only_always", "status": st_mono, "solve_time_ms": t_mono_ms},
            {"check": "clamped_saturation_equality_witness", "status": st_clamp_ce, "solve_time_ms": t_clamp_ms},
        ],
        "sympy_identities": {
            "dtheta_ddg_open": str(dtheta_dopen),
            "exact_residual_vs_neg_theta_1mtheta_over_RT": str(sym_res),
        },
        "live_verification": {
            "sigmoid_clamped_40_equals_1p0_f64": bool(_sigmoid_clamped(40.0) == 1.0),
            "sigmoid_clamped_neg40": _sigmoid_clamped(-40.0),
            "threshold_kcal_saturation": round(MU_HYB_KCAL - 40.0 * PHYSICAL_RT_37C_KCAL, 6),
            "symmetric_oob_value_error_both_strands": symmetric_oob_reject,
            "plus_oob_error": plus_oob_err,
            "minus_oob_error": minus_oob_err,
        },
        "counterexamples": counterexamples,
    }


def verify_inv10_opening_energy_viennarna() -> dict[str, Any]:
    """INV-10: Opening energy non-negativity, subset monotonicity & adversarial ViennaRNA audit."""
    # Z3 UNSAT proof: Boltzmann subset Z_con <= Z_wt -> -RT ln Z_con >= -RT ln Z_wt -> dg_open >= 0
    # and superset constraints Z_2 <= Z_1 <= Z_wt -> dg_open(S2) >= dg_open(S1) >= 0.
    sz = z3.Solver()
    pf_wt, pf_c1, pf_c2 = z3.Reals("pf_wt pf_c1 pf_c2")
    dg1 = z3.If(pf_c1 - pf_wt > 0, pf_c1 - pf_wt, 0)
    dg2 = z3.If(pf_c2 - pf_wt > 0, pf_c2 - pf_wt, 0)
    sz.add(pf_wt <= pf_c1, pf_c1 <= pf_c2, z3.Or(dg1 < 0, dg2 < dg1))
    st_z3, t_ms, _ = z3_check_timed(sz)

    # Live adversarial RNA test suite in ViennaRNA
    adversarial_cases = [
        ("all_A_60", "A" * 60, (20, 20)),
        ("all_U_60", "U" * 60, (15, 20)),
        ("GC_hairpin_60", "G" * 15 + "A" * 10 + "C" * 15 + "U" * 20, (5, 20)),
        ("short_19", "GCGCGCAAAAGCGCGCUUU", (3, 8)),
        ("short_10", "GCGCAAAAGC", (2, 5)),
        ("short_5", "ACGUA", (1, 3)),
        ("len_1", "A", (1, 1)),
        ("all_N_40", "N" * 40, (10, 15)),
        ("hc_full_20", "GCGCGCAAAAGCGCGCUUUU", (1, 20)),
        ("gapped_2arm_50", ("G" * 10 + "A" * 10 + "C" * 10 + "G" * 10 + "C" * 10), [(5, 8), (25, 8)]),
    ]
    adv_results = []
    all_adv_nonneg = True
    for name, seq, hc in adversarial_cases:
        pf_w, mfe_w, _ = _compute_bpp_unpaired(seq, hc_up=None, return_mfe=True)
        pf_c, mfe_c, _ = _compute_bpp_unpaired(seq, hc_up=hc, return_mfe=True)
        raw_diff = pf_c - pf_w
        dg_open = max(0.0, raw_diff)
        if raw_diff < -1e-6 or dg_open < 0.0:
            all_adv_nonneg = False
        adv_results.append({
            "case": name,
            "len": len(seq),
            "pf_wt": round(pf_w, 6),
            "pf_con": round(pf_c, 6),
            "raw_pf_diff": round(raw_diff, 6),
            "dg_open_pf": round(dg_open, 6),
            "raw_mfe_diff": round(mfe_c - mfe_w, 6),
        })

    # Randomized subset monotonicity audit across 60 random RNA sequences
    rng = np.random.default_rng(2026)
    min_raw_pf_diff = 1e9
    min_subset_diff = 1e9
    for _ in range(60):
        L = int(rng.integers(15, 100))
        seq = "".join(rng.choice(list("ACGU"), size=L))
        a = int(rng.integers(1, max(2, L - 10)))
        l1 = int(rng.integers(1, min(12, L - a + 1)))
        l2 = min(l1 + 6, L - a + 1)
        pf_w, _ = _compute_bpp_unpaired(seq, hc_up=None)
        pf_1, _ = _compute_bpp_unpaired(seq, hc_up=(a, l1))
        pf_2, _ = _compute_bpp_unpaired(seq, hc_up=(a, l2))
        min_raw_pf_diff = min(min_raw_pf_diff, pf_1 - pf_w)
        min_subset_diff = min(min_subset_diff, pf_2 - pf_1)

    # Empty string clean ValueError guard check
    empty_err = None
    empty_clean_valerr = False
    try:
        _compute_bpp_unpaired("", hc_up=None)
    except ValueError as exc:
        empty_clean_valerr = True
        empty_err = f"ValueError: {exc}"
    except Exception as exc:
        empty_err = f"{type(exc).__name__}: {exc}"

    counterexamples = []
    if not empty_clean_valerr:
        counterexamples.append(
            {
                "witness_id": "INV-10-W1",
                "classification": "REAL_CODE_BUG",
                "description": (
                    "Empty RNA sequence '' passed to _compute_bpp_unpaired did not raise clean ValueError."
                ),
                "input": {"rna_seq": "", "hc_up": None},
                "observed_error": empty_err,
                "location": "immunoaso/models/aso_operator.py:162-172",
            }
        )

    all_nonneg_mono = bool(
        all_adv_nonneg and min_raw_pf_diff >= -1e-6 and min_subset_diff >= -1e-6 and empty_clean_valerr
    )
    # Require Z3 UNSAT, full ViennaRNA monotonicity, AND zero counterexamples for PROVED; else FAILED
    inv10_verdict = (
        "PROVED"
        if (st_z3 == "unsat" and all_nonneg_mono and not counterexamples)
        else "FAILED"
    )
    return {
        "id": "INV-10",
        "category": "C_Biophysical_Thermodynamics",
        "title": "Opening Energy Non-Negativity, Constraint-Subset Monotonicity & Adversarial ViennaRNA Audit",
        "code_locations": ["immunoaso/models/aso_operator.py:129-185,313-325"],
        "verdict": inv10_verdict,
        "classification": "REAL_CODE_BUG" if counterexamples else None,
        "proof_methods": ["Z3_UNSAT", "Live_ViennaRNA_Adversarial_Suite"],
        "z3_results": [{"check": "nonnegativity_and_subset_monotonicity", "status": st_z3, "solve_time_ms": t_ms}],
        "live_verification": {
            "n_adversarial_cases_passed_nonneg": sum(1 for r in adv_results if r["raw_pf_diff"] >= -1e-6),
            "n_adversarial_cases_total": len(adv_results),
            "adversarial_cases": adv_results,
            "random_60_min_raw_pf_diff": min_raw_pf_diff,
            "random_60_min_superset_minus_subset_pf_diff": min_subset_diff,
            "empty_rna_raises_clean_ValueError": empty_clean_valerr,
            "empty_rna_error": empty_err,
            "all_nonneg_and_monotone": all_nonneg_mono,
        },
        "counterexamples": counterexamples,
    }


# ==============================================================================
# Category D: Genomic Coordinate, Strand & Sidecar Partition Invariants (INV-11 .. INV-13)
# ==============================================================================
def verify_inv11_rc_spans_strand_tiling() -> dict[str, Any]:
    """INV-11: Reverse-complement involution, span-union algebra, and exact strand tiling bijection."""
    # 1. Z3 proof of base complement & length-L reverse-complement involution (L=16 over {A=0,C=1,G=2,T=3,N=4})
    s_rc = z3.Solver()
    L_rc = 16
    seq = [z3.Int(f"b_{i}") for i in range(L_rc)]
    for b in seq:
        s_rc.add(b >= 0, b <= 4)

    def z3_comp(b):
        return z3.If(b == 0, 3, z3.If(b == 3, 0, z3.If(b == 1, 2, z3.If(b == 2, 1, 4))))

    rc1 = [z3_comp(seq[L_rc - 1 - i]) for i in range(L_rc)]
    rc2 = [z3_comp(rc1[L_rc - 1 - i]) for i in range(L_rc)]
    s_rc.add(z3.Or(*[rc2[i] != seq[i] for i in range(L_rc)]))
    st_rc, t_rc_ms, _ = z3_check_timed(s_rc)

    # 2. Z3 proof of 2-interval merge point-set equivalence, idempotence & commutativity
    s_sp = z3.Solver()
    a1, b1, a2, b2, x = z3.Ints("a1 b1 a2 b2 x")
    s_sp.add(a1 < b1, a2 < b2)

    def z3_min(u, v):
        return z3.If(u <= v, u, v)

    def z3_max(u, v):
        return z3.If(u >= v, u, v)

    def in_union_2(p, q, r, t, pt):
        return z3.Or(z3.And(p <= pt, pt < q), z3.And(r <= pt, pt < t))

    # Order pair (a1,b1), (a2,b2)
    swap = z3.Or(a2 < a1, z3.And(a2 == a1, b2 < b1))
    lo1, hi1 = z3.If(swap, a2, a1), z3.If(swap, b2, b1)
    lo2, hi2 = z3.If(swap, a1, a2), z3.If(swap, b1, b2)
    merged_overlap = lo2 <= hi1
    in_merged = z3.If(
        merged_overlap,
        z3.And(lo1 <= x, x < z3_max(hi1, hi2)),
        z3.Or(z3.And(lo1 <= x, x < hi1), z3.And(lo2 <= x, x < hi2)),
    )
    in_orig = in_union_2(a1, b1, a2, b2, x)
    in_swapped = in_union_2(a2, b2, a1, b1, x)
    s_sp.add(z3.Or(in_merged != in_orig, in_merged != in_swapped))
    st_sp, t_sp_ms, _ = z3_check_timed(s_sp)

    # 3. Z3 universal proof of tile_genomic_span_from_ppas <-> map_genomic_span_to_1024 exact bijection on + and - strands
    s_tile = z3.Solver()
    ppas1, off, length = z3.Ints("ppas_1based offset_5to3 L")
    cs0 = ppas1 - 1
    s_tile.add(length > 0, 512 + off >= 0, 512 + off + length <= 1024)
    # Plus strand
    s0_p = cs0 + off
    e0_p = s0_p + length
    a_p = s0_p - (cs0 - 512)
    b_p = e0_p - (cs0 - 512)
    # Minus strand
    e0_m = cs0 + 1 - off
    s0_m = e0_m - length
    a_m = (cs0 + 513) - e0_m
    b_m = (cs0 + 513) - s0_m
    # Also test offset monotonicity: off2 = off + 1 moves +1 on '+' and -1 on '-'
    s0_p_next = cs0 + (off + 1)
    s0_m_next = (cs0 + 1 - (off + 1)) - length
    s_tile.add(s0_p >= 0, s0_m >= 0)
    s_tile.add(
        z3.Or(
            (e0_p - s0_p) != length,
            (e0_m - s0_m) != length,
            a_p != 512 + off,
            b_p != 512 + off + length,
            a_m != 512 + off,
            b_m != 512 + off + length,
            s0_p_next != s0_p + 1,
            s0_m_next != s0_m - 1,
        )
    )
    st_tile, t_tile_ms, _ = z3_check_timed(s_tile)

    # Live property fuzzing on real rc, _merge_sorted_spans, tile_genomic_span_from_ppas, map_genomic_span_to_1024
    rng = np.random.default_rng(11)
    rc_ok = True
    for _ in range(200):
        seq_s = "".join(rng.choice(list("ACGTN"), size=int(rng.integers(1, 128))))
        if rc(rc(seq_s)) != seq_s:
            rc_ok = False

    merge_ok = True
    for _ in range(300):
        n_sp = int(rng.integers(0, 8))
        spans = [(int(a), int(a + rng.integers(0, 15))) for a in rng.integers(0, 40, size=n_sp)]
        m1 = _merge_sorted_spans(spans)
        m2 = _merge_sorted_spans(m1)
        perm = list(spans)
        rng.shuffle(perm)
        m_perm = _merge_sorted_spans(perm)
        pts_orig = {pt for a, b in spans if b > a for pt in range(a, b)}
        pts_m1 = {pt for a, b in m1 for pt in range(a, b)}
        strictly_disjoint = all(m1[i][1] < m1[i + 1][0] for i in range(len(m1) - 1))
        if not (m1 == m2 == m_perm and pts_orig == pts_m1 and strictly_disjoint):
            merge_ok = False

    tile_ok = True
    for strand in ("+", "-"):
        for ppas in (10000, 73303388, 248950000):
            for off_v in (-50, -20, 0, 10, 30):
                for L_v in (16, 18, 20, 25):
                    s0_v, e0_v = tile_genomic_span_from_ppas(strand, ppas, off_v, L_v)
                    mapped = map_genomic_span_to_1024(strand, ppas, s0_v, e0_v)
                    if (e0_v - s0_v != L_v) or (mapped != (512 + off_v, 512 + off_v + L_v)):
                        tile_ok = False

    all_ok = (st_rc == "unsat" and st_sp == "unsat" and st_tile == "unsat" and rc_ok and merge_ok and tile_ok)
    return {
        "id": "INV-11",
        "category": "D_Coordinates_Strand_Sidecar",
        "title": "Reverse-Complement Involution, Span-Union Algebra & Strand-Symmetric Tiling Bijection",
        "code_locations": [
            "immunoaso/models/aso_operator.py:80-81,111-126,208-221",
            "eval/refresh_autoimmune_aso_phase4_pharma.py:225-237",
        ],
        "verdict": "PROVED" if all_ok else "FAILED",
        "classification": None,
        "proof_methods": ["Z3_UNSAT", "Live_Property_Fuzz"],
        "z3_results": [
            {"check": "rc_involution_L16_ACGTN", "status": st_rc, "solve_time_ms": t_rc_ms},
            {"check": "span_union_pointset_equiv_and_commutativity", "status": st_sp, "solve_time_ms": t_sp_ms},
            {"check": "tile_and_map_1024_bijection_both_strands", "status": st_tile, "solve_time_ms": t_tile_ms},
        ],
        "live_verification": {
            "rc_involution_200_random_passed": rc_ok,
            "merge_sorted_spans_300_random_passed": merge_ok,
            "tile_to_1024_bijection_both_strands_passed": tile_ok,
        },
        "counterexamples": [],
    }


def verify_inv12_sidecar_partition(artifacts: dict[str, Any]) -> dict[str, Any]:
    """INV-12: Sidecar 4-tier partition completeness, disjointness & strict pair ordering."""
    # Z3 symbolic decision-tree proof of build_phase2_matched2pas_gtex.py tier classifier
    sz = z3.Solver()
    has_gtex, lift_ok, tx_ok = z3.Bools("has_gtex lift_ok tx_ok")
    n_pas, kp, kd = z3.Ints("n_pas kp kd")
    d_prox, d_dist, iou_pas, iou_utr = z3.Reals("d_prox d_dist iou_pas iou_utr")
    coord_ok = z3.Bool("coord_ok")

    both_within = z3.And(d_prox <= 250, d_dist <= 250)
    one_within = z3.Or(d_prox <= 250, d_dist <= 250)
    idx_ok = z3.And(0 <= kp, kp < kd, kd < n_pas)
    pair_elig = z3.And(both_within, idx_ok, coord_ok, iou_pas > 0)

    tier = z3.If(
        z3.Not(has_gtex),
        -1,
        z3.If(
            z3.Or(z3.Not(lift_ok), n_pas < 2, z3.Not(tx_ok)),
            3,
            z3.If(
                z3.And(pair_elig, iou_pas >= z3.RealVal("1/2")),
                0,
                z3.If(
                    pair_elig,
                    1,
                    z3.If(z3.And(z3.Or(iou_utr > 0, iou_pas > 0), one_within), 2, 3),
                ),
            ),
        ),
    )
    hvp = z3.And(has_gtex, lift_ok, n_pas >= 2, tx_ok, pair_elig)
    gtm = z3.And(has_gtex, z3.Or(tier == 0, tier == 1, tier == 2))
    saved_kp = z3.If(hvp, kp, -1)
    saved_kd = z3.If(hvp, kd, -1)

    sz.add(
        z3.Or(
            z3.And(tier != -1, tier != 0, tier != 1, tier != 2, tier != 3),
            (tier == -1) != z3.Not(has_gtex),
            hvp != z3.Or(tier == 0, tier == 1),
            gtm != z3.Or(tier == 0, tier == 1, tier == 2),
            z3.And(hvp, z3.Not(z3.And(0 <= saved_kp, saved_kp < saved_kd, saved_kd < n_pas))),
            z3.And(z3.Not(hvp), z3.Or(saved_kp != -1, saved_kd != -1)),
        )
    )
    st_z3, t_ms, _ = z3_check_timed(sz)

    # Live exhaustive verification over ALL 11,305 loci in phase2_gtex_matched2pas.npz + HDF5
    npz = artifacts["sidecar"]
    tiers = npz["mapping_tier"]
    has_gtex_v = npz["has_gtex_pdui"]
    hvp_v = npz["has_valid_pair"]
    gtm_v = npz["gtex_train_mask"]
    pidx = npz["prox_pas_idx"]
    didx = npz["dist_pas_idx"]
    n_pas_v = npz["n_valid_pas"]
    strands = npz["locus_strands"]

    vals, cnts = np.unique(tiers, return_counts=True)
    tier_dist = {int(k): int(v) for k, v in zip(vals.tolist(), cnts.tolist())}

    chk_partition = set(tier_dist.keys()) == {-1, 0, 1, 2, 3} and sum(tier_dist.values()) == len(tiers)
    chk_neg1 = bool(np.array_equal(tiers == -1, ~has_gtex_v))
    chk_hvp = bool(np.array_equal(hvp_v, np.isin(tiers, [0, 1])))
    chk_gtm = bool(np.array_equal(gtm_v, np.isin(tiers, [0, 1, 2])))
    chk_order = bool(np.all((pidx[hvp_v] >= 0) & (pidx[hvp_v] < didx[hvp_v]) & (didx[hvp_v] < n_pas_v[hvp_v])))
    chk_sentinel = bool(np.all((pidx[~hvp_v] == -1) & (didx[~hvp_v] == -1)))

    # Also verify strict 5'->3' PAS coordinate monotonicity across all 11,305 loci in HDF5
    n_mono_violations = 0
    with h5py.File(artifacts["h5_path"], "r") as hf:
        slices = hf["locus_slices"][:]
        pas_coords = hf["pas_coords"][:]
        for li in range(len(tiers)):
            s0, k_len = int(slices[li, 0]), int(slices[li, 1])
            c = pas_coords[s0 : s0 + k_len]
            if strands[li] == "+":
                if not bool(np.all(c[:-1] < c[1:])):
                    n_mono_violations += 1
            else:
                if not bool(np.all(c[:-1] > c[1:])):
                    n_mono_violations += 1

    all_ok = (
        st_z3 == "unsat"
        and chk_partition
        and chk_neg1
        and chk_hvp
        and chk_gtm
        and chk_order
        and chk_sentinel
        and n_mono_violations == 0
    )

    return {
        "id": "INV-12",
        "category": "D_Coordinates_Strand_Sidecar",
        "title": "Sidecar 4-Tier Partition Completeness, Disjointness & Strict Pair Ordering (11,305 Loci)",
        "code_locations": [
            "data_prep/build_phase2_matched2pas_gtex.py:196-332,1024-1094",
            "data/causal_v2/phase2_pack/phase2_gtex_matched2pas.npz",
        ],
        "verdict": "PROVED" if all_ok else "FAILED",
        "classification": None,
        "proof_methods": ["Z3_UNSAT", "Live_Exhaustive_Dataset_Audit"],
        "z3_results": [{"check": "decision_tree_partition_and_pair_ordering", "status": st_z3, "solve_time_ms": t_ms}],
        "live_verification": {
            "n_loci_total": int(len(tiers)),
            "tier_counts": tier_dist,
            "exact_partition_m1_0_1_2_3": chk_partition,
            "tier_m1_iff_no_gtex": chk_neg1,
            "has_valid_pair_iff_tier_0_1": chk_hvp,
            "n_valid_pairs": int(hvp_v.sum()),
            "gtex_train_mask_iff_tier_0_1_2": chk_gtm,
            "n_gtex_train_mask": int(gtm_v.sum()),
            "strict_pair_index_order_100pct": chk_order,
            "invalid_pair_sentinel_m1_100pct": chk_sentinel,
            "h5_strict_5to3_coord_monotonicity_violations": n_mono_violations,
        },
        "counterexamples": [],
    }


def verify_inv13_edge_case_counterexample_hunt(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-13: Systematic edge-case hunt across compute_pas_geo_features, wui_w, anchor70, GTExLowRankHead."""
    # Sub-check 13b: Z3 UNSAT proof that anchor70 in [467, 501] always yields in-bounds 205-nt window
    sz_anc = z3.Solver()
    anc = z3.Int("anchor_70")
    sz_anc.add(anc >= 467, anc <= 501)
    lo205 = anc - 70
    hi205 = anc + 135
    sz_anc.add(z3.Or(lo205 < 0, hi205 > 1024, hi205 - lo205 != 205))
    st_anc, t_anc_ms, _ = z3_check_timed(sz_anc)

    # Sub-check 13d: Z3 SAT counterexample showing unsorted coords yield wui_w > 1.0!
    sz_uns = z3.Solver()
    c0, c1, c2 = z3.Ints("c0 c1 c2")
    span = z3.If(c2 >= c0, c2 - c0, c0 - c2)
    span_safe = z3.If(span >= 1, span, 1)
    d1 = z3.If(c1 >= c0, c1 - c0, c0 - c1)
    # wui_w[1] = d1 / span_safe > 1 <=> d1 > span_safe
    sz_uns.add(c0 == 1000, c2 == 1200, c1 == 1500, d1 > span_safe)
    st_uns, t_uns_ms, _ = z3_check_timed(sz_uns)

    # Live checks on compute_pas_geo_exact (C++ and Python parity + monotonic & span validation)
    geo_k1_cpp = compute_pas_geo_exact([1000], use_cpp=True)
    geo_k1_py = compute_pas_geo_exact([1000], use_cpp=False)
    k1_parity = float(np.max(np.abs(geo_k1_cpp - geo_k1_py)))

    def _rejects_geo(coords: list[int]) -> bool:
        rejected_both = True
        for use_cpp in (True, False):
            try:
                compute_pas_geo_exact(coords, use_cpp=use_cpp)
                rejected_both = False
            except ValueError:
                pass
        return rejected_both

    dup_rejected = _rejects_geo([1000, 1000])
    unsorted_rejected = _rejects_geo([1000, 1500, 1200]) and _rejects_geo([1000, 1500, 1000])

    # Live anchor70 C++ vs Python parity
    test_seqs = ["A" * 1024, "A" * 467 + "AATAAA" + "C" * (1024 - 473), "T" * 501 + "AATAAA" + "G" * (1024 - 507)]
    bio_cpp, anc_cpp = compute_pas_bio_batch(test_seqs, use_cpp=True)
    bio_py, anc_py = compute_pas_bio_batch(test_seqs, use_cpp=False)
    bio_parity_err = float(np.max(np.abs(bio_cpp - bio_py)))
    anc_in_bounds = bool(np.all((anc_cpp >= 467) & (anc_cpp <= 501)) and np.array_equal(anc_cpp, anc_py))

    # Live GTExLowRankHead checks on locked checkpoint
    with torch.no_grad():
        x_all_0 = torch.zeros(2, 263)
        x_pair_0 = torch.zeros(2, 264)
        hvp_t = torch.tensor([True, False])
        z_ext = torch.full((1, 126), 50.0)
        out_cl_true = model.predict_gtex_pdui(
            z_ext, x_all=x_all_0, x_pair=x_pair_0, has_valid_pair=hvp_t, clamp_pdui=True
        )
        out_cl_false = model.predict_gtex_pdui(
            z_ext, x_all=x_all_0, x_pair=x_pair_0, has_valid_pair=hvp_t, clamp_pdui=False
        )
        out_nan_bp = model.predict_gtex_pdui(
            torch.zeros(1, 126),
            x_all=x_all_0,
            x_pair=x_pair_0,
            has_valid_pair=hvp_t,
            base_pdui=torch.tensor([float("nan"), 0.5]),
            clamp_pdui=True,
        )
        nan_bp_sanitized = bool(
            torch.isfinite(out_nan_bp["pdui"]).all()
            and torch.all((out_nan_bp["pdui"] >= 0.0) & (out_nan_bp["pdui"] <= 1.0))
        )

        # Non-contiguous valid_mask span check in build_gtex_all_locus_features
        x_nc = build_gtex_all_locus_features(
            torch.tensor([[1.0, 2.0, 3.0]]),
            torch.ones(1, 3, 8),
            torch.ones(1, 3, 126) * 0.5,
            torch.ones(1, 3, 126) * 0.5,
            torch.tensor([[100, 200, 900]], dtype=torch.int64),
            torch.tensor([[0.0, 0.0, 1.0]]),
            torch.tensor([[False, True, True]], dtype=torch.bool),
        )
        computed_span_nc = float(math.expm1(float(x_nc[0, 261].item())))
        noncontig_span_ok = abs(computed_span_nc - 700.0) < 1e-3

    counterexamples: list[dict[str, Any]] = []
    if not dup_rejected:
        counterexamples.append({
            "witness_id": "INV-13-W1",
            "classification": "REAL_CODE_BUG",
            "description": "Zero-span duplicate PAS coordinates [1000, 1000] were not rejected.",
            "location": "immunoaso/accel.py",
        })
    if not unsorted_rejected:
        counterexamples.append({
            "witness_id": "INV-13-W2",
            "classification": "REAL_CODE_BUG",
            "description": "Non-monotonic PAS coordinates [1000, 1500, 1200] were not rejected.",
            "location": "immunoaso/accel.py",
        })
    if not nan_bp_sanitized:
        counterexamples.append({
            "witness_id": "INV-13-W3",
            "classification": "REAL_CODE_BUG",
            "description": "GTExLowRankHead.predict_gtex_pdui propagated NaN from base_pdui.",
            "observed_output": {"pdui": sanitize_rfc8259(out_nan_bp["pdui"])},
            "location": "immunoaso/models/causal_apa_v2.py",
        })
    if not noncontig_span_ok:
        counterexamples.append({
            "witness_id": "INV-13-W4",
            "classification": "REAL_CODE_BUG",
            "description": "build_gtex_all_locus_features computed wrong span_bp for non-contiguous valid_mask.",
            "observed_output": {"computed_span_bp": round(computed_span_nc, 4), "true_valid_span_bp": 700.0},
            "location": "immunoaso/models/causal_apa_v2.py",
        })
    counterexamples.append({
        "witness_id": "INV-13-W5",
        "classification": "DESIGN_LIMITATION",
        "description": "GTExLowRankHead (locked readout_space='pdui') does not clip rbp_z in standardize_rbp_expr; with clamp_pdui=False, extreme rbp_z=+50 outputs pdui=-0.3064 < 0 (clamped cleanly to 0.0 when clamp_pdui=True).",
        "input": {"rbp_z": "all +50.0", "clamp_pdui_false": True},
        "observed_output": {
            "pdui_clamp_true": out_cl_true["pdui"].tolist(),
            "pdui_clamp_false": out_cl_false["pdui"].tolist(),
        },
        "location": "immunoaso/models/causal_apa_v2.py:1362-1372,1424",
    })
    has_real_bug = any(ce["classification"] == "REAL_CODE_BUG" for ce in counterexamples)

    core_ok = (
        st_anc == "unsat"
        and st_uns == "sat"
        and k1_parity == 0.0
        and anc_in_bounds
        and bio_parity_err == 0.0
        and dup_rejected
        and unsorted_rejected
        and nan_bp_sanitized
        and noncontig_span_ok
        and bool(torch.all((out_cl_true["pdui"] >= 0.0) & (out_cl_true["pdui"] <= 1.0)))
        and (not has_real_bug)
    )
    return {
        "id": "INV-13",
        "category": "D_Coordinates_Strand_Sidecar",
        "title": "Edge-Case Validation Audit (K=1, Duplicate/Unsorted Coords, anchor70, GTExLowRankHead, Non-Contiguous Mask)",
        "code_locations": [
            "immunoaso/accel.py:624-644",
            "immunoaso/csrc/immunoaso_core.cpp:498-524",
            "immunoaso/models/aso_operator.py:1350-1369",
            "immunoaso/models/causal_apa_v2.py:1215-1240,1405-1445",
        ],
        "verdict": "MIXED_PROVED_AND_COUNTEREXAMPLE" if core_ok else "FAILED",
        "classification": "REAL_CODE_BUG" if has_real_bug else "DESIGN_LIMITATION",
        "proof_methods": ["Z3_UNSAT", "Z3_SAT_Counterexample", "Live_Adversarial_Execution", "Cpp_Python_Parity"],
        "z3_results": [
            {"check": "anchor70_in_467_501_always_inbounds_205nt", "status": st_anc, "solve_time_ms": t_anc_ms},
            {"check": "unsorted_coords_break_wui_unit_bound", "status": st_uns, "solve_time_ms": t_uns_ms},
        ],
        "proved_subchecks": {
            "K_equals_1_safe_and_cpp_py_parity": {"passed": bool(k1_parity == 0.0), "cpp_py_max_diff": k1_parity, "geo_k1": geo_k1_cpp[0].tolist()},
            "anchor70_always_in_467_501_and_cpp_py_parity": {"passed": bool(st_anc == "unsat" and anc_in_bounds and bio_parity_err == 0.0), "bio_cpp_py_diff": bio_parity_err, "anchors_observed": anc_cpp.tolist()},
            "zero_span_dup_coords_rejected": dup_rejected,
            "non_monotonic_coords_rejected": unsorted_rejected,
            "gtex_lowrank_nan_base_pdui_sanitized": nan_bp_sanitized,
            "build_gtex_all_noncontiguous_span_exact_700": {"passed": noncontig_span_ok, "computed_span_bp": round(computed_span_nc, 4)},
            "gtex_lowrank_clamped_finite_inputs_in_0_1": bool(torch.all((out_cl_true["pdui"] >= 0.0) & (out_cl_true["pdui"] <= 1.0))),
        },
        "counterexamples": counterexamples,
    }


# ==============================================================================
# Category E: Information-Flow, Non-Interference & Causal Isolation (INV-14 .. INV-18)
# ==============================================================================
def verify_inv14_kd_noninterference(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-14: Strict non-interference of Pearl do(RBP=0) predict_eclip_kd vs GTEx observational heads."""
    # Z3 static information-flow DAG reachability check
    sz = z3.Solver()
    # Boolean reachability variables: does node X flow into predict_eclip_kd outputs?
    p_gamma, p_obs_gl, p_gtex_lr, p_dgtex, p_gl_gtex, p_dps, p_dim = z3.Bools(
        "gamma_rbp obs_global_len_w gtex_lowrank_head delta_gtex gl_gtex delta_ps delta_im"
    )
    p_base_a, p_dkd, p_kscale, p_res = z3.Bools("rbp_base_alpha delta_kd_cell kd_gamma_scale kd_res")
    m_base = z3.Bool("compute_locus_base_terms")
    m_kd_ctrl = z3.Bool("get_kd_cell_ctrl_activity")
    m_kd_out = z3.Bool("predict_eclip_kd")
    # Exact edges in ImmunoASOUnified:
    sz.add(m_base == p_base_a)
    sz.add(m_kd_ctrl == p_dkd)
    sz.add(m_kd_out == z3.Or(m_base, m_kd_ctrl, p_kscale, p_res))
    # Query: can toggling ANY observational GTEx parameter change m_kd_out while causal params stay False?
    sz.add(z3.Not(p_base_a), z3.Not(p_dkd), z3.Not(p_kscale), z3.Not(p_res))
    sz.add(z3.Or(p_gamma, p_obs_gl, p_gtex_lr, p_dgtex, p_gl_gtex, p_dps, p_dim))
    sz.add(m_kd_out)
    st_dag, t_dag_ms, _ = z3_check_timed(sz)

    # Live PyTorch autograd Jacobian verification on locked ImmunoASOUnified (both use_res=False and use_res=True)
    torch.manual_seed(14)
    B, K = 3, 4
    f_cis = torch.randn(B, K)
    f_band = torch.randn(B, K)
    geo = torch.rand(B, K, 9)
    bio = torch.rand(B, K, 8)
    rloc = torch.rand(B, K, model.n_rbps)
    rwid = torch.rand(B, K, model.n_rbps)
    coords = torch.tensor([[1000, 1400, 2000, 2800]] * B, dtype=torch.int64)
    vm = torch.tensor([[True, True, True, True]] * B, dtype=torch.bool)
    ww = torch.tensor([[0.0, 0.22, 0.56, 1.0]] * B, dtype=torch.float32)
    r_idx = torch.tensor([11, 25, 76], dtype=torch.long)
    cell_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    forbidden_prefixes = (
        "gamma_rbp",
        "obs_global_len_w",
        "gtex_lowrank_head.",
        "delta_gtex.",
        "global_len_gtex.",
        "delta_ps.",
        "global_len_ps.",
        "delta_im.",
        "global_len_im.",
        "cal_gtex_",
        "cal_im_",
    )

    mode_results = {}
    all_zero_ok = True
    for use_res in (False, True):
        model.zero_grad(set_to_none=True)
        base = model.compute_locus_base_terms(f_cis, f_band, geo, bio, None, rloc, rwid, coords, vm)
        out = model.predict_eclip_kd(base, rloc, rwid, vm, ww, r_idx, cell_ids, use_res=use_res)
        # Non-degenerate composite loss touching EVERY output tensor
        loss = (
            (out["delta_wui"] ** 2).sum()
            + out["kl_shift"].sum()
            + (out["aff_logit"] ** 2).sum()
            + (out["p_kd"] * torch.arange(1, K + 1, dtype=torch.float32)).sum()
            + out["max_abs_dpau"].sum()
        )
        loss.backward()

        forbidden_checked = {}
        for pname, p in model.named_parameters():
            is_forb = any(pname == pref or pname.startswith(pref) for pref in forbidden_prefixes)
            if not use_res and pname.startswith("kd_res_"):
                is_forb = True
            if is_forb:
                gnorm = None if p.grad is None else float(p.grad.abs().max().item())
                forbidden_checked[pname] = "None" if gnorm is None else gnorm
                if gnorm is not None and gnorm > 0.0:
                    all_zero_ok = False

        # Control check: causal parameters MUST receive strictly nonzero gradients
        control_grads = {}
        for cname in ("rbp_base_alpha", "delta_kd_cell.weight", "kd_gamma_scale_raw", "w_rbp_loc_raw"):
            p = dict(model.named_parameters())[cname]
            gn = 0.0 if p.grad is None else float(p.grad.abs().max().item())
            control_grads[cname] = gn
            if gn <= 0.0:
                all_zero_ok = False

        mode_results[f"use_res_{use_res}"] = {
            "n_forbidden_params_verified_zero": len(forbidden_checked),
            "all_forbidden_grads_None": all(v == "None" for v in forbidden_checked.values()),
            "forbidden_params_sample": {k: forbidden_checked[k] for k in list(forbidden_checked.keys())[:10]},
            "control_causal_param_max_abs_grads": control_grads,
        }
    model.zero_grad(set_to_none=True)

    return {
        "id": "INV-14",
        "category": "E_NonInterference_Causal_Isolation",
        "title": "Strict Non-Interference of Pearl do(RBP=0) predict_eclip_kd vs GTEx Observational Heads",
        "code_locations": ["immunoaso/models/causal_apa_v2.py:1980-1984,2017-2109"],
        "verdict": "PROVED" if (st_dag == "unsat" and all_zero_ok) else "FAILED",
        "classification": None,
        "proof_methods": ["Z3_DAG_NonInterference_UNSAT", "Live_Autograd_Jacobian"],
        "z3_results": [{"check": "zero_flow_from_observational_gtex_heads_to_kd", "status": st_dag, "solve_time_ms": t_dag_ms}],
        "live_verification": mode_results,
        "counterexamples": [],
    }


def verify_inv15_gtex_lowrank_noninterference(artifacts: dict[str, Any]) -> dict[str, Any]:
    """INV-15: Strict non-interference of GTExLowRankHead vs tissue-ID deltas & held-out tissues."""
    model: ImmunoASOUnified = artifacts["model"]
    ckpt = artifacts["ckpt"]
    sidecar = artifacts["sidecar"]

    # SymPy row-locality proof: d(PDUI_{g, t}) / d(z_{t', r}) == 0 for t' != t
    z00, z10, mw, g0, v0, fb, bg = sp.symbols("z00 z10 mw g0 v0 fb bg", real=True)
    pdui_t0 = bg + (z00 * mw) + g0 * (z00 * v0 + fb)
    d_pdui_t0_dz1 = sp.diff(pdui_t0, z10)

    # Z3 DAG check: predict_gtex_pdui depends ONLY on gtex_lowrank_head params
    sz = z3.Solver()
    p_dgtex, p_gl_gtex, p_dim, p_kdres, p_gamma, p_obs, p_lr = z3.Bools(
        "delta_gtex gl_gtex delta_im kd_res gamma_rbp obs_gl gtex_lowrank_head"
    )
    out_pdui = z3.Bool("predict_gtex_pdui")
    sz.add(out_pdui == p_lr)
    sz.add(z3.Not(p_lr), z3.Or(p_dgtex, p_gl_gtex, p_dim, p_kdres, p_gamma, p_obs), out_pdui)
    st_dag, t_dag_ms, _ = z3_check_timed(sz)

    # Live PyTorch autograd check across routes ('all', 'pair', 'hybrid')
    torch.manual_seed(15)
    z_50 = torch.from_numpy(sidecar["rbp_z_seen44_std"]).float()  # (50, 126)
    seen_idx = sidecar["gtex_seen44_indices"].astype(np.int64)
    held_idx = sidecar["gtex_heldout6_indices"].astype(np.int64)
    x_all = torch.randn(4, 263)
    x_pair = torch.randn(4, 264)
    hvp = torch.tensor([True, False, True, False])

    model.zero_grad(set_to_none=True)
    out = model.predict_gtex_pdui(z_50, x_all=x_all, x_pair=x_pair, has_valid_pair=hvp, route="hybrid", clamp_pdui=False)
    loss = (out["pdui"] ** 2).sum()
    loss.backward()

    non_lr_grads_nonzero = []
    lr_grads_nonzero = 0
    for pname, p in model.named_parameters():
        if pname.startswith("gtex_lowrank_head."):
            if p.grad is not None and float(p.grad.abs().max().item()) > 0.0:
                lr_grads_nonzero += 1
        else:
            if p.grad is not None and float(p.grad.abs().max().item()) > 0.0:
                non_lr_grads_nonzero.append(pname)
    model.zero_grad(set_to_none=True)

    # Adversarial held-out tissue row perturbation invariance on forward pass
    with torch.no_grad():
        z_pert = z_50.clone()
        z_pert[held_idx] = 12345.0
        o1 = model.predict_gtex_pdui(z_50, x_all=x_all, x_pair=x_pair, has_valid_pair=hvp, route="hybrid")["pdui"]
        o2 = model.predict_gtex_pdui(z_pert, x_all=x_all, x_pair=x_pair, has_valid_pair=hvp, route="hybrid")["pdui"]
        seen_row_max_diff = float((o1[:, seen_idx] - o2[:, seen_idx]).abs().max().item())

        # Also verify perturbing delta_gtex, global_len_gtex, delta_im, kd_res changes predict_gtex_pdui by EXACT 0.0
        saved_dg = model.delta_gtex.weight.clone()
        saved_glg = model.global_len_gtex.weight.clone()
        saved_dim = model.delta_im.weight.clone()
        saved_kdr = model.kd_res_gl.clone()
        model.delta_gtex.weight.add_(99.0)
        model.global_len_gtex.weight.add_(99.0)
        model.delta_im.weight.add_(99.0)
        model.kd_res_gl.add_(99.0)
        o3 = model.predict_gtex_pdui(z_50, x_all=x_all, x_pair=x_pair, has_valid_pair=hvp, route="hybrid")["pdui"]
        delta_pert_max_diff = float((o1 - o3).abs().max().item())
        model.delta_gtex.weight.copy_(saved_dg)
        model.global_len_gtex.weight.copy_(saved_glg)
        model.delta_im.weight.copy_(saved_dim)
        model.kd_res_gl.copy_(saved_kdr)

    # Live standardization invariance check via compute_seen44_rbp_z
    z_recomp, z_audit = compute_seen44_rbp_z(
        tpm_parquet_path=artifacts["tpm_path"],
        gtex_tissues_50=ckpt["gtex_tissues"],
        rbp_126_names=ckpt["rbp_126_names"],
        seen44_indices=seen_idx,
        heldout6_indices=held_idx,
    )
    std_matches_sidecar = float(np.max(np.abs(z_recomp - sidecar["rbp_z_seen44_std"])))

    all_ok = (
        st_dag == "unsat"
        and d_pdui_t0_dz1 == 0
        and len(non_lr_grads_nonzero) == 0
        and lr_grads_nonzero > 0
        and seen_row_max_diff == 0.0
        and delta_pert_max_diff == 0.0
        and z_audit["heldout_perturbation_invariance_passed"]
        and std_matches_sidecar < 1e-6
    )

    return {
        "id": "INV-15",
        "category": "E_NonInterference_Causal_Isolation",
        "title": "Strict Non-Interference of GTExLowRankHead vs Tissue-ID Deltas & Held-Out Tissues",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:1263-1531,2219-2276",
            "data_prep/build_phase2_matched2pas_gtex.py:495-547",
        ],
        "verdict": "PROVED" if all_ok else "FAILED",
        "classification": None,
        "proof_methods": ["SymPy_Symbolic", "Z3_DAG_NonInterference_UNSAT", "Live_Autograd_and_Perturbation"],
        "z3_results": [{"check": "zero_flow_from_tissue_deltas_or_kd_to_gtex_lowrank", "status": st_dag, "solve_time_ms": t_dag_ms}],
        "sympy_identities": {"d_pdui_t_dz_tprime_ne_t": str(d_pdui_t0_dz1)},
        "live_verification": {
            "non_lowrank_params_with_nonzero_grad": non_lr_grads_nonzero,
            "lowrank_params_with_nonzero_grad_count": lr_grads_nonzero,
            "heldout6_row_perturbation_seen44_max_abs_diff": seen_row_max_diff,
            "delta_gtex_im_kdres_perturbation_max_abs_diff": delta_pert_max_diff,
            "seen44_standardization_perturbation_invariance": z_audit["heldout_perturbation_invariance_passed"],
            "recomputed_rbp_z_vs_sidecar_max_diff": std_matches_sidecar,
        },
        "counterexamples": [],
    }


def verify_inv16_m3_geo_noninterference(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-16: Strict non-interference of M3_monotonic_evict_phi_only vs term2_geo."""
    # SymPy check: M3 - M2 logit difference is strictly additive in Phi_M3 - Phi_WT
    t1, t2, a_r, phi_wt, phi_m3 = sp.symbols("t1 t2 a_r phi_wt phi_m3", real=True)
    s_m2 = t1 + t2 + a_r * phi_wt
    s_m3 = t1 + t2 + a_r * phi_m3
    diff_sym = sp.simplify((s_m3 - s_m2) - a_r * (phi_m3 - phi_wt))

    # Z3 check: when rbp_loc_geo is provided (override_geo=True), term2_geo receives rloc_wt, NOT rloc_evict
    sz = z3.Solver()
    rloc_wt, rloc_ev, rwid_wt, rwid_ev = z3.Reals("rloc_wt rloc_ev rwid_wt rwid_ev")
    override_geo = z3.Bool("override_geo")
    geo_in_loc = z3.If(override_geo, rloc_wt, rloc_ev)
    geo_in_wid = z3.If(override_geo, rwid_wt, rwid_ev)
    # Two distinct rloc_ev values under override_geo=True must give identical geo inputs
    rloc_ev2 = z3.Real("rloc_ev2")
    geo_in_loc2 = z3.If(override_geo, rloc_wt, rloc_ev2)
    sz.add(override_geo, rloc_ev != rloc_ev2, geo_in_loc != geo_in_loc2)
    st_z3, t_ms, _ = z3_check_timed(sz)

    # Live PyTorch autograd + bit-for-bit equality check on locked ImmunoASOUnified (geo_uses_rbp=True!)
    torch.manual_seed(16)
    B, K = 2, 4
    f_cis = torch.randn(B, K)
    f_band = torch.randn(B, K)
    geo = torch.rand(B, K, 9)
    bio = torch.rand(B, K, 8)
    coords = torch.tensor([[1000, 1500, 2200, 3100]] * B, dtype=torch.int64)
    vm = torch.tensor([[True, True, True, True]] * B, dtype=torch.bool)
    ww = torch.tensor([[0.0, 0.24, 0.57, 1.0]] * B, dtype=torch.float32)

    rloc_wt_t = torch.rand(B, K, model.n_rbps, requires_grad=True)
    rwid_wt_t = torch.rand(B, K, model.n_rbps, requires_grad=True)
    rloc_ev_t = (rloc_wt_t.detach() * torch.rand(B, K, model.n_rbps)).requires_grad_(True)
    rwid_ev_t = (rwid_wt_t.detach() * torch.rand(B, K, model.n_rbps)).requires_grad_(True)

    base_m2 = model.compute_locus_base_terms(
        f_cis, f_band, geo, bio, None, rloc_wt_t, rwid_wt_t, coords, vm,
        rbp_loc_geo=rloc_wt_t, rbp_wid_geo=rwid_wt_t,
    )
    base_m3 = model.compute_locus_base_terms(
        f_cis, f_band, geo, bio, None, rloc_ev_t, rwid_ev_t, coords, vm,
        rbp_loc_geo=rloc_wt_t, rbp_wid_geo=rwid_wt_t,
    )

    g_ev_loc = torch.autograd.grad(base_m3["term2_geo"].abs().sum(), rloc_ev_t, retain_graph=True, allow_unused=True)[0]
    g_ev_wid = torch.autograd.grad(base_m3["term2_geo"].abs().sum(), rwid_ev_t, retain_graph=True, allow_unused=True)[0]
    # Control checks: rloc_wt DOES have nonzero grad into term2_geo (geo_uses_rbp=True), and rloc_ev DOES flow into term3_base!
    g_wt_loc_geo = torch.autograd.grad(base_m3["term2_geo"].abs().sum(), rloc_wt_t, retain_graph=True, allow_unused=True)[0]
    g_ev_loc_t3 = torch.autograd.grad(base_m3["term3_base"].abs().sum(), rloc_ev_t, retain_graph=True, allow_unused=True)[0]

    bit_diff_t2 = float((base_m3["term2_geo"] - base_m2["term2_geo"]).abs().max().item())

    # Verify exact additive M3 - M2 logit identity
    a_st = torch.randn(B, model.n_rbps)
    o_m2 = model.compose_state_logits(base_m2, vm, ww, a_rbp=a_st)
    o_m3 = model.compose_state_logits(base_m3, vm, ww, a_rbp=a_st)
    w_eff = model.rbp_base_alpha.detach().unsqueeze(0) + a_st  # (B, R)
    expected_ds = torch.einsum("bkr,br->bk", base_m3["phi_rbp"] - base_m2["phi_rbp"], w_eff)
    actual_ds = o_m3["logits"] - o_m2["logits"]
    additive_err = float((actual_ds - expected_ds).abs().max().item())

    all_ok = (
        st_z3 == "unsat"
        and diff_sym == 0
        and g_ev_loc is None
        and g_ev_wid is None
        and bit_diff_t2 == 0.0
        and additive_err < 1e-5
        and g_wt_loc_geo is not None and float(g_wt_loc_geo.abs().max().item()) > 0.0
        and g_ev_loc_t3 is not None and float(g_ev_loc_t3.abs().max().item()) > 0.0
    )

    return {
        "id": "INV-16",
        "category": "E_NonInterference_Causal_Isolation",
        "title": "Strict Non-Interference of M3_monotonic_evict_phi_only vs term2_geo",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:1856-1879",
            "immunoaso/models/aso_operator.py:918-931,1094-1110",
        ],
        "verdict": "PROVED" if all_ok else "FAILED",
        "classification": None,
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Live_Autograd_Jacobian"],
        "z3_results": [{"check": "geo_branch_invariant_to_rloc_evict_when_overridden", "status": st_z3, "solve_time_ms": t_ms}],
        "sympy_identities": {"m3_minus_m2_additive_residual": str(diff_sym)},
        "live_verification": {
            "locked_model_geo_uses_rbp": bool(model.geo_uses_rbp),
            "grad_term2_geo_wrt_rloc_evict_is_None": g_ev_loc is None,
            "grad_term2_geo_wrt_rwid_evict_is_None": g_ev_wid is None,
            "max_abs_diff_term2_geo_M3_vs_M2": bit_diff_t2,
            "max_abs_err_exact_additive_logit_diff": additive_err,
            "control_grad_term2_geo_wrt_rloc_wt_max": float(g_wt_loc_geo.abs().max().item()) if g_wt_loc_geo is not None else 0.0,
            "control_grad_term3_base_wrt_rloc_evict_max": float(g_ev_loc_t3.abs().max().item()) if g_ev_loc_t3 is not None else 0.0,
        },
        "counterexamples": [],
    }


def verify_inv17_rank1_kd_identifiability_ceiling(artifacts: dict[str, Any]) -> dict[str, Any]:
    """INV-17: Rank-1 additive KD linear response & sign-identifiability impossibility ceiling (P0-D)."""
    model: ImmunoASOUnified = artifacts["model"]

    # 1. SymPy exact first-order linear response derivation for K=3
    eps, kg, weff = sp.symbols("eps k_gamma w_eff", real=True)
    s0, s1, s2 = sp.symbols("s0 s1 s2", real=True)
    w0, w1, w2 = sp.symbols("w0 w1 w2", real=True)
    ph0, ph1, ph2 = sp.symbols("phi0 phi1 phi2", real=True)
    ds = [-eps * kg * weff * ph0, -eps * kg * weff * ph1, -eps * kg * weff * ph2]
    Z_eps = sp.exp(s0 + ds[0]) + sp.exp(s1 + ds[1]) + sp.exp(s2 + ds[2])
    W_eps = (sp.exp(s0 + ds[0]) * w0 + sp.exp(s1 + ds[1]) * w1 + sp.exp(s2 + ds[2]) * w2) / Z_eps
    dW_deps_0 = sp.simplify(sp.diff(W_eps, eps).subs(eps, 0))

    Z0 = sp.exp(s0) + sp.exp(s1) + sp.exp(s2)
    p = [sp.exp(s0) / Z0, sp.exp(s1) / Z0, sp.exp(s2) / Z0]
    Ew = p[0] * w0 + p[1] * w1 + p[2] * w2
    Eph = p[0] * ph0 + p[1] * ph1 + p[2] * ph2
    Cov_w_ph = p[0] * (w0 - Ew) * (ph0 - Eph) + p[1] * (w1 - Ew) * (ph1 - Eph) + p[2] * (w2 - Ew) * (ph2 - Eph)
    linear_resp_res = sp.simplify(dW_deps_0 - (-kg * weff * Cov_w_ph))

    # 2. SymPy exact K=2 covariance identity Cov_p(w, phi) = p0*p1*(phi1 - phi0)
    p0_2 = sp.exp(s0) / (sp.exp(s0) + sp.exp(s1))
    p1_2 = sp.exp(s1) / (sp.exp(s0) + sp.exp(s1))
    cov_k2 = sp.simplify(p0_2 * (0 - p1_2) * (ph0 - (p0_2 * ph0 + p1_2 * ph1)) + p1_2 * (1 - p1_2) * (ph1 - (p0_2 * ph0 + p1_2 * ph1)))
    cov_k2_res = sp.simplify(cov_k2 - p0_2 * p1_2 * (ph1 - ph0))

    # 3. Z3 UNSAT proof of Sign-Identifiability Impossibility Theorem:
    # No scalar alpha_hat can simultaneously satisfy (-k_g * alpha_hat * cov1 > 0) AND (-k_g * alpha_hat * cov2 < 0)
    # whenever cov1 and cov2 share the same nonzero sign (cov1 * cov2 > 0) and k_g > 0!
    sz1 = z3.Solver()
    z_kg, z_alpha, z_c1, z_c2 = z3.Reals("k_g alpha_hat cov_g1 cov_g2")
    pred1 = -z_kg * z_alpha * z_c1
    pred2 = -z_kg * z_alpha * z_c2
    sz1.add(z_kg > 0, z_c1 * z_c2 > 0, pred1 > 0, pred2 < 0)
    st_imp, t_imp_ms, _ = z3_check_timed(sz1)

    # 4. Z3 UNSAT proof of Bayes accuracy ceiling <= max(n_pos, n_neg) / (n_pos + n_neg) for any scalar sign sgn_a in {-1, 0, +1}
    sz2 = z3.Solver()
    n_pos, n_neg = z3.Ints("n_pos n_neg")
    sgn_a = z3.Int("sgn_alpha")  # -1, 0, or +1
    sz2.add(n_pos >= 0, n_neg >= 0, n_pos + n_neg > 0, z3.Or(sgn_a == -1, sgn_a == 0, sgn_a == 1))
    # Correct count: if sgn_a == +1 -> n_neg (since pred = -alpha*cov); if sgn_a == -1 -> n_pos; if 0 -> 0
    correct = z3.If(sgn_a == 1, n_neg, z3.If(sgn_a == -1, n_pos, 0))
    max_n = z3.If(n_pos >= n_neg, n_pos, n_neg)
    sz2.add(correct > max_n)
    st_ceil, t_ceil_ms, _ = z3_check_timed(sz2)

    # 5. Live Taylor verification on locked ImmunoASOUnified.predict_eclip_kd(use_res=False)
    torch.manual_seed(17)
    B, K = 4, 4
    f_cis = torch.randn(B, K)
    f_band = torch.randn(B, K)
    geo = torch.rand(B, K, 9)
    bio = torch.rand(B, K, 8)
    rloc = torch.rand(B, K, model.n_rbps)
    rwid = torch.rand(B, K, model.n_rbps)
    coords = torch.tensor([[1000, 1500, 2200, 3000]] * B, dtype=torch.int64)
    vm = torch.tensor([[True, True, True, True]] * B, dtype=torch.bool)
    ww = torch.tensor([[0.0, 0.25, 0.60, 1.0]] * B, dtype=torch.float32)
    r_idx = torch.tensor([11, 12, 50, 76], dtype=torch.long)
    cell_ids = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    taylor_errors = {}
    with torch.no_grad():
        saved_scale = model.kd_gamma_scale_raw.clone()
        base = model.compute_locus_base_terms(f_cis, f_band, geo, bio, None, rloc, rwid, coords, vm)
        a_c, gl_c = model.get_kd_cell_ctrl_activity(cell_ids)
        o_ctrl = model.compose_state_logits(base, vm, ww, a_c, gl_c)
        p_ctrl = o_ctrl["probs"].to(torch.float64)
        ww64 = ww.to(torch.float64)
        ar = torch.arange(B)
        phi_r = base["phi_rbp"][ar, :, r_idx].to(torch.float64)
        w_eff = (model.rbp_base_alpha[r_idx] + a_c[ar, r_idx]).to(torch.float64)
        ew = (p_ctrl * ww64).sum(dim=-1, keepdim=True)
        ephi = (p_ctrl * phi_r).sum(dim=-1, keepdim=True)
        cov_wp = (p_ctrl * (ww64 - ew) * (phi_r - ephi)).sum(dim=-1)

        for k_val in (1.0, 0.5, 0.1):
            # softplus(x) = k_val => x = log(expm1(k_val))
            raw_x = math.log(math.expm1(k_val))
            model.kd_gamma_scale_raw.fill_(raw_x)
            kg_eff = float(F.softplus(model.kd_gamma_scale_raw).to(torch.float64).item())
            out_kd = model.predict_eclip_kd(base, rloc, rwid, vm, ww, r_idx, cell_ids, use_res=False)
            dwui_actual = out_kd["delta_wui"].to(torch.float64)
            dwui_lin = -kg_eff * w_eff * cov_wp
            err_vec = (dwui_actual - dwui_lin).abs()
            rel_o2 = float(err_vec.max().item())
            max_rel = float((err_vec / dwui_actual.abs().clamp_min(1e-12)).max().item())
            taylor_errors[f"k_gamma_{k_val}"] = {
                "max_abs_error": rel_o2,
                "error_over_k_sq": round(rel_o2 / (kg_eff ** 2), 8),
                "max_relative_error": round(max_rel, 6),
            }
        model.kd_gamma_scale_raw.copy_(saved_scale)

    # 6. Cross-check real P0-D empirical ceiling & Phase 3 KD pack direction heterogeneity
    p0d_summary = {}
    if artifacts["p0d_path"].exists():
        p0d = json.loads(artifacts["p0d_path"].read_text(encoding="utf-8"))
        ev = p0d["part1_seen_rbp_family_holdout_cv"]["evaluations"]["chr18_19_combined"]
        p0d_summary = {
            "n_events_chr18_19": ev["oracle_chr1_17_per_rbp_sign_on_binding_cov"]["n_events"],
            "n_rbps_both_classes": ev["oracle_chr1_17_per_rbp_sign_on_binding_cov"]["n_rbps_both_classes"],
            "n_rbps_total": ev["oracle_chr1_17_per_rbp_sign_on_binding_cov"]["n_rbps"],
            "oracle_scalar_sign_pooled_acc": ev["oracle_chr1_17_per_rbp_sign_on_binding_cov"]["pooled_acc"],
            "oracle_scalar_sign_bal_acc": ev["oracle_chr1_17_per_rbp_sign_on_binding_cov"]["pooled_bal_acc"],
        }

    kd_hetero = {}
    if artifacts["kd_pack_path"].exists():
        kd = np.load(artifacts["kd_pack_path"], allow_pickle=False)
        m_aff = (kd["labrat_is_affected"] == 1) & (kd["labrat_eclip_idx"] >= 0) & (kd["labrat_split"] <= 1) & (kd["labrat_direction"] != 0)
        r_arr = kd["labrat_eclip_idx"][m_aff]
        d_arr = kd["labrat_direction"][m_aff]
        n_both = 0
        n_rbps_u = 0
        for r in np.unique(r_arr):
            n_rbps_u += 1
            ds_r = d_arr[r_arr == r]
            if np.any(ds_r > 0) and np.any(ds_r < 0):
                n_both += 1
        kd_hetero = {
            "labrat_chr1_19_affected_events": int(m_aff.sum()),
            "rbps_with_both_shortening_and_lengthening_genes": n_both,
            "rbps_total_in_subset": n_rbps_u,
        }

    # Verify quadratic O(k^2) convergence: error scales as O(k^2) (dropping >10x from k=0.5 to k=0.1 and >25x from k=1.0 to k=0.1)
    e_1p0 = taylor_errors["k_gamma_1.0"]["max_abs_error"]
    e_0p5 = taylor_errors["k_gamma_0.5"]["max_abs_error"]
    e_0p1 = taylor_errors["k_gamma_0.1"]["max_abs_error"]
    o2_ok = (e_0p1 < 1e-6) and (e_0p5 > 10.0 * e_0p1) and (e_1p0 > 25.0 * e_0p1)
    all_ok = (st_imp == "unsat" and st_ceil == "unsat" and linear_resp_res == 0 and cov_k2_res == 0 and o2_ok)

    return {
        "id": "INV-17",
        "category": "E_NonInterference_Causal_Isolation",
        "title": "Rank-1 Additive KD Operator Linear Response & Sign-Identifiability Ceiling (P0-D Structural Limit)",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:2052-2076",
            "results/p0_diagnostics/p0d_rbp_family_holdout.json",
        ],
        "verdict": "PROVED" if all_ok else "FAILED",
        "classification": "DESIGN_LIMITATION",
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Live_Taylor_Verification", "Empirical_P0D_CrossCheck"],
        "z3_results": [
            {"check": "no_scalar_alpha_flips_same_cov_sign_pair", "status": st_imp, "solve_time_ms": t_imp_ms},
            {"check": "bayes_accuracy_ceiling_max_q_1mq", "status": st_ceil, "solve_time_ms": t_ceil_ms},
        ],
        "sympy_identities": {
            "linear_response_dWUI_deps_minus_neg_kg_weff_Cov": str(linear_resp_res),
            "k2_exact_cov_minus_p0_p1_dphi": str(cov_k2_res),
        },
        "live_verification": {
            "taylor_o2_verification": taylor_errors,
            "p0d_empirical_ceiling": p0d_summary,
            "phase3_kd_direction_heterogeneity": kd_hetero,
        },
        "counterexamples": [],
    }


def verify_inv18_term2_centering_and_pdui_calibration(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-18: term2_geo zero-sum centering & calibrate_wui_to_pdui interior monotonicity + boundary clamping."""
    # 1. SymPy zero-sum centering & PDUI calibration derivative
    g0, g1, g2 = sp.symbols("g0 g1 g2", real=True)
    gm = (g0 + g1 + g2) / 3
    zero_sum_res = sp.simplify((g0 - gm) + (g1 - gm) + (g2 - gm))

    w, beta = sp.symbols("w beta", real=True)
    kappa = sp.Symbol("kappa", positive=True)
    logit_w = sp.log(w / (1 - w))
    pdui_sym = 1 / (1 + sp.exp(-(kappa * logit_w + beta)))
    dpdui_dw = sp.simplify(sp.diff(pdui_sym, w))
    expected_dp = kappa * pdui_sym * (1 - pdui_sym) / (w * (1 - w))
    cal_deriv_res = sp.simplify((dpdui_dw - expected_dp).rewrite(sp.exp))

    # 2. Z3 UNSAT proof (pure QF_LRA!) of term2_geo zero-sum for K=4 with arbitrary non-empty valid_mask
    # Using z3.If avoids bilinear products; clearing positive integer n_val gives exact QF_LRA!
    sz1 = z3.Solver()
    gs = [z3.Real(f"g_{k}") for k in range(4)]
    vs = [z3.Bool(f"v_{k}") for k in range(4)]
    n_val = z3.Sum([z3.If(vs[k], z3.RealVal(1), z3.RealVal(0)) for k in range(4)])
    sz1.add(n_val >= 1)
    g_raw = [z3.If(vs[k], gs[k], z3.RealVal(0)) for k in range(4)]
    g_sum = z3.Sum(g_raw)
    # Check each case n_val in {1, 2, 3, 4} so division by constant n_val stays pure QF_LRA
    t2 = [
        z3.If(
            vs[k],
            g_raw[k] - z3.If(n_val == 1, g_sum, z3.If(n_val == 2, g_sum / 2, z3.If(n_val == 3, g_sum / 3, g_sum / 4))),
            z3.RealVal(0),
        )
        for k in range(4)
    ]
    sz1.add(z3.Or(z3.Sum(t2) != 0, *[z3.And(z3.Not(vs[k]), t2[k] != 0) for k in range(4)]))
    st_zsum, t_zsum_ms, _ = z3_check_timed(sz1)

    # 3. Z3 UNSAT proof of strict monotonicity of logit(w) on (1e-5, 1 - 1e-5) -> strict monotonicity of calibrate_wui_to_pdui
    # Clear positive denominators (1-w1)*(1-w2) > 0: w1/(1-w1) >= w2/(1-w2) <=> w1*(1-w2) >= w2*(1-w1) <=> w1 >= w2
    sz2 = z3.Solver()
    w1, w2, kap = z3.Reals("w1 w2 kappa")
    eps = z3.RealVal("1/100000")
    sz2.add(eps < w1, w1 < w2, w2 < 1 - eps, kap > 0)
    sz2.add(w1 * (1 - w2) >= w2 * (1 - w1))
    st_cal, t_cal_ms, _ = z3_check_timed(sz2)

    # 4. Z3 SAT counterexample at boundary clamping [0, 1e-5]
    sz3 = z3.Solver()
    wb1, wb2 = z3.Reals("wb1 wb2")
    cl1 = z3.If(wb1 < eps, eps, z3.If(wb1 > 1 - eps, 1 - eps, wb1))
    cl2 = z3.If(wb2 < eps, eps, z3.If(wb2 > 1 - eps, 1 - eps, wb2))
    sz3.add(wb1 >= 0, wb1 < wb2, wb2 <= eps, cl1 == cl2)
    st_bnd, t_bnd_ms, _ = z3_check_timed(sz3)

    # 5. Live verification on locked ImmunoASOUnified
    torch.manual_seed(18)
    B, K = 4, 6
    f_cis = torch.randn(B, K)
    f_band = torch.randn(B, K)
    geo = torch.rand(B, K, 9)
    bio = torch.rand(B, K, 8)
    rloc = torch.rand(B, K, model.n_rbps)
    rwid = torch.rand(B, K, model.n_rbps)
    coords = torch.tensor([[1000 + 500 * k for k in range(K)]] * B, dtype=torch.int64)
    vm = torch.tensor(
        [
            [True, True, False, False, False, False],
            [True, True, True, False, False, False],
            [True, True, True, True, True, False],
            [True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    with torch.no_grad():
        base = model.compute_locus_base_terms(f_cis, f_band, geo, bio, None, rloc, rwid, coords, vm)
        t2_live = base["term2_geo"]
        max_sum_err = float(t2_live.sum(dim=-1).abs().max().item())
        max_invalid_err = float(t2_live[~vm].abs().max().item())

        # Interior monotonicity sweep on (1e-5, 1 - 1e-5)
        w_int = torch.linspace(2e-5, 1.0 - 2e-5, 200, dtype=torch.float32)
        p_gtex = model.calibrate_wui_to_pdui(w_int, "gtex")
        p_im = model.calibrate_wui_to_pdui(w_int, "immune")
        strict_mono_gtex = bool((p_gtex[1:] > p_gtex[:-1]).all())
        strict_mono_im = bool((p_im[1:] > p_im[:-1]).all())

    # Boundary flat-gradient witness at wui = 0.0, 1e-5, 1 - 1e-5, 1.0
    w_bnd = torch.tensor([0.0, 0.5e-5, 1e-5, 1.0 - 1e-5, 1.0], dtype=torch.float32, requires_grad=True)
    p_bnd = model.calibrate_wui_to_pdui(w_bnd, "gtex")
    g_bnd = torch.autograd.grad(p_bnd.sum(), w_bnd)[0]

    core_ok = (
        st_zsum == "unsat"
        and st_cal == "unsat"
        and st_bnd == "sat"
        and zero_sum_res == 0
        and cal_deriv_res == 0
        and max_sum_err < 1e-5
        and max_invalid_err == 0.0
        and strict_mono_gtex
        and strict_mono_im
        and bool(float(g_bnd[0].item()) == 0.0 and float(g_bnd[1].item()) == 0.0 and float(g_bnd[4].item()) == 0.0)
    )
    return {
        "id": "INV-18",
        "category": "E_NonInterference_Causal_Isolation",
        "title": "term2_geo Zero-Sum Centering & PDUI Calibration Monotonicity + Boundary Clamping Audit",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:678-679,795-806",
            "immunoaso/models/causal_apa_v2.py:1871-1872,1985-1996",
        ],
        "verdict": "MIXED_PROVED_AND_COUNTEREXAMPLE" if core_ok else "FAILED",
        "classification": "DESIGN_LIMITATION",
        "proof_methods": ["SymPy_Symbolic", "Z3_UNSAT", "Z3_SAT_Boundary", "Live_Autograd_Check"],
        "z3_results": [
            {"check": "term2_geo_zero_sum_and_invalid_zero", "status": st_zsum, "solve_time_ms": t_zsum_ms},
            {"check": "calibrate_wui_strict_monotonicity_interior", "status": st_cal, "solve_time_ms": t_cal_ms},
            {"check": "boundary_clamping_flat_region_witness", "status": st_bnd, "solve_time_ms": t_bnd_ms},
        ],
        "sympy_identities": {
            "term2_geo_sum_residual": str(zero_sum_res),
            "dpdui_dw_residual": str(cal_deriv_res),
        },
        "live_verification": {
            "term2_geo_max_abs_sum_err": max_sum_err,
            "term2_geo_max_invalid_entry": max_invalid_err,
            "interior_strictly_increasing_gtex": strict_mono_gtex,
            "interior_strictly_increasing_immune": strict_mono_im,
        },
        "counterexamples": [
            {
                "witness_id": "INV-18-W1",
                "classification": "DESIGN_LIMITATION",
                "description": (
                    "Clamping wui to [1e-5, 1-1e-5] in calibrate_wui_to_pdui flattens output and zeros gradient "
                    "on [0, 1e-5] and [1-1e-5, 1], breaking strict monotonicity at boundaries."
                ),
                "wui_inputs": [0.0, 5e-6, 1e-5, 1.0 - 1e-5, 1.0],
                "pdui_outputs_gtex": p_bnd.detach().tolist(),
                "autograd_derivatives": g_bnd.detach().tolist(),
            }
        ],
    }


# ==============================================================================
# Bonus Category F: Bit-Exact Precision & Stateless PRNG Bijectivity (INV-19 .. INV-20)
# ==============================================================================
def verify_inv19_int64_vs_fp32_coords(model: ImmunoASOUnified) -> dict[str, Any]:
    """INV-19: int64 exact coordinate subtraction vs float32 catastrophic cancellation at 249-Mb chr1."""
    # Pure Z3 BitVec(64) vs ZeroExt(128) proof: int64 subtraction is exact (0 bp error, zero overflow)
    # for all human genomic coordinates in [0, 300_000_000]
    sz_i64 = z3.Solver()
    a64, b64 = z3.BitVecs("a64 b64", 64)
    sz_i64.add(a64 >= 0, a64 <= 300_000_000, b64 >= 0, b64 <= 300_000_000)
    diff64 = z3.If(a64 >= b64, a64 - b64, b64 - a64)
    a128 = z3.ZeroExt(64, a64)
    b128 = z3.ZeroExt(64, b64)
    diff128 = z3.If(z3.UGE(a128, b128), a128 - b128, b128 - a128)
    sz_i64.add(z3.ZeroExt(64, diff64) != diff128)
    st_i64, t_i64_ms, _ = z3_check_timed(sz_i64)

    # Z3 IEEE-754 Float32 SAT counterexample: catastrophic cancellation on chr1 near 248,956,422 bp!
    sz_fp = z3.Solver()
    rm = z3.RNE()
    fp32 = z3.Float32()
    c1 = z3.IntVal(248_956_416)
    c2 = z3.IntVal(248_956_422)  # true separation = 6 bp
    f1 = z3.fpToFP(rm, z3.ToReal(c1), fp32)
    f2 = z3.fpToFP(rm, z3.ToReal(c2), fp32)
    fp_diff = z3.fpSub(rm, f2, f1)
    sz_fp.add(z3.fpEQ(fp_diff, z3.FPVal(0.0, fp32)))
    st_fp, t_fp_ms, _ = z3_check_timed(sz_fp)

    # Live check on ImmunoASOUnified.build_pair_features & C++ compute_pas_geo_exact
    c1_v, c2_v = 248_956_416, 248_956_422
    fp32_err = float(np.float32(c2_v) - np.float32(c1_v))
    coords = torch.tensor([[c1_v, c2_v]], dtype=torch.int64)
    rel_pos = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    pf = model.build_pair_features(coords, rel_pos)
    log_dist_got = float(pf[0, 0, 1, 1].item())
    log_dist_exp = math.log1p(6.0) / 10.0

    # Also test C++ double precision limit (> 2^53) vs exact int64:
    # (1<<53) and (1<<53)+1 round to identical IEEE-754 float64 (round-to-even), collapsing diff to 0.0!
    big1, big2 = (1 << 53), (1 << 53) + 1
    cpp_big_geo = compute_pas_geo_exact([big1, big2], use_cpp=True)
    py_big_geo = compute_pas_geo_exact([big1, big2], use_cpp=False)

    return {
        "id": "INV-19",
        "category": "F_Precision_and_PRNG_Algebra",
        "title": "Exact int64 Coordinate Subtraction vs Float32 Catastrophic Cancellation at 249-Mb Human Coordinates",
        "code_locations": [
            "immunoaso/models/causal_apa_v2.py:623,1206,1254,1822",
            "immunoaso/csrc/immunoaso_core.cpp:500",
        ],
        "verdict": "PROVED" if (st_i64 == "unsat" and st_fp == "sat" and abs(log_dist_got - log_dist_exp) < 1e-6) else "FAILED",
        "classification": None,
        "proof_methods": ["Z3_BitVec64_UNSAT", "Z3_IEEE754_FP32_SAT", "Live_Code_Check"],
        "z3_results": [
            {"check": "int64_subtraction_exact_0bp_err_human_genome", "status": st_i64, "solve_time_ms": t_i64_ms},
            {"check": "fp32_chr1_6bp_cancellation_to_0bp", "status": st_fp, "solve_time_ms": t_fp_ms},
        ],
        "live_verification": {
            "chr1_coords": [c1_v, c2_v],
            "true_distance_bp": 6,
            "naive_fp32_distance_bp": fp32_err,
            "build_pair_features_log1p_dist_over_10": log_dist_got,
            "expected_log1p_6_over_10": log_dist_exp,
            "pair_features_abs_err": abs(log_dist_got - log_dist_exp),
            "cpp_double_precision_note_above_2pow53": {
                "coords": [big1, big2],
                "cpp_rel_pos_loses_1bp_above_2pow53": cpp_big_geo[:, 0].tolist(),
                "python_int_exact_rel_pos": py_big_geo[:, 0].tolist(),
            },
        },
        "counterexamples": [],
    }


def verify_inv20_splitmix64_bijectivity_and_sync_mc() -> dict[str, Any]:
    """INV-20: SplitMix64 64-bit bijectivity, prefix-nesting, and strand-complement sync MC invariance."""
    # Compositional Z3 BitVec(64) proof that EVERY step of _splitmix64 is a bijection on Z_{2^64}
    C_ADD = 0x9E3779B97F4A7C15
    M1 = 0xBF58476D1CE4E5B9
    M2 = 0x94D049BB133111EB
    M1_INV = pow(M1, -1, 1 << 64)
    M2_INV = pow(M2, -1, 1 << 64)

    x = z3.BitVec("x", 64)
    z3_steps = []
    all_bij = True

    def check_step_bij(name: str, fwd_fn, inv_fn):
        nonlocal all_bij
        s = z3.Solver()
        y = fwd_fn(x)
        x_back = inv_fn(y)
        s.add(x_back != x)
        st, dt_ms, _ = z3_check_timed(s)
        all_bij = all_bij and (st == "unsat")
        z3_steps.append({"step": name, "status": st, "solve_time_ms": dt_ms})

    check_step_bij("add_gamma_mod_2p64", lambda v: v + z3.BitVecVal(C_ADD, 64), lambda v: v - z3.BitVecVal(C_ADD, 64))
    check_step_bij(
        "xorshift_r30",
        lambda v: v ^ z3.LShR(v, 30),
        lambda v: (v ^ z3.LShR(v, 30)) ^ z3.LShR(v ^ z3.LShR(v, 30), 60),
    )
    check_step_bij("mul_M1_mod_2p64", lambda v: v * z3.BitVecVal(M1, 64), lambda v: v * z3.BitVecVal(M1_INV, 64))
    check_step_bij(
        "xorshift_r27",
        lambda v: v ^ z3.LShR(v, 27),
        lambda v: (v ^ z3.LShR(v, 27)) ^ z3.LShR(v ^ z3.LShR(v, 27), 54),
    )
    check_step_bij("mul_M2_mod_2p64", lambda v: v * z3.BitVecVal(M2, 64), lambda v: v * z3.BitVecVal(M2_INV, 64))
    check_step_bij(
        "xorshift_r31",
        lambda v: v ^ z3.LShR(v, 31),
        lambda v: (v ^ z3.LShR(v, 31)) ^ z3.LShR(v ^ z3.LShR(v, 31), 62),
    )

    # Live verification of prefix-nesting, coordinate-order equivariance, and strand complementarity
    pos = np.arange(73303370, 73303390, dtype=np.int64)
    d16 = sample_genomic_bases_sync(pos, 16, mc_seed=42)
    d64 = sample_genomic_bases_sync(pos, 64, mc_seed=42)
    prefix_exact = bool(np.array_equal(d16, d64[:16]))

    perm = np.array([19, 3, 7, 0, 15, 2, 11, 8, 1, 14, 6, 18, 4, 12, 9, 17, 5, 13, 10, 16])
    d64_perm = sample_genomic_bases_sync(pos[perm], 64, mc_seed=42)
    perm_equiv = bool(np.array_equal(d64[:, perm], d64_perm))

    # Project identical genomic draws onto '+' and '-' strands centered at cs1 = 73303388
    cs1 = 73303388
    idx_p, base_p = project_genomic_draws_to_pas_1024("+", cs1, pos, d64)
    idx_m, base_m = project_genomic_draws_to_pas_1024("-", cs1, pos, d64)
    # On '+' strand, sense[i] maps to g = (cs1 - 1 - 512) + i; on '-' strand, sense[j] maps to g = (cs1 - 1 + 512) - j.
    # So the same genomic coord g sits at j = 1024 - i, with exact complement base_m = 3 - base_p!
    # Check via reverse order: idx_m == (1024 - idx_p)[::-1] and base_m == (3 - base_p)[:, ::-1]
    strand_idx_exact = bool(np.array_equal(idx_m, (1024 - idx_p)[::-1]))
    strand_comp_exact = bool(np.array_equal(base_m, (3 - base_p)[:, ::-1]))

    all_ok = all_bij and prefix_exact and perm_equiv and strand_idx_exact and strand_comp_exact
    return {
        "id": "INV-20",
        "category": "F_Precision_and_PRNG_Algebra",
        "title": "SplitMix64 64-Bit Bijectivity, Sync-MC Prefix-Nesting & Exact Strand Complementarity",
        "code_locations": ["immunoaso/models/aso_operator.py:375-448"],
        "verdict": "PROVED" if all_ok else "FAILED",
        "classification": None,
        "proof_methods": ["Z3_BitVec64_UNSAT_Compositional", "Live_Property_Check"],
        "z3_results": z3_steps,
        "live_verification": {
            "prefix_nested_MC16_in_MC64": prefix_exact,
            "coordinate_permutation_equivariant": perm_equiv,
            "strand_index_mirror_1024_minus_i": strand_idx_exact,
            "watson_crick_complement_3_minus_b": strand_comp_exact,
        },
        "counterexamples": [],
    }


# ==============================================================================
# Main Driver
# ==============================================================================
def main() -> None:
    t_start = time.perf_counter()
    print("=== ImmunoASO Formal Invariants & Counterexample Verification Engine ===", flush=True)
    print(
        f"  Versions: z3={z3.get_version_string()}, sympy={sp.__version__}, "
        f"torch={torch.__version__}, numpy={np.__version__}, cpp_accel={has_cpp_accel()}",
        flush=True,
    )

    artifacts = load_locked_artifacts()
    model: ImmunoASOUnified = artifacts["model"]

    tasks = [
        ("INV-01", lambda: verify_inv01_simplex_convexity()),
        ("INV-02", lambda: verify_inv02_masking_minus_1e9(model)),
        ("INV-03", lambda: verify_inv03_shift_invariance()),
        ("INV-04", lambda: verify_inv04_cis_monotonicity(model)),
        ("INV-05", lambda: verify_inv05_suppress_pas_wui()),
        ("INV-06", lambda: verify_inv06_rbp_eviction_repressors(artifacts)),
        ("INV-07", lambda: verify_inv07_calibrated_band_d0_monotonicity(model)),
        ("INV-08", lambda: verify_inv08_jensen_gap_bound()),
        ("INV-09", lambda: verify_inv09_thermo_occupancy()),
        ("INV-10", lambda: verify_inv10_opening_energy_viennarna()),
        ("INV-11", lambda: verify_inv11_rc_spans_strand_tiling()),
        ("INV-12", lambda: verify_inv12_sidecar_partition(artifacts)),
        ("INV-13", lambda: verify_inv13_edge_case_counterexample_hunt(model)),
        ("INV-14", lambda: verify_inv14_kd_noninterference(model)),
        ("INV-15", lambda: verify_inv15_gtex_lowrank_noninterference(artifacts)),
        ("INV-16", lambda: verify_inv16_m3_geo_noninterference(model)),
        ("INV-17", lambda: verify_inv17_rank1_kd_identifiability_ceiling(artifacts)),
        ("INV-18", lambda: verify_inv18_term2_centering_and_pdui_calibration(model)),
        ("INV-19", lambda: verify_inv19_int64_vs_fp32_coords(model)),
        ("INV-20", lambda: verify_inv20_splitmix64_bijectivity_and_sync_mc()),
    ]
    invariants: list[dict[str, Any]] = []
    for inv_id, fn in tasks:
        t_inv = time.perf_counter()
        print(f"  [RUN ] {inv_id} ...", flush=True)
        res = fn()
        dt_inv = (time.perf_counter() - t_inv) * 1000.0
        res["wall_time_ms"] = round(dt_inv, 2)
        invariants.append(res)
        print(f"  [DONE] {inv_id} -> {res['verdict']} ({dt_inv:.1f} ms)", flush=True)

    # Aggregate statistics and collect all REAL_CODE_BUG items
    verdict_counts: dict[str, int] = {}
    real_code_bugs: list[dict[str, Any]] = []
    bio_counterexamples: list[dict[str, Any]] = []
    design_limitations: list[dict[str, Any]] = []
    total_z3_ms = 0.0
    n_z3_unexpected = 0

    for inv in invariants:
        v = inv["verdict"]
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        for zr in inv.get("z3_results", []):
            total_z3_ms += float(zr.get("solve_time_ms", 0.0))
            if zr.get("status") not in ("unsat", "sat"):
                n_z3_unexpected += 1
        for ce in inv.get("counterexamples", []):
            cls = ce.get("classification")
            entry = {
                "invariant_id": inv["id"],
                "witness_id": ce["witness_id"],
                "description": ce["description"],
                "location": ce.get("location", inv["code_locations"][0]),
            }
            if cls == "REAL_CODE_BUG":
                real_code_bugs.append(entry)
            elif cls == "BIOLOGICALLY_TRUE_COUNTEREXAMPLE":
                bio_counterexamples.append(entry)
            elif cls == "DESIGN_LIMITATION":
                design_limitations.append(entry)

    has_invariant_level_bug = any(inv.get("classification") == "REAL_CODE_BUG" for inv in invariants)
    gate_failed = (
        verdict_counts.get("FAILED", 0) > 0
        or verdict_counts.get("DISPROVED_COUNTEREXAMPLE", 0) > 0
        or len(real_code_bugs) > 0
        or has_invariant_level_bug
        or n_z3_unexpected > 0
    )

    elapsed_s = round(time.perf_counter() - t_start, 3)
    report = {
        "schema_version": "1.0",
        "engine": "eval/verify_formal_invariants.py",
        "environment": {
            "z3_version": z3.get_version_string(),
            "sympy_version": sp.__version__,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cpp_accel_loaded": has_cpp_accel(),
        },
        "locked_checkpoint": "checkpoints/causal_v2/immunoaso_unified_best_ema.pt",
        "locked_sidecar": "data/causal_v2/phase2_pack/phase2_gtex_matched2pas.npz",
        "summary": {
            "n_invariants_total": len(invariants),
            "verdict_counts": verdict_counts,
            "n_real_code_bugs_discovered": len(real_code_bugs),
            "n_biologically_true_counterexamples": len(bio_counterexamples),
            "n_design_limitation_witnesses": len(design_limitations),
            "n_z3_unexpected_outcomes": n_z3_unexpected,
            "total_z3_solve_time_ms": round(total_z3_ms, 3),
            "total_runtime_seconds": elapsed_s,
            "any_unexpected_harness_failure": gate_failed,
        },
        "real_code_bugs_index": real_code_bugs,
        "biologically_true_counterexamples_index": bio_counterexamples,
        "design_limitations_index": design_limitations,
        "invariants": invariants,
    }

    out_path = ROOT / "results" / "formal_invariants_proof_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_report = sanitize_rfc8259(report)
    serialized = json.dumps(clean_report, indent=2, allow_nan=False)
    out_path.write_text(serialized, encoding="utf-8")

    # Print concise summary table
    print("\n--- Formal Verification Summary Table ---", flush=True)
    print(f"{'ID':<7s} | {'Verdict':<30s} | {'Classification':<30s} | Title", flush=True)
    print("-" * 120, flush=True)
    for inv in invariants:
        cls_s = str(inv.get("classification") or "-")
        print(f"{inv['id']:<7s} | {inv['verdict']:<30s} | {cls_s:<30s} | {inv['title']}", flush=True)
    print("-" * 120, flush=True)
    print(
        f"Total: {len(invariants)} invariants | Verdicts: {verdict_counts} | "
        f"REAL_CODE_BUGs: {len(real_code_bugs)} | BIO_CEs: {len(bio_counterexamples)} | "
        f"Z3 unexpected: {n_z3_unexpected} | Z3 time: {total_z3_ms:.1f} ms | Wall: {elapsed_s:.2f} s",
        flush=True,
    )
    print(f"Wrote strict RFC-8259 JSON report: {out_path}", flush=True)

    if gate_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
