#!/usr/bin/env python3
"""
Route A Core & Biophysical Simulator Invariant Test Suite
=========================================================
Verifies all Codex-approved mathematical, physical, and backward-compatibility
invariants for:
  1. `ImmunoASOUnified` / `CisEncoderV2` (`score_cis_band_calibrated`, `cis_cal_d0`,
     `encode_cis_205` invariance, `strict=True` checkpoint loading, `rbp_loc_geo` split).
  2. Synchronized genomic-coordinate probability-space MC simulator in `aso_operator.py`:
       - `theta = 0` and empty / zero-length ASO spans reproduce WT identically (<= 1e-6).
       - `theta = 1` equals exact mean of per-draw probabilities `E[p^(m)]`.
       - Monotonic M3 (`M3_monotonic_evict_phi_only`): `rloc_evict <= rloc_wt`,
         `rwid_evict <= rwid_wt`, `phi_M3 <= phi_WT`, `term2_geo(M3) == term2_geo(M2)`.
       - Minus-strand symmetry and overlapping dual-arm interval union (no double mutation;
         shared genomic base across overlapping PAS windows).
       - PAS permutation invariance, batching & padding invariance (`K=2..8` padded to 16),
         and uniform logit shift invariance (`s -> s + 17.3` changes `Delta d_t` by < 1e-6).
       - Single-PAS (`K == 1`) sigmoid probability-space mixing (`single_pas_prob_drop`)
         with competitive multi-PAS fields properly flagged `None`.
       - Dev-only `chr18-19` (`locus_split == 1`) MC=64 vs MC=256 convergence sanity check.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.accel import compute_pas_bio_batch, compute_pas_geo_exact
from immunoaso.models.aso_operator import (
    ASOViennaPhysics,
    _merge_sorted_spans,
    _sigmoid_f64,
    _softmax_f64_batch,
    _spans_to_positions,
    competitive_log_odds_f64,
    evaluate_aso_on_locus,
    extract_1024_from_twobit,
    project_genomic_draws_to_pas_1024,
    rc,
    sample_genomic_bases_sync,
    summarize_prob_space_mix,
)
from immunoaso.models.causal_apa_v2 import CisEncoderV2, ImmunoASOUnified
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024
from immunoaso.twobit import open_twobit

CKPT_UNIFIED = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
P2_H5 = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_meta.json"


class _MockTwoBit:
    """In-memory chromosome sequence store implementing the TwoBit slice interface."""

    def __init__(self, seqs: dict[str, str]):
        self._seqs = {k: v.upper() for k, v in seqs.items()}

    def __getitem__(self, chrom: str) -> str:
        return self._seqs[chrom]


class _SpyRBPModel:
    """
    Fast deterministic RBP encoder double with exact motif-like sensitivity.
    Intentionally generates both increases AND decreases on random sequence edits so
    monotonic M3 clamping (`min(wt, draw)`) is genuinely exercised.
    """

    def __init__(self, n_rbps: int = 126):
        self.n_rbps = n_rbps
        rng = np.random.default_rng(12345)
        self.w_loc = torch.from_numpy(rng.normal(0.0, 2.5, size=(4, n_rbps)).astype(np.float32))
        self.w_wid = torch.from_numpy(rng.normal(0.0, 2.5, size=(4, n_rbps)).astype(np.float32))
        self.recorded_inputs: list[torch.Tensor] = []

    @torch.no_grad()
    def extract_embedding(self, x_nlc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.recorded_inputs.append(x_nlc.detach().cpu().clone())
        B = x_nlc.size(0)
        # Local window around cleavage site [450:574], wide window [200:824]
        loc_comp = x_nlc[:, 450:574, :].mean(dim=1)  # (B, 4)
        wid_comp = x_nlc[:, 200:824, :].mean(dim=1)  # (B, 4)
        rloc = torch.sigmoid(loc_comp @ self.w_loc.to(x_nlc.device))
        rwid = torch.sigmoid(wid_comp @ self.w_wid.to(x_nlc.device))
        emb = torch.zeros((B, 1532), device=x_nlc.device, dtype=torch.float32)
        return emb, rloc, rwid


class _SpyUnifiedWrapper:
    """Wraps a real `ImmunoASOUnified` to record every `compute_locus_base_terms` invocation."""

    def __init__(self, inner: ImmunoASOUnified):
        self._inner = inner
        self.use_h1kb = inner.use_h1kb
        self.geo_uses_rbp = inner.geo_uses_rbp
        self.calls: list[dict[str, torch.Tensor]] = []
        self.compose_logits: list[torch.Tensor] = []

    def encode_cis_205(self, x_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._inner.encode_cis_205(x_oh)

    def compute_locus_base_terms(self, *args, **kwargs) -> dict[str, torch.Tensor]:
        base = self._inner.compute_locus_base_terms(*args, **kwargs)
        self.calls.append({
            "f_cis": args[0].detach().cpu().clone(),
            "bio": args[3].detach().cpu().clone(),
            "rbp_loc": args[5].detach().cpu().clone(),
            "rbp_wid": args[6].detach().cpu().clone(),
            "rbp_loc_geo": kwargs["rbp_loc_geo"].detach().cpu().clone(),
            "rbp_wid_geo": kwargs["rbp_wid_geo"].detach().cpu().clone(),
            "term2_geo": base["term2_geo"].detach().cpu().clone(),
            "phi_rbp": base["phi_rbp"].detach().cpu().clone(),
        })
        return base

    def compose_state_logits(self, *args, **kwargs) -> dict[str, torch.Tensor]:
        out = self._inner.compose_state_logits(*args, **kwargs)
        self.compose_logits.append(out["logits"].detach().cpu().clone())
        return out


def _make_synthetic_chr(length: int = 8000, seed: int = 99) -> str:
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"], dtype="<U1")
    arr = rng.choice(bases, size=length)
    # Plant canonical AATAAA hexamers upstream of PAS sites at 2500, 2750, 3200
    for cs1 in (2500, 2750, 3200):
        cs0 = cs1 - 1
        arr[cs0 - 22 : cs0 - 16] = list("AATAAA")
    return "".join(arr.tolist())


def _make_thermo(K: int, theta_seq: float, theta_thermo: float, ds_refold: list[float] | None = None, hc_spans=None) -> ASOViennaPhysics:
    return ASOViennaPhysics(
        dg_duplex_kcal=-25.0,
        dg_open_kcal=2.0,
        dg_open_mfe_kcal=2.0,
        dg_self_kcal=-0.5,
        dg_seq_only_kcal=-24.5,
        dg_eff_kcal=-22.5,
        theta_seq_only=theta_seq,
        theta_thermo=theta_thermo,
        theta_thermo_legacy_scale2=theta_thermo,
        delta_s_refold_per_pas=ds_refold if ds_refold is not None else [0.0] * K,
        flank_max_abs_dbpp=0.05,
        mean_tgt_unp_wt=0.5,
        hc_spans_used=hc_spans if hc_spans is not None else [],
    )


class TestRouteAInvariants(unittest.TestCase):
    unified: ImmunoASOUnified
    rbp_real: RBPFoundationEncoder1024
    state_a: torch.Tensor
    state_gl: torch.Tensor
    rbp_names: list[str]

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        ck_u = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
        cls.unified = ImmunoASOUnified(**ck_u["config"]).to(dtype=torch.float32).eval()
        cls.unified.load_state_dict(ck_u["model_state_dict"], strict=True)

        ck_r = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
        cls.rbp_real = RBPFoundationEncoder1024(
            n_rbps=len(ck_r["rbps"]),
            d_model=int(ck_r["d_model"]),
            seq_len=int(ck_r["seq_len"]),
        ).to(dtype=torch.float32).eval()
        cls.rbp_real.load_state_dict(ck_r["model"], strict=True)

        meta = json.loads(P2_META.read_text(encoding="utf-8"))
        cls.rbp_names = list(meta["rbp_126_names"])
        wb_idx = meta["gtex_tissues"].index("Whole_Blood")
        with h5py.File(P2_H5, "r") as hf:
            gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).float()
        with torch.no_grad():
            cls.state_a, cls.state_gl = cls.unified.get_gtex_activity(
                gtex_rbp_z[wb_idx : wb_idx + 1],
                torch.tensor([wb_idx], dtype=torch.long),
                use_delta=True,
            )

    # ------------------------------------------------------------------
    # Gate 7: score_cis_band_calibrated exact math + encode_cis_205 lock
    # ------------------------------------------------------------------
    def test_01_score_cis_band_calibrated_and_strict_load(self) -> None:
        ck_u = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
        m = ImmunoASOUnified(**ck_u["config"]).to(dtype=torch.float32).eval()
        # Verify strict=True loading succeeds with zero extra state_dict keys
        m.load_state_dict(ck_u["model_state_dict"], strict=True)
        self.assertNotIn("cis_cal_d0", m.state_dict())
        self.assertNotIn("cis_encoder.cis_cal_d0", m.state_dict())
        self.assertAlmostEqual(float(m.cis_cal_d0.item()), 0.0, places=12)

        rng = np.random.default_rng(77)
        idx = rng.integers(0, 4, size=(8, 205))
        x_oh = torch.zeros((8, 4, 205), dtype=torch.float32)
        for b in range(8):
            x_oh[b, idx[b], np.arange(205)] = 1.0

        with torch.no_grad():
            fc_ref, fcb_ref = m.encode_cis_205(x_oh)
            sc_77_d0 = m.score_cis_band_calibrated(x_oh, band=(77, 127), d0=0.0, clip_val=16.118095)
            sc_77_enc = m.cis_encoder.score_cis_band_calibrated(x_oh, band=(77, 127), d0=0.0, clip_val=16.118095)

            # d0=0 on (77, 127) matches encode_cis_205 to < 1e-5
            diff_77 = float((fcb_ref.to(torch.float64) - sc_77_d0).abs().max().item())
            self.assertLess(diff_77, 1e-5)
            self.assertEqual(float((sc_77_d0 - sc_77_enc).abs().max().item()), 0.0)

            # Verify exact formula for arbitrary band=(80, 110) and d0 in {-2.5, +3.25}
            oc = m.cis_encoder(x_oh, lib_ids=None)
            l205 = oc["logits_206"][:, :205].to(torch.float64)
            for d0_val in (-2.5, 0.0, 3.25):
                sc = m.score_cis_band_calibrated(x_oh, band=(80, 110), d0=d0_val, clip_val=None)
                lse_in = torch.logsumexp(l205[:, 80:110], dim=-1)
                d0_col = torch.full((8, 1), d0_val, dtype=torch.float64)
                lse_out = torch.logsumexp(torch.cat([l205[:, :80], l205[:, 110:205], d0_col], dim=-1), dim=-1)
                expected = lse_in - lse_out
                self.assertLess(float((sc - expected).abs().max().item()), 1e-12)

            # Updating non-persistent cis_cal_d0 changes default calibrated score but leaves encode_cis_205 bit-identical
            m.cis_cal_d0.fill_(3.25)
            sc_default = m.score_cis_band_calibrated(x_oh, band=(80, 110))
            sc_explicit = m.score_cis_band_calibrated(x_oh, band=(80, 110), d0=3.25)
            self.assertEqual(float((sc_default - sc_explicit).abs().max().item()), 0.0)

            fc_after, fcb_after = m.encode_cis_205(x_oh)
            self.assertEqual(float((fc_after - fc_ref).abs().max().item()), 0.0)
            self.assertEqual(float((fcb_after - fcb_ref).abs().max().item()), 0.0)

    # ------------------------------------------------------------------
    # Gate 1: theta = 0 AND empty ASO span BOTH reproduce WT identically
    # ------------------------------------------------------------------
    def test_02_theta_zero_and_empty_span_reproduce_wt(self) -> None:
        # 1a. Direct probability-space mixer check (including extreme logits)
        for s_wt in (
            np.array([2.5, 0.3, -1.2], dtype=np.float64),
            np.array([-38.0, 1.0, 2.0], dtype=np.float64),
            np.array([40.0, -1.0, -2.0], dtype=np.float64),
        ):
            s_draws = s_wt[None, :] + np.array([[-4.0, 1.5, 0.2], [-2.0, -0.5, 1.0]], dtype=np.float64)
            wui_w = np.array([0.0, 0.4, 1.0], dtype=np.float64)
            out = summarize_prob_space_mix(s_wt, s_draws, wui_w, target_pas_idx=0, theta=0.0)
            self.assertLessEqual(abs(out["target_pau_drop"]), 1e-12)
            self.assertLessEqual(abs(out["delta_wui"]), 1e-12)
            self.assertLessEqual(abs(out["target_competitive_logodds_drop"]), 1e-12)
            self.assertLessEqual(abs(out["target_logit_drop"]), 1e-12)
            self.assertLessEqual(abs(out["wt_target_pau"] - out["aso_target_pau"]), 1e-12)
            self.assertLessEqual(abs(out["wt_wui"] - out["aso_wui"]), 1e-12)

        # 1b. End-to-end evaluate_aso_on_locus with theta=0 on a real ASO span
        tb = _MockTwoBit({"chrTest": _make_synthetic_chr()})
        pas_coords = [2500, 2750, 3200]
        spy_rbp = _SpyRBPModel()
        th_zero = _make_thermo(len(pas_coords), theta_seq=0.0, theta_thermo=0.0, hc_spans=[(2470, 2490)])
        res_th0 = evaluate_aso_on_locus(
            tb=tb,
            chrom="chrTest",
            strand="+",
            pas_coords_5to3=pas_coords,
            target_pas_idx=0,
            aso_seq_5to3="ACGT" * 5,
            aso_s0=2470,
            aso_e0=2490,
            rbp_model=spy_rbp,
            unified_model=self.unified,
            state_a_unified=self.state_a,
            state_gl_unified=self.state_gl,
            rbp_names=self.rbp_names,
            thermo=th_zero,
            mc_samples=16,
            mc_seed=42,
        )
        self.assertEqual(res_th0["top_evicted_rbps"], [])
        for mode_k in (
            "M1_duplex_weighted_mask",
            "M2_thermo_opening",
            "M3_monotonic_evict_phi_only",
            "M3_pure_neural_rbp_evict",
        ):
            d = res_th0["models"]["immunoaso_unified"][mode_k]
            self.assertLessEqual(abs(d["target_pau_drop"]), 1e-6, mode_k)
            self.assertLessEqual(abs(d["delta_wui"]), 1e-6, mode_k)
            self.assertLessEqual(abs(d["target_competitive_logodds_drop"]), 1e-6, mode_k)
            self.assertLessEqual(abs(d["target_logit_drop"]), 1e-6, mode_k)
        # Cis-only thermo also exact WT when theta_thermo=0
        c0 = res_th0["models"]["immunoaso_cis_only_thermo"]
        self.assertLessEqual(abs(c0["target_pau_drop"]), 1e-6)
        self.assertLessEqual(abs(c0["delta_wui"]), 1e-6)
        self.assertLessEqual(abs(c0["target_competitive_logodds_drop"]), 1e-6)
        self.assertLessEqual(abs(c0["target_strength_drop"]), 1e-6)

        # 1c. End-to-end empty ASO span (aso_s0=-1, aso_e0=-1) AND zero-length span (2470, 2470)
        for s0_e, e0_e in ((-1, -1), (2470, 2470)):
            res_empty = evaluate_aso_on_locus(
                tb=tb,
                chrom="chrTest",
                strand="+",
                pas_coords_5to3=pas_coords,
                target_pas_idx=0,
                aso_seq_5to3="ACGT" * 5,
                aso_s0=s0_e,
                aso_e0=e0_e,
                rbp_model=spy_rbp,
                unified_model=self.unified,
                state_a_unified=self.state_a,
                state_gl_unified=self.state_gl,
                rbp_names=self.rbp_names,
                mc_samples=16,
                mc_seed=42,
            )
            self.assertEqual(res_empty["top_evicted_rbps"], [])
            for mode_k in (
                "M0_raw_seq_mask",
                "M1_duplex_weighted_mask",
                "M2_thermo_opening",
                "M3_monotonic_evict_phi_only",
            ):
                d = res_empty["models"]["immunoaso_unified"][mode_k]
                self.assertLessEqual(abs(d["target_pau_drop"]), 1e-6, (s0_e, mode_k))
                self.assertLessEqual(abs(d["delta_wui"]), 1e-6, (s0_e, mode_k))
                self.assertLessEqual(abs(d["target_competitive_logodds_drop"]), 1e-6, (s0_e, mode_k))
                self.assertLessEqual(abs(d["target_logit_drop"]), 1e-6, (s0_e, mode_k))

    # ------------------------------------------------------------------
    # Gate 2: theta = 1 equals exact mean of per-draw probabilities E[p^(m)]
    # ------------------------------------------------------------------
    def test_03_theta_one_equals_exact_mean_draw_probability(self) -> None:
        s_wt = np.array([3.0, 1.0, 0.5], dtype=np.float64)
        # Deliberately high-variance draws so Jensen gap E[softmax(s)] != softmax(E[s]) is large
        s_draws = np.array([
            [-6.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [-5.5, 0.2, -0.2],
            [3.5, -0.2, 0.2],
        ], dtype=np.float64)
        wui_w = np.array([0.0, 0.35, 1.0], dtype=np.float64)

        out = summarize_prob_space_mix(s_wt, s_draws, wui_w, target_pas_idx=0, theta=1.0)
        p_draws = _softmax_f64_batch(s_draws)
        p_mean_expected = p_draws.mean(axis=0)
        wui_expected = float(np.dot(p_mean_expected, wui_w))
        p_jensen_wrong = _softmax_f64_batch(s_draws.mean(axis=0))

        self.assertLess(abs(out["aso_target_pau"] - p_mean_expected[0]), 1e-12)
        self.assertLess(abs(out["aso_wui"] - wui_expected), 1e-12)
        # Verify strictly different from pre-nonlinear logit mean (Jensen's inequality gap > 0.25)
        self.assertGreater(abs(p_mean_expected[0] - p_jensen_wrong[0]), 0.25)

        # Also verify linear interpolation in probability space for intermediate theta=0.6
        out_06 = summarize_prob_space_mix(s_wt, s_draws, wui_w, target_pas_idx=0, theta=0.6)
        p_wt = _softmax_f64_batch(s_wt)
        p_06_expected = 0.4 * p_wt + 0.6 * p_mean_expected
        self.assertLess(abs(out_06["aso_target_pau"] - p_06_expected[0]), 1e-12)
        self.assertLess(abs(out_06["aso_wui"] - float(np.dot(p_06_expected, wui_w))), 1e-12)

        # End-to-end check: evaluate_aso_on_locus at theta=1 equals exact mean of per-draw probabilities
        tb = _MockTwoBit({"chrTest": _make_synthetic_chr()})
        pas_coords = [2500, 2750, 3200]
        spy_rbp = _SpyRBPModel()
        spy_uni = _SpyUnifiedWrapper(self.unified)
        th1 = _make_thermo(3, theta_seq=1.0, theta_thermo=1.0, hc_spans=[(2470, 2495)])
        res = evaluate_aso_on_locus(
            tb=tb, chrom="chrTest", strand="+", pas_coords_5to3=pas_coords, target_pas_idx=0,
            aso_seq_5to3="ACGT" * 6 + "A", aso_s0=2470, aso_e0=2495,
            rbp_model=spy_rbp, unified_model=spy_uni,
            state_a_unified=self.state_a, state_gl_unified=self.state_gl,
            thermo=th1, mc_samples=16, mc_seed=42,
        )
        # Recompute exact mean of per-draw probabilities from recorded M2 compose_state_logits (index 1)
        m2_draw_logits = spy_uni.compose_logits[1][:, :3].numpy().astype(np.float64)
        m2_draw_probs = _softmax_f64_batch(m2_draw_logits)
        m2_mean_p = m2_draw_probs.mean(axis=0)
        span = pas_coords[-1] - pas_coords[0]
        ww_np = np.array([(c - pas_coords[0]) / span for c in pas_coords], dtype=np.float64)
        m2_res = res["models"]["immunoaso_unified"]["M2_thermo_opening"]
        self.assertLess(abs(m2_res["aso_target_pau"] - float(m2_mean_p[0])), 1e-12)
        self.assertLess(abs(m2_res["aso_wui"] - float(np.dot(m2_mean_p, ww_np))), 1e-12)
        # Verify M0 (theta=1) == M2 (theta=1) identically when thermo.theta_thermo == 1.0
        self.assertEqual(
            res["models"]["immunoaso_unified"]["M0_raw_seq_mask"],
            m2_res,
        )

    # ------------------------------------------------------------------
    # Gate 3: Monotonic M3 invariants (evict <= wt, phi_M3 <= phi_WT, term2_geo(M3) == term2_geo(M2))
    # ------------------------------------------------------------------
    def test_04_monotonic_m3_invariants(self) -> None:
        self.assertTrue(self.unified.geo_uses_rbp, "Frozen checkpoint must have geo_uses_rbp=True to test term2 split")
        tb = _MockTwoBit({"chrTest": _make_synthetic_chr()})
        pas_coords = [2500, 2750, 3200]
        spy_rbp = _SpyRBPModel()
        spy_uni = _SpyUnifiedWrapper(self.unified)
        th = _make_thermo(len(pas_coords), theta_seq=0.9, theta_thermo=0.85, hc_spans=[(2470, 2495)])

        res = evaluate_aso_on_locus(
            tb=tb,
            chrom="chrTest",
            strand="+",
            pas_coords_5to3=pas_coords,
            target_pas_idx=0,
            aso_seq_5to3="ACGTACGTACGTACGTACGTACGTA",
            aso_s0=2470,
            aso_e0=2495,
            rbp_model=spy_rbp,
            unified_model=spy_uni,
            state_a_unified=self.state_a,
            state_gl_unified=self.state_gl,
            rbp_names=self.rbp_names,
            thermo=th,
            mc_samples=16,
            mc_seed=101,
        )

        # Expect exactly 3 calls: [0]=WT (B=1), [1]=M2 (B=16), [2]=M3 (B=16)
        self.assertEqual(len(spy_uni.calls), 3)
        c_wt, c_m2, c_m3 = spy_uni.calls

        # Confirm M2 and M3 share the EXACT same cis & bio draws
        self.assertEqual(float((c_m3["f_cis"] - c_m2["f_cis"]).abs().max().item()), 0.0)
        self.assertEqual(float((c_m3["bio"] - c_m2["bio"]).abs().max().item()), 0.0)

        # Confirm rloc_evict <= rloc_wt and rwid_evict <= rwid_wt on EVERY draw and channel
        rloc_wt_exp = c_wt["rbp_loc"].expand_as(c_m3["rbp_loc"])
        rwid_wt_exp = c_wt["rbp_wid"].expand_as(c_m3["rbp_wid"])
        self.assertLessEqual(float((c_m3["rbp_loc"] - rloc_wt_exp).max().item()), 1e-7)
        self.assertLessEqual(float((c_m3["rbp_wid"] - rwid_wt_exp).max().item()), 1e-7)
        # Confirm actual eviction occurred (not trivially equal to WT)
        self.assertGreater(float((rloc_wt_exp - c_m3["rbp_loc"]).max().item()), 1e-3)

        # Confirm phi_M3 <= phi_WT elementwise on EVERY draw
        phi_wt_exp = c_wt["phi_rbp"].expand_as(c_m3["phi_rbp"])
        self.assertLessEqual(float((c_m3["phi_rbp"] - phi_wt_exp).max().item()), 1e-7)

        # Confirm rbp_loc_geo == rloc_wt and rbp_wid_geo == rwid_wt in M3
        self.assertEqual(float((c_m3["rbp_loc_geo"] - rloc_wt_exp).abs().max().item()), 0.0)
        self.assertEqual(float((c_m3["rbp_wid_geo"] - rwid_wt_exp).abs().max().item()), 0.0)

        # Confirm term2_geo(M3) == term2_geo(M2) on every draw (<= 1e-6)
        t2_diff = float((c_m3["term2_geo"] - c_m2["term2_geo"]).abs().max().item())
        self.assertLessEqual(t2_diff, 1e-6)

        # Confirm alias M3_pure_neural_rbp_evict matches M3_monotonic_evict_phi_only identically
        u_m = res["models"]["immunoaso_unified"]
        self.assertEqual(u_m["M3_monotonic_evict_phi_only"], u_m["M3_pure_neural_rbp_evict"])
        self.assertEqual(
            u_m["M3_monotonic_evict_phi_only_plus_sym_ds_refold"],
            u_m["M3_pure_neural_rbp_evict_plus_sym_ds_refold"],
        )

        # Confirm all top_evicted_rbps drops are strictly non-negative
        for _, drop_val in res["top_evicted_rbps"]:
            self.assertGreaterEqual(drop_val, 0.0)

    # ------------------------------------------------------------------
    # Gate 4: Minus-strand symmetry & overlapping dual-arm union
    # ------------------------------------------------------------------
    def test_05_minus_strand_and_overlapping_interval_union(self) -> None:
        # 4a. Overlapping intervals merged identically regardless of order or splitting
        sp_a = _merge_sorted_spans([(2000, 2020), (2010, 2030)])
        sp_b = _merge_sorted_spans([(2010, 2030), (2000, 2020)])
        sp_c = _merge_sorted_spans([(2000, 2030)])
        self.assertEqual(sp_a, [(2000, 2030)])
        self.assertEqual(sp_b, sp_c)

        # 4b. Minus-strand overlapping PAS windows see the EXACT same mutated base at every shared genomic coordinate
        arms = _merge_sorted_spans([(2990, 3010), (3000, 3025), (3040, 3055)])
        g_pos = _spans_to_positions(arms)
        self.assertEqual(len(g_pos), len(np.unique(g_pos)))
        rand_g = sample_genomic_bases_sync(g_pos, mc_samples=32, mc_seed=2026)

        # Two closely spaced minus-strand PAS sites whose 1024-nt windows both cover [2990, 3055)
        cs1_a, cs1_b = 3100, 2950
        idx_a, bases_a = project_genomic_draws_to_pas_1024("-", cs1_a, g_pos, rand_g)
        idx_b, bases_b = project_genomic_draws_to_pas_1024("-", cs1_b, g_pos, rand_g)

        # Strictly unique indices (no duplicate base mutation)
        self.assertEqual(len(idx_a), len(g_pos))
        self.assertEqual(len(np.unique(idx_a)), len(idx_a))
        self.assertEqual(len(idx_b), len(g_pos))

        # Every genomic coordinate g0 maps to sense_i = (cs0 + 512) - g0 on '-' strand with identical complemented base!
        map_a = {((cs1_a - 1) + 512 - int(i)): bases_a[:, j] for j, i in enumerate(idx_a)}
        map_b = {((cs1_b - 1) + 512 - int(i)): bases_b[:, j] for j, i in enumerate(idx_b)}
        self.assertEqual(set(map_a.keys()), set(g_pos.tolist()))
        self.assertEqual(set(map_b.keys()), set(g_pos.tolist()))
        for g0_idx, g0 in enumerate(g_pos.tolist()):
            expected_minus = 3 - rand_g[:, g0_idx]
            np.testing.assert_array_equal(map_a[g0], expected_minus)
            np.testing.assert_array_equal(map_b[g0], expected_minus)

        # 4c. Exact strand projection round-trip against extract_1024_from_twobit on '-' strand
        chr_seq = _make_synthetic_chr(length=8000, seed=314)
        tb = _MockTwoBit({"chrM": chr_seq})
        base_to_int = {"A": 0, "C": 1, "G": 2, "T": 3}
        wt_plus_bases = np.array([[base_to_int[chr_seq[int(g)]] for g in g_pos]], dtype=np.int64)
        for cs1 in (cs1_a, cs1_b):
            s1024 = extract_1024_from_twobit(tb, "chrM", "-", cs1)
            s_idx, s_bases = project_genomic_draws_to_pas_1024("-", cs1, g_pos, wt_plus_bases)
            for j, pos_i in enumerate(s_idx):
                self.assertEqual("ACGT"[int(s_bases[0, j])], s1024[int(pos_i)])

        # 4d. End-to-end evaluate_aso_on_locus produces identical outputs for overlapping vs merged spans on '-' strand
        pas_minus = [3100, 2950, 2400]  # 5'->3' descending on '-' strand
        spy_rbp = _SpyRBPModel()
        th_ov1 = _make_thermo(3, 0.9, 0.8, hc_spans=[(2990, 3010), (3000, 3025)])
        th_ov2 = _make_thermo(3, 0.9, 0.8, hc_spans=[(3000, 3025), (2990, 3010)])
        th_mrg = _make_thermo(3, 0.9, 0.8, hc_spans=[(2990, 3025)])

        r1 = evaluate_aso_on_locus(
            tb=tb, chrom="chrM", strand="-", pas_coords_5to3=pas_minus, target_pas_idx=0,
            aso_seq_5to3="ACGT" * 8, aso_s0=2990, aso_e0=3025,
            rbp_model=spy_rbp, unified_model=self.unified,
            state_a_unified=self.state_a, state_gl_unified=self.state_gl,
            hc_spans_genomic=[(2990, 3010), (3000, 3025)], thermo=th_ov1, mc_samples=16, mc_seed=77,
        )
        r2 = evaluate_aso_on_locus(
            tb=tb, chrom="chrM", strand="-", pas_coords_5to3=pas_minus, target_pas_idx=0,
            aso_seq_5to3="ACGT" * 8, aso_s0=2990, aso_e0=3025,
            rbp_model=spy_rbp, unified_model=self.unified,
            state_a_unified=self.state_a, state_gl_unified=self.state_gl,
            hc_spans_genomic=[(3000, 3025), (2990, 3010)], thermo=th_ov2, mc_samples=16, mc_seed=77,
        )
        r3 = evaluate_aso_on_locus(
            tb=tb, chrom="chrM", strand="-", pas_coords_5to3=pas_minus, target_pas_idx=0,
            aso_seq_5to3="ACGT" * 8, aso_s0=2990, aso_e0=3025,
            rbp_model=spy_rbp, unified_model=self.unified,
            state_a_unified=self.state_a, state_gl_unified=self.state_gl,
            hc_spans_genomic=[(2990, 3025)], thermo=th_mrg, mc_samples=16, mc_seed=77,
        )
        self.assertEqual(r1["models"]["immunoaso_unified"], r2["models"]["immunoaso_unified"])
        self.assertEqual(r1["models"]["immunoaso_unified"], r3["models"]["immunoaso_unified"])

        # 4e. Exact '+' vs reverse-complement '-' mirror chromosome WT sequence parity
        L_chr = len(chr_seq)
        rc_chr = rc(chr_seq)
        tb_rc = _MockTwoBit({"chrP": chr_seq, "chrRC": rc_chr})
        cs_plus = 2750
        # 1-based genomic coordinate cs_plus (0-based cs_plus-1) maps to 0-based (L_chr - cs_plus) in rc_chr -> 1-based (L_chr - cs_plus + 1)
        cs_minus_mirror = L_chr - cs_plus + 1
        s_plus = extract_1024_from_twobit(tb_rc, "chrP", "+", cs_plus)
        s_minus = extract_1024_from_twobit(tb_rc, "chrRC", "-", cs_minus_mirror)
        self.assertEqual(s_plus, s_minus)

    # ------------------------------------------------------------------
    # Gate 5: PAS permutation, batching/padding (K=2..8 -> 16), uniform shift invariance
    # ------------------------------------------------------------------
    def test_06_permutation_padding_and_uniform_logit_shift_invariance(self) -> None:
        # 5a. Uniform logit shift invariance (s -> s + 17.3 AND per-draw offsets)
        rng = np.random.default_rng(55)
        for K in (2, 4, 8):
            s_wt = rng.normal(0.0, 2.0, size=(K,))
            s_dr = s_wt[None, :] + rng.normal(-0.8, 1.0, size=(32, K))
            wui_w = np.linspace(0.0, 1.0, K)
            for t_idx in (0, K - 1):
                base = summarize_prob_space_mix(s_wt, s_dr, wui_w, target_pas_idx=t_idx, theta=0.73)
                # Uniform shift +17.3 across WT and draws
                shifted = summarize_prob_space_mix(s_wt + 17.3, s_dr + 17.3, wui_w, target_pas_idx=t_idx, theta=0.73)
                for key in (
                    "wt_target_pau",
                    "aso_target_pau",
                    "target_pau_drop",
                    "wt_wui",
                    "aso_wui",
                    "delta_wui",
                    "wt_target_competitive_logodds",
                    "aso_target_competitive_logodds",
                    "target_competitive_logodds_drop",
                ):
                    self.assertLess(abs(base[key] - shifted[key]), 1e-12, (K, t_idx, key))

                # Different constant shift per draw (+17.3 on WT, +17.3 + 2.5*m on draw m) STILL leaves p, wui, Delta d_t invariant!
                per_draw_shift = 17.3 + 2.5 * np.arange(32, dtype=np.float64)[:, None]
                shifted_var = summarize_prob_space_mix(
                    s_wt - 9.4, s_dr + per_draw_shift, wui_w, target_pas_idx=t_idx, theta=0.73
                )
                self.assertLess(abs(base["target_competitive_logodds_drop"] - shifted_var["target_competitive_logodds_drop"]), 1e-12)
                self.assertLess(abs(base["delta_wui"] - shifted_var["delta_wui"]), 1e-12)
                self.assertLess(abs(base["target_pau_drop"] - shifted_var["target_pau_drop"]), 1e-12)

        # 5b. PAS permutation invariance of probability-space mixer & coordinate-keyed sampling
        s_wt = np.array([2.1, -0.4, 1.3, 0.2, -1.7], dtype=np.float64)
        s_dr = s_wt[None, :] + rng.normal(0.0, 0.9, size=(16, 5))
        wui_w = np.array([0.0, 0.15, 0.5, 0.8, 1.0], dtype=np.float64)
        perm = np.array([3, 0, 4, 1, 2], dtype=np.int64)
        t_orig = 2
        t_perm = int(np.flatnonzero(perm == t_orig)[0])
        out_orig = summarize_prob_space_mix(s_wt, s_dr, wui_w, target_pas_idx=t_orig, theta=0.8)
        out_perm = summarize_prob_space_mix(s_wt[perm], s_dr[:, perm], wui_w[perm], target_pas_idx=t_perm, theta=0.8)
        for key in (
            "wt_target_pau",
            "aso_target_pau",
            "target_pau_drop",
            "wt_wui",
            "aso_wui",
            "delta_wui",
            "target_competitive_logodds_drop",
            "target_logit_drop",
        ):
            self.assertLess(abs(out_orig[key] - out_perm[key]), 1e-13, key)

        # Synchronized genomic draws are independent of PAS ordering
        g_pos = np.arange(2480, 2500, dtype=np.int64)
        rand_g = sample_genomic_bases_sync(g_pos, mc_samples=16, mc_seed=42)
        pas_list = [2500, 2600, 2700, 2800]
        proj_fwd = [project_genomic_draws_to_pas_1024("+", c, g_pos, rand_g) for c in pas_list]
        proj_rev = [project_genomic_draws_to_pas_1024("+", c, g_pos, rand_g) for c in reversed(pas_list)]
        for i in range(len(pas_list)):
            np.testing.assert_array_equal(proj_fwd[i][0], proj_rev[len(pas_list) - 1 - i][0])
            np.testing.assert_array_equal(proj_fwd[i][1], proj_rev[len(pas_list) - 1 - i][1])

        # 5c. Batching & padding invariance on frozen ImmunoASOUnified across K in {2, 3, 5, 8} padded to 16
        loci_inputs = []
        for idx_k, K in enumerate((2, 3, 5, 8)):
            coords = [100000 + 300 * j for j in range(K)]
            geo = compute_pas_geo_exact(coords)
            fc = rng.normal(0.0, 1.5, size=(K,)).astype(np.float32)
            fcb = rng.normal(0.0, 1.5, size=(K,)).astype(np.float32)
            bio = rng.uniform(0.0, 1.0, size=(K, 8)).astype(np.float32)
            rl = rng.uniform(0.0, 1.0, size=(K, 126)).astype(np.float32)
            rw = rng.uniform(0.0, 1.0, size=(K, 126)).astype(np.float32)
            ww = np.linspace(0.0, 1.0, K, dtype=np.float32)
            loci_inputs.append((K, coords, geo, fc, fcb, bio, rl, rw, ww))

        def _pack(items, pad_fill: float):
            B = len(items)
            fc_t = torch.full((B, 16), pad_fill, dtype=torch.float32)
            fcb_t = torch.full((B, 16), pad_fill, dtype=torch.float32)
            geo_t = torch.full((B, 16, 9), pad_fill, dtype=torch.float32)
            bio_t = torch.full((B, 16, 8), pad_fill, dtype=torch.float32)
            rl_t = torch.full((B, 16, 126), pad_fill, dtype=torch.float32)
            rw_t = torch.full((B, 16, 126), pad_fill, dtype=torch.float32)
            coords_t = torch.full((B, 16), int(abs(pad_fill) * 1000), dtype=torch.int64)
            ww_t = torch.full((B, 16), pad_fill, dtype=torch.float32)
            vm_t = torch.zeros((B, 16), dtype=torch.bool)
            for bi, (K, coords, geo, fc, fcb, bio, rl, rw, ww) in enumerate(items):
                fc_t[bi, :K] = torch.from_numpy(fc)
                fcb_t[bi, :K] = torch.from_numpy(fcb)
                geo_t[bi, :K] = torch.from_numpy(geo)
                bio_t[bi, :K] = torch.from_numpy(bio)
                rl_t[bi, :K] = torch.from_numpy(rl)
                rw_t[bi, :K] = torch.from_numpy(rw)
                coords_t[bi, :K] = torch.tensor(coords, dtype=torch.int64)
                ww_t[bi, :K] = torch.from_numpy(ww)
                vm_t[bi, :K] = True
            return fc_t, fcb_t, geo_t, bio_t, rl_t, rw_t, coords_t, ww_t, vm_t

        with torch.no_grad():
            # Batched with zero-padding vs batched with extreme garbage padding (+50.0) in invalid slots
            b_zero = _pack(loci_inputs, 0.0)
            b_garb = _pack(loci_inputs, 50.0)
            base_z = self.unified.compute_locus_base_terms(
                b_zero[0], b_zero[1], b_zero[2], b_zero[3], None, b_zero[4], b_zero[5], b_zero[6], b_zero[8]
            )
            out_z = self.unified.compose_state_logits(
                base_z, b_zero[8], b_zero[7], self.state_a.expand(4, -1), self.state_gl.expand(4)
            )
            base_g = self.unified.compute_locus_base_terms(
                b_garb[0], b_garb[1], b_garb[2], b_garb[3], None, b_garb[4], b_garb[5], b_garb[6], b_garb[8]
            )
            out_g = self.unified.compose_state_logits(
                base_g, b_garb[8], b_garb[7], self.state_a.expand(4, -1), self.state_gl.expand(4)
            )

            # Also compare against single-item batch B=1
            for bi, item in enumerate(loci_inputs):
                K = item[0]
                s_one = _pack([item], 0.0)
                base_1 = self.unified.compute_locus_base_terms(
                    s_one[0], s_one[1], s_one[2], s_one[3], None, s_one[4], s_one[5], s_one[6], s_one[8]
                )
                out_1 = self.unified.compose_state_logits(
                    base_1, s_one[8], s_one[7], self.state_a, self.state_gl
                )
                for key in ("term1_cis", "term2_geo", "term3_base", "phi_rbp"):
                    self.assertLess(float((base_z[key][bi, :K] - base_g[key][bi, :K]).abs().max().item()), 1e-5, (K, key))
                    self.assertLess(float((base_z[key][bi, :K] - base_1[key][0, :K]).abs().max().item()), 1e-5, (K, key))
                for key in ("logits", "probs"):
                    self.assertLess(float((out_z[key][bi, :K] - out_g[key][bi, :K]).abs().max().item()), 1e-5, (K, key))
                    self.assertLess(float((out_z[key][bi, :K] - out_1[key][0, :K]).abs().max().item()), 1e-5, (K, key))
                self.assertLess(abs(float(out_z["wui"][bi].item()) - float(out_g["wui"][bi].item())), 1e-5)
                self.assertLess(abs(float(out_z["wui"][bi].item()) - float(out_1["wui"][0].item())), 1e-5)

    # ------------------------------------------------------------------
    # Gate 6: K = 1 single-PAS probability-space mixing test
    # ------------------------------------------------------------------
    def test_07_single_pas_k1_sigmoid_mixing(self) -> None:
        s_wt = np.array([1.8], dtype=np.float64)
        s_draws = np.array([[-1.2], [-0.4], [0.2], [-2.5]], dtype=np.float64)
        wui_w = np.array([1.0], dtype=np.float64)

        for theta in (0.0, 0.65, 1.0):
            for is_cis in (False, True):
                out = summarize_prob_space_mix(s_wt, s_draws, wui_w, target_pas_idx=0, theta=theta, is_cis_only=is_cis)
                q_wt = float(_sigmoid_f64(1.8))
                q_mean = float(np.mean(_sigmoid_f64(s_draws[:, 0])))
                q_obs_exp = (1.0 - theta) * q_wt + theta * q_mean
                self.assertTrue(out["is_single_pas"])
                self.assertAlmostEqual(out["single_pas_prob_wt"], q_wt, places=12)
                self.assertAlmostEqual(out["single_pas_prob_obs"], q_obs_exp, places=12)
                self.assertAlmostEqual(out["single_pas_prob_drop"], q_wt - q_obs_exp, places=12)
                self.assertAlmostEqual(out["target_pau_drop"], q_wt - q_obs_exp, places=12)
                # Competitive multi-PAS fields must be explicitly None
                self.assertIsNone(out["target_competitive_logodds_drop"])
                self.assertIsNone(out["wt_target_competitive_logodds"])
                self.assertIsNone(out["aso_target_competitive_logodds"])
                self.assertIsNone(out["multipas_delta_wui"])
                self.assertIsNone(out["multipas_target_pau_drop"])
                # Legacy formatter float guard
                self.assertIsInstance(out["delta_wui"], float)
                self.assertTrue(math.isfinite(out["delta_wui"]))
                if theta > 0.0:
                    self.assertGreater(out["single_pas_prob_drop"], 0.1)
                else:
                    self.assertEqual(out["single_pas_prob_drop"], 0.0)

        # End-to-end K=1 test through evaluate_aso_on_locus on frozen ImmunoASOUnified
        tb = _MockTwoBit({"chrSingle": _make_synthetic_chr()})
        spy_rbp = _SpyRBPModel()
        th = _make_thermo(1, theta_seq=0.95, theta_thermo=0.9, hc_spans=[(2475, 2495)])
        res_k1 = evaluate_aso_on_locus(
            tb=tb,
            chrom="chrSingle",
            strand="+",
            pas_coords_5to3=[2500],
            target_pas_idx=0,
            aso_seq_5to3="ACGT" * 5,
            aso_s0=2475,
            aso_e0=2495,
            rbp_model=spy_rbp,
            unified_model=self.unified,
            state_a_unified=self.state_a,
            state_gl_unified=self.state_gl,
            thermo=th,
            mc_samples=16,
            mc_seed=42,
        )
        self.assertTrue(res_k1["is_single_pas"])
        m3 = res_k1["models"]["immunoaso_unified"]["M3_monotonic_evict_phi_only"]
        self.assertTrue(m3["is_single_pas"])
        self.assertIsNone(m3["target_competitive_logodds_drop"])
        self.assertIsNone(m3["multipas_delta_wui"])
        self.assertIsNotNone(m3["single_pas_prob_drop"])
        self.assertNotEqual(m3["single_pas_prob_drop"], 0.0)
        # Ensure legacy format string from eval_phase4_pillar4_wetlab_blind.py never crashes
        fmt_check = f"Δs={m3['target_logit_drop']:+5.2f} ΔPAU={-m3['target_pau_drop']:+6.3f} ΔWUI={m3['delta_wui']:+6.3f}"
        self.assertIn("ΔWUI=", fmt_check)

    # ------------------------------------------------------------------
    # Gate 9: Dev-only chr18-19 (locus_split == 1) MC=64 vs MC=256 convergence sanity
    # ------------------------------------------------------------------
    def test_08_dev_chr18_19_mc64_convergence_sanity(self) -> None:
        if not (HG38_2BIT.exists() and P2_H5.exists()):
            self.skipTest("hg38.2bit or phase2_endogenous_loci.h5 not present")

        tb = open_twobit(str(HG38_2BIT))
        meta = json.loads(P2_META.read_text(encoding="utf-8"))
        chroms = list(meta["locus_chroms"])
        with h5py.File(P2_H5, "r") as hf:
            splits = hf["locus_split"][:]
            slices = hf["locus_slices"][:]
            pas_coords_flat = hf["pas_coords"][:]

        # Pick 2 dev chr18-19 multi-PAS loci (1 '+' strand, 1 '-' strand) strictly from locus_split == 1
        picked: list[tuple[str, str, list[int]]] = []
        for target_strand in ("+", "-"):
            for i in range(len(splits)):
                if int(splits[i]) != 1:
                    continue
                if chroms[i] not in ("chr18", "chr19"):
                    continue
                s_lo, k = int(slices[i, 0]), int(slices[i, 1])
                if not (2 <= k <= 5):
                    continue
                coords = [int(c) for c in pas_coords_flat[s_lo : s_lo + k]]
                strand = "+" if coords[-1] > coords[0] else "-"
                if strand != target_strand:
                    continue
                picked.append((chroms[i], strand, coords))
                break
        self.assertEqual(len(picked), 2, "Expected at least one '+' and one '-' chr18-19 dev locus")

        # Verify exact prefix nesting of synchronized genomic draws (MC=16 subset of MC=64 subset of MC=256)
        g_test = np.arange(100000, 100020, dtype=np.int64)
        d16 = sample_genomic_bases_sync(g_test, 16, 42)
        d64 = sample_genomic_bases_sync(g_test, 64, 42)
        d256 = sample_genomic_bases_sync(g_test, 256, 42)
        np.testing.assert_array_equal(d16, d64[:16])
        np.testing.assert_array_equal(d64, d256[:64])

        # Run MC=64 vs MC=256 (plus legacy_premean audit mode) on both chr18-19 dev loci (CSE occlusion)
        for chrom, strand, coords in picked:
            s1024 = extract_1024_from_twobit(tb, chrom, strand, coords[0])
            _, anc70_arr = compute_pas_bio_batch([s1024])
            anc70 = int(anc70_arr[0])
            cs0 = coords[0] - 1
            if strand == "+":
                s0 = (cs0 - 512) + anc70
                e0 = s0 + 20
            else:
                w_hi = cs0 + 513
                e0 = w_hi - anc70
                s0 = e0 - 20
            tgt_g = tb[chrom][s0:e0].upper()
            aso_seq = rc(rc(tgt_g) if strand == "-" else tgt_g)
            th = _make_thermo(len(coords), theta_seq=1.0, theta_thermo=1.0, hc_spans=[(s0, e0)])

            r64 = evaluate_aso_on_locus(
                tb=tb, chrom=chrom, strand=strand, pas_coords_5to3=coords, target_pas_idx=0,
                aso_seq_5to3=aso_seq, aso_s0=s0, aso_e0=e0,
                rbp_model=self.rbp_real, unified_model=self.unified,
                state_a_unified=self.state_a, state_gl_unified=self.state_gl,
                rbp_names=self.rbp_names, thermo=th, mask_mode="mc64", mc_samples=64, mc_seed=42,
                simulator_mode="sync_prob",
            )
            r256 = evaluate_aso_on_locus(
                tb=tb, chrom=chrom, strand=strand, pas_coords_5to3=coords, target_pas_idx=0,
                aso_seq_5to3=aso_seq, aso_s0=s0, aso_e0=e0,
                rbp_model=self.rbp_real, unified_model=self.unified,
                state_a_unified=self.state_a, state_gl_unified=self.state_gl,
                rbp_names=self.rbp_names, thermo=th, mask_mode="mc64", mc_samples=256, mc_seed=42,
                simulator_mode="sync_prob",
            )
            r_leg = evaluate_aso_on_locus(
                tb=tb, chrom=chrom, strand=strand, pas_coords_5to3=coords, target_pas_idx=0,
                aso_seq_5to3=aso_seq, aso_s0=s0, aso_e0=e0,
                rbp_model=self.rbp_real, unified_model=self.unified,
                state_a_unified=self.state_a, state_gl_unified=self.state_gl,
                rbp_names=self.rbp_names, thermo=th, mask_mode="mc16", mc_samples=16, mc_seed=42,
                simulator_mode="legacy_premean",
            )

            m3_64 = r64["models"]["immunoaso_unified"]["M3_monotonic_evict_phi_only"]
            m3_256 = r256["models"]["immunoaso_unified"]["M3_monotonic_evict_phi_only"]
            m3_leg = r_leg["models"]["immunoaso_unified"]["M3_monotonic_evict_phi_only"]

            # MC=64 vs MC=256 tight convergence check (matching P0-A MC=64 convergence band)
            self.assertLess(abs(m3_64["delta_wui"] - m3_256["delta_wui"]), 0.03)
            self.assertLess(abs(m3_64["target_pau_drop"] - m3_256["target_pau_drop"]), 0.04)
            # Legacy audit mode produces finite valid outputs
            self.assertTrue(math.isfinite(m3_leg["target_competitive_logodds_drop"]))
            # All evicted RBPs strictly non-negative
            for _, ev in r64["top_evicted_rbps"]:
                self.assertGreaterEqual(ev, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
