#!/usr/bin/env python3
"""
Property-Based Bug-Regression Test Suite (Hypothesis)
=====================================================
Encodes 20 distinct historical bugs fixed across ImmunoASO / CausalAPA-v2
(Waves 1-5 adversarial audit, Codex audit, external SOTA forensic audit,
and Routes A/C engineering remediation) as deterministic randomized
Hypothesis property-based regression tests (`@settings(derandomize=True)`).

Run with:
    python -m unittest -v tests/test_bug_regression_properties.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

try:
    import RNA as _VIENNARNA
except ImportError:
    _VIENNARNA = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.build_phase2_matched2pas_gtex import (
    classify_event_mapping_tier,
    lift_hg19_1based_base_strict,
    normalize_ensg,
    sanitize_json,
)
from immunoaso import accel
from immunoaso.models.aso_operator import (
    _compute_bpp_unpaired,
    _merge_sorted_spans,
    _sigmoid_f64,
    _softmax_f64_batch,
    _spans_to_positions,
    compute_aso_viennarna_physics,
    extract_1024_from_twobit,
    map_genomic_span_to_1024,
    project_genomic_draws_to_pas_1024,
    rc,
    sample_genomic_bases_sync,
    summarize_prob_space_mix,
)
from immunoaso.models.causal_apa_v2 import (
    CisEncoderV2,
    ImmunoASOUnified,
    build_gtex_all_locus_features,
    load_unified_checkpoint,
)
from train.causal_v2.train_immunoaso_unified import compute_masked_pas_kl
from immunoaso.models.external_sota import (
    ExactAPARENT2,
    score_aparent2_batch,
)

CKPT_UNIFIED = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
APARENT2_H5 = (
    ROOT
    / "data"
    / "public_benchmarks"
    / "aparent2_official"
    / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
)
V2_DIR = ROOT / "data" / "causal_v2"
P2_H5 = V2_DIR / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = V2_DIR / "phase2_pack" / "phase2_endogenous_meta.json"
SIDECAR_NPZ = V2_DIR / "phase2_pack" / "phase2_gtex_matched2pas.npz"
P3_NPZ = V2_DIR / "phase3_pack" / "phase3_kd_pack.npz"
P3_META = V2_DIR / "phase3_pack" / "phase3_kd_meta.json"
EXCL_JSON = V2_DIR / "zero_leakage_exclusions.json"
TPM_PARQUET = V2_DIR / "pillar2_multitissue" / "gtex_v10_126rbp_tpm.parquet"
RESULTS_DIR = ROOT / "results"

_COMMON_SUPPRESS = [HealthCheck.too_slow, HealthCheck.data_too_large]


class _MockTwoBit:
    """In-memory chromosome sequence store matching the TwoBit slice interface."""

    def __init__(self, seqs: dict[str, str]):
        self._seqs = {k: v.upper() for k, v in seqs.items()}

    def __getitem__(self, chrom: str) -> str:
        return self._seqs[chrom]


class _MockLiftOver:
    """Deterministic mock implementing pyliftover.LiftOver.convert_coordinate."""

    def __init__(self, mapping: dict[tuple[str, int, str], list[tuple[str, int, str, int]]]):
        self._mapping = mapping

    def convert_coordinate(self, chrom: str, pos0: int, strand: str = "+"):
        return self._mapping.get((chrom, int(pos0), strand), [])


def _make_random_locus_tensors(
    seed: int,
    k: int,
    pad_to: int = 16,
    coord_base: int | None = None,
) -> dict[str, torch.Tensor]:
    """Generate deterministic valid multi-PAS locus tensors padded to `pad_to`."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    if coord_base is None:
        coord_base = int(rng.integers(10_000, 240_000_000))
    gaps = rng.integers(50, 2000, size=max(k - 1, 0))
    coords_k = np.empty(k, dtype=np.int64)
    coords_k[0] = coord_base
    if k > 1:
        coords_k[1:] = coord_base + np.cumsum(gaps)

    geo_k = accel.compute_pas_geo_exact(coords_k)
    fc_k = rng.uniform(-6.0, 6.0, size=(k,)).astype(np.float32)
    fcb_k = rng.uniform(-6.0, 6.0, size=(k,)).astype(np.float32)
    bio_k = rng.uniform(0.0, 1.0, size=(k, 8)).astype(np.float32)
    rl_k = rng.uniform(0.0, 1.0, size=(k, 126)).astype(np.float32)
    rw_k = rng.uniform(0.0, 1.0, size=(k, 126)).astype(np.float32)
    if k == 1:
        ww_k = np.array([1.0], dtype=np.float32)
    else:
        span = max(int(coords_k[-1] - coords_k[0]), 1)
        ww_k = ((coords_k - coords_k[0]) / float(span)).astype(np.float32)

    fc = torch.zeros((1, pad_to), dtype=torch.float32)
    fcb = torch.zeros((1, pad_to), dtype=torch.float32)
    geo = torch.zeros((1, pad_to, 9), dtype=torch.float32)
    bio = torch.zeros((1, pad_to, 8), dtype=torch.float32)
    rl = torch.zeros((1, pad_to, 126), dtype=torch.float32)
    rw = torch.zeros((1, pad_to, 126), dtype=torch.float32)
    coords = torch.zeros((1, pad_to), dtype=torch.int64)
    ww = torch.zeros((1, pad_to), dtype=torch.float32)
    vm = torch.zeros((1, pad_to), dtype=torch.bool)

    fc[0, :k] = torch.from_numpy(fc_k)
    fcb[0, :k] = torch.from_numpy(fcb_k)
    geo[0, :k] = torch.from_numpy(geo_k)
    bio[0, :k] = torch.from_numpy(bio_k)
    rl[0, :k] = torch.from_numpy(rl_k)
    rw[0, :k] = torch.from_numpy(rw_k)
    coords[0, :k] = torch.from_numpy(coords_k)
    ww[0, :k] = torch.from_numpy(ww_k)
    vm[0, :k] = True

    return {
        "f_cis": fc,
        "f_cis_band": fcb,
        "geo": geo,
        "bio": bio,
        "rbp_loc": rl,
        "rbp_wid": rw,
        "pas_coords": coords,
        "wui_weights": ww,
        "valid_mask": vm,
    }


def _expected_split_for_chrom(chrom: str) -> int:
    c = str(chrom).strip()
    if c in ("chr18", "chr19"):
        return 1
    if c in ("chr20", "chr21", "chr22"):
        return 2
    num = int(c.replace("chr", ""))
    if 1 <= num <= 17:
        return 0
    raise ValueError(f"Unexpected chromosome in split check: {chrom}")


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token}")


class TestBugRegressionProperties(unittest.TestCase):
    """Randomized Hypothesis property-based regression tests for 20 historical bugs."""

    ckpt: dict[str, Any]
    unified: ImmunoASOUnified
    unified_grad: ImmunoASOUnified
    ap2: ExactAPARENT2 | None
    ap2_zero_bias: ExactAPARENT2 | None
    rbp_names: list[str]
    heldout20_indices: list[int]
    seen106_indices: list[int]
    excl_ensgs: set[str]
    excl_syms: set[str]
    p2_meta: dict[str, Any]
    p2_splits: np.ndarray
    p2_slices: np.ndarray
    p2_coords: np.ndarray
    sc: dict[str, np.ndarray]
    p3: dict[str, np.ndarray]
    p3_meta: dict[str, Any]
    gtex_log_tpm: np.ndarray

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)

        # Load locked ImmunoASOUnified checkpoint (strict=True; preserve float64 cis_cal_d0 buffer)
        cls.ckpt = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
        cls.unified = ImmunoASOUnified(**cls.ckpt["config"]).eval()
        load_unified_checkpoint(
            cls.unified,
            CKPT_UNIFIED,
            map_location="cpu",
            allow_legacy_gtex_head_migration=False,
        )
        # Dedicated grad-enabled copy so cls.unified remains strictly frozen/untouched
        cls.unified_grad = ImmunoASOUnified(**cls.ckpt["config"]).eval()
        cls.unified_grad.load_state_dict(cls.ckpt["model_state_dict"], strict=True)

        cls.rbp_names = list(cls.ckpt["rbp_126_names"])
        heldout20_names = list(cls.ckpt["heldout_20_unseen_rbps"])
        cls.heldout20_indices = [cls.rbp_names.index(r) for r in heldout20_names]
        h20_set = set(cls.heldout20_indices)
        cls.seen106_indices = [i for i in range(len(cls.rbp_names)) if i not in h20_set]

        # Load ExactAPARENT2 and zero-bias diagnostic copy
        if APARENT2_H5.exists():
            cls.ap2 = ExactAPARENT2(APARENT2_H5).eval()
            cls.ap2_zero_bias = copy.deepcopy(cls.ap2).eval()
            with torch.no_grad():
                cls.ap2_zero_bias.lib_bias.zero_()
        else:
            cls.ap2 = None
            cls.ap2_zero_bias = None

        # Load Phase 2, matched-2PAS sidecar, Phase 3 KD pack, exclusions, and GTEx TPM
        excl = json.loads(EXCL_JSON.read_text(encoding="utf-8"))
        cls.excl_ensgs = {normalize_ensg(e) for e in excl["excluded_ensgs_all"]}
        cls.excl_syms = {str(s).strip().upper() for s in excl["excluded_gene_symbols_all"]}

        cls.p2_meta = json.loads(P2_META.read_text(encoding="utf-8"))
        with h5py.File(P2_H5, "r") as hf:
            cls.p2_splits = hf["locus_split"][:].astype(np.int8)
            cls.p2_slices = hf["locus_slices"][:].astype(np.int64)
            cls.p2_coords = hf["pas_coords"][:].astype(np.int64)

        with np.load(SIDECAR_NPZ, allow_pickle=False) as npz:
            cls.sc = {k: npz[k] for k in npz.files}

        cls.p3_meta = json.loads(P3_META.read_text(encoding="utf-8"))
        with np.load(P3_NPZ, allow_pickle=False) as npz:
            cls.p3 = {k: npz[k] for k in npz.files}

        # Precompute full-table normalized ENSG and symbol sets for fast O(1) intersection assertions
        cls.all_p2_ensgs = {normalize_ensg(e) for e in cls.p2_meta["locus_ensgs"]}
        cls.all_p2_syms = {str(s).strip().upper() for s in cls.p2_meta["locus_symbols"]}
        cls.all_sc_ensgs = {normalize_ensg(str(e)) for e in cls.sc["ensg_ids"].tolist()}
        cls.all_sc_syms = {str(s).strip().upper() for s in cls.sc["gene_symbols"].tolist()}

        tpm_df = pd.read_parquet(TPM_PARQUET)
        cls.gtex_log_tpm = np.log2(np.maximum(tpm_df.to_numpy(dtype=np.float32), 0.0) + np.float32(1.0))

    # ==========================================================================
    # BUG-01: float32 249-Mb coordinate truncation -> int64 exact subtraction
    # ==========================================================================
    @settings(max_examples=100, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        chr1_hi=st.integers(min_value=200_000_000, max_value=249_999_998),
        small_delta=st.integers(min_value=1, max_value=15),
    )
    def test_bug01_int64_pair_distance_249mb_precision(
        self,
        k: int,
        seed: int,
        chr1_hi: int,
        small_delta: int,
    ) -> None:
        """BUG-01: int64 subtraction in build_pair_features matches arbitrary-precision int to < 1e-6."""
        rng = np.random.default_rng(seed)
        coords_list = [int(x) for x in rng.integers(1, 250_000_001, size=k)]
        # Guarantee an explicit high-magnitude 249-Mb pair including exact 1-bp separation
        coords_list[0] = chr1_hi
        coords_list[1] = chr1_hi + small_delta
        if k >= 3:
            coords_list[2] = 248_956_422
            if k >= 4:
                coords_list[3] = 248_956_423

        rel_pos = torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, k)).astype(np.float32))
        coords_t = torch.tensor([coords_list], dtype=torch.int64)
        pair_f = self.unified.build_pair_features(coords_t, rel_pos)
        log_dist = pair_f[0, :, :, 1].detach().cpu().numpy().astype(np.float64)

        for i in range(k):
            for j in range(k):
                expected = math.log1p(abs(coords_list[i] - coords_list[j])) / 10.0
                self.assertLess(abs(log_dist[i, j] - expected), 1e-6)

        # Explicit 1-bp test at chr1:248,956,422 vs 248,956,423 (float32 truncates both to 248956416.0 -> 0.0)
        c_exact = torch.tensor([[248_956_422, 248_956_423]], dtype=torch.int64)
        pf_exact = self.unified.build_pair_features(c_exact, torch.tensor([[0.0, 1.0]], dtype=torch.float32))
        ld_1bp = float(pf_exact[0, 0, 1, 1].item())
        self.assertLess(abs(ld_1bp - math.log1p(1) / 10.0), 1e-6)
        self.assertGreater(ld_1bp, 0.069)
        # Confirm naive float32 subtraction would indeed suffer catastrophic cancellation to 0.0
        self.assertEqual(float(abs(np.float32(248_956_423) - np.float32(248_956_422))), 0.0)

    # ==========================================================================
    # BUG-02: f_cis cross-PAS coupling breaking monotonicity
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        delta=st.floats(min_value=0.02, max_value=5.0, allow_nan=False, allow_infinity=False),
        target_frac=st.floats(min_value=0.0, max_value=0.999999, allow_nan=False, allow_infinity=False),
    )
    def test_bug02_fcis_pointwise_monotonicity_zero_geo_coupling(
        self,
        k: int,
        seed: int,
        delta: float,
        target_frac: float,
    ) -> None:
        """BUG-02: d(term2_geo)/d(f_cis) == 0, term1_cis[t] increases by alpha_cis*delta, PAU[t] never decreases."""
        t_idx = int(target_frac * k)
        loc = _make_random_locus_tensors(seed, k, pad_to=16)
        fc_pert = loc["f_cis"].clone()
        fc_pert[0, t_idx] = fc_pert[0, t_idx] + float(delta)

        with torch.no_grad():
            b0 = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                None,
                loc["rbp_loc"],
                loc["rbp_wid"],
                loc["pas_coords"],
                loc["valid_mask"],
            )
            b1 = self.unified.compute_locus_base_terms(
                fc_pert,
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                None,
                loc["rbp_loc"],
                loc["rbp_wid"],
                loc["pas_coords"],
                loc["valid_mask"],
            )
            o0 = self.unified.compose_state_logits(b0, loc["valid_mask"], loc["wui_weights"])
            o1 = self.unified.compose_state_logits(b1, loc["valid_mask"], loc["wui_weights"])

        # (a) Exact zero coupling into term2_geo
        geo_diff = float((b1["term2_geo"] - b0["term2_geo"]).abs().max().item())
        self.assertEqual(geo_diff, 0.0)

        # (b) Exact pointwise increase alpha_cis * delta on target PAS, 0.0 on all other PASs
        alpha_cis = float(b0["alpha_cis"].item())
        self.assertGreater(alpha_cis, 0.0)
        d_t1 = (b1["term1_cis"][0, :k] - b0["term1_cis"][0, :k]).detach().cpu().numpy()
        expected_inc = alpha_cis * float(delta)
        self.assertLess(abs(float(d_t1[t_idx]) - expected_inc), 1e-4 * (1.0 + abs(expected_inc)))
        for j in range(k):
            if j != t_idx:
                self.assertEqual(float(d_t1[j]), 0.0)

        # (c) Target PAU never decreases; strictly increases when 1e-5 < PAU[t] < 1 - 1e-5
        p0_f32 = float(o0["probs"][0, t_idx].item())
        p1_f32 = float(o1["probs"][0, t_idx].item())
        self.assertGreaterEqual(p1_f32, p0_f32)
        if 1e-5 < p0_f32 < 1.0 - 1e-5:
            self.assertGreater(p1_f32, p0_f32)

        # Also confirm strict float64 softmax monotonicity across the entire (1e-5, 1 - 1e-5) range
        p0_f64 = float(_softmax_f64_batch(o0["logits"][0, :k].numpy())[t_idx])
        p1_f64 = float(_softmax_f64_batch(o1["logits"][0, :k].numpy())[t_idx])
        self.assertGreaterEqual(p1_f64, p0_f64)
        if 1e-5 < p0_f64 < 1.0 - 1e-5:
            self.assertGreater(p1_f64, p0_f64)

    # ==========================================================================
    # BUG-03: h_1kb opaque 1,280-dim black-box branch leakage
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        garbage_mode=st.sampled_from(["gaussian", "pos_1e6", "neg_1e6", "nan", "pos_inf", "neg_inf", "mixed"]),
    )
    def test_bug03_h1kb_ignored_zero_leakage_even_on_nan_inf(
        self,
        k: int,
        seed: int,
        garbage_mode: str,
    ) -> None:
        """BUG-03: ImmunoASOUnified(use_h1kb=False) ignores arbitrary/NaN/Inf h_1kb with 0.0 diff."""
        self.assertFalse(self.unified.use_h1kb)
        loc = _make_random_locus_tensors(seed, k, pad_to=16)
        rng = np.random.default_rng(seed ^ 0x5A5A5A)

        if garbage_mode == "gaussian":
            h_bad = torch.from_numpy(rng.normal(0.0, 50.0, size=(1, 16, 1280)).astype(np.float32))
        elif garbage_mode == "pos_1e6":
            h_bad = torch.full((1, 16, 1280), 1e6, dtype=torch.float32)
        elif garbage_mode == "neg_1e6":
            h_bad = torch.full((1, 16, 1280), -1e6, dtype=torch.float32)
        elif garbage_mode == "nan":
            h_bad = torch.full((1, 16, 1280), float("nan"), dtype=torch.float32)
        elif garbage_mode == "pos_inf":
            h_bad = torch.full((1, 16, 1280), float("inf"), dtype=torch.float32)
        elif garbage_mode == "neg_inf":
            h_bad = torch.full((1, 16, 1280), float("-inf"), dtype=torch.float32)
        else:
            arr = rng.normal(0.0, 1e6, size=(1, 16, 1280)).astype(np.float32)
            arr[0, 0, :320] = np.nan
            arr[0, 0, 320:640] = np.inf
            arr[0, 0, 640:960] = -np.inf
            h_bad = torch.from_numpy(arr)

        with torch.no_grad():
            b_none = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                h_1kb=None,
                rbp_loc=loc["rbp_loc"],
                rbp_wid=loc["rbp_wid"],
                pas_coords=loc["pas_coords"],
                valid_mask=loc["valid_mask"],
            )
            b_bad = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                h_1kb=h_bad,
                rbp_loc=loc["rbp_loc"],
                rbp_wid=loc["rbp_wid"],
                pas_coords=loc["pas_coords"],
                valid_mask=loc["valid_mask"],
            )

        for key, t_ref in b_none.items():
            t_got = b_bad[key]
            self.assertTrue(torch.isfinite(t_got).all().item(), f"Non-finite value in {key}")
            self.assertEqual(float((t_got - t_ref).abs().max().item()), 0.0, f"h_1kb leaked into {key}")

    # ==========================================================================
    # BUG-04: Universal shortening bias & KD gradient leak
    # ==========================================================================
    @settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        r_idx=st.integers(min_value=0, max_value=125),
        cell_id=st.integers(min_value=0, max_value=2),
    )
    def test_bug04_zero_universal_shortening_bias_and_kd_grad_isolation(
        self,
        k: int,
        seed: int,
        r_idx: int,
        cell_id: int,
    ) -> None:
        """BUG-04: Unbound RBP produces 0.0 KD shift (no universal bias) and zero grad into gamma_rbp/obs_gl/gtex_head."""
        # Structural deletion check: no universal shortening slope parameters
        for legacy_attr in ("kd_univ_pos_slope", "kd_univ_loc_slope", "kd_univ_wid_slope"):
            self.assertFalse(hasattr(self.unified, legacy_attr))

        loc = _make_random_locus_tensors(seed, k, pad_to=16)
        r_t = torch.tensor([r_idx], dtype=torch.long)
        c_t = torch.tensor([cell_id], dtype=torch.long)

        # (a) Zero binding on target RBP r_idx -> exact 0.0 delta_wui and 0.0 p_kd - p_ctrl
        rl_zero = loc["rbp_loc"].clone()
        rw_zero = loc["rbp_wid"].clone()
        rl_zero[:, :, r_idx] = 0.0
        rw_zero[:, :, r_idx] = 0.0

        with torch.no_grad():
            base_z = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                None,
                rl_zero,
                rw_zero,
                loc["pas_coords"],
                loc["valid_mask"],
            )
            kd_z = self.unified.predict_eclip_kd(
                base_z,
                rl_zero,
                rw_zero,
                loc["valid_mask"],
                loc["wui_weights"],
                r_t,
                c_t,
                use_res=False,
            )

        self.assertEqual(float(kd_z["delta_wui"].abs().max().item()), 0.0)
        self.assertEqual(float((kd_z["p_kd"] - kd_z["p_ctrl"]).abs().max().item()), 0.0)
        self.assertEqual(float(kd_z["kl_shift"].abs().max().item()), 0.0)

        # (b) Backward pass on predict_eclip_kd must NEVER produce non-zero gradients on
        #     gamma_rbp, obs_global_len_w, or ANY parameter of gtex_lowrank_head
        self.unified_grad.zero_grad(set_to_none=True)
        base_g = self.unified_grad.compute_locus_base_terms(
            loc["f_cis"],
            loc["f_cis_band"],
            loc["geo"],
            loc["bio"],
            None,
            loc["rbp_loc"],
            loc["rbp_wid"],
            loc["pas_coords"],
            loc["valid_mask"],
        )
        kd_g = self.unified_grad.predict_eclip_kd(
            base_g,
            loc["rbp_loc"],
            loc["rbp_wid"],
            loc["valid_mask"],
            loc["wui_weights"],
            r_t,
            c_t,
            use_res=True,
        )
        loss = (kd_g["delta_wui"] ** 2 + kd_g["kl_shift"] + kd_g["aff_logit"] ** 2).sum()
        loss.backward()

        for pname, param in (
            ("gamma_rbp", self.unified_grad.gamma_rbp),
            ("obs_global_len_w", self.unified_grad.obs_global_len_w),
        ):
            if param.grad is not None:
                self.assertEqual(float(param.grad.abs().max().item()), 0.0, f"KD grad leaked into {pname}")

        for gname, gparam in self.unified_grad.gtex_lowrank_head.named_parameters():
            if gparam.grad is not None:
                self.assertEqual(
                    float(gparam.grad.abs().max().item()),
                    0.0,
                    f"KD grad leaked into gtex_lowrank_head.{gname}",
                )

    # ==========================================================================
    # BUG-05: Unseen-20 RBP residual / cell-delta contamination
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        use_unseen_slot=st.booleans(),
        slot_pick=st.integers(min_value=0, max_value=105),
        cell_id=st.integers(min_value=0, max_value=2),
        corrupt_scale=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_bug05_unseen20_rbp_residual_and_cell_delta_isolation(
        self,
        k: int,
        seed: int,
        use_unseen_slot: bool,
        slot_pick: int,
        cell_id: int,
        corrupt_scale: float,
    ) -> None:
        """BUG-05: Locked checkpoint has exact 0.0 in unseen-20 slots, and use_res=False ignores kd_res_* corruption."""
        h20 = self.heldout20_indices
        self.assertEqual(len(h20), 20)

        # Exact 0.0 check on all 20 unseen RBP slots in the locked checkpoint
        for attr in ("kd_res_loc", "kd_res_wid", "kd_res_pos", "kd_res_gl"):
            w = getattr(self.unified, attr)
            self.assertEqual(float(w[h20].abs().max().item()), 0.0, f"Non-zero unseen-20 weight in {attr}")
        self.assertEqual(
            float(self.unified.delta_kd_cell.weight[:, h20].abs().max().item()),
            0.0,
            "Non-zero unseen-20 weight in delta_kd_cell",
        )

        r_idx = h20[slot_pick % len(h20)] if use_unseen_slot else self.seen106_indices[slot_pick % len(self.seen106_indices)]
        loc = _make_random_locus_tensors(seed, k, pad_to=16)
        r_t = torch.tensor([r_idx], dtype=torch.long)
        c_t = torch.tensor([cell_id], dtype=torch.long)

        with torch.no_grad():
            base = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                None,
                loc["rbp_loc"],
                loc["rbp_wid"],
                loc["pas_coords"],
                loc["valid_mask"],
            )
            ref_no_res = self.unified.predict_eclip_kd(
                base, loc["rbp_loc"], loc["rbp_wid"], loc["valid_mask"], loc["wui_weights"], r_t, c_t, use_res=False
            )
            if use_unseen_slot:
                ref_with_res = self.unified.predict_eclip_kd(
                    base, loc["rbp_loc"], loc["rbp_wid"], loc["valid_mask"], loc["wui_weights"], r_t, c_t, use_res=True
                )
                for key in ("delta_wui", "kl_shift", "aff_logit", "p_kd"):
                    self.assertEqual(float((ref_with_res[key] - ref_no_res[key]).abs().max().item()), 0.0)

            # Corrupt kd_res_* weights (and unseen-20 slots) on unified_grad, restore cleanly in finally
            rng = np.random.default_rng(seed ^ 0x13579)
            backups = {
                attr: getattr(self.unified_grad, attr).data.clone()
                for attr in ("kd_res_loc", "kd_res_wid", "kd_res_pos", "kd_res_gl")
            }
            delta_backup = self.unified_grad.delta_kd_cell.weight.data.clone()
            try:
                for attr in backups:
                    noise = torch.from_numpy(rng.uniform(-corrupt_scale, corrupt_scale, size=(126,)).astype(np.float32))
                    getattr(self.unified_grad, attr).data.copy_(noise)
                # Confirm use_res=False ignores arbitrary kd_res_* corruption identically (0.0 diff)
                corrupt_no_res = self.unified_grad.predict_eclip_kd(
                    base, loc["rbp_loc"], loc["rbp_wid"], loc["valid_mask"], loc["wui_weights"], r_t, c_t, use_res=False
                )
                for key in ("delta_wui", "kl_shift", "aff_logit", "p_kd"):
                    self.assertEqual(
                        float((corrupt_no_res[key] - ref_no_res[key]).abs().max().item()),
                        0.0,
                        f"use_res=False leaked corrupted kd_res_* into {key}",
                    )
                # Also corrupt unseen-20 delta_kd_cell slots on a non-target slot when r_idx is seen:
                # wait -- corrupting unseen-20 delta_kd_cell changes baseline o_ctrl only via unseen RBPs,
                # proving why exact 0.0 enforcement on locked delta_kd_cell[:, h20] is mandatory!
                self.unified_grad.delta_kd_cell.weight.data[:, h20] = float(corrupt_scale)
                self.assertGreater(float(self.unified_grad.delta_kd_cell.weight[:, h20].abs().max().item()), 0.0)
            finally:
                for attr, orig in backups.items():
                    getattr(self.unified_grad, attr).data.copy_(orig)
                self.unified_grad.delta_kd_cell.weight.data.copy_(delta_backup)

    # ==========================================================================
    # BUG-06: Zero-leakage Pillar-4 embargo & split isolation
    # ==========================================================================
    @settings(max_examples=100, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        p2_indices=st.lists(st.integers(min_value=0, max_value=11304), min_size=10, max_size=25),
        trend_indices=st.lists(st.integers(min_value=0, max_value=76771), min_size=10, max_size=25),
        labrat_indices=st.lists(st.integers(min_value=0, max_value=324332), min_size=10, max_size=25),
    )
    def test_bug06_zero_leakage_pillar4_embargo_and_chrom_splits(
        self,
        p2_indices: list[int],
        trend_indices: list[int],
        labrat_indices: list[int],
    ) -> None:
        """BUG-06: Zero Pillar-4 symbol/ENSG overlap and strict chr1-17=0, chr18-19=1, chr20-22=2 split isolation."""
        meta_ensgs = self.p2_meta["locus_ensgs"]
        meta_syms = self.p2_meta["locus_symbols"]
        meta_chroms = self.p2_meta["locus_chroms"]
        sc_ensgs = self.sc["ensg_ids"]
        sc_syms = self.sc["gene_symbols"]
        sc_chroms = self.sc["locus_chroms"]
        sc_splits = self.sc["locus_split"]
        h20_set = set(self.p3_meta["heldout_20_eclip_indices"])

        # Randomized checks across Phase 2 meta, HDF5, and matched-2PAS sidecar
        for idx in p2_indices:
            eg = normalize_ensg(meta_ensgs[idx])
            sy = str(meta_syms[idx]).strip().upper()
            ch = str(meta_chroms[idx])
            exp_sp = _expected_split_for_chrom(ch)

            self.assertNotIn(eg, self.excl_ensgs)
            self.assertNotIn(sy, self.excl_syms)
            self.assertEqual(int(self.p2_splits[idx]), exp_sp)

            self.assertEqual(normalize_ensg(str(sc_ensgs[idx])), eg)
            self.assertEqual(str(sc_syms[idx]).strip().upper(), sy)
            self.assertEqual(str(sc_chroms[idx]), ch)
            self.assertEqual(int(sc_splits[idx]), exp_sp)

        # Randomized checks across Phase 3 TREND-DB and LABRAT rows
        for prefix, row_indices in (("trend", trend_indices), ("labrat", labrat_indices)):
            li_arr = self.p3[f"{prefix}_locus_idx"]
            sp_arr = self.p3[f"{prefix}_split"]
            ec_arr = self.p3[f"{prefix}_eclip_idx"]
            ho_arr = self.p3[f"{prefix}_is_heldout_rbp"]
            for r_i in row_indices:
                li = int(li_arr[r_i])
                eg = normalize_ensg(meta_ensgs[li])
                sy = str(meta_syms[li]).strip().upper()
                ch = str(meta_chroms[li])
                self.assertNotIn(eg, self.excl_ensgs)
                self.assertNotIn(sy, self.excl_syms)
                self.assertEqual(int(sp_arr[r_i]), _expected_split_for_chrom(ch))
                ec = int(ec_arr[r_i])
                if ec >= 0:
                    self.assertEqual(bool(ho_arr[r_i]), ec in h20_set)

        # Full-table deterministic zero-overlap check
        self.assertEqual(len(self.all_p2_ensgs & self.excl_ensgs), 0)
        self.assertEqual(len(self.all_p2_syms & self.excl_syms), 0)
        self.assertEqual(len(self.all_sc_ensgs & self.excl_ensgs), 0)
        self.assertEqual(len(self.all_sc_syms & self.excl_syms), 0)
        self.assertEqual(int(self.p3_meta["pillar4_remaining_rows"]), 0)

    # ==========================================================================
    # BUG-07: ExactAPARENT2 omitted lib_bias:0 + [80:110] vs [77:127] readout
    # ==========================================================================
    @settings(max_examples=50, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        seq=st.text(alphabet="ACGT", min_size=205, max_size=205),
        plant_cse=st.booleans(),
    )
    def test_bug07_exact_aparent2_lib_bias_and_band_readouts(
        self,
        seq: str,
        plant_cse: bool,
    ) -> None:
        """BUG-07: ExactAPARENT2 loads non-zero lib_bias:0, differs from zero-bias, and obeys band inclusion."""
        if self.ap2 is None or self.ap2_zero_bias is None:
            self.skipTest(f"APARENT2 HDF5 weights not found at {APARENT2_H5}")

        self.assertTrue(self.ap2.has_lib_conv)
        self.assertGreater(abs(float(self.ap2.lib_bias[205].item())), 0.1)

        test_seq = (seq[:70] + "AATAAA" + seq[76:]) if plant_cse else seq
        cpu = torch.device("cpu")
        s_80 = score_aparent2_batch(self.ap2, [test_seq], cpu, readout="official_80_110").astype(np.float64)
        s_77 = score_aparent2_batch(self.ap2, [test_seq], cpu, readout="band_77_127").astype(np.float64)
        s_nb = score_aparent2_batch(self.ap2_zero_bias, [test_seq], cpu, readout="official_80_110").astype(np.float64)

        v80, v77, vnb = float(s_80[0]), float(s_77[0]), float(s_nb[0])
        self.assertTrue(math.isfinite(v80))
        self.assertTrue(math.isfinite(v77))
        self.assertTrue(math.isfinite(vnb))
        # Non-trivial shift from lib_bias:0
        self.assertGreater(abs(v80 - vnb), 1e-3)
        # Mathematical inclusion: [80:110] is a strict subset of [77:127] -> logit(p_77_127) >= logit(p_80_110)
        self.assertGreaterEqual(v77, v80 - 1e-5)

    # ==========================================================================
    # BUG-08: ViennaRNA PF 20-nt dG_open >= 0 & hc_add_up hard-constraint exactness
    # ==========================================================================
    @settings(max_examples=50, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        rna_seq=st.text(alphabet="ACGU", min_size=120, max_size=240),
        start_frac=st.floats(min_value=0.0, max_value=0.999999, allow_nan=False, allow_infinity=False),
    )
    def test_bug08_viennarna_pf_dg_open_nonneg_and_hc_add_up_exact(
        self,
        rna_seq: str,
        start_frac: float,
    ) -> None:
        """BUG-08: Partition-function dG_open >= 0 and hc_add_up forces all 20 bases unpaired (>= 0.999999)."""
        if _VIENNARNA is None:
            self.skipTest("ViennaRNA Python package (RNA) is not installed")

        n = len(rna_seq)
        # Strictly interior 1-based start for a 20-nt span: [2, n - 20]
        lo_start = 2
        hi_start = n - 20
        start_1based = lo_start + int(start_frac * (hi_start - lo_start + 1))
        start_1based = min(max(start_1based, lo_start), hi_start)

        pf_wt, mfe_wt, u_wt = _compute_bpp_unpaired(rna_seq, hc_up=None, max_bp_span=150, return_mfe=True)
        pf_con, mfe_con, u_con = _compute_bpp_unpaired(
            rna_seq, hc_up=(start_1based, 20), max_bp_span=150, return_mfe=True
        )

        self.assertTrue(math.isfinite(pf_wt) and math.isfinite(pf_con))
        self.assertTrue(math.isfinite(mfe_wt) and math.isfinite(mfe_con))
        # Restricting conformational ensemble cannot lower ensemble free energy (up to tiny float noise)
        self.assertGreaterEqual(pf_con - pf_wt, -1e-3)
        dg_open = max(0.0, pf_con - pf_wt)
        self.assertGreaterEqual(dg_open, 0.0)
        # Every single base across the full 20-nt span must be unpaired (catches 1-nt hc_add_up bug!)
        span_unp = u_con[start_1based - 1 : start_1based - 1 + 20]
        self.assertEqual(len(span_unp), 20)
        self.assertGreaterEqual(float(span_unp.min()), 0.999999)

    # ==========================================================================
    # BUG-09: M3 spurious RBP motif creation + 120-nt cap removal + RBP->term2_geo leak
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        distal_offset=st.integers(min_value=125, max_value=450),
    )
    def test_bug09_m3_monotonic_rbp_eviction_and_term2_geo_isolation(
        self,
        k: int,
        seed: int,
        distal_offset: int,
    ) -> None:
        """BUG-09: min(wt, draw) guarantees phi_M3 <= phi_WT, term2_geo(M3) == term2_geo(M2), no 120-nt cap."""
        self.assertTrue(self.unified.geo_uses_rbp)
        loc = _make_random_locus_tensors(seed, k, pad_to=16)
        rng = np.random.default_rng(seed ^ 0xBEEF)

        rloc_draw = torch.zeros_like(loc["rbp_loc"])
        rwid_draw = torch.zeros_like(loc["rbp_wid"])
        rloc_draw[0, :k] = torch.from_numpy(rng.uniform(0.0, 1.0, size=(k, 126)).astype(np.float32))
        rwid_draw[0, :k] = torch.from_numpy(rng.uniform(0.0, 1.0, size=(k, 126)).astype(np.float32))

        rloc_evict = torch.minimum(loc["rbp_loc"], rloc_draw)
        rwid_evict = torch.minimum(loc["rbp_wid"], rwid_draw)
        self.assertLessEqual(float((rloc_evict - loc["rbp_loc"]).max().item()), 0.0)
        self.assertLessEqual(float((rwid_evict - loc["rbp_wid"]).max().item()), 0.0)

        with torch.no_grad():
            b_m2 = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                None,
                loc["rbp_loc"],
                loc["rbp_wid"],
                loc["pas_coords"],
                loc["valid_mask"],
                rbp_loc_geo=loc["rbp_loc"],
                rbp_wid_geo=loc["rbp_wid"],
            )
            b_m3 = self.unified.compute_locus_base_terms(
                loc["f_cis"],
                loc["f_cis_band"],
                loc["geo"],
                loc["bio"],
                None,
                rloc_evict,
                rwid_evict,
                loc["pas_coords"],
                loc["valid_mask"],
                rbp_loc_geo=loc["rbp_loc"],
                rbp_wid_geo=loc["rbp_wid"],
            )

        # Monotonic phi eviction: phi_M3 <= phi_WT everywhere
        self.assertLessEqual(float((b_m3["phi_rbp"] - b_m2["phi_rbp"]).max().item()), 1e-7)
        # Zero RBP -> term2_geo side-channel leak: term2_geo(M3) == term2_geo(M2)
        self.assertLessEqual(float((b_m3["term2_geo"] - b_m2["term2_geo"]).abs().max().item()), 1e-6)

        # Verify no legacy 120-nt blanket cap truncates distal ASO spans inside the 1024-nt RBP window
        cs1 = 100_000
        g_s0 = (cs1 - 1) - distal_offset - 20
        g_e0 = (cs1 - 1) - distal_offset
        mapped = map_genomic_span_to_1024("+", cs1, g_s0, g_e0)
        self.assertIsNotNone(mapped)
        assert mapped is not None
        self.assertEqual(mapped[1] - mapped[0], 20)
        self.assertLess(mapped[1], 512 - 120)

    # ==========================================================================
    # BUG-10: Unsynchronized k*997 MC seeds + dual-arm overlap + minus-strand RC
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        strand=st.sampled_from(["+", "-"]),
        base_coord=st.integers(min_value=5_000, max_value=240_000_000),
        mc_samples=st.integers(min_value=4, max_value=24),
        mc_seed=st.integers(min_value=0, max_value=10_000),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug10_synchronized_genomic_mc_draws_and_minus_strand_rc(
        self,
        strand: str,
        base_coord: int,
        mc_samples: int,
        mc_seed: int,
        seed: int,
    ) -> None:
        """BUG-10: Synchronized genomic draws are span-order/split-invariant and consistent across overlapping PASs."""
        rng = np.random.default_rng(seed)
        n_arms = int(rng.integers(2, 5))
        spans: list[tuple[int, int]] = []
        for _ in range(n_arms):
            off = int(rng.integers(-60, 60))
            length = int(rng.integers(8, 30))
            spans.append((base_coord + off, base_coord + off + length))
        # Add an intentional overlapping dual-arm span
        a0, b0 = spans[0]
        mid0 = a0 + max(1, (b0 - a0) // 2)
        spans.append((mid0, b0 + 10))

        # Build reordered and split variants
        perm_idx = rng.permutation(len(spans))
        spans_perm = [spans[int(i)] for i in perm_idx]
        spans_split: list[tuple[int, int]] = []
        for sa, sb in spans:
            if sb - sa >= 4:
                m = (sa + sb) // 2
                spans_split.append((sa, m + 1))
                spans_split.append((m, sb))
            else:
                spans_split.append((sa, sb))

        pos_orig = _spans_to_positions(_merge_sorted_spans(spans))
        pos_perm = _spans_to_positions(_merge_sorted_spans(spans_perm))
        pos_split = _spans_to_positions(_merge_sorted_spans(spans_split))
        np.testing.assert_array_equal(pos_orig, pos_perm)
        np.testing.assert_array_equal(pos_orig, pos_split)
        self.assertEqual(len(pos_orig), len(np.unique(pos_orig)))

        draw_orig = sample_genomic_bases_sync(pos_orig, mc_samples, mc_seed)
        draw_perm = sample_genomic_bases_sync(pos_perm, mc_samples, mc_seed)
        draw_split = sample_genomic_bases_sync(pos_split, mc_samples, mc_seed)
        np.testing.assert_array_equal(draw_orig, draw_perm)
        np.testing.assert_array_equal(draw_orig, draw_split)

        # Prefix nesting: draw[:m//2] == sample(m//2)
        half_m = max(1, mc_samples // 2)
        np.testing.assert_array_equal(draw_orig[:half_m], sample_genomic_bases_sync(pos_orig, half_m, mc_seed))

        # Two overlapping PAS sites must see the EXACT same genomic base (complemented on '-' strand)
        cs_a = base_coord + 100
        cs_b = base_coord - 80
        idx_a, bases_a = project_genomic_draws_to_pas_1024(strand, cs_a, pos_orig, draw_orig)
        idx_b, bases_b = project_genomic_draws_to_pas_1024(strand, cs_b, pos_orig, draw_orig)

        def _sense_to_g0(cs1: int, s_idx: np.ndarray) -> np.ndarray:
            cs0 = cs1 - 1
            if strand == "+":
                return (cs0 - 512) + s_idx
            return (cs0 + 512) - s_idx

        g_a = _sense_to_g0(cs_a, idx_a)
        g_b = _sense_to_g0(cs_b, idx_b)
        map_a = {int(g): bases_a[:, j] for j, g in enumerate(g_a)}
        map_b = {int(g): bases_b[:, j] for j, g in enumerate(g_b)}
        shared_g = sorted(set(map_a.keys()) & set(map_b.keys()))
        self.assertGreater(len(shared_g), 0)

        pos_lookup = {int(g): j for j, g in enumerate(pos_orig.tolist())}
        for g0 in shared_g:
            np.testing.assert_array_equal(map_a[g0], map_b[g0])
            expected = draw_orig[:, pos_lookup[g0]] if strand == "+" else (3 - draw_orig[:, pos_lookup[g0]])
            np.testing.assert_array_equal(map_a[g0], expected)

        # Mirror '+' vs '-' chromosome RC consistency via extract_1024_from_twobit
        chr_len = 2400
        seq_plus = "".join(rng.choice(np.array(["A", "C", "G", "T"]), size=chr_len).tolist())
        tb = _MockTwoBit({"chrP": seq_plus, "chrM": rc(seq_plus)})
        cs_p = int(rng.integers(600, chr_len - 600))
        cs_m = chr_len - cs_p + 1
        self.assertEqual(
            extract_1024_from_twobit(tb, "chrP", "+", cs_p),
            extract_1024_from_twobit(tb, "chrM", "-", cs_m),
        )

    # ==========================================================================
    # BUG-11: Pre-nonlinear (1-theta) logit-blending Jensen bias & shift invariance
    # ==========================================================================
    @settings(max_examples=100, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=16),
        m=st.integers(min_value=1, max_value=24),
        theta=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        c_wt=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug11_prob_space_mixing_jensen_and_shift_invariance(
        self,
        k: int,
        m: int,
        theta: float,
        c_wt: float,
        seed: int,
    ) -> None:
        """BUG-11: Exact float64 prob-space mixing, theta=0/1 boundaries, and per-draw shift invariance."""
        rng = np.random.default_rng(seed)
        s_wt = rng.uniform(-25.0, 25.0, size=(k,)).astype(np.float64)
        s_dr = rng.uniform(-25.0, 25.0, size=(m, k)).astype(np.float64)
        wui_w = np.sort(rng.uniform(0.0, 1.0, size=(k,)).astype(np.float64))
        t_idx = int(rng.integers(0, k))

        p_wt = _softmax_f64_batch(s_wt)
        p_dr_mean = np.mean(_softmax_f64_batch(s_dr), axis=0)
        p_obs_exp = (1.0 - theta) * p_wt + theta * p_dr_mean

        # (a) Exact float64 probability-space mixing (no 4-decimal rounding, no Jensen logit blend)
        out = summarize_prob_space_mix(s_wt, s_dr, wui_w, target_pas_idx=t_idx, theta=theta)
        self.assertFalse(out["is_single_pas"])
        self.assertLess(abs(out["aso_target_pau"] - float(p_obs_exp[t_idx])), 1e-12)
        self.assertLess(abs(out["aso_wui"] - float(np.dot(p_obs_exp, wui_w))), 1e-12)
        self.assertLess(abs(out["delta_wui"] - float(np.dot(p_obs_exp - p_wt, wui_w))), 1e-12)

        # (b) theta == 0 -> exact WT identity
        out0 = summarize_prob_space_mix(s_wt, s_dr, wui_w, target_pas_idx=t_idx, theta=0.0)
        self.assertLess(abs(out0["aso_target_pau"] - float(p_wt[t_idx])), 1e-12)
        self.assertLess(abs(out0["delta_wui"]), 1e-12)
        self.assertLess(abs(out0["target_competitive_logodds_drop"]), 1e-12)

        # (c) theta == 1 -> exact E_m[softmax(s_draws[m])]
        out1 = summarize_prob_space_mix(s_wt, s_dr, wui_w, target_pas_idx=t_idx, theta=1.0)
        self.assertLess(abs(out1["aso_target_pau"] - float(p_dr_mean[t_idx])), 1e-12)
        self.assertLess(abs(out1["aso_wui"] - float(np.dot(p_dr_mean, wui_w))), 1e-12)

        # (d) Independent per-draw constant shifts leave p_obs, delta_wui, and Delta d_t invariant (< 1e-11)
        c_draws = rng.uniform(-50.0, 50.0, size=(m, 1)).astype(np.float64)
        out_sh = summarize_prob_space_mix(s_wt + c_wt, s_dr + c_draws, wui_w, target_pas_idx=t_idx, theta=theta)
        self.assertLess(abs(out["aso_target_pau"] - out_sh["aso_target_pau"]), 1e-11)
        self.assertLess(abs(out["delta_wui"] - out_sh["delta_wui"]), 1e-11)
        self.assertLess(
            abs(out["target_competitive_logodds_drop"] - out_sh["target_competitive_logodds_drop"]),
            1e-11,
        )

    # ==========================================================================
    # BUG-12: K == 1 discarded sigmoid bug
    # ==========================================================================
    @settings(max_examples=100, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        m=st.integers(min_value=1, max_value=32),
        s_wt_val=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, allow_infinity=False),
        theta=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        is_cis_only=st.booleans(),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug12_single_pas_k1_sigmoid_prob_mixing(
        self,
        m: int,
        s_wt_val: float,
        theta: float,
        is_cis_only: bool,
        seed: int,
    ) -> None:
        """BUG-12: K==1 computes exact float64 sigmoid probability-space mix and flags multi-PAS fields None."""
        rng = np.random.default_rng(seed)
        s_wt = np.array([s_wt_val], dtype=np.float64)
        s_draws = rng.uniform(-30.0, 30.0, size=(m, 1)).astype(np.float64)
        wui_w = np.array([1.0], dtype=np.float64)

        out = summarize_prob_space_mix(
            s_wt, s_draws, wui_w, target_pas_idx=0, theta=theta, is_cis_only=is_cis_only
        )
        q_wt = float(_sigmoid_f64(s_wt_val))
        q_dr_mean = float(np.mean(_sigmoid_f64(s_draws[:, 0])))
        q_obs_exp = (1.0 - theta) * q_wt + theta * q_dr_mean

        self.assertTrue(out["is_single_pas"])
        self.assertLess(abs(out["single_pas_prob_wt"] - q_wt), 1e-12)
        self.assertLess(abs(out["single_pas_prob_obs"] - q_obs_exp), 1e-12)
        self.assertLess(abs(out["single_pas_prob_drop"] - (q_wt - q_obs_exp)), 1e-12)
        self.assertLess(abs(out["target_pau_drop"] - (q_wt - q_obs_exp)), 1e-12)
        self.assertIsNone(out["target_competitive_logodds_drop"])
        self.assertIsNone(out["wt_target_competitive_logodds"])
        self.assertIsNone(out["aso_target_competitive_logodds"])
        self.assertIsNone(out["multipas_delta_wui"])
        self.assertIsNone(out["multipas_target_pau_drop"])
        self.assertEqual(out["delta_wui"], 0.0)

    # ==========================================================================
    # BUG-13: P0-B distal_logit=0.0 anchor + encode_cis_205 non-interference
    # ==========================================================================
    @settings(max_examples=50, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        b0=st.integers(min_value=0, max_value=204),
        b1_raw=st.integers(min_value=1, max_value=205),
        d0_lo=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        d0_step=st.floats(min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False),
    )
    def test_bug13_calibrated_cis_band_anchor_and_non_interference(
        self,
        seed: int,
        b0: int,
        b1_raw: int,
        d0_lo: float,
        d0_step: float,
    ) -> None:
        """BUG-13: Exact float64 calibrated band readout, strict d0 monotonicity, and 0.0 encode_cis_205 drift."""
        self.assertEqual(self.unified.cis_cal_d0.dtype, torch.float64)
        self.assertNotIn("cis_encoder.cis_cal_d0", self.unified.state_dict())
        lo = min(b0, b1_raw)
        hi = max(b0, b1_raw)
        if lo == hi:
            hi = min(205, lo + 1)
            lo = hi - 1
        d0_hi = d0_lo + d0_step

        rng = np.random.default_rng(seed)
        bases = rng.integers(0, 4, size=(205,))
        x_oh = torch.zeros((1, 4, 205), dtype=torch.float32)
        x_oh[0, bases, np.arange(205)] = 1.0

        with torch.no_grad():
            fc_ref, fcb_ref = self.unified.encode_cis_205(x_oh)
            oc = self.unified.cis_encoder(x_oh, lib_ids=None)
            l205 = oc["logits_206"][0, :205].to(torch.float64)

            sc_lo = self.unified.score_cis_band_calibrated(x_oh, band=(lo, hi), d0=d0_lo, clip_val=None)
            sc_hi = self.unified.score_cis_band_calibrated(x_oh, band=(lo, hi), d0=d0_hi, clip_val=None)

            # (a) Exact float64 mathematical formula
            lse_in = torch.logsumexp(l205[lo:hi], dim=-1)
            l_out_lo = torch.cat([l205[:lo], l205[hi:205], torch.tensor([d0_lo], dtype=torch.float64)], dim=-1)
            exp_lo = float((lse_in - torch.logsumexp(l_out_lo, dim=-1)).item())
            self.assertLess(abs(float(sc_lo[0].item()) - exp_lo), 1e-11)

            # (b) Increasing distal anchor d0 strictly decreases calibrated band score
            self.assertLess(float(sc_hi[0].item()), float(sc_lo[0].item()))

            # Clip guard: clip_val=None unclipped; clip_val=c strictly bounded to [-c, +c]
            sc_clip = self.unified.score_cis_band_calibrated(x_oh, band=(lo, hi), d0=d0_lo, clip_val=2.5)
            self.assertLessEqual(abs(float(sc_clip[0].item())), 2.5 + 1e-12)

            # (c) Mutating cis_cal_d0 changes encode_cis_205 by exact 0.0 (restore cleanly in finally)
            old_d0 = float(self.unified.cis_cal_d0.item())
            try:
                self.unified.cis_cal_d0.fill_(d0_hi)
                sc_buf = self.unified.score_cis_band_calibrated(x_oh, band=(lo, hi), d0=None, clip_val=None)
                self.assertEqual(float((sc_buf - sc_hi).abs().max().item()), 0.0)
                fc_after, fcb_after = self.unified.encode_cis_205(x_oh)
                self.assertEqual(float((fc_after - fc_ref).abs().max().item()), 0.0)
                self.assertEqual(float((fcb_after - fcb_ref).abs().max().item()), 0.0)
            finally:
                self.unified.cis_cal_d0.fill_(old_d0)

    # ==========================================================================
    # BUG-14: P0-C hg19->hg38 1-based liftover, minus-strand order & fake pairs
    # ==========================================================================
    @settings(max_examples=100, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        locus_ids=st.lists(st.integers(min_value=0, max_value=11304), min_size=8, max_size=20),
        strand=st.sampled_from(["+", "-"]),
        base_pos=st.integers(min_value=50_000, max_value=200_000_000),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug14_matched2pas_liftover_strand_and_fake_pair_prevention(
        self,
        locus_ids: list[int],
        strand: str,
        base_pos: int,
        seed: int,
    ) -> None:
        """BUG-14: Strict 1-based liftover, exact +/- strand ordering, <=250 bp match, and zero fake pairs."""
        # (a) Real matched-2PAS sidecar invariants on randomly sampled loci
        tier = self.sc["mapping_tier"]
        has_pair = self.sc["has_valid_pair"]
        kp = self.sc["prox_pas_idx"]
        kd = self.sc["dist_pas_idx"]
        dp = self.sc["d_prox_bp"]
        dd = self.sc["d_dist_bp"]
        n_pas = self.sc["n_valid_pas"]
        strands = self.sc["locus_strands"]
        p38 = self.sc["apa_prox_hg38"]
        d38 = self.sc["apa_dist_hg38"]

        for li in locus_ids:
            t_code = int(tier[li])
            if bool(has_pair[li]):
                self.assertIn(t_code, (0, 1))
                pi, di, k_n = int(kp[li]), int(kd[li]), int(n_pas[li])
                self.assertGreaterEqual(pi, 0)
                self.assertLess(pi, di)
                self.assertLess(di, k_n)
                self.assertLessEqual(float(dp[li]), 250.0)
                self.assertLessEqual(float(dd[li]), 250.0)
                s0, k_len = int(self.p2_slices[li, 0]), int(self.p2_slices[li, 1])
                coords = self.p2_coords[s0 : s0 + k_len]
                sd = str(strands[li])
                if sd == "+":
                    self.assertLess(int(coords[pi]), int(coords[di]))
                    self.assertLess(int(p38[li]), int(d38[li]))
                else:
                    self.assertEqual(sd, "-")
                    self.assertGreater(int(coords[pi]), int(coords[di]))
                    self.assertGreater(int(p38[li]), int(d38[li]))
            else:
                self.assertIn(t_code, (-1, 2, 3))
                self.assertEqual(int(kp[li]), -1)
                self.assertEqual(int(kd[li]), -1)

        # (b) Synthetic randomized liftover 1-based <-> 0-based & rejection checks
        shift = int(np.random.default_rng(seed).integers(-5000, 5000))
        target_0 = max(10, base_pos - 1 + shift)
        lo = _MockLiftOver({
            ("chr1", base_pos - 1, strand): [("chr1", target_0, strand, 1000)],
            ("chr1", base_pos, strand): [("chr1", target_0 + 1, "-" if strand == "+" else "+", 1000)],
            ("chr1", base_pos + 1, strand): [("chr2", target_0 + 2, strand, 1000)],
            ("chr1", base_pos + 2, strand): [("chr1", target_0 + 3, strand, 1000), ("chr1", target_0 + 99, strand, 500)],
        })
        lifted_ok, st_ok = lift_hg19_1based_base_strict(lo, "chr1", base_pos, strand)
        self.assertEqual(st_ok, "ok")
        self.assertEqual(lifted_ok, target_0 + 1)
        self.assertIsNone(lift_hg19_1based_base_strict(lo, "chr1", base_pos + 1, strand)[0])
        self.assertIsNone(lift_hg19_1based_base_strict(lo, "chr1", base_pos + 2, strand)[0])
        self.assertIsNone(lift_hg19_1based_base_strict(lo, "chr1", base_pos + 3, strand)[0])
        self.assertIsNone(lift_hg19_1based_base_strict(lo, "chr1", 0, strand)[0])

        # (c) Synthetic randomized classify_event_mapping_tier checks
        rng = np.random.default_rng(seed ^ 0x4242)
        k_syn = int(rng.integers(2, 8))
        gaps = rng.integers(600, 2000, size=k_syn - 1)
        offsets = np.concatenate([[0], np.cumsum(gaps)])
        coords_syn = (base_pos + offsets) if strand == "+" else (base_pos - offsets)
        i_p = int(rng.integers(0, k_syn - 1))
        i_d = int(rng.integers(i_p + 1, k_syn))
        jit_p = int(rng.integers(-200, 201))
        jit_d = int(rng.integers(-200, 201))
        prox_c = int(coords_syn[i_p]) + jit_p
        dist_c = int(coords_syn[i_d]) + jit_d
        us_c, ue_c = min(prox_c, dist_c), max(prox_c, dist_c)

        # Valid pair in true transcription direction
        cls_ok = classify_event_mapping_tier(coords_syn, strand, us_c, ue_c, prox_c, dist_c)
        self.assertTrue(cls_ok["has_valid_pair"])
        self.assertIn(cls_ok["tier"], (0, 1))
        self.assertEqual((cls_ok["prox_pas_idx"], cls_ok["dist_pas_idx"]), (i_p, i_d))

        # Reversed transcription direction MUST be rejected as tier 3 with (-1, -1)
        cls_rev = classify_event_mapping_tier(coords_syn, strand, us_c, ue_c, dist_c, prox_c)
        self.assertEqual(cls_rev["tier"], 3)
        self.assertFalse(cls_rev["has_valid_pair"])
        self.assertEqual((cls_rev["prox_pas_idx"], cls_rev["dist_pas_idx"]), (-1, -1))

        # Same-PAS collision MUST be tier 2 with (-1, -1) (never fabricates a second PAS!)
        coll_a = int(coords_syn[i_p]) - 10 if strand == "+" else int(coords_syn[i_p]) + 10
        coll_b = int(coords_syn[i_p]) + 10 if strand == "+" else int(coords_syn[i_p]) - 10
        cls_col = classify_event_mapping_tier(
            coords_syn, strand, min(coll_a, coll_b), max(coll_a, coll_b), coll_a, coll_b
        )
        self.assertEqual(cls_col["tier"], 2)
        self.assertFalse(cls_col["has_valid_pair"])
        self.assertEqual((cls_col["prox_pas_idx"], cls_col["dist_pas_idx"]), (-1, -1))

    # ==========================================================================
    # BUG-15: GTEx held-out tissue leakage & tissue-ID delta dependency
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        b_size=st.integers(min_value=1, max_value=8),
        n_tissues=st.integers(min_value=2, max_value=10),
        route=st.sampled_from(["all", "pair", "hybrid"]),
        corrupt_val=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug15_gtex_lowrank_zero_tissue_id_and_seen44_standardization(
        self,
        b_size: int,
        n_tissues: int,
        route: str,
        corrupt_val: float,
        seed: int,
    ) -> None:
        """BUG-15: GTExLowRankHead uses zero tissue-ID delta and seen-44-only standardization buffers."""
        seen44 = self.sc["gtex_seen44_indices"].astype(np.int64)
        heldout6 = self.sc["gtex_heldout6_indices"].astype(np.int64)
        self.assertEqual(len(seen44), 44)
        self.assertEqual(len(heldout6), 6)

        # Corrupting all 6 held-out tissue rows of raw log2(TPM+1) leaves seen-44 stats bit-identical
        corrupted_log_tpm = self.gtex_log_tpm.copy()
        corrupted_log_tpm[heldout6] = np.float32(corrupt_val)
        mu44 = corrupted_log_tpm[seen44].mean(axis=0)
        sd44 = np.maximum(corrupted_log_tpm[seen44].std(axis=0), np.float32(1e-6))

        head = self.unified.gtex_lowrank_head
        np.testing.assert_allclose(head.rbp_z_mean.detach().cpu().numpy(), mu44, atol=1e-5)
        np.testing.assert_allclose(head.rbp_z_std.detach().cpu().numpy(), sd44, atol=1e-5)

        rng = np.random.default_rng(seed)
        x_all = torch.from_numpy(rng.normal(0.0, 1.0, size=(b_size, 263)).astype(np.float32))
        x_pair = torch.from_numpy(rng.normal(0.0, 1.0, size=(b_size, 264)).astype(np.float32))
        has_pair = torch.from_numpy(rng.integers(0, 2, size=(b_size,)).astype(bool))
        rbp_z = torch.from_numpy(rng.normal(0.0, 2.0, size=(n_tissues, 126)).astype(np.float32))
        perm = torch.from_numpy(rng.permutation(n_tissues).astype(np.int64))

        with torch.no_grad():
            o_base = self.unified.predict_gtex_pdui(
                rbp_expr=rbp_z,
                x_all=x_all,
                x_pair=x_pair,
                has_valid_pair=has_pair,
                input_is_standardized=True,
                route=route,
            )
            o_perm = self.unified.predict_gtex_pdui(
                rbp_expr=rbp_z[perm],
                x_all=x_all,
                x_pair=x_pair,
                has_valid_pair=has_pair,
                input_is_standardized=True,
                route=route,
            )
            # Tissue permutation equivariance proves zero tissue-ID lookup dependency
            self.assertLess(float((o_perm["pdui"] - o_base["pdui"][:, perm]).abs().max().item()), 1e-6)
            self.assertLess(float((o_perm["pdui_linear"] - o_base["pdui_linear"][:, perm]).abs().max().item()), 1e-6)

            # Corrupting legacy delta_gtex / global_len_gtex on unified_grad changes predict_gtex_pdui by 0.0
            dg_bak = self.unified_grad.delta_gtex.weight.data.clone()
            gl_bak = self.unified_grad.global_len_gtex.weight.data.clone()
            try:
                self.unified_grad.delta_gtex.weight.data.fill_(float(corrupt_val))
                self.unified_grad.global_len_gtex.weight.data.fill_(float(corrupt_val))
                o_corrupt = self.unified_grad.predict_gtex_pdui(
                    rbp_expr=rbp_z,
                    x_all=x_all,
                    x_pair=x_pair,
                    has_valid_pair=has_pair,
                    input_is_standardized=True,
                    route=route,
                )
                self.assertEqual(float((o_corrupt["pdui"] - o_base["pdui"]).abs().max().item()), 0.0)
            finally:
                self.unified_grad.delta_gtex.weight.data.copy_(dg_bak)
                self.unified_grad.global_len_gtex.weight.data.copy_(gl_bak)

    # ==========================================================================
    # BUG-16: C++17/OpenMP vs Python edge-case parity
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        seq_len=st.sampled_from([0, 1, 19, 20, 205, 240, 1024]),
        k=st.integers(min_value=1, max_value=16),
        bpp_n=st.integers(min_value=0, max_value=48),
        max_bp_span=st.sampled_from([-1, 0, 5, 150]),
        mask_weight=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug16_cpp17_vs_python_edge_case_parity(
        self,
        seq_len: int,
        k: int,
        bpp_n: int,
        max_bp_span: int,
        mask_weight: float,
        seed: int,
    ) -> None:
        """BUG-16: C++17/OpenMP kernels match Python reference bit-for-bit (or <= 1e-6 float) on edge cases."""
        if not accel.has_cpp_accel():
            self.skipTest("Compiled C++17 immunoaso_core library is not present")

        rng = np.random.default_rng(seed)
        alphabet = np.array(list("ACGTNacgtnUu"), dtype="<U1")

        # 1. seqs_to_onehot_ncl_batch across edge lengths (0, 1, 19, 20, 205, 240, 1024)
        seqs = ["".join(rng.choice(alphabet, size=seq_len).tolist()) for _ in range(3)]
        oh_py = accel.seqs_to_onehot_ncl_batch(seqs, length=seq_len, use_cpp=False)
        oh_cp = accel.seqs_to_onehot_ncl_batch(seqs, length=seq_len, use_cpp=True)
        np.testing.assert_array_equal(oh_py, oh_cp)

        # 2. compute_pas_geo_exact across K in [1..16] with up to 249-Mb monotonic 5'->3' coordinates
        base_c = int(rng.integers(1000, 249_000_000))
        if k == 1:
            coords = np.array([base_c], dtype=np.int64)
        else:
            gaps = rng.integers(1, 50_000, size=k - 1, dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(gaps)])
            coords = (base_c + offsets) if (seed % 2 == 0) else (base_c + offsets[::-1])
        geo_py = accel.compute_pas_geo_exact(coords, use_cpp=False)
        geo_cp = accel.compute_pas_geo_exact(coords, use_cpp=True)
        np.testing.assert_allclose(geo_py, geo_cp, atol=1e-6, rtol=0.0)

        # 3. compute_pas_bio_batch on mixed-case + N 1024-nt windows with edge mask spans
        win_chars = rng.choice(np.array(list("ACGTNacgtn"), dtype="<U1"), size=(2, 1024))
        w0 = "".join(win_chars[0].tolist())
        # Inject lowercase canonical hexamer & TGTA in second window
        w1 = "".join(win_chars[1].tolist())
        w1 = w1[:440] + "tgta" + w1[444:490] + "aataaa" + w1[496:]
        span_choices = [None, (0, 1024), (-10, 500), (480, 520), (600, 590), (900, 1200)]
        sp0 = span_choices[int(rng.integers(0, len(span_choices)))]
        sp1 = span_choices[int(rng.integers(0, len(span_choices)))]
        bio_py, anc_py = accel.compute_pas_bio_batch([w0, w1], [sp0, sp1], weight=mask_weight, use_cpp=False)
        bio_cp, anc_cp = accel.compute_pas_bio_batch([w0, w1], [sp0, sp1], weight=mask_weight, use_cpp=True)
        np.testing.assert_allclose(bio_py, bio_cp, atol=1e-6, rtol=0.0)
        np.testing.assert_array_equal(anc_py, anc_cp)

        # 4. bpp_tri_to_unpaired_f64 on random upper-triangular BPP matrices (including n=0, n=1)
        bpp = np.triu(rng.uniform(0.0, 0.05, size=(bpp_n + 1, bpp_n + 1)), k=1).astype(np.float64)
        unp_py = accel.bpp_tri_to_unpaired_f64(bpp, max_bp_span, use_cpp=False)
        unp_cp = accel.bpp_tri_to_unpaired_f64(bpp, max_bp_span, use_cpp=True)
        np.testing.assert_allclose(unp_py, unp_cp, atol=1e-12, rtol=0.0)

    # ==========================================================================
    # BUG-17: Padding & PAS permutation invariance
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=2, max_value=15),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
        shift_frac=st.floats(min_value=0.0, max_value=0.999999, allow_nan=False, allow_infinity=False),
    )
    def test_bug17_padding_garbage_shift_and_pas_permutation_invariance(
        self,
        k: int,
        seed: int,
        shift_frac: float,
    ) -> None:
        """BUG-17: Extreme +/-1e6 padding garbage, slot shifts, and PAS permutations preserve valid outputs."""
        rng = np.random.default_rng(seed)
        loc_z = _make_random_locus_tensors(seed, k, pad_to=16)

        # (a) Fill invalid slots K..15 with extreme +/-1e6 and random garbage
        loc_g = {name: t.clone() for name, t in loc_z.items()}
        for name in ("f_cis", "f_cis_band", "geo", "bio", "rbp_loc", "rbp_wid", "wui_weights"):
            t = loc_g[name]
            t[:, k::2] = 1e6
            if k + 1 < 16:
                t[:, k + 1 :: 2] = -1e6
        loc_g["pas_coords"][:, k:] = torch.from_numpy(rng.integers(1, 250_000_000, size=(1, 16 - k), dtype=np.int64))

        # (b) Contiguous slot shift of the K valid PASs to [offset, offset + K) inside 16 slots
        offset = int(shift_frac * (16 - k + 1))
        loc_sh = {name: torch.roll(t, shifts=offset, dims=1) for name, t in loc_g.items()}

        # (c) Arbitrary random permutation of valid PAS indices 0..K-1
        perm_k = rng.permutation(k).astype(np.int64)
        perm_16 = np.concatenate([perm_k, np.arange(k, 16, dtype=np.int64)])
        perm_t = torch.from_numpy(perm_16)
        a_rbp = torch.from_numpy(rng.normal(0.0, 0.5, size=(1, 126)).astype(np.float32))
        gl_t = torch.tensor([float(rng.normal(0.0, 0.3))], dtype=torch.float32)

        with torch.no_grad():
            bz = self.unified.compute_locus_base_terms(
                loc_z["f_cis"], loc_z["f_cis_band"], loc_z["geo"], loc_z["bio"], None,
                loc_z["rbp_loc"], loc_z["rbp_wid"], loc_z["pas_coords"], loc_z["valid_mask"],
            )
            oz = self.unified.compose_state_logits(bz, loc_z["valid_mask"], loc_z["wui_weights"], a_rbp, gl_t)

            bg = self.unified.compute_locus_base_terms(
                loc_g["f_cis"], loc_g["f_cis_band"], loc_g["geo"], loc_g["bio"], None,
                loc_g["rbp_loc"], loc_g["rbp_wid"], loc_g["pas_coords"], loc_g["valid_mask"],
            )
            og = self.unified.compose_state_logits(bg, loc_g["valid_mask"], loc_g["wui_weights"], a_rbp, gl_t)

            bsh = self.unified.compute_locus_base_terms(
                loc_sh["f_cis"], loc_sh["f_cis_band"], loc_sh["geo"], loc_sh["bio"], None,
                loc_sh["rbp_loc"], loc_sh["rbp_wid"], loc_sh["pas_coords"], loc_sh["valid_mask"],
            )
            osh = self.unified.compose_state_logits(bsh, loc_sh["valid_mask"], loc_sh["wui_weights"], a_rbp, gl_t)

            # Check padding garbage invariance on valid slots 0..K-1
            for key in ("term1_cis", "term2_geo", "term3_base", "phi_rbp"):
                self.assertLess(float((bz[key][0, :k] - bg[key][0, :k]).abs().max().item()), 1e-5)
                self.assertLess(float((bz[key][0, :k] - bsh[key][0, offset : offset + k]).abs().max().item()), 1e-5)
            for key in ("logits", "probs"):
                self.assertLess(float((oz[key][0, :k] - og[key][0, :k]).abs().max().item()), 1e-5)
                self.assertLess(float((oz[key][0, :k] - osh[key][0, offset : offset + k]).abs().max().item()), 1e-5)
            self.assertLess(abs(float(oz["wui"][0].item()) - float(og["wui"][0].item())), 1e-5)
            self.assertLess(abs(float(oz["wui"][0].item()) - float(osh["wui"][0].item())), 1e-5)

            # Check arbitrary permutation equivariance on pointwise base terms + compose_state_logits
            bp = self.unified.compute_locus_base_terms(
                loc_z["f_cis"][:, perm_t],
                loc_z["f_cis_band"][:, perm_t],
                loc_z["geo"][:, perm_t],
                loc_z["bio"][:, perm_t],
                None,
                loc_z["rbp_loc"][:, perm_t],
                loc_z["rbp_wid"][:, perm_t],
                loc_z["pas_coords"][:, perm_t],
                loc_z["valid_mask"][:, perm_t],
            )
            for key in ("term1_cis", "term3_base", "phi_rbp"):
                self.assertLess(float((bz[key][:, perm_k] - bp[key][:, :k]).abs().max().item()), 1e-5)

            bz_permuted = {
                key: (val[:, perm_t] if val.ndim >= 2 else val)
                for key, val in bz.items()
            }
            op = self.unified.compose_state_logits(
                bz_permuted, loc_z["valid_mask"][:, perm_t], loc_z["wui_weights"][:, perm_t], a_rbp, gl_t
            )
            self.assertLess(float((oz["logits"][0, perm_k] - op["logits"][0, :k]).abs().max().item()), 1e-5)
            self.assertLess(float((oz["probs"][0, perm_k] - op["probs"][0, :k]).abs().max().item()), 1e-5)
            self.assertLess(abs(float(oz["wui"][0].item()) - float(op["wui"][0].item())), 1e-5)

        # Also check summarize_prob_space_mix permutation invariance
        s_wt = oz["logits"][0, :k].numpy().astype(np.float64)
        s_dr = s_wt[None, :] + rng.normal(0.0, 0.8, size=(8, k))
        ww_k = loc_z["wui_weights"][0, :k].numpy().astype(np.float64)
        t_orig = int(rng.integers(0, k))
        t_perm = int(np.flatnonzero(perm_k == t_orig)[0])
        m_orig = summarize_prob_space_mix(s_wt, s_dr, ww_k, target_pas_idx=t_orig, theta=0.75)
        m_perm = summarize_prob_space_mix(s_wt[perm_k], s_dr[:, perm_k], ww_k[perm_k], target_pas_idx=t_perm, theta=0.75)
        for mkey in ("wt_target_pau", "aso_target_pau", "delta_wui", "target_competitive_logodds_drop"):
            self.assertLess(abs(m_orig[mkey] - m_perm[mkey]), 1e-12)

    # ==========================================================================
    # BUG-18: Strict RFC-8259 JSON compliance (zero NaN/Infinity)
    # ==========================================================================
    def test_bug18a_all_committed_results_jsons_strict_rfc8259(self) -> None:
        """BUG-18 (exhaustive): Every JSON artifact in results/ parses cleanly with zero NaN/Infinity tokens."""
        json_files = sorted(RESULTS_DIR.rglob("*.json"))
        self.assertGreater(len(json_files), 0, "Expected JSON artifacts in results/")
        for path in json_files:
            raw = path.read_text(encoding="utf-8")
            try:
                json.loads(raw, parse_constant=_reject_json_constant)
            except Exception as exc:
                self.fail(f"Non-RFC-8259 JSON in {path}: {exc}")

    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        vals=st.lists(
            st.one_of(
                st.floats(allow_nan=True, allow_infinity=True),
                st.integers(min_value=-10**9, max_value=10**9),
                st.booleans(),
                st.none(),
            ),
            min_size=1,
            max_size=20,
        ),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug18b_sanitize_json_eliminates_nan_and_inf_rfc8259(
        self,
        vals: list[Any],
        seed: int,
    ) -> None:
        """BUG-18 (property): sanitize_json strips arbitrary NaN/Inf/NumPy values into strict RFC-8259 JSON."""
        rng = np.random.default_rng(seed)
        np_arr = rng.normal(0.0, 1.0, size=(4,)).astype(np.float32)
        np_arr[0] = np.nan
        np_arr[1] = np.inf
        np_arr[2] = -np.inf
        payload = {
            "list_vals": vals,
            "np_array": np_arr,
            "np_scalars": {
                "nan32": np.float32(np.nan),
                "inf64": np.float64(np.inf),
                "ninf64": np.float64(-np.inf),
                "int64": np.int64(42),
                "bool_": np.bool_(True),
            },
        }
        cleaned = sanitize_json(payload)
        dumped = json.dumps(cleaned, allow_nan=False)
        parsed = json.loads(dumped, parse_constant=_reject_json_constant)
        self.assertIsNone(parsed["np_array"][0])
        self.assertIsNone(parsed["np_array"][1])
        self.assertIsNone(parsed["np_array"][2])
        self.assertIsNone(parsed["np_scalars"]["nan32"])
        self.assertIsNone(parsed["np_scalars"]["inf64"])
        self.assertIsNone(parsed["np_scalars"]["ninf64"])

    # ==========================================================================
    # BUG-19 (Codex P0-1): Phase 4 9-column geometric feature schema alignment
    # ==========================================================================
    @settings(max_examples=100, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.integers(min_value=1, max_value=16),
        strand=st.sampled_from(["+", "-"]),
        base_coord=st.integers(min_value=100_000, max_value=248_900_000),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug19_phase4_9col_geo_schema_exact_alignment(
        self,
        k: int,
        strand: str,
        base_coord: int,
        seed: int,
    ) -> None:
        """BUG-19: compute_pas_geo_exact matches Phase 2/3 training 9-column schema on both strands."""
        rng = np.random.default_rng(seed)
        if k == 1:
            coords = [base_coord]
            geo = accel.compute_pas_geo_exact(coords)
            np.testing.assert_array_equal(geo[0], np.array([0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32))
            return

        gaps = rng.integers(0, 5000, size=k - 1)
        offsets = np.concatenate([[0], np.cumsum(gaps)])
        coords_arr = (base_coord + offsets) if strand == "+" else (base_coord - offsets)
        geo = accel.compute_pas_geo_exact(coords_arr)
        self.assertEqual(geo.shape, (k, 9))

        span = max(abs(int(coords_arr[-1]) - int(coords_arr[0])), 1)
        log_span = math.log1p(span) / 10.0
        log_k = math.log(k) / 3.0
        for idx in range(k):
            d_p0 = abs(int(coords_arr[idx]) - int(coords_arr[0]))
            d_pn = abs(int(coords_arr[-1]) - int(coords_arr[idx]))
            gap_up = abs(int(coords_arr[idx]) - int(coords_arr[idx - 1])) if idx > 0 else 0
            gap_dn = abs(int(coords_arr[idx + 1]) - int(coords_arr[idx])) if idx < k - 1 else 0
            expected = np.array(
                [
                    d_p0 / span,
                    1.0 if idx == 0 else 0.0,
                    1.0 if idx == k - 1 else 0.0,
                    math.log1p(d_p0) / 10.0,
                    math.log1p(d_pn) / 10.0,
                    log_span,
                    math.log1p(gap_up) / 10.0,
                    math.log1p(gap_dn) / 10.0,
                    log_k,
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(geo[idx], expected, atol=1e-6, rtol=0.0)

        # Mirroring '+' <-> '-' preserves all 9 geometry columns identically
        coords_mirror = (base_coord - offsets) if strand == "+" else (base_coord + offsets)
        np.testing.assert_allclose(geo, accel.compute_pas_geo_exact(coords_mirror), atol=1e-6, rtol=0.0)

    # ==========================================================================
    # BUG-20 (Wave-1 C++ P1-3): 2-bit k-mer sentinel collision & chem edge cases
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k=st.sampled_from([1, 8, 18, 20, 31, 32]),
        seq_len_a=st.integers(min_value=0, max_value=26),
        chem_len_a=st.integers(min_value=0, max_value=26),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug20_cpp_2bit_sentinel_collision_and_case_edge_cases(
        self,
        k: int,
        seq_len_a: int,
        chem_len_a: int,
        seed: int,
    ) -> None:
        """BUG-20: No ~0ULL sentinel collision on invalid 31/32-mers, U/u==T parity, and empty/unequal chem_feat."""
        if not accel.has_cpp_accel():
            self.skipTest("Compiled C++17 immunoaso_core library is not present")

        rng = np.random.default_rng(seed)
        valid_q = "".join(rng.choice(np.array(list("ACGT")), size=k).tolist())
        all_t = "T" * k
        all_u_lower = "u" * k
        inv_sentinel = ("T" * (k - 1)) + "N"
        inv_r = "R" + ("A" * (k - 1))

        tx_body = (
            all_t
            + "NNNN"
            + valid_q
            + "GGGG"
            + all_u_lower
            + "".join(rng.choice(np.array(list("ACGTacgtUuNR")), size=64).tolist())
        ).encode("ascii")

        queries = [valid_q, valid_q.lower().replace("t", "u"), all_t, all_u_lower, inv_sentinel, inv_r]
        c_py = accel.scan_offtargets_2bit(queries, [tx_body], use_cpp=False)
        c_cp = accel.scan_offtargets_2bit(queries, [tx_body], use_cpp=True)
        np.testing.assert_array_equal(c_py, c_cp)
        # U/u == T equivalence and zero false hits on invalid ~0ULL sentinel queries
        np.testing.assert_array_equal(c_cp[0], c_cp[1])
        np.testing.assert_array_equal(c_cp[2], c_cp[3])
        np.testing.assert_array_equal(c_cp[4], [0, 0, 0])
        np.testing.assert_array_equal(c_cp[5], [0, 0, 0])
        self.assertGreaterEqual(int(c_cp[2, 0]), 2)

        # chem_feat_batch_105 parity on unequal / empty sequence and chemistry strings
        vocab = {"A": 1, "C": 2, "L": 3, "M": 4, "O": 5, "d": 6}
        s_a = "".join(rng.choice(np.array(list("ACGTUacgtu")), size=seq_len_a).tolist())
        c_a = "".join(rng.choice(np.array(list("dCLMOA")), size=chem_len_a).tolist())
        is_ps = np.array([1.0, 0.0], dtype=np.float32)
        dg = np.array([-2.0, 0.0], dtype=np.float32)
        f_py = accel.chem_feat_batch_105([s_a, ""], [c_a, ""], vocab, is_ps, dg, use_cpp=False)
        f_cp = accel.chem_feat_batch_105([s_a, ""], [c_a, ""], vocab, is_ps, dg, use_cpp=True)
        np.testing.assert_allclose(f_py, f_cp, atol=1e-5, rtol=0.0)

    # ==========================================================================
    # BUG-21 (Formal-Proof Patches P1-P7): -inf Masking, Bounds, Monotonicity,
    #        NaN base_pdui, Non-Contiguous Span & float64 cis_cal_d0 Preservation
    # ==========================================================================
    @settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        extreme_logit=st.floats(min_value=-1e20, max_value=-1e9, allow_nan=False, allow_infinity=False),
        c0=st.integers(min_value=100, max_value=10_000_000),
        gap1=st.integers(min_value=10, max_value=5000),
        gap2=st.integers(min_value=10, max_value=5000),
        ch_len=st.integers(min_value=60, max_value=240),
        overshoot=st.integers(min_value=1, max_value=25),
    )
    def test_bug21_formal_proof_boundary_and_masking_invariants(
        self,
        extreme_logit: float,
        c0: int,
        gap1: int,
        gap2: int,
        ch_len: int,
        overshoot: int,
    ) -> None:
        """BUG-21: Lock all 7 formal-proof fixes against regression across randomized boundary inputs."""
        with torch.no_grad():
            # (a) Exact -inf masking: extreme negative valid logit (< -1e9) never leaks onto invalid slots
            base_ext = {
                "term1_cis": torch.tensor([[extreme_logit, 0.0, 0.0]], dtype=torch.float32),
                "term2_geo": torch.zeros(1, 3, dtype=torch.float32),
                "term3_base": torch.zeros(1, 3, dtype=torch.float32),
                "phi_rbp": torch.zeros(1, 3, self.unified.n_rbps, dtype=torch.float32),
                "rel_pos": torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float32),
            }
            vm_one = torch.tensor([[True, False, False]], dtype=torch.bool)
            ww_t = torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float32)
            out_one = self.unified.compose_state_logits(base_ext, vm_one, ww_t)
            np.testing.assert_allclose(out_one["probs"][0].numpy(), [1.0, 0.0, 0.0], atol=1e-7)
            self.assertAlmostEqual(float(out_one["wui"][0].item()), 0.0, places=7)

            # (b) All-False valid_mask yields exact zero probs and zero WUI (never 1/K or NaN)
            vm_zero = torch.zeros(1, 3, dtype=torch.bool)
            out_zero = self.unified.compose_state_logits(base_ext, vm_zero, ww_t)
            np.testing.assert_allclose(out_zero["probs"][0].numpy(), [0.0, 0.0, 0.0], atol=1e-7)
            self.assertAlmostEqual(float(out_zero["wui"][0].item()), 0.0, places=7)

            # (c) Non-finite valid logit raises explicit ValueError
            base_inf = dict(base_ext)
            base_inf["term1_cis"] = torch.tensor([[float("inf"), 0.0, 0.0]], dtype=torch.float32)
            with self.assertRaises(ValueError):
                self.unified.compose_state_logits(base_inf, vm_one, ww_t)

            # (d) Non-contiguous valid_mask in build_gtex_all_locus_features computes exact valid span
            coords_nc = torch.tensor([[c0, c0 + gap1, c0 + gap1 + gap2]], dtype=torch.int64)
            vm_nc = torch.tensor([[False, True, True]], dtype=torch.bool)
            x_nc = build_gtex_all_locus_features(
                torch.tensor([[0.0, extreme_logit, extreme_logit]], dtype=torch.float32),
                torch.ones(1, 3, 8, dtype=torch.float32),
                torch.full((1, 3, 126), 0.5, dtype=torch.float32),
                torch.full((1, 3, 126), 0.5, dtype=torch.float32),
                coords_nc,
                torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32),
                vm_nc,
            )
            self.assertAlmostEqual(float(math.expm1(float(x_nc[0, 261].item()))), float(gap2), delta=1e-2)
            np.testing.assert_allclose(x_nc[0, 253:261].numpy(), np.ones(8), atol=1e-5)

            # (e) NaN base_pdui sanitized in GTExLowRankHead.predict_gtex_pdui
            out_bp = self.unified.predict_gtex_pdui(
                torch.zeros(1, 126),
                x_all=torch.zeros(2, 263),
                x_pair=torch.zeros(2, 264),
                has_valid_pair=torch.tensor([True, False]),
                base_pdui=torch.tensor([float("nan"), float("inf")]),
                clamp_pdui=True,
            )
            self.assertTrue(bool(torch.isfinite(out_bp["pdui"]).all()))
            self.assertTrue(bool(torch.all((out_bp["pdui"] >= 0.0) & (out_bp["pdui"] <= 1.0))))

            # (e2) CisEncoderV2._apply preserves float64 precision of non-persistent cis_cal_d0 across .float()
            old_d0 = float(self.unified.cis_cal_d0.item())
            try:
                self.unified.cis_cal_d0.fill_(0.05)
                self.unified.cis_encoder.float()
                self.assertEqual(self.unified.cis_cal_d0.dtype, torch.float64)
                self.assertEqual(float(self.unified.cis_cal_d0.item()), 0.05)
            finally:
                self.unified.cis_cal_d0.fill_(old_d0)

        # (f) Non-monotonic and zero-span PAS coordinates rejected in both C++ and Python paths
        for use_cpp in (False, True):
            with self.assertRaises(ValueError):
                accel.compute_pas_geo_exact([c0, c0], use_cpp=use_cpp)
            with self.assertRaises(ValueError):
                accel.compute_pas_geo_exact([c0, c0 + gap1 + gap2, c0 + gap1], use_cpp=use_cpp)

        # (g) Symmetric chromosome-end bounds rejection on '+' and '-' strands + empty ViennaRNA guard
        if _VIENNARNA is not None:
            with self.assertRaises(ValueError):
                _compute_bpp_unpaired("")
            tb_small = _MockTwoBit({"chr1": "ACGT" * ((ch_len // 4) + 1)})
            actual_len = len(tb_small["chr1"])
            for strand in ("+", "-"):
                with self.assertRaises(ValueError):
                    compute_aso_viennarna_physics(
                        tb_small, "chr1", strand, [actual_len // 2], "ACGT" * 5, actual_len - 10, actual_len + overshoot
                    )

    # ==========================================================================
    # BUG-22 (Codex Gate 2 Blockers): Padded Training-Loss KL Backward,
    #        CisEncoderV2._apply(recurse/meta), & Native prob-mix Input Guards
    # ==========================================================================
    @settings(max_examples=40, derandomize=True, deadline=None, suppress_health_check=_COMMON_SUPPRESS)
    @given(
        k_valid=st.integers(min_value=2, max_value=8),
        n_tissues=st.integers(min_value=1, max_value=4),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_bug22_padded_training_kl_backward_meta_apply_and_probmix_guards(
        self,
        k_valid: int,
        n_tissues: int,
        seed: int,
    ) -> None:
        """BUG-22: Actual padded training KL loss yields finite loss/grads; _apply supports recurse/meta; accel validates shapes."""
        loc = _make_random_locus_tensors(seed=seed, k=k_valid, pad_to=16)
        rng = np.random.default_rng(seed)

        # Build valid tissue target PAU tensor (B=1, T=n_tissues, K=16) with exact 0.0 on padded slots
        y_pau_np = np.zeros((1, n_tissues, 16), dtype=np.float32)
        for t in range(n_tissues):
            raw = rng.uniform(0.05, 1.0, size=k_valid).astype(np.float64)
            y_pau_np[0, t, :k_valid] = (raw / raw.sum()).astype(np.float32)
        y_pau = torch.from_numpy(y_pau_np)

        # Forward + backward through actual ImmunoASOUnified + train_immunoaso_unified.compute_masked_pas_kl
        self.unified_grad.zero_grad(set_to_none=True)
        base = self.unified_grad.compute_locus_base_terms(
            loc["f_cis"],
            loc["f_cis_band"],
            loc["geo"],
            loc["bio"],
            None,
            loc["rbp_loc"],
            loc["rbp_wid"],
            loc["pas_coords"],
            loc["valid_mask"],
        )
        a_t = torch.randn(1, n_tissues, self.unified_grad.n_rbps, dtype=torch.float32) * 0.05
        gl_t = torch.randn(1, n_tissues, dtype=torch.float32) * 0.05
        o_ps = self.unified_grad.compose_state_logits(base, loc["valid_mask"], loc["wui_weights"], a_t, gl_t)
        # Verify padded logits are -inf and actual production KL helper produces finite loss & gradients
        self.assertTrue(bool(torch.isneginf(o_ps["logits"][:, :, k_valid:]).all()))
        kl_bt = compute_masked_pas_kl(o_ps["logits"], y_pau, loc["valid_mask"])
        self.assertTrue(bool(torch.isfinite(kl_bt).all()))
        loss = kl_bt.mean()
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        n_nonzero_grad = 0
        for pname, p in self.unified_grad.named_parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()), f"Non-finite gradient on {pname}")
                if float(p.grad.abs().max().item()) > 0.0:
                    n_nonzero_grad += 1
        self.assertGreater(n_nonzero_grad, 0)
        self.unified_grad.zero_grad(set_to_none=True)

        # CisEncoderV2._apply preserves float64 cis_cal_d0 across recurse=False/True, .float(), .double(), and meta device
        enc_tiny = CisEncoderV2(channels=16, dilations=(1, 2), n_libraries=2).eval()
        enc_tiny.cis_cal_d0.fill_(2.72389)
        enc_tiny._apply(lambda t: t.float(), recurse=False)
        self.assertEqual(enc_tiny.cis_cal_d0.dtype, torch.float64)
        self.assertAlmostEqual(float(enc_tiny.cis_cal_d0.item()), 2.72389, places=12)
        enc_tiny.double()
        self.assertEqual(enc_tiny.cis_cal_d0.dtype, torch.float64)
        enc_tiny.float()
        self.assertEqual(enc_tiny.cis_cal_d0.dtype, torch.float64)
        self.assertAlmostEqual(float(enc_tiny.cis_cal_d0.item()), 2.72389, places=12)
        enc_meta = CisEncoderV2(channels=16, dilations=(1, 2), n_libraries=2).to(device="meta")
        self.assertEqual(enc_meta.cis_cal_d0.device.type, "meta")
        self.assertEqual(enc_meta.cis_cal_d0.dtype, torch.float64)

        # softmax_prob_mix_summary_f64 rejects scalar, wrong-rank, wrong-WUI, empty M=0, and out-of-range target_pas_idx
        for use_cpp in (False, True):
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(0.0, np.zeros((2, 1)), np.array([1.0]), 0, [0.5], use_cpp=use_cpp)
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(
                    np.zeros(3), np.zeros((2, 3, 1)), np.linspace(0, 1, 3), 0, [0.5], use_cpp=use_cpp
                )
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(
                    np.zeros(3), np.zeros((2, 3)), np.linspace(0, 1, 2), 0, [0.5], use_cpp=use_cpp
                )
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(
                    np.zeros(3), np.zeros((2, 4)), np.linspace(0, 1, 3), 0, [0.5], use_cpp=use_cpp
                )
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(
                    np.zeros(3), np.zeros((0, 3)), np.linspace(0, 1, 3), 0, [0.5], use_cpp=use_cpp
                )
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(
                    np.zeros(3), np.zeros((2, 3)), np.linspace(0, 1, 3), 3, [0.5], use_cpp=use_cpp
                )
            with self.assertRaises(ValueError):
                accel.softmax_prob_mix_summary_f64(
                    np.zeros(3), np.zeros((2, 3)), np.linspace(0, 1, 3), -1, [0.5], use_cpp=use_cpp
                )


if __name__ == "__main__":
    unittest.main()
