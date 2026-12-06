#!/usr/bin/env python3
"""
Reproducible Hot-Path Performance & Numerical-Equivalence Benchmark
===================================================================
Measures true wall-clock before-vs-after latency (with warmups and repeated trials)
and exact numerical parity (`max_abs_diff`) across all ImmunoASO inference and
synchronized Monte Carlo hot paths:

  1. Fused C++17+OpenMP `immunoaso_sync_mc_project_and_bio` vs pure-Python projection
     and bio extraction (MC=64 and MC=256, K=4 multi-PAS locus, '+' and '-' strands).
  2. `ImmunoASOUnified` MC=64 M0/M1/M2/M3 competition: unpadded K + hoisted pair_bias &
     rbp_geo_proj + bio-row deduplication + single-pass term2_geo reuse + shared bound
     expectation vs (a) serial B=1 per-mode baseline and (b) padded 2x B=64 baseline.
  3. `RBPFoundationEncoder1024` MC=64 perturbation pass: exact per-Conv1d local-patch +
     folded-BN + direct-SDPA vs naive full-sequence `extract_embedding` (reporting both
     Conv1d stem/down1/down2[0:4] stage speedup and full-encoder speedup).
  4. `CisEncoderV2` MC=64: single-pass fused `encode_cis_205` + `score_cis_band_calibrated`
     with exact per-Conv1d local patch vs duplicate full-sequence forwards.
  5. C++17 core kernels (`geo`, `bio`, `onehot_205/240/1024`, `bpp_span`,
     `softmax_prob_mix_summary_f64`) vs pure-Python references.
  6. Full end-to-end `evaluate_aso_on_locus` (MC=64, K=4 multi-PAS locus) before vs after,
     reported both excluding and including ViennaRNA partition-function folding.

Writes strict RFC-8259 JSON (`allow_nan=False`) to `results/benchmark_100x_speedup.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from statistics import median
from typing import Any, Callable

import h5py
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings(
    "ignore",
    message="enable_nested_tensor is True, but self.use_nested_tensor is False",
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso import accel
from immunoaso.models import aso_operator as ao
from immunoaso.models.causal_apa_v2 import ImmunoASOUnified
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

CKPT_UNIFIED = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
P2_H5 = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_meta.json"
DEFAULT_OUT = ROOT / "results" / "benchmark_100x_speedup.json"


class _MockTwoBit:
    def __init__(self, seqs: dict[str, str]):
        self._seqs = {k: v.upper() for k, v in seqs.items()}

    def __getitem__(self, chrom: str) -> str:
        return self._seqs[chrom]


class _PassthroughRBP:
    """Forces standard full-sequence `extract_embedding` path for honest baseline timing."""

    def __init__(self, inner: RBPFoundationEncoder1024):
        self._inner = inner

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor):
        return self._inner.extract_embedding(x)


class _PassthroughUnified:
    """Forces pre-optimization duplicate-cis + padded 2x B=64 causal path for honest baseline timing."""

    def __init__(self, inner: ImmunoASOUnified):
        self._inner = inner
        self.use_h1kb = inner.use_h1kb
        self.geo_uses_rbp = inner.geo_uses_rbp

    @torch.no_grad()
    def encode_cis_205(self, x: torch.Tensor):
        return self._inner.encode_cis_205(x)

    @torch.no_grad()
    def score_cis_band_calibrated(self, *args, **kwargs):
        return self._inner.score_cis_band_calibrated(*args, **kwargs)

    @torch.no_grad()
    def compute_locus_base_terms(self, *args, **kwargs):
        return self._inner.compute_locus_base_terms(*args, **kwargs)

    @torch.no_grad()
    def compose_state_logits(self, *args, **kwargs):
        return self._inner.compose_state_logits(*args, **kwargs)


def _time_pair_interleaved(
    fn_before: Callable[[], Any],
    fn_after: Callable[[], Any],
    warmups: int = 1,
    trials: int = 5,
) -> tuple[Any, Any, dict[str, float], dict[str, float]]:
    """Measure before/after functions in interleaved paired trials to cancel background load drift."""
    val_b = None
    val_a = None
    for _ in range(max(1, warmups)):
        val_b = fn_before()
        val_a = fn_after()
    times_b: list[float] = []
    times_a: list[float] = []
    for t in range(max(1, trials)):
        if t % 2 == 0:
            t0 = time.perf_counter()
            val_b = fn_before()
            times_b.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            val_a = fn_after()
            times_a.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter()
            val_a = fn_after()
            times_a.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            val_b = fn_before()
            times_b.append((time.perf_counter() - t0) * 1000.0)
    stat_b = {
        "median_ms": float(median(times_b)),
        "min_ms": float(min(times_b)),
        "mean_ms": float(sum(times_b) / len(times_b)),
        "max_ms": float(max(times_b)),
        "trials": int(len(times_b)),
    }
    stat_a = {
        "median_ms": float(median(times_a)),
        "min_ms": float(min(times_a)),
        "mean_ms": float(sum(times_a) / len(times_a)),
        "max_ms": float(max(times_a)),
        "trials": int(len(times_a)),
    }
    return val_b, val_a, stat_b, stat_a


def _max_nested_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    mx = 0.0
    worst = ""
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            raise AssertionError(f"Key mismatch at {path}: {set(a.keys()) ^ set(b.keys())}")
        for k in a:
            d, w = _max_nested_diff(a[k], b[k], f"{path}.{k}")
            if d > mx:
                mx, worst = d, w
    elif isinstance(a, (float, int, np.floating, np.integer)) and not isinstance(a, bool):
        d = abs(float(a) - float(b))
        if d > mx:
            mx, worst = d, path
    elif a is None:
        if b is not None:
            raise AssertionError(f"None mismatch at {path}: {a} vs {b}")
    elif isinstance(a, bool):
        if a != b:
            raise AssertionError(f"Bool mismatch at {path}: {a} vs {b}")
    return mx, worst


def _build_synthetic_locus(seed: int = 42) -> tuple[_MockTwoBit, str, list[int], int, int, str]:
    rng = np.random.default_rng(seed)
    arr = rng.choice(np.array(["A", "C", "G", "T"], dtype="<U1"), size=12000)
    pas_coords = [2500, 2680, 3400, 4200]
    for cs1 in pas_coords:
        arr[cs1 - 23 : cs1 - 17] = list("AATAAA")
        arr[cs1 - 65 : cs1 - 61] = list("TGTA")
        arr[cs1 + 10 : cs1 + 30] = list("TGTGTGTGTTTTTTTTTTTT")
    chr_seq = "".join(arr.tolist())
    aso_s0, aso_e0 = 2470, 2490
    aso_seq = ao.rc(chr_seq[aso_s0:aso_e0])
    return _MockTwoBit({"chrBench": chr_seq}), chr_seq, pas_coords, aso_s0, aso_e0, aso_seq


def _bench_cpp_core_kernels(trials: int) -> dict[str, Any]:
    rng = np.random.default_rng(4812)

    def _rand_seqs(n: int, length: int) -> list[str]:
        return [row.tobytes().decode("ascii") for row in rng.choice(np.array(list("ACGTN"), dtype="S1"), (n, length))]

    results: dict[str, Any] = {}

    def _run_pair(name: str, fn_py: Callable[[], Any], fn_cpp: Callable[[], Any], n_trials: int) -> None:
        ref, nat, t_py, t_cpp = _time_pair_interleaved(fn_py, fn_cpp, warmups=2, trials=n_trials)
        if not isinstance(ref, tuple):
            ref, nat = (ref,), (nat,)
        diff = max(float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max(initial=0.0)) for a, b in zip(ref, nat))
        assert diff < 1e-6, (name, diff)
        results[name] = {
            "before_ms": t_py["median_ms"],
            "after_ms": t_cpp["median_ms"],
            "before_min_ms": t_py["min_ms"],
            "after_min_ms": t_cpp["min_ms"],
            "speedup": float(t_py["median_ms"] / t_cpp["median_ms"]),
            "max_abs_diff": diff,
            "trials": n_trials,
        }

    coords16 = np.cumsum(rng.integers(1, 500, 16))
    _run_pair(
        "compute_pas_geo_k16",
        lambda: accel.compute_pas_geo_exact(coords16, use_cpp=False),
        lambda: accel.compute_pas_geo_exact(coords16, use_cpp=True),
        n_trials=max(20, trials * 4),
    )

    coords256 = np.cumsum(rng.integers(1, 500, 256))
    _run_pair(
        "compute_pas_geo_k256",
        lambda: accel.compute_pas_geo_exact(coords256, use_cpp=False),
        lambda: accel.compute_pas_geo_exact(coords256, use_cpp=True),
        n_trials=max(20, trials * 4),
    )

    win256 = _rand_seqs(256, 1024)
    spans256 = [None, (0, 1024), (-20, 470), (490, 515), (510, 1200), (644, 638)] * 43
    _run_pair(
        "compute_pas_bio_b256",
        lambda: accel.compute_pas_bio_batch(win256, spans256[:256], 0.372, use_cpp=False),
        lambda: accel.compute_pas_bio_batch(win256, spans256[:256], 0.372, use_cpp=True),
        n_trials=max(10, trials * 2),
    )

    for length in (205, 240, 1024):
        batch = _rand_seqs(256, length)
        batch[0] = ("aCgTnu" * length)[:length]
        _run_pair(
            f"seqs_to_onehot_{length}_b256",
            lambda b=batch: accel.seqs_to_onehot_ncl_batch(b, use_cpp=False),
            lambda b=batch: accel.seqs_to_onehot_ncl_batch(b, use_cpp=True),
            n_trials=max(10, trials * 2),
        )

    bpp_mat = np.triu(rng.uniform(0.0, 0.002, (321, 321)), 1)
    _run_pair(
        "bpp_tri_to_unpaired_n320_span150",
        lambda: accel.bpp_tri_to_unpaired_f64(bpp_mat, 150, use_cpp=False),
        lambda: accel.bpp_tri_to_unpaired_f64(bpp_mat, 150, use_cpp=True),
        n_trials=max(10, trials * 2),
    )

    s_wt = np.array([2.1, 0.5, -0.4, -1.8], dtype=np.float64)
    s_dr = s_wt[None, :] + rng.normal(0.0, 1.2, size=(64, 4))
    ww = np.array([0.0, 0.11, 0.53, 1.0], dtype=np.float64)
    thetas = [1.0, 0.92, 0.78]
    _run_pair(
        "softmax_prob_mix_3thetas_mc64_k4",
        lambda: accel.softmax_prob_mix_summary_f64(s_wt, s_dr, ww, 0, thetas, use_cpp=False),
        lambda: accel.softmax_prob_mix_summary_f64(s_wt, s_dr, ww, 0, thetas, use_cpp=True),
        n_trials=max(20, trials * 4),
    )

    return results


def _bench_sync_mc_projection(
    tb: _MockTwoBit,
    pas_coords: list[int],
    aso_s0: int,
    aso_e0: int,
    trials: int,
) -> dict[str, Any]:
    seqs1024 = [ao.extract_1024_from_twobit(tb, "chrBench", "+", c) for c in pas_coords]
    bio_wt, anc70 = accel.compute_pas_bio_batch(seqs1024)
    oh1024_wt = accel.seqs_to_onehot_ncl_batch(seqs1024)
    gpos = np.arange(aso_s0, aso_e0, dtype=np.int64)

    def _pure_python_pipeline(M: int) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray]]:
        rand_g = ao.sample_genomic_bases_sync(gpos, M, 42)
        bio_draws = np.repeat(bio_wt[None, :, :], M, axis=0)
        oh1024_map: dict[int, np.ndarray] = {}
        oh205_map: dict[int, np.ndarray] = {}
        for k, cs1 in enumerate(pas_coords):
            si, sb = ao.project_genomic_draws_to_pas_1024("+", cs1, gpos, rand_g)
            if si.size == 0:
                continue
            x1024_k, s1024_k = ao._build_mc_1024_from_positions(oh1024_wt[k], seqs1024[k], si, sb)
            oh1024_map[k] = x1024_k.numpy()
            bio_k, _ = accel.compute_pas_bio_batch(s1024_k, use_cpp=False)
            bio_draws[:, k, :] = bio_k
            a_k = int(anc70[k])
            if np.any((si >= a_k - 70) & (si < a_k + 135)):
                s205_k = [s[a_k - 70 : a_k + 135] for s in s1024_k]
                oh205_map[k] = accel.seqs_to_onehot_ncl_batch(s205_k, use_cpp=False)
        return bio_draws, oh1024_map, oh205_map

    def _cpp_fused_pipeline(M: int) -> dict[str, Any]:
        return accel.immunoaso_sync_mc_project_and_bio(
            seqs1024=seqs1024,
            pas_coords_1based=pas_coords,
            anchors70=anc70,
            bio_wt=bio_wt,
            strand="+",
            genomic_positions=gpos,
            mc_samples=M,
            mc_seed=42,
            need_oh1024=True,
            need_oh205=True,
            need_oh240=False,
            use_cpp=True,
        )

    out: dict[str, Any] = {}
    for M in (64, 256):
        n_tr = max(12, trials * 3) if M == 64 else max(6, trials * 2)
        ref_val, cpp_val, t_py, t_cpp = _time_pair_interleaved(
            lambda m=M: _pure_python_pipeline(m),
            lambda m=M: _cpp_fused_pipeline(m),
            warmups=2,
            trials=n_tr,
        )

        bio_ref, oh1024_ref, oh205_ref = ref_val
        d_bio = float(np.abs(cpp_val["bio_draws"] - bio_ref).max())
        d_1024 = max(
            (float(np.abs(cpp_val["oh1024_nlc"][i] - oh1024_ref[k]).max()) for i, k in enumerate(cpp_val["aff1024_ks"])),
            default=0.0,
        )
        d_205 = max(
            (float(np.abs(cpp_val["oh205_ncl"][i] - oh205_ref[k]).max()) for i, k in enumerate(cpp_val["aff205_ks"])),
            default=0.0,
        )
        mx = max(d_bio, d_1024, d_205)
        assert mx == 0.0, (M, d_bio, d_1024, d_205)
        out[f"mc{M}_k4_naff2"] = {
            "before_ms": t_py["median_ms"],
            "after_ms": t_cpp["median_ms"],
            "before_min_ms": t_py["min_ms"],
            "after_min_ms": t_cpp["min_ms"],
            "speedup": float(t_py["median_ms"] / t_cpp["median_ms"]),
            "max_abs_diff": mx,
            "bit_exact": bool(mx == 0.0),
            "n_aff1024": len(cpp_val["aff1024_ks"]),
            "n_aff205": len(cpp_val["aff205_ks"]),
        }

    # Verify minus-strand dual-arm bit-exact parity as well
    coords_m = list(reversed(pas_coords))
    arms_m = ao._merge_sorted_spans([(2655, 2670), (2665, 2685), (2695, 2710)])
    gpos_m = ao._spans_to_positions(arms_m)
    seqs_m = [ao.extract_1024_from_twobit(tb, "chrBench", "-", c) for c in coords_m]
    bio_wt_m, anc_m = accel.compute_pas_bio_batch(seqs_m)
    cpp_m = accel.immunoaso_sync_mc_project_and_bio(
        seqs_m, coords_m, anc_m, bio_wt_m, "-", gpos_m, 64, 42, True, True, True, use_cpp=True
    )
    py_m = accel.immunoaso_sync_mc_project_and_bio(
        seqs_m, coords_m, anc_m, bio_wt_m, "-", gpos_m, 64, 42, True, True, True, use_cpp=False
    )
    d_minus = max(
        float(np.abs(cpp_m["bio_draws"] - py_m["bio_draws"]).max()),
        float(np.abs(cpp_m["oh1024_nlc"] - py_m["oh1024_nlc"]).max()),
        float(np.abs(cpp_m["oh205_ncl"] - py_m["oh205_ncl"]).max()),
        float(np.abs(cpp_m["oh240_ncl"] - py_m["oh240_ncl"]).max()),
    )
    assert d_minus == 0.0, d_minus
    out["minus_strand_dual_arm_mc64_parity"] = {"max_abs_diff": d_minus, "bit_exact": True}
    return out


@torch.no_grad()
def _bench_unified_competition(
    unified: ImmunoASOUnified,
    state_a: torch.Tensor,
    state_gl: torch.Tensor,
    pas_coords: list[int],
    trials: int,
) -> dict[str, Any]:
    K, M = len(pas_coords), 64
    rng = np.random.default_rng(101)
    geo_np = accel.compute_pas_geo_exact(pas_coords)
    bio_wt_np = rng.uniform(0.0, 1.0, size=(K, 8)).astype(np.float32)
    bio_draws_np = np.repeat(bio_wt_np[None, :, :], M, axis=0)
    bio_draws_np[:, 0, :] = rng.uniform(0.0, 1.0, size=(M, 8)).astype(np.float32)
    fc_w = torch.from_numpy(rng.normal(0.0, 1.5, size=(K,)).astype(np.float32))
    fcb_w = torch.from_numpy(rng.normal(0.0, 1.5, size=(K,)).astype(np.float32))
    fc_d = fc_w.unsqueeze(0).repeat(M, 1)
    fcb_d = fcb_w.unsqueeze(0).repeat(M, 1)
    fc_d[:, 0] = torch.from_numpy(rng.normal(-1.0, 1.0, size=(M,)).astype(np.float32))
    fcb_d[:, 0] = torch.from_numpy(rng.normal(-1.0, 1.0, size=(M,)).astype(np.float32))
    rl_wt = torch.from_numpy(rng.uniform(0.0, 1.0, size=(K, 126)).astype(np.float32))
    rw_wt = torch.from_numpy(rng.uniform(0.0, 1.0, size=(K, 126)).astype(np.float32))
    rl_ev = torch.minimum(rl_wt.unsqueeze(0).expand(M, -1, -1), torch.from_numpy(rng.uniform(0.0, 1.0, size=(M, K, 126)).astype(np.float32)))
    rw_ev = torch.minimum(rw_wt.unsqueeze(0).expand(M, -1, -1), torch.from_numpy(rng.uniform(0.0, 1.0, size=(M, K, 126)).astype(np.float32)))

    span = max(abs(pas_coords[-1] - pas_coords[0]), 1)
    wui_w = np.array([abs(c - pas_coords[0]) / span for c in pas_coords], dtype=np.float64)
    vm1 = torch.zeros((1, 16), dtype=torch.bool); vm1[0, :K] = True
    vm64 = vm1.expand(M, -1)
    ww1 = ao._pad_batch_16(torch.from_numpy(wui_w.astype(np.float32)).unsqueeze(0), K)
    ww64 = ww1.expand(M, -1)
    geo1 = ao._pad_batch_16(torch.from_numpy(geo_np).unsqueeze(0), K)
    geo64 = geo1.expand(M, -1, -1)
    coords1 = ao._pad_batch_16(torch.tensor(pas_coords, dtype=torch.int64).unsqueeze(0), K)
    coords64 = coords1.expand(M, -1)
    bio_wt_t = torch.from_numpy(bio_wt_np).unsqueeze(0)
    bio_d_t = torch.from_numpy(bio_draws_np)
    rl_wt_1 = rl_wt.unsqueeze(0); rw_wt_1 = rw_wt.unsqueeze(0)
    rl_wt_m = rl_wt_1.expand(M, -1, -1); rw_wt_m = rw_wt_1.expand(M, -1, -1)
    a64 = state_a.reshape(1, -1).expand(M, -1)
    gl64 = state_gl.reshape(1).expand(M)

    def _serial_b1_per_mode() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_wt = unified.compute_locus_base_terms(
            ao._pad_batch_16(fc_w.unsqueeze(0), K), ao._pad_batch_16(fcb_w.unsqueeze(0), K),
            geo1, ao._pad_batch_16(bio_wt_t, K), None,
            ao._pad_batch_16(rl_wt_1, K), ao._pad_batch_16(rw_wt_1, K), coords1, vm1,
            rbp_loc_geo=ao._pad_batch_16(rl_wt_1, K), rbp_wid_geo=ao._pad_batch_16(rw_wt_1, K),
        )
        s_wt = unified.compose_state_logits(b_wt, vm1, ww1, state_a, state_gl)["logits"][0, :K].numpy().astype(np.float64)
        s_m2 = np.empty((M, K), dtype=np.float64)
        s_m3 = np.empty((M, K), dtype=np.float64)
        # Naive separate M0, M1, M2 serial B=1 loops + M3 serial B=1 loop
        for _ in range(3):
            for mi in range(M):
                b = unified.compute_locus_base_terms(
                    ao._pad_batch_16(fc_d[mi : mi + 1], K), ao._pad_batch_16(fcb_d[mi : mi + 1], K),
                    geo1, ao._pad_batch_16(bio_d_t[mi : mi + 1], K), None,
                    ao._pad_batch_16(rl_wt_1, K), ao._pad_batch_16(rw_wt_1, K), coords1, vm1,
                    rbp_loc_geo=ao._pad_batch_16(rl_wt_1, K), rbp_wid_geo=ao._pad_batch_16(rw_wt_1, K),
                )
                s_m2[mi] = unified.compose_state_logits(b, vm1, ww1, state_a, state_gl)["logits"][0, :K].numpy().astype(np.float64)
        for mi in range(M):
            b = unified.compute_locus_base_terms(
                ao._pad_batch_16(fc_d[mi : mi + 1], K), ao._pad_batch_16(fcb_d[mi : mi + 1], K),
                geo1, ao._pad_batch_16(bio_d_t[mi : mi + 1], K), None,
                ao._pad_batch_16(rl_ev[mi : mi + 1], K), ao._pad_batch_16(rw_ev[mi : mi + 1], K), coords1, vm1,
                rbp_loc_geo=ao._pad_batch_16(rl_wt_1, K), rbp_wid_geo=ao._pad_batch_16(rw_wt_1, K),
            )
            s_m3[mi] = unified.compose_state_logits(b, vm1, ww1, state_a, state_gl)["logits"][0, :K].numpy().astype(np.float64)
        return s_wt, s_m2, s_m3

    def _batched_pad16_pre_opt() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_wt = unified.compute_locus_base_terms(
            ao._pad_batch_16(fc_w.unsqueeze(0), K), ao._pad_batch_16(fcb_w.unsqueeze(0), K),
            geo1, ao._pad_batch_16(bio_wt_t, K), None,
            ao._pad_batch_16(rl_wt_1, K), ao._pad_batch_16(rw_wt_1, K), coords1, vm1,
            rbp_loc_geo=ao._pad_batch_16(rl_wt_1, K), rbp_wid_geo=ao._pad_batch_16(rw_wt_1, K),
        )
        s_wt = unified.compose_state_logits(b_wt, vm1, ww1, state_a, state_gl)["logits"][0, :K].numpy().astype(np.float64)
        b_m2 = unified.compute_locus_base_terms(
            ao._pad_batch_16(fc_d, K), ao._pad_batch_16(fcb_d, K), geo64, ao._pad_batch_16(bio_d_t, K), None,
            ao._pad_batch_16(rl_wt_m, K), ao._pad_batch_16(rw_wt_m, K), coords64, vm64,
            rbp_loc_geo=ao._pad_batch_16(rl_wt_m, K), rbp_wid_geo=ao._pad_batch_16(rw_wt_m, K),
        )
        s_m2 = unified.compose_state_logits(b_m2, vm64, ww64, a64, gl64)["logits"][:, :K].numpy().astype(np.float64)
        b_m3 = unified.compute_locus_base_terms(
            ao._pad_batch_16(fc_d, K), ao._pad_batch_16(fcb_d, K), geo64, ao._pad_batch_16(bio_d_t, K), None,
            ao._pad_batch_16(rl_ev, K), ao._pad_batch_16(rw_ev, K), coords64, vm64,
            rbp_loc_geo=ao._pad_batch_16(rl_wt_m, K), rbp_wid_geo=ao._pad_batch_16(rw_wt_m, K),
        )
        s_m3 = unified.compose_state_logits(b_m3, vm64, ww64, a64, gl64)["logits"][:, :K].numpy().astype(np.float64)
        return s_wt, s_m2, s_m3

    def _optimized_fast() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return ao._eval_unified_sync_fast(
            unified, fc_w, fcb_w, fc_d, fcb_d, geo_np, bio_wt_np, bio_draws_np,
            rl_wt, rw_wt, rl_ev, rw_ev, pas_coords, state_a, state_gl, True, torch.device("cpu"),
        )

    ser_val, opt_val, t_ser, t_opt_s = _time_pair_interleaved(
        _serial_b1_per_mode, _optimized_fast, warmups=1, trials=max(3, trials)
    )
    pad_val, opt_val2, t_pad, t_opt_p = _time_pair_interleaved(
        _batched_pad16_pre_opt, _optimized_fast, warmups=2, trials=max(7, trials * 2)
    )

    diff_ser = max(float(np.abs(a - b).max()) for a, b in zip(ser_val, opt_val))
    diff_pad = max(float(np.abs(a - b).max()) for a, b in zip(pad_val, opt_val2))
    assert diff_ser <= 1e-6 and diff_pad <= 1e-6, (diff_ser, diff_pad)
    return {
        "serial_b1_per_mode_ms": t_ser["median_ms"],
        "pre_opt_batched_pad16_ms": t_pad["median_ms"],
        "after_unpadded_geo_reuse_ms": t_opt_p["median_ms"],
        "after_vs_serial_paired_ms": t_opt_s["median_ms"],
        "speedup_vs_serial_b1": float(t_ser["median_ms"] / t_opt_s["median_ms"]),
        "speedup_vs_batched_pad16": float(t_pad["median_ms"] / t_opt_p["median_ms"]),
        "max_abs_diff_vs_serial": diff_ser,
        "max_abs_diff_vs_batched_pad16": diff_pad,
    }


@torch.no_grad()
def _bench_rbp_mc64(
    rbp: RBPFoundationEncoder1024,
    tb: _MockTwoBit,
    pas_coords: list[int],
    aso_s0: int,
    aso_e0: int,
    trials: int,
) -> dict[str, Any]:
    seqs1024 = [ao.extract_1024_from_twobit(tb, "chrBench", "+", c) for c in pas_coords]
    bio_wt, anc70 = accel.compute_pas_bio_batch(seqs1024)
    x1024_wt = torch.from_numpy(accel.seqs_to_onehot_ncl_batch(seqs1024)).permute(0, 2, 1).contiguous()
    gpos = np.arange(aso_s0, aso_e0, dtype=np.int64)
    proj = accel.immunoaso_sync_mc_project_and_bio(
        seqs1024, pas_coords, anc70, bio_wt, "+", gpos, 64, 42, True, False, False
    )
    k0 = proj["aff1024_ks"][0]
    a0, b0 = proj["spans1024_bounds"][k0]
    x_mc = torch.from_numpy(proj["oh1024_nlc"][0])

    # 1. Conv1d local-patch stages (stem + down1 + down2[0:4]) vs full sequence
    runner = ao._RBP1024LocalPatchRunner(rbp, x1024_wt)
    (
        x0_wt, s0_wt, s2_a1, s2_a2, s_wt,
        d1_0, d1_3_a1, d1_3_a2, d1_3, d1_4_a1, d1_4_a2, d1_wt,
        d2_0, d2_3_a1, d2_3_a2, d2_3, *_rest,
    ) = runner.cache

    def _conv_front_full() -> torch.Tensor:
        out = []
        for ci in range(0, 64, 32):
            h = rbp.down1(rbp.stem(x_mc[ci : ci + 32].transpose(1, 2).contiguous()))
            h = rbp.down2[3](rbp.down2[2](rbp.down2[1](rbp.down2[0](h))))
            out.append(h)
        return torch.cat(out, dim=0)

    def _conv_front_patch() -> tuple[torch.Tensor, int, int]:
        out = []
        lo_f, hi_f = 0, 256
        stem0 = rbp.stem[0]
        for ci in range(0, 64, 32):
            xp = x_mc[ci : ci + 32, a0:b0, :].transpose(1, 2).contiguous()
            y, lo, hi = ao._conv1d_exact_patch(stem0.weight, stem0.bias, stem0.kernel_size[0], 1, 1, xp, a0, b0, x0_wt[k0:k0+1], 1024)
            y = F.gelu(y)
            y, lo, hi = ao._drb_exact_patch(rbp.stem[2], y, lo, hi, s0_wt[k0:k0+1], s2_a1[k0:k0+1], s2_a2[k0:k0+1], 1024)
            y, lo, hi = ao._conv1d_exact_patch(runner.d1_w, runner.d1_b, 5, 2, 1, y, lo, hi, s_wt[k0:k0+1], 1024)
            y = F.gelu(y)
            y, lo, hi = ao._drb_exact_patch(rbp.down1[3], y, lo, hi, d1_0[k0:k0+1], d1_3_a1[k0:k0+1], d1_3_a2[k0:k0+1], 512)
            y, lo, hi = ao._drb_exact_patch(rbp.down1[4], y, lo, hi, d1_3[k0:k0+1], d1_4_a1[k0:k0+1], d1_4_a2[k0:k0+1], 512)
            y, lo, hi = ao._conv1d_exact_patch(runner.d2_w, runner.d2_b, 5, 2, 1, y, lo, hi, d1_wt[k0:k0+1], 512)
            y = F.gelu(y)
            y, lo, hi = ao._drb_exact_patch(rbp.down2[3], y, lo, hi, d2_0[k0:k0+1], d2_3_a1[k0:k0+1], d2_3_a2[k0:k0+1], 256)
            out.append(y)
            lo_f, hi_f = lo, hi
        return torch.cat(out, dim=0), lo_f, hi_f

    c_ref, (c_pat, lo_f, hi_f), t_c_full, t_c_pat = _time_pair_interleaved(
        _conv_front_full, _conv_front_patch, warmups=1, trials=trials
    )
    c_recon = d2_3[k0:k0+1].expand(64, -1, -1).clone()
    c_recon[:, :, lo_f:hi_f] = c_pat
    diff_conv_front = float((c_ref - c_recon).abs().max().item())

    # 2. Full RBPFoundationEncoder1024 MC=64 pass (naive full-seq vs local-patch + folded-BN + direct-SDPA)
    def _rbp_full() -> tuple[torch.Tensor, torch.Tensor]:
        rl_l, rw_l = [], []
        for ci in range(0, 64, 32):
            _, rl, rw = rbp.extract_embedding(x_mc[ci : ci + 32])
            rl_l.append(rl.float())
            rw_l.append(rw.float())
        return torch.cat(rl_l, dim=0), torch.cat(rw_l, dim=0)

    def _rbp_patch() -> tuple[torch.Tensor, torch.Tensor]:
        _, rl, rw = runner.run_pas_mc(k0, x_mc, a0, b0, need_emb=False, chunk_size=32)
        return rl, rw

    (rl_ref, rw_ref), (rl_opt, rw_opt), t_r_full, t_r_opt = _time_pair_interleaved(
        _rbp_full, _rbp_patch, warmups=1, trials=trials
    )
    diff_prob = max(
        float((rl_ref - rl_opt).abs().max().item()),
        float((rw_ref - rw_opt).abs().max().item()),
    )
    assert diff_prob <= 1e-6, diff_prob

    return {
        "conv_stem_down1_down2_0to3_mc64": {
            "before_ms": t_c_full["median_ms"],
            "after_ms": t_c_pat["median_ms"],
            "speedup": float(t_c_full["median_ms"] / t_c_pat["median_ms"]),
            "dirty_span_256": [int(lo_f), int(hi_f)],
            "max_abs_diff_activation": diff_conv_front,
        },
        "full_encoder_mc64_single_pas": {
            "before_ms": t_r_full["median_ms"],
            "after_ms": t_r_opt["median_ms"],
            "speedup": float(t_r_full["median_ms"] / t_r_opt["median_ms"]),
            "max_abs_diff": diff_prob,
        },
    }


@torch.no_grad()
def _bench_cis_mc64(
    unified: ImmunoASOUnified,
    tb: _MockTwoBit,
    pas_coords: list[int],
    aso_s0: int,
    aso_e0: int,
    trials: int,
) -> dict[str, Any]:
    seqs1024 = [ao.extract_1024_from_twobit(tb, "chrBench", "+", c) for c in pas_coords]
    bio_wt, anc70 = accel.compute_pas_bio_batch(seqs1024)
    seqs205 = [s[int(a) - 70 : int(a) + 135] for s, a in zip(seqs1024, anc70)]
    x205_wt = torch.from_numpy(accel.seqs_to_onehot_ncl_batch(seqs205))
    gpos = np.arange(aso_s0, aso_e0, dtype=np.int64)
    proj = accel.immunoaso_sync_mc_project_and_bio(
        seqs1024, pas_coords, anc70, bio_wt, "+", gpos, 64, 42, False, True, False
    )
    k0 = proj["aff205_ks"][0]
    a205, b205 = proj["spans205_bounds"][k0]
    x205_mc = torch.from_numpy(proj["oh205_ncl"][0])

    def _cis_before():
        fc_w, fcb_w = unified.encode_cis_205(x205_wt)
        fc_k, fcb_k = unified.encode_cis_205(x205_mc)
        cal_w = unified.score_cis_band_calibrated(x205_wt, band=(80, 110), d0=2.72389, clip_val=16.118095).numpy()
        cal_k = unified.score_cis_band_calibrated(x205_mc, band=(80, 110), d0=2.72389, clip_val=16.118095).numpy()
        return fc_w.numpy(), fcb_w.numpy(), cal_w, fc_k.numpy(), fcb_k.numpy(), cal_k

    def _cis_after():
        cr = ao._CisV2LocalPatchRunner(unified.cis_encoder, x205_wt, d0=2.72389)
        fc_k, fcb_k, cal_k = cr.run_pas_mc(k0, x205_mc, a205, b205, chunk_size=32)
        return cr.fc_wt.numpy(), cr.fcb_wt.numpy(), cr.cal_wt, fc_k.numpy(), fcb_k.numpy(), cal_k

    ref_v, opt_v, t_bef, t_aft = _time_pair_interleaved(_cis_before, _cis_after, warmups=1, trials=trials)
    diff = max(float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) for a, b in zip(ref_v, opt_v))
    assert diff <= 1e-6, diff
    return {
        "before_ms": t_bef["median_ms"],
        "after_ms": t_aft["median_ms"],
        "speedup": float(t_bef["median_ms"] / t_aft["median_ms"]),
        "max_abs_diff": diff,
    }


@torch.no_grad()
def _bench_end_to_end(
    tb: _MockTwoBit,
    pas_coords: list[int],
    aso_s0: int,
    aso_e0: int,
    aso_seq: str,
    rbp: RBPFoundationEncoder1024,
    unified: ImmunoASOUnified,
    state_a: torch.Tensor,
    state_gl: torch.Tensor,
    rbp_names: list[str],
    trials: int,
) -> dict[str, Any]:
    thermo = ao.compute_aso_viennarna_physics(tb, "chrBench", "+", pas_coords, aso_seq, aso_s0, aso_e0)
    rbp_ref = _PassthroughRBP(rbp)
    uni_ref = _PassthroughUnified(unified)

    def _run_e2e_before_notherm():
        return ao.evaluate_aso_on_locus(
            tb=tb, chrom="chrBench", strand="+", pas_coords_5to3=pas_coords, target_pas_idx=0,
            aso_seq_5to3=aso_seq, aso_s0=aso_s0, aso_e0=aso_e0,
            rbp_model=rbp_ref, unified_model=uni_ref,
            state_a_unified=state_a, state_gl_unified=state_gl, rbp_names=rbp_names,
            thermo=thermo, mc_samples=64, mc_seed=42,
        )

    def _run_e2e_after_notherm():
        return ao.evaluate_aso_on_locus(
            tb=tb, chrom="chrBench", strand="+", pas_coords_5to3=pas_coords, target_pas_idx=0,
            aso_seq_5to3=aso_seq, aso_s0=aso_s0, aso_e0=aso_e0,
            rbp_model=rbp, unified_model=unified,
            state_a_unified=state_a, state_gl_unified=state_gl, rbp_names=rbp_names,
            thermo=thermo, mc_samples=64, mc_seed=42,
        )

    def _run_e2e_after_with_vienna():
        return ao.evaluate_aso_on_locus(
            tb=tb, chrom="chrBench", strand="+", pas_coords_5to3=pas_coords, target_pas_idx=0,
            aso_seq_5to3=aso_seq, aso_s0=aso_s0, aso_e0=aso_e0,
            rbp_model=rbp, unified_model=unified,
            state_a_unified=state_a, state_gl_unified=state_gl, rbp_names=rbp_names,
            thermo=None, mc_samples=64, mc_seed=42,
        )

    def _run_e2e_before_with_vienna():
        return ao.evaluate_aso_on_locus(
            tb=tb, chrom="chrBench", strand="+", pas_coords_5to3=pas_coords, target_pas_idx=0,
            aso_seq_5to3=aso_seq, aso_s0=aso_s0, aso_e0=aso_e0,
            rbp_model=rbp_ref, unified_model=uni_ref,
            state_a_unified=state_a, state_gl_unified=state_gl, rbp_names=rbp_names,
            thermo=None, mc_samples=64, mc_seed=42,
        )

    res_bef, res_aft, t_bef_nt, t_aft_nt = _time_pair_interleaved(
        _run_e2e_before_notherm, _run_e2e_after_notherm, warmups=1, trials=trials
    )
    mx_nt, worst_nt = _max_nested_diff(res_bef["models"], res_aft["models"])
    assert mx_nt <= 1e-6, (mx_nt, worst_nt)

    res_bef_v, res_aft_v, t_bef_v, t_aft_v = _time_pair_interleaved(
        _run_e2e_before_with_vienna, _run_e2e_after_with_vienna, warmups=1, trials=max(2, trials)
    )
    mx_v, worst_v = _max_nested_diff(res_bef_v["models"], res_aft_v["models"])
    assert mx_v <= 1e-6, (mx_v, worst_v)

    return {
        "neural_mc64_k4_precomputed_thermo": {
            "before_ms": t_bef_nt["median_ms"],
            "after_ms": t_aft_nt["median_ms"],
            "speedup": float(t_bef_nt["median_ms"] / t_aft_nt["median_ms"]),
            "max_abs_diff": mx_nt,
            "worst_field": worst_nt,
            "trials": t_aft_nt["trials"],
        },
        "full_locus_mc64_k4_including_viennarna": {
            "before_ms": t_bef_v["median_ms"],
            "after_ms": t_aft_v["median_ms"],
            "speedup": float(t_bef_v["median_ms"] / t_aft_v["median_ms"]),
            "max_abs_diff": mx_v,
            "worst_field": worst_v,
            "trials": t_aft_v["trials"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ImmunoASO hot-path benchmark & parity verification.")
    parser.add_argument("--trials", type=int, default=3, help="Measured trials for heavy neural benchmarks.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path.")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ck_u = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
    unified = ImmunoASOUnified(**ck_u["config"]).to(dtype=torch.float32).eval()
    unified.load_state_dict(ck_u["model_state_dict"], strict=True)

    ck_r = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(
        n_rbps=len(ck_r["rbps"]),
        d_model=int(ck_r["d_model"]),
        seq_len=int(ck_r["seq_len"]),
    ).to(dtype=torch.float32).eval()
    rbp.load_state_dict(ck_r["model"], strict=True)

    meta = json.loads(P2_META.read_text(encoding="utf-8"))
    rbp_names = list(meta["rbp_126_names"])
    wb_idx = meta["gtex_tissues"].index("Whole_Blood")
    with h5py.File(P2_H5, "r") as hf:
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).float()
    with torch.no_grad():
        state_a, state_gl = unified.get_gtex_activity(
            gtex_rbp_z[wb_idx : wb_idx + 1],
            torch.tensor([wb_idx], dtype=torch.long),
            use_delta=True,
        )

    tb, _chr_seq, pas_coords, aso_s0, aso_e0, aso_seq = _build_synthetic_locus(seed=42)

    print("[1/6] Benchmarking C++17+OpenMP core kernels...", flush=True)
    core_k = _bench_cpp_core_kernels(args.trials)

    print("[2/6] Benchmarking fused C++17+OpenMP synchronized MC projection + bio...", flush=True)
    sync_mc = _bench_sync_mc_projection(tb, pas_coords, aso_s0, aso_e0, args.trials)

    print("[3/6] Benchmarking ImmunoASOUnified MC=64 M0-M3 competition...", flush=True)
    uni_k = _bench_unified_competition(unified, state_a, state_gl, pas_coords, args.trials)

    print("[4/6] Benchmarking RBPFoundationEncoder1024 MC=64 local-patch + direct-SDPA...", flush=True)
    rbp_k = _bench_rbp_mc64(rbp, tb, pas_coords, aso_s0, aso_e0, args.trials)

    print("[5/6] Benchmarking CisEncoderV2 MC=64 fused readout + local-patch...", flush=True)
    cis_k = _bench_cis_mc64(unified, tb, pas_coords, aso_s0, aso_e0, args.trials)

    print("[6/6] Benchmarking end-to-end evaluate_aso_on_locus (MC=64, K=4)...", flush=True)
    e2e_k = _bench_end_to_end(
        tb, pas_coords, aso_s0, aso_e0, aso_seq, rbp, unified, state_a, state_gl, rbp_names, args.trials
    )

    payload: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cpu_count": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "cpp_accel_loaded": bool(accel.has_cpp_accel()),
            "cpp_lib_name": Path(accel.cpp_lib_path()).name if accel.cpp_lib_path() else "",
            "strict_float32_neural": True,
            "strict_float64_prob_mix": True,
        },
        "cpp_core_kernels": core_k,
        "sync_mc_project_and_bio": sync_mc,
        "unified_mc64_competition": uni_k,
        "rbp_encoder_mc64": rbp_k,
        "cis_encoder_mc64": cis_k,
        "end_to_end_evaluate_aso_on_locus": e2e_k,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, allow_nan=False)
    # Strict RFC-8259 round-trip validation
    json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {x}")))
    args.out.write_text(raw + "\n", encoding="utf-8")

    print("\n=== BENCHMARK SUMMARY ===", flush=True)
    print(f"  bpp_tri_to_unpaired (n=320): {core_k['bpp_tri_to_unpaired_n320_span150']['before_ms']:.3f} -> {core_k['bpp_tri_to_unpaired_n320_span150']['after_ms']:.3f} ms ({core_k['bpp_tri_to_unpaired_n320_span150']['speedup']:.1f}x) diff={core_k['bpp_tri_to_unpaired_n320_span150']['max_abs_diff']:.2e}")
    print(f"  sync_mc_project_and_bio MC=64: {sync_mc['mc64_k4_naff2']['before_ms']:.3f} -> {sync_mc['mc64_k4_naff2']['after_ms']:.3f} ms ({sync_mc['mc64_k4_naff2']['speedup']:.1f}x) diff={sync_mc['mc64_k4_naff2']['max_abs_diff']:.2e}")
    print(f"  sync_mc_project_and_bio MC=256: {sync_mc['mc256_k4_naff2']['before_ms']:.3f} -> {sync_mc['mc256_k4_naff2']['after_ms']:.3f} ms ({sync_mc['mc256_k4_naff2']['speedup']:.1f}x) diff={sync_mc['mc256_k4_naff2']['max_abs_diff']:.2e}")
    print(f"  ImmunoASOUnified M0-M3 MC=64: serial={uni_k['serial_b1_per_mode_ms']:.2f} / pad16={uni_k['pre_opt_batched_pad16_ms']:.2f} -> fast={uni_k['after_unpadded_geo_reuse_ms']:.2f} ms ({uni_k['speedup_vs_serial_b1']:.1f}x vs serial, {uni_k['speedup_vs_batched_pad16']:.1f}x vs pad16) diff={uni_k['max_abs_diff_vs_serial']:.2e}")
    print(f"  RBP Conv stem+down1+down2[0:4] MC=64: {rbp_k['conv_stem_down1_down2_0to3_mc64']['before_ms']:.2f} -> {rbp_k['conv_stem_down1_down2_0to3_mc64']['after_ms']:.2f} ms ({rbp_k['conv_stem_down1_down2_0to3_mc64']['speedup']:.2f}x)")
    print(f"  RBP Full Encoder MC=64 (1 PAS): {rbp_k['full_encoder_mc64_single_pas']['before_ms']:.2f} -> {rbp_k['full_encoder_mc64_single_pas']['after_ms']:.2f} ms ({rbp_k['full_encoder_mc64_single_pas']['speedup']:.2f}x) diff={rbp_k['full_encoder_mc64_single_pas']['max_abs_diff']:.2e}")
    print(f"  CisEncoderV2 MC=64 (encode+cal): {cis_k['before_ms']:.2f} -> {cis_k['after_ms']:.2f} ms ({cis_k['speedup']:.2f}x) diff={cis_k['max_abs_diff']:.2e}")
    print(f"  E2E evaluate_aso_on_locus (no Vienna): {e2e_k['neural_mc64_k4_precomputed_thermo']['before_ms']:.1f} -> {e2e_k['neural_mc64_k4_precomputed_thermo']['after_ms']:.1f} ms ({e2e_k['neural_mc64_k4_precomputed_thermo']['speedup']:.2f}x) diff={e2e_k['neural_mc64_k4_precomputed_thermo']['max_abs_diff']:.2e}")
    print(f"  E2E evaluate_aso_on_locus (full w/ Vienna): {e2e_k['full_locus_mc64_k4_including_viennarna']['before_ms']:.1f} -> {e2e_k['full_locus_mc64_k4_including_viennarna']['after_ms']:.1f} ms ({e2e_k['full_locus_mc64_k4_including_viennarna']['speedup']:.2f}x) diff={e2e_k['full_locus_mc64_k4_including_viennarna']['max_abs_diff']:.2e}")
    print(f"Wrote strict RFC-8259 JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
