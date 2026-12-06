#!/usr/bin/env python3
"""
Diagnostic Gate P0-A: Zero-Training MC Simulator & RBP Path Isolation
=====================================================================
Strict zero-leakage diagnostic on non-embargo chr18-19 dev multi-PAS loci
(`locus_split == 1` in `phase2_endogenous_loci.h5`). Never accesses chr20-22
(`locus_split == 2`) or `literature_apa_aso_benchmark.csv`, and performs zero
training or checkpoint modification.

Experiments:
  0. WT = no-op sanity test (`theta = 0` and zero-length occlusion) verifying
     max absolute deviation < 1e-6 across term1, term2, term3, logits, d_t, PAU, WUI.
  1. MC Convergence & Simulator Approximation Audit (`MC = 16` vs `64` vs `256`
     at `theta = 1.0` and `theta = 0.7`, plus full-precision float64 vs 4-decimal
     rounding):
       - Legacy mode (exact `aso_operator.py` unsynchronized `k*997` + separate
         window seed offsets, pre-nonlinear averaging before `term2_geo` and softmax).
       - Synchronized pre-nonlinear-mean mode (isolating pure Jensen's inequality
         and feature-space `(1-theta)` blending bias).
       - Synchronized probability-space mode (single genomic substitution draw per
         MC step sliced consistently across all PAS 205-nt / 1024-nt / bio windows,
         full model per draw, expectation in probability space).
  2. 4-Way RBP Perturbation Path Isolation & Motif-Creation Audit (`MC = 64`
     synchronized draws fixed across 5+1 forward configurations):
       - `M2_cis_bio_only`: cis & bio perturbed, RBP fixed at WT everywhere.
       - `M3_phi_only`: RBP updated ONLY in explicit Phi/term3 (`term3_base` +
         `term3_state`), `term2_geo` fixed at WT RBP.
       - `M3_geo_only`: RBP updated ONLY in `term2_geo`, `term3` fixed at WT RBP.
       - `M3_both_current`: RBP updated in BOTH `term2_geo` and `term3` (Config A).
       - `M3_monotonic_evict_phi_only`: `min(rbp_wt, rbp_rand)` applied ONLY to Phi/term3.
       - `M3_monotonic_evict_both`: `min(rbp_wt, rbp_rand)` applied to both geo and Phi.
     Plus 126-channel motif-creation audit and `target_logit_drop` vs competitive
     log-odds drop `delta_d_t` vs `target_pau_drop` stability across K = 2..8.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

warnings.filterwarnings(
    "ignore",
    message="enable_nested_tensor is True, but self.use_nested_tensor is False",
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.accel import (
    compute_pas_bio_batch,
    compute_pas_geo_exact,
    seqs_to_onehot_ncl_batch,
)
from immunoaso.models.aso_operator import (
    extract_1024_from_twobit,
    map_genomic_span_to_1024,
)
from immunoaso.models.causal_apa_v2 import ImmunoASOUnified
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024
from immunoaso.twobit import open_twobit

HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
P2_H5 = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_meta.json"
EXCLUSIONS_JSON = ROOT / "data" / "causal_v2" / "zero_leakage_exclusions.json"
CKPT_UNIFIED = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
DEFAULT_OUT_JSON = ROOT / "results" / "p0_diagnostics" / "p0a_mc_rbp_paths.json"

_DNA_ALPHABET = np.array(["A", "C", "G", "T"], dtype="<U1")
_BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3}

# Three deterministic 20-nt synthetic steric occlusions relative to target PAS CSE
# (index 70 in 205-nt / `anchor_70` in 1024-nt, strand-aware).
OCCLUSION_SPECS: list[tuple[str, int, int]] = [
    ("upstream_use", -30, -10),
    ("cse_core", 0, 20),
    ("cleavage_dse", 15, 35),
]

# Worker-local globals (populated once per spawned process)
_W_UNIFIED: ImmunoASOUnified | None = None
_W_RBP: RBPFoundationEncoder1024 | None = None
_W_STATE_A: torch.Tensor | None = None
_W_STATE_GL: torch.Tensor | None = None
_W_RBP_NAMES: list[str] | None = None


def _init_worker(state_tissue: str) -> None:
    """Initialize frozen IEEE float32 models inside a CPU worker process."""
    global _W_UNIFIED, _W_RBP, _W_STATE_A, _W_STATE_GL, _W_RBP_NAMES
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ck_u = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
    unified = ImmunoASOUnified(**ck_u["config"]).to(dtype=torch.float32).eval()
    unified.load_state_dict(ck_u["model_state_dict"], strict=True)
    assert unified.use_h1kb is False

    ck_r = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(
        n_rbps=len(ck_r["rbps"]),
        d_model=int(ck_r["d_model"]),
        seq_len=int(ck_r["seq_len"]),
    ).to(dtype=torch.float32).eval()
    rbp.load_state_dict(ck_r["model"], strict=True)

    meta = json.loads(P2_META.read_text(encoding="utf-8"))
    with h5py.File(P2_H5, "r") as hf:
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).float()
    g_t2i = {t: i for i, t in enumerate(meta["gtex_tissues"])}
    t_idx = g_t2i[state_tissue]
    with torch.inference_mode():
        a_st, gl_st = unified.get_gtex_activity(
            gtex_rbp_z[t_idx : t_idx + 1],
            torch.tensor([t_idx], dtype=torch.long),
            use_delta=True,
        )

    _W_UNIFIED = unified
    _W_RBP = rbp
    _W_STATE_A = a_st.float()
    _W_STATE_GL = gl_st.float()
    _W_RBP_NAMES = list(meta["rbp_126_names"])


def _softmax_f64_batch(logits: np.ndarray) -> np.ndarray:
    """Strict IEEE float64 softmax over the last axis `(..., K)`."""
    x = np.asarray(logits, dtype=np.float64)
    xm = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _competitive_log_odds_f64(logits: np.ndarray, target_idx: int) -> np.ndarray:
    """Exact competitive log-odds `d_t = s_t - logsumexp_{j != t} s_j` in float64."""
    x = np.asarray(logits, dtype=np.float64)
    K = x.shape[-1]
    assert K >= 2
    other_mask = np.ones(K, dtype=bool)
    other_mask[target_idx] = False
    other = x[..., other_mask]
    m = np.max(other, axis=-1)
    lse_other = m + np.log(np.sum(np.exp(other - m[..., None]), axis=-1))
    return x[..., target_idx] - lse_other


def _prob_to_log_odds_f64(p: np.ndarray | float) -> np.ndarray | float:
    """Exact float64 logit `log(p / (1 - p))` clamped safely away from 0/1."""
    arr = np.asarray(p, dtype=np.float64)
    cl = np.clip(arr, 1e-15, 1.0 - 1e-15)
    out = np.log(cl / (1.0 - cl))
    return float(out) if np.ndim(p) == 0 else out


def _precompute_rbp_wt_cache(
    rbp: RBPFoundationEncoder1024,
    x_wt_nlc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Precompute WT intermediate Conv1d feature maps `(h_d1_wt, h_d20_wt, h_d21_wt)`
    and WT `(rloc_wt, rwid_wt)` for a single 1024-nt sequence `(1, 1024, 4)`.
    """
    with torch.inference_mode():
        h_stem = rbp.stem(x_wt_nlc.transpose(1, 2).contiguous())
        h_d1 = rbp.down1(h_stem)
        h_d20 = rbp.down2[2](rbp.down2[1](rbp.down2[0](h_d1)))
        h_d21 = rbp.down2[3](h_d20)
        h = rbp.down2[5](rbp.down2[4](h_d21)) + rbp.pos_emb
        h = rbp.transformer(rbp.pre_tf_norm(h.transpose(1, 2)))
        up_far = h[:, :96, :].mean(dim=1)
        core = h[:, 96:160, :].mean(dim=1)
        dn_far = h[:, 160:, :].mean(dim=1)
        feat = rbp.norm(torch.cat([up_far, core, dn_far, h.mean(dim=1), h.max(dim=1).values], dim=-1))
        rl = torch.sigmoid(rbp.head_local(feat)).float()
        rw = torch.sigmoid(rbp.head_wide(feat)).float()
    return h_d1, h_d20, h_d21, rl[0], rw[0]


def _run_rbp_exact_local_patch(
    rbp: RBPFoundationEncoder1024,
    h_d1_wt: torch.Tensor,
    h_d20_wt: torch.Tensor,
    h_d21_wt: torch.Tensor,
    x_mc_nlc: torch.Tensor,
    a: int,
    b: int,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact IEEE float32 RBP forward reusing untouched WT Conv1d activations outside the
    exact receptive-field halo of perturbed span `[a, b)` through `stem + down1 + down2[0:4]`,
    followed by full `down2[4:6] + transformer + heads`. Verified max_abs_diff < 3e-7.
    """
    N = x_mc_nlc.size(0)
    # Exact dirty intervals and conservative halos (verified at all boundaries):
    # stem: conv(k=9,r=4) + DilatedResBlock(k=7,d=1, 2 convs -> r=6) => r=10 in 1024-space
    # down1: conv(k=5,s=2,p=2) + d=1(r=6) + d=2(r=12) => r=18 in 512-space
    d1_lo = max(0, (a - 12) // 2 - 18)
    d1_hi = min(512, (b + 13) // 2 + 18)
    in_lo_512 = max(0, d1_lo - 26)
    in_hi_512 = min(512, d1_hi + 26)

    # down2[0:3]: conv(k=5,s=2,p=2) => out i reads [2i-2..2i+2] in 512-space
    d20_lo = max(0, (d1_lo - 2) // 2)
    d20_hi = min(256, (d1_hi + 3) // 2)
    p20_lo = max(0, d20_lo - 2)
    p20_hi = min(256, d20_hi + 2)

    # down2[3]: DilatedResBlock(k=7, d=4, 2 convs -> r=24 in 256-space)
    d21_lo = max(0, d20_lo - 24)
    d21_hi = min(256, d20_hi + 24)
    p21_lo = max(0, d21_lo - 24)
    p21_hi = min(256, d21_hi + 24)

    rl_chunks, rw_chunks = [], []
    with torch.inference_mode():
        for i0 in range(0, N, chunk_size):
            xb = x_mc_nlc[i0 : i0 + chunk_size]
            B = xb.size(0)
            sub_x = xb[:, 2 * in_lo_512 : 2 * in_hi_512, :].transpose(1, 2).contiguous()
            sub_d1 = rbp.down1(rbp.stem(sub_x))
            h_d1 = h_d1_wt.expand(B, -1, -1).clone()
            h_d1[:, :, d1_lo:d1_hi] = sub_d1[:, :, d1_lo - in_lo_512 : d1_hi - in_lo_512]

            sub_d20 = rbp.down2[2](rbp.down2[1](rbp.down2[0](h_d1[:, :, 2 * p20_lo : 2 * p20_hi])))
            h_d20 = h_d20_wt.expand(B, -1, -1).clone()
            h_d20[:, :, d20_lo:d20_hi] = sub_d20[:, :, d20_lo - p20_lo : d20_hi - p20_lo]

            sub_d21 = rbp.down2[3](h_d20[:, :, p21_lo:p21_hi])
            h_d21 = h_d21_wt.expand(B, -1, -1).clone()
            h_d21[:, :, d21_lo:d21_hi] = sub_d21[:, :, d21_lo - p21_lo : d21_hi - p21_lo]

            h = rbp.down2[5](rbp.down2[4](h_d21)) + rbp.pos_emb
            h = rbp.transformer(rbp.pre_tf_norm(h.transpose(1, 2)))
            up_far = h[:, :96, :].mean(dim=1)
            core = h[:, 96:160, :].mean(dim=1)
            dn_far = h[:, 160:, :].mean(dim=1)
            feat = rbp.norm(torch.cat([up_far, core, dn_far, h.mean(dim=1), h.max(dim=1).values], dim=-1))
            rl_chunks.append(torch.sigmoid(rbp.head_local(feat)).float())
            rw_chunks.append(torch.sigmoid(rbp.head_wide(feat)).float())
    return torch.cat(rl_chunks, dim=0), torch.cat(rw_chunks, dim=0)


def _pad_batch_16(t: torch.Tensor, K: int) -> torch.Tensor:
    """Pad batch tensor `(B, K)` or `(B, K, D)` along axis 1 to `16`."""
    pad_k = 16 - K
    if pad_k == 0:
        return t
    if t.ndim == 2:
        return F.pad(t, (0, pad_k))
    if t.ndim == 3:
        return F.pad(t, (0, 0, 0, pad_k))
    raise ValueError(f"Unsupported tensor rank: {t.ndim}")


def forward_unified_split_rbp_batch(
    model: ImmunoASOUnified,
    f_cis: torch.Tensor,          # (B, K)
    f_cis_band: torch.Tensor,     # (B, K)
    geo: torch.Tensor,            # (B, K, 9)
    bio: torch.Tensor,            # (B, K, 8)
    rbp_loc_geo: torch.Tensor,    # (B, K, 126)
    rbp_wid_geo: torch.Tensor,    # (B, K, 126)
    rbp_loc_phi: torch.Tensor,    # (B, K, 126)
    rbp_wid_phi: torch.Tensor,    # (B, K, 126)
    pas_coords: torch.Tensor,     # (B, K) int64
    wui_weights: torch.Tensor,    # (B, K) float32
    a_state: torch.Tensor,        # (1, 126)
    gl_state: torch.Tensor,       # (1,)
) -> dict[str, np.ndarray]:
    """
    Batched strict-float32 forward through `ImmunoASOUnified` with cleanly separated
    RBP inputs for `term2_geo` vs `Phi / term3`, followed by strict-float64 softmax.
    """
    B, K = f_cis.shape
    vm16 = torch.zeros((B, 16), dtype=torch.bool)
    vm16[:, :K] = True
    fc16 = _pad_batch_16(f_cis.float(), K)
    fcb16 = _pad_batch_16(f_cis_band.float(), K)
    geo16 = _pad_batch_16(geo.float(), K)
    bio16 = _pad_batch_16(bio.float(), K)
    coords16 = _pad_batch_16(pas_coords.long(), K)
    ww16 = _pad_batch_16(wui_weights.float(), K)
    a_b = a_state.float().expand(B, -1)
    gl_b = gl_state.float().expand(B)

    same_rbp = (rbp_loc_geo.data_ptr() == rbp_loc_phi.data_ptr()) and (
        rbp_wid_geo.data_ptr() == rbp_wid_phi.data_ptr()
    )
    with torch.inference_mode():
        base_geo = model.compute_locus_base_terms(
            fc16,
            fcb16,
            geo16,
            bio16,
            None,
            _pad_batch_16(rbp_loc_geo.float(), K),
            _pad_batch_16(rbp_wid_geo.float(), K),
            coords16,
            vm16,
        )
        if same_rbp:
            base = base_geo
        else:
            base_phi = model.compute_locus_base_terms(
                fc16,
                fcb16,
                geo16,
                bio16,
                None,
                _pad_batch_16(rbp_loc_phi.float(), K),
                _pad_batch_16(rbp_wid_phi.float(), K),
                coords16,
                vm16,
            )
            base = {
                "term1_cis": base_geo["term1_cis"],
                "term2_geo": base_geo["term2_geo"],
                "term3_base": base_phi["term3_base"],
                "phi_rbp": base_phi["phi_rbp"],
                "rel_pos": base_geo["rel_pos"],
            }
        out = model.compose_state_logits(base, vm16, ww16, a_b, gl_b)

    t1 = base["term1_cis"][:, :K].cpu().numpy().astype(np.float64)
    t2 = base["term2_geo"][:, :K].cpu().numpy().astype(np.float64)
    t3b = base["term3_base"][:, :K].cpu().numpy().astype(np.float64)
    t3s = out["term3_state"][:, :K].cpu().numpy().astype(np.float64)
    logits = out["logits"][:, :K].cpu().numpy().astype(np.float64)
    probs = _softmax_f64_batch(logits)
    ww_np = wui_weights[0, :K].cpu().numpy().astype(np.float64)
    wui = np.sum(probs * ww_np[None, :], axis=-1)
    return {
        "term1_cis": t1,
        "term2_geo": t2,
        "term3_base": t3b,
        "term3_state": t3s,
        "logits": logits,
        "probs": probs,
        "wui": wui,
    }


def _genomic_span_for_occlusion(
    strand: str,
    cs_1based: int,
    anchor_70: int,
    rel_s: int,
    rel_e: int,
) -> tuple[int, int]:
    """Map sense-relative `[rel_s, rel_e)` around target PAS CSE (`anchor_70`) to 0-based `[aso_s0, aso_e0)`."""
    cs0 = cs_1based - 1
    a_t = anchor_70 + rel_s
    b_t = anchor_70 + rel_e
    if strand == "+":
        aso_s0 = (cs0 - 512) + a_t
        aso_e0 = (cs0 - 512) + b_t
    else:
        w_hi = cs0 + 513
        aso_s0 = w_hi - b_t
        aso_e0 = w_hi - a_t
    assert aso_e0 - aso_s0 == (rel_e - rel_s)
    rt = map_genomic_span_to_1024(strand, cs_1based, aso_s0, aso_e0)
    assert rt == (a_t, b_t), f"Round-trip mismatch: {rt} vs {(a_t, b_t)}"
    return aso_s0, aso_e0


def _slice_genomic_draws_into_pas(
    strand: str,
    cs_1based: int,
    aso_s0: int,
    aso_e0: int,
    rand_genomic: np.ndarray,  # (M, L_span) int in 0..3 on genomic '+' strand
) -> tuple[tuple[int, int] | None, np.ndarray | None]:
    """
    Project genomic `+`-strand substitution draws `rand_genomic` into PAS sense coordinates.
    Returns `(span_1024, sense_bases)` where `sense_bases` has shape `(M, b - a)` in `{0,1,2,3}`.
    """
    sp = map_genomic_span_to_1024(strand, cs_1based, aso_s0, aso_e0)
    if sp is None:
        return None, None
    a, b = sp
    cs0 = cs_1based - 1
    idx_sense = np.arange(a, b, dtype=np.int64)
    if strand == "+":
        w0 = cs0 - 512
        g0 = w0 + idx_sense
        offs = g0 - aso_s0
        sense_bases = rand_genomic[:, offs]
    else:
        w_hi = cs0 + 513
        g0 = (w_hi - 1) - idx_sense
        offs = g0 - aso_s0
        sense_bases = 3 - rand_genomic[:, offs]
    return (a, b), sense_bases


def _build_mc_1024_and_strings(
    wt_oh_ncl: np.ndarray,  # (4, 1024) float32
    wt_seq: str,
    a: int,
    b: int,
    sense_bases: np.ndarray,  # (M, b - a) int in 0..3
) -> tuple[torch.Tensor, list[str]]:
    """Construct `(M, 1024, 4)` float32 tensor and matching ASCII DNA strings."""
    M = sense_bases.shape[0]
    pos_idx = np.arange(a, b, dtype=np.int64)
    batch_ncl = np.repeat(wt_oh_ncl[None, :, :], M, axis=0)
    batch_ncl[:, :, pos_idx] = 0.0
    rows = np.arange(M)[:, None]
    batch_ncl[rows, sense_bases, pos_idx[None, :]] = 1.0
    x_nlc = torch.from_numpy(batch_ncl).permute(0, 2, 1).contiguous()

    prefix = wt_seq[:a]
    suffix = wt_seq[b:]
    sub_chars = _DNA_ALPHABET[sense_bases]
    seqs = [prefix + "".join(sub_chars[m].tolist()) + suffix for m in range(M)]
    return x_nlc, seqs


def _eval_screening_chunk(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker function: compute baseline WT PAU & occlusion overlap counts for screening loci."""
    assert _W_UNIFIED is not None and _W_RBP is not None
    assert _W_STATE_A is not None and _W_STATE_GL is not None

    # Batch all PASs across tasks in this chunk for fast backbone forward
    all_1024 = np.concatenate([t["p1024_u8"] for t in tasks], axis=0)
    all_205 = np.concatenate([t["p205_u8"] for t in tasks], axis=0)
    n_pas = all_1024.shape[0]

    fc_l, fcb_l, rl_l, rw_l = [], [], [], []
    with torch.inference_mode():
        for i0 in range(0, n_pas, 64):
            u2 = torch.from_numpy(all_205[i0 : i0 + 64]).long()
            oh2 = F.one_hot(u2.clamp(0, 4), num_classes=5)[..., :4].permute(0, 2, 1).contiguous().float()
            fc_, fcb_ = _W_UNIFIED.encode_cis_205(oh2)
            fc_l.append(fc_)
            fcb_l.append(fcb_)

            u1 = torch.from_numpy(all_1024[i0 : i0 + 64]).long()
            oh1 = F.one_hot(u1.clamp(0, 4), num_classes=5)[..., :4].float()
            _, rl_, rw_ = _W_RBP.extract_embedding(oh1)
            rl_l.append(rl_.float())
            rw_l.append(rw_.float())
    fc_all = torch.cat(fc_l, dim=0)
    fcb_all = torch.cat(fcb_l, dim=0)
    rl_all = torch.cat(rl_l, dim=0)
    rw_all = torch.cat(rw_l, dim=0)

    lut = np.array(["A", "C", "G", "T", "N"])
    results: list[dict[str, Any]] = []
    cur = 0
    for t in tasks:
        K = int(t["K"])
        o0, o1 = cur, cur + K
        cur = o1
        c_list = t["pas_coords"]
        sd = t["strand"]
        res = forward_unified_split_rbp_batch(
            _W_UNIFIED,
            fc_all[o0:o1].unsqueeze(0),
            fcb_all[o0:o1].unsqueeze(0),
            torch.from_numpy(t["geo"]).unsqueeze(0),
            torch.from_numpy(t["bio"]).unsqueeze(0),
            rl_all[o0:o1].unsqueeze(0),
            rw_all[o0:o1].unsqueeze(0),
            rl_all[o0:o1].unsqueeze(0),
            rw_all[o0:o1].unsqueeze(0),
            torch.tensor([c_list], dtype=torch.int64),
            torch.from_numpy(t["wui_w"]).unsqueeze(0),
            _W_STATE_A,
            _W_STATE_GL,
        )
        probs = res["probs"][0]
        in_rng = [k for k in range(K) if 0.15 <= probs[k] <= 0.85]
        if not in_rng:
            continue
        t_idx = max(in_rng, key=lambda k: float(probs[k]))
        seqs1024 = ["".join(lut[all_1024[o0 + k]].tolist()) for k in range(K)]
        _, ancs = compute_pas_bio_batch(seqs1024)
        anc_t = int(ancs[t_idx])
        aff_counts = []
        for _, rel_s, rel_e in OCCLUSION_SPECS:
            gs, ge = _genomic_span_for_occlusion(sd, c_list[t_idx], anc_t, rel_s, rel_e)
            n_aff = sum(
                1 for k in range(K) if map_genomic_span_to_1024(sd, c_list[k], gs, ge) is not None
            )
            aff_counts.append(int(n_aff))
        results.append(
            {
                "locus_idx": int(t["locus_idx"]),
                "ensg": t["ensg"],
                "symbol": t["symbol"],
                "chrom": t["chrom"],
                "strand": sd,
                "K": K,
                "target_pas_idx": int(t_idx),
                "wt_pau_target": float(probs[t_idx]),
                "wt_wui": float(res["wui"][0]),
                "aff1024_per_occ": aff_counts,
                "total_aff1024_pairs": int(sum(aff_counts)),
            }
        )
    return results


def _eval_one_locus_worker(job: dict[str, Any]) -> dict[str, Any]:
    """
    Execute all P0-A diagnostics on ONE dev locus (WT no-op check, Experiment 1
    MC convergence + Legacy vs Synchronized audit, Experiment 2 4-way/6-config
    RBP path isolation + motif-creation audit).
    """
    assert _W_UNIFIED is not None and _W_RBP is not None
    assert _W_STATE_A is not None and _W_STATE_GL is not None
    assert _W_RBP_NAMES is not None

    t_start = time.time()
    unified = _W_UNIFIED
    rbp = _W_RBP
    a_st = _W_STATE_A
    gl_st = _W_STATE_GL

    locus_idx = int(job["locus_idx"])
    K = int(job["K"])
    t_idx = int(job["target_pas_idx"])
    strand = str(job["strand"])
    pas_coords = [int(c) for c in job["pas_coords"]]
    seqs1024: list[str] = job["seqs1024"]
    seqs205: list[str] = job["seqs205"]
    anchors70: list[int] = [int(a) for a in job["anchors70"]]
    geo_np = np.asarray(job["geo"], dtype=np.float32)
    bio_wt_np = np.asarray(job["bio_wt"], dtype=np.float32)
    wui_w_np = np.asarray(job["wui_w"], dtype=np.float32)
    mc_sync_max = int(job["mc_sync_max"])      # 64 or 256
    run_full_legacy = bool(job["run_full_legacy"])
    mc_seed = int(job["mc_seed"])

    oh205_wt_np = seqs_to_onehot_ncl_batch(seqs205)    # (K, 4, 205)
    oh1024_wt_np = seqs_to_onehot_ncl_batch(seqs1024)  # (K, 4, 1024)
    x205_wt = torch.from_numpy(oh205_wt_np)
    x1024_wt_nlc = torch.from_numpy(oh1024_wt_np).permute(0, 2, 1).contiguous()

    # Precompute WT backbone features and per-PAS Conv1d local-patch caches
    with torch.inference_mode():
        fc_wt, fcb_wt = unified.encode_cis_205(x205_wt)
        fc_wt = fc_wt.float()
        fcb_wt = fcb_wt.float()

    h_d1_cache, h_d20_cache, h_d21_cache = [], [], []
    rloc_wt_l, rwid_wt_l = [], []
    for k in range(K):
        hd1, hd20, hd21, rl_k, rw_k = _precompute_rbp_wt_cache(rbp, x1024_wt_nlc[k : k + 1])
        h_d1_cache.append(hd1)
        h_d20_cache.append(hd20)
        h_d21_cache.append(hd21)
        rloc_wt_l.append(rl_k)
        rwid_wt_l.append(rw_k)
    rloc_wt = torch.stack(rloc_wt_l, dim=0)  # (K, 126)
    rwid_wt = torch.stack(rwid_wt_l, dim=0)  # (K, 126)

    geo_t1 = torch.from_numpy(geo_np).unsqueeze(0)
    bio_wt_t1 = torch.from_numpy(bio_wt_np).unsqueeze(0)
    coords_t1 = torch.tensor([pas_coords], dtype=torch.int64)
    ww_t1 = torch.from_numpy(wui_w_np).unsqueeze(0)

    # Exact WT forward (reference)
    wt_out = forward_unified_split_rbp_batch(
        unified,
        fc_wt.unsqueeze(0),
        fcb_wt.unsqueeze(0),
        geo_t1,
        bio_wt_t1,
        rloc_wt.unsqueeze(0),
        rwid_wt.unsqueeze(0),
        rloc_wt.unsqueeze(0),
        rwid_wt.unsqueeze(0),
        coords_t1,
        ww_t1,
        a_st,
        gl_st,
    )
    wt_p = wt_out["probs"][0]
    wt_s = wt_out["logits"][0]
    wt_wui = float(wt_out["wui"][0])
    wt_dt = float(_competitive_log_odds_f64(wt_s, t_idx))
    wt_p_t = float(wt_p[t_idx])

    # ---- Sanity Check 0: WT = no-op (theta = 0 AND zero-length occlusion) ----
    # (a) Zero-length occlusion path (no affected PASs -> identical inputs to forward)
    noop_zero_len = forward_unified_split_rbp_batch(
        unified,
        fc_wt.clone().unsqueeze(0),
        fcb_wt.clone().unsqueeze(0),
        geo_t1,
        torch.from_numpy(bio_wt_np.copy()).unsqueeze(0),
        rloc_wt.clone().unsqueeze(0),
        rwid_wt.clone().unsqueeze(0),
        rloc_wt.clone().unsqueeze(0),
        rwid_wt.clone().unsqueeze(0),
        coords_t1,
        ww_t1,
        a_st,
        gl_st,
    )
    noop_max_dev = 0.0
    for key in ("term1_cis", "term2_geo", "term3_base", "term3_state", "logits", "probs", "wui"):
        dev = float(np.max(np.abs(noop_zero_len[key] - wt_out[key])))
        noop_max_dev = max(noop_max_dev, dev)
    noop_dt_dev = abs(float(_competitive_log_odds_f64(noop_zero_len["logits"][0], t_idx)) - wt_dt)
    noop_max_dev = max(noop_max_dev, noop_dt_dev)

    # Verify theta = 0 linear mixing in both feature space and probability space
    # (checked directly on the first occlusion below as well!)
    occlusions_out: list[dict[str, Any]] = []
    wt_genomic_occs: list[str] = job["wt_genomic_occs"]

    for occ_i, (occ_name, rel_s, rel_e) in enumerate(OCCLUSION_SPECS):
        aso_s0, aso_e0 = _genomic_span_for_occlusion(
            strand, pas_coords[t_idx], anchors70[t_idx], rel_s, rel_e
        )
        L_span = aso_e0 - aso_s0
        assert L_span == 20

        # Verify strand-aware genomic->sense projection round-trips WT sequence bit-for-bit!
        wt_g_str = wt_genomic_occs[occ_i]
        assert len(wt_g_str) == L_span
        wt_g_arr = np.array([[_BASE_TO_INT[ch] for ch in wt_g_str]], dtype=np.int64)
        for k in range(K):
            sp_chk, sb_chk = _slice_genomic_draws_into_pas(strand, pas_coords[k], aso_s0, aso_e0, wt_g_arr)
            if sp_chk is not None and sb_chk is not None:
                a_c, b_c = sp_chk
                recon = "".join(_DNA_ALPHABET[sb_chk[0]].tolist())
                assert recon == seqs1024[k][a_c:b_c], (
                    f"Strand projection mismatch locus={locus_idx} k={k} strand={strand}: "
                    f"{recon} != {seqs1024[k][a_c:b_c]}"
                )

        # ---- Draw synchronized genomic random substitutions ONCE ----
        sync_seed = 100000 + locus_idx * 31 + occ_i
        rng_sync = np.random.default_rng(sync_seed)
        rand_genomic = rng_sync.integers(0, 4, size=(mc_sync_max, L_span))

        # Per-draw feature arrays across M = mc_sync_max draws
        fc_sync = fc_wt.unsqueeze(0).repeat(mc_sync_max, 1)             # (M, K)
        fcb_sync = fcb_wt.unsqueeze(0).repeat(mc_sync_max, 1)           # (M, K)
        bio_sync = np.repeat(bio_wt_np[None, :, :], mc_sync_max, axis=0)  # (M, K, 8)
        rloc_sync = rloc_wt.unsqueeze(0).repeat(mc_sync_max, 1, 1)      # (M, K, 126)
        rwid_sync = rwid_wt.unsqueeze(0).repeat(mc_sync_max, 1, 1)      # (M, K, 126)

        aff1024: list[int] = []
        aff205: list[int] = []
        spans1024_map: dict[int, tuple[int, int]] = {}
        spans205_map: dict[int, tuple[int, int]] = {}

        for k in range(K):
            sp1024, sense_b = _slice_genomic_draws_into_pas(
                strand, pas_coords[k], aso_s0, aso_e0, rand_genomic
            )
            if sp1024 is None or sense_b is None:
                continue
            a1024, b1024 = sp1024
            aff1024.append(k)
            spans1024_map[k] = (a1024, b1024)

            x1024_k_nlc, seqs1024_k = _build_mc_1024_and_strings(
                oh1024_wt_np[k], seqs1024[k], a1024, b1024, sense_b
            )
            bio_k, _ = compute_pas_bio_batch(seqs1024_k)
            bio_sync[:, k, :] = bio_k

            rl_k, rw_k = _run_rbp_exact_local_patch(
                rbp,
                h_d1_cache[k],
                h_d20_cache[k],
                h_d21_cache[k],
                x1024_k_nlc,
                a1024,
                b1024,
            )
            rloc_sync[:, k, :] = rl_k
            rwid_sync[:, k, :] = rw_k

            # Slice PAS k's 205-nt window DIRECTLY from the exact same mutated 1024-nt draws!
            anc_k = anchors70[k]
            a205 = max(0, a1024 - (anc_k - 70))
            b205 = min(205, b1024 - (anc_k - 70))
            if b205 > a205:
                aff205.append(k)
                spans205_map[k] = (a205, b205)
                seqs205_k = [s[anc_k - 70 : anc_k + 135] for s in seqs1024_k]
                oh205_k = torch.from_numpy(seqs_to_onehot_ncl_batch(seqs205_k))
                fc_chunks, fcb_chunks = [], []
                with torch.inference_mode():
                    for i0 in range(0, mc_sync_max, 64):
                        fc_, fcb_ = unified.encode_cis_205(oh205_k[i0 : i0 + 64])
                        fc_chunks.append(fc_.float())
                        fcb_chunks.append(fcb_.float())
                fc_sync[:, k] = torch.cat(fc_chunks, dim=0)
                fcb_sync[:, k] = torch.cat(fcb_chunks, dim=0)

        assert t_idx in aff1024 and t_idx in aff205
        assert spans205_map[t_idx] == (70 + rel_s, 70 + rel_e)

        # ---- Run full model per synchronized draw m = 0..mc_sync_max-1 (Config A / M3_both) ----
        geo_m = geo_t1.expand(mc_sync_max, -1, -1)
        coords_m = coords_t1.expand(mc_sync_max, -1)
        ww_m = ww_t1.expand(mc_sync_max, -1)
        bio_sync_t = torch.from_numpy(bio_sync)

        sync_draws = forward_unified_split_rbp_batch(
            unified,
            fc_sync,
            fcb_sync,
            geo_m,
            bio_sync_t,
            rloc_sync,
            rwid_sync,
            rloc_sync,
            rwid_sync,
            coords_m,
            ww_m,
            a_st,
            gl_st,
        )
        sync_dt_draws = _competitive_log_odds_f64(sync_draws["logits"], t_idx)

        # Verify theta = 0 no-op on first occlusion using actual MC draw arrays!
        if occ_i == 0:
            p_th0 = (1.0 - 0.0) * wt_p + 0.0 * sync_draws["probs"][:16].mean(axis=0)
            w_th0 = float(np.dot(p_th0, wui_w_np.astype(np.float64)))
            noop_max_dev = max(noop_max_dev, float(np.max(np.abs(p_th0 - wt_p))), abs(w_th0 - wt_wui))
            # Also feature-space theta=0 blend
            f0_out = forward_unified_split_rbp_batch(
                unified,
                ((1.0 - 0.0) * fc_wt + 0.0 * fc_sync[:16].mean(dim=0)).unsqueeze(0),
                ((1.0 - 0.0) * fcb_wt + 0.0 * fcb_sync[:16].mean(dim=0)).unsqueeze(0),
                geo_t1,
                torch.from_numpy(((1.0 - 0.0) * bio_wt_np + 0.0 * bio_sync[:16].mean(axis=0)).astype(np.float32)).unsqueeze(0),
                ((1.0 - 0.0) * rloc_wt + 0.0 * rloc_sync[:16].mean(dim=0)).unsqueeze(0),
                ((1.0 - 0.0) * rwid_wt + 0.0 * rwid_sync[:16].mean(dim=0)).unsqueeze(0),
                ((1.0 - 0.0) * rloc_wt + 0.0 * rloc_sync[:16].mean(dim=0)).unsqueeze(0),
                ((1.0 - 0.0) * rwid_wt + 0.0 * rwid_sync[:16].mean(dim=0)).unsqueeze(0),
                coords_t1,
                ww_t1,
                a_st,
                gl_st,
            )
            for key in ("term1_cis", "term2_geo", "term3_base", "term3_state", "logits", "probs", "wui"):
                noop_max_dev = max(noop_max_dev, float(np.max(np.abs(f0_out[key] - wt_out[key]))))

        # Helper to summarize Synchronized probability-space expectation at given MC & theta
        def _summarize_sync_prob(mc_n: int, theta: float) -> dict[str, float]:
            p_occ = sync_draws["probs"][:mc_n].mean(axis=0)
            p_obs = (1.0 - theta) * wt_p + theta * p_occ
            w_obs = float(np.dot(p_obs, wui_w_np.astype(np.float64)))
            p_t = float(p_obs[t_idx])
            dt_eff = float(_prob_to_log_odds_f64(p_t))
            dt_draw_mean = (1.0 - theta) * wt_dt + theta * float(sync_dt_draws[:mc_n].mean())
            s_t_mean = (1.0 - theta) * float(wt_s[t_idx]) + theta * float(sync_draws["logits"][:mc_n, t_idx].mean())
            # 4-decimal rounded equivalents (matching current aso_operator.py reporting)
            w_obs_r4 = round(w_obs, 4)
            wt_wui_r4 = round(wt_wui, 4)
            dwui_r4_diff = round(w_obs - wt_wui, 4)
            dwui_r4_sub = round(w_obs_r4 - wt_wui_r4, 4)
            pdrop_r4 = round(wt_p_t - p_t, 4)
            return {
                "aso_target_pau": p_t,
                "target_pau_drop": wt_p_t - p_t,
                "target_logit_drop": float(wt_s[t_idx]) - s_t_mean,
                "aso_d_t_eff": dt_eff,
                "delta_d_t_eff": wt_dt - dt_eff,
                "delta_d_t_draw_mean": wt_dt - dt_draw_mean,
                "aso_wui": w_obs,
                "delta_wui": w_obs - wt_wui,
                "delta_wui_round4": dwui_r4_diff,
                "delta_wui_round4_from_rounded": dwui_r4_sub,
                "target_pau_drop_round4": pdrop_r4,
            }

        # Helper to summarize Pre-Nonlinear-Mean (given averaged features at MC and theta)
        def _summarize_pre_nonlinear(
            fc_mean: torch.Tensor,
            fcb_mean: torch.Tensor,
            bio_mean: np.ndarray,
            rloc_mean: torch.Tensor,
            rwid_mean: torch.Tensor,
            theta: float,
        ) -> dict[str, float]:
            fc_th = (1.0 - theta) * fc_wt + theta * fc_mean
            fcb_th = (1.0 - theta) * fcb_wt + theta * fcb_mean
            bio_th = ((1.0 - theta) * bio_wt_np + theta * bio_mean).astype(np.float32)
            rl_th = (1.0 - theta) * rloc_wt + theta * rloc_mean
            rw_th = (1.0 - theta) * rwid_wt + theta * rwid_mean
            out = forward_unified_split_rbp_batch(
                unified,
                fc_th.unsqueeze(0),
                fcb_th.unsqueeze(0),
                geo_t1,
                torch.from_numpy(bio_th).unsqueeze(0),
                rl_th.unsqueeze(0),
                rw_th.unsqueeze(0),
                rl_th.unsqueeze(0),
                rw_th.unsqueeze(0),
                coords_t1,
                ww_t1,
                a_st,
                gl_st,
            )
            p_a = out["probs"][0]
            s_a = out["logits"][0]
            w_a = float(out["wui"][0])
            dt_a = float(_competitive_log_odds_f64(s_a, t_idx))
            p_t = float(p_a[t_idx])
            return {
                "aso_target_pau": p_t,
                "target_pau_drop": wt_p_t - p_t,
                "target_logit_drop": float(wt_s[t_idx] - s_a[t_idx]),
                "aso_d_t": dt_a,
                "delta_d_t": wt_dt - dt_a,
                "aso_wui": w_a,
                "delta_wui": w_a - wt_wui,
                "delta_wui_round4": round(w_a - wt_wui, 4),
            }

        mc_levels = [16, 64] if mc_sync_max == 64 else [16, 64, 256]
        sync_prob_res: dict[str, dict[str, dict[str, float]]] = {}
        sync_prenonlin_res: dict[str, dict[str, dict[str, float]]] = {}
        for th_label, th_val in [("theta_1.0", 1.0), ("theta_0.7", 0.7)]:
            sync_prob_res[th_label] = {}
            sync_prenonlin_res[th_label] = {}
            for mc_n in mc_levels:
                sync_prob_res[th_label][f"mc{mc_n}"] = _summarize_sync_prob(mc_n, th_val)
                sync_prenonlin_res[th_label][f"mc{mc_n}"] = _summarize_pre_nonlinear(
                    fc_sync[:mc_n].mean(dim=0),
                    fcb_sync[:mc_n].mean(dim=0),
                    bio_sync[:mc_n].mean(axis=0),
                    rloc_sync[:mc_n].mean(dim=0),
                    rwid_sync[:mc_n].mean(dim=0),
                    th_val,
                )

        # ---- Exact Legacy Mode (`aso_operator.py`: unsynchronized `k*997` + seed_offset 205/1024) ----
        legacy_res: dict[str, dict[str, dict[str, float]]] | None = None
        if run_full_legacy:
            mc_leg_max = mc_sync_max  # 256 for convergence cohort
            fc_leg = fc_wt.unsqueeze(0).repeat(mc_leg_max, 1)
            fcb_leg = fcb_wt.unsqueeze(0).repeat(mc_leg_max, 1)
            bio_leg = np.repeat(bio_wt_np[None, :, :], mc_leg_max, axis=0)
            rloc_leg = rloc_wt.unsqueeze(0).repeat(mc_leg_max, 1, 1)
            rwid_leg = rwid_wt.unsqueeze(0).repeat(mc_leg_max, 1, 1)

            # Exact `aso_operator.py` seeds: `mc_seed + 205 + k * 997` for 205-nt
            for k in aff205:
                a205, b205 = spans205_map[k]
                pos_idx = np.arange(a205, b205, dtype=np.int64)
                rng_205 = np.random.default_rng(mc_seed + 205 + k * 997)
                rb_205 = rng_205.integers(0, 4, size=(mc_leg_max, len(pos_idx)))
                batch_k = np.repeat(oh205_wt_np[k : k + 1], mc_leg_max, axis=0)
                batch_k[:, :, pos_idx] = 0.0
                rows = np.arange(mc_leg_max)[:, None]
                batch_k[rows, rb_205, pos_idx[None, :]] = 1.0
                x205_k = torch.from_numpy(batch_k)
                fc_chunks, fcb_chunks = [], []
                with torch.inference_mode():
                    for i0 in range(0, mc_leg_max, 64):
                        fc_, fcb_ = unified.encode_cis_205(x205_k[i0 : i0 + 64])
                        fc_chunks.append(fc_.float())
                        fcb_chunks.append(fcb_.float())
                fc_leg[:, k] = torch.cat(fc_chunks, dim=0)
                fcb_leg[:, k] = torch.cat(fcb_chunks, dim=0)

            # Exact `aso_operator.py` seeds: `mc_seed + 1024 + k * 997` for 1024-nt & bio
            for k in aff1024:
                a1024, b1024 = spans1024_map[k]
                rng_1024 = np.random.default_rng(mc_seed + 1024 + k * 997)
                rb_1024 = rng_1024.integers(0, 4, size=(mc_leg_max, b1024 - a1024))
                x1024_k_nlc, seqs1024_k = _build_mc_1024_and_strings(
                    oh1024_wt_np[k], seqs1024[k], a1024, b1024, rb_1024
                )
                bio_k, _ = compute_pas_bio_batch(seqs1024_k)
                bio_leg[:, k, :] = bio_k
                rl_k, rw_k = _run_rbp_exact_local_patch(
                    rbp,
                    h_d1_cache[k],
                    h_d20_cache[k],
                    h_d21_cache[k],
                    x1024_k_nlc,
                    a1024,
                    b1024,
                )
                rloc_leg[:, k, :] = rl_k
                rwid_leg[:, k, :] = rw_k

            legacy_res = {}
            for th_label, th_val in [("theta_1.0", 1.0), ("theta_0.7", 0.7)]:
                legacy_res[th_label] = {}
                for mc_n in mc_levels:
                    legacy_res[th_label][f"mc{mc_n}"] = _summarize_pre_nonlinear(
                        fc_leg[:mc_n].mean(dim=0),
                        fcb_leg[:mc_n].mean(dim=0),
                        bio_leg[:mc_n].mean(axis=0),
                        rloc_leg[:mc_n].mean(dim=0),
                        rwid_leg[:mc_n].mean(dim=0),
                        th_val,
                    )

        # ---- Experiment 2: 4-Way (+Monotonic) RBP Path Isolation on Fixed MC=64 Synchronized Draws ----
        M2 = 64
        fc_64 = fc_sync[:M2]
        fcb_64 = fcb_sync[:M2]
        bio_64 = bio_sync_t[:M2]
        geo_64 = geo_t1.expand(M2, -1, -1)
        coords_64 = coords_t1.expand(M2, -1)
        ww_64 = ww_t1.expand(M2, -1)

        rl_wt_64 = rloc_wt.unsqueeze(0).expand(M2, -1, -1)
        rw_wt_64 = rwid_wt.unsqueeze(0).expand(M2, -1, -1)
        rl_rand_64 = rloc_sync[:M2]
        rw_rand_64 = rwid_sync[:M2]
        rl_mono_64 = torch.minimum(rl_wt_64, rl_rand_64)
        rw_mono_64 = torch.minimum(rw_wt_64, rw_rand_64)

        path_configs = {
            "M2_cis_bio_only": (rl_wt_64, rw_wt_64, rl_wt_64, rw_wt_64),
            "M3_phi_only": (rl_wt_64, rw_wt_64, rl_rand_64, rw_rand_64),
            "M3_geo_only": (rl_rand_64, rw_rand_64, rl_wt_64, rw_wt_64),
            "M3_both_current": (rl_rand_64, rw_rand_64, rl_rand_64, rw_rand_64),
            "M3_monotonic_evict_phi_only": (rl_wt_64, rw_wt_64, rl_mono_64, rw_mono_64),
            "M3_monotonic_evict_both": (rl_mono_64, rw_mono_64, rl_mono_64, rw_mono_64),
        }

        exp2_paths: dict[str, dict[str, float]] = {}
        for cname, (rl_g, rw_g, rl_p, rw_p) in path_configs.items():
            if cname == "M3_both_current":
                # Reuse already-computed first 64 draws from sync_draws!
                out_c = {k: v[:M2] for k, v in sync_draws.items()}
            else:
                out_c = forward_unified_split_rbp_batch(
                    unified,
                    fc_64,
                    fcb_64,
                    geo_64,
                    bio_64,
                    rl_g,
                    rw_g,
                    rl_p,
                    rw_p,
                    coords_64,
                    ww_64,
                    a_st,
                    gl_st,
                )
            p_mean = out_c["probs"].mean(axis=0)
            w_mean = float(np.dot(p_mean, wui_w_np.astype(np.float64)))
            p_t_mean = float(p_mean[t_idx])
            dt_draws = _competitive_log_odds_f64(out_c["logits"], t_idx)
            dt_eff = float(_prob_to_log_odds_f64(p_t_mean))
            t1_m = float(out_c["term1_cis"][:, t_idx].mean())
            t2_m = float(out_c["term2_geo"][:, t_idx].mean())
            t3b_m = float(out_c["term3_base"][:, t_idx].mean())
            t3s_m = float(out_c["term3_state"][:, t_idx].mean())
            s_m = float(out_c["logits"][:, t_idx].mean())
            # Also track theta=0.7 probability-space WUI & PAU
            p_07 = 0.3 * wt_p + 0.7 * p_mean
            w_07 = float(np.dot(p_07, wui_w_np.astype(np.float64)))
            p_t_07 = float(p_07[t_idx])
            exp2_paths[cname] = {
                "term1_cis_target": t1_m,
                "term2_geo_target": t2_m,
                "term3_base_target": t3b_m,
                "term3_state_target": t3s_m,
                "delta_term1_cis_target": t1_m - float(wt_out["term1_cis"][0, t_idx]),
                "delta_term2_geo_target": t2_m - float(wt_out["term2_geo"][0, t_idx]),
                "delta_term3_base_target": t3b_m - float(wt_out["term3_base"][0, t_idx]),
                "delta_term3_state_target": t3s_m - float(wt_out["term3_state"][0, t_idx]),
                "logit_target": s_m,
                "target_logit_drop": float(wt_s[t_idx]) - s_m,
                "d_t_eff": dt_eff,
                "delta_d_t_eff": wt_dt - dt_eff,
                "delta_d_t_draw_mean": wt_dt - float(dt_draws.mean()),
                "pau_target": p_t_mean,
                "target_pau_drop": wt_p_t - p_t_mean,
                "wui": w_mean,
                "delta_wui": w_mean - wt_wui,
                "delta_wui_theta07": w_07 - wt_wui,
                "target_pau_drop_theta07": wt_p_t - p_t_07,
            }

        # ---- Motif-Creation Audit on Target PAS (MC=64 synchronized draws, 126 channels) ----
        dl_draws = (rl_rand_64[:, t_idx, :] - rloc_wt[t_idx : t_idx + 1, :]).numpy().astype(np.float64)  # (64, 126)
        dw_draws = (rw_rand_64[:, t_idx, :] - rwid_wt[t_idx : t_idx + 1, :]).numpy().astype(np.float64)
        dl_mean = dl_draws.mean(axis=0)  # (126,)
        dw_mean = dw_draws.mean(axis=0)

        # Exact linear decomposition of target-PAS Phi/term3 shift into eviction (<0) vs motif-creation (>0)
        rel_pos_t = float(geo_np[t_idx, 0])
        w_loc_np = F.softplus(unified.w_rbp_loc_raw).detach().numpy().astype(np.float64)
        w_wid_np = F.softplus(unified.w_rbp_wid_raw).detach().numpy().astype(np.float64)
        eta_np = unified.eta_rbp_pos.detach().numpy().astype(np.float64)
        pos_mod_t = 1.0 + 0.5 * np.tanh(eta_np * (rel_pos_t - 0.5))
        alpha_base_np = unified.rbp_base_alpha.detach().numpy().astype(np.float64)
        a_st_np = a_st[0].detach().numpy().astype(np.float64)

        dphi_evict_draws = (
            w_loc_np[None, :] * np.minimum(dl_draws, 0.0)
            + w_wid_np[None, :] * np.minimum(dw_draws, 0.0)
        ) * pos_mod_t[None, :]
        dphi_create_draws = (
            w_loc_np[None, :] * np.maximum(dl_draws, 0.0)
            + w_wid_np[None, :] * np.maximum(dw_draws, 0.0)
        ) * pos_mod_t[None, :]

        dt3b_evict = float(np.dot(dphi_evict_draws.mean(axis=0), alpha_base_np))
        dt3b_create = float(np.dot(dphi_create_draws.mean(axis=0), alpha_base_np))
        dt3s_evict = float(np.dot(dphi_evict_draws.mean(axis=0), a_st_np))
        dt3s_create = float(np.dot(dphi_create_draws.mean(axis=0), a_st_np))

        motif_audit = {
            "rloc_draw_frac_gt_005": float((dl_draws > 0.05).mean()),
            "rloc_draw_frac_gt_010": float((dl_draws > 0.10).mean()),
            "rwid_draw_frac_gt_005": float((dw_draws > 0.05).mean()),
            "rwid_draw_frac_gt_010": float((dw_draws > 0.10).mean()),
            "rloc_mean_count_gt_005": int((dl_mean > 0.05).sum()),
            "rloc_mean_count_gt_010": int((dl_mean > 0.10).sum()),
            "rloc_mean_count_lt_neg005": int((dl_mean < -0.05).sum()),
            "rloc_mean_count_lt_neg010": int((dl_mean < -0.10).sum()),
            "rwid_mean_count_gt_005": int((dw_mean > 0.05).sum()),
            "rwid_mean_count_gt_010": int((dw_mean > 0.10).sum()),
            "rloc_mean_max_increase": float(dl_mean.max()),
            "rloc_mean_min_decrease": float(dl_mean.min()),
            "rloc_draw_max_increase": float(dl_draws.max()),
            "rloc_mean_gt005_indices": [int(r) for r in np.where(dl_mean > 0.05)[0]],
            "rloc_mean_gt010_indices": [int(r) for r in np.where(dl_mean > 0.10)[0]],
            "dt3_base_evict_component": dt3b_evict,
            "dt3_base_creation_component": dt3b_create,
            "dt3_state_evict_component": dt3s_evict,
            "dt3_state_creation_component": dt3s_create,
            "dt3_total_evict_component": dt3b_evict + dt3s_evict,
            "dt3_total_creation_component": dt3b_create + dt3s_create,
        }

        occlusions_out.append(
            {
                "occlusion_name": occ_name,
                "rel_cse_span": [int(rel_s), int(rel_e)],
                "genomic_span_0based": [int(aso_s0), int(aso_e0)],
                "n_aff1024": int(len(aff1024)),
                "n_aff205": int(len(aff205)),
                "aff1024_indices": [int(k) for k in aff1024],
                "aff205_indices": [int(k) for k in aff205],
                "mc_sync_max": int(mc_sync_max),
                "has_full_legacy": bool(run_full_legacy),
                "sync_prob_space": sync_prob_res,
                "sync_pre_nonlinear_mean": sync_prenonlin_res,
                "legacy_unsync_pre_nonlinear": legacy_res,
                "exp2_rbp_paths_mc64": exp2_paths,
                "motif_creation_audit": motif_audit,
            }
        )

    assert noop_max_dev < 1e-6, f"WT no-op check failed on locus {locus_idx}: {noop_max_dev}"

    return {
        "locus_idx": locus_idx,
        "ensg": str(job["ensg"]),
        "symbol": str(job["symbol"]),
        "chrom": str(job["chrom"]),
        "strand": strand,
        "K": K,
        "pas_coords_5to3": pas_coords,
        "target_pas_idx": t_idx,
        "target_rel_pos": float(geo_np[t_idx, 0]),
        "target_is_proximal": bool(t_idx == 0),
        "target_is_distal": bool(t_idx == K - 1),
        "wt_baseline": {
            "term1_cis_target": float(wt_out["term1_cis"][0, t_idx]),
            "term2_geo_target": float(wt_out["term2_geo"][0, t_idx]),
            "term3_base_target": float(wt_out["term3_base"][0, t_idx]),
            "term3_state_target": float(wt_out["term3_state"][0, t_idx]),
            "logit_target": float(wt_s[t_idx]),
            "d_t": wt_dt,
            "pau_target": wt_p_t,
            "wui": wt_wui,
        },
        "wt_noop_max_abs_dev": float(noop_max_dev),
        "mc_sync_max": int(mc_sync_max),
        "has_full_legacy": bool(run_full_legacy),
        "runtime_sec": round(time.time() - t_start, 2),
        "occlusions": occlusions_out,
    }


def _safe_spearman(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float | None:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if len(xa) < 3 or np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
        return None
    r, _ = spearmanr(xa, xb)
    return None if (r is None or not math.isfinite(float(r))) else float(r)


def _error_stats(vals: np.ndarray) -> dict[str, float]:
    a = np.abs(np.asarray(vals, dtype=np.float64))
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def _sign_flip_stats(
    pred_wui: np.ndarray,
    ref_wui: np.ndarray,
    thresh: float = 0.005,
) -> dict[str, Any]:
    p = np.asarray(pred_wui, dtype=np.float64)
    r = np.asarray(ref_wui, dtype=np.float64)
    flips_all = (np.sign(p) != np.sign(r))
    mask_sig = np.abs(r) >= thresh
    n_all = int(len(r))
    n_sig = int(mask_sig.sum())
    n_flip_all = int(flips_all.sum())
    n_flip_sig = int((flips_all & mask_sig).sum())
    return {
        "n_all": n_all,
        "n_flips_all": n_flip_all,
        "flip_rate_all": float(n_flip_all / max(n_all, 1)),
        "threshold_abs_dwui": float(thresh),
        "n_ge_thresh": n_sig,
        "n_flips_ge_thresh": n_flip_sig,
        "flip_rate_ge_thresh": float(n_flip_sig / max(n_sig, 1)) if n_sig > 0 else 0.0,
    }


def _compare_series(
    rows: list[dict[str, Any]],
    get_pred,
    get_ref,
) -> dict[str, Any]:
    dw_p = np.array([get_pred(r)["delta_wui"] for r in rows], dtype=np.float64)
    dw_r = np.array([get_ref(r)["delta_wui"] for r in rows], dtype=np.float64)
    dp_p = np.array([get_pred(r)["target_pau_drop"] for r in rows], dtype=np.float64)
    dp_r = np.array([get_ref(r)["target_pau_drop"] for r in rows], dtype=np.float64)
    dl_p = np.array([get_pred(r)["target_logit_drop"] for r in rows], dtype=np.float64)
    dl_r = np.array([get_ref(r)["target_logit_drop"] for r in rows], dtype=np.float64)

    def _get_dt(d: dict[str, Any]) -> float:
        if "delta_d_t_eff" in d:
            return float(d["delta_d_t_eff"])
        return float(d["delta_d_t"])

    ddt_p = np.array([_get_dt(get_pred(r)) for r in rows], dtype=np.float64)
    ddt_r = np.array([_get_dt(get_ref(r)) for r in rows], dtype=np.float64)

    return {
        "n_occlusions": int(len(rows)),
        "abs_err_delta_wui": _error_stats(dw_p - dw_r),
        "signed_bias_delta_wui_pred_minus_ref": float(np.mean(dw_p - dw_r)),
        "abs_err_target_pau_drop": _error_stats(dp_p - dp_r),
        "signed_bias_target_pau_drop": float(np.mean(dp_p - dp_r)),
        "abs_err_target_logit_drop": _error_stats(dl_p - dl_r),
        "abs_err_delta_d_t": _error_stats(ddt_p - ddt_r),
        "wui_sign_flips": _sign_flip_stats(dw_p, dw_r, thresh=0.005),
        "spearman_target_pau_drop": _safe_spearman(dp_p, dp_r),
        "spearman_target_logit_drop": _safe_spearman(dl_p, dl_r),
        "spearman_delta_d_t": _safe_spearman(ddt_p, ddt_r),
        "spearman_delta_wui": _safe_spearman(dw_p, dw_r),
    }


def _assert_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN/Infinity values for strict RFC-8259 compliance."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_finite_json(v, f"{path}[{idx}]")


def select_dev_loci(
    n_loci: int,
    n_conv: int,
    state_tissue: str,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Deterministically select non-embargo chr18-19 (`split == 1`) multi-PAS loci
    spanning K = 2..8 with meaningful baseline PAS competition (`0.15 <= wt_pau_target <= 0.85`),
    enforcing zero overlap with `zero_leakage_exclusions.json`.
    """
    meta = json.loads(P2_META.read_text(encoding="utf-8"))
    excl = json.loads(EXCLUSIONS_JSON.read_text(encoding="utf-8"))
    excl_syms = set(excl["excluded_gene_symbols_all"])
    excl_ensgs = set(excl["excluded_ensgs_all"]) | set(excl["excluded_primary_ensgs_all"])

    with h5py.File(P2_H5, "r") as hf:
        sp = hf["locus_split"][:]
        slices = hf["locus_slices"][:]
        coords = hf["pas_coords"][:]
        p1024_u8 = hf["pas_1024_u8"]
        p205_u8 = hf["pas_205_u8"]
        bio_h5 = hf["pas_bio"]
        geo_h5 = hf["pas_geo"]
        wui_h5 = hf["pas_wui_weights"]

        # Strictly restrict to split == 1 (chr18-19); NEVER touch split == 2 (chr20-22)!
        val_indices = np.where(sp == 1)[0]
        val_chroms = sorted(set(meta["locus_chroms"][int(i)] for i in val_indices))
        assert val_chroms == ["chr18", "chr19"], f"Unexpected split==1 chroms: {val_chroms}"

        val_syms = set(meta["locus_symbols"][int(i)] for i in val_indices)
        val_ensgs = set(meta["locus_ensgs"][int(i)] for i in val_indices)
        assert len(val_syms & excl_syms) == 0, f"Symbol leakage: {val_syms & excl_syms}"
        assert len(val_ensgs & excl_ensgs) == 0, f"ENSG leakage: {val_ensgs & excl_ensgs}"

        # Deterministic evenly-spaced candidate pool across K = 2..8 (16 for K=2..4, 10 for K=5..8)
        screen_tasks: list[dict[str, Any]] = []
        for k_t in range(2, 9):
            ks_i = [int(i) for i in val_indices if int(slices[i, 1]) == k_t]
            cap_k = 16 if k_t <= 4 else 10
            n_take = min(len(ks_i), cap_k)
            step = max(1, len(ks_i) // n_take)
            picked = ks_i[::step][:n_take]
            for i in picked:
                s, K = int(slices[i, 0]), int(slices[i, 1])
                c_list = [int(x) for x in coords[s : s + K]]
                sd = "+" if c_list[0] < c_list[-1] else "-"
                screen_tasks.append(
                    {
                        "locus_idx": i,
                        "ensg": str(meta["locus_ensgs"][i]),
                        "symbol": str(meta["locus_symbols"][i]),
                        "chrom": str(meta["locus_chroms"][i]),
                        "strand": sd,
                        "K": K,
                        "pas_coords": c_list,
                        "p1024_u8": p1024_u8[s : s + K].copy(),
                        "p205_u8": p205_u8[s : s + K].copy(),
                        "bio": bio_h5[s : s + K].copy(),
                        "geo": geo_h5[s : s + K].copy(),
                        "wui_w": wui_h5[s : s + K].copy(),
                    }
                )

    # Parallel batched baseline screening across workers
    chunk_n = max(1, (len(screen_tasks) + workers - 1) // workers)
    chunks = [screen_tasks[i : i + chunk_n] for i in range(0, len(screen_tasks), chunk_n)]
    t_scr = time.time()
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(state_tissue,),
        ) as pool:
            screened_lists = list(pool.map(_eval_screening_chunk, chunks))
        qualified = [item for sub in screened_lists for item in sub]
    else:
        _init_worker(state_tissue)
        qualified = _eval_screening_chunk(screen_tasks)
    t_scr_dt = time.time() - t_scr
    print(
        f"[Screen] Qualified {len(qualified)}/{len(screen_tasks)} split==1 loci "
        f"(0.15<=wt_pau<=0.85) in {t_scr_dt:.1f}s",
        flush=True,
    )

    # Stratified quotas across K = 2..8
    if n_loci == 1:
        quotas = {2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
    else:
        base_q = n_loci // 7
        rem = n_loci % 7
        quotas = {k: base_q + (1 if (k - 2) < rem else 0) for k in range(2, 9)}

    selected: list[dict[str, Any]] = []
    used_ensgs: set[str] = set()
    for k_t in range(2, 9):
        q = quotas[k_t]
        if q == 0:
            continue
        pool_k = [r for r in qualified if r["K"] == k_t and r["ensg"] not in used_ensgs]
        # Prefer moderate cluster sizes (total_aff1024_pairs <= 6, i.e., 1-2 affected PASs per occlusion,
        # falling back to <= 9) while retaining a balanced mix of single-PAS (==3) and multi-PAS (>=4) loci
        # and balancing + / - strands deterministically.
        pool_k.sort(
            key=lambda r: (
                0 if r["total_aff1024_pairs"] <= 6 else (1 if r["total_aff1024_pairs"] <= 9 else 2),
                r["total_aff1024_pairs"],
                r["locus_idx"],
            )
        )
        iso = [r for r in pool_k if r["total_aff1024_pairs"] == 3]
        multi = [r for r in pool_k if 4 <= r["total_aff1024_pairs"] <= 6]
        multi_mid = [r for r in pool_k if 7 <= r["total_aff1024_pairs"] <= 9]
        rest = [r for r in pool_k if r["total_aff1024_pairs"] > 9]
        interleaved: list[dict[str, Any]] = []
        # Alternate multi-PAS overlapping and single-PAS loci for balanced representation
        for idx_i in range(max(len(multi), len(iso))):
            if idx_i < len(multi):
                interleaved.append(multi[idx_i])
            if idx_i < len(iso):
                interleaved.append(iso[idx_i])
        interleaved.extend(multi_mid)
        interleaved.extend(rest)

        chosen_k: list[dict[str, Any]] = []
        # Ensure strand diversity if possible
        for want_sd in ("+", "-"):
            for r in interleaved:
                if len(chosen_k) >= q:
                    break
                if r["strand"] == want_sd and r["ensg"] not in used_ensgs:
                    chosen_k.append(r)
                    used_ensgs.add(r["ensg"])
                    break
        for r in interleaved:
            if len(chosen_k) >= q:
                break
            if r["ensg"] not in used_ensgs:
                chosen_k.append(r)
                used_ensgs.add(r["ensg"])
        assert len(chosen_k) == q, f"Insufficient qualified loci for K={k_t}: got {len(chosen_k)}/{q}"
        selected.extend(chosen_k)

    # Deterministically tag the stratified MC=256 convergence + full-Legacy cohort (spanning K=2..8)
    conv_ids: set[int] = set()
    if n_conv >= len(selected):
        conv_ids = {r["locus_idx"] for r in selected}
    else:
        # First pick 1 locus per K in 2..8 (preferring multi-PAS overlap for odd K and alternating)
        for idx_k, k_t in enumerate(range(2, 9)):
            if len(conv_ids) >= n_conv:
                break
            cand_k = [r for r in selected if r["K"] == k_t]
            if not cand_k:
                continue
            prefer_multi = (idx_k % 2 == 0)
            cand_k_sorted = sorted(
                cand_k,
                key=lambda r: (
                    0 if ((r["total_aff1024_pairs"] > 3) == prefer_multi) else 1,
                    r["total_aff1024_pairs"],
                    r["locus_idx"],
                ),
            )
            conv_ids.add(cand_k_sorted[0]["locus_idx"])
        # Fill any remaining n_conv slots with multi-PAS overlapping loci across mid-K
        for r in sorted(
            selected,
            key=lambda x: (0 if x["total_aff1024_pairs"] > 3 else 1, abs(x["K"] - 4), x["locus_idx"]),
        ):
            if len(conv_ids) >= n_conv:
                break
            conv_ids.add(r["locus_idx"])

    for r in selected:
        in_conv = r["locus_idx"] in conv_ids
        r["in_mc256_legacy_cohort"] = bool(in_conv)
        r["mc_sync_max"] = 256 if in_conv else 64
        r["run_full_legacy"] = bool(in_conv)

    # Final strict zero-leakage assertions on selected set
    sel_syms = {r["symbol"] for r in selected}
    sel_ensgs = {r["ensg"] for r in selected}
    assert len(sel_syms & excl_syms) == 0
    assert len(sel_ensgs & excl_ensgs) == 0
    assert all(r["chrom"] in ("chr18", "chr19") for r in selected)
    assert all(0.15 <= r["wt_pau_target"] <= 0.85 for r in selected)

    audit = {
        "n_split1_total_loci": int(len(val_indices)),
        "split1_chroms_verified": val_chroms,
        "zero_leakage_overlap_symbols": 0,
        "zero_leakage_overlap_ensgs": 0,
        "n_screened_candidates": int(len(screen_tasks)),
        "n_qualified_candidates": int(len(qualified)),
        "n_selected_loci": int(len(selected)),
        "n_selected_occlusions": int(len(selected) * len(OCCLUSION_SPECS)),
        "n_mc256_legacy_cohort_loci": int(len(conv_ids)),
        "n_mc256_legacy_cohort_occlusions": int(len(conv_ids) * len(OCCLUSION_SPECS)),
        "selected_k_counts": {str(k): sum(1 for r in selected if r["K"] == k) for k in range(2, 9)},
        "selected_strand_counts": {
            "+": sum(1 for r in selected if r["strand"] == "+"),
            "-": sum(1 for r in selected if r["strand"] == "-"),
        },
        "selected_chrom_counts": {
            "chr18": sum(1 for r in selected if r["chrom"] == "chr18"),
            "chr19": sum(1 for r in selected if r["chrom"] == "chr19"),
        },
        "selected_total_aff1024_pairs_all": int(sum(r["total_aff1024_pairs"] for r in selected)),
        "selected_total_aff1024_pairs_conv_cohort": int(
            sum(r["total_aff1024_pairs"] for r in selected if r["in_mc256_legacy_cohort"])
        ),
        "screening_runtime_sec": round(t_scr_dt, 2),
    }
    return selected, audit


def build_jobs_from_twobit(
    selected: list[dict[str, Any]],
    mc_seed: int,
) -> list[dict[str, Any]]:
    """Extract hg38.2bit sequences and verify 100% bit-for-bit match against phase2 H5."""
    tb = open_twobit(str(HG38_2BIT))
    lut = np.array(["A", "C", "G", "T", "N"])
    jobs: list[dict[str, Any]] = []

    with h5py.File(P2_H5, "r") as hf:
        slices = hf["locus_slices"][:]
        coords = hf["pas_coords"][:]
        p1024_u8 = hf["pas_1024_u8"]
        p205_u8 = hf["pas_205_u8"]
        bio_h5 = hf["pas_bio"]
        geo_h5 = hf["pas_geo"]
        wui_h5 = hf["pas_wui_weights"]

        for r in selected:
            i = int(r["locus_idx"])
            s, K = int(slices[i, 0]), int(slices[i, 1])
            assert K == int(r["K"])
            c_list = [int(x) for x in coords[s : s + K]]
            ch = str(r["chrom"])
            sd = str(r["strand"])
            t_idx = int(r["target_pas_idx"])

            seqs1024 = [extract_1024_from_twobit(tb, ch, sd, cs1) for cs1 in c_list]
            for k in range(K):
                s_h5 = "".join(lut[p1024_u8[s + k]].tolist())
                assert seqs1024[k] == s_h5, f"hg38.2bit vs H5 1024 mismatch locus={i} k={k}"

            bio_wt, ancs = compute_pas_bio_batch(seqs1024)
            assert float(np.max(np.abs(bio_wt - bio_h5[s : s + K]))) < 1e-6
            seqs205 = [seq[int(a) - 70 : int(a) + 135] for seq, a in zip(seqs1024, ancs)]
            for k in range(K):
                s2_h5 = "".join(lut[p205_u8[s + k]].tolist())
                assert seqs205[k] == s2_h5, f"hg38.2bit vs H5 205 mismatch locus={i} k={k}"

            geo_np = compute_pas_geo_exact(c_list)
            assert float(np.max(np.abs(geo_np - geo_h5[s : s + K]))) < 1e-6
            span = max(abs(c_list[-1] - c_list[0]), 1)
            wui_w = np.array([abs(c - c_list[0]) / span for c in c_list], dtype=np.float32)
            assert float(np.max(np.abs(wui_w - wui_h5[s : s + K]))) < 1e-6

            wt_genomic_occs: list[str] = []
            for _, rel_s, rel_e in OCCLUSION_SPECS:
                aso_s0, aso_e0 = _genomic_span_for_occlusion(
                    sd, c_list[t_idx], int(ancs[t_idx]), rel_s, rel_e
                )
                wt_genomic_occs.append(tb[ch][aso_s0:aso_e0].upper())

            jobs.append(
                {
                    "locus_idx": i,
                    "ensg": r["ensg"],
                    "symbol": r["symbol"],
                    "chrom": ch,
                    "strand": sd,
                    "K": K,
                    "pas_coords": c_list,
                    "target_pas_idx": t_idx,
                    "seqs1024": seqs1024,
                    "seqs205": seqs205,
                    "anchors70": [int(a) for a in ancs],
                    "geo": geo_np,
                    "bio_wt": bio_wt,
                    "wui_w": wui_w,
                    "wt_genomic_occs": wt_genomic_occs,
                    "mc_sync_max": int(r["mc_sync_max"]),
                    "run_full_legacy": bool(r["run_full_legacy"]),
                    "mc_seed": int(mc_seed),
                }
            )
    if hasattr(tb, "close"):
        tb.close()
    return jobs


def verify_local_patch_exactness() -> float:
    """Self-test exactness of `stem+down1+down2[0:4]` local-patch RBP forward vs full model."""
    ck_r = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(
        n_rbps=len(ck_r["rbps"]),
        d_model=int(ck_r["d_model"]),
        seq_len=int(ck_r["seq_len"]),
    ).to(dtype=torch.float32).eval()
    rbp.load_state_dict(ck_r["model"], strict=True)

    rng = np.random.default_rng(1234)
    wt_idx = rng.integers(0, 4, size=(1024,))
    x_wt = torch.zeros((1, 1024, 4), dtype=torch.float32)
    x_wt[0, torch.arange(1024), wt_idx] = 1.0
    hd1, hd20, hd21, rl_wt, rw_wt = _precompute_rbp_wt_cache(rbp, x_wt)
    with torch.inference_mode():
        _, rl_ref0, rw_ref0 = rbp.extract_embedding(x_wt)
    max_diff = max(
        float((rl_ref0[0] - rl_wt).abs().max().item()),
        float((rw_ref0[0] - rw_wt).abs().max().item()),
    )
    for a, b in [(0, 20), (490, 510), (1004, 1024)]:
        x_mc = x_wt.repeat(3, 1, 1)
        rb = rng.integers(0, 4, size=(3, b - a))
        x_mc[:, a:b, :] = 0.0
        for m in range(3):
            x_mc[m, a:b, rb[m]] = 1.0
        with torch.inference_mode():
            _, rl_ref, rw_ref = rbp.extract_embedding(x_mc)
        rl_p, rw_p = _run_rbp_exact_local_patch(rbp, hd1, hd20, hd21, x_mc, a, b)
        max_diff = max(
            max_diff,
            float((rl_ref - rl_p).abs().max().item()),
            float((rw_ref - rw_p).abs().max().item()),
        )
    assert max_diff < 1e-5, f"Local-patch RBP exactness failed: max_diff={max_diff}"
    return max_diff


def aggregate_results(
    locus_results: list[dict[str, Any]],
    selection_audit: dict[str, Any],
    rbp_names: list[str],
    state_tissue: str,
    patch_max_diff: float,
    total_runtime_sec: float,
    model_meta: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate Experiment 0, Experiment 1, and Experiment 2 metrics into strict JSON."""
    all_occ_rows: list[dict[str, Any]] = []
    conv_occ_rows: list[dict[str, Any]] = []
    for loc in locus_results:
        for occ in loc["occlusions"]:
            row = {
                "locus_idx": loc["locus_idx"],
                "symbol": loc["symbol"],
                "ensg": loc["ensg"],
                "chrom": loc["chrom"],
                "strand": loc["strand"],
                "K": loc["K"],
                "target_pas_idx": loc["target_pas_idx"],
                "target_rel_pos": loc["target_rel_pos"],
                "wt_baseline": loc["wt_baseline"],
                **occ,
            }
            all_occ_rows.append(row)
            if occ["has_full_legacy"] and occ["mc_sync_max"] == 256:
                conv_occ_rows.append(row)

    # ---- Sanity Check 0 ----
    max_noop = max(float(loc["wt_noop_max_abs_dev"]) for loc in locus_results)
    sanity_noop = {
        "passed": bool(max_noop < 1e-6),
        "threshold": 1e-6,
        "max_abs_dev_across_all_loci": float(max_noop),
        "local_patch_rbp_max_abs_diff": float(patch_max_diff),
    }

    # ---- Experiment 1: MC Convergence & Simulator Approximation Audit ----
    exp1: dict[str, Any] = {
        "mc256_cohort_n_loci": int(len(conv_occ_rows) // 3),
        "mc256_cohort_n_occlusions": int(len(conv_occ_rows)),
        "all_loci_n_occlusions": int(len(all_occ_rows)),
        "convergence_mc256_cohort": {},
        "legacy_vs_sync_mc256_cohort": {},
        "all_loci_mc64_sync_vs_prenonlin_jensen": {},
        "float64_vs_round4_audit": {},
    }

    for th_label in ("theta_1.0", "theta_0.7"):
        if conv_occ_rows:
            exp1["convergence_mc256_cohort"][th_label] = {
                "sync_prob_mc16_vs_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc16"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                ),
                "sync_prob_mc64_vs_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc64"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                ),
                "legacy_unsync_mc16_vs_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc16"],
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc256"],
                ),
                "legacy_unsync_mc64_vs_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc64"],
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc256"],
                ),
            }

            # Discrepancy between Legacy vs Synchronized Prob-Space (and pure Jensen component!)
            multi_conv = [r for r in conv_occ_rows if r["n_aff1024"] >= 2]
            iso_conv = [r for r in conv_occ_rows if r["n_aff1024"] == 1]
            leg_vs_sync_entry: dict[str, Any] = {
                "legacy_mc64_vs_sync_prob_mc64": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc64"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc64"],
                ),
                "legacy_mc256_vs_sync_prob_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc256"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                ),
                "pure_jensen_sync_prenonlin_mc256_vs_sync_prob_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["sync_pre_nonlinear_mean"][th]["mc256"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                ),
                "seed_desync_legacy_mc256_vs_sync_prenonlin_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc256"],
                    lambda r, th=th_label: r["sync_pre_nonlinear_mean"][th]["mc256"],
                ),
                "legacy_mc16_vs_sync_prob_mc256": _compare_series(
                    conv_occ_rows,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc16"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                ),
            }
            if multi_conv:
                leg_vs_sync_entry["multi_pas_overlap_legacy_mc256_vs_sync_prob_mc256"] = _compare_series(
                    multi_conv,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc256"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                )
            if iso_conv:
                leg_vs_sync_entry["single_pas_only_legacy_mc256_vs_sync_prob_mc256"] = _compare_series(
                    iso_conv,
                    lambda r, th=th_label: r["legacy_unsync_pre_nonlinear"][th]["mc256"],
                    lambda r, th=th_label: r["sync_prob_space"][th]["mc256"],
                )
            exp1["legacy_vs_sync_mc256_cohort"][th_label] = leg_vs_sync_entry

        # Full N=24 (72 occlusions) MC16 vs MC64 & Pure Jensen audit
        exp1["all_loci_mc64_sync_vs_prenonlin_jensen"][th_label] = {
            "sync_prob_mc16_vs_mc64": _compare_series(
                all_occ_rows,
                lambda r, th=th_label: r["sync_prob_space"][th]["mc16"],
                lambda r, th=th_label: r["sync_prob_space"][th]["mc64"],
            ),
            "pure_jensen_sync_prenonlin_mc64_vs_sync_prob_mc64": _compare_series(
                all_occ_rows,
                lambda r, th=th_label: r["sync_pre_nonlinear_mean"][th]["mc64"],
                lambda r, th=th_label: r["sync_prob_space"][th]["mc64"],
            ),
        }

        # Float64 vs 4-decimal rounding audit on all 72 occlusions at MC=64
        dw_f64 = np.array([r["sync_prob_space"][th_label]["mc64"]["delta_wui"] for r in all_occ_rows], dtype=np.float64)
        dw_r4 = np.array([r["sync_prob_space"][th_label]["mc64"]["delta_wui_round4"] for r in all_occ_rows], dtype=np.float64)
        dw_r4_sub = np.array([r["sync_prob_space"][th_label]["mc64"]["delta_wui_round4_from_rounded"] for r in all_occ_rows], dtype=np.float64)
        dp_f64 = np.array([r["sync_prob_space"][th_label]["mc64"]["target_pau_drop"] for r in all_occ_rows], dtype=np.float64)
        dp_r4 = np.array([r["sync_prob_space"][th_label]["mc64"]["target_pau_drop_round4"] for r in all_occ_rows], dtype=np.float64)
        exp1["float64_vs_round4_audit"][th_label] = {
            "n_occlusions": int(len(all_occ_rows)),
            "abs_err_dwui_round4": _error_stats(dw_r4 - dw_f64),
            "abs_err_dwui_from_rounded_endpoints": _error_stats(dw_r4_sub - dw_f64),
            "zeroed_small_effects_round4": int(((np.abs(dw_f64) > 1e-9) & (dw_r4 == 0.0)).sum()),
            "distinct_unique_dwui_f64": int(len(np.unique(dw_f64))),
            "distinct_unique_dwui_round4": int(len(np.unique(dw_r4))),
            "spearman_dwui_f64_vs_round4": _safe_spearman(dw_f64, dw_r4),
            "spearman_pau_drop_f64_vs_round4": _safe_spearman(dp_f64, dp_r4),
        }

    # ---- Experiment 2: 4-Way RBP Path Isolation & Motif-Creation Audit (ALL N loci, MC=64) ----
    path_names = [
        "M2_cis_bio_only",
        "M3_phi_only",
        "M3_geo_only",
        "M3_both_current",
        "M3_monotonic_evict_phi_only",
        "M3_monotonic_evict_both",
    ]
    path_summary: dict[str, Any] = {}
    m2_dw = np.array([r["exp2_rbp_paths_mc64"]["M2_cis_bio_only"]["delta_wui"] for r in all_occ_rows], dtype=np.float64)
    m2_dp = np.array([r["exp2_rbp_paths_mc64"]["M2_cis_bio_only"]["target_pau_drop"] for r in all_occ_rows], dtype=np.float64)
    m2_ddt = np.array([r["exp2_rbp_paths_mc64"]["M2_cis_bio_only"]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)
    m2_dl = np.array([r["exp2_rbp_paths_mc64"]["M2_cis_bio_only"]["target_logit_drop"] for r in all_occ_rows], dtype=np.float64)

    for pn in path_names:
        dw = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_wui"] for r in all_occ_rows], dtype=np.float64)
        dp = np.array([r["exp2_rbp_paths_mc64"][pn]["target_pau_drop"] for r in all_occ_rows], dtype=np.float64)
        ddt = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)
        dl = np.array([r["exp2_rbp_paths_mc64"][pn]["target_logit_drop"] for r in all_occ_rows], dtype=np.float64)
        dt2 = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_term2_geo_target"] for r in all_occ_rows], dtype=np.float64)
        dt3b = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_term3_base_target"] for r in all_occ_rows], dtype=np.float64)
        dt3s = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_term3_state_target"] for r in all_occ_rows], dtype=np.float64)

        by_region: dict[str, Any] = {}
        for rname, _, _ in OCCLUSION_SPECS:
            sub = [r for r in all_occ_rows if r["occlusion_name"] == rname]
            sub_dp = np.array([r["exp2_rbp_paths_mc64"][pn]["target_pau_drop"] for r in sub], dtype=np.float64)
            sub_ddt = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_d_t_eff"] for r in sub], dtype=np.float64)
            sub_dw = np.array([r["exp2_rbp_paths_mc64"][pn]["delta_wui"] for r in sub], dtype=np.float64)
            sub_m2_dw = np.array([r["exp2_rbp_paths_mc64"]["M2_cis_bio_only"]["delta_wui"] for r in sub], dtype=np.float64)
            by_region[rname] = {
                "n": int(len(sub)),
                "mean_target_pau_drop": float(np.mean(sub_dp)),
                "median_target_pau_drop": float(np.median(sub_dp)),
                "frac_positive_pau_drop": float((sub_dp > 0.0).mean()),
                "mean_delta_d_t_eff": float(np.mean(sub_ddt)),
                "mean_abs_drift_dwui_vs_m2": float(np.mean(np.abs(sub_dw - sub_m2_dw))),
                "wui_sign_flips_vs_m2": _sign_flip_stats(sub_dw, sub_m2_dw, thresh=0.005),
            }

        path_summary[pn] = {
            "n_occlusions": int(len(all_occ_rows)),
            "mean_target_pau_drop": float(np.mean(dp)),
            "median_target_pau_drop": float(np.median(dp)),
            "frac_positive_target_pau_drop": float((dp > 0.0).mean()),
            "mean_delta_d_t_eff": float(np.mean(ddt)),
            "mean_target_logit_drop": float(np.mean(dl)),
            "mean_abs_delta_term2_geo_target": float(np.mean(np.abs(dt2))),
            "mean_abs_delta_term3_base_target": float(np.mean(np.abs(dt3b))),
            "mean_abs_delta_term3_state_target": float(np.mean(np.abs(dt3s))),
            "drift_vs_M2_delta_wui": _error_stats(dw - m2_dw),
            "drift_vs_M2_target_pau_drop": _error_stats(dp - m2_dp),
            "drift_vs_M2_delta_d_t_eff": _error_stats(ddt - m2_ddt),
            "drift_vs_M2_target_logit_drop": _error_stats(dl - m2_dl),
            "wui_sign_flips_vs_M2": _sign_flip_stats(dw, m2_dw, thresh=0.005),
            "spearman_vs_M2_target_pau_drop": _safe_spearman(dp, m2_dp),
            "spearman_vs_M2_delta_d_t_eff": _safe_spearman(ddt, m2_ddt),
            "by_occlusion_region": by_region,
        }

    # Explicit decomposition of M2 -> M3_both_current drift
    dw_phi = np.array([r["exp2_rbp_paths_mc64"]["M3_phi_only"]["delta_wui"] for r in all_occ_rows], dtype=np.float64)
    dw_geo = np.array([r["exp2_rbp_paths_mc64"]["M3_geo_only"]["delta_wui"] for r in all_occ_rows], dtype=np.float64)
    dw_both = np.array([r["exp2_rbp_paths_mc64"]["M3_both_current"]["delta_wui"] for r in all_occ_rows], dtype=np.float64)
    dw_mono_phi = np.array([r["exp2_rbp_paths_mc64"]["M3_monotonic_evict_phi_only"]["delta_wui"] for r in all_occ_rows], dtype=np.float64)

    ddt_phi = np.array([r["exp2_rbp_paths_mc64"]["M3_phi_only"]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)
    ddt_geo = np.array([r["exp2_rbp_paths_mc64"]["M3_geo_only"]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)
    ddt_both = np.array([r["exp2_rbp_paths_mc64"]["M3_both_current"]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)
    ddt_mono_phi = np.array([r["exp2_rbp_paths_mc64"]["M3_monotonic_evict_phi_only"]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)

    total_dw_drift = float(np.mean(np.abs(dw_both - m2_dw)))
    geo_dw_drift = float(np.mean(np.abs(dw_geo - m2_dw)))
    phi_dw_drift = float(np.mean(np.abs(dw_phi - m2_dw)))
    motif_phi_dw_drift = float(np.mean(np.abs(dw_phi - dw_mono_phi)))
    total_ddt_drift = float(np.mean(np.abs(ddt_both - m2_ddt)))
    geo_ddt_drift = float(np.mean(np.abs(ddt_geo - m2_ddt)))
    phi_ddt_drift = float(np.mean(np.abs(ddt_phi - m2_ddt)))
    motif_phi_ddt_drift = float(np.mean(np.abs(ddt_phi - ddt_mono_phi)))

    drift_attribution = {
        "mean_abs_dwui_M2_to_M3_both": total_dw_drift,
        "mean_abs_dwui_M2_to_M3_geo_only": geo_dw_drift,
        "mean_abs_dwui_M2_to_M3_phi_only": phi_dw_drift,
        "mean_abs_dwui_M2_to_M3_monotonic_phi_only": float(np.mean(np.abs(dw_mono_phi - m2_dw))),
        "mean_abs_dwui_motif_creation_in_phi": motif_phi_dw_drift,
        "geo_share_of_geo_plus_phi_dwui": float(geo_dw_drift / max(geo_dw_drift + phi_dw_drift, 1e-12)),
        "phi_share_of_geo_plus_phi_dwui": float(phi_dw_drift / max(geo_dw_drift + phi_dw_drift, 1e-12)),
        "mean_abs_ddt_M2_to_M3_both": total_ddt_drift,
        "mean_abs_ddt_M2_to_M3_geo_only": geo_ddt_drift,
        "mean_abs_ddt_M2_to_M3_phi_only": phi_ddt_drift,
        "mean_abs_ddt_M2_to_M3_monotonic_phi_only": float(np.mean(np.abs(ddt_mono_phi - m2_ddt))),
        "mean_abs_ddt_motif_creation_in_phi": motif_phi_ddt_drift,
        "geo_share_of_geo_plus_phi_ddt": float(geo_ddt_drift / max(geo_ddt_drift + phi_ddt_drift, 1e-12)),
        "phi_share_of_geo_plus_phi_ddt": float(phi_ddt_drift / max(geo_ddt_drift + phi_ddt_drift, 1e-12)),
        "sign_flips_vs_M2_ge_0005": {
            "M3_both_current": path_summary["M3_both_current"]["wui_sign_flips_vs_M2"]["n_flips_ge_thresh"],
            "M3_geo_only": path_summary["M3_geo_only"]["wui_sign_flips_vs_M2"]["n_flips_ge_thresh"],
            "M3_phi_only": path_summary["M3_phi_only"]["wui_sign_flips_vs_M2"]["n_flips_ge_thresh"],
            "M3_monotonic_evict_phi_only": path_summary["M3_monotonic_evict_phi_only"]["wui_sign_flips_vs_M2"]["n_flips_ge_thresh"],
            "M3_monotonic_evict_both": path_summary["M3_monotonic_evict_both"]["wui_sign_flips_vs_M2"]["n_flips_ge_thresh"],
            "n_ge_0005": path_summary["M3_both_current"]["wui_sign_flips_vs_M2"]["n_ge_thresh"],
        },
    }

    # Motif-creation global summary across all occlusions x 126 channels
    mc_audits = [r["motif_creation_audit"] for r in all_occ_rows]
    rbp_gt005_counts = np.zeros(len(rbp_names), dtype=np.int64)
    rbp_gt010_counts = np.zeros(len(rbp_names), dtype=np.int64)
    for ma in mc_audits:
        for ri in ma["rloc_mean_gt005_indices"]:
            rbp_gt005_counts[ri] += 1
        for ri in ma["rloc_mean_gt010_indices"]:
            rbp_gt010_counts[ri] += 1
    top_created_idx = np.argsort(-rbp_gt005_counts)[:15]
    top_created_rbps = [
        {
            "rbp": rbp_names[int(ri)],
            "n_occlusions_mean_gt_005": int(rbp_gt005_counts[ri]),
            "n_occlusions_mean_gt_010": int(rbp_gt010_counts[ri]),
        }
        for ri in top_created_idx
        if rbp_gt005_counts[ri] > 0
    ]

    dt3_evict_arr = np.array([m["dt3_total_evict_component"] for m in mc_audits], dtype=np.float64)
    dt3_create_arr = np.array([m["dt3_total_creation_component"] for m in mc_audits], dtype=np.float64)
    motif_creation_summary = {
        "n_occlusions": int(len(all_occ_rows)),
        "n_channels": int(len(rbp_names)),
        "per_draw_rloc_frac_gt_005": float(np.mean([m["rloc_draw_frac_gt_005"] for m in mc_audits])),
        "per_draw_rloc_frac_gt_010": float(np.mean([m["rloc_draw_frac_gt_010"] for m in mc_audits])),
        "per_draw_rwid_frac_gt_005": float(np.mean([m["rwid_draw_frac_gt_005"] for m in mc_audits])),
        "per_draw_rwid_frac_gt_010": float(np.mean([m["rwid_draw_frac_gt_010"] for m in mc_audits])),
        "mc64_mean_rloc_channel_frac_gt_005": float(np.mean([m["rloc_mean_count_gt_005"] / 126.0 for m in mc_audits])),
        "mc64_mean_rloc_channel_frac_gt_010": float(np.mean([m["rloc_mean_count_gt_010"] / 126.0 for m in mc_audits])),
        "mc64_mean_rloc_channel_frac_lt_neg005": float(np.mean([m["rloc_mean_count_lt_neg005"] / 126.0 for m in mc_audits])),
        "mc64_mean_rloc_channel_frac_lt_neg010": float(np.mean([m["rloc_mean_count_lt_neg010"] / 126.0 for m in mc_audits])),
        "mc64_mean_rwid_channel_frac_gt_005": float(np.mean([m["rwid_mean_count_gt_005"] / 126.0 for m in mc_audits])),
        "mc64_mean_rwid_channel_frac_gt_010": float(np.mean([m["rwid_mean_count_gt_010"] / 126.0 for m in mc_audits])),
        "frac_occlusions_with_any_rloc_mean_gt_005": float(np.mean([m["rloc_mean_count_gt_005"] > 0 for m in mc_audits])),
        "frac_occlusions_with_any_rloc_mean_gt_010": float(np.mean([m["rloc_mean_count_gt_010"] > 0 for m in mc_audits])),
        "mean_n_channels_gt_005_per_occlusion": float(np.mean([m["rloc_mean_count_gt_005"] for m in mc_audits])),
        "mean_n_channels_gt_010_per_occlusion": float(np.mean([m["rloc_mean_count_gt_010"] for m in mc_audits])),
        "max_mc64_mean_rloc_increase": float(np.max([m["rloc_mean_max_increase"] for m in mc_audits])),
        "max_single_draw_rloc_increase": float(np.max([m["rloc_draw_max_increase"] for m in mc_audits])),
        "mean_abs_dt3_total_eviction_component": float(np.mean(np.abs(dt3_evict_arr))),
        "mean_abs_dt3_total_creation_component": float(np.mean(np.abs(dt3_create_arr))),
        "creation_to_eviction_abs_dt3_ratio": float(
            np.mean(np.abs(dt3_create_arr)) / max(float(np.mean(np.abs(dt3_evict_arr))), 1e-12)
        ),
        "top_spurious_created_rbps_rloc": top_created_rbps,
    }

    # Metric stability across K = 2..8 (`target_logit_drop` vs `delta_d_t_eff` vs `target_pau_drop`)
    metric_stability: dict[str, Any] = {}
    for cfg_name in ("M2_cis_bio_only", "M3_monotonic_evict_phi_only", "M3_both_current"):
        cse_rows = [r for r in all_occ_rows if r["occlusion_name"] == "cse_core"]
        all_K = np.array([r["K"] for r in all_occ_rows], dtype=np.float64)
        all_wt_p = np.array([r["wt_baseline"]["pau_target"] for r in all_occ_rows], dtype=np.float64)
        cse_K = np.array([r["K"] for r in cse_rows], dtype=np.float64)
        cse_wt_p = np.array([r["wt_baseline"]["pau_target"] for r in cse_rows], dtype=np.float64)

        per_metric: dict[str, Any] = {}
        for m_key in ("target_logit_drop", "delta_d_t_eff", "delta_d_t_draw_mean", "target_pau_drop"):
            v_all = np.array([r["exp2_rbp_paths_mc64"][cfg_name][m_key] for r in all_occ_rows], dtype=np.float64)
            v_cse = np.array([r["exp2_rbp_paths_mc64"][cfg_name][m_key] for r in cse_rows], dtype=np.float64)
            by_k = {}
            for k_val in sorted(set(int(r["K"]) for r in cse_rows)):
                vk = np.array(
                    [r["exp2_rbp_paths_mc64"][cfg_name][m_key] for r in cse_rows if int(r["K"]) == k_val],
                    dtype=np.float64,
                )
                by_k[str(k_val)] = {
                    "n": int(len(vk)),
                    "mean": float(np.mean(vk)),
                    "std": float(np.std(vk)),
                }
            # Compare target_logit_drop vs delta_d_t_eff discrepancy (non-target shift leakage)
            per_metric[m_key] = {
                "all_occlusions_mean": float(np.mean(v_all)),
                "all_occlusions_std": float(np.std(v_all)),
                "cse_core_mean": float(np.mean(v_cse)),
                "cse_core_std": float(np.std(v_cse)),
                "cse_core_cv": float(np.std(v_cse) / max(abs(float(np.mean(v_cse))), 1e-12)),
                "cse_core_iqr": float(np.percentile(v_cse, 75) - np.percentile(v_cse, 25)),
                "spearman_with_K_all": _safe_spearman(v_all, all_K),
                "spearman_with_K_cse_core": _safe_spearman(v_cse, cse_K),
                "spearman_with_wt_pau_all": _safe_spearman(v_all, all_wt_p),
                "spearman_with_wt_pau_cse_core": _safe_spearman(v_cse, cse_wt_p),
                "cse_core_by_K": by_k,
            }
        # Direct gap between target_logit_drop and delta_d_t_eff (caused by non-target PAS shifts / zero-centering)
        v_s_all = np.array([r["exp2_rbp_paths_mc64"][cfg_name]["target_logit_drop"] for r in all_occ_rows], dtype=np.float64)
        v_dt_all = np.array([r["exp2_rbp_paths_mc64"][cfg_name]["delta_d_t_eff"] for r in all_occ_rows], dtype=np.float64)
        per_metric["abs_gap_target_logit_drop_vs_delta_d_t_eff"] = _error_stats(v_s_all - v_dt_all)
        metric_stability[cfg_name] = per_metric

    # Compact per-occlusion export (drop raw index lists from motif_audit to keep JSON tidy)
    compact_loci = []
    for loc in locus_results:
        loc_c = {k: v for k, v in loc.items() if k != "occlusions"}
        occs_c = []
        for occ in loc["occlusions"]:
            occ_c = dict(occ)
            ma = dict(occ["motif_creation_audit"])
            ma.pop("rloc_mean_gt005_indices", None)
            ma.pop("rloc_mean_gt010_indices", None)
            occ_c["motif_creation_audit"] = ma
            occs_c.append(occ_c)
        loc_c["occlusions"] = occs_c
        compact_loci.append(loc_c)

    payload = {
        "gate": "P0-A_zero_training_mc_simulator_and_rbp_path_isolation",
        "zero_leakage_contract": {
            "split_used": "locus_split == 1 (chr18-19 dev only)",
            "chr20_22_touched": False,
            "literature_apa_aso_benchmark_touched": False,
            "checkpoints_modified": False,
            "exclusions_file": str(EXCLUSIONS_JSON.relative_to(ROOT)),
            "verified_zero_symbol_overlap": True,
            "verified_zero_ensg_overlap": True,
        },
        "config": {
            "unified_checkpoint": str(CKPT_UNIFIED.relative_to(ROOT)),
            "rbp_checkpoint": str(CKPT_RBP.relative_to(ROOT)),
            "cell_state": f"GTEx_{state_tissue}",
            "occlusion_specs": [
                {"name": n, "rel_cse_start": s, "rel_cse_end": e, "length_nt": e - s}
                for n, s, e in OCCLUSION_SPECS
            ],
            "model_metadata": model_meta,
            "total_runtime_sec": round(total_runtime_sec, 2),
        },
        "dev_locus_selection_audit": selection_audit,
        "sanity_wt_noop": sanity_noop,
        "experiment1_mc_convergence_and_simulator_audit": exp1,
        "experiment2_rbp_path_isolation_and_motif_audit": {
            "path_summary_mc64": path_summary,
            "drift_attribution_M2_to_M3": drift_attribution,
            "motif_creation_audit": motif_creation_summary,
            "metric_stability_across_K": metric_stability,
        },
        "per_locus_results": compact_loci,
    }
    _assert_finite_json(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnostic Gate P0-A: Zero-Training MC Simulator & RBP Path Isolation"
    )
    parser.add_argument("--n-loci", type=int, default=24, help="Number of dev loci (default: 24)")
    parser.add_argument(
        "--n-conv",
        type=int,
        default=7,
        help="Stratified loci cohort (1 per K=2..8) for full MC=256 Sync + full MC=256 Legacy (default: 7)",
    )
    parser.add_argument("--workers", type=int, default=6, help="CPU worker processes (default: 6)")
    parser.add_argument("--mc-seed", type=int, default=42, help="Base MC seed matching aso_operator.py")
    parser.add_argument("--state-tissue", type=str, default="Whole_Blood", help="GTEx tissue state")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSON), help="Output JSON path")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print(
        f"=== [P0-A Diagnostic | n_loci={args.n_loci} | n_conv_mc256={args.n_conv} "
        f"| workers={args.workers} | state=GTEx_{args.state_tissue}] ===",
        flush=True,
    )

    # Verify exactness of local-patch Conv1d cache before running
    patch_diff = verify_local_patch_exactness()
    print(f"[Self-Test] Exact local-patch RBP max_abs_diff = {patch_diff:.3e} (< 1e-5 OK)", flush=True)

    # Read frozen model metadata
    ck_u = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
    sd_u = ck_u["model_state_dict"]
    model_meta = {
        "geo_uses_rbp": bool(ck_u["config"].get("geo_uses_rbp", False)),
        "rbp_geo_gate_raw": float(sd_u["rbp_geo_gate"]) if "rbp_geo_gate" in sd_u else None,
        "rbp_geo_gate_eff": (
            float(torch.tanh(sd_u["rbp_geo_gate"]) * 0.25) if "rbp_geo_gate" in sd_u else None
        ),
        "alpha_cis": float(F.softplus(sd_u["theta_cis"])),
        "alpha_band": float(F.softplus(sd_u["theta_band"])),
    }

    meta = json.loads(P2_META.read_text(encoding="utf-8"))
    rbp_names = list(meta["rbp_126_names"])

    # Step 1: Zero-leakage dev locus selection
    selected, sel_audit = select_dev_loci(
        n_loci=args.n_loci,
        n_conv=args.n_conv,
        state_tissue=args.state_tissue,
        workers=args.workers,
    )
    print(
        f"[Select] Picked {len(selected)} loci ({len(selected)*3} occlusions), "
        f"K_counts={sel_audit['selected_k_counts']}, "
        f"aff1024_pairs_all={sel_audit['selected_total_aff1024_pairs_all']}, "
        f"conv_cohort={sel_audit['n_mc256_legacy_cohort_loci']} loci "
        f"({sel_audit['selected_total_aff1024_pairs_conv_cohort']} pairs)",
        flush=True,
    )

    # Step 2: Extract hg38.2bit sequences & verify bit-exact match with H5
    jobs = build_jobs_from_twobit(selected, mc_seed=args.mc_seed)
    # Sort heaviest jobs first (MC=256 cohort first) for optimal multiprocess load balancing!
    jobs_sorted = sorted(
        jobs,
        key=lambda j: (1 if j["run_full_legacy"] else 0, j["K"], j["locus_idx"]),
        reverse=True,
    )

    # Step 3: Execute per-locus MC & RBP path experiments with dynamic completion reporting
    from concurrent.futures import as_completed

    locus_results: list[dict[str, Any]] = []
    if args.workers > 1 and len(jobs_sorted) > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(args.state_tissue,),
        ) as pool:
            futs = [pool.submit(_eval_one_locus_worker, jb) for jb in jobs_sorted]
            for idx_done, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                locus_results.append(res)
                tag = "MC256+LEG" if res["has_full_legacy"] else "MC64-SYNC"
                print(
                    f"  [{idx_done:2d}/{len(jobs_sorted)}] {res['symbol']:<12s} "
                    f"({res['chrom']}{res['strand']}, K={res['K']}, t={res['target_pas_idx']}, "
                    f"wtPAU={res['wt_baseline']['pau_target']:.3f}, {tag}) "
                    f"noop={res['wt_noop_max_abs_dev']:.1e} ({res['runtime_sec']:.1f}s)",
                    flush=True,
                )
    else:
        _init_worker(args.state_tissue)
        for idx_done, jb in enumerate(jobs_sorted, start=1):
            res = _eval_one_locus_worker(jb)
            locus_results.append(res)
            tag = "MC256+LEG" if res["has_full_legacy"] else "MC64-SYNC"
            print(
                f"  [{idx_done:2d}/{len(jobs_sorted)}] {res['symbol']:<12s} "
                f"({res['chrom']}{res['strand']}, K={res['K']}, t={res['target_pas_idx']}, "
                f"wtPAU={res['wt_baseline']['pau_target']:.3f}, {tag}) "
                f"noop={res['wt_noop_max_abs_dev']:.1e} ({res['runtime_sec']:.1f}s)",
                flush=True,
            )

    # Restore deterministic locus_idx order
    locus_results.sort(key=lambda r: (r["K"], r["locus_idx"]))
    total_dt = time.time() - t0

    payload = aggregate_results(
        locus_results=locus_results,
        selection_audit=sel_audit,
        rbp_names=rbp_names,
        state_tissue=args.state_tissue,
        patch_max_diff=patch_diff,
        total_runtime_sec=total_dt,
        model_meta=model_meta,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = json.dumps(payload, indent=2, allow_nan=False)
    out_path.write_text(out_text + "\n", encoding="utf-8")
    # Re-parse to guarantee strict RFC-8259 validity
    json.loads(out_path.read_text(encoding="utf-8"))
    print(f"[Done] Wrote strict RFC-8259 JSON to {out_path} in {total_dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
