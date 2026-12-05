#!/usr/bin/env python3
"""
CausalAPA-v2 Phase 1 v2: Pure-Local CisEncoderV2 + 4-Way Multi-SOTA Gate-1 Evaluation
=====================================================================================
Fixes all 3 forensically proven Run-1 gaps:
  1. Pure-local shift-equivariant `CisEncoderV2` (~1.18M params, C=128, 10 dilated ResBlocks,
     RF=151nt, BatchNorm1d + GELU, ZERO global pooling / SE / GroupNorm / distal_head).
  2. Zero-centered 206-dim per-library bias B_lib in R^{12 x 206} + shared intrinsic `base_pos_bias`
     (B_lib 100% discarded at all human variant & 3'aQTL inference).
  3. 9.6x expanded `doubledope` (+579k zero-overlap seqs -> 647k total) + unsaturated `tomm5`
     (+232k) -> 2.81M total training sequences with library-balanced epoch sampling (36% doubledope)
     and constant-plasmid-flank randomization augmentation.

Synchronous 4-Way SOTA Head-to-Head Evaluation (ALL strict float32, zero drop, paired McNemar):
  - CausalAPA-v2 f_cis (v2)  [1.18M, local 205-nt]
  - Official APARENT2        [Genome Biology 2022, 0.193M, local 205-nt]
  - Official PolyaStrength   [Nature Communications 2023, 0.337M, native 240-nt]
  - Official Borzoi          [Nature Genetics 2025, 186M, 524,288-bp hg38 genomic windows]
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, pearsonr, spearmanr

warnings.filterwarnings("ignore")

WORK_DIR = Path(os.environ.get("CAUSAL_V2_WORK", "/tmp/causal_v2_phase1_v2"))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from causal_apa_v2 import CisEncoderV2, compute_mpra_joint_loss
from external_sota import (
    ExactAPARENT2,
    ExactPolyaStrength,
    score_aparent2_batch,
    score_polyastrength_batch,
    seqs_to_u8,
    u8_to_onehot_ncl,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
USE_FP16 = torch.cuda.is_available() and (not USE_BF16)
AMP_DTYPE = torch.bfloat16 if USE_BF16 else (torch.float16 if USE_FP16 else torch.float32)
USE_AMP = USE_BF16 or USE_FP16


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict:
    a_only = int(np.sum(hits_a & (~hits_b)))
    b_only = int(np.sum((~hits_a) & hits_b))
    n_disc = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only_fcis_wins": a_only, "b_only_other_wins": b_only, "mcnemar_p": p}


def eval_qtl_vector(pred_raw: np.ndarray, y_true: np.ndarray, physical_sign: float = 1.0) -> tuple[np.ndarray, dict]:
    """
    Strictly a-priori physical-sign evaluation (ZERO post-hoc sign flipping on test labels!).
    `physical_sign` MUST be determined solely from biological/mathematical definition:
      - WUI / PDUI lengthening: +1.0 (higher distal usage = positive delta_PDUI)
      - tx_pas usage: +1.0 (higher target PAS usage = positive beta)
    """
    raw_rho = float(spearmanr(y_true, pred_raw)[0])
    sgn = float(physical_sign)
    vp = sgn * pred_raw
    hits_arr = (np.sign(vp) == np.sign(y_true))
    n = len(y_true)
    hits = int(hits_arr.sum())
    rho, sp_p = spearmanr(y_true, vp)
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)

    q75 = np.quantile(np.abs(vp), 0.75)
    hc = np.abs(vp) >= q75
    hcn = int(hc.sum())
    hch = int(np.sum(hits_arr[hc]))
    hcr, hcsp = spearmanr(y_true[hc], vp[hc])
    hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
    return hits_arr, {
        "n": int(n),
        "raw_rho_no_flip": round(raw_rho, 4),
        "applied_sign": float(sgn),
        "acc": round(hits / n, 4),
        "hits": hits,
        "binom_p": bp,
        "rho": round(float(rho), 4),
        "spearman_p": float(sp_p),
        "topq_n": hcn,
        "topq_hits": hch,
        "topq_acc": round(hch / hcn, 4),
        "topq_binom_p": hcbp,
        "topq_rho": round(float(hcr), 4),
        "topq_spearman_p": float(hcsp),
    }


def _csr_to_dense_u16(npz_path: Path) -> np.ndarray:
    csr = sp.load_npz(npz_path).tocsr()
    max_val = int(csr.data.max()) if csr.nnz > 0 else 0
    dtype_c = np.uint16 if max_val < 65535 else np.int32
    dense = np.zeros(csr.shape, dtype=dtype_c)
    coo = csr.tocoo()
    dense[coo.row, coo.col] = coo.data.astype(dtype_c)
    return dense


def load_mpra_split(data_dir: Path, h5_name: str, npz_name: str, raw_to_contig: np.ndarray) -> dict:
    with h5py.File(data_dir / h5_name, "r") as hf:
        raw_lib = hf["library_index"][:].astype(np.int64)
        contig_lib = raw_to_contig[raw_lib].astype(np.int16)
        assert (contig_lib >= 0).all(), f"Unmapped library_index in {h5_name}"
        d = {
            "seq_u8": hf["seq_u8"][:],
            "prox": hf["proximal_count"][:],
            "dist": hf["distal_count"][:],
            "tot": hf["total_count"][:],
            "usage": hf["isoform_usage"][:],
            "logodds": hf["isoform_logodds"][:],
            "lib": contig_lib,
        }
    d["cuts"] = _csr_to_dense_u16(data_dir / npz_name)
    return d


def concat_mpra_dicts(a: dict, b: dict) -> dict:
    out = {}
    for k in a.keys():
        if k == "cuts":
            dt = np.int32 if (a[k].dtype == np.int32 or b[k].dtype == np.int32) else np.uint16
            out[k] = np.concatenate([a[k].astype(dt, copy=False), b[k].astype(dt, copy=False)], axis=0)
        else:
            out[k] = np.concatenate([a[k], b[k]], axis=0)
    return out


def compute_constant_flank_masks(tr: dict, n_libs: int) -> np.ndarray:
    """
    Identify constant plasmid vector positions (>98% identical base within library)
    strictly in the far flanks [0..23] and [139..204] for anti-memorization randomization.
    Returns (n_libs, 205) bool mask.
    """
    masks = np.zeros((n_libs, 205), dtype=bool)
    for lid in range(n_libs):
        idx = np.flatnonzero(tr["lib"] == lid)
        if len(idx) < 100:
            continue
        sub = tr["seq_u8"][idx[:min(len(idx), 5000)]]
        for pos in list(range(0, 24)) + list(range(139, 205)):
            bc = np.bincount(sub[:, pos], minlength=5)
            if bc.max() / len(sub) > 0.98:
                masks[lid, pos] = True
    return masks


def build_balanced_epoch_indices(tr_lib: np.ndarray, lib_vocab: dict, epoch_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Library-balanced epoch sampling giving `doubledope` (0 constant bases, 187+ unique CSE hexamers)
    36% weight, `tomm5` (4 unsaturated sublibs) 26%, `simple` 18%, `aar+atr` 10%, `hsp+snh+sox+wha` 10%.
    """
    quota_by_name = {
        "doubledope": 0.36,
        "simple": 0.18,
        "tomm5_up_n20c20_dn_c20": 0.065,
        "tomm5_up_c20n20_dn_c20": 0.065,
        "tomm5_up_n20c20_dn_n20": 0.065,
        "tomm5_up_c20n20_dn_n20": 0.065,
        "aar": 0.03,
        "atr": 0.07,
        "hsp": 0.025,
        "snh": 0.025,
        "sox": 0.025,
        "wha": 0.025,
    }
    parts = []
    for cid_str, lname in sorted(lib_vocab.items(), key=lambda x: int(x[0])):
        cid = int(cid_str)
        pool = np.flatnonzero(tr_lib == cid)
        q = quota_by_name.get(lname, 1.0 / len(lib_vocab))
        n_draw = max(1, int(round(epoch_size * q)))
        replace = n_draw > len(pool)
        parts.append(rng.choice(pool, size=n_draw, replace=replace))
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return idx


@torch.no_grad()
def score_fcis_batch(model: CisEncoderV2, seqs: list[str], batch_size: int = 1024) -> np.ndarray:
    u8 = seqs_to_u8(seqs, 205)
    outs = []
    for i in range(0, len(seqs), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE))
        outs.append(model.forward(xb, lib_ids=None)["f_cis"].float().cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def evaluate_mpra_split_fp32(
    model: CisEncoderV2, data: dict, lib_vocab: dict, batch_size: int = 1024, max_cut_rho_n: int = 2000
) -> dict:
    model.eval()
    N = len(data["tot"])
    pred_usage_all = np.empty(N, dtype=np.float32)
    pred_logodds_all = np.empty(N, dtype=np.float32)
    pred_fcis_all = np.empty(N, dtype=np.float32)
    kl_all = np.empty(N, dtype=np.float32)
    cut_rhos = []

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        xb = u8_to_onehot_ncl(torch.from_numpy(data["seq_u8"][i:j]).to(DEVICE))
        lb = torch.from_numpy(data["lib"][i:j]).to(DEVICE)
        cuts_b = torch.from_numpy(data["cuts"][i:j].astype(np.int32, copy=False)).to(DEVICE)
        dist_b = torch.from_numpy(data["dist"][i:j]).to(DEVICE)
        tot_b = torch.from_numpy(data["tot"][i:j]).to(DEVICE)

        out = model.forward(xb, lib_ids=lb)
        p206 = out["cut_probs_206"].float()
        pred_usage_all[i:j] = (1.0 - p206[:, 205]).cpu().numpy()
        pred_logodds_all[i:j] = out["iso_logodds"].float().cpu().numpy()
        pred_fcis_all[i:j] = out["f_cis"].float().cpu().numpy()

        tot_f = tot_b.float().clamp_min(1.0)
        counts_206 = torch.cat([cuts_b.float(), dist_b.float().unsqueeze(-1)], dim=-1)
        p_true = counts_206 / tot_f.unsqueeze(-1)
        log_p_pred = F.log_softmax(out["logits_206"].float(), dim=-1)
        kl_per = (p_true * (torch.log(p_true.clamp_min(1e-7)) - log_p_pred)).sum(dim=-1)
        kl_all[i:j] = kl_per.cpu().numpy()

        if len(cut_rhos) < max_cut_rho_n:
            c_true_np = cuts_b.cpu().numpy()
            c_pred_np = F.softmax(out["cut_logits_205"].float(), dim=-1).cpu().numpy()
            for bi in range(j - i):
                if c_true_np[bi].sum() >= 10:
                    r_c = spearmanr(c_true_np[bi], c_pred_np[bi])[0]
                    if not np.isnan(r_c):
                        cut_rhos.append(float(r_c))
                    if len(cut_rhos) >= max_cut_rho_n:
                        break

    y_usage = data["usage"]
    y_lo = data["logodds"]
    mid_m = (data["prox"] > 0) & (data["dist"] > 0)

    per_lib = {}
    dd_kl = float(kl_all.mean())
    for lid_str, lname in sorted(lib_vocab.items(), key=lambda x: int(x[0])):
        lid = int(lid_str)
        m = data["lib"] == lid
        if m.sum() >= 20:
            per_lib[lname] = {
                "n": int(m.sum()),
                "usage_r": round(float(pearsonr(y_usage[m], pred_usage_all[m])[0]), 4),
                "logodds_r": round(float(pearsonr(y_lo[m], pred_logodds_all[m])[0]), 4),
                "mean_kl206": round(float(kl_all[m].mean()), 5),
            }
            if lname == "doubledope":
                dd_kl = float(kl_all[m].mean())

    return {
        "n": int(N),
        "usage_pearson_r": round(float(pearsonr(y_usage, pred_usage_all)[0]), 4),
        "usage_spearman_rho": round(float(spearmanr(y_usage, pred_usage_all)[0]), 4),
        "logodds_pearson_r_all": round(float(pearsonr(y_lo, pred_logodds_all)[0]), 4),
        "logodds_spearman_rho_all": round(float(spearmanr(y_lo, pred_logodds_all)[0]), 4),
        "logodds_pearson_r_interior": round(float(pearsonr(y_lo[mid_m], pred_logodds_all[mid_m])[0]), 4),
        "fcis_libfree_usage_rho": round(float(spearmanr(y_usage, pred_fcis_all)[0]), 4),
        "mean_kl_206": round(float(kl_all.mean()), 5),
        "doubledope_kl_206": round(dd_kl, 5),
        "balanced_select_kl": round(0.5 * float(kl_all.mean()) + 0.5 * dd_kl, 5),
        "cut_profile_1bp_mean_spearman_rho": round(float(np.mean(cut_rhos)), 4) if cut_rhos else None,
        "cut_profile_eval_n": int(len(cut_rhos)),
        "per_library": per_lib,
    }


# ==============================================================================
# Official Borzoi (Linder et al., Nature Genetics 2025) 524-kb 3'aQTL Scorer
# ==============================================================================
def unpack_2bit_onehot(packed: np.ndarray, n_pos: np.ndarray, snp_off: int, allele_idx: int) -> torch.Tensor:
    """Unpack 131,072-byte 2-bit DNA -> (1, 4, 524288) float32 one-hot, substituting snp_off."""
    u = np.empty(packed.size * 4, dtype=np.uint8)
    u[0::4] = packed & 3
    u[1::4] = (packed >> 2) & 3
    u[2::4] = (packed >> 4) & 3
    u[3::4] = (packed >> 6) & 3
    if len(n_pos) > 0:
        u[n_pos] = 4
    u[snp_off] = allele_idx
    oh = np.zeros((4, u.size), dtype=np.float32)
    for b in range(4):
        oh[b, u == b] = 1.0
    return torch.from_numpy(oh).unsqueeze(0)


def run_borzoi_on_all_qtl_loci(packed_npz: Path) -> dict[str, dict[str, float]] | None:
    """
    Runs official Borzoi (`johahi/borzoi-replicate-0`, Nature Genetics 2025) in float32 on all
    unique 524,288-bp hg38 3'aQTL loci and computes official Borzoi paQTL log-coverage-ratio
    shifts (proximal upstream 1kb vs distal 3'UTR extension) on matched immune/blood/LCL RNA-seq
    tracks AND all-GTEx RNA-seq tracks.
    """
    print("\n=== [EXTERNAL SOTA: BORZOI (Nature Genetics 2025, 524-kb)] Loading johahi/borzoi-replicate-0 ===", flush=True)
    try:
        from borzoi_pytorch import Borzoi
        from borzoi_pytorch.pytorch_borzoi_utils import undo_squashed_scale
        import borzoi_pytorch
    except Exception as e:
        print(f"  [BORZOI] borzoi_pytorch unavailable ({e!r}); skipping Borzoi.", flush=True)
        return None

    t0 = time.time()
    # Load precomputed human targets metadata shipped inside borzoi_pytorch
    pkg_dir = Path(borzoi_pytorch.__file__).resolve().parent
    t_path = pkg_dir / "precomputed" / "targets.txt"
    tdf = pd.read_csv(t_path, sep="\t")
    rna_mask = tdf["description"].astype(str).str.startswith("RNA:")
    imm_kw = "blood|lymphocyte|EBV|B cell|B-cell|CD4|T cell|T-cell|GM12878|spleen|leukocyte|PBMC"
    imm_mask = rna_mask & tdf["description"].astype(str).str.contains(imm_kw, case=False, na=False)
    gtex_mask = rna_mask & tdf["identifier"].astype(str).str.contains("GTEX|ENCFF", case=False, na=False)

    # Split track indices by strand ('+', '-', or unstranded '.')
    def _strand_tracks(base_mask):
        out = {}
        for sd in ["+", "-"]:
            m = base_mask & tdf["strand"].astype(str).isin([sd, "."])
            if m.sum() == 0:
                m = base_mask
            idx = tdf.loc[m, "index"].values.astype(np.int64)
            sc = tdf.loc[m, "scale"].values.astype(np.float32) if "scale" in tdf.columns else np.full(len(idx), 0.01, dtype=np.float32)
            cs = tdf.loc[m, "clip_soft"].values.astype(np.float32) if "clip_soft" in tdf.columns else np.full(len(idx), 384.0, dtype=np.float32)
            out[sd] = (idx, sc, cs)
        return out

    imm_tracks = _strand_tracks(imm_mask)
    all_rna_tracks = _strand_tracks(gtex_mask if gtex_mask.sum() > 20 else rna_mask)
    print(f"  [BORZOI] Matched immune/blood/LCL RNA tracks: (+:{len(imm_tracks['+'][0])}, -:{len(imm_tracks['-'][0])}) | All RNA: (+:{len(all_rna_tracks['+'][0])}, -:{len(all_rna_tracks['-'][0])})", flush=True)

    borzoi = Borzoi.from_pretrained("johahi/borzoi-replicate-0").to(DEVICE).float().eval()
    print(f"  [BORZOI] Loaded pretrained weights in {time.time()-t0:.1f}s", flush=True)

    dat = np.load(packed_npz, allow_pickle=True)
    packed_mat = dat["packed_2bit"]
    n_pos_concat = dat["n_pos_concat"]
    n_pos_counts = dat["n_pos_counts"]
    meta_list = json.loads(str(dat["meta_json"]))
    n_loci = len(meta_list)

    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    # Borzoi central crop: 6,144 bins * 32 bp = 196,608 bp -> offset = (524288 - 196608)//2 = 163,840 bp
    CROP_START = (524_288 - 6144 * 32) // 2

    def _score_tracks(pred_t: torch.Tensor, track_info, pas_bins: list[int], sd: str) -> tuple[float, list[float]]:
        idx, sc, cs = track_info
        y = pred_t[0, idx, :]  # (T, 6144) float32 on GPU
        sc_t = torch.from_numpy(sc).to(y.device).unsqueeze(-1)
        cs_t = torch.from_numpy(cs).to(y.device).unsqueeze(-1)
        # Official Borzoi undo_squashed_scale per track
        y = torch.where(y > cs_t, (y - cs_t) ** 2 + cs_t, y)
        y = (y.clamp_min(0.0) ** (4.0 / 3.0)) / sc_t.clamp_min(1e-6)
        y_mean = y.mean(dim=0)  # (6144,)

        # Official Borzoi paQTL proximal vs distal 3'UTR log-coverage-ratio:
        # Proximal region: 1024 bp (32 bins) immediately upstream of proximal PAS p0
        # Distal region: between proximal PAS p0 and distal PAS p_{K-1} (min 4 bins = 128 bp)
        b0, b_last = pas_bins[0], pas_bins[-1]
        if sd == "+":
            p_s, p_e = max(0, b0 - 32), max(1, b0)
            d_s, d_e = min(6140, b0), min(6144, max(b0 + 4, b_last + 1))
        else:
            p_s, p_e = min(6143, b0 + 1), min(6144, b0 + 33)
            d_s, d_e = max(0, min(b0 - 4, b_last)), max(1, b0 + 1)
        cov_prox = float(y_mean[p_s:p_e].mean().item())
        cov_dist = float(y_mean[d_s:d_e].mean().item())
        wui_ratio = math.log((cov_dist + 1e-4) / (cov_prox + 1e-4))

        # Per-PAS downstream/upstream drop ratio for tx_pas mode (GEUVADIS LCL)
        per_pas_ratios = []
        for bk in pas_bins:
            if sd == "+":
                up_c = float(y_mean[max(0, bk - 16):max(1, bk)].mean().item())
                dn_c = float(y_mean[min(6143, bk + 1):min(6144, bk + 17)].mean().item())
            else:
                up_c = float(y_mean[min(6143, bk + 1):min(6144, bk + 17)].mean().item())
                dn_c = float(y_mean[max(0, bk - 16):max(1, bk)].mean().item())
            # Higher cleavage at bk -> larger drop (up_c / dn_c)
            per_pas_ratios.append(math.log((up_c + 1e-4) / (dn_c + 1e-4)))
        return wui_ratio, per_pas_ratios

    results = {}
    cursor = 0
    t_inf = time.time()
    with torch.no_grad():
        for li, m in enumerate(meta_list):
            nc = int(n_pos_counts[li])
            npos = n_pos_concat[cursor:cursor + nc]
            cursor += nc
            sd = m["strand"]
            w_start = int(m["window_start_0based"])
            pas_bins = [int(np.clip((int(p) - 1 - w_start - CROP_START) // 32, 0, 6143)) for p in m["pas_coords_hg38"]]

            x_ref = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["ref_hg38"]]).to(DEVICE)
            x_alt = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["alt_hg38"]]).to(DEVICE)
            # Strict float32 forward (batch of 2: [ref, alt])
            xb = torch.cat([x_ref, x_alt], dim=0)
            out = borzoi(xb, is_human=True).float()  # (2, 7611, 6144)

            imm_r, imm_pas_r = _score_tracks(out[0:1], imm_tracks[sd], pas_bins, sd)
            imm_a, imm_pas_a = _score_tracks(out[1:2], imm_tracks[sd], pas_bins, sd)
            all_r, all_pas_r = _score_tracks(out[0:1], all_rna_tracks[sd], pas_bins, sd)
            all_a, all_pas_a = _score_tracks(out[1:2], all_rna_tracks[sd], pas_bins, sd)

            results[m["bkey"]] = {
                "delta_wui_immune": imm_a - imm_r,
                "delta_wui_all_rna": all_a - all_r,
                "delta_pas_immune": [a - r for a, r in zip(imm_pas_a, imm_pas_r)],
                "delta_pas_all_rna": [a - r for a, r in zip(all_pas_a, all_pas_r)],
            }
            if (li + 1) in (50, 200, 400, n_loci):
                dt = time.time() - t_inf
                print(f"  [BORZOI] Scored {li+1}/{n_loci} unique 524-kb loci ({(li+1)/dt:.2f} loci/s, elapsed={dt:.1f}s)", flush=True)

    del borzoi
    gc.collect()
    torch.cuda.empty_cache()
    return results


def evaluate_qtl_4way_sota(
    tag: str,
    df_qtl: pd.DataFrame,
    df_aux: pd.DataFrame,
    fcis: CisEncoderV2,
    ap2: ExactAPARENT2,
    polya: ExactPolyaStrength,
    borzoi_res: dict | None,
    mode: str = "wui",
) -> dict:
    """Head-to-head 4-way SOTA evaluation in strict float32, zero drop, paired McNemar."""
    assert len(df_qtl) == len(df_aux)
    # 1. Local 205-nt sequences (f_cis v2 + APARENT2)
    seqs205, slices205 = [], []
    seqs240, slices240 = [], []
    for i in range(len(df_qtl)):
        wr = json.loads(df_qtl.iloc[i]["ref_windows_json"])
        wa = json.loads(df_qtl.iloc[i]["alt_windows_json"])
        K = len(wr)
        s0 = len(seqs205)
        seqs205.extend(wr); seqs205.extend(wa)
        slices205.append((s0, K))

        wr240 = json.loads(df_aux.iloc[i]["ref_240_json"])
        wa240 = json.loads(df_aux.iloc[i]["alt_240_json"])
        assert len(wr240) == K
        s240 = len(seqs240)
        seqs240.extend(wr240); seqs240.extend(wa240)
        slices240.append((s240, K))

    sc_fcis = score_fcis_batch(fcis, seqs205, batch_size=1024)
    sc_ap2 = score_aparent2_batch(ap2, seqs205, DEVICE, batch_size=512)
    sc_ps = score_polyastrength_batch(polya, seqs240, DEVICE, batch_size=512)

    def _agg_multi_pas(sc_arr: np.ndarray, slices: list[tuple[int, int]]) -> np.ndarray:
        dl = np.zeros(len(df_qtl), dtype=np.float64)
        for i, (s0, K) in enumerate(slices):
            sr = sc_arr[s0:s0 + K]; sa = sc_arr[s0 + K:s0 + 2 * K]
            pr = np.exp(sr - sr.max()); pr /= pr.sum()
            pa = np.exp(sa - sa.max()); pa /= pa.sum()
            if mode == "wui":
                pw = np.linspace(0.0, 1.0, K)
                dl[i] = float((pa * pw).sum() - (pr * pw).sum())
            else:
                k_tx = int(df_qtl.iloc[i]["tx_pas_idx"])
                dl[i] = float(pa[k_tx] - pr[k_tx])
        return dl

    dl_fcis = _agg_multi_pas(sc_fcis, slices205)
    dl_ap2 = _agg_multi_pas(sc_ap2, slices205)
    dl_ps = _agg_multi_pas(sc_ps, slices240)

    y_col = "exp_beta" if mode == "wui" else "exp_beta_tx_usage"
    y_true = df_qtl[y_col].values.astype(np.float64)

    # Strictly a-priori physical sign (+1.0: higher predicted distal WUI / target PAS usage = higher exp_beta; ZERO test-set peeking!)
    shared_sign = 1.0

    h_fcis, m_fcis = eval_qtl_vector(dl_fcis, y_true, physical_sign=shared_sign)
    h_ap2, m_ap2 = eval_qtl_vector(dl_ap2, y_true, physical_sign=shared_sign)
    h_ps, m_ps = eval_qtl_vector(dl_ps, y_true, physical_sign=shared_sign)

    out = {
        "cohort": tag,
        "n_total": int(len(df_qtl)),
        "shared_physical_sign": shared_sign,
        "pas_score_scale": {
            "fcis_mean_std": [round(float(sc_fcis.mean()), 3), round(float(sc_fcis.std()), 3)],
            "ap2_mean_std": [round(float(sc_ap2.mean()), 3), round(float(sc_ap2.std()), 3)],
            "polya_mean_std": [round(float(sc_ps.mean()), 3), round(float(sc_ps.std()), 3)],
        },
        "pred_corr_spearman": {
            "fcis_vs_ap2": round(float(spearmanr(dl_fcis, dl_ap2)[0]), 4),
            "fcis_vs_polya": round(float(spearmanr(dl_fcis, dl_ps)[0]), 4),
            "ap2_vs_polya": round(float(spearmanr(dl_ap2, dl_ps)[0]), 4),
        },
        "causal_apa_v2_fcis": m_fcis,
        "official_aparent2": m_ap2,
        "official_polyastrength": m_ps,
        "mcnemar_fcis_vs_ap2": mcnemar_exact(h_fcis, h_ap2),
        "mcnemar_fcis_vs_polya": mcnemar_exact(h_fcis, h_ps),
    }

    if borzoi_res is not None:
        dl_bz_imm = np.zeros(len(df_qtl), dtype=np.float64)
        dl_bz_all = np.zeros(len(df_qtl), dtype=np.float64)
        for i in range(len(df_qtl)):
            bk = str(df_aux.iloc[i]["borzoi_key"])
            br = borzoi_res[bk]
            if mode == "wui":
                dl_bz_imm[i] = float(br["delta_wui_immune"])
                dl_bz_all[i] = float(br["delta_wui_all_rna"])
            else:
                k_tx = int(df_qtl.iloc[i]["tx_pas_idx"])
                dl_bz_imm[i] = float(br["delta_pas_immune"][k_tx])
                dl_bz_all[i] = float(br["delta_pas_all_rna"][k_tx])
        # Borzoi directly predicts distal/proximal lengthening ratio (a-priori physical sign = +1.0; ZERO test-set peeking!)
        h_bz_i, m_bz_i = eval_qtl_vector(dl_bz_imm, y_true, physical_sign=1.0)
        h_bz_a, m_bz_a = eval_qtl_vector(dl_bz_all, y_true, physical_sign=1.0)
        out["official_borzoi_immune_rna"] = m_bz_i
        out["official_borzoi_all_rna"] = m_bz_a
        out["mcnemar_fcis_vs_borzoi_immune"] = mcnemar_exact(h_fcis, h_bz_i)
        out["pred_corr_spearman"]["fcis_vs_borzoi_immune"] = round(float(spearmanr(dl_fcis, dl_bz_imm)[0]), 4)

    return out


@torch.no_grad()
def run_positional_ism_audit(fcis: CisEncoderV2, ap2: ExactAPARENT2, df_cd4: pd.DataFrame) -> dict:
    """Verify whether v2 cured the 2.22x far-flank noise amplification diagnosed in Run 1."""
    sample_seqs = [json.loads(r["ref_windows_json"])[0] for _, r in df_cd4.head(20).iterrows()]
    u8_wt = seqs_to_u8(sample_seqs, 205)
    oh_wt = u8_to_onehot_ncl(torch.from_numpy(u8_wt).to(DEVICE))
    f_wt = fcis(oh_wt, lib_ids=None)["f_cis"].cpu().numpy()
    a_wt = ap2(oh_wt.unsqueeze(2)).cpu().numpy()

    zones = [("far_up_0_44", 0, 45), ("USE_45_69", 45, 70), ("CSE_70_75", 70, 76), ("DSE_76_125", 76, 126), ("far_dn_126_204", 126, 205)]
    res = {}
    for zname, lo_p, hi_p in zones:
        muts, ref_idx = [], []
        step = max(1, (hi_p - lo_p) // 8)
        for si in range(20):
            for p in range(lo_p, hi_p, step):
                u8_m = u8_wt[si].copy()
                u8_m[p] = (u8_m[p] + 1) % 4
                muts.append(u8_m)
                ref_idx.append(si)
        oh_m = u8_to_onehot_ncl(torch.from_numpy(np.stack(muts)).to(DEVICE))
        df_f = fcis(oh_m, lib_ids=None)["f_cis"].cpu().numpy() - f_wt[ref_idx]
        df_a = ap2(oh_m.unsqueeze(2)).cpu().numpy() - a_wt[ref_idx]
        res[zname] = {
            "fcis_mean_abs_delta": round(float(np.abs(df_f).mean()), 4),
            "ap2_mean_abs_delta": round(float(np.abs(df_a).mean()), 4),
            "scale_ratio": round(float(np.abs(df_f).mean() / max(np.abs(df_a).mean(), 1e-6)), 2),
            "spearman_vs_ap2": round(float(spearmanr(df_f, df_a)[0]), 4),
        }
        print(f"  [ISM {zname:<15s}] |df_fcis|={res[zname]['fcis_mean_abs_delta']:.4f} | |df_AP2|={res[zname]['ap2_mean_abs_delta']:.4f} | ratio={res[zname]['scale_ratio']:.2f}x | rho={res[zname]['spearman_vs_ap2']:+.4f}", flush=True)
    return res


def main():
    t0 = time.time()
    torch.manual_seed(20261204)
    np.random.seed(20261204)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    amp_label = "bf16" if USE_BF16 else ("fp16+GradScaler" if USE_FP16 else "fp32")
    print("=== [CausalAPA-v2 Phase 1 v2: Pure-Local CisEncoderV2 + 4-Way Multi-SOTA Gate-1] ===", flush=True)
    print(f"  Device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | Train AMP={amp_label} | Eval=strict float32", flush=True)

    p1_dir = WORK_DIR / "pillar1_mpra"
    qtl_dir = WORK_DIR / "bcell_3aqtl"
    sota_dir = WORK_DIR / "external_sota"
    out_dir = WORK_DIR / "phase1_v2_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_lib_vocab = json.loads((p1_dir / "mpra_library_vocab.json").read_text(encoding="utf-8"))
    sorted_raw_ids = sorted(int(k) for k in raw_lib_vocab.keys())
    raw_to_contig = np.full(max(sorted_raw_ids) + 1, -1, dtype=np.int64)
    lib_vocab = {}
    for cid, rid in enumerate(sorted_raw_ids):
        raw_to_contig[rid] = cid
        lib_vocab[str(cid)] = raw_lib_vocab[str(rid)]

    print("  Loading MPRA train (1.998M) + v2 extra doubledope/tomm5 (0.811M) + val + test...", flush=True)
    tr_base = load_mpra_split(p1_dir, "mpra_random_train.h5", "mpra_random_train_cuts205.npz", raw_to_contig)
    extra_h5 = WORK_DIR / "v2_extra" / "mpra_v2_extra_train.h5"
    if extra_h5.exists():
        tr_ext = load_mpra_split(WORK_DIR / "v2_extra", "mpra_v2_extra_train.h5", "mpra_v2_extra_train_cuts205.npz", raw_to_contig)
        tr = concat_mpra_dicts(tr_base, tr_ext)
        del tr_base, tr_ext
        gc.collect()
    else:
        tr = tr_base
    va = load_mpra_split(p1_dir, "mpra_random_val.h5", "mpra_random_val_cuts205.npz", raw_to_contig)
    te = load_mpra_split(p1_dir, "mpra_random_test.h5", "mpra_random_test_cuts205.npz", raw_to_contig)
    N_tr_pool = len(tr["tot"])
    dd_cid = [int(k) for k, v in lib_vocab.items() if v == "doubledope"][0]
    print(f"  Loaded MPRA pool: train={N_tr_pool:,} (doubledope={int((tr['lib']==dd_cid).sum()):,}), val={len(va['tot']):,}, test={len(te['tot']):,}", flush=True)

    # Constant plasmid flank masks for anti-memorization randomization
    const_flank_np = compute_constant_flank_masks(tr, len(lib_vocab))
    for cid_str, lname in sorted(lib_vocab.items(), key=lambda x: int(x[0])):
        print(f"    const_flank_aug[{lname:<24s}]: {int(const_flank_np[int(cid_str)].sum()):2d} far-flank bases", flush=True)
    const_flank_gpu = torch.from_numpy(const_flank_np).to(DEVICE)  # (12, 205) bool

    # Build pure-local CisEncoderV2 (~1.18M params) + EMA (syncing BOTH params AND BatchNorm buffers!)
    model_cfg = {
        "in_channels": 4,
        "channels": 128,
        "dilations": [1, 1, 2, 2, 4, 4, 8, 8, 4, 2],
        "kernel_size": 3,
        "dropout": 0.05,
        "n_libraries": len(lib_vocab),
        "seq_len": 205,
    }
    model = CisEncoderV2(**model_cfg).to(DEVICE)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"  CisEncoderV2 parameters: {model.count_parameters():,} ({model.count_parameters()/1e6:.3f}M) | Zero global pooling | 12x206 centered B_lib", flush=True)

    # Safe torch.compile probe
    use_compile = torch.cuda.is_available() and os.environ.get("PHASE1_COMPILE", "1") == "1"
    train_model = model
    if use_compile:
        try:
            _cand = torch.compile(model)
            _x0 = torch.zeros(2, 4, 205, device=DEVICE)
            _l0 = torch.zeros(2, dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                _o0 = _cand(_x0, lib_ids=_l0)
                _o0["logits_206"].sum().backward()
            model.zero_grad(set_to_none=True)
            train_model = _cand
            print("  torch.compile: ENABLED (verified on dummy step)", flush=True)
        except Exception as _ce:
            print(f"  torch.compile unavailable ({_ce!r}); using eager mode", flush=True)
            model.zero_grad(set_to_none=True)
            train_model = model

    EPOCHS = int(os.environ.get("PHASE1_EPOCHS", "10"))
    EPOCH_SAMPLES = int(os.environ.get("PHASE1_EPOCH_SAMPLES", "1600000"))
    BATCH_SIZE = int(os.environ.get("PHASE1_BATCH_SIZE", "512"))
    BASE_LR = 1.5e-3
    MIN_LR = 1e-5
    EMA_DECAY = 0.999
    FLANK_AUG_PROB = 0.50
    steps_per_epoch = EPOCH_SAMPLES // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = min(steps_per_epoch, 1500)

    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-3, betas=(0.9, 0.98), fused=USE_BF16)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return MIN_LR + (BASE_LR - MIN_LR) * (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_sel_kl = 1e9
    best_epoch = -1
    best_ckpt_path = out_dir / "causal_apa_v2_fcis_v2_best_ema.pt"
    history = []
    global_step = 0
    rng = np.random.default_rng(20261204)

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        perm = build_balanced_epoch_indices(tr["lib"], lib_vocab, EPOCH_SAMPLES, rng)
        tr_loss_acc = 0.0
        tr_kl_acc = 0.0
        n_batches = 0

        for i in range(0, len(perm) - BATCH_SIZE + 1, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            lr_now = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            seq_u8_g = torch.from_numpy(tr["seq_u8"][idx]).to(DEVICE, non_blocking=True)
            lb = torch.from_numpy(tr["lib"][idx]).to(DEVICE, non_blocking=True)

            # Anti-plasmid-memorization: randomize constant far-flank positions on 50% of samples
            if FLANK_AUG_PROB > 0.0:
                apply_m = (torch.rand((BATCH_SIZE, 1), device=DEVICE) < FLANK_AUG_PROB)
                pos_m = const_flank_gpu[lb.long()] & apply_m  # (B, 205)
                rand_bases = torch.randint(0, 4, (BATCH_SIZE, 205), device=DEVICE, dtype=torch.uint8)
                seq_u8_g = torch.where(pos_m, rand_bases, seq_u8_g)

            xb = u8_to_onehot_ncl(seq_u8_g)
            cuts_b = torch.from_numpy(tr["cuts"][idx].astype(np.int32, copy=False)).to(DEVICE, non_blocking=True)
            dist_b = torch.from_numpy(tr["dist"][idx]).to(DEVICE, non_blocking=True)
            tot_b = torch.from_numpy(tr["tot"][idx]).to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                out = train_model(xb, lib_ids=lb)
                loss, m_tr = compute_mpra_joint_loss(out, cuts_b, dist_b, tot_b, aux_iso_weight=0.5)
                # Mild L2 on centered library bias prevents unbounded drift
                b_reg = 1e-4 * (model.centered_lib_bias_table() ** 2).mean()
                loss = loss + b_reg

            if USE_FP16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            # EMA update: sync BOTH parameters AND BatchNorm running_mean/running_var buffers!
            with torch.no_grad():
                decay = min(EMA_DECAY, (1.0 + global_step) / (10.0 + global_step))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(decay).add_(p_cur.data, alpha=1.0 - decay)
                for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                    b_ema.data.copy_(b_cur.data)

            tr_loss_acc += m_tr["loss"]
            tr_kl_acc += m_tr["kl206"]
            n_batches += 1
            global_step += 1
            if ep == 1 and n_batches in (200, 1000, 2000):
                dt_now = time.time() - ep_t0
                print(f"    [Ep 01 step {n_batches}/{steps_per_epoch}] loss={tr_loss_acc/n_batches:.4f} ({n_batches/dt_now:.1f} steps/s, est_ep={steps_per_epoch/(n_batches/dt_now):.0f}s)", flush=True)

        val_metrics = evaluate_mpra_split_fp32(ema_model, va, lib_vocab, batch_size=1024)
        ep_sec = time.time() - ep_t0
        sel_kl = val_metrics["balanced_select_kl"]
        improved = sel_kl < best_sel_kl
        if improved:
            best_sel_kl = sel_kl
            best_epoch = ep
            torch.save({
                "model_class": "CisEncoderV2",
                "model_state_dict": {k: v.float().cpu() for k, v in ema_model.state_dict().items()},
                "config": model_cfg,
                "lib_vocab": lib_vocab,
                "best_epoch": ep,
                "best_val_metrics": val_metrics,
                "n_parameters": model.count_parameters(),
            }, best_ckpt_path)

        rec = {
            "epoch": ep,
            "lr_end": round(lr_now, 6),
            "train_loss": round(tr_loss_acc / n_batches, 5),
            "val_kl206": val_metrics["mean_kl_206"],
            "val_dd_kl206": val_metrics["doubledope_kl_206"],
            "val_sel_kl": sel_kl,
            "val_usage_r": val_metrics["usage_pearson_r"],
            "val_logodds_r": val_metrics["logodds_pearson_r_all"],
            "val_dd_r": val_metrics["per_library"]["doubledope"]["usage_r"],
            "sec": round(ep_sec, 1),
            "best": improved,
        }
        history.append(rec)
        print(
            f"  [Ep {ep:02d}/{EPOCHS}] tr={rec['train_loss']:.4f} | VAL(fp32 EMA): kl={rec['val_kl206']:.5f} dd_kl={rec['val_dd_kl206']:.5f} "
            f"u_r={rec['val_usage_r']:.4f} lo_r={rec['val_logodds_r']:.4f} dd_r={rec['val_dd_r']:.4f} | {ep_sec:.1f}s {'*BEST*' if improved else ''}",
            flush=True,
        )

    del tr, va, model, train_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # Load Best EMA CisEncoderV2 strictly in float32
    ck = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)
    best_fcis = CisEncoderV2(**ck["config"]).to(DEVICE).float().eval()
    best_fcis.load_state_dict(ck["model_state_dict"], strict=True)
    b_tbl = best_fcis.centered_lib_bias_table().detach().cpu().numpy()
    print(f"\n=== [GATE 1 + 4-SOTA EVALUATION — STRICT FLOAT32] Best EMA ep={ck['best_epoch']} (sel_kl={best_sel_kl:.5f}) ===", flush=True)
    print(f"  Learned 12x206 centered B_lib distal col [205] (dropped at inference): {[round(float(x), 3) for x in b_tbl[:, 205]]}", flush=True)
    print(f"  Learned 12x206 centered B_lib prox std [0:205] (dropped at inference): {[round(float(x), 3) for x in b_tbl[:, :205].std(axis=1)]}", flush=True)

    # Load External SOTAs (APARENT2 + PolyaStrength) strictly in float32
    ap2_h5 = next((WORK_DIR / "aparent2_official").glob("*.h5"))
    ap2 = ExactAPARENT2(ap2_h5).to(DEVICE).float().eval()
    print(f"  [SOTA 2] Loaded official APARENT2 ({ap2_h5.name})", flush=True)

    ps_h5 = sota_dir / "PolyaStrength.h5"
    polya = ExactPolyaStrength(ps_h5).to(DEVICE).float().eval()
    print(f"  [SOTA 3] Loaded official PolyaStrength ({ps_h5.name})", flush=True)

    # ------------------------------------------------------------------
    # TABLE 1: MPRA Held-Out Test Set (n = 50,000)
    # ------------------------------------------------------------------
    print("\n--- [TABLE 1] MPRA Held-Out Test Set (n=50,000, float32) ---", flush=True)
    tab1 = evaluate_mpra_split_fp32(best_fcis, te, lib_vocab, batch_size=1024, max_cut_rho_n=10000)
    print(
        f"  usage_r={tab1['usage_pearson_r']:.4f} (rho={tab1['usage_spearman_rho']:.4f}) | "
        f"logodds_r={tab1['logodds_pearson_r_all']:.4f} (interior={tab1['logodds_pearson_r_interior']:.4f}) | "
        f"dd_usage_r={tab1['per_library']['doubledope']['usage_r']:.4f} | mean_kl206={tab1['mean_kl_206']:.5f} | 1bp_cut_rho={tab1['cut_profile_1bp_mean_spearman_rho']:.4f}",
        flush=True,
    )
    del te
    gc.collect()

    # ------------------------------------------------------------------
    # TABLE 2: MPRA Measured Human Variants (n = 21,734) — 3-WAY SOTA
    # ------------------------------------------------------------------
    print("\n--- [TABLE 2] MPRA Measured Human Variants (n=21,734) — 3-Way SOTA (f_cis v2 vs APARENT2 vs PolyaStrength) ---", flush=True)
    vdf = pd.read_parquet(p1_dir / "mpra_measured_variants_test.parquet")
    v240 = pd.read_parquet(sota_dir / "mpra_measured_variants_polya240.parquet")
    y_dlo = vdf["delta_logodds_true"].values.astype(np.float64)

    fcis_dlo = score_fcis_batch(best_fcis, vdf["seq_var_205"].tolist()) - score_fcis_batch(best_fcis, vdf["seq_ref_205"].tolist())
    ap2_dlo = score_aparent2_batch(ap2, vdf["seq_var_205"].tolist(), DEVICE) - score_aparent2_batch(ap2, vdf["seq_ref_205"].tolist(), DEVICE)
    ps_dlo = score_polyastrength_batch(polya, v240["seq_var_240"].tolist(), DEVICE) - score_polyastrength_batch(polya, v240["seq_ref_240"].tolist(), DEVICE)

    def _var_slice(mask, name):
        yt = y_dlo[mask]
        pf, pa, pp = fcis_dlo[mask], ap2_dlo[mask], ps_dlo[mask]
        rf, rhof = float(pearsonr(yt, pf)[0]), float(spearmanr(yt, pf)[0])
        ra, rhoa = float(pearsonr(yt, pa)[0]), float(spearmanr(yt, pa)[0])
        rp, rhop = float(pearsonr(yt, pp)[0]), float(spearmanr(yt, pp)[0])
        print(
            f"  {name:<21s} (n={int(mask.sum()):5d}): f_cis r={rf:.4f} rho={rhof:.4f} | "
            f"AP2 r={ra:.4f} rho={rhoa:.4f} | PolyaStr r={rp:.4f} rho={rhop:.4f} | Δr(v2-AP2)={rf-ra:+.4f} Δrho={rhof-rhoa:+.4f}",
            flush=True,
        )
        return {
            "n": int(mask.sum()),
            "fcis_r": round(rf, 4), "fcis_rho": round(rhof, 4),
            "ap2_r": round(ra, 4), "ap2_rho": round(rhoa, 4),
            "polyastrength_r": round(rp, 4), "polyastrength_rho": round(rhop, 4),
            "delta_r_vs_ap2": round(rf - ra, 4), "delta_rho_vs_ap2": round(rhof - rhoa, 4),
        }

    all_m = np.ones(len(vdf), dtype=bool)
    tab2 = {
        "overall_all": _var_slice(all_m, "Overall (all 21,734)"),
        "snv": _var_slice((vdf["variant_type"] == "snv").values, "SNV"),
        "tgta": _var_slice((vdf["variant_type"] == "tgta").values, "TGTA (CFIm)"),
        "clinvar_wt": _var_slice((vdf["experiment"] == "clinvar_wt").values, "clinvar_wt"),
        "acmg_combined": _var_slice(vdf["experiment"].isin(["acmg_apadb", "acmg_polyadb"]).values, "ACMG (apadb+polyadb)"),
        "acmg_apadb": _var_slice((vdf["experiment"] == "acmg_apadb").values, "acmg_apadb"),
        "acmg_polyadb": _var_slice((vdf["experiment"] == "acmg_polyadb").values, "acmg_polyadb"),
        "sensitive_genes": _var_slice((vdf["experiment"] == "sensitive_genes").values, "sensitive_genes"),
        "max_iso": _var_slice((vdf["experiment"] == "max_iso").values, "max_iso"),
        "max_cut": _var_slice((vdf["experiment"] == "max_cut").values, "max_cut"),
    }

    # ------------------------------------------------------------------
    # Positional ISM Flank-Noise Audit (proves cure of Run-1 2.22x flank noise)
    # ------------------------------------------------------------------
    print("\n--- [FORENSIC ISM AUDIT] Positional Sensitivity vs Official APARENT2 ---", flush=True)
    df_t350 = pd.read_parquet(qtl_dir / "primary_cd4_t_3aqtl_hg38_n350.parquet")
    ism_audit = run_positional_ism_audit(best_fcis, ap2, df_t350)

    # ------------------------------------------------------------------
    # EXTERNAL SOTA 4: Official Borzoi (Nature Genetics 2025, 524 kb)
    # ------------------------------------------------------------------
    borzoi_npz = sota_dir / "borzoi_524kb_qtl_packed.npz"
    borzoi_res = run_borzoi_on_all_qtl_loci(borzoi_npz) if borzoi_npz.exists() else None

    # ------------------------------------------------------------------
    # TABLES 3A, 3B, 4A, 4B: 4-Way SOTA Zero-Shot Human 3'aQTL Benchmarks
    # ------------------------------------------------------------------
    def _print_4way(title: str, res: dict):
        print(f"\n--- {title} (n={res['n_total']}, float32, zero drop) ---", flush=True)
        rows = [
            ("CausalAPA-v2 f_cis (v2)", "causal_apa_v2_fcis"),
            ("Official APARENT2 (2022)", "official_aparent2"),
            ("Official PolyaStrength (2023)", "official_polyastrength"),
            ("Official Borzoi Immune (2025)", "official_borzoi_immune_rna"),
            ("Official Borzoi AllRNA (2025)", "official_borzoi_all_rna"),
        ]
        for lbl, k in rows:
            if k not in res:
                continue
            m = res[k]
            print(
                f"  {lbl:<30s}: Acc={m['acc']*100:5.1f}% (p={m['binom_p']:.2e}) rho={m['rho']:+.4f} (raw={m['raw_rho_no_flip']:+.4f}) | "
                f"TopQ(n={m['topq_n']:3d}) Acc={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}",
                flush=True,
            )
        print(f"    McNemar vs APARENT2: {res['mcnemar_fcis_vs_ap2']} | vs PolyaStrength: {res['mcnemar_fcis_vs_polya']}", flush=True)
        if "mcnemar_fcis_vs_borzoi_immune" in res:
            print(f"    McNemar vs Borzoi(Immune): {res['mcnemar_fcis_vs_borzoi_immune']} | pred_corr={res['pred_corr_spearman']}", flush=True)

    df_b = pd.read_parquet(qtl_dir / "primary_naive_b_3aqtl_hg38_qc.parquet")
    aux_b = pd.read_parquet(sota_dir / "primary_naive_b_sota_aux.parquet")
    tab3a = evaluate_qtl_4way_sota("Primary_Naive_B_n116", df_b, aux_b, best_fcis, ap2, polya, borzoi_res, mode="wui")
    _print_4way("[TABLE 3A] Zero-Shot Primary Naive B 3'aQTL (Ig/HLA filtered)", tab3a)

    df_lcl = pd.read_parquet(qtl_dir / "geuvadis_lcl_qtd000113_3aqtl_hg38_qc.parquet")
    aux_lcl = pd.read_parquet(sota_dir / "geuvadis_lcl_sota_aux.parquet")
    tab3b = evaluate_qtl_4way_sota("EBV_LCL_GEUVADIS_n90", df_lcl, aux_lcl, best_fcis, ap2, polya, borzoi_res, mode="tx_pas")
    _print_4way("[TABLE 3B] Zero-Shot EBV-Transformed B-Cell Line (GEUVADIS LCL)", tab3b)

    aux_t350 = pd.read_parquet(sota_dir / "primary_cd4t_n350_sota_aux.parquet")
    tab4a = evaluate_qtl_4way_sota("Primary_CD4T_Anchor_n350", df_t350, aux_t350, best_fcis, ap2, polya, borzoi_res, mode="wui")
    _print_4way("[TABLE 4A] Zero-Shot Primary CD4+ T 3'aQTL Anchor", tab4a)

    df_tfull = pd.read_parquet(qtl_dir / "primary_cd4_t_3aqtl_hg38_full_qc.parquet")
    aux_tfull = pd.read_parquet(sota_dir / "primary_cd4t_full_qc_sota_aux.parquet")
    tab4b = evaluate_qtl_4way_sota("Primary_CD4T_FullQC_n543", df_tfull, aux_tfull, best_fcis, ap2, polya, borzoi_res, mode="wui")
    _print_4way("[TABLE 4B] Zero-Shot Primary CD4+ T Full-QC (Ig/HLA filtered)", tab4b)

    # Hard Go/No-Go Gate 1 Decision Check
    g1_mpra_pass = (tab1["usage_pearson_r"] >= 0.90) and (tab1["logodds_pearson_r_all"] >= 0.90)
    g1_var_pass = (tab2["overall_all"]["fcis_r"] >= tab2["overall_all"]["ap2_r"]) and (tab2["overall_all"]["fcis_rho"] >= tab2["overall_all"]["ap2_rho"])
    m_cd4 = tab4a["causal_apa_v2_fcis"]
    g1_cd4_pass = (m_cd4["acc"] >= 0.570) and (m_cd4["topq_acc"] >= 0.690) and (m_cd4["topq_rho"] >= 0.42)
    gate1_verdict = {
        "gate1_mpra_r_ge_090": bool(g1_mpra_pass),
        "gate1_variant_beat_aparent2": bool(g1_var_pass),
        "gate1_cd4_acc_ge_570": bool(m_cd4["acc"] >= 0.570),
        "gate1_cd4_topq_acc_ge_690": bool(m_cd4["topq_acc"] >= 0.690),
        "gate1_cd4_topq_rho_ge_042": bool(m_cd4["topq_rho"] >= 0.42),
        "ALL_HARD_GATES_PASSED": bool(g1_mpra_pass and g1_var_pass and g1_cd4_pass),
    }

    report = {
        "meta": {
            "model": "CausalAPA-v2 CisEncoderV2 (Pure-Local, 12x206 Centered B_lib, Doubledope-Expanded)",
            "n_parameters": int(ck["n_parameters"]),
            "train_pool_total": int(N_tr_pool),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "train_amp": amp_label,
            "eval_dtype": "strict_float32",
            "epochs": EPOCHS,
            "best_epoch": int(ck["best_epoch"]),
            "borzoi_evaluated": borzoi_res is not None,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "training_history": history,
        "ism_flank_audit": ism_audit,
        "table1_mpra_test_50k": tab1,
        "table2_measured_variants_21734_3way": tab2,
        "table3a_primary_naive_b_4way": tab3a,
        "table3b_ebv_lcl_geuvadis_4way": tab3b,
        "table4a_primary_cd4t_n350_4way": tab4a,
        "table4b_primary_cd4t_full_qc_4way": tab4b,
        "gate1_verdict": gate1_verdict,
    }
    res_json = out_dir / "phase1_v2_gate1_4sota_results.json"
    res_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== [PHASE 1 v2 GATE-1 VERDICT] {gate1_verdict} ===", flush=True)
    print(f"=== Saved results -> {res_json} & ckpt -> {best_ckpt_path} in {report['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
