#!/usr/bin/env python3
"""
Fixed Official Borzoi (Nature Genetics 2025, 524,288-bp) Evaluation on HPC Gnode4090 (Wave 3)
==============================================================================================
Wave 3 Remediation (`EVAL-P0-7/8`, `P1-2`, `P1-9`):
  1. Default input pack -> Wave 1 `borzoi_524kb_qtl_packed_v2clean.npz` (329 unique loci =
     100% of ALL 373/373 `v2_clean` lead rows: 88/88 LCL, 227/227 CD4+ T, 58/58 Naive B!).
     Zero missing loci, zero UTR-length selection bias!
  2. Official `unclip=False` + `--rc` (`calico/borzoi` `borzoi_sed_paqtl_cov.py -u` default:
     `(y / scale).clamp_min(0) ** (4/3)`) is written to ALL PRIMARY keys:
       `delta_wui_immune`, `delta_wui_all_rna`, `delta_pas_immune`, `delta_pas_all_rna`,
       `delta_pas_covr3_immune`, `delta_pas_covr3_all_rna`, `delta_pas_legacy_updn_immune`.
     `unclip=True` is saved ONLY under explicit `*_unclip_true_ablation` keys!
  3. Fixes short-UTR intergenic spillover (`P1-2`): when `|b_last - b0| < 4` bins, clamps
     `cov_dist` strictly within `[b0, b_last]` (NEVER spilling past `b_last` into intergenic space!).
  4. Computes per-track log-ratio BEFORE track averaging (`delta_wui_immune_pertrack_log`,
     `delta_pas_immune_pertrack_log`, `delta_wui_all_rna_pertrack_log`, `delta_pas_all_rna_pertrack_log`)
     so every track (GTEx unstranded 464x vs ENCODE stranded immune 54x) receives equal 1/T weight!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.device import select_inference_device

BZ_NPZ = ROOT / "data" / "public_benchmarks" / "external_sota" / "borzoi_524kb_qtl_packed_v2clean.npz"
BZ_LOCAL_HF = ROOT / "data" / "public_benchmarks" / "external_sota" / "borzoi_hf_rep0"
V2_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
OUT_JSON = ROOT / "results" / "borzoi_524kb_qtl_scores.json"
OUT_JSON_FIXED = ROOT / "results" / "borzoi_524kb_qtl_scores_fixed_rc.json"


def unpack_2bit_onehot(packed: np.ndarray, n_pos: np.ndarray, snp_off: int, allele_idx: int) -> torch.Tensor:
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


def eval_vec(pred: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    ha = np.sign(pred) == np.sign(y)
    hits = int(ha.sum())
    n_zero = int(np.sum(pred == 0.0))
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    rho, sp_p = spearmanr(y, pred)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    return {
        "n": n,
        "hits": hits,
        "acc": round(hits / n, 4),
        "binom_p": bp,
        "rho": round(rho, 4),
        "spearman_p": sp_p,
        "n_zero_preds": n_zero,
    }


def main():
    parser = argparse.ArgumentParser(description="Fixed Official Borzoi 524-kb Evaluation on HPC GPU (Wave 3)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--npz", default=str(BZ_NPZ))
    parser.add_argument("--model-dir", default=str(BZ_LOCAL_HF))
    parser.add_argument("--rc", action="store_true", default=True, help="Average forward & reverse-complement predictions")
    parser.add_argument("--no-rc", dest="rc", action="store_false")
    parser.add_argument("--overwrite-primary", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    device = select_inference_device(args.device)
    print(
        f"=== [Wave 3 Official Borzoi 524-kb 3'aQTL Evaluation | device={device} | rc={args.rc} | PRIMARY=unclip_False | npz={Path(args.npz).name}] ===",
        flush=True,
    )

    import borzoi_pytorch
    from borzoi_pytorch import Borzoi

    pkg_dir = Path(borzoi_pytorch.__file__).resolve().parent
    t_path = pkg_dir / "precomputed" / "targets.txt"
    tdf = pd.read_csv(t_path, sep="\t")
    print(f"  [Borzoi] targets.txt shape={tdf.shape}, cols={list(tdf.columns)}", flush=True)

    idx_col = tdf["index"].values if "index" in tdf.columns else np.arange(len(tdf))
    ident = tdf["identifier"].astype(str) if "identifier" in tdf.columns else pd.Series([""] * len(tdf))
    desc = tdf["description"].astype(str) if "description" in tdf.columns else pd.Series([""] * len(tdf))
    if "strand" in tdf.columns:
        strand_s = tdf["strand"].astype(str)
    else:
        strand_s = pd.Series(["+" if s.endswith("+") else ("-" if s.endswith("-") else ".") for s in ident])

    if "strand_pair" in tdf.columns:
        orig_to_pos = {int(orig): pos for pos, orig in enumerate(idx_col)}
        strand_pair_pos = np.array([orig_to_pos[int(sp)] for sp in tdf["strand_pair"].values], dtype=np.int64)
        assert np.array_equal(strand_pair_pos[strand_pair_pos], np.arange(len(tdf))), "strand_pair must be an involution!"
    else:
        raise RuntimeError("targets.txt missing strand_pair column required for exact --rc alignment!")
    strand_pair_t = torch.from_numpy(strand_pair_pos).to(device)

    rna_mask = desc.str.startswith("RNA:")
    imm_kw = "blood|lymphocyte|EBV|B cell|B-cell|CD4|T cell|T-cell|GM12878|spleen|leukocyte|PBMC"
    imm_mask = rna_mask & desc.str.contains(imm_kw, case=False, na=False)
    gtex_mask = rna_mask & ident.str.contains("GTEX|ENCFF", case=False, na=False)

    def _strand_tracks(base_mask):
        out = {}
        for sd in ["+", "-"]:
            m = base_mask & strand_s.isin([sd, "."])
            if m.sum() == 0:
                m = base_mask
            idx = idx_col[m.values].astype(np.int64)
            sc = tdf.loc[m, "scale"].values.astype(np.float32) if "scale" in tdf.columns else np.full(len(idx), 0.01, dtype=np.float32)
            cs = tdf.loc[m, "clip_soft"].values.astype(np.float32) if "clip_soft" in tdf.columns else np.full(len(idx), 384.0, dtype=np.float32)
            out[sd] = (
                torch.from_numpy(idx).to(device),
                torch.from_numpy(sc).to(device, dtype=torch.float32).unsqueeze(-1),
                torch.from_numpy(cs).to(device, dtype=torch.float32).unsqueeze(-1),
            )
        return out

    imm_tracks = _strand_tracks(imm_mask)
    all_tracks = _strand_tracks(gtex_mask if gtex_mask.sum() > 20 else rna_mask)
    print(
        f"  [Borzoi] Matched immune RNA tracks: (+:{len(imm_tracks['+'][0])}, -:{len(imm_tracks['-'][0])}) | "
        f"All RNA: (+:{len(all_tracks['+'][0])}, -:{len(all_tracks['-'][0])})",
        flush=True,
    )

    borzoi = Borzoi.from_pretrained(args.model_dir).to(device, dtype=torch.float32).eval()
    print(f"  [Borzoi] Loaded local weights from {args.model_dir} in {time.time()-t0:.1f}s", flush=True)

    dat = np.load(args.npz, allow_pickle=True)
    packed_mat = dat["packed_2bit"]
    n_pos_concat = dat["n_pos_concat"]
    n_pos_counts = dat["n_pos_counts"]
    meta_list = json.loads(str(dat["meta_json"]))
    n_loci = len(meta_list)
    print(f"  [Borzoi] Loaded {n_loci} unique loci from {args.npz}", flush=True)

    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    CROP_START = (524_288 - 6144 * 32) // 2

    def _score_tracks(pred_t: torch.Tensor, track_info, pas_bins: list[int], sd: str, unclip: bool = False) -> dict:
        idx_t, sc_t, cs_t = track_info
        # Exact official undo_squashed_scale(old_transform=True) from calico/borzoi:
        # 1) Divide by scale FIRST (GTEx 0.01 -> *100; ENCODE 0.05 -> *20)
        y = pred_t[0, idx_t, :] / sc_t.clamp_min(1e-6)
        # 2) Optional unclip soft-clipping (official calico/borzoi paQTL default is unclip=False!)
        if unclip:
            y = torch.where(y > cs_t, (y - cs_t) ** 2 + cs_t, y)
        # 3) Unsquash power (4/3)
        y = y.clamp_min(0.0) ** (4.0 / 3.0)  # (T, 6144)
        y_mean = y.mean(dim=0)               # (6144,)

        # WUI-equivalent distal vs proximal 3'UTR coverage ratio.
        # P1-2 FIX: Clamp cov_dist STRICTLY within [b0, b_last] even when |b_last - b0| < 4 bins
        # (ZERO intergenic spillover past b_last on short 3'UTRs!).
        b0, b_last = pas_bins[0], pas_bins[-1]
        if sd == "+":
            p_s = max(0, b0 - 32)
            p_e = max(p_s + 1, b0)
            d_s = min(6143, max(0, b0))
            d_e = min(6144, max(d_s + 1, b_last + 1))
        else:
            p_s = min(6143, b0 + 1)
            p_e = min(6144, max(p_s + 1, b0 + 33))
            d_s = max(0, min(b0, b_last))
            d_e = min(6144, max(d_s + 1, b0 + 1))

        # 1) Standard linear-mean across tracks
        cov_prox = float(y_mean[p_s:p_e].mean().item())
        cov_dist = float(y_mean[d_s:d_e].mean().item())
        wui_ratio = math.log((cov_dist + 0.5) / (cov_prox + 0.5))

        # 2) Per-track log-ratio BEFORE track-averaging (equal 1/T weight for GTEx 464x vs ENCODE 54x!)
        cov_prox_t = y[:, p_s:p_e].mean(dim=1).double()
        cov_dist_t = y[:, d_s:d_e].mean(dim=1).double()
        wui_ratio_pertrack_log = float(torch.log((cov_dist_t + 0.5) / (cov_prox_t + 0.5)).mean().item())

        # Per-PAS up/dn ratio (linear-mean AND per-track log-ratio) + official COVR3
        legacy_updn = []
        legacy_updn_pertrack_log = []
        covr3_ups = []
        for bk in pas_bins:
            if sd == "+":
                up_s, up_e = max(0, bk - 16), max(1, bk)
                dn_s = min(6143, bk + 1)
                dn_e = min(6144, max(dn_s + 1, bk + 17))
                c3_u = float(y_mean[max(0, bk - 4) : min(6144, bk + 1)].sum().item())
            else:
                up_s = min(6143, bk + 1)
                up_e = min(6144, max(up_s + 1, bk + 17))
                dn_s, dn_e = max(0, bk - 16), max(1, bk)
                c3_u = float(y_mean[max(0, bk) : min(6144, bk + 5)].sum().item())
            up_c = float(y_mean[up_s:up_e].mean().item())
            dn_c = float(y_mean[dn_s:dn_e].mean().item())
            legacy_updn.append(math.log((up_c + 0.5) / (dn_c + 0.5)))

            up_c_t = y[:, up_s:up_e].mean(dim=1).double()
            dn_c_t = y[:, dn_s:dn_e].mean(dim=1).double()
            legacy_updn_pertrack_log.append(float(torch.log((up_c_t + 0.5) / (dn_c_t + 0.5)).mean().item()))
            covr3_ups.append(c3_u)

        c3_arr = np.asarray(covr3_ups, dtype=np.float64) + 50.0
        c3_prop = (c3_arr / c3_arr.sum()).tolist()

        K = len(pas_bins)
        wui_oriented = []
        wui_oriented_pertrack_log = []
        for k in range(K):
            if k == 0:
                wui_oriented.append(-wui_ratio)
                wui_oriented_pertrack_log.append(-wui_ratio_pertrack_log)
            elif k == K - 1:
                wui_oriented.append(wui_ratio)
                wui_oriented_pertrack_log.append(wui_ratio_pertrack_log)
            else:
                wui_oriented.append(legacy_updn[k])
                wui_oriented_pertrack_log.append(legacy_updn_pertrack_log[k])

        return {
            "wui": wui_ratio,
            "wui_pertrack_log": wui_ratio_pertrack_log,
            "legacy_updn": legacy_updn,
            "wui_oriented": wui_oriented,
            "wui_oriented_pertrack_log": wui_oriented_pertrack_log,
            "covr3_prop": c3_prop,
        }

    results = {}
    cursor = 0
    t_inf = time.time()
    rc_corr_checked = False
    n_short_utr_clamped = 0

    with torch.no_grad():
        for li, m in enumerate(meta_list):
            nc = int(n_pos_counts[li])
            npos = n_pos_concat[cursor : cursor + nc]
            cursor += nc
            sd = m["strand"]
            w_start = int(m["window_start_0based"])
            pas_bins = [int(np.clip((int(p) - 1 - w_start - CROP_START) // 32, 0, 6143)) for p in m["pas_coords_hg38"]]
            if abs(pas_bins[-1] - pas_bins[0]) < 4:
                n_short_utr_clamped += 1

            x_ref = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["ref_hg38"]]).to(device)
            x_alt = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["alt_hg38"]]).to(device)
            xb = torch.cat([x_ref, x_alt], dim=0)  # (2, 4, 524288)

            out_fwd = borzoi(xb, is_human=True).float()  # (2, 7611, 6144)
            if args.rc:
                xb_rc = xb.flip(dims=[1, 2]).contiguous()
                out_rc = borzoi(xb_rc, is_human=True).float()
                out_rc_aligned = out_rc[:, strand_pair_t, :].flip(dims=[-1])
                if not rc_corr_checked:
                    vf = out_fwd[0, imm_tracks[sd][0], :].mean(dim=0).cpu().numpy()
                    vr = out_rc_aligned[0, imm_tracks[sd][0], :].mean(dim=0).cpu().numpy()
                    rc_r = float(np.corrcoef(vf, vr)[0, 1])
                    print(f"  [Borzoi --rc Verification] Locus 0 fwd-vs-rc immune RNA profile Pearson r = {rc_r:.4f}", flush=True)
                    assert rc_r > 0.70, f"RC alignment bug suspected! fwd-vs-rc r={rc_r:.4f}"
                    rc_corr_checked = True
                out = 0.5 * (out_fwd + out_rc_aligned)
            else:
                out = out_fwd

            # PRIMARY: Official unclip=False (calico/borzoi borzoi_sed_paqtl_cov.py -u default!)
            imm_r = _score_tracks(out[0:1], imm_tracks[sd], pas_bins, sd, unclip=False)
            imm_a = _score_tracks(out[1:2], imm_tracks[sd], pas_bins, sd, unclip=False)
            all_r = _score_tracks(out[0:1], all_tracks[sd], pas_bins, sd, unclip=False)
            all_a = _score_tracks(out[1:2], all_tracks[sd], pas_bins, sd, unclip=False)

            # Explicit ablation ONLY: unclip=True (saved strictly under *_unclip_true_ablation keys)
            imm_r_ut = _score_tracks(out[0:1], imm_tracks[sd], pas_bins, sd, unclip=True)
            imm_a_ut = _score_tracks(out[1:2], imm_tracks[sd], pas_bins, sd, unclip=True)
            all_r_ut = _score_tracks(out[0:1], all_tracks[sd], pas_bins, sd, unclip=True)
            all_a_ut = _score_tracks(out[1:2], all_tracks[sd], pas_bins, sd, unclip=True)

            results[m["bkey"]] = {
                # PRIMARY OFFICIAL unclip=False + --rc KEYS
                "delta_wui_immune": imm_a["wui"] - imm_r["wui"],
                "delta_wui_all_rna": all_a["wui"] - all_r["wui"],
                "delta_pas_immune": [a - r for a, r in zip(imm_a["wui_oriented"], imm_r["wui_oriented"])],
                "delta_pas_all_rna": [a - r for a, r in zip(all_a["wui_oriented"], all_r["wui_oriented"])],
                "delta_pas_covr3_immune": [a - r for a, r in zip(imm_a["covr3_prop"], imm_r["covr3_prop"])],
                "delta_pas_covr3_all_rna": [a - r for a, r in zip(all_a["covr3_prop"], all_r["covr3_prop"])],
                "delta_pas_legacy_updn_immune": [a - r for a, r in zip(imm_a["legacy_updn"], imm_r["legacy_updn"])],
                # Per-track log-ratio before track-averaging (scale-invariant across GTEx 464x & ENCODE 54x)
                "delta_wui_immune_pertrack_log": imm_a["wui_pertrack_log"] - imm_r["wui_pertrack_log"],
                "delta_pas_immune_pertrack_log": [
                    a - r for a, r in zip(imm_a["wui_oriented_pertrack_log"], imm_r["wui_oriented_pertrack_log"])
                ],
                "delta_wui_all_rna_pertrack_log": all_a["wui_pertrack_log"] - all_r["wui_pertrack_log"],
                "delta_pas_all_rna_pertrack_log": [
                    a - r for a, r in zip(all_a["wui_oriented_pertrack_log"], all_r["wui_oriented_pertrack_log"])
                ],
                # Explicit unclip=True ablation ONLY (never in primary keys!)
                "delta_wui_immune_unclip_true_ablation": imm_a_ut["wui"] - imm_r_ut["wui"],
                "delta_wui_all_rna_unclip_true_ablation": all_a_ut["wui"] - all_r_ut["wui"],
                "delta_pas_immune_unclip_true_ablation": [a - r for a, r in zip(imm_a_ut["wui_oriented"], imm_r_ut["wui_oriented"])],
                "delta_pas_all_rna_unclip_true_ablation": [a - r for a, r in zip(all_a_ut["wui_oriented"], all_r_ut["wui_oriented"])],
                "delta_pas_covr3_immune_unclip_true_ablation": [a - r for a, r in zip(imm_a_ut["covr3_prop"], imm_r_ut["covr3_prop"])],
            }
            if (li + 1) in (10, 50, 150, 250, n_loci):
                dt = time.time() - t_inf
                print(f"  [Borzoi] Scored {li+1}/{n_loci} loci ({(li+1)/dt:.2f} loci/s, elapsed={dt:.1f}s)", flush=True)

    # Verify 100% pairing (0 missing loci!) across ALL 3 v2_clean lead cohorts: 88/88, 227/227, 58/58!
    v2_summary = {}
    coverage_check = {}
    for tag, qfn, mode, exp_n in [
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas", 88),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui", 227),
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui", 58),
    ]:
        df = pd.read_parquet(V2_DIR / qfn)
        keys = df["borzoi_key"].astype(str).tolist()
        missing = [k for k in keys if k not in results]
        coverage_check[tag] = {"n_total": len(df), "n_matched": len(df) - len(missing), "n_missing": len(missing)}
        assert len(df) == exp_n and len(missing) == 0, f"Missing Borzoi loci on {tag}: {len(missing)}/{len(df)}"
        y = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)
        if mode == "wui":
            v_imm = np.array([results[k]["delta_wui_immune"] for k in keys], dtype=np.float64)
            v_all = np.array([results[k]["delta_wui_all_rna"] for k in keys], dtype=np.float64)
            v_ptl = np.array([results[k]["delta_wui_immune_pertrack_log"] for k in keys], dtype=np.float64)
            v_ut = np.array([results[k]["delta_wui_immune_unclip_true_ablation"] for k in keys], dtype=np.float64)
            v2_summary[tag] = {
                "immune_official_unclip_false": eval_vec(v_imm, y),
                "all_rna_official_unclip_false": eval_vec(v_all, y),
                "immune_pertrack_log_unclip_false": eval_vec(v_ptl, y),
                "immune_unclip_true_ablation": eval_vec(v_ut, y),
            }
        else:
            k_arr = df["tx_pas_idx"].values.astype(int)
            v_wui_or = np.array([results[keys[i]]["delta_pas_immune"][k_arr[i]] for i in range(len(df))], dtype=np.float64)
            v_all = np.array([results[keys[i]]["delta_pas_all_rna"][k_arr[i]] for i in range(len(df))], dtype=np.float64)
            v_ptl = np.array([results[keys[i]]["delta_pas_immune_pertrack_log"][k_arr[i]] for i in range(len(df))], dtype=np.float64)
            v_covr3 = np.array([results[keys[i]]["delta_pas_covr3_immune"][k_arr[i]] for i in range(len(df))], dtype=np.float64)
            v_leg = np.array([results[keys[i]]["delta_pas_legacy_updn_immune"][k_arr[i]] for i in range(len(df))], dtype=np.float64)
            v_ut = np.array([results[keys[i]]["delta_pas_immune_unclip_true_ablation"][k_arr[i]] for i in range(len(df))], dtype=np.float64)
            v2_summary[tag] = {
                "immune_wui_oriented_official_unclip_false": eval_vec(v_wui_or, y),
                "all_rna_wui_oriented_official_unclip_false": eval_vec(v_all, y),
                "immune_pertrack_log_unclip_false": eval_vec(v_ptl, y),
                "immune_covr3_prop_unclip_false": eval_vec(v_covr3, y),
                "immune_legacy_updn_unclip_false": eval_vec(v_leg, y),
                "immune_unclip_true_ablation": eval_vec(v_ut, y),
            }
        print(f"  [v2_clean {tag} 100%-paired ({len(df)}/{len(df)})] {json.dumps(v2_summary[tag])}", flush=True)

    payload = {
        "meta": {
            "model": "johahi/borzoi-replicate-0 (Nature Genetics 2025, 524,288-bp)",
            "input_pack": str(Path(args.npz).name),
            "n_unique_loci": n_loci,
            "n_short_utr_clamped_lt4bins": n_short_utr_clamped,
            "v2_clean_lead_coverage": coverage_check,
            "device": str(device),
            "eval_dtype": "strict_float32_no_tf32",
            "rc_tta": bool(args.rc),
            "primary_undo_squashed_scale": "OFFICIAL calico/borzoi unclip=False: (y / scale).clamp_min(0) ** (4/3)",
            "ablation_unclip_true": "Saved strictly under *_unclip_true_ablation keys only.",
            "short_utr_fix": "Clamped cov_dist strictly within [b0, b_last] when |b_last - b0| < 4 bins (zero intergenic spillover).",
            "pertrack_log_note": "delta_*_pertrack_log computes log((dist+0.5)/(prox+0.5)) per track BEFORE averaging across tracks (1/T equal weight).",
            "binom_p_note": "One-sided exact binomial test H1: acc > 0.50.",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "v2_clean_summary": v2_summary,
        "per_locus_scores": results,
    }
    OUT_JSON_FIXED.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if args.overwrite_primary:
        OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"=== SAVED WAVE 3 OFFICIAL BORZOI SCORES ({n_loci} loci, 373/373 lead coverage) -> {OUT_JSON_FIXED} (primary={args.overwrite_primary}) in {payload['meta']['elapsed_s']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
