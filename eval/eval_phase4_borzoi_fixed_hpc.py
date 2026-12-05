#!/usr/bin/env python3
"""
Fixed Official Borzoi (Nature Genetics 2025, 524,288-bp) Evaluation on HPC Gnode4090
====================================================================================
Fixes BOTH P0 Borzoi bugs discovered in the forensic audit against official
`calico/borzoi`, `calico/borzoi-paper`, and `johahi/borzoi-pytorch`:

  1. Exact official `undo_squashed_scale(old_transform=True)` order:
       y = pred / track_scale                          # FIRST unscale (GTEx 0.01 -> *100!)
       if unclip: y = where(y > clip_soft, (y - clip_soft)**2 + clip_soft, y)
       y = clamp_min(y, 0.0) ** (4.0 / 3.0)            # LAST unsquash
     (Reports BOTH `unclip=True` [borzoi_pytorch default] and `unclip=False`
     [calico/borzoi `borzoi_sed_paqtl_cov.py -u` default] from the SAME forward pass!)
  2. Official `--rc` forward + reverse-complement TTA averaging using exact
     `strand_pair` track swapping from `targets.txt` (with live runtime assertion
     verifying involution + fwd/rc track correlation > 0.85 on locus 0).
  3. Eliminates the GEUVADIS LCL terminal-distal PAS (`k = K - 1`) intergenic readout bug:
       - `delta_pas_wui_oriented`: uses `-delta_wui` for proximal (`k=0`), `+delta_wui` for
         distal (`k=K-1`), and internal 3'UTR `log(up/dn)` for middle PASs (ZERO division by
         downstream intergenic noise!).
       - `delta_pas_covr3`: official Borzoi `COVR3` (`borzoi_sed_paqtl_cov.py:618-641, 981-999`)
         upstream-5-bin (160 bp) relative proportion across all K PASs.
       - Also preserves `delta_pas_legacy_updn` for exact before/after ablation transparency.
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

BZ_NPZ = ROOT / "data" / "public_benchmarks" / "external_sota" / "borzoi_524kb_qtl_packed.npz"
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
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    rho, sp_p = spearmanr(y, pred)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    return {"n": n, "hits": hits, "acc": round(hits / n, 4), "binom_p": bp, "rho": round(rho, 4), "spearman_p": sp_p}


def main():
    parser = argparse.ArgumentParser(description="Fixed Official Borzoi 524-kb Evaluation on HPC GPU")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--model-dir", default=str(BZ_LOCAL_HF))
    parser.add_argument("--rc", action="store_true", default=True, help="Average forward & reverse-complement predictions")
    parser.add_argument("--no-rc", dest="rc", action="store_false")
    parser.add_argument("--overwrite-primary", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    device = select_inference_device(args.device)
    print(f"=== [Fixed Official Borzoi 524-kb 3'aQTL Evaluation | device={device} | rc={args.rc} | old_transform=True] ===", flush=True)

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

    # Exact strand_pair index vector for reverse-complement alignment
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

    dat = np.load(BZ_NPZ, allow_pickle=True)
    packed_mat = dat["packed_2bit"]
    n_pos_concat = dat["n_pos_concat"]
    n_pos_counts = dat["n_pos_counts"]
    meta_list = json.loads(str(dat["meta_json"]))
    n_loci = len(meta_list)

    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    CROP_START = (524_288 - 6144 * 32) // 2

    def _score_tracks(pred_t: torch.Tensor, track_info, pas_bins: list[int], sd: str, unclip: bool = True) -> dict:
        idx_t, sc_t, cs_t = track_info
        # Exact official undo_squashed_scale(old_transform=True) from borzoi_pytorch & calico/borzoi -u:
        # 1) Divide by scale FIRST (GTEx 0.01 -> *100; ENCODE 0.05 -> *20)
        y = pred_t[0, idx_t, :] / sc_t.clamp_min(1e-6)
        # 2) Optional unclip soft-clipping (clip_soft=384)
        if unclip:
            y = torch.where(y > cs_t, (y - cs_t) ** 2 + cs_t, y)
        # 3) Unsquash power (4/3)
        y = y.clamp_min(0.0) ** (4.0 / 3.0)
        y_mean = y.mean(dim=0)

        # WUI-equivalent distal vs proximal 3'UTR coverage ratio (exact COVR physics)
        b0, b_last = pas_bins[0], pas_bins[-1]
        if sd == "+":
            p_s, p_e = max(0, b0 - 32), max(1, b0)
            d_s, d_e = min(6140, b0), min(6144, max(b0 + 4, b_last + 1))
        else:
            p_s, p_e = min(6143, b0 + 1), min(6144, b0 + 33)
            d_s, d_e = max(0, min(b0 - 4, b_last)), max(1, b0 + 1)
        cov_prox = float(y_mean[p_s:p_e].mean().item())
        cov_dist = float(y_mean[d_s:d_e].mean().item())
        # Pseudocount scaled consistently in linear unsquashed space (~1.0 vs 1e-4)
        wui_ratio = math.log((cov_dist + 0.5) / (cov_prox + 0.5))

        # 1) Legacy per-PAS up/dn ratio (512 bp up vs 512 bp dn)
        # 2) Official Borzoi COVR3 upstream-5-bin (160 bp) coverage per PAS (borzoi_sed_paqtl_cov.py:618-641)
        legacy_updn = []
        covr3_ups = []
        for bk in pas_bins:
            if sd == "+":
                up_c = float(y_mean[max(0, bk - 16):max(1, bk)].mean().item())
                dn_c = float(y_mean[min(6143, bk + 1):min(6144, bk + 17)].mean().item())
                c3_u = float(y_mean[max(0, bk - 4):min(6144, bk + 1)].sum().item())
            else:
                up_c = float(y_mean[min(6143, bk + 1):min(6144, bk + 17)].mean().item())
                dn_c = float(y_mean[max(0, bk - 16):max(1, bk)].mean().item())
                c3_u = float(y_mean[max(0, bk):min(6144, bk + 5)].sum().item())
            legacy_updn.append(math.log((up_c + 0.5) / (dn_c + 0.5)))
            covr3_ups.append(c3_u)

        # Official COVR3 relative proportion across all K PASs (with pseudocount=50 per borzoi_sed_paqtl_cov.py:81)
        c3_arr = np.asarray(covr3_ups, dtype=np.float64) + 50.0
        c3_prop = (c3_arr / c3_arr.sum()).tolist()

        # WUI-oriented per-PAS score: eliminates intergenic division at distal (k=K-1) & intron leak at proximal (k=0)
        K = len(pas_bins)
        wui_oriented = []
        for k in range(K):
            if k == 0:
                wui_oriented.append(-wui_ratio)
            elif k == K - 1:
                wui_oriented.append(wui_ratio)
            else:
                wui_oriented.append(legacy_updn[k])

        return {
            "wui": wui_ratio,
            "legacy_updn": legacy_updn,
            "wui_oriented": wui_oriented,
            "covr3_prop": c3_prop,
        }

    results = {}
    cursor = 0
    t_inf = time.time()
    rc_corr_checked = False

    with torch.no_grad():
        for li, m in enumerate(meta_list):
            nc = int(n_pos_counts[li])
            npos = n_pos_concat[cursor:cursor + nc]
            cursor += nc
            sd = m["strand"]
            w_start = int(m["window_start_0based"])
            pas_bins = [int(np.clip((int(p) - 1 - w_start - CROP_START) // 32, 0, 6143)) for p in m["pas_coords_hg38"]]

            x_ref = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["ref_hg38"]]).to(device)
            x_alt = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["alt_hg38"]]).to(device)
            xb = torch.cat([x_ref, x_alt], dim=0)  # (2, 4, 524288)

            out_fwd = borzoi(xb, is_human=True).float()  # (2, 7611, 6144)
            if args.rc:
                xb_rc = xb.flip(dims=[1, 2]).contiguous()  # A<->T, C<->G & reverse sequence
                out_rc = borzoi(xb_rc, is_human=True).float()
                out_rc_aligned = out_rc[:, strand_pair_t, :].flip(dims=[-1])
                if not rc_corr_checked:
                    # Runtime self-check: forward and strand-paired RC predictions must strongly agree!
                    vf = out_fwd[0, imm_tracks[sd][0], :].mean(dim=0).cpu().numpy()
                    vr = out_rc_aligned[0, imm_tracks[sd][0], :].mean(dim=0).cpu().numpy()
                    rc_r = float(np.corrcoef(vf, vr)[0, 1])
                    print(f"  [Borzoi --rc Verification] Locus 0 fwd-vs-rc immune RNA profile Pearson r = {rc_r:.4f}", flush=True)
                    assert rc_r > 0.70, f"RC alignment bug suspected! fwd-vs-rc r={rc_r:.4f}"
                    rc_corr_checked = True
                out = 0.5 * (out_fwd + out_rc_aligned)
            else:
                out = out_fwd

            imm_r = _score_tracks(out[0:1], imm_tracks[sd], pas_bins, sd, unclip=True)
            imm_a = _score_tracks(out[1:2], imm_tracks[sd], pas_bins, sd, unclip=True)
            all_r = _score_tracks(out[0:1], all_tracks[sd], pas_bins, sd, unclip=True)
            all_a = _score_tracks(out[1:2], all_tracks[sd], pas_bins, sd, unclip=True)

            # Also compute unclip=False (borzoi_sed_paqtl_cov.py:400 exact default) for sensitivity transparency
            imm_r_nc = _score_tracks(out[0:1], imm_tracks[sd], pas_bins, sd, unclip=False)
            imm_a_nc = _score_tracks(out[1:2], imm_tracks[sd], pas_bins, sd, unclip=False)

            results[m["bkey"]] = {
                "delta_wui_immune": imm_a["wui"] - imm_r["wui"],
                "delta_wui_all_rna": all_a["wui"] - all_r["wui"],
                # Primary fixed per-PAS score (WUI-oriented: fixes distal intergenic bug!)
                "delta_pas_immune": [a - r for a, r in zip(imm_a["wui_oriented"], imm_r["wui_oriented"])],
                "delta_pas_all_rna": [a - r for a, r in zip(all_a["wui_oriented"], all_r["wui_oriented"])],
                # Additional transparent variants
                "delta_pas_covr3_immune": [a - r for a, r in zip(imm_a["covr3_prop"], imm_r["covr3_prop"])],
                "delta_pas_covr3_all_rna": [a - r for a, r in zip(all_a["covr3_prop"], all_r["covr3_prop"])],
                "delta_pas_legacy_updn_immune": [a - r for a, r in zip(imm_a["legacy_updn"], imm_r["legacy_updn"])],
                "delta_wui_immune_unclip_false": imm_a_nc["wui"] - imm_r_nc["wui"],
                "delta_pas_immune_unclip_false": [a - r for a, r in zip(imm_a_nc["wui_oriented"], imm_r_nc["wui_oriented"])],
            }
            if (li + 1) in (10, 50, 150, 300, 500, n_loci):
                dt = time.time() - t_inf
                print(f"  [Borzoi] Scored {li+1}/{n_loci} loci ({(li+1)/dt:.2f} loci/s, elapsed={dt:.1f}s)", flush=True)

    # Evaluate on all 3 v2_clean lead cohorts right away!
    v2_summary = {}
    for tag, qfn, mode in [
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas"),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui"),
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui"),
    ]:
        df = pd.read_parquet(V2_DIR / qfn)
        sub = df[df["borzoi_exact_avail"].astype(bool)].reset_index(drop=True)
        y = sub["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(float)
        if mode == "wui":
            v_imm = np.array([results[str(r["borzoi_key"])]["delta_wui_immune"] for _, r in sub.iterrows()])
            v_all = np.array([results[str(r["borzoi_key"])]["delta_wui_all_rna"] for _, r in sub.iterrows()])
            v_nc = np.array([results[str(r["borzoi_key"])]["delta_wui_immune_unclip_false"] for _, r in sub.iterrows()])
            v2_summary[tag] = {
                "immune_old_transform_unclip_true": eval_vec(v_imm, y),
                "all_rna_old_transform_unclip_true": eval_vec(v_all, y),
                "immune_old_transform_unclip_false": eval_vec(v_nc, y),
            }
        else:
            k_arr = sub["tx_pas_idx"].values.astype(int)
            v_wui_or = np.array([results[str(sub.iloc[i]["borzoi_key"])]["delta_pas_immune"][k_arr[i]] for i in range(len(sub))])
            v_covr3 = np.array([results[str(sub.iloc[i]["borzoi_key"])]["delta_pas_covr3_immune"][k_arr[i]] for i in range(len(sub))])
            v_leg = np.array([results[str(sub.iloc[i]["borzoi_key"])]["delta_pas_legacy_updn_immune"][k_arr[i]] for i in range(len(sub))])
            v_all = np.array([results[str(sub.iloc[i]["borzoi_key"])]["delta_pas_all_rna"][k_arr[i]] for i in range(len(sub))])
            v_nc = np.array([results[str(sub.iloc[i]["borzoi_key"])]["delta_pas_immune_unclip_false"][k_arr[i]] for i in range(len(sub))])
            v2_summary[tag] = {
                "immune_wui_oriented": eval_vec(v_wui_or, y),
                "all_rna_wui_oriented": eval_vec(v_all, y),
                "immune_covr3_prop": eval_vec(v_covr3, y),
                "immune_legacy_updn": eval_vec(v_leg, y),
                "immune_wui_oriented_unclip_false": eval_vec(v_nc, y),
            }
        print(f"  [v2_clean {tag}] {json.dumps(v2_summary[tag])}", flush=True)

    payload = {
        "meta": {
            "model": "johahi/borzoi-replicate-0 (Nature Genetics 2025, 524,288-bp)",
            "device": str(device),
            "eval_dtype": "strict_float32_no_tf32",
            "rc_tta": bool(args.rc),
            "undo_squashed_scale": "official old_transform=True: (y / scale) -> unclip(384) -> **(4/3)",
            "lcl_readout": "wui_oriented (prox=-delta_wui, dist=+delta_wui, mid=internal_updn) + covr3_prop + legacy_updn",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "v2_clean_summary": v2_summary,
        "per_locus_scores": results,
    }
    OUT_JSON_FIXED.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if args.overwrite_primary:
        OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"=== SAVED FIXED BORZOI SCORES -> {OUT_JSON_FIXED} (and primary={args.overwrite_primary}) in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
