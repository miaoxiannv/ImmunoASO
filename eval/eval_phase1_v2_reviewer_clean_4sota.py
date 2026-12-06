#!/usr/bin/env python3
"""
Reviewer-Proof Full Re-Evaluation (Wave 3: Strict float32 Forward, float64 Softmax, 100%-Paired Borzoi)
=========================================================================================================
Re-evaluates Phase 1 v2 (`CisEncoderV2`) vs. ALL 3 External SOTAs after Wave 3 remediation:
  - TRUE Official APARENT2 (`+aparent_lib_conv/bias:0`, official HDF5 `lambda_58` [80:110]
    AND wide [77:127] cleavage-band isoform log-odds).
  - Official PolyaStrength (`T=1.0` raw AND `T=2.0` variance-calibrated softmax, `logit_scale=0.5`,
    properly named `polyastrength_cal_T20`!).
  - Official Borzoi 524-kb (`johahi/borzoi-replicate-0`, OFFICIAL `unclip=False` + `--rc`,
    100% paired on ALL 373/373 lead loci: 88/88 LCL, 227/227 CD4+ T, 58/58 Naive B!).
  - Strict `float64` softmax aggregation + `n_zero_preds` logging (zero `SLC12A6` underflow!).
  - Stratification by `is_strict_tandem_3utr` vs `potential_ALE` AND true chromosomes
    (`chr1-17` vs `chr18-22` vs `chr20-22`) across ALL cohorts!
  - Exact two-sided McNemar tests reporting BOTH unadjusted `mcnemar_p` AND Benjamini-Hochberg
    `mcnemar_fdr_bh`, with explicit note that `binom_p` is one-sided (H1: acc > 0.50).
  - Full Table 2 (ALL 21,734 MPRA human measured variants).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.device import phase4_device, select_inference_device
from immunoaso.models.causal_apa_v2 import CisEncoderV2, ImmunoASOUnified, load_unified_checkpoint
from immunoaso.models.external_sota import (
    ExactAPARENT2,
    ExactPolyaStrength,
    seqs_to_u8,
    u8_to_onehot_ncl,
)

P1_DIR = ROOT / "data" / "causal_v2" / "pillar1_mpra"
V2_QTL_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
SOTA_DIR = ROOT / "data" / "public_benchmarks" / "external_sota"
AP2_H5 = ROOT / "data" / "public_benchmarks" / "aparent2_official" / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
PS_H5 = SOTA_DIR / "PolyaStrength.h5"
UNIFIED_CKPT = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
BORZOI_JSON = ROOT / "results" / "borzoi_524kb_qtl_scores.json"
OUT_JSON = ROOT / "results" / "causal_v2_phase1_v2_reviewer_clean_4sota.json"

TRAIN_CHROMS = {f"chr{i}" for i in range(1, 18)}
VAL_CHROMS = {"chr18", "chr19"}
TEST_CHROMS = {"chr20", "chr21", "chr22"}

# Dev-only d0 calibrations fitted strictly on mpra_random_train/val (ZERO test contact)
DEV_CAL_D0_80_110 = 2.72389
DEV_CAL_D0_77_127 = 1.92008
DEV_CAL_CLIP_VAL = 16.118095

DEVICE = torch.device("cpu")


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict:
    a_only = int(np.sum(hits_a & (~hits_b)))
    b_only = int(np.sum((~hits_a) & hits_b))
    n_disc = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only_fcis_wins": a_only, "b_only_other_wins": b_only, "n_discordant": n_disc, "mcnemar_p": p}


def apply_bh_fdr(mcnemar_map: dict[str, dict]) -> dict[str, dict]:
    keys = list(mcnemar_map.keys())
    m = len(keys)
    if m == 0:
        return mcnemar_map
    pvals = np.array([float(mcnemar_map[k]["mcnemar_p"]) for k in keys], dtype=np.float64)
    order = np.argsort(pvals)
    ranked_p = pvals[order]
    bh = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked_p[i] * m / (i + 1))
        bh[i] = min(1.0, val)
        prev = bh[i]
    fdr_by_idx = np.empty(m, dtype=np.float64)
    fdr_by_idx[order] = bh
    out = {}
    for i, k in enumerate(keys):
        d = dict(mcnemar_map[k])
        d["mcnemar_fdr_bh"] = float(fdr_by_idx[i])
        out[k] = d
    return out


def eval_qtl_apriori_sign(pred: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, dict]:
    """Strictly a-priori physical-sign evaluation (+1.0 hardcoded; ZERO test-set sign flipping!)."""
    n = len(y_true)
    hits_arr = np.sign(pred) == np.sign(y_true)
    hits = int(hits_arr.sum())
    n_zero = int(np.sum(pred == 0.0))
    rho, sp_p = spearmanr(y_true, pred) if n >= 3 else (0.0, 1.0)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue) if n > 0 else 1.0

    q75 = np.quantile(np.abs(pred), 0.75) if n > 0 else 0.0
    hc = np.abs(pred) >= q75
    hcn = int(hc.sum())
    hch = int(np.sum(hits_arr[hc]))
    hcr, hcsp = spearmanr(y_true[hc], pred[hc]) if hcn >= 3 else (0.0, 1.0)
    hcr = 0.0 if np.isnan(hcr) else float(hcr)
    hcsp = 1.0 if np.isnan(hcsp) else float(hcsp)
    hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue) if hcn > 0 else 1.0
    return hits_arr, {
        "n": int(n),
        "physical_sign": 1.0,
        "acc": round(hits / n, 4) if n else None,
        "hits": hits,
        "binom_p": bp,
        "rho": round(rho, 4),
        "spearman_p": sp_p,
        "n_zero_preds": n_zero,
        "topq_n": hcn,
        "topq_hits": hch,
        "topq_acc": round(hch / hcn, 4) if hcn else None,
        "topq_binom_p": hcbp,
        "topq_rho": round(hcr, 4),
        "topq_spearman_p": hcsp,
    }


def eval_subset_metrics(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "hits": 0, "acc": None, "binom_p": None, "rho": None, "spearman_p": None, "n_zero_preds": 0}
    ps, ys = pred[mask], y[mask]
    ha = np.sign(ps) == np.sign(ys)
    hits = int(ha.sum())
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    rho, sp_p = spearmanr(ys, ps) if n >= 3 else (0.0, 1.0)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    return {
        "n": n,
        "hits": hits,
        "acc": round(hits / n, 4),
        "binom_p": bp,
        "rho": round(rho, 4),
        "spearman_p": sp_p,
        "n_zero_preds": int(np.sum(ps == 0.0)),
    }


@torch.no_grad()
def forward_fcis_cut_logits(model: CisEncoderV2, seqs_205: list[str], batch_size: int = 512) -> torch.Tensor:
    u8 = seqs_to_u8(seqs_205, 205)
    outs = []
    for i in range(0, len(seqs_205), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i : i + batch_size]).to(DEVICE))
        outs.append(model.forward(xb, lib_ids=None)["cut_logits_205_base"].float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def forward_ap2_logits206(ap2: ExactAPARENT2, seqs_205: list[str], batch_size: int = 512) -> torch.Tensor:
    u8 = seqs_to_u8(seqs_205, 205)
    outs = []
    for i in range(0, len(seqs_205), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i : i + batch_size]).to(DEVICE)).unsqueeze(2)
        outs.append(ap2.forward_logits_206(xb).float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def forward_polya_scores(polya: ExactPolyaStrength, seqs_240: list[str], batch_size: int = 512) -> np.ndarray:
    u8 = seqs_to_u8(seqs_240, 240)
    outs = []
    for i in range(0, len(seqs_240), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i : i + batch_size]).to(DEVICE))
        outs.append(polya(xb).float().cpu().numpy())
    return np.concatenate(outs).astype(np.float64)


def readout_from_logits206(l206: torch.Tensor, mode: str) -> np.ndarray:
    if mode == "all_0_205_lse":
        return (torch.logsumexp(l206[:, :205], dim=-1) - l206[:, 205]).numpy().astype(np.float64)
    elif mode == "official_80_110":
        p = F.softmax(l206, dim=-1)[:, 80:110].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        return torch.log(p / (1.0 - p)).numpy().astype(np.float64)
    elif mode == "band_77_127":
        p = F.softmax(l206, dim=-1)[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        return torch.log(p / (1.0 - p)).numpy().astype(np.float64)
    raise ValueError(mode)


def readout_band_calibrated_f64(
    cut_logits_205: torch.Tensor,
    band: tuple[int, int],
    d0: float,
    clip_val: float = DEV_CAL_CLIP_VAL,
) -> np.ndarray:
    """Exact float64 calibrated band readout matching `CisEncoderV2.score_cis_band_calibrated`."""
    b0, b1 = int(band[0]), int(band[1])
    l205 = cut_logits_205.to(torch.float64)
    d0_col = torch.full((l205.size(0), 1), float(d0), dtype=torch.float64)
    lse_in = torch.logsumexp(l205[:, b0:b1], dim=-1)
    l_out = torch.cat([l205[:, :b0], l205[:, b1:205], d0_col], dim=-1)
    lse_out = torch.logsumexp(l_out, dim=-1)
    return (lse_in - lse_out).clamp(-float(clip_val), float(clip_val)).numpy().astype(np.float64)


def eval_clean_qtl_cohort(
    tag: str,
    df: pd.DataFrame,
    fcis: CisEncoderV2,
    ap2: ExactAPARENT2,
    polya: ExactPolyaStrength,
    borzoi_per_loc: dict,
    mode: str = "wui",
    expect_lead_unique: bool = True,
    expect_full_borzoi: bool = False,
) -> dict:
    if expect_lead_unique:
        assert df["ensg"].nunique() == len(df), f"{tag}: non-unique genes!"
        assert df["canonical_snp_hg38"].nunique() == len(df), f"{tag}: non-unique SNPs!"

    seqs205, seqs240, slices, wui_ws = [], [], [], []
    for i in range(len(df)):
        wr = json.loads(df.iloc[i]["ref_windows_json"])
        wa = json.loads(df.iloc[i]["alt_windows_json"])
        wr240 = json.loads(df.iloc[i]["ref_240_json"])
        wa240 = json.loads(df.iloc[i]["alt_240_json"])
        K = len(wr)
        assert len(wa) == K and len(wr240) == K and len(wa240) == K
        for sr_, sa_ in zip(wr, wa):
            assert sum(a != b for a, b in zip(sr_, sa_)) in (0, 1), f"Window shift detected in {tag} row {i}"
        slices.append((len(seqs205), K))
        seqs205.extend(wr)
        seqs205.extend(wa)
        seqs240.extend(wr240)
        seqs240.extend(wa240)
        wui_ws.append(np.array(json.loads(df.iloc[i]["wui_weights_json"]), dtype=np.float64))

    fc_cut = forward_fcis_cut_logits(fcis, seqs205)
    fc_l206 = torch.cat([fc_cut, torch.zeros((fc_cut.size(0), 1), dtype=torch.float32)], dim=-1)
    ap_l206 = forward_ap2_logits206(ap2, seqs205)
    ps_raw = forward_polya_scores(polya, seqs240)

    def agg_f64(sc_arr: np.ndarray, logit_scale: float = 1.0) -> np.ndarray:
        """Strict float64 softmax aggregation (eliminates float32 SLC12A6 exact-zero underflow!)."""
        sc64 = np.asarray(sc_arr, dtype=np.float64)
        dl = np.zeros(len(df), dtype=np.float64)
        for i, (s0, K) in enumerate(slices):
            sr = sc64[s0 : s0 + K] * logit_scale
            sa = sc64[s0 + K : s0 + 2 * K] * logit_scale
            er = np.exp(sr - sr.max())
            pr = er / er.sum()
            ea = np.exp(sa - sa.max())
            pa = ea / ea.sum()
            if mode == "wui":
                pw = wui_ws[i]
                dl[i] = float(np.dot(pa, pw) - np.dot(pr, pw))
            else:
                k_tx = int(df.iloc[i]["tx_pas_idx"])
                dl[i] = float(pa[k_tx] - pr[k_tx])
        return dl

    y_true = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)

    preds = {
        "fcis_v2_0_205_lse": agg_f64(readout_from_logits206(fc_l206, "all_0_205_lse"), logit_scale=1.0),
        "fcis_v2_77_127_iso": agg_f64(readout_from_logits206(fc_l206, "band_77_127"), logit_scale=1.0),
        "immuno_band80_110_d0cal": agg_f64(
            readout_band_calibrated_f64(fc_cut, (80, 110), DEV_CAL_D0_80_110), logit_scale=1.0
        ),
        "immuno_band77_127_d0cal": agg_f64(
            readout_band_calibrated_f64(fc_cut, (77, 127), DEV_CAL_D0_77_127), logit_scale=1.0
        ),
        "aparent2_official_80_110": agg_f64(readout_from_logits206(ap_l206, "official_80_110"), logit_scale=1.0),
        "aparent2_wide_77_127": agg_f64(readout_from_logits206(ap_l206, "band_77_127"), logit_scale=1.0),
        "polyastrength_raw_T10": agg_f64(ps_raw, logit_scale=1.0),
        "polyastrength_cal_T20": agg_f64(ps_raw, logit_scale=0.5),
    }

    hits_map, metrics_map = {}, {}
    for k, pv in preds.items():
        h_, m_ = eval_qtl_apriori_sign(pv, y_true)
        hits_map[k] = h_
        metrics_map[k] = m_

    mcnemar_full_raw = {
        "fcis_vs_ap2_official": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["aparent2_official_80_110"]),
        "fcis_vs_ap2_wide_77_127": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["aparent2_wide_77_127"]),
        "fcis_vs_polya_T10": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["polyastrength_raw_T10"]),
        "fcis_vs_polya_T20": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["polyastrength_cal_T20"]),
    }

    # Dynamic Borzoi pairing via borzoi_per_loc (100% on all lead cohorts!)
    bkeys = df["borzoi_key"].astype(str).tolist()
    bz_mask = np.array([bk in borzoi_per_loc for bk in bkeys], dtype=bool)
    if expect_full_borzoi:
        assert bz_mask.all(), f"{tag}: expected 100% Borzoi pairing, got {int(bz_mask.sum())}/{len(df)}!"

    # Stratifications: is_strict_tandem_3utr vs potential_ALE + TRUE chromosomes
    is_tandem = df["is_strict_tandem_3utr"].astype(bool).values
    chroms = df["chrom"].astype(str).values
    chrom_strata = {
        "chrom_chr1_17": np.array([c in TRAIN_CHROMS for c in chroms], dtype=bool),
        "chrom_chr18_22": np.array([c in (VAL_CHROMS | TEST_CHROMS) for c in chroms], dtype=bool),
        "chrom_chr18_19": np.array([c in VAL_CHROMS for c in chroms], dtype=bool),
        "chrom_chr20_22": np.array([c in TEST_CHROMS for c in chroms], dtype=bool),
    }
    tandem_strata = {
        "strict_tandem_3utr": is_tandem,
        "potential_ALE": ~is_tandem,
    }

    preds_for_strata = dict(preds)
    bz_block = None
    if bz_mask.sum() >= 10:
        bz_idx = np.flatnonzero(bz_mask)
        dl_bz_i = np.zeros(len(bz_idx), dtype=np.float64)
        dl_bz_a = np.zeros(len(bz_idx), dtype=np.float64)
        dl_bz_ptl = np.zeros(len(bz_idx), dtype=np.float64)
        dl_bz_ut = np.zeros(len(bz_idx), dtype=np.float64)
        for j, i in enumerate(bz_idx):
            br = borzoi_per_loc[bkeys[i]]
            if mode == "wui":
                dl_bz_i[j] = float(br["delta_wui_immune"])
                dl_bz_a[j] = float(br["delta_wui_all_rna"])
                dl_bz_ptl[j] = float(br["delta_wui_immune_pertrack_log"])
                dl_bz_ut[j] = float(br["delta_wui_immune_unclip_true_ablation"])
            else:
                k_tx = int(df.iloc[i]["tx_pas_idx"])
                dl_bz_i[j] = float(br["delta_pas_immune"][k_tx])
                dl_bz_a[j] = float(br["delta_pas_all_rna"][k_tx])
                dl_bz_ptl[j] = float(br["delta_pas_immune_pertrack_log"][k_tx])
                dl_bz_ut[j] = float(br["delta_pas_immune_unclip_true_ablation"][k_tx])

        y_sub = y_true[bz_idx]
        hb_i, mb_i = eval_qtl_apriori_sign(dl_bz_i, y_sub)
        hb_a, mb_a = eval_qtl_apriori_sign(dl_bz_a, y_sub)
        hb_ptl, mb_ptl = eval_qtl_apriori_sign(dl_bz_ptl, y_sub)
        _, mb_ut = eval_qtl_apriori_sign(dl_bz_ut, y_sub)
        hf_s, mf_s = eval_qtl_apriori_sign(preds["fcis_v2_0_205_lse"][bz_idx], y_sub)
        ha_s, ma_s = eval_qtl_apriori_sign(preds["aparent2_official_80_110"][bz_idx], y_sub)
        hp_s, mp_s = eval_qtl_apriori_sign(preds["polyastrength_cal_T20"][bz_idx], y_sub)

        bz_mc = apply_bh_fdr({
            "fcis_vs_borzoi_immune": mcnemar_exact(hf_s, hb_i),
            "fcis_vs_borzoi_all_rna": mcnemar_exact(hf_s, hb_a),
            "fcis_vs_borzoi_pertrack_log": mcnemar_exact(hf_s, hb_ptl),
            "ap2_vs_borzoi_immune": mcnemar_exact(ha_s, hb_i),
            "polya_T20_vs_borzoi_immune": mcnemar_exact(hp_s, hb_i),
        })
        bz_block = {
            "n_exact_paired": int(len(bz_idx)),
            "fcis_v2_0_205_lse": mf_s,
            "aparent2_official_80_110": ma_s,
            "polyastrength_cal_T20": mp_s,
            "borzoi_immune_rna": mb_i,
            "borzoi_all_rna": mb_a,
            "borzoi_immune_pertrack_log": mb_ptl,
            "borzoi_immune_unclip_true_ablation": mb_ut,
            "mcnemar_paired": bz_mc,
        }
        if bz_mask.all():
            preds_for_strata["borzoi_immune_rna"] = dl_bz_i
            preds_for_strata["borzoi_all_rna"] = dl_bz_a
            preds_for_strata["borzoi_immune_pertrack_log"] = dl_bz_ptl
            metrics_map["borzoi_immune_rna"] = mb_i
            metrics_map["borzoi_all_rna"] = mb_a
            metrics_map["borzoi_immune_pertrack_log"] = mb_ptl
            metrics_map["borzoi_immune_unclip_true_ablation"] = mb_ut
            mcnemar_full_raw["fcis_vs_borzoi_immune"] = mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hb_i)
            mcnemar_full_raw["fcis_vs_borzoi_pertrack_log"] = mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hb_ptl)

    mcnemar_full = apply_bh_fdr(mcnemar_full_raw)
    tandem_tbl = {sn: {k: eval_subset_metrics(pv, y_true, sm) for k, pv in preds_for_strata.items()} for sn, sm in tandem_strata.items()}
    chrom_tbl = {sn: {k: eval_subset_metrics(pv, y_true, sm) for k, pv in preds_for_strata.items()} for sn, sm in chrom_strata.items()}

    res = {
        "cohort": tag,
        "n_total": int(len(df)),
        "n_unique_genes": int(df["ensg"].nunique()),
        "n_unique_snps": int(df["canonical_snp_hg38"].nunique()),
        "wui_weighting": "exact_genomic_relative_distance" if mode == "wui" else "target_tx_pas_prob",
        "metrics_all": metrics_map,
        "tandem_vs_ale": tandem_tbl,
        "chrom_stratification": chrom_tbl,
        "mcnemar_all": mcnemar_full,
    }
    if bz_block is not None:
        res["borzoi_strictly_paired_subset"] = bz_block

    print(f"\n--- [{tag}] (n={len(df)}, uniq_genes={df['ensg'].nunique()}, borzoi_paired={int(bz_mask.sum())}/{len(df)}) ---", flush=True)
    for k in [
        "fcis_v2_0_205_lse",
        "fcis_v2_77_127_iso",
        "immuno_band80_110_d0cal",
        "immuno_band77_127_d0cal",
        "aparent2_official_80_110",
        "aparent2_wide_77_127",
        "polyastrength_raw_T10",
        "polyastrength_cal_T20",
    ]:
        m = metrics_map[k]
        print(
            f"  {k:<26s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p1={m['binom_p']:.2e}, z0={m['n_zero_preds']}) rho={m['rho']:+.4f} | "
            f"TopQ({m['topq_n']:2d})={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}",
            flush=True,
        )
    if bz_block is not None:
        print(f"  [Paired Borzoi Exact Subset n={bz_block['n_exact_paired']}]:", flush=True)
        for lbl, key in [
            ("f_cis v2", "fcis_v2_0_205_lse"),
            ("AP2_official", "aparent2_official_80_110"),
            ("PolyaStr_T20", "polyastrength_cal_T20"),
            ("Borzoi_Imm(uF)", "borzoi_immune_rna"),
            ("Borzoi_PTLog", "borzoi_immune_pertrack_log"),
            ("Borzoi_All(uF)", "borzoi_all_rna"),
        ]:
            m = bz_block[key]
            print(
                f"    {lbl:<16s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p1={m['binom_p']:.2e}) rho={m['rho']:+.4f} | "
                f"TopQ({m['topq_n']:2d})={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}",
                flush=True,
            )
    return res


def eval_full_table2(fcis: CisEncoderV2, ap2: ExactAPARENT2, polya: ExactPolyaStrength) -> dict:
    print("\n=== [TABLE 2 FULL RE-EVALUATION] ALL 21,734 MPRA Human Measured Variants (TRUE Official APARENT2!) ===", flush=True)
    t0 = time.time()
    vdf = pd.read_parquet(P1_DIR / "mpra_measured_variants_test.parquet")
    v240 = pd.read_parquet(SOTA_DIR / "mpra_measured_variants_polya240.parquet")
    y_dlo = vdf["delta_logodds_true"].values.astype(np.float64)
    N = len(vdf)

    all_205 = pd.unique(np.concatenate([vdf["seq_ref_205"].values, vdf["seq_var_205"].values])).tolist()
    idx_205 = {s: i for i, s in enumerate(all_205)}
    r_i205 = np.array([idx_205[s] for s in vdf["seq_ref_205"].values], dtype=np.int64)
    v_i205 = np.array([idx_205[s] for s in vdf["seq_var_205"].values], dtype=np.int64)

    all_240 = pd.unique(np.concatenate([v240["seq_ref_240"].values, v240["seq_var_240"].values])).tolist()
    idx_240 = {s: i for i, s in enumerate(all_240)}
    r_i240 = np.array([idx_240[s] for s in v240["seq_ref_240"].values], dtype=np.int64)
    v_i240 = np.array([idx_240[s] for s in v240["seq_var_240"].values], dtype=np.int64)
    print(f"  Deduplicated {2*N:,} variant seqs -> {len(all_205):,} unique 205-nt & {len(all_240):,} unique 240-nt seqs (device={DEVICE})", flush=True)

    fc_cut = forward_fcis_cut_logits(fcis, all_205, batch_size=512)
    fc_l206 = torch.cat([fc_cut, torch.zeros((fc_cut.size(0), 1), dtype=torch.float32)], dim=-1)
    ap_l206 = forward_ap2_logits206(ap2, all_205, batch_size=512)
    ps_sc = forward_polya_scores(polya, all_240, batch_size=512)

    fc_0_205 = readout_from_logits206(fc_l206, "all_0_205_lse")
    fc_77_127 = readout_from_logits206(fc_l206, "band_77_127")
    fc_80_110_d0cal = readout_band_calibrated_f64(fc_cut, (80, 110), DEV_CAL_D0_80_110)
    fc_77_127_d0cal = readout_band_calibrated_f64(fc_cut, (77, 127), DEV_CAL_D0_77_127)
    ap_80_110 = readout_from_logits206(ap_l206, "official_80_110")
    ap_77_127 = readout_from_logits206(ap_l206, "band_77_127")

    d_fc = fc_0_205[v_i205] - fc_0_205[r_i205]
    d_fc77 = fc_77_127[v_i205] - fc_77_127[r_i205]
    d_fc80_cal = fc_80_110_d0cal[v_i205] - fc_80_110_d0cal[r_i205]
    d_fc77_cal = fc_77_127_d0cal[v_i205] - fc_77_127_d0cal[r_i205]
    d_ap80 = ap_80_110[v_i205] - ap_80_110[r_i205]
    d_ap77 = ap_77_127[v_i205] - ap_77_127[r_i205]
    d_ps = ps_sc[v_i240] - ps_sc[r_i240]

    def _slice(mask, name):
        yt = y_dlo[mask]
        rf, rhof = float(pearsonr(yt, d_fc[mask])[0]), float(spearmanr(yt, d_fc[mask])[0])
        rf77, rhof77 = float(pearsonr(yt, d_fc77[mask])[0]), float(spearmanr(yt, d_fc77[mask])[0])
        rf80c, rhof80c = float(pearsonr(yt, d_fc80_cal[mask])[0]), float(spearmanr(yt, d_fc80_cal[mask])[0])
        rf77c, rhof77c = float(pearsonr(yt, d_fc77_cal[mask])[0]), float(spearmanr(yt, d_fc77_cal[mask])[0])
        ra80, rhoa80 = float(pearsonr(yt, d_ap80[mask])[0]), float(spearmanr(yt, d_ap80[mask])[0])
        ra77, rhoa77 = float(pearsonr(yt, d_ap77[mask])[0]), float(spearmanr(yt, d_ap77[mask])[0])
        rp, rhop = float(pearsonr(yt, d_ps[mask])[0]), float(spearmanr(yt, d_ps[mask])[0])
        print(
            f"  {name:<21s} (n={int(mask.sum()):5d}) | f_cis: {rf:.4f}/{rhof:.4f} | "
            f"cal80-110: {rf80c:.4f}/{rhof80c:.4f} | cal77-127: {rf77c:.4f}/{rhof77c:.4f} | "
            f"AP2_off[80:110]: {ra80:.4f}/{rhoa80:.4f} | PolyaStr: {rp:.4f}/{rhop:.4f} | "
            f"d(cal80-AP2)={rf80c-ra80:+.4f}/{rhof80c-rhoa80:+.4f}",
            flush=True,
        )
        return {
            "n": int(mask.sum()),
            "fcis_v2_r": round(rf, 4),
            "fcis_v2_rho": round(rhof, 4),
            "fcis_v2_77_127_r": round(rf77, 4),
            "fcis_v2_77_127_rho": round(rhof77, 4),
            "immuno_band80_110_d0cal_r": round(rf80c, 4),
            "immuno_band80_110_d0cal_rho": round(rhof80c, 4),
            "immuno_band77_127_d0cal_r": round(rf77c, 4),
            "immuno_band77_127_d0cal_rho": round(rhof77c, 4),
            "ap2_official_80_110_r": round(ra80, 4),
            "ap2_official_80_110_rho": round(rhoa80, 4),
            "ap2_wide_77_127_r": round(ra77, 4),
            "ap2_wide_77_127_rho": round(rhoa77, 4),
            "polyastrength_r": round(rp, 4),
            "polyastrength_rho": round(rhop, 4),
            "delta_r_fcis_minus_ap2_official": round(rf - ra80, 4),
            "delta_rho_fcis_minus_ap2_official": round(rhof - rhoa80, 4),
            "delta_r_immuno_band80_110_d0cal_minus_ap2_official": round(rf80c - ra80, 4),
            "delta_rho_immuno_band80_110_d0cal_minus_ap2_official": round(rhof80c - rhoa80, 4),
        }

    all_m = np.ones(N, dtype=bool)
    return {
        "overall_all": _slice(all_m, "Overall (all 21,734)"),
        "snv": _slice((vdf["variant_type"] == "snv").values, "SNV"),
        "tgta": _slice((vdf["variant_type"] == "tgta").values, "TGTA (CFIm)"),
        "clinvar_wt": _slice((vdf["experiment"] == "clinvar_wt").values, "clinvar_wt"),
        "acmg_combined": _slice(vdf["experiment"].isin(["acmg_apadb", "acmg_polyadb"]).values, "ACMG (apadb+polyadb)"),
        "acmg_apadb": _slice((vdf["experiment"] == "acmg_apadb").values, "acmg_apadb"),
        "acmg_polyadb": _slice((vdf["experiment"] == "acmg_polyadb").values, "acmg_polyadb"),
        "sensitive_genes": _slice((vdf["experiment"] == "sensitive_genes").values, "sensitive_genes"),
        "max_iso": _slice((vdf["experiment"] == "max_iso").values, "max_iso"),
        "max_cut": _slice((vdf["experiment"] == "max_cut").values, "max_cut"),
    }


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description="ImmunoASO Unified Cis-Encoder vs External SOTAs (MPRA 21,734 + v2_clean 3'aQTL)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    DEVICE = phase4_device() if args.device == "auto" else select_inference_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    print(f"=== [ImmunoASO Unified Cis-Encoder 4-Way SOTA Evaluation | device={DEVICE} | strict float32 + float64 softmax] ===", flush=True)
    ck = torch.load(UNIFIED_CKPT, map_location="cpu", weights_only=False)
    unified = ImmunoASOUnified(**ck["config"]).to(DEVICE, dtype=torch.float32).eval()
    load_unified_checkpoint(unified, UNIFIED_CKPT, map_location=DEVICE, allow_legacy_gtex_head_migration=False)
    fcis = unified.cis_encoder.eval()
    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).to(DEVICE, dtype=torch.float32).eval()
    polya = ExactPolyaStrength(PS_H5).to(DEVICE, dtype=torch.float32).eval()
    borzoi_per_loc = json.loads(BORZOI_JSON.read_text(encoding="utf-8"))["per_locus_scores"]

    df_b_lead = pd.read_parquet(V2_QTL_DIR / "primary_naive_b_v2_lead_per_gene.parquet")
    df_b_all = pd.read_parquet(V2_QTL_DIR / "primary_naive_b_v2_all_snps.parquet")
    df_t_lead = pd.read_parquet(V2_QTL_DIR / "primary_cd4t_v2_lead_per_gene.parquet")
    df_t_all = pd.read_parquet(V2_QTL_DIR / "primary_cd4t_v2_all_snps.parquet")
    df_lcl = pd.read_parquet(V2_QTL_DIR / "geuvadis_lcl_v2_lead_per_gene.parquet")
    df_lcl_tandem = df_lcl[df_lcl["is_strict_tandem_3utr"]].reset_index(drop=True)

    qtl_results = {
        "table3a_primary_naive_b_lead_per_gene": eval_clean_qtl_cohort(
            "Table3A_Primary_Naive_B_LeadPerGene", df_b_lead, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=True, expect_full_borzoi=True
        ),
        "table3a_supp_primary_naive_b_all_snps": eval_clean_qtl_cohort(
            "Table3A_Supp_Primary_Naive_B_AllSNPs", df_b_all, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=False, expect_full_borzoi=False
        ),
        "table3b_ebv_lcl_geuvadis_all_clean": eval_clean_qtl_cohort(
            "Table3B_EBV_LCL_GEUVADIS_AllClean", df_lcl, fcis, ap2, polya, borzoi_per_loc, mode="tx_pas", expect_lead_unique=True, expect_full_borzoi=True
        ),
        "table3b_ebv_lcl_geuvadis_strict_tandem": eval_clean_qtl_cohort(
            "Table3B_EBV_LCL_GEUVADIS_StrictTandem", df_lcl_tandem, fcis, ap2, polya, borzoi_per_loc, mode="tx_pas", expect_lead_unique=True, expect_full_borzoi=True
        ),
        "table4a_primary_cd4t_lead_per_gene": eval_clean_qtl_cohort(
            "Table4A_Primary_CD4T_LeadPerGene", df_t_lead, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=True, expect_full_borzoi=True
        ),
        "table4a_supp_primary_cd4t_all_snps": eval_clean_qtl_cohort(
            "Table4A_Supp_Primary_CD4T_AllSNPs", df_t_all, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=False, expect_full_borzoi=False
        ),
    }

    tab2 = eval_full_table2(fcis, ap2, polya)

    payload = {
        "meta": {
            "audit_version": "immunoaso_unified_cis_encoder_100pct_borzoi_unclip_false_f64_softmax",
            "model_class": "ImmunoASOUnified.cis_encoder",
            "checkpoint": "checkpoints/causal_v2/immunoaso_unified_best_ema.pt",
            "n_parameters_unified": int(unified.count_parameters()),
            "n_parameters_cis_encoder": int(fcis.count_parameters()),
            "eval_dtype": "strict_float32_tf32_off_with_float64_softmax",
            "post_hoc_sign_flipping": False,
            "borzoi_protocol": "100% paired across all 373/373 lead loci (88 LCL, 227 CD4+ T, 58 Naive B); official calico/borzoi unclip=False + --rc.",
            "naming_fixes": "polyastrength_cal_T05 -> polyastrength_cal_T20 (logit_scale=0.5 == T=2.0); aparent2_wide_77_127.",
            "aparent2_fix": "Loaded aparent_lib_conv bias:0 + official HDF5 lambda_58 [80:110] and [77:127] isoform log-odds",
            "wui_weights": "Exact genomic relative distance abs(coord_k - coord_0) / UTR_span",
            "binom_p_note": "One-sided exact binomial test (H1: directional accuracy > 0.50).",
            "mcnemar_note": "Exact two-sided binomial test on discordant pairs; both unadjusted `mcnemar_p` and within-cohort Benjamini-Hochberg FDR-adjusted `mcnemar_fdr_bh` reported.",
            "cis_band_d0_calibration": {
                "source": "results/route_a_cis_d0_calibration.json (fitted strictly on mpra_random_train/val; ZERO test contact)",
                "immuno_band80_110_d0cal": {"band": [80, 110], "d0": DEV_CAL_D0_80_110, "clip_val": DEV_CAL_CLIP_VAL},
                "immuno_band77_127_d0cal": {"band": [77, 127], "d0": DEV_CAL_D0_77_127, "clip_val": DEV_CAL_CLIP_VAL},
            },
            "elapsed_s": round(time.time() - t0, 1),
        },
        "table2_full_21734_variants": tab2,
        "tables_3_4_clean_v2_3aqtl": qtl_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== SAVED IMMUNOASO UNIFIED CIS-ENCODER 4-WAY SOTA REPORT -> {OUT_JSON} in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
