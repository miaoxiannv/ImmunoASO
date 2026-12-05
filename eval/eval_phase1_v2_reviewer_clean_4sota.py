#!/usr/bin/env python3
"""
Reviewer-Proof Full Re-Evaluation (Strict float32, Zero Post-Hoc Sign Flipping)
===============================================================================
Re-evaluates Phase 1 v2 (`CisEncoderV2`) vs. ALL 3 External SOTAs after fixing every P0/P1 bug:
  - TRUE Official APARENT2 (`+aparent_lib_conv/bias:0`, official HDF5 `lambda_58` [80:110]
    isoform log-odds AND [77:127] cleavage-band isoform log-odds).
  - Official PolyaStrength (`T=1.0` raw AND `T=0.5` variance-calibrated softmax).
  - Official Borzoi 524-kb (`johahi/borzoi-replicate-0`, strictly paired on exact-coordinate-matched
    single-gene loci so zero mismatched/chimeric loci contaminate the comparison).
  - Clean v2 3'aQTL Zero-Shot Benchmarks (0% cross-gene mismatch, 0% window frame-shift,
    0% MHC/Ig, 1-Lead-SNP-per-Gene independent primary tables, exact genomic-distance WUI weights).
  - Full Table 2 (ALL 21,734 MPRA human measured variants).
"""

from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "immunoaso" / "models"))
from causal_apa_v2 import CisEncoderV2
from external_sota import (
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
FCIS_CKPT = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
BORZOI_JSON = ROOT / "results" / "borzoi_524kb_qtl_scores.json"
OUT_JSON = ROOT / "results" / "causal_v2_phase1_v2_reviewer_clean_4sota.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict:
    a_only = int(np.sum(hits_a & (~hits_b)))
    b_only = int(np.sum((~hits_a) & hits_b))
    n_disc = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only_fcis_wins": a_only, "b_only_other_wins": b_only, "mcnemar_p": p}


def eval_qtl_apriori_sign(pred: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Strictly a-priori physical-sign evaluation (+1.0 hardcoded; ZERO test-set sign flipping!).
      - WUI / PDUI mode: positive pred = higher distal usage (3'UTR lengthening) = positive exp_beta
      - tx_pas mode: positive pred = higher target PAS usage = positive exp_beta_tx_usage
    """
    n = len(y_true)
    hits_arr = (np.sign(pred) == np.sign(y_true))
    hits = int(hits_arr.sum())
    rho, sp_p = spearmanr(y_true, pred)
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)

    q75 = np.quantile(np.abs(pred), 0.75)
    hc = np.abs(pred) >= q75
    hcn = int(hc.sum())
    hch = int(np.sum(hits_arr[hc]))
    hcr, hcsp = spearmanr(y_true[hc], pred[hc])
    hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
    return hits_arr, {
        "n": int(n),
        "physical_sign": 1.0,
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


@torch.no_grad()
def forward_fcis_cut_logits(model: CisEncoderV2, seqs_205: list[str], batch_size: int = 512) -> torch.Tensor:
    u8 = seqs_to_u8(seqs_205, 205)
    outs = []
    for i in range(0, len(seqs_205), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE))
        outs.append(model.forward(xb, lib_ids=None)["cut_logits_205_base"].float().cpu())
    return torch.cat(outs, dim=0)  # (N, 205)


@torch.no_grad()
def forward_ap2_logits206(ap2: ExactAPARENT2, seqs_205: list[str], batch_size: int = 512) -> torch.Tensor:
    u8 = seqs_to_u8(seqs_205, 205)
    outs = []
    for i in range(0, len(seqs_205), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE)).unsqueeze(2)
        outs.append(ap2.forward_logits_206(xb).float().cpu())
    return torch.cat(outs, dim=0)  # (N, 206)


@torch.no_grad()
def forward_polya_scores(polya: ExactPolyaStrength, seqs_240: list[str], batch_size: int = 512) -> np.ndarray:
    u8 = seqs_to_u8(seqs_240, 240)
    outs = []
    for i in range(0, len(seqs_240), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE))
        outs.append(polya(xb).float().cpu().numpy())
    return np.concatenate(outs)


def readout_from_logits206(l206: torch.Tensor, mode: str) -> np.ndarray:
    if mode == "all_0_205_lse":
        return (torch.logsumexp(l206[:, :205], dim=-1) - l206[:, 205]).numpy()
    elif mode == "official_80_110":
        p = F.softmax(l206, dim=-1)[:, 80:110].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        return torch.log(p / (1.0 - p)).numpy()
    elif mode == "band_77_127":
        p = F.softmax(l206, dim=-1)[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        return torch.log(p / (1.0 - p)).numpy()
    raise ValueError(mode)


def eval_clean_qtl_cohort(
    tag: str,
    df: pd.DataFrame,
    fcis: CisEncoderV2,
    ap2: ExactAPARENT2,
    polya: ExactPolyaStrength,
    borzoi_per_loc: dict,
    mode: str = "wui",
    expect_lead_unique: bool = True,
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
        # Hard runtime assertion: ZERO window frame-shifts!
        for sr_, sa_ in zip(wr, wa):
            assert sum(a != b for a, b in zip(sr_, sa_)) in (0, 1), f"Window shift detected in {tag} row {i}"
        slices.append((len(seqs205), K))
        seqs205.extend(wr); seqs205.extend(wa)
        seqs240.extend(wr240); seqs240.extend(wa240)
        wui_ws.append(np.array(json.loads(df.iloc[i]["wui_weights_json"]), dtype=np.float64))

    fc_cut = forward_fcis_cut_logits(fcis, seqs205)
    fc_l206 = torch.cat([fc_cut, torch.zeros((fc_cut.size(0), 1), dtype=torch.float32)], dim=-1)
    ap_l206 = forward_ap2_logits206(ap2, seqs205)
    ps_raw = forward_polya_scores(polya, seqs240)

    def agg(sc_arr: np.ndarray, temp: float = 1.0) -> np.ndarray:
        dl = np.zeros(len(df), dtype=np.float64)
        for i, (s0, K) in enumerate(slices):
            sr = sc_arr[s0:s0 + K] * temp
            sa = sc_arr[s0 + K:s0 + 2 * K] * temp
            pr = np.exp(sr - sr.max()); pr /= pr.sum()
            pa = np.exp(sa - sa.max()); pa /= pa.sum()
            if mode == "wui":
                # TRUE genomic relative-distance WUI weights (abs(coord_k - coord_0) / span)
                pw = wui_ws[i]
                dl[i] = float((pa * pw).sum() - (pr * pw).sum())
            else:
                k_tx = int(df.iloc[i]["tx_pas_idx"])
                dl[i] = float(pa[k_tx] - pr[k_tx])
        return dl

    y_true = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)

    preds = {
        "fcis_v2_0_205_lse": agg(readout_from_logits206(fc_l206, "all_0_205_lse")),
        "fcis_v2_77_127_iso": agg(readout_from_logits206(fc_l206, "band_77_127")),
        "aparent2_official_80_110": agg(readout_from_logits206(ap_l206, "official_80_110")),
        "aparent2_band_77_127": agg(readout_from_logits206(ap_l206, "band_77_127")),
        "polyastrength_raw_T10": agg(ps_raw, temp=1.0),
        "polyastrength_cal_T05": agg(ps_raw, temp=0.5),
    }

    hits_map, metrics_map = {}, {}
    for k, pv in preds.items():
        h_, m_ = eval_qtl_apriori_sign(pv, y_true)
        hits_map[k] = h_
        metrics_map[k] = m_

    res = {
        "cohort": tag,
        "n_total": int(len(df)),
        "n_unique_genes": int(df["ensg"].nunique()),
        "n_unique_snps": int(df["canonical_snp_hg38"].nunique()),
        "wui_weighting": "exact_genomic_relative_distance" if mode == "wui" else "target_tx_pas_prob",
        "metrics_all": metrics_map,
        "mcnemar_fcis_vs_ap2_official": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["aparent2_official_80_110"]),
        "mcnemar_fcis_vs_ap2_77_127": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["aparent2_band_77_127"]),
        "mcnemar_fcis_vs_polya_T10": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["polyastrength_raw_T10"]),
        "mcnemar_fcis_vs_polya_T05": mcnemar_exact(hits_map["fcis_v2_0_205_lse"], hits_map["polyastrength_cal_T05"]),
    }

    # Strictly paired 4-way SOTA on exact-Borzoi-matched subset (exact same SNP & proximal/distal PAS coords!)
    bz_mask = df["borzoi_exact_avail"].values.astype(bool)
    if bz_mask.sum() >= 10:
        bz_idx = np.flatnonzero(bz_mask)
        dl_bz_i = np.zeros(len(bz_idx), dtype=np.float64)
        dl_bz_a = np.zeros(len(bz_idx), dtype=np.float64)
        for j, i in enumerate(bz_idx):
            br = borzoi_per_loc[str(df.iloc[i]["borzoi_key"])]
            if mode == "wui":
                dl_bz_i[j] = float(br["delta_wui_immune"])
                dl_bz_a[j] = float(br["delta_wui_all_rna"])
            else:
                k_tx = int(df.iloc[i]["tx_pas_idx"])
                dl_bz_i[j] = float(br["delta_pas_immune"][k_tx])
                dl_bz_a[j] = float(br["delta_pas_all_rna"][k_tx])
        y_sub = y_true[bz_idx]
        hb_i, mb_i = eval_qtl_apriori_sign(dl_bz_i, y_sub)
        hb_a, mb_a = eval_qtl_apriori_sign(dl_bz_a, y_sub)
        hf_s, mf_s = eval_qtl_apriori_sign(preds["fcis_v2_0_205_lse"][bz_idx], y_sub)
        ha_s, ma_s = eval_qtl_apriori_sign(preds["aparent2_official_80_110"][bz_idx], y_sub)
        hp_s, mp_s = eval_qtl_apriori_sign(preds["polyastrength_cal_T05"][bz_idx], y_sub)
        res["borzoi_strictly_paired_subset"] = {
            "n_exact_paired": int(len(bz_idx)),
            "fcis_v2_0_205_lse": mf_s,
            "aparent2_official_80_110": ma_s,
            "polyastrength_cal_T05": mp_s,
            "borzoi_immune_rna": mb_i,
            "borzoi_all_rna": mb_a,
            "mcnemar_fcis_vs_borzoi_immune": mcnemar_exact(hf_s, hb_i),
            "mcnemar_ap2_vs_borzoi_immune": mcnemar_exact(ha_s, hb_i),
        }

    # Print crisp console summary
    print(f"\n--- [{tag}] (n={len(df)}, uniq_genes={df['ensg'].nunique()}, ZERO shift/mismatch/MHC/flip) ---", flush=True)
    for k in ["fcis_v2_0_205_lse", "fcis_v2_77_127_iso", "aparent2_official_80_110", "aparent2_band_77_127", "polyastrength_raw_T10", "polyastrength_cal_T05"]:
        m = metrics_map[k]
        print(f"  {k:<26s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p={m['binom_p']:.2e}) rho={m['rho']:+.4f} | TopQ({m['topq_n']:2d})={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}", flush=True)
    print(f"  McNemar(f_cis vs AP2_official): {res['mcnemar_fcis_vs_ap2_official']}", flush=True)
    if "borzoi_strictly_paired_subset" in res:
        bs = res["borzoi_strictly_paired_subset"]
        print(f"  [Paired Borzoi Exact Subset n={bs['n_exact_paired']}]:", flush=True)
        for lbl, key in [("f_cis v2", "fcis_v2_0_205_lse"), ("AP2_official", "aparent2_official_80_110"), ("PolyaStr_T05", "polyastrength_cal_T05"), ("Borzoi_Immune", "borzoi_immune_rna"), ("Borzoi_AllRNA", "borzoi_all_rna")]:
            m = bs[key]
            print(f"    {lbl:<16s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p={m['binom_p']:.2e}) rho={m['rho']:+.4f} | TopQ({m['topq_n']:2d})={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}", flush=True)
        print(f"    McNemar(f_cis vs Borzoi_Imm): {bs['mcnemar_fcis_vs_borzoi_immune']} | (AP2 vs Borzoi_Imm): {bs['mcnemar_ap2_vs_borzoi_immune']}", flush=True)
    return res


def eval_full_table2(fcis: CisEncoderV2, ap2: ExactAPARENT2, polya: ExactPolyaStrength) -> dict:
    print("\n=== [TABLE 2 FULL RE-EVALUATION] ALL 21,734 MPRA Human Measured Variants (TRUE Official APARENT2!) ===", flush=True)
    t0 = time.time()
    vdf = pd.read_parquet(P1_DIR / "mpra_measured_variants_test.parquet")
    v240 = pd.read_parquet(SOTA_DIR / "mpra_measured_variants_polya240.parquet")
    y_dlo = vdf["delta_logodds_true"].values.astype(np.float64)
    N = len(vdf)

    # Deduplicate unique 205-nt and 240-nt sequences so ref sequences shared across multiple variants run ONCE!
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
    print(f"  Scored f_cis v2 on {len(all_205):,} unique seqs in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    ap_l206 = forward_ap2_logits206(ap2, all_205, batch_size=512)
    print(f"  Scored TRUE Official APARENT2 on {len(all_205):,} unique seqs in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    ps_sc = forward_polya_scores(polya, all_240, batch_size=512)
    print(f"  Scored Official PolyaStrength on {len(all_240):,} unique seqs in {time.time()-t2:.1f}s", flush=True)

    fc_0_205 = readout_from_logits206(fc_l206, "all_0_205_lse")
    fc_77_127 = readout_from_logits206(fc_l206, "band_77_127")
    ap_80_110 = readout_from_logits206(ap_l206, "official_80_110")
    ap_77_127 = readout_from_logits206(ap_l206, "band_77_127")

    d_fc = fc_0_205[v_i205] - fc_0_205[r_i205]
    d_fc77 = fc_77_127[v_i205] - fc_77_127[r_i205]
    d_ap80 = ap_80_110[v_i205] - ap_80_110[r_i205]
    d_ap77 = ap_77_127[v_i205] - ap_77_127[r_i205]
    d_ps = ps_sc[v_i240] - ps_sc[r_i240]

    def _slice(mask, name):
        yt = y_dlo[mask]
        rf, rhof = float(pearsonr(yt, d_fc[mask])[0]), float(spearmanr(yt, d_fc[mask])[0])
        rf77, rhof77 = float(pearsonr(yt, d_fc77[mask])[0]), float(spearmanr(yt, d_fc77[mask])[0])
        ra80, rhoa80 = float(pearsonr(yt, d_ap80[mask])[0]), float(spearmanr(yt, d_ap80[mask])[0])
        ra77, rhoa77 = float(pearsonr(yt, d_ap77[mask])[0]), float(spearmanr(yt, d_ap77[mask])[0])
        rp, rhop = float(pearsonr(yt, d_ps[mask])[0]), float(spearmanr(yt, d_ps[mask])[0])
        print(
            f"  {name:<21s} (n={int(mask.sum()):5d}) | f_cis: {rf:.4f}/{rhof:.4f} | "
            f"AP2_off[80:110]: {ra80:.4f}/{rhoa80:.4f} | AP2[77:127]: {ra77:.4f}/{rhoa77:.4f} | "
            f"PolyaStr: {rp:.4f}/{rhop:.4f} | Δ(fc-AP2off)={rf-ra80:+.4f}/{rhof-rhoa80:+.4f}",
            flush=True,
        )
        return {
            "n": int(mask.sum()),
            "fcis_v2_r": round(rf, 4), "fcis_v2_rho": round(rhof, 4),
            "fcis_v2_77_127_r": round(rf77, 4), "fcis_v2_77_127_rho": round(rhof77, 4),
            "ap2_official_80_110_r": round(ra80, 4), "ap2_official_80_110_rho": round(rhoa80, 4),
            "ap2_band_77_127_r": round(ra77, 4), "ap2_band_77_127_rho": round(rhoa77, 4),
            "polyastrength_r": round(rp, 4), "polyastrength_rho": round(rhop, 4),
            "delta_r_fcis_minus_ap2_official": round(rf - ra80, 4),
            "delta_rho_fcis_minus_ap2_official": round(rhof - rhoa80, 4),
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
    t0 = time.time()
    print(f"=== [Reviewer-Clean Full 4-Way SOTA Re-Evaluation | device={DEVICE} | strict float32] ===", flush=True)
    ck = torch.load(FCIS_CKPT, map_location=DEVICE, weights_only=False)
    fcis = CisEncoderV2(**ck["config"]).to(DEVICE).float().eval()
    fcis.load_state_dict(ck["model_state_dict"], strict=True)
    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).to(DEVICE).float().eval()
    polya = ExactPolyaStrength(PS_H5).to(DEVICE).float().eval()
    borzoi_per_loc = json.loads(BORZOI_JSON.read_text(encoding="utf-8"))["per_locus_scores"]

    # 1. Run ALL clean v2 3'aQTL benchmarks FIRST (< 15s!)
    df_b_lead = pd.read_parquet(V2_QTL_DIR / "primary_naive_b_v2_lead_per_gene.parquet")
    df_b_all = pd.read_parquet(V2_QTL_DIR / "primary_naive_b_v2_all_snps.parquet")
    df_t_lead = pd.read_parquet(V2_QTL_DIR / "primary_cd4t_v2_lead_per_gene.parquet")
    df_t_all = pd.read_parquet(V2_QTL_DIR / "primary_cd4t_v2_all_snps.parquet")
    df_lcl = pd.read_parquet(V2_QTL_DIR / "geuvadis_lcl_v2_lead_per_gene.parquet")
    df_lcl_tandem = df_lcl[df_lcl["is_strict_tandem_3utr"]].reset_index(drop=True)

    qtl_results = {
        "table3a_primary_naive_b_lead_per_gene": eval_clean_qtl_cohort("Table3A_Primary_Naive_B_LeadPerGene", df_b_lead, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=True),
        "table3a_supp_primary_naive_b_all_snps": eval_clean_qtl_cohort("Table3A_Supp_Primary_Naive_B_AllSNPs", df_b_all, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=False),
        "table3b_ebv_lcl_geuvadis_all_clean": eval_clean_qtl_cohort("Table3B_EBV_LCL_GEUVADIS_AllClean", df_lcl, fcis, ap2, polya, borzoi_per_loc, mode="tx_pas", expect_lead_unique=True),
        "table3b_ebv_lcl_geuvadis_strict_tandem": eval_clean_qtl_cohort("Table3B_EBV_LCL_GEUVADIS_StrictTandem", df_lcl_tandem, fcis, ap2, polya, borzoi_per_loc, mode="tx_pas", expect_lead_unique=True),
        "table4a_primary_cd4t_lead_per_gene": eval_clean_qtl_cohort("Table4A_Primary_CD4T_LeadPerGene", df_t_lead, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=True),
        "table4a_supp_primary_cd4t_all_snps": eval_clean_qtl_cohort("Table4A_Supp_Primary_CD4T_AllSNPs", df_t_all, fcis, ap2, polya, borzoi_per_loc, mode="wui", expect_lead_unique=False),
    }

    # 2. Run FULL Table 2 (21,734 measured human variants)
    tab2 = eval_full_table2(fcis, ap2, polya)

    payload = {
        "meta": {
            "audit_version": "v2_reviewer_clean_zero_peeking_zero_shift_zero_gene_mismatch",
            "eval_dtype": "strict_float32",
            "post_hoc_sign_flipping": False,
            "aparent2_fix": "Loaded aparent_lib_conv bias:0 + official HDF5 lambda_58 [80:110] and [77:127] isoform log-odds",
            "wui_weights": "Exact genomic relative distance abs(coord_k - coord_0) / UTR_span",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "table2_full_21734_variants": tab2,
        "tables_3_4_clean_v2_3aqtl": qtl_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== SAVED REVIEWER-CLEAN FULL 4-WAY SOTA REPORT -> {OUT_JSON} in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
