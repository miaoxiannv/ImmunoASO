#!/usr/bin/env python3
"""
Phase 4 Requirement #4: Pharma-Grade Autoimmune B-Cell ASO Pipeline Refresh with Frozen CausalAPA-v2 (Phase 3)
==============================================================================================================
Refreshes all 54 pharma-audited priority autoimmune candidates (`IFNAR1`, `IFNAR2`, `IKZF1`, `MAPK1`, `CD40`)
and the 18-row wet-lab micro-walk panel (`wetlab_microwalk_panel_v10_1.csv`, including the 2 MASON GC-stratified
non-targeting negative controls `IASO-CTRL-NT-LOWGC` & `IASO-CTRL-NT-MIDGC`) using:
  - Frozen `CausalAPA-v2 (Phase 3)` (`causal_apa_v2_phase3_best_ema.pt`, Primary Human `B_NAIVE` cell state!)
  - Fixed `aso_operator.py`: exact 9-col PAS geometry + true 20-nt ViennaRNA `hc_add_up` per-base loop +
    fair on-manifold `MC16` random-nucleotide marginalization (`M0..M3b`)
  - Exact Roche `true20` net hybridization energy re-audit (`p3_dg_open_true20_kcal`, `p3_dg_eff_true20_kcal`,
    `p3_flank_max_abs_dbpp_true20`, `p3_roche_dg_net_true20_kcal`, `p3_in_roche_sweet_spot_true20`)
  - 100% preservation of all cached pharma-grade audits (`GGGenome`, `gnomAD`, `Cyno`/`Mouse`, `MASON`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.device import select_inference_device
from immunoaso.models.aso_operator import compute_aso_viennarna_physics, evaluate_aso_on_locus
from immunoaso.models.causal_apa_v2 import CisEncoderV2, CausalAPAv2Endogenous, CausalAPAv2Interventional
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024
from immunoaso.twobit import open_twobit

HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
CAT_V2 = ROOT / "data" / "causal_v2" / "pillar2_multitissue" / "polyasite2_gene_pas_catalog_v2.parquet"
P2_H5 = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_meta.json"
PHARMA_CACHE = ROOT / "results" / "pharma_grade_upgrade_v10_1.json"
PANEL_CSV = ROOT / "results" / "wetlab_microwalk_panel_v10_1.csv"

CKPT_FCIS = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
CKPT_P2 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase2_best_ema.pt"
CKPT_P3 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase3_best_ema.pt"

OUT_PANEL_CSV = ROOT / "results" / "wetlab_microwalk_panel_causal_v2_phase4.csv"
OUT_JSON = ROOT / "results" / "autoimmune_aso_causal_v2_phase4_pharma_summary.json"

ROCHE_SWEET_LO = -38.0
ROCHE_SWEET_HI = -24.0

_WORKER_TB = None


def _init_fold_worker():
    global _WORKER_TB
    _WORKER_TB = open_twobit(str(HG38_2BIT))


def _fold_candidate_job(item):
    ckey, linfo, aso_seq, s0, e0 = item
    th = compute_aso_viennarna_physics(
        _WORKER_TB,
        linfo["chrom"],
        linfo["strand"],
        linfo["pas_coords"],
        aso_seq,
        int(s0),
        int(e0),
    )
    return ckey, th


def parse_hg38_coord(coord_str: str) -> tuple[str, int, int, str]:
    ch, rest = coord_str.split(":")
    span, sd_part = rest.split("(")
    s0, e0 = span.split("-")
    return ch, int(s0), int(e0), sd_part.rstrip(")")


def compute_roche_true20(dg_duplex: float, dg_open_true20: float, dg_self: float, dg_moe: float, dg_5mc: float, dg_ps: float) -> tuple[float, bool]:
    dg_net = float(dg_duplex) + float(dg_open_true20) + max(0.0, -float(dg_self)) + float(dg_moe) + float(dg_5mc) + float(dg_ps)
    return round(dg_net, 2), bool(ROCHE_SWEET_LO <= dg_net <= ROCHE_SWEET_HI)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Phase 4 Pharma-Grade Autoimmune ASO Pipeline Refresh")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mask-mode", default="mc16", choices=["mc16", "unif025", "zero"])
    args = parser.parse_args()

    t0 = time.time()
    device = select_inference_device(args.device)
    print(f"=== [Phase 4: Autoimmune B-Cell Pharma-Grade ASO Refresh | CausalAPA-v2 Phase 3 | device={device} | mask={args.mask_mode}] ===", flush=True)

    cat = pd.read_parquet(CAT_V2)
    meta2 = json.loads(P2_META.read_text(encoding="utf-8"))
    with h5py.File(P2_H5, "r") as hf:
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).to(device, dtype=torch.float32)
    rbp126 = list(meta2["rbp_126_names"])
    wb_idx = meta2["gtex_tissues"].index("Whole_Blood")

    ck_fc = torch.load(CKPT_FCIS, map_location="cpu", weights_only=False)
    fcis = CisEncoderV2(**ck_fc["config"]).to(device, dtype=torch.float32).eval()
    fcis.load_state_dict(ck_fc["model_state_dict"], strict=True)

    ck_rbp = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(
        n_rbps=len(ck_rbp["rbps"]),
        d_model=int(ck_rbp["d_model"]),
        seq_len=int(ck_rbp["seq_len"]),
    ).to(device, dtype=torch.float32).eval()
    rbp.load_state_dict(ck_rbp["model"], strict=True)

    ck_p2 = torch.load(CKPT_P2, map_location="cpu", weights_only=False)
    p2 = CausalAPAv2Endogenous(**ck_p2["config"]).to(device, dtype=torch.float32).eval()
    p2.load_state_dict(ck_p2["model_state_dict"], strict=True)

    ck_p3 = torch.load(CKPT_P3, map_location="cpu", weights_only=False)
    p3 = CausalAPAv2Interventional(**ck_p3["config"]).to(device, dtype=torch.float32).eval()
    p3.load_state_dict(ck_p3["model_state_dict"], strict=True)

    # Primary Human B_NAIVE state (im_state = 2) anchored on Whole_Blood
    a_b2, gl_b2 = p2.get_immune_activity(torch.tensor([2], device=device), gtex_rbp_z[wb_idx], use_delta=True)
    a_b3, gl_b3 = p3.get_immune_activity(torch.tensor([2], device=device), gtex_rbp_z[wb_idx], use_delta=True)

    tb = open_twobit(str(HG38_2BIT))
    pg = json.loads(PHARMA_CACHE.read_text(encoding="utf-8"))
    mw_df = pd.read_csv(PANEL_CSV)

    genes_5 = ["IFNAR1", "IFNAR2", "IKZF1", "MAPK1", "CD40"]
    gene_loci = {}
    for g in genes_5:
        row = cat[cat["gene_symbol"] == g].sort_values("pooled_total_tpm", ascending=False).iloc[0]
        sd = str(row["strand"])
        coords = sorted([int(x) for x in json.loads(row["pas_coords_json"])], reverse=(sd == "-"))
        gene_loci[g] = {"chrom": str(row["chrom"]), "strand": sd, "pas_coords": coords}

    # Collect all unique candidates across 54-pool + 18-panel for parallel ViennaRNA true-20nt folding
    unique_jobs = {}
    for g in genes_5:
        for cand in pg["audited_priority_pool_top8_per_gene"][g]:
            ck = (g, str(cand["aso_seq_5to3"]).upper(), int(cand["target_hg38_start"]), int(cand["target_hg38_end"]))
            unique_jobs[ck] = (ck, gene_loci[g], ck[1], ck[2], ck[3])
    for _, r in mw_df.iterrows():
        g = str(r["gene"])
        coord_s = str(r["target_hg38_coord"])
        if g in gene_loci and ":" in coord_s and "-" in coord_s:
            _, s0, e0, _ = parse_hg38_coord(coord_s)
            ck = (g, str(r["aso_seq_5to3"]).upper(), int(s0), int(e0))
            unique_jobs[ck] = (ck, gene_loci[g], ck[1], ck[2], ck[3])

    job_list = list(unique_jobs.values())
    workers = min(len(job_list), int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    thermo_cache = {}
    t_fold = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_fold_worker) as pool:
            for ck, th in pool.map(_fold_candidate_job, job_list):
                thermo_cache[ck] = th
    else:
        for ck, linfo, seq_, s0, e0 in job_list:
            thermo_cache[ck] = compute_aso_viennarna_physics(
                tb, linfo["chrom"], linfo["strand"], linfo["pas_coords"], seq_, int(s0), int(e0)
            )
    print(f"  [ViennaRNA true20] Folded {len(thermo_cache)} unique ASOs across {workers} workers in {time.time()-t_fold:.1f}s", flush=True)

    score_cache: dict[tuple[str, str, int, int], dict] = {}

    def _score_candidate(gene: str, aso_seq: str, s0: int, e0: int) -> dict:
        ckey = (gene, aso_seq.upper(), int(s0), int(e0))
        if ckey in score_cache:
            return score_cache[ckey]
        li = gene_loci[gene]
        mid = 0.5 * (s0 + e0)
        t_idx = int(np.argmin([abs(c - mid) for c in li["pas_coords"]]))
        ev = evaluate_aso_on_locus(
            tb=tb, chrom=li["chrom"], strand=li["strand"],
            pas_coords_5to3=li["pas_coords"], target_pas_idx=t_idx,
            aso_seq_5to3=aso_seq, aso_s0=s0, aso_e0=e0,
            fcis_model=fcis, rbp_model=rbp, p2_model=p2, p3_model=p3,
            ap2_model=None, polya_model=None,
            state_a_p2=a_b2, state_gl_p2=gl_b2, state_a_p3=a_b3, state_gl_p3=gl_b3,
            rbp_names=rbp126, thermo=thermo_cache[ckey], device=device, mask_mode=args.mask_mode,
        )
        p3_m = ev["models"]["phase3_causal_apa_v2"]
        m0 = p3_m["M0_raw_seq_mask"]
        m1 = p3_m["M1_duplex_weighted_mask"]
        m2 = p3_m["M2_duplex_plus_hc_refold"]
        m3 = p3_m["M3_full_hc_refold_plus_rbp_evict"]
        p1 = ev["models"]["phase1_fcis_seq_mask"]
        th = ev["thermo"]
        res = {
            "target_pas_idx": t_idx,
            "n_pas_locus": len(li["pas_coords"]),
            "p3_bnaive_wt_target_pau": m3["wt_target_pau"],
            "p3_bnaive_m0_pau_drop": m0["target_pau_drop"],
            "p3_bnaive_m1_pau_drop": m1["target_pau_drop"],
            "p3_bnaive_m2_pau_drop": m2["target_pau_drop"],
            "p3_bnaive_m3_pau_drop": m3["target_pau_drop"],
            "p3_bnaive_m3_logit_drop": m3["target_logit_drop"],
            "p3_bnaive_m3_delta_wui": m3["delta_wui"],
            "p1_fcis_strength_drop": p1["target_strength_drop"],
            "p3_theta_thermo": th["theta_thermo"],
            "p3_delta_s_refold": th["target_delta_s_refold"],
            "p3_dg_open_true20_kcal": th["dg_open_kcal"],
            "p3_dg_eff_true20_kcal": th["dg_eff_kcal"],
            "p3_flank_max_abs_dbpp_true20": th["flank_max_abs_dbpp"],
            "p3_top_evicted_rbps": "; ".join(f"{r}(-{v:.2f})" for r, v in ev["top_evicted_rbps"][:3]),
        }
        score_cache[ckey] = res
        return res

    # 1. Refresh all 54 priority pool candidates
    refreshed_pool = {}
    top_leads_summary = {}
    for g in genes_5:
        pool = pg["audited_priority_pool_top8_per_gene"][g]
        out_g = []
        for cand in pool:
            sc = dict(_score_candidate(g, str(cand["aso_seq_5to3"]), int(cand["target_hg38_start"]), int(cand["target_hg38_end"])))
            roche_t20, sweet_t20 = compute_roche_true20(
                cand["dg_duplex_kcal"],
                sc["p3_dg_open_true20_kcal"],
                cand["dg_aso_self_kcal"],
                cand["dg_moe_kcal"],
                cand["dg_5mc_kcal"],
                cand["dg_ps_penalty_kcal"],
            )
            sc["p3_roche_dg_net_true20_kcal"] = roche_t20
            sc["p3_in_roche_sweet_spot_true20"] = sweet_t20

            pharma_safe = (
                bool(cand.get("nlorem_seq_pass", False))
                and bool(sweet_t20)
                and (not bool(cand.get("has_common_snp", True)))
                and (float(cand.get("premRNA_offtarget_d0", 99)) == 0.0)
            )
            ddg = float(cand.get("ddg_roche_margin_kcal", 0.0) or 0.0)
            potency = (
                max(0.0, sc["p3_bnaive_m3_pau_drop"])
                + 0.20 * max(0.0, sc["p3_bnaive_m3_logit_drop"])
                + 0.50 * max(0.0, sc["p3_bnaive_m3_delta_wui"])
            )
            safety_mult = (1.0 if pharma_safe else 0.25) * (1.0 if ddg >= 1.5 else (0.85 if ddg >= 0.0 else 0.50))
            rec = {
                **cand,
                **sc,
                "causal_v2_p3_pharma_safe": pharma_safe,
                "causal_v2_p3_composite_score": round(potency * safety_mult, 4),
            }
            out_g.append(rec)
        out_g.sort(key=lambda x: -x["causal_v2_p3_composite_score"])
        refreshed_pool[g] = out_g
        best = out_g[0]
        top_leads_summary[g] = {
            "n_candidates": len(out_g),
            "n_pharma_safe_true20": sum(1 for x in out_g if x["causal_v2_p3_pharma_safe"]),
            "top1_aso_seq": best["aso_seq_5to3"],
            "top1_offset": best["offset_from_ppas"],
            "top1_coord": best["target_hg38_coord"],
            "top1_p3_pau_drop": best["p3_bnaive_m3_pau_drop"],
            "top1_p3_logit_drop": best["p3_bnaive_m3_logit_drop"],
            "top1_p3_delta_wui": best["p3_bnaive_m3_delta_wui"],
            "top1_dg_open_legacy_kcal": best["dg_open_kcal"],
            "top1_dg_open_true20_kcal": best["p3_dg_open_true20_kcal"],
            "top1_dg_eff_true20_kcal": best["p3_dg_eff_true20_kcal"],
            "top1_roche_dg_net_legacy_kcal": best["dg_net_kcal"],
            "top1_roche_dg_net_true20_kcal": best["p3_roche_dg_net_true20_kcal"],
            "top1_in_roche_sweet_spot_true20": best["p3_in_roche_sweet_spot_true20"],
            "top1_evicted_rbps": best["p3_top_evicted_rbps"],
            "top1_ddg_margin_kcal": best["ddg_roche_margin_kcal"],
            "top1_premRNA_d0_d1_bulge": f"{best['premRNA_offtarget_d0']}/{best['premRNA_offtarget_d1']}/{best['premRNA_offtarget_bulge_d1_d2']}",
            "top1_has_common_snp": best["has_common_snp"],
            "top1_cyno_mm": best["cyno_macFas5_mm"],
            "top1_mouse_mm": best["mouse_mm39_mm"],
        }
        print(
            f"  [POOL {g:<6s}] safe_t20={top_leads_summary[g]['n_pharma_safe_true20']:2d}/{len(out_g):2d} | "
            f"Top1={best['aso_seq_5to3']} (off={best['offset_from_ppas']:+3d}) | "
            f"P3(M3): ΔPAU={-best['p3_bnaive_m3_pau_drop']:+.3f} Δs={best['p3_bnaive_m3_logit_drop']:+.2f} ΔWUI={best['p3_bnaive_m3_delta_wui']:+.3f} | "
            f"dG_open:{best['dg_open_kcal']:.1f}->{best['p3_dg_open_true20_kcal']:.1f} | "
            f"Roche:{best['dg_net_kcal']:.1f}->{best['p3_roche_dg_net_true20_kcal']:.1f} (sweet={best['p3_in_roche_sweet_spot_true20']}) | "
            f"Evict={best['p3_top_evicted_rbps']}",
            flush=True,
        )

    # 2. Refresh exact 18-row wet-lab micro-walk panel
    p3_cols = []
    for _, r in mw_df.iterrows():
        g = str(r["gene"])
        coord_s = str(r["target_hg38_coord"])
        if g in gene_loci and ":" in coord_s and "-" in coord_s:
            _, s0, e0, _ = parse_hg38_coord(coord_s)
            sc = dict(_score_candidate(g, str(r["aso_seq_5to3"]), s0, e0))
            roche_t20, sweet_t20 = compute_roche_true20(
                float(r["dg_duplex_kcal"]),
                sc["p3_dg_open_true20_kcal"],
                float(r["dg_aso_self_kcal"]),
                float(r["dg_moe_kcal"]),
                float(r["dg_5mc_kcal"]),
                float(r["dg_ps_penalty_kcal"]),
            )
            sc["p3_roche_dg_net_true20_kcal"] = roche_t20
            sc["p3_in_roche_sweet_spot_true20"] = sweet_t20
        else:
            sc = {
                "target_pas_idx": -1, "n_pas_locus": 0,
                "p3_bnaive_wt_target_pau": 0.0,
                "p3_bnaive_m0_pau_drop": 0.0, "p3_bnaive_m1_pau_drop": 0.0,
                "p3_bnaive_m2_pau_drop": 0.0, "p3_bnaive_m3_pau_drop": 0.0,
                "p3_bnaive_m3_logit_drop": 0.0, "p3_bnaive_m3_delta_wui": 0.0,
                "p1_fcis_strength_drop": 0.0, "p3_theta_thermo": 0.0,
                "p3_delta_s_refold": 0.0, "p3_dg_open_true20_kcal": 0.0,
                "p3_dg_eff_true20_kcal": 0.0, "p3_flank_max_abs_dbpp_true20": 0.0,
                "p3_roche_dg_net_true20_kcal": 0.0, "p3_in_roche_sweet_spot_true20": False,
                "p3_top_evicted_rbps": "NONE (Control)",
            }
        p3_cols.append(sc)
    mw_refreshed = pd.concat([mw_df.reset_index(drop=True), pd.DataFrame(p3_cols)], axis=1)
    assert len(mw_refreshed) == 18, f"Expected 18 rows in panel, got {len(mw_refreshed)}"
    # Validate zero NaN in all newly added numeric columns
    for col in [c for c in p3_cols[0] if c != "p3_top_evicted_rbps"]:
        assert not mw_refreshed[col].isna().any(), f"NaN detected in column {col}!"
    mw_refreshed.to_csv(OUT_PANEL_CSV, index=False, encoding="utf-8")

    print("\n=== [REFRESHED 18-ROW WET-LAB MICRO-WALK PANEL (Primary Human B_NAIVE, True20 + MC16)] ===", flush=True)
    for _, r in mw_refreshed.iterrows():
        print(
            f"  {r['order_id']:<20s} | {r['gene']:<10s} off={str(r['offset_from_ppas']):>4s} | "
            f"P3(M3): ΔPAU={-r['p3_bnaive_m3_pau_drop']:+6.3f} Δs={r['p3_bnaive_m3_logit_drop']:+5.2f} ΔWUI={r['p3_bnaive_m3_delta_wui']:+6.3f} | "
            f"dG_open_t20={r['p3_dg_open_true20_kcal']:5.1f} Roche_t20={r['p3_roche_dg_net_true20_kcal']:6.1f} (sweet={r['p3_in_roche_sweet_spot_true20']}) | "
            f"Evict={r['p3_top_evicted_rbps']}",
            flush=True,
        )

    def _sanitize_json(obj):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, (np.floating,)) and (np.isnan(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    payload = _sanitize_json({
        "meta": {
            "model": "CausalAPA-v2 Phase 3 (causal_apa_v2_phase3_best_ema.pt, frozen)",
            "device": str(device),
            "mask_mode": args.mask_mode,
            "hc_add_up_mode": "true_20nt_per_base_CONSTRAINT_CONTEXT_ALL_LOOPS",
            "cell_state": "Primary Human B_NAIVE (NatComm 2023 state_id=2 anchored on GTEx Whole_Blood)",
            "operator": f"do(ASO_j) M0-M3 ({args.mask_mode} + true 20-nt ViennaRNA hc_add_up + 126-RBP eviction)",
            "reused_pharma_caches": "GGGenome pre-mRNA d0/d1/d2 + termination window + bulge, gnomAD SNP, Cyno macFas5 / Mouse mm39 conservation, MASON GC-stratified negative controls",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "top_leads_per_target": top_leads_summary,
        "mason_negative_controls": pg["mason_negative_controls"],
        "notable_disqualifications_preserved": pg["notable_disqualifications_and_negative_findings"],
        "refreshed_18_panel": mw_refreshed.to_dict(orient="records"),
        "refreshed_54_priority_pool": refreshed_pool,
    })
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str), encoding="utf-8")
    print(f"\n=== SAVED PHARMA-GRADE REFRESH -> {OUT_PANEL_CSV} & {OUT_JSON} in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
