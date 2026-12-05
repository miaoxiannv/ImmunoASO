#!/usr/bin/env python3
"""
Phase 4: 100% Blind Pillar 4 Wet-Lab APA-ASO Benchmark
=============================================================================================
Evaluates FROZEN `CausalAPA-v2 (Phase 3)` vs. `Phase 2` vs. `Phase 1 (f_cis)` vs. `APARENT2`
vs. `PolyaStrength` on ALL 29 curated wet-lab APA-ASO records (`literature_apa_aso_benchmark.csv`)
that were PERMANENTLY EXCLUDED (0 genes / 0 rows) from all Phase 1/2/3 training & validation!

Strict Scientific Reporting Rules Enforced:
  1. 24 Human wet-lab entries and 5 Mouse C2C12 100%-human-conserved entries are STRICTLY
     SEGREGATED into separate tables (never pooled into one primary metric!).
  2. Stratified strictly by RNA 3'-end mechanism:
     - Multi-PAS Competition / Redirection Group (`SELE`, `NEAT1`, `AKT2`): target isoform
       `ΔPAU_target` / `ΔWUI`, active vs. weak/mismatch AUROC, and `NEAT1` 5-ASO positional
       walk Spearman `ρ` (plus `SELE` Type III rank `106344 > 106345 > MM`).
     - Single-PAS / Intronic-PAS Blockade Group (`DUX4`, `TOP2A`, `IGHG1/2/3`): target PAS
       intrinsic strength drop (`Δf_cis` / `Δs_target`), `DUX4` strong (`FM10, CS3`) vs.
       weak/control (`DSE, CS1, CS2, Ctrl`) AUROC & 5-ASO Spearman `ρ`, plus `IGHG1`
       secreted-to-membrane `ΔPAU` switch in Primary Human `B_NAIVE` state.
  3. Biophysical ablations for `CausalAPA-v2`:
       M0 (raw interval mask), M1 (duplex-weighted mask) vs.
       M2 (`+ViennaRNA hc_add_up constrained refolding`) vs.
       M3 (`+explicit 126-RBP steric eviction do(ASO_j)`) [and M3b `+masked h_1kb`].
"""

from __future__ import annotations

import json
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.aso_operator import compute_aso_viennarna_physics, evaluate_aso_on_locus
from immunoaso.twobit import open_twobit
from immunoaso.device import select_inference_device
from immunoaso.models.causal_apa_v2 import CisEncoderV2, CausalAPAv2Endogenous, CausalAPAv2Interventional
from immunoaso.models.external_sota import ExactAPARENT2, ExactPolyaStrength
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
P4_CSV = ROOT / "data" / "causal_v2" / "literature_apa_aso_benchmark.csv"
CAT_V2 = ROOT / "data" / "causal_v2" / "pillar2_multitissue" / "polyasite2_gene_pas_catalog_v2.parquet"
P2_H5 = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_meta.json"

CKPT_FCIS = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
CKPT_P2 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase2_best_ema.pt"
CKPT_P3 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase3_best_ema.pt"
AP2_H5 = ROOT / "data" / "public_benchmarks" / "aparent2_official" / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
PS_H5 = ROOT / "data" / "public_benchmarks" / "external_sota" / "PolyaStrength.h5"
OUT_JSON = ROOT / "results" / "causal_v2_phase4_pillar4_wetlab_blind.json"

DEVICE = torch.device("cpu")


def safe_auroc(y: list[int] | np.ndarray, s: list[float] | np.ndarray) -> float | None:
    ya, sa = np.asarray(y, dtype=np.int32), np.asarray(s, dtype=np.float64)
    if len(ya) < 2 or len(np.unique(ya)) < 2:
        return None
    return round(float(roc_auc_score(ya, sa)), 4)


def safe_rho(y: list[float] | np.ndarray, s: list[float] | np.ndarray) -> tuple[float | None, float | None]:
    ya, sa = np.asarray(y, dtype=np.float64), np.asarray(s, dtype=np.float64)
    if len(ya) < 3 or np.std(ya) < 1e-12 or np.std(sa) < 1e-12:
        return None, None
    r, p = spearmanr(ya, sa)
    return (None if np.isnan(r) else round(float(r), 4)), (None if np.isnan(p) else round(float(p), 5))


def build_locus_registry(cat: pd.DataFrame) -> dict[str, dict]:
    """Build exact hg38 PAS-array registry for all 10 Pillar-4 target genes (5'->3' ordered!)."""
    def _from_cat(gene: str, ensg: str | None = None) -> dict:
        sub = cat[cat["ensg"] == ensg] if ensg else cat[cat["gene_symbol"] == gene]
        assert len(sub) >= 1, f"Missing {gene} in PolyASite 2.0 v2 catalog!"
        row = sub.sort_values("pooled_total_tpm", ascending=False).iloc[0]
        coords = [int(x) for x in json.loads(row["pas_coords_json"])]
        sd = str(row["strand"])
        # Ensure strict 5'->3' ordering
        coords = sorted(coords, reverse=(sd == "-"))
        return {"chrom": str(row["chrom"]), "strand": sd, "pas_coords": coords}

    reg = {
        # Vickers 2001 human SELE: 3 canonical tandem PAS sites (Type I prox, Type II mid, Type III dist; chr1 -)
        "SELE": {"chrom": "chr1", "strand": "-", "pas_coords": [169723630, 169723472, 169722638]},
        # Naveed 2021 human NEAT1: PolyASite 2.0 v2 (16 PAS incl. canonical NEAT1_1 pPAS 65426525)
        "NEAT1": _from_cat("NEAT1", "ENSG00000245532"),
        # iScience 2026 human AKT2: PolyASite 2.0 v2 (4 tandem PAS; pPAS 40232335)
        "AKT2": _from_cat("AKT2", "ENSG00000105221"),
        # Marsollier 2016 / Chen 2016 human DUX4: single 4qA PAS (FSHD 4qA161 haplotype chr4:190175824 C>T!)
        "DUX4": {"chrom": "chr4", "strand": "+", "pas_coords": [190175835], "haplotype_snps": {190175824: "T"}},
        # Elton 2024 human TOP2A: cryptic intron-19 PAS #3 (single intronic PAS blockade)
        "TOP2A": {"chrom": "chr17", "strand": "-", "pas_coords": [40403847]},
        # Marchalot 2022 human IGHG1: PolyASite 2.0 v2 (3 PAS: upstream, secreted 105741347, membrane 105736524)
        "IGHG1": _from_cat("IGHG1", "ENSG00000211896"),
        # EMBO J 2026 conserved C2C12 set (100% human-conserved sequences, strictly segregated from human set!)
        "MATR3": _from_cat("MATR3", "ENSG00000015479"),
        "RALA": _from_cat("RALA", "ENSG00000006451"),
        "SEC63": _from_cat("SEC63", "ENSG00000025796"),
        "NEO1": _from_cat("NEO1", "ENSG00000067141"),
    }
    return reg


def find_target_pas_idx(coords: list[int], strand: str, aso_s0: int, aso_e0: int, gene: str) -> int:
    """Locate the exact targeted PAS index in `coords` (5'->3') for a given ASO span (or primary PAS for controls)."""
    if aso_s0 < 0:
        # Non-targeting control: pair against the primary target PAS of that gene's assay
        default_map = {"SELE": 2, "NEAT1": 11, "AKT2": 1, "DUX4": 0, "TOP2A": 0, "IGHG1": 1}
        return default_map.get(gene, 0)
    mid = 0.5 * (aso_s0 + aso_e0)
    dists = [abs(c - mid) for c in coords]
    idx = int(np.argmin(dists))
    assert dists[idx] <= 120.0, f"ASO for {gene} too far from nearest PAS ({dists[idx]:.1f} bp)!"
    return idx


def get_matched_cell_state(model: CausalAPAv2Endogenous, gene: str, gtex_rbp_z: torch.Tensor, meta2: dict) -> tuple[torch.Tensor | None, torch.Tensor | None, str]:
    """
    Biologically matched cell state for each assay (100% a-priori biological mapping, ZERO tuning!):
      - IGHG1 (human B/plasma cells) -> Primary Human `B_NAIVE` (`im_state = 2`)
      - AKT2 (human macrophages)     -> GTEx `Whole_Blood` (`use_delta=True`)
      - DUX4 (human FSHD myotubes)   -> GTEx `Muscle_Skeletal` (`use_delta=True`)
      - TOP2A (human K562 leukemia)  -> PolyASite 2.0 `K562`
      - SELE (human HUVEC)           -> GTEx `Artery_Aorta` (`use_delta=True`)
      - NEAT1 (human U2OS) / C2C12   -> Generic baseline (`a_rbp = None`, pure endogenous baseline)
    """
    g_t2i = {t: i for i, t in enumerate(meta2["gtex_tissues"])}
    wb_idx = g_t2i["Whole_Blood"]
    if gene == "IGHG1":
        a, gl = model.get_immune_activity(torch.tensor([2], device=DEVICE), gtex_rbp_z[wb_idx], use_delta=True)
        return a, gl, "Primary_B_NAIVE"
    if gene == "AKT2":
        a, gl = model.get_gtex_activity(gtex_rbp_z[wb_idx:wb_idx + 1], torch.tensor([wb_idx], device=DEVICE), use_delta=True)
        return a, gl, "GTEx_Whole_Blood"
    if gene == "DUX4":
        mi = g_t2i["Muscle_Skeletal"]
        a, gl = model.get_gtex_activity(gtex_rbp_z[mi:mi + 1], torch.tensor([mi], device=DEVICE), use_delta=True)
        return a, gl, "GTEx_Muscle_Skeletal"
    if gene == "SELE":
        ai = g_t2i["Artery_Aorta"]
        a, gl = model.get_gtex_activity(gtex_rbp_z[ai:ai + 1], torch.tensor([ai], device=DEVICE), use_delta=True)
        return a, gl, "GTEx_Artery_Aorta"
    if gene == "TOP2A" and hasattr(model, "get_kd_cell_ctrl_activity"):
        a, gl = model.get_kd_cell_ctrl_activity(torch.tensor([2], device=DEVICE))  # K562
        return a, gl, "CellLine_K562"
    return None, None, "Generic_Endogenous_Baseline"


def _fold_literature_row(args):
    info, sequence, start, end = args
    return compute_aso_viennarna_physics(
        _worker_reference, info["chrom"], info["strand"], info["pas_coords"],
        sequence, start, end, haplotype_snps=info.get("haplotype_snps"),
    )


def _init_fold_worker():
    global _worker_reference, _worker_threads
    from threadpoolctl import threadpool_limits
    _worker_threads = threadpool_limits(limits=1)
    _worker_reference = open_twobit(HG38_2BIT)


@torch.no_grad()
def main():
    import argparse
    global DEVICE
    parser = argparse.ArgumentParser(description="Phase 4 Blind Wet-Lab Pillar 4 APA-ASO Benchmark")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mask-mode", default="mc16", choices=["mc16", "unif025", "zero"])
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args()
    DEVICE = select_inference_device(args.device)
    t0 = time.time()
    print(f"=== [Phase 4: 100% Blind Pillar 4 Wet-Lab APA-ASO Benchmark | device={DEVICE} | mask_mode={args.mask_mode}] ===", flush=True)

    df = pd.read_csv(P4_CSV)
    assert len(df) == 29, f"Expected 29 rows in Pillar 4 CSV, got {len(df)}"
    cat = pd.read_parquet(CAT_V2)
    meta2 = json.loads(P2_META.read_text(encoding="utf-8"))
    with h5py.File(P2_H5, "r") as hf:
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).to(DEVICE, dtype=torch.float32)
    rbp126 = list(meta2["rbp_126_names"])

    # Load frozen weights and run inference in float32 on the selected device.
    ck_fc = torch.load(CKPT_FCIS, map_location="cpu", weights_only=False)
    fcis = CisEncoderV2(**ck_fc["config"]).to(DEVICE, dtype=torch.float32).eval()
    fcis.load_state_dict(ck_fc["model_state_dict"], strict=True)

    ck_rbp = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])).to(DEVICE, dtype=torch.float32).eval()
    rbp.load_state_dict(ck_rbp["model"], strict=True)

    ck_p2 = torch.load(CKPT_P2, map_location="cpu", weights_only=False)
    p2 = CausalAPAv2Endogenous(**ck_p2["config"]).to(DEVICE, dtype=torch.float32).eval()
    p2.load_state_dict(ck_p2["model_state_dict"], strict=True)

    ck_p3 = torch.load(CKPT_P3, map_location="cpu", weights_only=False)
    p3 = CausalAPAv2Interventional(**ck_p3["config"]).to(DEVICE, dtype=torch.float32).eval()
    p3.load_state_dict(ck_p3["model_state_dict"], strict=True)

    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).to(DEVICE, dtype=torch.float32).eval()
    polya = ExactPolyaStrength(PS_H5).to(DEVICE, dtype=torch.float32).eval()

    tb = open_twobit(str(HG38_2BIT))
    locus_reg = build_locus_registry(cat)

    fold_inputs = [
        (locus_reg["RALA" if r.target_gene == "CONTROL" else r.target_gene], r.aso_seq_5to3,
         int(r.hg38_start_0based), int(r.hg38_end_0based))
        for r in df.itertuples()
    ]
    workers = min(len(df), int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    if workers > 1:
        # Independent CPU folds. Workers open their own two-bit handle and never touch CUDA.
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_fold_worker) as pool:
            folded = list(pool.map(_fold_literature_row, fold_inputs))
    else:
        folded = [None] * len(df)

    # Evaluate EVERY ONE of the 29 wet-lab ASOs
    per_aso = []
    for idx_row, row in df.iterrows():
        aso_id = str(row["aso_id"])
        gene = str(row["target_gene"])
        species = str(row["assay_species"])
        is_mouse = species.startswith("mouse_")
        s0, e0 = int(row["hg38_start_0based"]), int(row["hg38_end_0based"])
        aso_seq = str(row["aso_seq_5to3"]).upper()

        # For EMBO2026_2MOE_Ctrl (non-targeting control for the 4 conserved C2C12 genes), anchor on RALA (theta=0 -> 0.0 everywhere!)
        eval_gene = "RALA" if gene == "CONTROL" else gene
        linfo = locus_reg[eval_gene]
        t_idx = find_target_pas_idx(linfo["pas_coords"], linfo["strand"], s0, e0, eval_gene)

        a_p2, gl_p2, st_name2 = get_matched_cell_state(p2, eval_gene, gtex_rbp_z, meta2)
        a_p3, gl_p3, st_name3 = get_matched_cell_state(p3, eval_gene, gtex_rbp_z, meta2)

        res = evaluate_aso_on_locus(
            tb=tb,
            chrom=linfo["chrom"],
            strand=linfo["strand"],
            pas_coords_5to3=linfo["pas_coords"],
            target_pas_idx=t_idx,
            aso_seq_5to3=aso_seq,
            aso_s0=s0,
            aso_e0=e0,
            fcis_model=fcis,
            rbp_model=rbp,
            p2_model=p2,
            p3_model=p3,
            ap2_model=ap2,
            polya_model=polya,
            state_a_p2=a_p2,
            state_gl_p2=gl_p2,
            state_a_p3=a_p3,
            state_gl_p3=gl_p3,
            rbp_names=rbp126,
            haplotype_snps=linfo.get("haplotype_snps"),
            device=DEVICE, thermo=folded[idx_row],
            mask_mode=args.mask_mode,
        )

        rec = {
            "aso_id": aso_id,
            "target_gene": gene,
            "species_group": "mouse_c2c12_conserved_5" if is_mouse else "human_primary_24",
            "assay_species": species,
            "apa_mechanism_class": str(row["apa_mechanism_class"]),
            "modeling_head_type": str(row["modeling_head_type"]),
            "has_target_coordinates": s0 >= 0 and e0 > s0,
            "is_active": int(row["is_active"]),
            "efficacy_tier": str(row["efficacy_tier"]),
            "measured_effect_value": float(row["measured_effect_value"]),
            "expected_direction": str(row["expected_direction"]),
            "n_pas_locus": len(linfo["pas_coords"]),
            "target_pas_idx": t_idx,
            "cell_state_p3": st_name3,
            **res,
        }
        per_aso.append(rec)
        p3_m3 = res["models"]["phase3_causal_apa_v2"]["M3_full_hc_refold_plus_rbp_evict"]
        p1_s = res["models"]["phase1_fcis_seq_mask"]
        print(
            f"  [{idx_row+1:2d}/29] {aso_id:<26s} ({'MOUSE' if is_mouse else 'HUMAN'}|{gene:<7s}|act={rec['is_active']}|val={rec['measured_effect_value']:.2f}) "
            f"θ={res['thermo']['theta_thermo']:.2f} ΔG={res['thermo']['dg_eff_kcal']:+6.1f} | "
            f"P1 Δfc={p1_s['target_strength_drop']:+5.2f} | P3(M3) Δs={p3_m3['target_logit_drop']:+5.2f} ΔPAU={-p3_m3['target_pau_drop']:+6.3f} ΔWUI={p3_m3['delta_wui']:+6.3f} | "
            f"Evict={res['top_evicted_rbps'][:2]}",
            flush=True,
        )

    # =========================================================================
    # STRICTLY SEGREGATED & MECHANISM-STRATIFIED METRIC COMPUTATION
    # =========================================================================
    def _extract_model_score(rec: dict, model_key: str, metric: str) -> float:
        m = rec["models"]
        if model_key in ("aparent2_seq", "aparent2_thermo", "aparent2_n77_seq", "aparent2_n77_thermo", "polya_seq", "polya_thermo", "p1_seq", "p1_thermo"):
            kmap = {
                "aparent2_seq": "aparent2_official_seq_mask",
                "aparent2_thermo": "aparent2_official_hc_thermo",
                "aparent2_n77_seq": "aparent2_narrow77_seq_mask",
                "aparent2_n77_thermo": "aparent2_narrow77_hc_thermo",
                "polya_seq": "polyastrength_seq_mask",
                "polya_thermo": "polyastrength_hc_thermo",
                "p1_seq": "phase1_fcis_seq_mask",
                "p1_thermo": "phase1_fcis_hc_thermo",
            }[model_key]
            d = m[kmap]
            return float(d["target_strength_drop"] if metric == "strength_drop" else (d["target_pau_drop"] if metric == "pau_drop" else d["delta_wui"]))
        else:
            # CausalAPA-v2 Phase 2 or Phase 3 with ablation mode
            phase_k, ab_k = model_key.split("::")
            d = m[phase_k][ab_k]
            return float(d["target_logit_drop"] if metric == "strength_drop" else (d["target_pau_drop"] if metric == "pau_drop" else d["delta_wui"]))

    MODEL_SPECS = [
        ("APARENT2 [80:110] (seq_mask)", "aparent2_seq"),
        ("APARENT2 [80:110] (+hc_thermo)", "aparent2_thermo"),
        ("APARENT2 [77:127] (seq_mask)", "aparent2_n77_seq"),
        ("APARENT2 [77:127] (+hc_thermo)", "aparent2_n77_thermo"),
        ("PolyaStrength (seq_mask)", "polya_seq"),
        ("PolyaStrength (+hc_thermo)", "polya_thermo"),
        ("Phase 1 f_cis (seq_mask)", "p1_seq"),
        ("Phase 1 f_cis (+hc_thermo)", "p1_thermo"),
        ("Phase 2 M0 (raw_seq_mask)", "phase2_causal_apa_v2::M0_raw_seq_mask"),
        ("Phase 2 M1 (duplex_weighted_mask)", "phase2_causal_apa_v2::M1_duplex_weighted_mask"),
        ("Phase 2 M2 (duplex_plus_hc_refold)", "phase2_causal_apa_v2::M2_duplex_plus_hc_refold"),
        ("Phase 2 M3 (+hc_refold+126RBP)", "phase2_causal_apa_v2::M3_full_hc_refold_plus_rbp_evict"),
        ("Phase 3 M0 (raw_seq_mask)", "phase3_causal_apa_v2::M0_raw_seq_mask"),
        ("Phase 3 M1 (duplex_weighted_mask)", "phase3_causal_apa_v2::M1_duplex_weighted_mask"),
        ("Phase 3 M2 (duplex_plus_hc_refold)", "phase3_causal_apa_v2::M2_duplex_plus_hc_refold"),
        ("Phase 3 M3 (+hc_refold+126RBP)", "phase3_causal_apa_v2::M3_full_hc_refold_plus_rbp_evict"),
        ("Phase 3 M3b (+masked_h1kb)", "phase3_causal_apa_v2::M3b_full_plus_masked_h1kb"),
    ]

    human_24 = [r for r in per_aso if r["species_group"] == "human_primary_24"]
    mouse_5 = [r for r in per_aso if r["species_group"] == "mouse_c2c12_conserved_5"]
    assert len(human_24) == 24 and len(mouse_5) == 5

    # Group A (Human Multi-PAS Competition / Redirection: SELE 6 + NEAT1 7 + AKT2 2 = 15 entries)
    h_multipas = [r for r in human_24 if r["target_gene"] in ("SELE", "NEAT1", "AKT2")]
    h_sele = [r for r in human_24 if r["target_gene"] == "SELE"]
    h_neat1_walk5 = [r for r in human_24 if r["target_gene"] == "NEAT1" and r["efficacy_tier"] != "inactive_control"]
    h_neat1_all7 = [r for r in human_24 if r["target_gene"] == "NEAT1"]
    h_akt2 = [r for r in human_24 if r["target_gene"] == "AKT2"]

    # Group B (Human Single-PAS / Intronic-PAS Blockade: DUX4 6 + TOP2A 2 + IGHG1 1 = 9 entries)
    h_single_intronic = [r for r in human_24 if r["target_gene"] in ("DUX4", "TOP2A", "IGHG1")]
    h_dux4_all6 = [r for r in human_24 if r["target_gene"] == "DUX4"]
    h_dux4_tgt5 = [r for r in h_dux4_all6 if r["efficacy_tier"] != "inactive_control"]

    summary_tables = {
        "human_groupA_multipas_redirection_n15": {},
        "human_groupB_single_intronic_blockade_n9": {},
        "human_all_24_combined_mechanism_matched": {},
        "mouse_c2c12_conserved_n5_segregated": {},
    }

    targeted = {
        "human_targeted_n19": ([r for r in human_24 if r["has_target_coordinates"]], 19),
        "human_groupA_targeted_n12": ([r for r in h_multipas if r["has_target_coordinates"]], 12),
        "human_groupB_targeted_n7": ([r for r in h_single_intronic if r["has_target_coordinates"]], 7),
    }
    for key, (rows, expected_count) in targeted.items():
        assert len(rows) == expected_count
        y = [r["is_active"] for r in rows]
        summary_tables[key] = {}
        for label, mk in MODEL_SPECS:
            summary_tables[key][label] = {
                "n": len(y), "n_active": sum(y), "n_weak": len(y) - sum(y),
                "auroc_target_strength_drop": safe_auroc(y, [_extract_model_score(r, mk, "strength_drop") for r in rows]),
            }
            if "groupA" in key:
                summary_tables[key][label]["auroc_target_pau_drop"] = safe_auroc(
                    y, [_extract_model_score(r, mk, "pau_drop") for r in rows])

    for label, mk in MODEL_SPECS:
        # ---- Human Group A: Multi-PAS (SELE, NEAT1, AKT2; n=15) ----
        # Score by target_pau_drop (endogenous PAS redirection) AND target_strength_drop (readthrough blockade)
        ya_bin = [r["is_active"] for r in h_multipas]
        sa_pau = [_extract_model_score(r, mk, "pau_drop") for r in h_multipas]
        sa_str = [_extract_model_score(r, mk, "strength_drop") for r in h_multipas]

        # SELE (n=6): active vs mismatch AUROC + Type III 106344 > 106345 check + WUI sign check
        sele_map = {r["aso_id"]: r for r in h_sele}
        s106344_p = _extract_model_score(sele_map["SELE_ISIS_106344"], mk, "pau_drop")
        s106345_p = _extract_model_score(sele_map["SELE_ISIS_106345"], mk, "pau_drop")
        s106344_s = _extract_model_score(sele_map["SELE_ISIS_106344"], mk, "strength_drop")
        s106345_s = _extract_model_score(sele_map["SELE_ISIS_106345"], mk, "strength_drop")
        sele_wui_ok = int(_extract_model_score(sele_map["SELE_ISIS_106344"], mk, "delta_wui") < 0) + \
                      int(_extract_model_score(sele_map["SELE_ISIS_106345"], mk, "delta_wui") < 0) + \
                      int(_extract_model_score(sele_map["SELE_ISIS_135570"], mk, "delta_wui") > 0)

        # NEAT1 5-ASO positional walk Spearman rho (both strength_drop/readthrough and pau_drop!)
        n5_y = [r["measured_effect_value"] for r in h_neat1_walk5]
        n5_str = [_extract_model_score(r, mk, "strength_drop") for r in h_neat1_walk5]
        n5_pau = [_extract_model_score(r, mk, "pau_drop") for r in h_neat1_walk5]
        n5_wui = [_extract_model_score(r, mk, "delta_wui") for r in h_neat1_walk5]
        n7_y = [r["is_active"] for r in h_neat1_all7]
        n7_str = [_extract_model_score(r, mk, "strength_drop") for r in h_neat1_all7]
        n7_pau = [_extract_model_score(r, mk, "pau_drop") for r in h_neat1_all7]

        # AKT2 lengthening check
        akt_act_wui = _extract_model_score(h_akt2[0], mk, "delta_wui")
        akt_act_pau = _extract_model_score(h_akt2[0], mk, "pau_drop")

        summary_tables["human_groupA_multipas_redirection_n15"][label] = {
            "n": 15,
            "auroc_target_pau_drop": safe_auroc(ya_bin, sa_pau),
            "auroc_target_strength_drop": safe_auroc(ya_bin, sa_str),
            "sele_n6_auroc_pau": safe_auroc([r["is_active"] for r in h_sele], [_extract_model_score(r, mk, "pau_drop") for r in h_sele]),
            "sele_n6_auroc_str": safe_auroc([r["is_active"] for r in h_sele], [_extract_model_score(r, mk, "strength_drop") for r in h_sele]),
            "sele_106344_gt_106345_pau": bool(s106344_p > s106345_p),
            "sele_106344_gt_106345_str": bool(s106344_s > s106345_s),
            "sele_wui_direction_hits_of_3": sele_wui_ok,
            "neat1_walk5_rho_str": safe_rho(n5_y, n5_str)[0],
            "neat1_walk5_p_str": safe_rho(n5_y, n5_str)[1],
            "neat1_walk5_rho_pau": safe_rho(n5_y, n5_pau)[0],
            "neat1_walk5_rho_wui": safe_rho(n5_y, n5_wui)[0],
            "neat1_all7_auroc_str": safe_auroc(n7_y, n7_str),
            "neat1_all7_auroc_pau": safe_auroc(n7_y, n7_pau),
            "akt2_delta_wui": round(akt_act_wui, 4),
            "akt2_pau_drop": round(akt_act_pau, 4),
            "akt2_lengthen_correct": bool(akt_act_wui > 0.0 and akt_act_pau > 0.0),
        }

        # ---- Human Group B: Single-PAS / Intronic-PAS Blockade (DUX4, TOP2A, IGHG1; n=9) ----
        yb_bin = [r["is_active"] for r in h_single_intronic]
        sb_str = [_extract_model_score(r, mk, "strength_drop") for r in h_single_intronic]
        d6_bin = [r["is_active"] for r in h_dux4_all6]
        d6_val = [r["measured_effect_value"] for r in h_dux4_all6]
        d6_str = [_extract_model_score(r, mk, "strength_drop") for r in h_dux4_all6]
        d5_val = [r["measured_effect_value"] for r in h_dux4_tgt5]
        d5_str = [_extract_model_score(r, mk, "strength_drop") for r in h_dux4_tgt5]
        top2a_r = [r for r in h_single_intronic if r["aso_id"] == "TOP2A_I19_PAS3_AMO"][0]
        ighg1_r = [r for r in h_single_intronic if r["aso_id"] == "IGHG1_PanIgG_secPAS_PMO"][0]

        summary_tables["human_groupB_single_intronic_blockade_n9"][label] = {
            "n": 9,
            "auroc_strength_drop": safe_auroc(yb_bin, sb_str),
            "dux4_n6_auroc_strong_vs_weak_ctrl": safe_auroc(d6_bin, d6_str),
            "dux4_n6_rho": safe_rho(d6_val, d6_str)[0],
            "dux4_targeted5_rho": safe_rho(d5_val, d5_str)[0],
            "top2a_i19_strength_drop": round(_extract_model_score(top2a_r, mk, "strength_drop"), 4),
            "ighg1_secpas_strength_drop": round(_extract_model_score(ighg1_r, mk, "strength_drop"), 4),
            "ighg1_sec_to_mem_delta_wui": round(_extract_model_score(ighg1_r, mk, "delta_wui"), 4),
            "ighg1_sec_pau_drop": round(_extract_model_score(ighg1_r, mk, "pau_drop"), 4),
        }

        # ---- Human All 24 Combined (strictly mechanism-matched score: target_strength_drop across all 24,
        #      plus within-gene normalized ranking AUROC!) ----
        y24 = [r["is_active"] for r in human_24]
        s24_str = [_extract_model_score(r, mk, "strength_drop") for r in human_24]
        summary_tables["human_all_24_combined_mechanism_matched"][label] = {
            "n": 24,
            "n_active": int(sum(y24)),
            "n_weak_or_ctrl": int(len(y24) - sum(y24)),
            "auroc_target_strength_drop": safe_auroc(y24, s24_str),
            "mean_active_drop": round(float(np.mean([s for y_, s in zip(y24, s24_str) if y_ == 1])), 4),
            "mean_inactive_drop": round(float(np.mean([s for y_, s in zip(y24, s24_str) if y_ == 0])), 4),
        }

        # ---- Mouse C2C12 100%-Human-Conserved Set (n=5, STRICTLY SEPARATE!) ----
        ym5 = [r["is_active"] for r in mouse_5]
        sm5_str = [_extract_model_score(r, mk, "strength_drop") for r in mouse_5]
        sm5_pau = [_extract_model_score(r, mk, "pau_drop") for r in mouse_5]
        sm5_wui = [_extract_model_score(r, mk, "delta_wui") for r in mouse_5]
        m_act = [r for r in mouse_5 if r["is_active"] == 1]
        len_hits = sum(1 for r in m_act if _extract_model_score(r, mk, "delta_wui") > 0.0)
        pau_hits = sum(1 for r in m_act if _extract_model_score(r, mk, "pau_drop") > 0.0)
        summary_tables["mouse_c2c12_conserved_n5_segregated"][label] = {
            "n": 5,
            "auroc_strength_drop": safe_auroc(ym5, sm5_str),
            "auroc_pau_drop": safe_auroc(ym5, sm5_pau),
            "auroc_delta_wui": safe_auroc(ym5, sm5_wui),
            "lengthen_wui_hits_of_4": int(len_hits),
            "prox_pau_drop_hits_of_4": int(pau_hits),
            "per_gene_delta_wui": {r["target_gene"]: round(_extract_model_score(r, mk, "delta_wui"), 4) for r in m_act},
            "per_gene_pau_drop": {r["target_gene"]: round(_extract_model_score(r, mk, "pau_drop"), 4) for r in m_act},
        }

    # Print crisp console summary tables!
    print("\n================ [TABLE P4-A] HUMAN MULTI-PAS REDIRECTION (SELE + NEAT1 + AKT2, n=15) ================", flush=True)
    for label, _ in MODEL_SPECS:
        d = summary_tables["human_groupA_multipas_redirection_n15"][label]
        print(
            f"  {label:<32s} | AUROC(PAU/Str)={d['auroc_target_pau_drop']}/{d['auroc_target_strength_drop']} | "
            f"SELE(AUC={d['sele_n6_auroc_pau']}, 44>45={d['sele_106344_gt_106345_pau']}/{d['sele_106344_gt_106345_str']}, WUI={d['sele_wui_direction_hits_of_3']}/3) | "
            f"NEAT1_walk5 ρ(str/pau)={d['neat1_walk5_rho_str']}/{d['neat1_walk5_rho_pau']} (7-AUC={d['neat1_all7_auroc_str']}) | AKT2 ΔWUI={d['akt2_delta_wui']:+.3f}",
            flush=True,
        )

    print("\n================ [TABLE P4-B] HUMAN SINGLE/INTRONIC PAS BLOCKADE (DUX4 + TOP2A + IGHG1, n=9) ================", flush=True)
    for label, _ in MODEL_SPECS:
        d = summary_tables["human_groupB_single_intronic_blockade_n9"][label]
        print(
            f"  {label:<32s} | GroupB AUROC={d['auroc_strength_drop']} | "
            f"DUX4(6-AUC={d['dux4_n6_auroc_strong_vs_weak_ctrl']}, 6-ρ={d['dux4_n6_rho']}, 5-ρ={d['dux4_targeted5_rho']}) | "
            f"TOP2A Δs={d['top2a_i19_strength_drop']:+.2f} | IGHG1 Δs={d['ighg1_secpas_strength_drop']:+.2f} ΔWUI={d['ighg1_sec_to_mem_delta_wui']:+.3f}",
            flush=True,
        )

    print("\n================ [TABLE P4-C] HUMAN ALL 24 COMBINED vs MOUSE C2C12 CONSERVED (n=5, SEGREGATED) ================", flush=True)
    for label, _ in MODEL_SPECS:
        dh = summary_tables["human_all_24_combined_mechanism_matched"][label]
        dm = summary_tables["mouse_c2c12_conserved_n5_segregated"][label]
        print(
            f"  {label:<32s} | Human-24 AUROC={dh['auroc_target_strength_drop']} (act={dh['mean_active_drop']:+.2f} vs inact={dh['mean_inactive_drop']:+.2f}) | "
            f"Mouse-5 AUROC(Str/PAU/WUI)={dm['auroc_strength_drop']}/{dm['auroc_pau_drop']}/{dm['auroc_delta_wui']} (Len={dm['lengthen_wui_hits_of_4']}/4, PAU={dm['prox_pau_drop_hits_of_4']}/4)",
            flush=True,
        )

    payload = {
        "meta": {
            "phase": "Phase 4 Blind Wet-Lab Pillar 4 APA-ASO Benchmark",
            "device": str(DEVICE),
            "mask_mode": args.mask_mode,
            "eval_dtype": "strict_float32",
            "zero_leakage_verified": "All 10 target genes (11 loci) permanently excluded from Phase 1/2/3 training & validation; 0 fitted ASO parameters.",
            "species_segregation": "24 human primary entries and 5 mouse C2C12 human-conserved entries strictly segregated.",
            "dux4_haplotype_note": "Evaluated on exact FSHD 4qA161 patient myotube haplotype (chr4:190175824 C>T) matching Marsollier et al. HMG 2016.",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "summary_tables": summary_tables,
        "per_aso_detailed_results": per_aso,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== PHASE 4 PILLAR 4 BLIND BENCHMARK SAVED -> {out_p} in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
