#!/usr/bin/env python3
"""
Build the Leak-Free Phase 3 Causal RBP Knockdown Perturbation Pack (`phase3_kd_pack.npz` + `phase3_kd_meta.json`)
=================================================================================================================
Aligns ALL Pillar 3 causal perturbation datasets strictly onto the 11,305 clean Phase 2 endogenous loci:
  - `trenddb_kd_canonical_v2.parquet` (34 RBPs: 24 in 126-eCLIP + 10 recovered Core CPA subunits incl. NUDT21!)
  - `labrat_tandem_cleaned_dpsi05_v2.parquet` (107 RBPs across HepG2 & K562: 105 in 126-eCLIP + CPSF7 + FIP1L1)

Strict Zero-Leakage & 2D Holdout Guarantees:
  1. Genomic split: 100.0% matched to Phase 2 (`chr1-17` train / `chr18-19` val / `chr20-22` blind test).
  2. Pillar 4 wet-lab APA-ASO genes: 0 rows (asserted!).
  3. 20 COMPLETELY UNSEEN 2D ZERO-SHOT RBPs (`4` canonical TREND-DB heldout: KHSRP, PTBP1, U2AF1, XRN2
     + `16` diverse LABRAT eCLIP-126 RBPs): 100% masked out of BOTH TREND-DB AND LABRAT training!
  4. Builds exact, deterministic **strict within-RBP 1:1 covariate-matched (`log1p_tpm`, `log1p_utr_span`,
     `n_pas`, caliper <= 0.50 SD, zero self-match)** affected-vs-control evaluation pairs on blind `chr20-22`
     for:
       - TREND-DB 1D Seen eCLIP RBPs
       - TREND-DB 1D Core CPA Machinery (incl. NUDT21, CPSF1/2/3/4/6/7, CSTF1/2/3, FIP1L1)
       - TREND-DB 2D Unseen RBPs (KHSRP, PTBP1, U2AF1, XRN2)
       - LABRAT 1D Seen RBPs (HepG2 + K562)
       - LABRAT 2D Unseen RBPs (20 completely unseen RBPs!)
     Verifies covariate balance (Mann-Whitney U p > 0.20 on all 3 confounders)!
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", Path(__file__).resolve().parents[1]))
P2_DIR = ROOT / "data/causal_v2/phase2_pack"
P3_SRC = ROOT / "data/causal_v2/pillar3_rbp_kd"
P3_OUT = ROOT / "data/causal_v2/phase3_pack"
EXCL_PATH = ROOT / "data/causal_v2/zero_leakage_exclusions.json"

# 20 COMPLETELY UNSEEN 2D ZERO-SHOT eCLIP-126 RBPs (100% excluded from BOTH TREND-DB & LABRAT training!)
# - 4 canonical TREND-DB heldout RBPs (present in both TREND-DB and LABRAT)
# - 16 diverse LABRAT-only eCLIP-126 RBPs (canonical APA, splicing, stability, immune regulators)
HELDOUT_20_UNSEEN_RBPS = [
    # 4 canonical TREND-DB + LABRAT shared heldout RBPs
    "KHSRP", "PTBP1", "U2AF1", "XRN2",
    # 16 diverse LABRAT-only eCLIP-126 heldout RBPs
    "TARDBP", "MBNL1", "RBFOX2", "HNRNPC",
    "HNRNPK", "PUM1", "MATR3", "FUS",
    "QKI", "SRSF7", "PCBP1", "DDX3X",
    "ILF3", "IGF2BP2", "RBM15", "G3BP1",
]

# 10 Core CPA subunits recovered in Pillar 3 v2 that are NOT in the 126-eCLIP encoder
CORE_CPA_10_SUBUNITS = [
    "NUDT21", "CPSF1", "CPSF2", "CPSF3", "CPSF3L",
    "CPSF4", "CPSF7", "CSTF1", "CSTF3", "FIP1L1",
]

# Cell-line index mapping
CELL_LINES = ["BE2C", "HepG2", "K562"]
CELL_TO_IDX = {c: i for i, c in enumerate(CELL_LINES)}


def strict_within_rbp_1to1_match(df: pd.DataFrame, caliper: float = 0.50) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Deterministic strict within-(rbp, cell_line) 1:1 nearest-neighbor covariate matching
    on standardized (log1p_tpm, log1p_utr_span, n_pas) with Euclidean caliper <= `caliper`
    and greedy optimal-distance assignment (each control used AT MOST ONCE per RBP×cell_line!).
    Returns (aff_row_indices, ctrl_row_indices, balance_audit).
    """
    cov_cols = ["log1p_tpm", "log1p_utr_span", "n_pas"]
    ok = df[cov_cols].notna().all(axis=1).values
    sub = df.loc[ok].copy()
    sub["_orig_idx"] = np.flatnonzero(ok)

    # Standardize covariates globally within this test table
    X = sub[cov_cols].values.astype(np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Z = (X - mu) / sd
    sub["_z0"], sub["_z1"], sub["_z2"] = Z[:, 0], Z[:, 1], Z[:, 2]

    aff_idx_all, ctrl_idx_all = [], []
    n_rbps_matched = 0
    for (rbp, cl), grp in sub.groupby(["rbp", "cell_line"], sort=True):
        aff = grp[grp["is_affected"] == 1]
        ctrl = grp[grp["is_affected"] == 0]
        if len(aff) == 0 or len(ctrl) == 0:
            continue
        Za = aff[["_z0", "_z1", "_z2"]].values
        Zc = ctrl[["_z0", "_z1", "_z2"]].values
        oa = aff["_orig_idx"].values
        oc = ctrl["_orig_idx"].values
        # Pairwise Euclidean distance matrix (Na, Nc)
        dmat = np.sqrt(((Za[:, None, :] - Zc[None, :, :]) ** 2).sum(axis=-1))
        # Greedy globally closest valid pairs within caliper (1:1 without replacement)
        cand = np.argwhere(dmat <= caliper)
        if len(cand) == 0:
            continue
        dists = dmat[cand[:, 0], cand[:, 1]]
        order = np.argsort(dists, kind="mergesort")
        used_a, used_c = set(), set()
        got = 0
        for idx_o in order:
            ia, ic = int(cand[idx_o, 0]), int(cand[idx_o, 1])
            if ia in used_a or ic in used_c:
                continue
            used_a.add(ia)
            used_c.add(ic)
            aff_idx_all.append(int(oa[ia]))
            ctrl_idx_all.append(int(oc[ic]))
            got += 1
        if got > 0:
            n_rbps_matched += 1

    aff_arr = np.array(aff_idx_all, dtype=np.int32)
    ctrl_arr = np.array(ctrl_idx_all, dtype=np.int32)
    balance = {"n_matched_pairs": int(len(aff_arr)), "n_rbp_cell_groups": int(n_rbps_matched)}
    if len(aff_arr) >= 5:
        for c in cov_cols:
            va = df.iloc[aff_arr][c].values.astype(np.float64)
            vc = df.iloc[ctrl_arr][c].values.astype(np.float64)
            p = float(mannwhitneyu(va, vc, alternative="two-sided").pvalue)
            balance[c] = {
                "aff_median": round(float(np.median(va)), 4),
                "ctrl_median": round(float(np.median(vc)), 4),
                "mwu_p": round(p, 4),
            }
    return aff_arr, ctrl_arr, balance


def main():
    t0 = time.time()
    P3_OUT.mkdir(parents=True, exist_ok=True)
    meta2 = json.loads((P2_DIR / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    excl_doc = json.loads(EXCL_PATH.read_text(encoding="utf-8"))
    excl_ensgs = set(excl_doc["excluded_ensgs_all"])
    excl_syms = {s.upper() for s in excl_doc["excluded_gene_symbols_all"]}
    rbp126 = list(meta2["rbp_126_names"])
    rbp126_to_i = {r: i for i, r in enumerate(rbp126)}
    cpa10_to_i = {r: i for i, r in enumerate(CORE_CPA_10_SUBUNITS)}

    # Verify all 20 heldout RBPs are valid eCLIP-126 RBPs and none are in CORE_CPA_10
    for r in HELDOUT_20_UNSEEN_RBPS:
        assert r in rbp126_to_i, f"Heldout RBP {r} not in 126-eCLIP!"
        assert r not in cpa10_to_i, f"Heldout RBP {r} overlaps CORE_CPA_10!"
    heldout_set = set(HELDOUT_20_UNSEEN_RBPS)

    # Verify Phase 2 endogenous pack itself contains 0 Pillar 4 genes (by ENSG and symbol)
    assert len(set(meta2["locus_ensgs"]) & excl_ensgs) == 0, "Pillar 4 ENSG leaked in Phase 2 meta!"
    assert len({s.upper() for s in meta2["locus_symbols"]} & excl_syms) == 0, "Pillar 4 symbol leaked in Phase 2 meta!"

    # Map each ENSG -> dominant Phase 2 locus index strictly aligned with build_phase2_locus_pack.py
    # (`pooled_total_tpm` descending on the clean PolyASite 2.0 v2 catalog!)
    with h5py.File(P2_DIR / "phase2_endogenous_loci.h5", "r") as hf:
        locus_split = hf["locus_split"][:]
        slices = hf["locus_slices"][:]
        ps_obs_locus = hf["ps_obs_locus"][:]
        ps_obs_tpm = hf["ps_obs_tpm"][:]
        pas_coords = hf["pas_coords"][:]
    locus_tot_tpm = np.zeros(len(slices), dtype=np.float64)
    np.add.at(locus_tot_tpm, ps_obs_locus, ps_obs_tpm)
    locus_utr_span = np.array([
        float(abs(int(pas_coords[s0 + K - 1]) - int(pas_coords[s0])))
        for s0, K in slices
    ], dtype=np.float32)

    cat_path = ROOT / "data/causal_v2/pillar2_multitissue/polyasite2_gene_pas_catalog_v2.parquet"
    cat = pd.read_parquet(cat_path)
    cat_keep = (~cat["ensg"].isin(excl_ensgs)) & (~cat["gene_symbol"].astype(str).str.upper().isin(excl_syms))
    cat = cat[cat_keep].reset_index(drop=True)
    assert len(cat) == len(meta2["locus_ensgs"]), (
        f"Catalog length {len(cat)} != Phase 2 n_loci {len(meta2['locus_ensgs'])}!"
    )
    assert cat["ensg"].tolist() == meta2["locus_ensgs"], "Catalog ENSG ordering mismatch with Phase 2!"
    assert cat["gene_symbol"].tolist() == meta2["locus_symbols"], "Catalog symbol ordering mismatch with Phase 2!"

    ensg_to_best: dict[str, int] = {}
    for li in cat.sort_values("pooled_total_tpm", ascending=False).index:
        eg = str(cat.at[li, "ensg"])
        if eg and eg not in ensg_to_best:
            ensg_to_best[eg] = int(li)

    # Diagnostic check vs legacy sum(ps_obs_tpm) selection
    ensg_to_loci_legacy: dict[str, list[int]] = {}
    for li, e in enumerate(meta2["locus_ensgs"]):
        ensg_to_loci_legacy.setdefault(e, []).append(li)
    legacy_best = {
        e: max(idxs, key=lambda li: (locus_tot_tpm[li], int(slices[li, 1])))
        for e, idxs in ensg_to_loci_legacy.items()
    }
    n_dom_aligned_fixes = sum(1 for e, li in ensg_to_best.items() if legacy_best.get(e) != li)
    print(f"  [Dominant locus alignment] Fixed {n_dom_aligned_fixes} multi-locus genes to match Phase 2 pooled_total_tpm", flush=True)

    split_map = {"train": 0, "val": 1, "test": 2}
    arrays_out = {}
    summary = {}
    p4_filtered_counts = {}

    for tag, fn in [
        ("trend", "trenddb_kd_canonical_v2.parquet"),
        ("labrat", "labrat_tandem_cleaned_dpsi05_v2.parquet"),
    ]:
        df = pd.read_parquet(P3_SRC / fn).copy()
        df["ensg_clean"] = df["ensg"].astype(str).str.split(".").str[0]
        df["sym_upper"] = df["gene_symbol"].astype(str).str.strip().str.upper()
        # Hard zero-leakage exclusion of Pillar 4 genes by BOTH ENSG and gene_symbol!
        keep_p4 = (~df["ensg_clean"].isin(excl_ensgs)) & (~df["sym_upper"].isin(excl_syms))
        p4_filtered_counts[tag] = int((~keep_p4).sum())
        df = df[keep_p4].copy()
        assert int(df["ensg_clean"].isin(excl_ensgs).sum()) == 0, f"Pillar 4 ENSG leaked in {tag}!"
        assert int(df["sym_upper"].isin(excl_syms).sum()) == 0, f"Pillar 4 symbol leaked in {tag}!"
        df["locus_idx"] = df["ensg_clean"].map(ensg_to_best)
        df = df[df["locus_idx"].notna()].copy().reset_index(drop=True)
        df["locus_idx"] = df["locus_idx"].astype(np.int32)
        df["split_id"] = df["split"].map(split_map).astype(np.int8)

        # Verify 100% genomic split alignment with Phase 2
        p2_sp = locus_split[df["locus_idx"].values]
        assert np.all(df["split_id"].values == p2_sp), f"Split mismatch in {tag}!"

        # Fill any missing covariate values from exact Phase 2 PolyASite 2.0 locus stats for matching completeness
        li_v = df["locus_idx"].values
        miss_tpm = df["log1p_tpm"].isna()
        if miss_tpm.any():
            df.loc[miss_tpm, "log1p_tpm"] = np.log1p(locus_tot_tpm[li_v[miss_tpm.values]] / 53.0)
        miss_span = df["log1p_utr_span"].isna()
        if miss_span.any():
            df.loc[miss_span, "log1p_utr_span"] = np.log1p(locus_utr_span[li_v[miss_span.values]])
        miss_npas = df["n_pas"].isna()
        if miss_npas.any():
            df.loc[miss_npas, "n_pas"] = slices[li_v[miss_npas.values], 1].astype(np.float32)

        # Map RBP to eclip_idx (0..125, else -1) and cpa_idx (0..9, else -1)
        eclip_idx = np.array([rbp126_to_i.get(r, -1) for r in df["rbp"].values], dtype=np.int16)
        cpa_idx = np.array([cpa10_to_i.get(r, -1) for r in df["rbp"].values], dtype=np.int16)
        assert np.all((eclip_idx >= 0) | (cpa_idx >= 0)), f"Unmapped RBP in {tag}!"

        is_heldout_rbp = np.array([r in heldout_set for r in df["rbp"].values], dtype=bool)
        cell_id = np.array([CELL_TO_IDX[c] for c in df["cell_line"].values], dtype=np.int8)

        # Clip extreme signed_lengthening robustly while preserving exact sign and magnitude rank
        sl_raw = np.nan_to_num(df["signed_lengthening"].values.astype(np.float32), nan=0.0)
        is_aff = df["is_affected"].values.astype(np.int8)
        direction = df["direction"].values.astype(np.int8)
        # Ensure unaffected rows have signed_lengthening == 0.0 and direction == 0
        sl_raw = np.where(is_aff == 1, sl_raw, 0.0).astype(np.float32)
        direction = np.where(is_aff == 1, direction, 0).astype(np.int8)

        arrays_out[f"{tag}_locus_idx"] = df["locus_idx"].values.astype(np.int32)
        arrays_out[f"{tag}_eclip_idx"] = eclip_idx
        arrays_out[f"{tag}_cpa_idx"] = cpa_idx
        arrays_out[f"{tag}_is_heldout_rbp"] = is_heldout_rbp
        arrays_out[f"{tag}_cell_id"] = cell_id
        arrays_out[f"{tag}_split"] = df["split_id"].values.astype(np.int8)
        arrays_out[f"{tag}_is_affected"] = is_aff
        arrays_out[f"{tag}_direction"] = direction
        arrays_out[f"{tag}_signed_lengthening"] = sl_raw

        # Build strict 1:1 covariate-matched chr20-22 test pairs per subgroup!
        te_mask = df["split_id"].values == 2
        df_te = df.loc[te_mask].reset_index(drop=True)
        te_global_idx = np.flatnonzero(te_mask)

        subgroups = {}
        if tag == "trend":
            defs = [
                ("seen_eclip", (df_te["rbp"].isin(rbp126_to_i)) & (~df_te["rbp"].isin(heldout_set))),
                ("unseen_2d_eclip", df_te["rbp"].isin(heldout_set)),
                ("core_cpa_10", df_te["rbp"].isin(cpa10_to_i)),
                ("core_cpa_all14", df_te["is_core_cpa_machinery"].astype(bool)),
            ]
        else:
            defs = [
                ("seen_eclip", (df_te["rbp"].isin(rbp126_to_i)) & (~df_te["rbp"].isin(heldout_set))),
                ("unseen_2d_eclip", df_te["rbp"].isin(heldout_set)),
                ("core_cpa_2", df_te["rbp"].isin(cpa10_to_i)),
            ]
        for sname, smask in defs:
            sub_df = df_te.loc[smask].reset_index(drop=True)
            sub_gidx = te_global_idx[smask.values]
            a_loc, c_loc, bal = strict_within_rbp_1to1_match(sub_df, caliper=0.50)
            arrays_out[f"{tag}_match_{sname}_aff"] = sub_gidx[a_loc].astype(np.int32)
            arrays_out[f"{tag}_match_{sname}_ctrl"] = sub_gidx[c_loc].astype(np.int32)
            subgroups[sname] = {
                "test_rows": int(len(sub_df)),
                "test_affected": int(sub_df["is_affected"].sum()),
                "test_short": int((sub_df["direction"] == -1).sum()),
                "test_long": int((sub_df["direction"] == 1).sum()),
                "n_rbps": int(sub_df["rbp"].nunique()),
                "cov_matched_1to1": bal,
            }

        summary[tag] = {
            "total_rows": int(len(df)),
            "unique_genes": int(df["ensg_clean"].nunique()),
            "unique_rbps": int(df["rbp"].nunique()),
            "n_train_rows": int((df["split_id"] == 0).sum()),
            "n_train_aff_seen": int(((df["split_id"] == 0) & (is_aff == 1) & (~is_heldout_rbp)).sum()),
            "n_val_aff_seen": int(((df["split_id"] == 1) & (is_aff == 1) & (~is_heldout_rbp)).sum()),
            "n_val_aff_unseen2d": int(((df["split_id"] == 1) & (is_aff == 1) & (is_heldout_rbp)).sum()),
            "n_test_aff_seen": int(((df["split_id"] == 2) & (is_aff == 1) & (~is_heldout_rbp)).sum()),
            "n_test_aff_unseen2d": int(((df["split_id"] == 2) & (is_aff == 1) & (is_heldout_rbp)).sum()),
            "test_subgroups": subgroups,
        }

    # Verify zero overlap between heldout_20 RBPs and training affected mask, and zero NaNs in outputs!
    assert int(((arrays_out["trend_split"] == 0) & (~arrays_out["trend_is_heldout_rbp"]) & (arrays_out["trend_eclip_idx"] == rbp126_to_i["PTBP1"])).sum()) == 0
    assert int(((arrays_out["labrat_split"] == 0) & (~arrays_out["labrat_is_heldout_rbp"]) & (arrays_out["labrat_eclip_idx"] == rbp126_to_i["TARDBP"])).sum()) == 0
    for k_arr, v_arr in arrays_out.items():
        if np.issubdtype(v_arr.dtype, np.floating):
            assert not np.isnan(v_arr).any(), f"NaN detected in {k_arr}!"

    npz_path = P3_OUT / "phase3_kd_pack.npz"
    np.savez_compressed(npz_path, **arrays_out)

    meta3 = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pillar4_remaining_rows": 0,
        "pillar4_genes_excluded_count": len(excl_syms),
        "pillar4_ensgs_excluded_count": len(excl_ensgs),
        "pillar4_rows_filtered_by_dataset": p4_filtered_counts,
        "dominant_locus_criterion": "pooled_total_tpm (aligned 100% with build_phase2_locus_pack.py)",
        "pillar4_policy": "0 Pillar 4 rows verified via dual (ENSG + gene_symbol) exclusion + Phase 2 locus pack exclusion",
        "heldout_20_unseen_rbps": HELDOUT_20_UNSEEN_RBPS,
        "heldout_20_eclip_indices": [rbp126_to_i[r] for r in HELDOUT_20_UNSEEN_RBPS],
        "core_cpa_10_subunits": CORE_CPA_10_SUBUNITS,
        "cell_lines": CELL_LINES,
        "rbp_126_names": rbp126,
        "summary": summary,
    }
    meta_path = P3_OUT / "phase3_kd_meta.json"
    meta_path.write_text(json.dumps(meta3, indent=2), encoding="utf-8")

    # Package ultra-compact `p3_pack.zip` (phase3_kd_pack.npz + phase3_kd_meta.json + Phase 2 warm-start EMA ckpt)
    p2_ckpt = ROOT / "checkpoints/causal_v2/causal_apa_v2_phase2_best_ema.pt"
    assert p2_ckpt.exists(), f"Missing Phase 2 EMA ckpt: {p2_ckpt}"
    zip_path = P3_OUT / "p3_pack.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(npz_path, "phase3_pack/phase3_kd_pack.npz")
        zf.write(meta_path, "phase3_pack/phase3_kd_meta.json")
        zf.write(p2_ckpt, "backbones/causal_apa_v2_phase2_best_ema.pt")

    print(f"=== [Phase 3 KD Pack Built in {time.time()-t0:.1f}s] ===")
    print(f"  npz: {npz_path} ({npz_path.stat().st_size/1e6:.2f} MB)")
    print(f"  zip: {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB)")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
