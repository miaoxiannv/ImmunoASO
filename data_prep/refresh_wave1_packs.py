#!/usr/bin/env python3
"""
Wave-1 Surgical Pack Refresh & Verification Runner (Deliverables 2, 3, 4)
=========================================================================
Idempotently refreshes and strictly verifies:
  - Deliverable 2a: `data/causal_v2/zero_leakage_exclusions.json` (primary chr1..22/X/Y
                    precedence + ALL primary & alt-contig ENSGs for all 12 Pillar 4 genes)
  - Deliverable 3 : `data/causal_v2/pillar2_multitissue/gtex_v10_126rbp_zscore.parquet`
                    and `gtex_rbp_z` inside `data/causal_v2/phase2_pack/phase2_endogenous_loci.h5`
                    standardized STRICTLY on the 44 training tissues (excluding the 6 held-out
                    tissues in `phase2_endogenous_meta.json`).
  - Deliverable 4 : `bio_ref` & `bio_alt` inside all `data/causal_v2/phase2_pack/qtl_v2clean_*_pack.h5`
                    packs refreshed via `compute_pas_bio_batch` ([467..501] max-hexamer scan)
                    with 0 mismatches asserted across every cohort.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep.build_bcell_3aqtl_and_prep_audits import build_zero_leakage_exclusions
from immunoaso.accel import compute_pas_bio_batch

V2_DIR = ROOT / "data" / "causal_v2"
P2_DIR = V2_DIR / "pillar2_multitissue"
PACK2_DIR = V2_DIR / "phase2_pack"

INV_BASES = np.array(list("ACGTN"))


def refresh_zero_leakage() -> dict:
    print("\n=== [Wave1-D2a] Refreshing zero_leakage_exclusions.json ===", flush=True)
    excl = build_zero_leakage_exclusions(out_dir=V2_DIR)
    required_ensgs = {
        "ENSG00000260596",  # DUX4 primary chr4
        "ENSG00000211896",  # IGHG1 primary chr14
        "ENSG00000211893",  # IGHG2 primary chr14
        "ENSG00000211897",  # IGHG3 primary chr14
        "ENSG00000015479",  # MATR3 primary chr5
        "ENSG00000280987",  # MATR3 primary chr5 (second primary ENSG)
    }
    ensg_set = set(excl["excluded_ensgs_all"])
    missing = required_ensgs - ensg_set
    assert not missing, f"Missing required primary ENSGs: {missing}"

    # Verify Phase 2 endogenous pack contains 0 Pillar 4 loci
    meta2 = json.loads((PACK2_DIR / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    syms_set = {s.upper() for s in excl["excluded_gene_symbols_all"]}
    p2_ensg_hits = sorted(set(meta2["locus_ensgs"]) & ensg_set)
    p2_sym_hits = sorted({s.upper() for s in meta2["locus_symbols"]} & syms_set)
    assert len(p2_ensg_hits) == 0 and len(p2_sym_hits) == 0, (
        f"Pillar 4 leaked in Phase 2 pack: ensgs={p2_ensg_hits}, syms={p2_sym_hits}"
    )

    out = {
        "n_symbols": len(excl["excluded_gene_symbols_all"]),
        "n_primary_ensgs": len(excl["excluded_primary_ensgs_all"]),
        "n_total_ensgs": len(excl["excluded_ensgs_all"]),
        "required_primary_ensgs_verified": sorted(required_ensgs),
        "phase2_pillar4_overlap": 0,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def refresh_gtex_rbp_z_44train() -> dict:
    print("\n=== [Wave1-D3] Recomputing GTEx 126-RBP Z-scores Strictly on 44 Training Tissues ===", flush=True)
    meta2 = json.loads((PACK2_DIR / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    heldout_6 = list(meta2["gtex_heldout_6_tissues"])
    heldout_set = set(heldout_6)

    tpm_path = P2_DIR / "gtex_v10_126rbp_tpm.parquet"
    z_path = P2_DIR / "gtex_v10_126rbp_zscore.parquet"
    h5_path = PACK2_DIR / "phase2_endogenous_loci.h5"

    df_tpm = pd.read_parquet(tpm_path)
    df_z_old = pd.read_parquet(z_path)
    assert list(df_tpm.index) == list(meta2["gtex_tissues"]), "GTEx tissue ordering mismatch!"
    assert list(df_tpm.columns) == list(meta2["rbp_126_names"]), "RBP 126 ordering mismatch!"

    train_mask = np.array([t not in heldout_set for t in df_tpm.index], dtype=bool)
    assert int(train_mask.sum()) == 44 and int((~train_mask).sum()) == 6, (
        f"Unexpected tissue split: train={int(train_mask.sum())}, heldout={int((~train_mask).sum())}"
    )

    A_log2 = np.log2(df_tpm.values.astype(np.float32) + 1.0)
    mu44 = A_log2[train_mask].mean(axis=0, keepdims=True)
    sd44 = A_log2[train_mask].std(axis=0, keepdims=True) + 1e-6
    A_z_new = ((A_log2 - mu44) / sd44).astype(np.float32)

    # Verify zero leakage: perturbing the 6 held-out tissues cannot change train44 stats
    A_log2_perturbed = A_log2.copy()
    A_log2_perturbed[~train_mask] = 9999.0
    mu_chk = A_log2_perturbed[train_mask].mean(axis=0, keepdims=True)
    sd_chk = A_log2_perturbed[train_mask].std(axis=0, keepdims=True) + 1e-6
    assert np.array_equal(mu44, mu_chk) and np.array_equal(sd44, sd_chk), "Held-out tissue leakage detected!"

    max_dz_parquet = float(np.abs(A_z_new - df_z_old.values.astype(np.float32)).max())
    df_z_new = pd.DataFrame(A_z_new, index=df_tpm.index, columns=df_tpm.columns)
    df_z_new.index.name = "tissue"
    df_z_new.to_parquet(z_path)

    # Backup HDF5 once before modifying
    bak_path = h5_path.with_suffix(".h5.bak_pre_wave1")
    if not bak_path.exists():
        shutil.copy2(h5_path, bak_path)

    with h5py.File(h5_path, "r+") as hf:
        old_h5_z = hf["gtex_rbp_z"][:]
        held_h5 = hf["gtex_is_heldout"][:]
        assert np.array_equal(held_h5, ~train_mask), "HDF5 gtex_is_heldout mismatch!"
        max_dz_h5 = float(np.abs(A_z_new - old_h5_z).max())
        hf["gtex_rbp_z"][:] = A_z_new

    # Re-read from HDF5 and verify strict train44 mean ~ 0, std ~ 1
    with h5py.File(h5_path, "r") as hf:
        chk_z = hf["gtex_rbp_z"][:]
        chk_held = hf["gtex_is_heldout"][:]
    tr_z = chk_z[~chk_held]
    tr_mean_abs_max = float(np.abs(tr_z.mean(axis=0)).max())
    tr_std_min = float(tr_z.std(axis=0).min())
    tr_std_max = float(tr_z.std(axis=0).max())
    assert not np.isnan(chk_z).any(), "NaN in gtex_rbp_z!"
    assert tr_mean_abs_max < 1e-5, f"Train-44 mean drift: {tr_mean_abs_max}"
    assert abs(tr_std_min - 1.0) < 1e-4 and abs(tr_std_max - 1.0) < 1e-4, (
        f"Train-44 std drift: [{tr_std_min}, {tr_std_max}]"
    )

    out = {
        "n_tissues_total": len(df_tpm),
        "n_train_tissues": int(train_mask.sum()),
        "n_heldout_tissues": int((~train_mask).sum()),
        "heldout_6_tissues": heldout_6,
        "max_abs_dZ_parquet": round(max_dz_parquet, 6),
        "max_abs_dZ_h5": round(max_dz_h5, 6),
        "train44_mean_abs_max": tr_mean_abs_max,
        "train44_std_min": round(tr_std_min, 6),
        "train44_std_max": round(tr_std_max, 6),
        "backup_h5": str(bak_path),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def refresh_v2clean_qtl_bio_packs() -> dict:
    print("\n=== [Wave1-D4] Refreshing bio_ref & bio_alt in all qtl_v2clean_*_pack.h5 ===", flush=True)
    h5_files = sorted(PACK2_DIR.glob("qtl_v2clean_*_pack.h5"))
    assert len(h5_files) >= 3, f"Expected >= 3 qtl_v2clean_*_pack.h5 files, found {len(h5_files)}"
    report = {}
    lead_total_changed = 0

    for h5p in h5_files:
        with h5py.File(h5p, "r+") as hf:
            r1024_u8 = hf["ref_1024_u8"][:]
            a1024_u8 = hf["alt_1024_u8"][:]
            old_br = hf["bio_ref"][:]
            old_ba = hf["bio_alt"][:]

            sr = ["".join(INV_BASES[row]) for row in r1024_u8]
            sa = ["".join(INV_BASES[row]) for row in a1024_u8]
            new_br, _ = compute_pas_bio_batch(sr, use_cpp=True)
            new_ba, _ = compute_pas_bio_batch(sa, use_cpp=True)

            # Cross-check C++ vs Python fallback bit-equivalence
            py_br, _ = compute_pas_bio_batch(sr, use_cpp=False)
            py_ba, _ = compute_pas_bio_batch(sa, use_cpp=False)
            assert float(np.abs(new_br - py_br).max()) < 1e-6
            assert float(np.abs(new_ba - py_ba).max()) < 1e-6

            ref_changed = int((np.abs(old_br - new_br).max(axis=1) > 1e-6).sum())
            alt_changed = int((np.abs(old_ba - new_ba).max(axis=1) > 1e-6).sum())
            any_changed = int(((np.abs(old_br - new_br).max(axis=1) > 1e-6) | (np.abs(old_ba - new_ba).max(axis=1) > 1e-6)).sum())

            hf["bio_ref"][:] = new_br
            hf["bio_alt"][:] = new_ba

        # Re-read and assert ZERO mismatches
        with h5py.File(h5p, "r") as hf:
            chk_br = hf["bio_ref"][:]
            chk_ba = hf["bio_alt"][:]
            sr2 = ["".join(INV_BASES[row]) for row in hf["ref_1024_u8"][:]]
            sa2 = ["".join(INV_BASES[row]) for row in hf["alt_1024_u8"][:]]
        exp_br, _ = compute_pas_bio_batch(sr2, use_cpp=True)
        exp_ba, _ = compute_pas_bio_batch(sa2, use_cpp=True)
        post_ref_mm = int((np.abs(chk_br - exp_br).max(axis=1) > 1e-6).sum())
        post_alt_mm = int((np.abs(chk_ba - exp_ba).max(axis=1) > 1e-6).sum())
        assert post_ref_mm == 0 and post_alt_mm == 0, f"Post-refresh mismatch in {h5p.name}!"

        if "_lead_" in h5p.name:
            lead_total_changed += any_changed

        report[h5p.name] = {
            "n_pas": int(len(new_br)),
            "before_ref_mismatches": ref_changed,
            "before_alt_mismatches": alt_changed,
            "before_any_pas_changed": any_changed,
            "after_mismatches": 0,
        }

    report["_lead_cohorts_total_pas_changed"] = lead_total_changed
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    t0 = time.time()
    r2a = refresh_zero_leakage()
    r3 = refresh_gtex_rbp_z_44train()
    r4 = refresh_v2clean_qtl_bio_packs()
    summary = {
        "deliverable_2a_zero_leakage": r2a,
        "deliverable_3_gtex_rbp_z_44train": r3,
        "deliverable_4_v2clean_qtl_bio": r4,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"\n=== [Wave-1 Surgical Pack Refresh COMPLETE in {summary['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()
