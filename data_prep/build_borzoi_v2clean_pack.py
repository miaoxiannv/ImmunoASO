#!/usr/bin/env python3
"""
Build 100%-Complete v2_clean Borzoi 524,288-bp Input Pack (`borzoi_524kb_qtl_packed_v2clean.npz`)
=================================================================================================
Fixes [DATA-P0-8] / [EVAL-P0-8] by building the 524-kb Borzoi input pack directly from the
gene-bounded `v2_clean` lead-per-gene 3'aQTL tables rather than the legacy v1 5-kb clustered pack:
  - GEUVADIS EBV-LCL lead (`88/88`)
  - Primary CD4+ T lead (`227/227`)
  - Primary Naive B lead (`58/58`)
  Total: 373 cohort lead rows -> deduplicated cleanly by exact `bkey` while recording full
  per-cohort provenance (`cohorts`, `tx_pas_idx`, `gene`, `ensg`).

Schema is 100% compatible with `eval/eval_phase4_borzoi_fixed_hpc.py`:
  - `packed_2bit`  : (N_uniq, 131072) uint8 (2-bit packed: A=0, C=1, G=2, T=3; 4 bases/byte LSB-first)
  - `n_pos_concat` : 1D int32 concatenated N-base positions across all loci
  - `n_pos_counts` : 1D int32 number of N positions per locus
  - `meta_json`    : JSON string list of per-locus dicts containing `bkey`, `chrom`, `strand`,
                     `pos_hg38`, `ref_hg38`, `alt_hg38`, `window_start_0based`, `snp_offset`,
                     `pas_coords_hg38`, `tx_pas_idx`, `cohorts`

Hard Post-Build Verification Assertions:
  1. 100% of v2_clean lead rows (`88/88` LCL, `227/227` CD4+ T, `58/58` Naive B) resolve to `bkey`.
  2. 0 REF allele mismatches vs `data_raw/hg38.2bit`.
  3. 0 out-of-bounds Borzoi bins (`CROP_START = 163_840`, every PAS bin strictly in `[0, 6144)`).
  4. 100% bit-exact match (`packed_2bit`, `n_pos`, `window_start_0based`, `snp_offset`,
     `pas_coords_hg38`) against existing `borzoi_524kb_qtl_packed.npz` on all overlapping loci.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.twobit import open_twobit

V2_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
SOTA_DIR = ROOT / "data" / "public_benchmarks" / "external_sota"
HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"

BORZOI_LEN = 524_288
BORZOI_HALF = BORZOI_LEN // 2
BORZOI_BINS = 6144
BORZOI_BIN_SIZE = 32
CROP_START = (BORZOI_LEN - BORZOI_BINS * BORZOI_BIN_SIZE) // 2  # 163_840

BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

LEAD_COHORTS = [
    ("geuvadis_lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet"),
    ("primary_cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet"),
    ("primary_naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet"),
]


def pack_2bit(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Pack 524,288-bp ASCII DNA into 131,072 uint8 bytes (A=0, C=1, G=2, T=3) + N positions int32."""
    arr = BASE_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    n_pos = np.flatnonzero(arr >= 4).astype(np.int32)
    b = np.where(arr >= 4, 0, arr).astype(np.uint8).reshape(-1, 4)
    packed = (b[:, 0] | (b[:, 1] << 2) | (b[:, 2] << 4) | (b[:, 3] << 6)).astype(np.uint8)
    return packed, n_pos


def unpack_2bit_slice(packed: np.ndarray, n_pos: np.ndarray) -> np.ndarray:
    u = np.empty(packed.size * 4, dtype=np.uint8)
    u[0::4] = packed & 3
    u[1::4] = (packed >> 2) & 3
    u[2::4] = (packed >> 4) & 3
    u[3::4] = (packed >> 6) & 3
    if len(n_pos) > 0:
        u[n_pos] = 4
    return u


def build_borzoi_v2clean_pack(
    out_path: Path | None = None,
    legacy_npz_path: Path | None = None,
) -> dict:
    t0 = time.time()
    SOTA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out_path or (SOTA_DIR / "borzoi_524kb_qtl_packed_v2clean.npz")
    legacy_npz_path = legacy_npz_path or (SOTA_DIR / "borzoi_524kb_qtl_packed.npz")

    print("=== [Building 100%-Complete v2_clean Borzoi 524-kb Input Pack] ===", flush=True)
    tb = open_twobit(str(HG38_2BIT))

    uniq_loci: dict[str, dict] = {}
    cohort_dfs: dict[str, pd.DataFrame] = {}
    n_ref_mismatches = 0
    n_oob_bins = 0
    total_pas_checked = 0

    for cohort_tag, fname in LEAD_COHORTS:
        df = pd.read_parquet(V2_DIR / fname)
        cohort_dfs[cohort_tag] = df
        for _, r in df.iterrows():
            ch = str(r["chrom"])
            pos1 = int(r["pos_hg38"])
            sd = str(r["strand"])
            ref_b = str(r["ref_hg38"]).upper()
            alt_b = str(r["alt_hg38"]).upper()
            pas_coords = [int(p) for p in json.loads(r["pas_coords_json"])]
            bkey = str(r["borzoi_key"])
            expected_bkey = f"{ch}:{pos1}:{ref_b}:{alt_b}:{sd}:{pas_coords[0]}:{pas_coords[-1]}"
            assert bkey == expected_bkey, f"bkey format drift: {bkey} != {expected_bkey}"
            tx_pas_idx = int(r["tx_pas_idx"]) if "tx_pas_idx" in df.columns and pd.notna(r["tx_pas_idx"]) else None

            if bkey in uniq_loci:
                prev = uniq_loci[bkey]
                assert prev["pas_coords_hg38"] == pas_coords, (
                    f"Shared bkey {bkey} has conflicting pas_coords: {prev['pas_coords_hg38']} vs {pas_coords}"
                )
                if cohort_tag not in prev["cohorts"]:
                    prev["cohorts"].append(cohort_tag)
                if tx_pas_idx is not None:
                    prev["tx_pas_idx"] = tx_pas_idx
                continue

            mid = (min(pas_coords) + max(pas_coords)) // 2
            ch_len = len(tb[ch])
            w_start = max(0, min(mid - BORZOI_HALF, ch_len - BORZOI_LEN))
            w_end = w_start + BORZOI_LEN
            p0_idx = pos1 - 1
            snp_off = p0_idx - w_start
            assert 0 <= snp_off < BORZOI_LEN, f"SNP offset out of 524-kb window: {bkey} off={snp_off}"

            # Strict Borzoi output bin bounds check (ZERO clipping / ZERO OOB)
            for p in pas_coords:
                raw_bin = (p - 1 - w_start - CROP_START) // BORZOI_BIN_SIZE
                total_pas_checked += 1
                if not (0 <= raw_bin < BORZOI_BINS):
                    n_oob_bins += 1

            seq524 = tb[ch][w_start:w_end].upper()
            assert len(seq524) == BORZOI_LEN, f"Truncated 524-kb window at {bkey}: len={len(seq524)}"
            if seq524[snp_off] != ref_b:
                n_ref_mismatches += 1
                raise AssertionError(
                    f"REF allele mismatch vs hg38.2bit at {bkey}: got {seq524[snp_off]}, expected {ref_b}"
                )

            packed, n_pos = pack_2bit(seq524)
            uniq_loci[bkey] = {
                "bkey": bkey,
                "chrom": ch,
                "strand": sd,
                "pos_hg38": pos1,
                "ref_hg38": ref_b,
                "alt_hg38": alt_b,
                "gene": str(r["gene"]),
                "ensg": str(r["ensg"]),
                "window_start_0based": int(w_start),
                "snp_offset": int(snp_off),
                "pas_coords_hg38": pas_coords,
                "tx_pas_idx": tx_pas_idx,
                "cohorts": [cohort_tag],
                "packed": packed,
                "n_pos": n_pos,
            }

    assert n_ref_mismatches == 0, f"Detected {n_ref_mismatches} REF mismatches!"
    assert n_oob_bins == 0, f"Detected {n_oob_bins} OOB Borzoi PAS bins!"

    keys_list = sorted(uniq_loci.keys())
    packed_mat = np.stack([uniq_loci[k]["packed"] for k in keys_list], axis=0)
    n_offsets = [uniq_loci[k]["n_pos"] for k in keys_list]
    n_counts = np.array([len(a) for a in n_offsets], dtype=np.int32)
    n_concat = np.concatenate(n_offsets) if n_offsets else np.zeros(0, dtype=np.int32)
    meta_list = [
        {k2: v2 for k2, v2 in uniq_loci[k].items() if k2 not in ("packed", "n_pos")}
        for k in keys_list
    ]

    np.savez_compressed(
        out_path,
        packed_2bit=packed_mat,
        n_pos_concat=n_concat,
        n_pos_counts=n_counts,
        meta_json=np.array(json.dumps(meta_list)),
    )

    # ------------------------------------------------------------------
    # Post-build verification from disk (re-read newly saved NPZ)
    # ------------------------------------------------------------------
    dat_new = np.load(out_path, allow_pickle=True)
    new_meta = json.loads(str(dat_new["meta_json"]))
    new_packed = dat_new["packed_2bit"]
    new_npos_cat = dat_new["n_pos_concat"]
    new_npos_cnt = dat_new["n_pos_counts"]
    new_idx_by_bkey = {m["bkey"]: i for i, m in enumerate(new_meta)}
    new_npos_bounds = np.zeros(len(new_meta) + 1, dtype=np.int64)
    np.cumsum(new_npos_cnt, out=new_npos_bounds[1:])

    cohort_coverage = {}
    total_rows = 0
    total_resolved = 0
    for cohort_tag, df in cohort_dfs.items():
        bkeys = df["borzoi_key"].astype(str).tolist()
        resolved = sum(1 for bk in bkeys if bk in new_idx_by_bkey)
        assert resolved == len(bkeys), f"Incomplete coverage in {cohort_tag}: {resolved}/{len(bkeys)}"
        cohort_coverage[cohort_tag] = {"resolved": resolved, "total": len(bkeys)}
        total_rows += len(bkeys)
        total_resolved += resolved

    # Verify bit-exact parity against legacy borzoi_524kb_qtl_packed.npz on all overlapping loci
    legacy_overlap = {"legacy_npz_checked": False}
    if legacy_npz_path.exists():
        dat_old = np.load(legacy_npz_path, allow_pickle=True)
        old_meta = json.loads(str(dat_old["meta_json"]))
        old_packed = dat_old["packed_2bit"]
        old_npos_cat = dat_old["n_pos_concat"]
        old_npos_cnt = dat_old["n_pos_counts"]
        old_idx_by_bkey = {m["bkey"]: i for i, m in enumerate(old_meta)}
        old_npos_bounds = np.zeros(len(old_meta) + 1, dtype=np.int64)
        np.cumsum(old_npos_cnt, out=old_npos_bounds[1:])

        n_overlap_uniq = 0
        n_overlap_rows = 0
        n_bit_exact = 0
        for cohort_tag, df in cohort_dfs.items():
            n_overlap_rows += sum(1 for bk in df["borzoi_key"].astype(str) if bk in old_idx_by_bkey)

        for bk, ni in new_idx_by_bkey.items():
            if bk not in old_idx_by_bkey:
                continue
            oi = old_idx_by_bkey[bk]
            n_overlap_uniq += 1
            mn, mo = new_meta[ni], old_meta[oi]
            assert mn["window_start_0based"] == mo["window_start_0based"], f"w_start diff at {bk}"
            assert mn["snp_offset"] == mo["snp_offset"], f"snp_offset diff at {bk}"
            assert mn["pas_coords_hg38"] == mo["pas_coords_hg38"], f"pas_coords diff at {bk}"
            assert np.array_equal(new_packed[ni], old_packed[oi]), f"packed_2bit mismatch at {bk}"
            np_n = new_npos_cat[new_npos_bounds[ni]:new_npos_bounds[ni + 1]]
            np_o = old_npos_cat[old_npos_bounds[oi]:old_npos_bounds[oi + 1]]
            assert np.array_equal(np_n, np_o), f"n_pos mismatch at {bk}"
            n_bit_exact += 1

        legacy_overlap = {
            "legacy_npz_checked": True,
            "legacy_overlap_unique_bkeys": n_overlap_uniq,
            "legacy_overlap_cohort_rows": n_overlap_rows,
            "bit_exact_unique_bkeys": n_bit_exact,
            "newly_added_unique_bkeys": len(new_meta) - n_overlap_uniq,
            "newly_added_cohort_rows": total_rows - n_overlap_rows,
        }

    summary = {
        "output_npz": str(out_path),
        "npz_mb": round(out_path.stat().st_size / 1e6, 2),
        "n_unique_bkeys": len(new_meta),
        "total_lead_rows": total_rows,
        "total_lead_rows_resolved": total_resolved,
        "cohort_coverage": cohort_coverage,
        "ref_allele_mismatches": n_ref_mismatches,
        "oob_borzoi_bins": n_oob_bins,
        "total_pas_bins_checked": total_pas_checked,
        "crop_start": CROP_START,
        "borzoi_bins": BORZOI_BINS,
        "legacy_parity": legacy_overlap,
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_out = out_path.with_suffix(".summary.json")
    meta_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build 100%-complete v2_clean Borzoi 524-kb NPZ pack")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--legacy-npz", type=Path, default=None)
    args = parser.parse_args()
    build_borzoi_v2clean_pack(out_path=args.out, legacy_npz_path=args.legacy_npz)


if __name__ == "__main__":
    main()
