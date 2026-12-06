"""Verification and regression test suite for the Route C matched-2PAS GTEx sidecar."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pandas as pd

from data_prep.build_phase2_matched2pas_gtex import (
    classify_event_mapping_tier,
    collect_seen44_apaatlas_coords,
    compute_seen44_rbp_z,
    compute_seen_only_log1p_tpm,
    gtex_organ_group,
    lift_hg19_1based_base_strict,
    normalize_ensg,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "data" / "causal_v2"
PACK_DIR = V2_DIR / "phase2_pack"
P2_DIR = V2_DIR / "pillar2_multitissue"
RAW_DIR = V2_DIR / "raw"

H5_PATH = PACK_DIR / "phase2_endogenous_loci.h5"
H5_META_PATH = PACK_DIR / "phase2_endogenous_meta.json"
SIDECAR_NPZ_PATH = PACK_DIR / "phase2_gtex_matched2pas.npz"
SIDECAR_META_PATH = PACK_DIR / "phase2_gtex_matched2pas_meta.json"
EXCL_JSON_PATH = V2_DIR / "zero_leakage_exclusions.json"
TPM_PARQUET_PATH = P2_DIR / "gtex_v10_126rbp_tpm.parquet"


class _MockLiftOver:
    """Minimal deterministic mock implementing pyliftover.LiftOver.convert_coordinate."""

    def __init__(self, mapping: dict[tuple[str, int, str], list[tuple[str, int, str, int]]]):
        self._mapping = mapping

    def convert_coordinate(self, chrom: str, pos0: int, strand: str = "+"):
        return self._mapping.get((chrom, int(pos0), strand), [])


class TestRouteCSidecarUnitRules(unittest.TestCase):
    """Unit tests for ENSG normalization, strict liftover rejection, tier rules, and ZIP governance."""

    def test_normalize_ensg_strips_version_suffix(self):
        self.assertEqual(normalize_ensg("ENSG00000007908.15"), "ENSG00000007908")
        self.assertEqual(normalize_ensg(" ensg00000245532.3 "), "ENSG00000245532")
        self.assertEqual(normalize_ensg("ENSG00000105221"), "ENSG00000105221")

    def test_strict_liftover_1based_conversion_and_rejections(self):
        lo = _MockLiftOver({
            # 1-based 100 -> 0-based 99 -> target 0-based 199 -> 1-based 200
            ("chr1", 99, "+"): [("chr1", 199, "+", 1000)],
            # Multi-mapping must be rejected
            ("chr1", 109, "+"): [("chr1", 209, "+", 1000), ("chr1", 509, "+", 900)],
            # Target chromosome change must be rejected
            ("chr1", 119, "+"): [("chr2", 219, "+", 1000)],
            # Strand flip must be rejected
            ("chr1", 129, "-"): [("chr1", 229, "+", 1000)],
        })

        pos38, status = lift_hg19_1based_base_strict(lo, "chr1", 100, "+")
        self.assertEqual(pos38, 200)
        self.assertEqual(status, "ok")

        pos38, status = lift_hg19_1based_base_strict(lo, "chr1", 110, "+")
        self.assertIsNone(pos38)
        self.assertEqual(status, "multimap_2")

        pos38, status = lift_hg19_1based_base_strict(lo, "chr1", 120, "+")
        self.assertIsNone(pos38)
        self.assertTrue(status.startswith("chrom_change_"))

        pos38, status = lift_hg19_1based_base_strict(lo, "chr1", 130, "-")
        self.assertIsNone(pos38)
        self.assertTrue(status.startswith("strand_flip_"))

        pos38, status = lift_hg19_1based_base_strict(lo, "chr1", 999, "+")
        self.assertIsNone(pos38)
        self.assertEqual(status, "unmapped")

    def test_classify_tier_plus_and_minus_strands_and_rejections(self):
        # Plus strand: exact match (tier 0)
        coords_plus = np.array([1000, 1400, 2000], dtype=np.int64)
        res = classify_event_mapping_tier(coords_plus, "+", 900, 2005, 1010, 2005)
        self.assertEqual(res["tier"], 0)
        self.assertTrue(res["has_valid_pair"])
        self.assertEqual((res["prox_pas_idx"], res["dist_pas_idx"]), (0, 2))

        # Minus strand: exact match (tier 0), proximal > distal in genomic coordinates
        coords_minus = np.array([5000, 4200, 3000], dtype=np.int64)
        res_m = classify_event_mapping_tier(coords_minus, "-", 3002, 5200, 4990, 3002)
        self.assertEqual(res_m["tier"], 0)
        self.assertTrue(res_m["has_valid_pair"])
        self.assertEqual((res_m["prox_pas_idx"], res_m["dist_pas_idx"]), (0, 2))

        # Wrong transcription direction on minus strand (prox < dist) -> tier 3 misaligned
        res_bad_dir = classify_event_mapping_tier(coords_minus, "-", 3002, 5200, 3002, 4990)
        self.assertEqual(res_bad_dir["tier"], 3)
        self.assertFalse(res_bad_dir["has_valid_pair"])
        self.assertEqual((res_bad_dir["prox_pas_idx"], res_bad_dir["dist_pas_idx"]), (-1, -1))

        # Diluted span (both PAS match within 250 bp, IoU < 0.50) -> tier 1
        coords_wide = np.array([1000, 5000, 6000, 12000], dtype=np.int64)
        res_t1 = classify_event_mapping_tier(coords_wide, "+", 4800, 6010, 5010, 6010)
        self.assertEqual(res_t1["tier"], 1)
        self.assertTrue(res_t1["has_valid_pair"])
        self.assertEqual((res_t1["prox_pas_idx"], res_t1["dist_pas_idx"]), (1, 2))
        self.assertLess(res_t1["pas_span_iou"], 0.50)
        self.assertGreater(res_t1["pas_span_iou"], 0.0)

        # Same-PAS collision (both endpoints near same PAS) -> tier 2, NEVER fabricates pair
        res_coll = classify_event_mapping_tier(coords_plus, "+", 950, 1050, 990, 1050)
        self.assertEqual(res_coll["tier"], 2)
        self.assertFalse(res_coll["has_valid_pair"])
        self.assertTrue(res_coll["same_pas_collision"])
        self.assertEqual((res_coll["prox_pas_idx"], res_coll["dist_pas_idx"]), (-1, -1))

        # Partial one-PAS-only -> tier 2, NEVER fabricates other endpoint
        res_one = classify_event_mapping_tier(coords_plus, "+", 900, 2005, 1680, 2005)
        self.assertEqual(res_one["tier"], 2)
        self.assertFalse(res_one["has_valid_pair"])
        self.assertEqual((res_one["prox_pas_idx"], res_one["dist_pas_idx"]), (-1, -1))

        # Disjoint exon -> tier 3
        res_disj = classify_event_mapping_tier(coords_plus, "+", 5000, 6000, 5200, 6000)
        self.assertEqual(res_disj["tier"], 3)
        self.assertFalse(res_disj["has_valid_pair"])
        self.assertEqual((res_disj["prox_pas_idx"], res_disj["dist_pas_idx"]), (-1, -1))

    def test_filter_before_open_never_opens_heldout_zip_entries(self):
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "synthetic_apa.zip"
            header = "ID\tChr\tPosition\tStrand\tFit_value\tRefseq_mrna\tGene_symbol\tUTR_start\tUTR_end\n"
            row_seen = "NM_001|GENE1|chr1|+\tchr1\t1050\t+\t1.0\tNM_001\tGENE1\t1000\t2000\n"
            row_held = "NM_001|GENE1|chr1|+\tchr1\t9999\t+\t1.0\tNM_001\tGENE1\t1000\t2000\n"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("PDUI_polyA_sites/TissueA.txt", header + row_seen)
                zf.writestr("PDUI_polyA_sites/TissueB.txt", header + row_seen)
                zf.writestr("PDUI_polyA_sites/Liver.txt", header + row_held)
                zf.writestr("PDUI_polyA_sites/UnusedTissue.txt", header + row_held)

            opened_names: list[str] = []
            orig_open = zipfile.ZipFile.open

            def _tracked_open(self_zf, name, *args, **kwargs):
                fname = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
                opened_names.append(fname)
                return orig_open(self_zf, name, *args, **kwargs)

            with mock.patch.object(zipfile.ZipFile, "open", _tracked_open):
                out = collect_seen44_apaatlas_coords(
                    zip_path=zp,
                    seen44_tissues=["TissueA", "TissueB"],
                    heldout6_tissues=["Liver"],
                    target_refseqs={"NM_001"},
                )

            self.assertEqual(sorted(opened_names), ["PDUI_polyA_sites/TissueA.txt", "PDUI_polyA_sites/TissueB.txt"])
            self.assertNotIn("PDUI_polyA_sites/Liver.txt", opened_names)
            self.assertNotIn("PDUI_polyA_sites/UnusedTissue.txt", opened_names)
            self.assertEqual(list(out["refseq_prox_vals"]["NM_001"]), [1050, 1050])


class TestRouteCSidecarArtifacts(unittest.TestCase):
    """End-to-end verification tests on the built Route C sidecar NPZ and audit JSON."""

    @classmethod
    def setUpClass(cls):
        assert SIDECAR_NPZ_PATH.exists(), f"Missing sidecar NPZ: {SIDECAR_NPZ_PATH}"
        assert SIDECAR_META_PATH.exists(), f"Missing sidecar meta JSON: {SIDECAR_META_PATH}"

        def _reject_nonstandard_json(val: str):
            raise ValueError(f"Non-RFC-8259 JSON constant encountered: {val}")

        cls.sidecar_meta = json.loads(
            SIDECAR_META_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_json,
        )
        cls.h5_meta = json.loads(H5_META_PATH.read_text(encoding="utf-8"))
        cls.excl = json.loads(EXCL_JSON_PATH.read_text(encoding="utf-8"))

        with np.load(SIDECAR_NPZ_PATH, allow_pickle=False) as npz:
            cls.sc = {k: npz[k] for k in npz.files}

        with h5py.File(H5_PATH, "r") as hf:
            cls.h5_split = hf["locus_split"][:]
            cls.h5_slices = hf["locus_slices"][:]
            cls.h5_coords = hf["pas_coords"][:]
            cls.h5_gtex_is_heldout = hf["gtex_is_heldout"][:].astype(bool)
            cls.h5_gtex_rbp_z = hf["gtex_rbp_z"][:]
            cls.h5_seen_idx = np.flatnonzero(~cls.h5_gtex_is_heldout)
            cls.h5_gtex_pdui_seen44 = hf["gtex_pdui_mat"][:, cls.h5_seen_idx]
            cls.h5_ps_obs_locus = hf["ps_obs_locus"][:]
            cls.h5_ps_obs_tissue = hf["ps_obs_tissue"][:]
            cls.h5_ps_obs_tpm = hf["ps_obs_tpm"][:]
            cls.h5_ps_is_heldout = hf["ps_is_heldout"][:].astype(bool)

    def test_required_keys_and_dtypes(self):
        n_loci = int(self.h5_meta["n_loci"])
        expected_specs = {
            "locus_idx": ((n_loci,), np.int64),
            "locus_split": ((n_loci,), np.int8),
            "has_gtex_pdui": ((n_loci,), np.bool_),
            "mapping_tier": ((n_loci,), np.int8),
            "has_valid_pair": ((n_loci,), np.bool_),
            "gtex_train_mask": ((n_loci,), np.bool_),
            "prox_pas_idx": ((n_loci,), np.int16),
            "dist_pas_idx": ((n_loci,), np.int16),
            "d_prox_bp": ((n_loci,), np.float32),
            "d_dist_bp": ((n_loci,), np.float32),
            "pas_span_iou": ((n_loci,), np.float32),
            "apa_prox_hg38": ((n_loci,), np.int64),
            "apa_dist_hg38": ((n_loci,), np.int64),
            "gtex_seen44_indices": ((44,), np.int16),
            "gtex_heldout6_indices": ((6,), np.int16),
            "organ_group_ids_seen44": ((44,), np.int16),
            "rbp_z_seen44_std": ((50, 126), np.float32),
            "log1p_tpm_seen_only": ((n_loci,), np.float32),
        }
        for key, (shape, dtype) in expected_specs.items():
            self.assertIn(key, self.sc, f"Missing required sidecar key: {key}")
            self.assertEqual(self.sc[key].shape, shape, f"Wrong shape for {key}")
            self.assertEqual(self.sc[key].dtype, dtype, f"Wrong dtype for {key}")

        self.assertIn("ensg_ids", self.sc)
        self.assertEqual(self.sc["ensg_ids"].shape, (n_loci,))
        self.assertEqual(self.sc["ensg_ids"].dtype.kind, "U")

    def test_exact_1to1_alignment_with_hdf5_and_meta(self):
        n_loci = int(self.h5_meta["n_loci"])
        np.testing.assert_array_equal(self.sc["locus_idx"], np.arange(n_loci, dtype=np.int64))
        np.testing.assert_array_equal(self.sc["locus_split"], self.h5_split)
        np.testing.assert_array_equal(self.sc["n_valid_pas"], self.h5_slices[:, 1].astype(np.int16))

        expected_ensgs = [normalize_ensg(e) for e in self.h5_meta["locus_ensgs"]]
        self.assertEqual(self.sc["ensg_ids"].tolist(), expected_ensgs)
        self.assertEqual(self.sc["gene_symbols"].tolist(), list(self.h5_meta["locus_symbols"]))
        self.assertEqual(self.sc["locus_chroms"].tolist(), list(self.h5_meta["locus_chroms"]))

        expected_has_gtex = ~np.isnan(self.h5_gtex_pdui_seen44).all(axis=1)
        np.testing.assert_array_equal(self.sc["has_gtex_pdui"], expected_has_gtex)

    def test_zero_overlap_with_pillar4_exclusions(self):
        excl_ensgs = {normalize_ensg(e) for e in self.excl["excluded_ensgs_all"]}
        excl_syms = {str(s).strip().upper() for s in self.excl["excluded_gene_symbols_all"]}

        sc_ensgs = {normalize_ensg(e) for e in self.sc["ensg_ids"].tolist()}
        sc_syms = {str(s).strip().upper() for s in self.sc["gene_symbols"].tolist()}

        self.assertEqual(len(sc_ensgs & excl_ensgs), 0, f"Leaked ENSGs: {sc_ensgs & excl_ensgs}")
        self.assertEqual(len(sc_syms & excl_syms), 0, f"Leaked symbols: {sc_syms & excl_syms}")

    def test_valid_pair_and_non_pair_invariants(self):
        tier = self.sc["mapping_tier"]
        has_gtex = self.sc["has_gtex_pdui"]
        has_pair = self.sc["has_valid_pair"]
        train_mask = self.sc["gtex_train_mask"]
        kp = self.sc["prox_pas_idx"]
        kd = self.sc["dist_pas_idx"]
        dp = self.sc["d_prox_bp"]
        dd = self.sc["d_dist_bp"]
        iou = self.sc["pas_span_iou"]
        p38 = self.sc["apa_prox_hg38"]
        d38 = self.sc["apa_dist_hg38"]
        strands = self.sc["locus_strands"]
        n_pas = self.sc["n_valid_pas"]

        # Tier code domain & boolean masks
        self.assertTrue(np.all(np.isin(tier, [-1, 0, 1, 2, 3])))
        np.testing.assert_array_equal(tier == -1, ~has_gtex)
        np.testing.assert_array_equal(has_pair, has_gtex & np.isin(tier, [0, 1]))
        np.testing.assert_array_equal(train_mask, has_gtex & np.isin(tier, [0, 1, 2]))

        # Non-pair rows (tier -1, 2, 3) MUST have -1 indices and has_valid_pair == False
        no_pair = ~has_pair
        self.assertTrue(np.all(kp[no_pair] == -1))
        self.assertTrue(np.all(kd[no_pair] == -1))
        for bad_tier in (-1, 2, 3):
            m = tier == bad_tier
            self.assertTrue(np.all(~has_pair[m]))
            self.assertTrue(np.all(kp[m] == -1))
            self.assertTrue(np.all(kd[m] == -1))
        self.assertTrue(np.all(~train_mask[tier == 3]))
        self.assertTrue(np.all(~train_mask[tier == -1]))

        # All has_valid_pair rows satisfy strict index, distance, IoU, and strand-direction ordering
        valid_loci = np.flatnonzero(has_pair)
        self.assertGreater(len(valid_loci), 4500)
        self.assertTrue(np.all(kp[valid_loci] >= 0))
        self.assertTrue(np.all(kp[valid_loci] < kd[valid_loci]))
        self.assertTrue(np.all(kd[valid_loci] < n_pas[valid_loci]))
        self.assertTrue(np.all(np.isfinite(dp[valid_loci]) & (dp[valid_loci] >= 0.0) & (dp[valid_loci] <= 250.0)))
        self.assertTrue(np.all(np.isfinite(dd[valid_loci]) & (dd[valid_loci] >= 0.0) & (dd[valid_loci] <= 250.0)))

        t0_mask = tier == 0
        t1_mask = tier == 1
        self.assertTrue(np.all(iou[t0_mask] >= 0.50))
        self.assertTrue(np.all((iou[t1_mask] > 0.0) & (iou[t1_mask] < 0.50)))

        for li in valid_loci:
            li_int = int(li)
            s0, k_len = int(self.h5_slices[li_int, 0]), int(self.h5_slices[li_int, 1])
            coords = self.h5_coords[s0 : s0 + k_len].astype(np.int64)
            pi = int(kp[li_int])
            di = int(kd[li_int])
            sd = str(strands[li_int])
            self.assertGreaterEqual(pi, 0)
            self.assertLess(pi, di)
            self.assertLess(di, k_len)
            if sd == "+":
                self.assertLess(int(coords[pi]), int(coords[di]))
                self.assertLess(int(p38[li_int]), int(d38[li_int]))
            elif sd == "-":
                self.assertGreater(int(coords[pi]), int(coords[di]))
                self.assertGreater(int(p38[li_int]), int(d38[li_int]))
            else:
                self.fail(f"Unexpected strand {sd} at locus {li_int}")
            self.assertAlmostEqual(float(dp[li_int]), float(abs(int(coords[pi]) - int(p38[li_int]))), places=3)
            self.assertAlmostEqual(float(dd[li_int]), float(abs(int(coords[di]) - int(d38[li_int]))), places=3)

    def test_locked_tier_counts_reproduce_p0c_on_chr18_19_and_all_splits(self):
        split = self.sc["locus_split"]
        tier = self.sc["mapping_tier"]
        has_gtex = self.sc["has_gtex_pdui"]
        has_pair = self.sc["has_valid_pair"]

        # Mandatory P0-C exact reproduction on chr18-19 (split == 1)
        m1 = (split == 1) & has_gtex
        self.assertEqual(int(m1.sum()), 630)
        self.assertEqual(int((m1 & (tier == 0)).sum()), 185)
        self.assertEqual(int((m1 & (tier == 1)).sum()), 122)
        self.assertEqual(int((m1 & has_pair).sum()), 307)
        self.assertEqual(int((m1 & (tier == 2)).sum()), 278)
        self.assertEqual(int((m1 & (tier == 3)).sum()), 45)
        self.assertTrue(self.sidecar_meta["p0c_chr18_19_acceptance_check"]["exact_match_passed"])

        # Exact split-0 (chr1-17) and split-2 (chr20-22) tier counts
        m0 = (split == 0) & has_gtex
        self.assertEqual(int(m0.sum()), 7864)
        self.assertEqual(int((m0 & (tier == 0)).sum()), 2536)
        self.assertEqual(int((m0 & (tier == 1)).sum()), 1779)
        self.assertEqual(int((m0 & has_pair).sum()), 4315)
        self.assertEqual(int((m0 & (tier == 2)).sum()), 3099)
        self.assertEqual(int((m0 & (tier == 3)).sum()), 450)

        m2 = (split == 2) & has_gtex
        self.assertEqual(int(m2.sum()), 583)
        self.assertEqual(int((m2 & (tier == 0)).sum()), 158)
        self.assertEqual(int((m2 & (tier == 1)).sum()), 128)
        self.assertEqual(int((m2 & has_pair).sum()), 286)
        self.assertEqual(int((m2 & (tier == 2)).sum()), 252)
        self.assertEqual(int((m2 & (tier == 3)).sum()), 45)

    def test_tissue_governance_checksums_and_seen44_standardization(self):
        att = self.sidecar_meta["zero_leakage_attestation"]
        self.assertTrue(att["filter_before_open_enforced"])
        self.assertEqual(att["n_seen44_zip_members_opened"], 44)
        self.assertEqual(att["n_heldout6_zip_members_skipped"], 6)
        self.assertEqual(att["heldout6_zip_members_opened"], [])
        self.assertFalse(att["heldout6_pdui_columns_read"])

        seen_gtex = {x["gtex_tissue"] for x in att["opened_seen44_zip_members"]}
        held_gtex = {x["gtex_tissue"] for x in att["skipped_heldout6_zip_members"]}
        self.assertEqual(len(seen_gtex), 44)
        self.assertEqual(len(held_gtex), 6)
        self.assertEqual(len(seen_gtex & held_gtex), 0)
        self.assertEqual(held_gtex, set(self.h5_meta["gtex_heldout_6_tissues"]))

        # Verify SHA-256 checksums match actual files on disk
        cs = self.sidecar_meta["input_and_output_sha256"]
        self.assertEqual(cs["hg19ToHg38.over.chain.gz"], sha256_file(RAW_DIR / "hg19ToHg38.over.chain.gz"))
        self.assertEqual(cs["APAatlas_PDUI_polyA_sites.zip"], sha256_file(RAW_DIR / "APAatlas_PDUI_polyA_sites.zip"))
        self.assertEqual(cs["phase2_endogenous_loci.h5"], sha256_file(H5_PATH))
        self.assertEqual(cs["phase2_gtex_matched2pas.npz"], sha256_file(SIDECAR_NPZ_PATH))

        # Tissue indices and 26-organ grouping
        seen_idx = self.sc["gtex_seen44_indices"].astype(np.int64)
        held_idx = self.sc["gtex_heldout6_indices"].astype(np.int64)
        self.assertEqual(sorted(seen_idx.tolist() + held_idx.tolist()), list(range(50)))
        np.testing.assert_array_equal(seen_idx, self.h5_seen_idx)
        org_ids = self.sc["organ_group_ids_seen44"]
        self.assertEqual(len(np.unique(org_ids)), 26)
        gtex50 = list(self.h5_meta["gtex_tissues"])
        seen_organs = [gtex_organ_group(gtex50[int(i)]) for i in seen_idx]
        self.assertEqual(sum(o == "Brain" for o in seen_organs), 12)

        # Seen-44 RBP z-score matrix strict standardization & bit-equivalence with HDF5
        z_mat = self.sc["rbp_z_seen44_std"]
        z_seen = z_mat[seen_idx]
        self.assertTrue(np.isfinite(z_mat).all())
        self.assertLess(float(np.abs(z_seen.mean(axis=0)).max()), 1e-5)
        self.assertLess(float(np.abs(z_seen.std(axis=0) - 1.0).max()), 1e-4)
        np.testing.assert_allclose(z_mat, self.h5_gtex_rbp_z, atol=1e-6)

        z_recomp, _ = compute_seen44_rbp_z(
            TPM_PARQUET_PATH, gtex50, list(self.h5_meta["rbp_126_names"]), seen_idx, held_idx
        )
        np.testing.assert_array_equal(z_mat, z_recomp)

        # Seen-only PolyASite log1p_tpm covariate verification
        log1p_seen = self.sc["log1p_tpm_seen_only"]
        self.assertTrue(np.isfinite(log1p_seen).all())
        self.assertTrue(np.all(log1p_seen >= 0.0))
        recomp_tpm, tpm_audit = compute_seen_only_log1p_tpm(
            n_loci=int(self.h5_meta["n_loci"]),
            ps_obs_locus=self.h5_ps_obs_locus,
            ps_obs_tissue=self.h5_ps_obs_tissue,
            ps_obs_tpm=self.h5_ps_obs_tpm,
            ps_is_heldout=self.h5_ps_is_heldout,
            ps_tissue_names=list(self.h5_meta["ps_tissues"]),
            locus_ensgs=self.sc["ensg_ids"].tolist(),
            locus_symbols=self.sc["gene_symbols"].tolist(),
            locus_split=self.sc["locus_split"],
        )
        np.testing.assert_array_equal(log1p_seen, recomp_tpm)
        # CFHR2 (locus 63) is observed exclusively in held-out Liver and must be 0.0 in seen-only TPM
        self.assertEqual(tpm_audit["n_loci_zero_seen_ps_obs"], 1)
        zero_li = int(tpm_audit["zero_seen_ps_obs_loci"][0]["locus_idx"])
        self.assertEqual(float(log1p_seen[zero_li]), 0.0)

    def test_manual_spot_checks_verified_against_h5_and_sidecar(self):
        spots = self.sidecar_meta["manual_exact_match_spot_checks"]
        plus_5 = spots["plus_strand_5"]
        minus_5 = spots["minus_strand_5"]
        self.assertEqual(len(plus_5), 5)
        self.assertEqual(len(minus_5), 5)

        for expected_strand, group in [("+", plus_5), ("-", minus_5)]:
            for rec in group:
                li = int(rec["locus_idx"])
                self.assertEqual(rec["strand"], expected_strand)
                self.assertTrue(rec["strand_order_verified"])
                self.assertEqual(int(self.sc["mapping_tier"][li]), 0)
                self.assertTrue(bool(self.sc["has_valid_pair"][li]))
                self.assertEqual(str(self.sc["ensg_ids"][li]), rec["ensg"])
                self.assertEqual(str(self.sc["locus_strands"][li]), expected_strand)

                pi = int(self.sc["prox_pas_idx"][li])
                di = int(self.sc["dist_pas_idx"][li])
                self.assertEqual(pi, int(rec["prox_pas_idx"]))
                self.assertEqual(di, int(rec["dist_pas_idx"]))
                self.assertLess(pi, di)

                s0, k_len = int(self.h5_slices[li, 0]), int(self.h5_slices[li, 1])
                coords = self.h5_coords[s0 : s0 + k_len].astype(np.int64)
                self.assertEqual(int(coords[pi]), int(rec["polyasite_prox_coord_hg38"]))
                self.assertEqual(int(coords[di]), int(rec["polyasite_dist_coord_hg38"]))
                if expected_strand == "+":
                    self.assertLess(int(coords[pi]), int(coords[di]))
                    self.assertLess(int(rec["hg38_prox_1based"]), int(rec["hg38_dist_1based"]))
                else:
                    self.assertGreater(int(coords[pi]), int(coords[di]))
                    self.assertGreater(int(rec["hg38_prox_1based"]), int(rec["hg38_dist_1based"]))

    def test_english_only_ascii_code_hygiene(self):
        for rel_path in [
            "data_prep/build_phase2_matched2pas_gtex.py",
            "tests/test_route_c_sidecar.py",
        ]:
            text = (ROOT / rel_path).read_text(encoding="utf-8")
            non_ascii = [(idx + 1, ch) for idx, ch in enumerate(text) if ord(ch) > 127]
            self.assertEqual(non_ascii, [], f"Non-ASCII characters found in {rel_path}: {non_ascii[:10]}")


if __name__ == "__main__":
    unittest.main()
