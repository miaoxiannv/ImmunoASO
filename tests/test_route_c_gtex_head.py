"""Verification and regression test suite for Route C GTExLowRankHead and unified checkpoint."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from immunoaso.models.causal_apa_v2 import (
    GTEX_ALL_FEATURE_SPEC,
    GTEX_LOWRANK_FEATURE_VERSION,
    GTEX_PAIR_FEATURE_SPEC,
    GTExLowRankHead,
    ImmunoASOUnified,
    build_gtex_all_locus_features,
    build_gtex_pair_features,
    load_unified_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
BACKUP_CKPT_PATH = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt.bak_pre_route_ac"
SIDECAR_NPZ_PATH = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_gtex_matched2pas.npz"
TPM_PARQUET_PATH = ROOT / "data" / "causal_v2" / "pillar2_multitissue" / "gtex_v10_126rbp_tpm.parquet"
EVAL_JSON_PATH = ROOT / "results" / "route_c_gtex_lowrank_eval.json"


class TestGTExLowRankHeadUnit(unittest.TestCase):
    """Unit tests for feature builders, head parameterization, and strict checkpoint migration."""

    def test_feature_builders_shapes_and_antisymmetry(self):
        torch.manual_seed(42)
        n_loci, k_max = 6, 4
        valid_mask = torch.tensor(
            [
                [1, 1, 1, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ],
            dtype=torch.float32,
        )
        wui_weights = torch.tensor(
            [
                [0.0, 0.4, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.2, 0.7, 1.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.5, 1.0, 0.0],
                [0.0, 0.3, 0.6, 1.0],
            ],
            dtype=torch.float32,
        )
        rbp_loc = torch.randn(n_loci, k_max, 126, dtype=torch.float32)
        rbp_wid = torch.randn(n_loci, k_max, 126, dtype=torch.float32)
        bio = torch.randn(n_loci, k_max, 8, dtype=torch.float32)
        f_cis = torch.randn(n_loci, k_max, dtype=torch.float32)
        pas_coords = torch.tensor(
            [
                [1000, 1500, 2200, 0],
                [5000, 4000, 0, 0],
                [100, 300, 800, 1200],
                [9000, 7500, 0, 0],
                [200, 600, 1000, 0],
                [8000, 7000, 6500, 5000],
            ],
            dtype=torch.int64,
        )

        x_all = build_gtex_all_locus_features(
            f_cis=f_cis,
            bio=bio,
            rbp_loc=rbp_loc,
            rbp_wid=rbp_wid,
            pas_coords=pas_coords,
            wui_weights=wui_weights,
            valid_mask=valid_mask,
        )
        self.assertEqual(tuple(x_all.shape), (n_loci, 263))
        self.assertEqual(x_all.dtype, torch.float32)
        self.assertTrue(torch.isfinite(x_all).all().item())
        self.assertEqual(sum(int(spec.split(":")[1]) for spec in GTEX_ALL_FEATURE_SPEC), 263)

        prox_idx = torch.tensor([0, 0, 1, 0, 0, 1], dtype=torch.long)
        dist_idx = torch.tensor([2, 1, 3, 1, 2, 3], dtype=torch.long)
        x_pair = build_gtex_pair_features(
            f_cis=f_cis,
            bio=bio,
            rbp_loc=rbp_loc,
            rbp_wid=rbp_wid,
            pas_coords=pas_coords,
            wui_weights=wui_weights,
            prox_pas_idx=prox_idx,
            dist_pas_idx=dist_idx,
        )
        self.assertEqual(tuple(x_pair.shape), (n_loci, 264))
        self.assertEqual(x_pair.dtype, torch.float32)
        self.assertTrue(torch.isfinite(x_pair).all().item())
        self.assertEqual(sum(int(spec.split(":")[1]) for spec in GTEX_PAIR_FEATURE_SPEC), 264)

        # Reversed indices (prox >= dist) must be cleanly zeroed by the safety guard
        x_pair_invalid = build_gtex_pair_features(
            f_cis=f_cis,
            bio=bio,
            rbp_loc=rbp_loc,
            rbp_wid=rbp_wid,
            pas_coords=pas_coords,
            wui_weights=wui_weights,
            prox_pas_idx=dist_idx,
            dist_pas_idx=prox_idx,
        )
        self.assertEqual(float(x_pair_invalid.abs().max().item()), 0.0)

        # Swapping PAS content at (prox_idx, dist_idx) while keeping prox_idx < dist_idx
        # must negate directional differences (rloc, rwid, bio, f_cis) and preserve log1p(dist_bp)
        ar = torch.arange(n_loci, dtype=torch.long)
        f_cis_sw = f_cis.clone()
        bio_sw = bio.clone()
        rloc_sw = rbp_loc.clone()
        rwid_sw = rbp_wid.clone()
        coords_sw = pas_coords.clone()
        f_cis_sw[ar, prox_idx], f_cis_sw[ar, dist_idx] = f_cis[ar, dist_idx], f_cis[ar, prox_idx]
        bio_sw[ar, prox_idx], bio_sw[ar, dist_idx] = bio[ar, dist_idx], bio[ar, prox_idx]
        rloc_sw[ar, prox_idx], rloc_sw[ar, dist_idx] = rbp_loc[ar, dist_idx], rbp_loc[ar, prox_idx]
        rwid_sw[ar, prox_idx], rwid_sw[ar, dist_idx] = rbp_wid[ar, dist_idx], rbp_wid[ar, prox_idx]
        coords_sw[ar, prox_idx], coords_sw[ar, dist_idx] = pas_coords[ar, dist_idx], pas_coords[ar, prox_idx]

        x_pair_sw = build_gtex_pair_features(
            f_cis=f_cis_sw,
            bio=bio_sw,
            rbp_loc=rloc_sw,
            rbp_wid=rwid_sw,
            pas_coords=coords_sw,
            wui_weights=wui_weights,
            prox_pas_idx=prox_idx,
            dist_pas_idx=dist_idx,
        )
        torch.testing.assert_close(x_pair[:, :260], -x_pair_sw[:, :260], atol=1e-6, rtol=0.0)
        torch.testing.assert_close(x_pair[:, 263], -x_pair_sw[:, 263], atol=1e-6, rtol=0.0)
        torch.testing.assert_close(x_pair[:, 262], x_pair_sw[:, 262], atol=1e-6, rtol=0.0)

    def test_checkpoint_migration_helper_strict_rules(self):
        cfg = {
            "cis_config": {"channels": 16, "dilations": (1, 2), "n_libraries": 12},
            "n_rbps": 126,
            "n_gtex_tissues": 50,
            "d_geo": 32,
            "n_geo_layers": 1,
            "n_heads": 2,
            "geo_uses_rbp": True,
            "gtex_lowrank_config": {"rank_all": 2, "rank_pair": 2},
        }
        model = ImmunoASOUnified(**cfg).eval()
        full_sd = {k: v.clone() for k, v in model.state_dict().items()}

        # 1. Full state_dict loads cleanly with strict rules
        with mock.patch("immunoaso.models.causal_apa_v2.torch.load") as mload:
            mload.return_value = {"config": cfg, "model_state_dict": full_sd}
            ckpt_ret = load_unified_checkpoint(model, "dummy.pt", allow_legacy_gtex_head_migration=False)
            self.assertIn("model_state_dict", ckpt_ret)

        # 2. Legacy state_dict missing ONLY gtex_lowrank_head.*
        legacy_sd = {k: v for k, v in full_sd.items() if not k.startswith("gtex_lowrank_head.")}
        with mock.patch("immunoaso.models.causal_apa_v2.torch.load") as mload:
            mload.return_value = {"config": cfg, "model_state_dict": legacy_sd}
            with self.assertRaises(RuntimeError):
                load_unified_checkpoint(model, "dummy.pt", allow_legacy_gtex_head_migration=False)
            ckpt_ret = load_unified_checkpoint(model, "dummy.pt", allow_legacy_gtex_head_migration=True)
            self.assertIn("model_state_dict", ckpt_ret)

        # 3. Missing a non-gtex_lowrank_head key MUST fail even when migration=True
        broken_sd = dict(legacy_sd)
        non_head_key = next(k for k in broken_sd if k.startswith("cis_encoder."))
        del broken_sd[non_head_key]
        with mock.patch("immunoaso.models.causal_apa_v2.torch.load") as mload:
            mload.return_value = {"config": cfg, "model_state_dict": broken_sd}
            with self.assertRaises(RuntimeError):
                load_unified_checkpoint(model, "dummy.pt", allow_legacy_gtex_head_migration=True)

        # 4. Any unexpected key MUST fail even when migration=True
        extra_sd = dict(full_sd)
        extra_sd["unexpected.weight"] = torch.zeros(1)
        with mock.patch("immunoaso.models.causal_apa_v2.torch.load") as mload:
            mload.return_value = {"config": cfg, "model_state_dict": extra_sd}
            with self.assertRaises(RuntimeError):
                load_unified_checkpoint(model, "dummy.pt", allow_legacy_gtex_head_migration=True)


class TestRouteCUpgradedCheckpoint(unittest.TestCase):
    """Integration tests on the upgraded single checkpoint and Route C eval artifact."""

    @classmethod
    def setUpClass(cls):
        if not CKPT_PATH.exists():
            raise unittest.SkipTest(f"Upgraded checkpoint missing: {CKPT_PATH}")
        cls.ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        cls.model = ImmunoASOUnified(**cls.ckpt["config"]).float().eval()
        cls.loaded_ckpt = load_unified_checkpoint(
            cls.model,
            CKPT_PATH,
            map_location="cpu",
            allow_legacy_gtex_head_migration=False,
        )

    def test_strict_load_and_fitted_metadata(self):
        self.assertIn("model_state_dict", self.loaded_ckpt)
        self.assertIn("gtex_lowrank_config", self.ckpt["config"])

        # Also verify raw torch load_state_dict(..., strict=True)
        fresh = ImmunoASOUnified(**self.ckpt["config"]).float().eval()
        fresh.load_state_dict(self.ckpt["model_state_dict"], strict=True)

        head = self.model.gtex_lowrank_head
        self.assertIsInstance(head, GTExLowRankHead)
        self.assertTrue(bool(head.is_fitted.item()))
        self.assertEqual(int(head.feature_schema_version.item()), GTEX_LOWRANK_FEATURE_VERSION)
        for name, tensor in head.state_dict().items():
            if tensor.is_floating_point():
                self.assertTrue(torch.isfinite(tensor).all().item(), f"Non-finite head tensor: {name}")
        self.assertGreater(float(head.V_all.abs().max().item()), 0.0)
        self.assertGreater(float(head.U_all.abs().max().item()), 0.0)
        self.assertGreater(float(head.V_pair.abs().max().item()), 0.0)
        self.assertGreater(float(head.U_pair.abs().max().item()), 0.0)

    def test_zero_tissue_id_dependency_and_standardization_parity(self):
        if not (SIDECAR_NPZ_PATH.exists() and TPM_PARQUET_PATH.exists()):
            self.skipTest("Sidecar or GTEx TPM parquet missing")

        sc = np.load(SIDECAR_NPZ_PATH, allow_pickle=False)
        seen44 = sc["gtex_seen44_indices"].astype(np.int64)
        heldout6 = sc["gtex_heldout6_indices"].astype(np.int64)
        rbp_z_seen44_std = sc["rbp_z_seen44_std"].astype(np.float32)

        tpm_df = pd.read_parquet(TPM_PARQUET_PATH)
        log_tpm = np.log2(np.maximum(tpm_df.to_numpy(dtype=np.float32), 0.0) + 1.0)

        # Verify head standardization buffers strictly match seen-44 tissues (zero held-out leakage)
        ref_mu = log_tpm[seen44].mean(axis=0)
        ref_sd = np.maximum(log_tpm[seen44].std(axis=0), 1e-6)
        np.testing.assert_allclose(
            self.model.gtex_lowrank_head.rbp_z_mean.detach().cpu().numpy(),
            ref_mu,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            self.model.gtex_lowrank_head.rbp_z_std.detach().cpu().numpy(),
            ref_sd,
            atol=1e-5,
        )

        # Verify:
        # (a) raw log2(TPM+1) matches pre-standardized rbp_z_seen44_std
        # (b) permuting tissues permutes outputs identically (zero tissue-ID lookup)
        rng = np.random.default_rng(1234)
        x_all = torch.from_numpy(rng.normal(size=(8, 263)).astype(np.float32))
        x_pair = torch.from_numpy(rng.normal(size=(8, 264)).astype(np.float32))
        has_pair = torch.tensor([True, False, True, True, False, True, False, True], dtype=torch.bool)

        raw_h6 = torch.from_numpy(log_tpm[heldout6])
        std_h6 = torch.from_numpy(rbp_z_seen44_std[heldout6])

        with torch.no_grad():
            pred_raw = self.model.predict_gtex_pdui(
                rbp_expr=raw_h6,
                x_all=x_all,
                x_pair=x_pair,
                has_valid_pair=has_pair,
                route="hybrid",
                input_is_standardized=False,
            )["pdui"]
            pred_std = self.model.predict_gtex_pdui(
                rbp_expr=std_h6,
                x_all=x_all,
                x_pair=x_pair,
                has_valid_pair=has_pair,
                route="hybrid",
                input_is_standardized=True,
            )["pdui"]
            self.assertEqual(tuple(pred_raw.shape), (8, len(heldout6)))
            self.assertLess(float((pred_raw - pred_std).abs().max().item()), 1e-5)

            perm = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long)
            pred_perm = self.model.predict_gtex_pdui(
                rbp_expr=raw_h6[perm],
                x_all=x_all,
                x_pair=x_pair,
                has_valid_pair=has_pair,
                route="hybrid",
                input_is_standardized=False,
            )["pdui"]
            self.assertLess(float((pred_perm - pred_raw[:, perm]).abs().max().item()), 1e-6)

            # mean_only must produce gene-constant tissue diffs; low-rank must have gene-specific spread
            pred_mean = self.model.predict_gtex_pdui(
                rbp_expr=raw_h6,
                x_all=x_all,
                route="mean_only",
                input_is_standardized=False,
            )["pdui"]
            diff_mean = pred_mean[:, 0] - pred_mean[:, 3]
            self.assertLess(float(diff_mean.std(unbiased=False).item()), 1e-6)

            diff_hyb = pred_raw[:, 0] - pred_raw[:, 3]
            self.assertGreater(float(diff_hyb.std(unbiased=False).item()), 1e-4)

            # Cold-start reproducibility
            fresh = ImmunoASOUnified(**self.ckpt["config"]).float().eval()
            fresh.load_state_dict(self.ckpt["model_state_dict"], strict=True)
            pred_reload = fresh.predict_gtex_pdui(
                rbp_expr=raw_h6,
                x_all=x_all,
                x_pair=x_pair,
                has_valid_pair=has_pair,
                route="hybrid",
                input_is_standardized=False,
            )["pdui"]
            self.assertEqual(float((pred_reload - pred_raw).abs().max().item()), 0.0)

    def test_bit_for_bit_parity_against_pre_route_ac_backup(self):
        if not BACKUP_CKPT_PATH.exists():
            self.skipTest(f"Pre-upgrade backup not present locally: {BACKUP_CKPT_PATH}")

        bak = torch.load(BACKUP_CKPT_PATH, map_location="cpu", weights_only=False)
        bak_sd = bak["model_state_dict"]
        new_sd = self.ckpt["model_state_dict"]

        max_diff = 0.0
        for key, old_t in bak_sd.items():
            self.assertIn(key, new_sd, f"Pre-existing key dropped: {key}")
            new_t = new_sd[key]
            self.assertEqual(old_t.shape, new_t.shape, f"Shape changed for {key}")
            diff = float((old_t.float() - new_t.float()).abs().max().item()) if old_t.numel() > 0 else 0.0
            if diff > max_diff:
                max_diff = diff
        self.assertEqual(max_diff, 0.0, f"Pre-existing weights drifted: max_abs_diff={max_diff}")

        # Verify forward-pass parity on all legacy methods
        bak_model = ImmunoASOUnified(**bak["config"]).float().eval()
        load_unified_checkpoint(
            bak_model,
            BACKUP_CKPT_PATH,
            map_location="cpu",
            allow_legacy_gtex_head_migration=True,
        )

        torch.manual_seed(7)
        seq205 = torch.zeros(3, 4, 205, dtype=torch.float32)
        seq205[:, 0, :] = 1.0
        f_cis = torch.randn(2, 4, dtype=torch.float32)
        f_cis_band = torch.randn(2, 4, dtype=torch.float32)
        pas_geo = torch.randn(2, 4, 9, dtype=torch.float32)
        pas_bio = torch.randn(2, 4, 8, dtype=torch.float32)
        pas_rloc = torch.randn(2, 4, 126, dtype=torch.float32)
        pas_rwid = torch.randn(2, 4, 126, dtype=torch.float32)
        pas_coords = torch.tensor([[1000, 1400, 2000, 0], [500, 900, 1400, 2100]], dtype=torch.long)
        pas_mask = torch.tensor([[True, True, True, False], [True, True, True, True]], dtype=torch.bool)
        wui_w = torch.tensor([[0.0, 0.4, 1.0, 0.0], [0.0, 0.25, 0.56, 1.0]], dtype=torch.float32)
        rbp_z = torch.randn(6, 126, dtype=torch.float32)

        with torch.no_grad():
            o1_new, c1_new = self.model.encode_cis_205(seq205)
            o1_old, c1_old = bak_model.encode_cis_205(seq205)
            self.assertEqual(float((o1_new - o1_old).abs().max().item()), 0.0)
            self.assertEqual(float((c1_new - c1_old).abs().max().item()), 0.0)

            b_new = self.model.compute_locus_base_terms(
                f_cis, f_cis_band, pas_geo, pas_bio,
                h_1kb=None, rbp_loc=pas_rloc, rbp_wid=pas_rwid,
                pas_coords=pas_coords, valid_mask=pas_mask,
            )
            b_old = bak_model.compute_locus_base_terms(
                f_cis, f_cis_band, pas_geo, pas_bio,
                h_1kb=None, rbp_loc=pas_rloc, rbp_wid=pas_rwid,
                pas_coords=pas_coords, valid_mask=pas_mask,
            )
            for k in b_old:
                self.assertEqual(float((b_new[k] - b_old[k]).abs().max().item()), 0.0)

            a_new = self.model.get_gtex_activity(rbp_z, use_delta=False)
            a_old = bak_model.get_gtex_activity(rbp_z, use_delta=False)
            for tn, to in zip(a_new, a_old):
                self.assertEqual(float((tn - to).abs().max().item()), 0.0)

            kd_new = self.model.predict_eclip_kd(
                b_new, pas_rloc, pas_rwid, pas_mask, wui_w,
                torch.tensor([0, 5], dtype=torch.long),
                torch.tensor([0, 1], dtype=torch.long),
            )
            kd_old = bak_model.predict_eclip_kd(
                b_old, pas_rloc, pas_rwid, pas_mask, wui_w,
                torch.tensor([0, 5], dtype=torch.long),
                torch.tensor([0, 1], dtype=torch.long),
            )
            for k in kd_old:
                self.assertEqual(float((kd_new[k] - kd_old[k]).abs().max().item()), 0.0)

            cpa_new = self.model.predict_cpa_kd(
                b_new, f_cis, f_cis_band, pas_bio, pas_rloc, pas_rwid, pas_mask, wui_w,
                torch.tensor([0, 3], dtype=torch.long),
                torch.tensor([0, 2], dtype=torch.long),
            )
            cpa_old = bak_model.predict_cpa_kd(
                b_old, f_cis, f_cis_band, pas_bio, pas_rloc, pas_rwid, pas_mask, wui_w,
                torch.tensor([0, 3], dtype=torch.long),
                torch.tensor([0, 2], dtype=torch.long),
            )
            for k in cpa_old:
                self.assertEqual(float((cpa_new[k] - cpa_old[k]).abs().max().item()), 0.0)

    def test_route_c_eval_artifact_schema_and_hygiene(self):
        if not EVAL_JSON_PATH.exists():
            self.skipTest(f"Route C eval JSON not present yet: {EVAL_JSON_PATH}")

        raw_text = EVAL_JSON_PATH.read_text(encoding="utf-8")
        # Strict RFC-8259 check: reject NaN/Infinity tokens
        data = json.loads(
            raw_text,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-JSON constant: {x}")),
        )
        self.assertIn("dev_chr18_19_26organ_loo_ablation", data)
        self.assertIn("locked_config_from_chr18_19_dev", data)
        self.assertIn("meta", data)
        self.assertEqual(float(data["meta"]["frozen_backbone_max_abs_diff"]), 0.0)
        self.assertIn("heldout_chr20_22_6tissues_oneshot", data)

        h6 = data["heldout_chr20_22_6tissues_oneshot"]
        for stratum in ("ALL", "both_matched", "exact_match"):
            self.assertIn(stratum, h6)
            models = h6[stratum]["models"]
            self.assertIn("route_c_hybrid", models)
            self.assertIn("route_c_all_path", models)
            self.assertIn("expr_ridge_mean_only", models)
            self.assertIn("legacy_get_gtex_activity", models)
            if stratum in ("both_matched", "exact_match"):
                self.assertIn("route_c_pair_path", models)
            for method_key, mdict in models.items():
                self.assertEqual(len(mdict["per_pair_15"]), 15, f"{stratum}/{method_key} missing pairs")
                self.assertTrue(math.isfinite(float(mdict["demeaned_6heldout_rho"])))
                self.assertTrue(math.isfinite(float(mdict["double_centered_6heldout_r"])))
            # Verify held-out Route C hybrid beats both mean-only and legacy on residual rho
            hyb_rho = float(models["route_c_hybrid"]["all_15_pairs"]["mean_residual_rho"])
            leg_rho = float(models["legacy_get_gtex_activity"]["all_15_pairs"]["mean_residual_rho"])
            self.assertGreater(hyb_rho, 0.10)
            self.assertGreater(hyb_rho, leg_rho)

        # Verify ASCII-only English hygiene on Route C code files
        for rel in (
            "train/causal_v2/train_gtex_lowrank_head.py",
            "tests/test_route_c_gtex_head.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            non_ascii = [ch for ch in src if ord(ch) > 127]
            self.assertEqual(non_ascii, [], f"Non-ASCII characters found in {rel}: {non_ascii[:10]}")


if __name__ == "__main__":
    unittest.main()
