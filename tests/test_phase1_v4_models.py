"""Unit and invariant tests for Phase 1 v4 models (RBPFoundationEncoder263 & CausalAPAv4)."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from immunoaso.models.rbp_encoder_263 import RBPFoundationEncoder263
from immunoaso.models.causal_apa_v4 import (
    CausalAPAv4,
    N_ZONES,
    compute_causal_apa_v4_loss,
    pool_spatial_zones,
)


class TestPhase1V4Models(unittest.TestCase):
    def test_rbp_encoder_263_shapes_and_intrinsic_assay_invariance(self):
        torch.manual_seed(0)
        model = RBPFoundationEncoder263(n_rbps=263, n_assays=8, d_model=64, seq_len=1024, n_spatial_bins=64)
        model.eval()
        idx = torch.randint(0, 5, (2, 1024))
        # Strict N (code 4) -> [0, 0, 0, 0]
        x = torch.nn.functional.one_hot(idx.clamp(0, 4), num_classes=5)[..., :4].float()
        self.assertTrue(bool(torch.all(x[idx == 4] == 0.0)))

        out = model(x, include_assay_bias=True)
        self.assertEqual(tuple(out["local_logits"].shape), (2, 263))
        self.assertEqual(tuple(out["wide_logits"].shape), (2, 263))
        self.assertEqual(tuple(out["strength_pred"].shape), (2, 263))
        self.assertEqual(tuple(out["spatial_logits"].shape), (2, 263, 64))
        self.assertEqual(tuple(out["assay_bias"].shape), (2, 8))
        self.assertTrue(bool((out["strength_pred"] >= 0.0).all()))

        intr1 = model.extract_intrinsic(x)
        # Perturb assay nuisance head wildly; intrinsic outputs must be bitwise identical
        with torch.no_grad():
            for p in model.head_assay_bias.parameters():
                p.add_(100.0)
        intr2 = model.extract_intrinsic(x)
        for k in ("feat", "p_local", "p_wide", "p_spatial", "strength"):
            self.assertTrue(bool(torch.equal(intr1[k], intr2[k])), f"Assay nuisance leaked into {k}")

    def test_causal_apa_v4_zero_shot_invariance_and_loss_grads(self):
        torch.manual_seed(1)
        n_rbps = 40
        B = 8
        sp = torch.rand(B, 64)
        zones = pool_spatial_zones(sp)
        self.assertEqual(tuple(zones.shape), (B, N_ZONES * 2))

        model = CausalAPAv4(n_rbps_total=n_rbps, esm_dim=64, gene_ctx_dim=40, geom_dim=14, d_rbp=32, d_gene=16)
        esm_all = torch.randn(n_rbps, 64)
        adj = torch.eye(n_rbps)
        rbp_idx = torch.randint(0, n_rbps, (B,))
        gene_ctx = torch.randn(B, 40)
        geom_feat = torch.randn(B, 14)
        target_bind = torch.randn(B, 45)
        has_clip = torch.ones(B)
        wui_nt = torch.rand(B).clamp(0.05, 0.95)

        model.eval()
        out_zs1 = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip, use_seen_residual=False
        )
        # Perturb all seen_residual tables wildly; zero-shot predictions must be bitwise identical
        with torch.no_grad():
            model.seen_prior_bias.weight.fill_(99.0)
            model.seen_map_res.weight.fill_(99.0)
            model.seen_gene_res.weight.fill_(99.0)
        out_zs2 = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip, use_seen_residual=False
        )
        self.assertTrue(bool(torch.equal(out_zs1["mu"], out_zs2["mu"])))
        self.assertTrue(bool(torch.equal(out_zs1["logvar"], out_zs2["logvar"])))

        # Thermodynamic boundary invariant: known_wui_nt + mu must stay strictly inside (0, 1)
        out_anc = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip,
            use_seen_residual=False, known_wui_nt=wui_nt,
        )
        kd_wui = wui_nt + out_anc["mu"]
        self.assertTrue(bool((kd_wui > 0.0).all() and (kd_wui < 1.0).all()))

        # Training pass & loss gradients
        with torch.no_grad():
            model.seen_prior_bias.weight.zero_()
            model.seen_map_res.weight.zero_()
            model.seen_gene_res.weight.zero_()
        model.train()
        out_tr = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip, use_seen_residual=True
        )
        y_true = torch.randn(B).clamp(-0.8, 0.8)
        is_sig = y_true.abs() >= 0.05
        loss, stats = compute_causal_apa_v4_loss(out_tr, y_true, is_sig, model, wui_nt_true=wui_nt)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()))
        self.assertGreater(stats["total"], -10.0)

    def test_causal_apa_v4_2_cohort_scale_invariance_at_inference(self):
        torch.manual_seed(3)
        n_rbps, B = 24, 6
        model = CausalAPAv4(
            n_rbps_total=n_rbps, esm_dim=32, gene_ctx_dim=40, geom_dim=14, d_rbp=16, d_gene=16, n_cohorts=4
        ).eval()
        esm_all = torch.randn(n_rbps, 32)
        adj = torch.eye(n_rbps)
        rbp_idx = torch.randint(0, n_rbps, (B,))
        gene_ctx = torch.randn(B, 40)
        geom_feat = torch.randn(B, 14)
        target_bind = torch.randn(B, 45)
        has_clip = torch.ones(B)

        out_none_1 = model(rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip, cohort_id=None)
        out_c0_1 = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip,
            cohort_id=torch.zeros(B, dtype=torch.long),
        )
        # Perturb cohort_log_scale wildly; cohort_id=None and cohort_id==0 must remain bitwise invariant
        with torch.no_grad():
            model.cohort_log_scale.copy_(torch.tensor([9.0, 0.9, -0.8, 1.1]))
        out_none_2 = model(rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip, cohort_id=None)
        out_c0_2 = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip,
            cohort_id=torch.zeros(B, dtype=torch.long),
        )
        out_c3 = model(
            rbp_idx, esm_all, adj, gene_ctx, geom_feat, target_bind, has_clip,
            cohort_id=torch.full((B,), 3, dtype=torch.long),
        )
        self.assertTrue(bool(torch.equal(out_none_1["mu"], out_none_2["mu"])))
        self.assertTrue(bool(torch.equal(out_c0_1["mu"], out_c0_2["mu"])))
        self.assertTrue(bool(torch.equal(out_none_1["mu"], out_c0_1["mu"])))
        self.assertFalse(bool(torch.equal(out_none_1["mu"], out_c3["mu"])))

    def test_v4_designer_order_audit_design_and_variant_scoring(self):
        from immunoaso import get_paths
        from immunoaso.models.safety_chem import TLR78SafetyScorer
        from immunoaso.pipeline.v4_designer import (
            audit_wetlab_order_table,
            design_steric_asos_from_sequence,
            score_3utr_variant_v4,
        )

        paths = get_paths()
        scorer = TLR78SafetyScorer(paths.tlr78_ckpt)

        # 1. Batch wet-lab order audit (catches 2'-OMe TLR8 hazard & shields to PASS)
        rows = [
            {"name": "IFNAR1_L1", "aso_dna": "GTCTGTGTTCTTCTGGTCCA", "chem_pat": "O" * 20},
            {"name": "CD47_L1", "aso_dna": "ACGTACGTACGTTTAGCAGT", "chem_pat": "M" * 20},
        ]
        audited = audit_wetlab_order_table(rows, scorer, prefer_shield="M", use_5mc=True)
        self.assertEqual(len(audited), 2)
        self.assertTrue(all(r.shielded_gate_pass for r in audited))
        self.assertTrue(all(r.shielded_max_htlr8 < 1.30 for r in audited))
        self.assertTrue(audited[0].is_5p_tlr7_antagonist)

        # 2. Steric-blocking ASO designer on synthetic 1,024-nt PAS window with spatial RBP map
        rng = np.random.default_rng(7)
        seq_1024 = "".join(rng.choice(list("ACGT"), size=1024))
        seq_1024 = seq_1024[:490] + "AATAAA" + seq_1024[496:]
        sp64 = np.zeros((16, 64), dtype=np.float32)
        sp64[:, 30:33] = 0.90
        leads = design_steric_asos_from_sequence(
            seq_1024, scorer, rbp_spatial_64=sp64, rbp_names=[f"RBP{i}" for i in range(16)], top_k=5
        )
        self.assertGreaterEqual(len(leads), 1)
        self.assertTrue(all(ld["passes_hard_safety_gate"] for ld in leads))

        # 3. Variant scoring with RBPFoundationEncoder263
        torch.manual_seed(2)
        enc = RBPFoundationEncoder263(n_rbps=16, n_assays=4, d_model=32, seq_len=1024, n_spatial_bins=64).eval()
        alt_1024 = seq_1024[:490] + "AATGAA" + seq_1024[496:]
        vres = score_3utr_variant_v4(
            seq_1024, alt_1024, rbp_encoder=enc, rbp_names=[f"RBP{i}" for i in range(16)], top_k_rbps=4
        )
        self.assertEqual(vres["n_diffs"], 1)
        self.assertEqual(len(vres["top_gained_rbps"]), 4)
        self.assertEqual(len(vres["top_lost_rbps"]), 4)


if __name__ == "__main__":
    unittest.main()
