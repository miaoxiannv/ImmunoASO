"""Phase 0 foundational regression tests:
1. PMC13043311 (Nature Immunology 2026) chemistry-aware TLR7/8/9 hard gate + sugar-shield rescue + matched NT control.
2. ASO operator duplex single-stranded accessibility guard (bound_mask -> 0.0 at theta=1.0).
3. Kim et al. (Nature 2023) clinical nuclear pre-mRNA off-target scanning (end-trimmed cores + G-U wobble + clinical refs).
4. Pure ASCII hygiene and zero N->A silent corruption in RBP trainer.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from immunoaso import get_paths
from immunoaso.models.aso_operator import compute_effective_ssrna_accessibility
from immunoaso.models.safety_chem import (
    MAX_LNA_FRACTION,
    TLR8_HARD_CUTOFF,
    TLR78SafetyScorer,
    format_synthesis_notation,
)
from immunoaso.pipeline.offtarget import (
    CLINICAL_REFERENCE_ASOS,
    aso_to_target_sense,
    classify_nuclear_feature_header,
    count_mismatches_and_gu_wobbles,
    evaluate_offtarget_duplex_ddg,
    generate_end_trimmed_cores,
    scan_nuclear_offtargets_clinical,
)


class TestPhase0SafetyChemistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = get_paths()
        cls.scorer = TLR78SafetyScorer(paths.tlr78_ckpt)

    def test_chemistry_differentiation_2ome_vs_2moe_lna(self):
        # CAAACAGGTGTATGCATT contains AGG (mA*mG*mG = 2.596x hTLR8 in 2'-OMe)
        seq = "CAAACAGGTGTATGCATT"
        rep_ome = self.scorer.score_aso(seq, chem_pat="O" * len(seq))
        rep_moe = self.scorer.score_aso(seq, chem_pat="M" * len(seq))
        rep_lna = self.scorer.score_aso(seq, chem_pat="O" * 5 + "OLO" + "O" * (len(seq) - 8))

        self.assertTrue(rep_ome.is_tlr8_hazard)
        self.assertFalse(rep_ome.passes_hard_safety_gate)
        self.assertGreaterEqual(rep_ome.max_htlr8, 2.50)

        # Bulky 2'-MOE or LNA steric shield rescues TLR8 potentiation (<1.30x) while exposing raw 2'-OMe risk
        self.assertLess(rep_moe.max_htlr8, TLR8_HARD_CUTOFF)
        self.assertFalse(rep_moe.is_tlr8_hazard)
        self.assertGreaterEqual(rep_moe.raw_2ome_max_htlr8, 2.50)
        self.assertLess(rep_lna.max_htlr8, rep_ome.max_htlr8)

    def test_sugar_shield_optimizer_and_matched_nt_control(self):
        seq = "TCTCGGAACGTAGGTCGA"  # Contains CGG (2.88x), AGG (2.60x), UCG (2.84x)
        pat, before, after = self.scorer.optimize_sugar_shield(seq, prefer="M", use_5mc=True)
        self.assertTrue(before.is_tlr8_hazard)
        self.assertFalse(after.is_tlr8_hazard)
        self.assertTrue(after.passes_hard_safety_gate)
        self.assertLess(after.max_htlr8, TLR8_HARD_CUTOFF)
        self.assertLessEqual(after.lna_fraction, MAX_LNA_FRACTION)
        self.assertIn("5mC", after.synthesis_notation)

        # Also test LNA-preferred shielding respects LNA ceiling and avoids LLL stretches
        pat_l, _, after_l = self.scorer.optimize_sugar_shield(seq, prefer="L", use_5mc=True)
        self.assertFalse(after_l.is_tlr8_hazard)
        self.assertNotIn("LLL", pat_l)
        self.assertLessEqual(after_l.lna_fraction, MAX_LNA_FRACTION)

        # Matched NT control preserves exact 5'-3mer, base composition, and chemistry
        nt_seq, nt_rep = self.scorer.design_matched_nt_control(seq, pat, use_5mc=True)
        self.assertEqual(nt_seq[:3], seq[:3])
        self.assertEqual(sorted(nt_seq), sorted(seq))
        self.assertEqual(nt_rep.chem_pat, pat)
        self.assertTrue(nt_rep.passes_hard_safety_gate)

    def test_5p_tlr7_antagonist_confounder_and_mouse_divergence(self):
        # 5'-mG*mU*mC has hTLR7=0.021 (98% human antagonism) vs mTLR7=0.835 (PMC13043311)
        seq = "GTCAATCATCATCATCAT"
        rep = self.scorer.score_aso(seq, chem_pat="O" * len(seq))
        self.assertTrue(rep.is_5p_tlr7_antagonist_confounder)
        self.assertLess(rep.five_prime_htlr7, 0.10)
        self.assertIsNotNone(rep.five_prime_mtlr7)
        self.assertTrue(rep.is_human_mouse_tlr7_divergent)

    def test_hard_safety_gates_poly_dt_g4_cpg_lna(self):
        rep_dt = self.scorer.score_aso("TTTTTTTTAACCGGCCAA", chem_pat="d" * 10 + "M" * 8)
        self.assertTrue(rep_dt.is_poly_dt_tlr8_hazard)
        self.assertFalse(rep_dt.passes_hard_safety_gate)

        rep_g4 = self.scorer.score_aso("AAAAGGGGAAAACCCTTA", chem_pat="M" * 18)
        self.assertTrue(rep_g4.has_g_quadruplex)
        self.assertFalse(rep_g4.passes_hard_safety_gate)

        rep_cpg = self.scorer.score_aso("AAACGAAACCCTTTAAAT", chem_pat="M" * 18, use_5mc=False)
        self.assertEqual(rep_cpg.unmethylated_cpg_count, 1)
        self.assertFalse(rep_cpg.passes_hard_safety_gate)

        rep_lna_hi = self.scorer.score_aso("AAACCCTTTAAACCCTTT", chem_pat="L" * 10 + "M" * 8)
        self.assertFalse(rep_lna_hi.passes_hard_safety_gate)

        note = format_synthesis_notation("ACGT", "OMLd", use_5mc=True, backbone="PS")
        self.assertEqual(note, "mA*moe5mC*+G*dT")


class TestPhase0DuplexAccessibilityGuard(unittest.TestCase):
    def test_bound_arms_forced_zero_at_full_occupancy(self):
        p_wt = np.array([0.4, 0.6, 0.7, 0.8, 0.5, 0.3], dtype=np.float64)
        # Simulate ViennaRNA hc_add_up forcing bound_mask [2:4] to 1.0 and altering flanks
        p_con = np.array([0.8, 0.9, 1.0, 1.0, 0.2, 0.1], dtype=np.float64)
        bmask = np.array([False, False, True, True, False, False])

        acc_1 = compute_effective_ssrna_accessibility(p_wt, p_con, bmask, theta_thermo=1.0)
        np.testing.assert_allclose(acc_1[bmask], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(acc_1[~bmask], p_con[~bmask], atol=1e-12)

        acc_0 = compute_effective_ssrna_accessibility(p_wt, p_con, bmask, theta_thermo=0.0)
        np.testing.assert_allclose(acc_0, p_wt, atol=1e-12)

        acc_half = compute_effective_ssrna_accessibility(p_wt, p_con, bmask, theta_thermo=0.5)
        np.testing.assert_allclose(acc_half[bmask], 0.5 * p_wt[bmask], atol=1e-12)
        self.assertTrue(np.all(acc_half[bmask] < p_wt[bmask]))


class TestPhase0NuclearOffTarget(unittest.TestCase):
    def test_end_trimmed_core_and_consequence_weighting(self):
        aso = "GTGTATGCATTTATTCCT"  # 18 nt
        cores = generate_end_trimmed_cores(aso, core_len=14, max_trim_total=6)
        self.assertEqual(len(cores), 5)  # 18 - 14 + 1
        self.assertTrue(all(len(c) == 14 for c in cores))

        # Construct off-target carrying exact 14-mer core match but 4 terminal mismatches (so full 0/1/2mm == 0)
        core_sense = aso_to_target_sense(cores[2])
        flanked_core_hit = "AAAA" + core_sense + "CCCC"
        exact_sense = aso_to_target_sense(aso)

        with tempfile.TemporaryDirectory() as td:
            fa = Path(td) / "nuclear_premRNA.fa"
            fa.write_text(
                f">tx_target GENE_SYMBOL:TARGET_SELF EXON\n{exact_sense}\n"
                f">tx_sj SPLICE_JUNCTION_OTHER\n{flanked_core_hit}\n"
                f">tx_intron INTRON_5KB_OTHER\n{exact_sense}\n",
                encoding="ascii",
            )
            reps, n_tx, _ = scan_nuclear_offtargets_clinical(
                [aso], fa, exclude_substrings=["TARGET_SELF"], core_len=14
            )
            self.assertEqual(n_tx, 2)
            r = reps[0]
            self.assertEqual(r.full_0mm, 1)  # intronic 0mm hit
            self.assertEqual(r.feature_0mm_counts.get("INTRON_5KB"), 1)
            self.assertGreaterEqual(r.core_0mm_max, 2)  # hits both tx_sj core and tx_intron
            self.assertEqual(r.clinical_risk_tier, "HIGH")
            self.assertFalse(r.passes_nuclear_specificity_gate)

    def test_gu_wobble_and_ddg_and_clinical_refs(self):
        self.assertIn("nusinersen", CLINICAL_REFERENCE_ASOS)
        self.assertIn("milasen", CLINICAL_REFERENCE_ASOS)
        self.assertEqual(classify_nuclear_feature_header(">chr1 SPLICE_DONOR"), "SPLICE_JUNCTION")
        self.assertEqual(classify_nuclear_feature_header(">chr1 PAS_250NT"), "PAS_250NT")

        aso = "GTGTATGCATTTATTCCT"
        on_sense = aso_to_target_sense(aso)
        # Replace one C->T in target sense pairing with ASO G -> G-U wobble!
        g_idx = aso.index("G")
        t_pos = len(aso) - 1 - g_idx
        self.assertEqual(on_sense[t_pos], "C")
        gu_sense = on_sense[:t_pos] + "T" + on_sense[t_pos + 1 :]
        wc_mm, gu_wob, non_wob = count_mismatches_and_gu_wobbles(aso, gu_sense)
        self.assertEqual((wc_mm, gu_wob, non_wob), (1, 1, 0))

        dg_on, dg_off, ddg, n_gu = evaluate_offtarget_duplex_ddg(aso, gu_sense)
        self.assertLess(dg_on, -15.0)
        self.assertEqual(n_gu, 1)
        self.assertGreaterEqual(ddg, 0.0)


class TestPhase0Hygiene(unittest.TestCase):
    def test_no_silent_n_to_a_corruption_in_rbp_trainer(self):
        p = Path(__file__).resolve().parent.parent / "train" / "v2_production" / "train_v3_rbp126_1024nt.py"
        txt = p.read_text(encoding="utf-8")
        self.assertNotIn("arr[arr > 3] = 0", txt)
        self.assertIn("clamp(0, 4), 5)[:, :4]", txt)

    def test_modified_phase0_files_strictly_ascii(self):
        root = Path(__file__).resolve().parent.parent
        for rel in [
            "immunoaso/models/safety_chem.py",
            "immunoaso/pipeline/offtarget.py",
            "immunoaso/models/aso_operator.py",
            "immunoaso/cli.py",
            "immunoaso/config.py",
            "tests/test_phase0_foundations.py",
        ]:
            raw = (root / rel).read_bytes()
            try:
                raw.decode("ascii")
            except UnicodeDecodeError as exc:
                self.fail(f"Non-ASCII byte in {rel}: {exc}")


if __name__ == "__main__":
    unittest.main()
