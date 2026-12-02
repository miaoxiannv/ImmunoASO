"""Unit and numerical-equivalence tests for immunoaso Python + C++17 core."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from immunoaso import (
    chem_feat_batch_105,
    get_paths,
    has_cpp_accel,
    nsga2_rank_crowding,
    scan_offtargets_2bit,
    tlr78_3mer_feat_batch,
)
from immunoaso.models import (
    RBPFoundationEncoder1024,
    TLR78SafetyScorer,
    V3RBP126GeneAPA1024,
)
from immunoaso.pipeline import scan_fasta_offtargets


class TestCppEquivalence(unittest.TestCase):
    def test_cpp_loaded(self):
        self.assertTrue(has_cpp_accel(), "Expected compiled C++17 core library to be loaded")

    def test_offtarget_equivalence(self):
        rng = np.random.default_rng(123)
        bases = np.array(list("ACGT"))
        queries = ["".join(rng.choice(bases, 18)) for _ in range(8)]
        # Inject exact 0mm, 1mm, 2mm hits intentionally
        q0 = queries[0]
        q0_1mm = ("A" if q0[0] != "A" else "C") + q0[1:]
        q0_2mm = ("A" if q0[0] != "A" else "C") + ("A" if q0[1] != "A" else "C") + q0[2:]
        txs = [
            ("NNNN" + q0 + "GGGG" + q0_1mm + "CCCC" + q0_2mm + "AAAA").encode("ascii"),
            "".join(rng.choice(bases, 1000)).encode("ascii"),
        ]
        c_py = scan_offtargets_2bit(queries, txs, use_cpp=False)
        c_cpp = scan_offtargets_2bit(queries, txs, use_cpp=True)
        np.testing.assert_array_equal(c_py, c_cpp)
        self.assertGreaterEqual(c_cpp[0, 0], 1)
        self.assertGreaterEqual(c_cpp[0, 1], 1)
        self.assertGreaterEqual(c_cpp[0, 2], 1)

    def test_nsga2_equivalence(self):
        rng = np.random.default_rng(7)
        objs = rng.random((120, 4), dtype=np.float32)
        r_py, c_py, _ = nsga2_rank_crowding(objs, use_cpp=False)
        r_cpp, c_cpp, _ = nsga2_rank_crowding(objs, use_cpp=True)
        np.testing.assert_array_equal(r_py, r_cpp)
        np.testing.assert_allclose(c_py, c_cpp, rtol=1e-4, atol=1e-4)

    def test_chem_feat_equivalence(self):
        rng = np.random.default_rng(9)
        bases = np.array(list("ACGT"))
        chems_p = np.array(list("dCLMOA"))
        seqs = ["".join(rng.choice(bases, 18)) for _ in range(100)]
        chems = ["".join(rng.choice(chems_p, 18)) for _ in range(100)]
        vocab = {"A": 1, "C": 2, "L": 3, "M": 4, "O": 5, "d": 6}
        is_ps = rng.choice([0.0, 1.0], size=100).astype(np.float32)
        dg = rng.uniform(-6.0, 0.0, size=100).astype(np.float32)
        f_py = chem_feat_batch_105(seqs, chems, vocab, is_ps, dg, use_cpp=False)
        f_cpp = chem_feat_batch_105(seqs, chems, vocab, is_ps, dg, use_cpp=True)
        np.testing.assert_allclose(f_py, f_cpp, atol=1e-5)

    def test_tlr78_3mer_equivalence(self):
        rng = np.random.default_rng(11)
        b3 = ["".join(rng.choice(list("ACGU"), 3)) for _ in range(256)]
        c3 = ["".join(rng.choice(list("mdr"), 3)) for _ in range(256)]
        f_py = tlr78_3mer_feat_batch(b3, c3, use_cpp=False)
        f_cpp = tlr78_3mer_feat_batch(b3, c3, use_cpp=True)
        np.testing.assert_allclose(f_py, f_cpp, atol=1e-6)

    def test_streaming_fasta_scanner(self):
        with tempfile.TemporaryDirectory() as td:
            fa = Path(td) / "mini.fa"
            # Target sense of GTGTATGCATTTATTCCT is AGGAATAAATGCATACAC
            fa.write_text(">tx1 gene_symbol:FOXP1\nAGGAATAAATGCATACAC\n>tx2 gene_symbol:OTHER\nAGGAATAAATGCATACAC\n")
            counts, n_tx, _ = scan_fasta_offtargets(["GTGTATGCATTTATTCCT"], fa, exclude_substrings=["gene_symbol:FOXP1"])
            self.assertEqual(n_tx, 1)
            self.assertEqual(int(counts[0, 0]), 1)


class TestProductionCheckpoints(unittest.TestCase):
    def test_load_v3_models_and_tlr78(self):
        paths = get_paths()
        # 1. Load v3.0 1,024-nt 126-RBP encoder & run dummy forward
        ckpt_r = torch.load(paths.rbp_v3_ckpt, map_location="cpu", weights_only=False)
        enc = RBPFoundationEncoder1024(n_rbps=len(ckpt_r["rbps"]))
        enc.load_state_dict(ckpt_r["model"])
        enc.eval()
        x = torch.zeros((2, 1024, 4), dtype=torch.float32)
        x[:, :, 0] = 1.0
        emb, pl, pw = enc.extract_embedding(x)
        self.assertEqual(tuple(emb.shape), (2, 1532))
        self.assertEqual(tuple(pl.shape), (2, 126))

        # 2. Load M2-v3 1,024-nt Gene APA model & run dummy forward
        apa = V3RBP126GeneAPA1024(rbp_emb_dim=1532)
        apa.load_state_dict(torch.load(paths.apa_v3_ckpt, map_location="cpu", weights_only=True))
        apa.eval()
        geom = torch.zeros((2, 6), dtype=torch.float32)
        pau = apa.predict_gene(x, emb, geom)
        self.assertAlmostEqual(float(pau.sum().item()), 1.0, places=4)

        # 3. Load M4 real 2026 Nature Immunology TLR7/8 scorer & score FOXP1 Top #2 vs #1
        scorer = TLR78SafetyScorer(paths.tlr78_ckpt)
        safe_rep = scorer.score_aso("GTGTATGCATTTATTCCT", "LOMMLOMOOOLOOMMLOL")
        warn_rep = scorer.score_aso("CAAACAGGTGTATGCATT", "LMMLOOOOOOOOLMMMLO")
        self.assertFalse(safe_rep.is_tlr8_hazard)
        self.assertTrue(warn_rep.is_tlr8_hazard)
        self.assertGreater(safe_rep.stealth_v2, warn_rep.stealth_v2)

    def test_load_v4_16kb_checkpoint(self):
        import torch
        from immunoaso.models.v4_unet_transformer import ImmunoASOv4

        v4_ckpt = get_paths().rbp_v3_ckpt.parent / "immunoaso_v4_16kb.pt"
        if not v4_ckpt.exists():
            self.skipTest("v4 checkpoint not present")
        ckpt = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        m = ImmunoASOv4(**cfg)
        m.load_state_dict(ckpt["model"])
        m.eval()
        with torch.no_grad():
            out = m(torch.zeros((1, 4, 16384), dtype=torch.float32))
        self.assertEqual(tuple(out["apa_logits"].shape), (1, 2048))
        self.assertEqual(tuple(out["rbp_logits"].shape), (1, cfg["n_rbps"], 2048))


if __name__ == "__main__":
    unittest.main()
