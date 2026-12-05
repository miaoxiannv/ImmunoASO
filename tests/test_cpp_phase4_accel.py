"""Numerical equivalence and timed CPU benchmarks for the Phase 4 feature kernels."""
import os
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from immunoaso import accel
from immunoaso.models.aso_operator import _compute_bpp_unpaired
from immunoaso.twobit import open_twobit


def _measure(fn):
    fn()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        value = fn()
        times.append(time.perf_counter() - start)
    return value, median(times)


def _compare(name, fn, *args):
    assert getattr(accel._load_cpp_lib(), fn.__name__, None) is not None
    reference, py_time = _measure(lambda: fn(*args, use_cpp=False))
    native, cpp_time = _measure(lambda: fn(*args, use_cpp=True))
    if not isinstance(reference, tuple):
        reference, native = (reference,), (native,)
    diff = max(np.abs(a.astype(float)-b).max(initial=0) for a,b in zip(reference, native, strict=True))
    assert diff < 1.e-6, (name, diff)
    print(f"{name}: max_abs_diff={diff:.9g} python_ms={1000*py_time:.4f} cpp_ms={1000*cpp_time:.4f} speedup={py_time/cpp_time:.2f}", flush=True)


def test_phase4_accel():
    rng = np.random.default_rng(4812)
    def seqs(n, length):
        return [row.tobytes().decode() for row in rng.choice(np.array(list("ACGTN"), dtype="S1"), (n, length))]
    for coords in ([345], [600, 527, 501], [98,98,250], [1,2]):
        np.testing.assert_allclose(accel.compute_pas_geo_exact(coords), accel.compute_pas_geo_exact(coords, False), atol=1e-7, rtol=0)
    np.testing.assert_array_equal(accel.compute_pas_geo_exact([20])[0], [0,1,1,0,0,0,0,0,0])
    _compare("geo_k16", accel.compute_pas_geo_exact, np.cumsum(rng.integers(1,500,16)))
    windows = seqs(256,1024)
    motif = "N"*470+"AATAAA"+"N"*15+"AATAAA"+"N"*(1024-497)
    windows[:2] = [motif, "N"*1024]
    spans = [None, (0,1024), (-20,470), (490,515), (510,1200), (644,638)] * 43
    _compare("bio_b256", accel.compute_pas_bio_batch, windows, spans[:len(windows)], .372)
    assert list(accel.compute_pas_bio_batch(windows[:2])[1]) == [491,492]
    for length in (205,240,1024):
        batch = seqs(256,length)
        batch[0] = ("aCgTnu" * length)[:length]
        _compare(f"onehot_{length}_b256", accel.seqs_to_onehot_ncl_batch, batch)
    a = np.triu(rng.uniform(0,.002,(321,321)), 1)
    _compare("bpp_n320_span150", accel.bpp_tri_to_unpaired_f64, a, 150)


def test_full_hard_constraint():
    seq = "GCGCGCAU" * 12
    _, wt = _compute_bpp_unpaired(seq)
    for start in (1, 30, len(seq)-19, len(seq)-5):
        _, con = _compute_bpp_unpaired(seq, (start,20))
        interval = slice(start-1,start-1+20)
        assert wt[interval].min() < .9 and con[interval].min() >= .999
        print(f"hc start={start} n={len(con[interval])} min_p_unp={con[interval].min():.9f}")


def test_reference_readers():
    path = ROOT / "data_raw/hg38.2bit"
    readers = []
    for backend in ("py2bit", "twobitreader"):
        try:
            reader = open_twobit(path, backend)
        except ImportError:
            continue
        chrom = reader["chr1"]
        readers.append((len(chrom), chrom[10000:10040].upper(), chrom[len(chrom)-8:len(chrom)].upper()))
    assert readers and len(set(readers)) == 1 and len(readers[0][1]) == 40


def test_wave1_cpp_edge_cases():
    """Regression tests for P1-3 sentinel collision, case-insensitivity, and length guards."""
    # 1. pack_kmer_2bit / scan_offtargets_2bit sentinel collision (k=32 & k=31)
    for use_cpp in (False, True):
        # Invalid query with 'N' at k=32 must NEVER collide with valid T*32 (~0ULL)
        res_inv32 = accel.scan_offtargets_2bit(["T" * 31 + "N"], [b"T" * 32], use_cpp=use_cpp)
        np.testing.assert_array_equal(res_inv32, [[0, 0, 0]])
        # Valid T*32 must still match exactly once with 0 mismatches
        res_val32 = accel.scan_offtargets_2bit(["T" * 32], [b"T" * 32], use_cpp=use_cpp)
        np.testing.assert_array_equal(res_val32, [[1, 0, 0]])
        # Invalid query at k=31 must NEVER false-hit 1-mm against T*31
        res_inv31 = accel.scan_offtargets_2bit(["T" * 30 + "N"], [b"T" * 31], use_cpp=use_cpp)
        np.testing.assert_array_equal(res_inv31, [[0, 0, 0]])
        res_val31 = accel.scan_offtargets_2bit(["T" * 31], [b"T" * 31], use_cpp=use_cpp)
        np.testing.assert_array_equal(res_val31, [[1, 0, 0]])
        # 'U'/'u' == 'T' in both queries and transcripts; non-ACGTU ('R','X') skipped
        txs = [b"ACGT" * 5 + b"CCCC" + b"uuuu" + b"TTTT" * 4 + b"RRRR" + b"ACGT" * 5]
        qs = ["ACGT" * 5, "ACGU" * 5, "acgu" * 5, "U" * 20, "T" * 20, "ACGR" + "A" * 16]
        out = accel.scan_offtargets_2bit(qs, txs, use_cpp=use_cpp)
        np.testing.assert_array_equal(out[0], out[1])
        np.testing.assert_array_equal(out[0], out[2])
        np.testing.assert_array_equal(out[3], out[4])
        np.testing.assert_array_equal(out[5], [0, 0, 0])
        assert out[0, 0] == 2 and out[3, 0] == 1
        # Invalid query lengths raise ValueError
        for bad_qs in ([""], ["A" * 33], ["ACGT", "ACGTA"]):
            try:
                accel.scan_offtargets_2bit(bad_qs, [b"ACGT" * 10], use_cpp=use_cpp)
                raise AssertionError(f"Expected ValueError for {bad_qs} (use_cpp={use_cpp})")
            except ValueError:
                pass

    # Cross-check C++ vs Python equivalence on mixed valid/invalid/U/lowercase batch
    mixed_q = ["T" * 32, "T" * 31 + "N", "U" * 32, "a" * 32, "C" * 31 + "R"]
    mixed_tx = [b"T" * 32 + b"A" * 32 + b"u" * 32 + b"C" * 32]
    np.testing.assert_array_equal(
        accel.scan_offtargets_2bit(mixed_q, mixed_tx, use_cpp=False),
        accel.scan_offtargets_2bit(mixed_q, mixed_tx, use_cpp=True),
    )

    # 2. compute_pas_bio_batch case insensitivity (lowercase DNA must NOT zero bio[0])
    upper_win = "A" * 470 + "TGTA" + "C" * 17 + "AATAAA" + "G" * 20 + "T" * 75 + "C" * (1024 - 592)
    lower_win = upper_win.lower()
    bio_u_py, anc_u_py = accel.compute_pas_bio_batch([upper_win], [(480, 500)], 0.5, use_cpp=False)
    bio_l_py, anc_l_py = accel.compute_pas_bio_batch([lower_win], [(480, 500)], 0.5, use_cpp=False)
    bio_u_cpp, anc_u_cpp = accel.compute_pas_bio_batch([upper_win], [(480, 500)], 0.5, use_cpp=True)
    bio_l_cpp, anc_l_cpp = accel.compute_pas_bio_batch([lower_win], [(480, 500)], 0.5, use_cpp=True)
    assert bio_u_py[0, 0] > 0.49
    np.testing.assert_allclose(bio_u_py, bio_l_py, atol=1e-6)
    np.testing.assert_allclose(bio_u_cpp, bio_l_cpp, atol=1e-6)
    np.testing.assert_allclose(bio_l_py, bio_l_cpp, atol=1e-6)
    np.testing.assert_array_equal(anc_u_py, anc_l_cpp)
    bio_no_mask_l, _ = accel.compute_pas_bio_batch([lower_win], use_cpp=True)
    assert abs(float(bio_no_mask_l[0, 0]) - 1.0) < 1e-6

    # 3. chem_feat_batch_105 unequal & empty lengths
    vocab = {"A": 1, "C": 2, "L": 3, "M": 4, "O": 5, "d": 6}
    seqs_edge = ["ACGTACGT", "ACGT", "", "ACGT", ""]
    chems_edge = ["dCLM", "dCLMdCLM", "", "", "dCLM"]
    is_ps = np.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    dg = np.array([-2.5, -1.0, -0.5, 0.0, -3.0], dtype=np.float32)
    cf_py = accel.chem_feat_batch_105(seqs_edge, chems_edge, vocab, is_ps, dg, use_cpp=False)
    cf_cpp = accel.chem_feat_batch_105(seqs_edge, chems_edge, vocab, is_ps, dg, use_cpp=True)
    np.testing.assert_allclose(cf_py, cf_cpp, atol=1e-6)
    # Empty rows (indices 2, 3, 4) must have L=0, w5=0, w3=0, mod_c=0.5
    for idx in (2, 3, 4):
        assert cf_cpp[idx, 6] == 0.0 and cf_cpp[idx, 7] == 0.0 and cf_cpp[idx, 12] == 0.0
        assert abs(float(cf_cpp[idx, 18]) - 0.5) < 1e-6

    # 4. tlr78_3mer_feat_batch short-string ValueError
    for use_cpp in (False, True):
        for bad_b, bad_c in ((["AG"], ["mdr"]), (["AGU"], ["md"]), ([""], ["mmm"]), (["AGU", "CGU"], ["mdr"])):
            try:
                accel.tlr78_3mer_feat_batch(bad_b, bad_c, use_cpp=use_cpp)
                raise AssertionError(f"Expected ValueError for {(bad_b, bad_c)} (use_cpp={use_cpp})")
            except ValueError:
                pass
    print("wave1_cpp_edge_cases: ALL PASSED", flush=True)


if __name__ == "__main__":
    print("native", accel.cpp_lib_path(), "threads", os.environ.get("OMP_NUM_THREADS"), flush=True)
    test_phase4_accel()
    test_wave1_cpp_edge_cases()
    test_full_hard_constraint()
    test_reference_readers()
