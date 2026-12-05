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


if __name__ == "__main__":
    print("native", accel.cpp_lib_path(), "threads", os.environ.get("OMP_NUM_THREADS"), flush=True)
    test_phase4_accel()
    test_full_hard_constraint()
    test_reference_readers()
