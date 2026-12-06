"""
Zero-copy ctypes bridge to the C++17 + OpenMP acceleration library (immunoaso_core),
with bit-for-bit equivalent pure-Python/NumPy fallbacks when compiled binary is absent.
"""
import math
import ctypes
import os
import platform
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

_LIB = None
_LIB_PATH = None


def _load_cpp_lib():
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    csrc = Path(__file__).resolve().parent / "csrc"
    sys_name = platform.system()
    fname = (
        "immunoaso_core.dll"
        if sys_name == "Windows"
        else ("libimmunoaso_core.dylib" if sys_name == "Darwin" else "libimmunoaso_core.so")
    )
    cand = csrc / fname
    if not cand.exists():
        return None
    if sys_name == "Windows" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(csrc))
        gxx = shutil.which("g++")
        if gxx:
            os.add_dll_directory(str(Path(gxx).parent))
    lib = ctypes.CDLL(str(cand))

    # 1. scan_offtargets_2bit
    lib.scan_offtargets_2bit.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.scan_offtargets_2bit.restype = None

    lib.pack_kmer_2bit.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.pack_kmer_2bit.restype = ctypes.c_uint64

    if getattr(lib, "pack_kmer_2bit_checked", None) is not None:
        lib.pack_kmer_2bit_checked.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.pack_kmer_2bit_checked.restype = ctypes.c_uint64

    # 2. nsga2_rank_crowding
    lib.nsga2_rank_crowding.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.nsga2_rank_crowding.restype = None

    # 3. chem_feat_batch_105
    lib.chem_feat_batch_105.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.chem_feat_batch_105.restype = None

    # 4. tlr78_3mer_feat_batch
    lib.tlr78_3mer_feat_batch.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tlr78_3mer_feat_batch.restype = None


    # Older packaged libraries still serve their original kernels.
    arr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    i, f, buf = ctypes.c_int, ctypes.c_float, ctypes.c_char_p
    signatures = {
        "compute_pas_geo_exact": [arr(np.int64), i, arr(np.float32)],
        "compute_pas_bio_batch": [buf, i, arr(np.int32), f, arr(np.float32), arr(np.int32)],
        "seqs_to_onehot_ncl_batch": [buf, i, i, arr(np.float32)],
        "bpp_tri_to_unpaired_f64": [arr(np.float64), i, i, arr(np.float64)],
        "immunoaso_sync_mc_project_and_bio": [
            buf,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            i,
            i,
            ctypes.POINTER(ctypes.c_int64),
            i,
            i,
            ctypes.c_uint64,
            i,
            i,
            i,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ],
        "softmax_prob_mix_summary_f64": [
            arr(np.float64),
            arr(np.float64),
            arr(np.float64),
            i,
            i,
            i,
            arr(np.float64),
            i,
            arr(np.float64),
        ],
    }
    for name, args in signatures.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = args
            fn.restype = None

    _LIB = lib
    _LIB_PATH = cand
    return _LIB


def has_cpp_accel() -> bool:
    return _load_cpp_lib() is not None


def cpp_lib_path() -> str:
    _load_cpp_lib()
    return str(_LIB_PATH) if _LIB_PATH else ""


# =============================================================================
# 1. Exact 0/1/2-mismatch Off-Target Scanner (2-bit XOR + popcount + OpenMP)
# =============================================================================
def _pack_kmers_2bit_checked(queries: Sequence[str], use_cpp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Pack ASCII DNA/RNA k-mers (1 <= k <= 32) into (uint64 packed, uint8 valid)."""
    n_q = len(queries)
    out = np.zeros(n_q, dtype=np.uint64)
    valid = np.zeros(n_q, dtype=np.uint8)
    lib = _load_cpp_lib() if use_cpp else None
    fn_checked = getattr(lib, "pack_kmer_2bit_checked", None) if lib is not None else None
    if fn_checked is not None:
        flag = ctypes.c_uint8(0)
        for i, q in enumerate(queries):
            b = q.encode("ascii", errors="replace")
            out[i] = fn_checked(b, len(b), ctypes.byref(flag))
            valid[i] = flag.value
        return out, valid

    lut = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}
    for i, q in enumerate(queries):
        if len(q) <= 0 or len(q) > 32:
            continue
        v = 0
        ok = True
        for ch in q.upper():
            code = lut.get(ch)
            if code is None:
                ok = False
                break
            v = (v << 2) | code
        if ok:
            out[i] = np.uint64(v)
            valid[i] = 1
    return out, valid


def pack_kmers_2bit(queries: Sequence[str]) -> np.ndarray:
    """Pack ASCII DNA/RNA k-mers (k <= 32) into uint64 2-bit integers (~0ULL if invalid)."""
    packed, valid = _pack_kmers_2bit_checked(queries, use_cpp=True)
    return np.where(valid.astype(bool), packed, np.uint64(0xFFFFFFFFFFFFFFFF)).astype(np.uint64)


def scan_offtargets_2bit(
    queries: Sequence[str],
    transcripts: Sequence[bytes],
    use_cpp: bool = True,
) -> np.ndarray:
    """
    Exact 0/1/2-mismatch count of each query k-mer across a list of transcript byte sequences.
    Returns int32 array of shape (len(queries), 3) -> [0mm, 1mm, 2mm].
    Invalid queries (containing non-ACGTU characters) never match and return [0, 0, 0].
    """
    n_q = len(queries)
    if n_q == 0:
        return np.zeros((0, 3), dtype=np.int32)
    k = len(queries[0])
    if k <= 0 or k > 32:
        raise ValueError(f"query k-mer length must be in [1, 32], got {k}")
    if any(len(q) != k for q in queries):
        raise ValueError("all query k-mers must have identical length")
    if len(transcripts) == 0:
        return np.zeros((n_q, 3), dtype=np.int32)

    q_packed, q_valid = _pack_kmers_2bit_checked(queries, use_cpp=use_cpp)
    q_packed = np.ascontiguousarray(q_packed, dtype=np.uint64)
    q_valid = np.ascontiguousarray(q_valid, dtype=np.uint8)

    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        offsets = np.empty(len(transcripts) + 1, dtype=np.int64)
        offsets[0] = 0
        for i, t in enumerate(transcripts):
            offsets[i + 1] = offsets[i] + len(t)
        buf = b"".join(transcripts)
        out = np.zeros((n_q, 3), dtype=np.int32)
        lib.scan_offtargets_2bit(
            q_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            q_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_q,
            k,
            buf,
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            len(transcripts),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out

    # Pure-Python reference fallback (ACGTU-checked for both query and transcript, U/u -> T)
    out = np.zeros((n_q, 3), dtype=np.int32)
    valid_bases = {"A", "C", "G", "T"}
    q_strs = [q.upper().replace("U", "T") for q in queries]
    q_ok = [all(ch in valid_bases for ch in qs) for qs in q_strs]
    if not any(q_ok):
        return out
    for tb in transcripts:
        ts = tb.decode("ascii", errors="replace").upper().replace("U", "T")
        for pos in range(len(ts) - k + 1):
            sub = ts[pos : pos + k]
            if not all(ch in valid_bases for ch in sub):
                continue
            for qi, qs in enumerate(q_strs):
                if not q_ok[qi]:
                    continue
                mm = sum(1 for a, b in zip(sub, qs) if a != b)
                if mm <= 2:
                    out[qi, mm] += 1
    return out


# =============================================================================
# 2. Fast NSGA-II Non-Dominated Sorting + Crowding Distance
# =============================================================================
def nsga2_rank_crowding(
    objs: np.ndarray,
    use_cpp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Maximize all objectives in `objs` (float32, shape [N, M]).
    Returns (ranks [N], crowding [N], sorted_order [N]).
    """
    arr = np.ascontiguousarray(objs, dtype=np.float32)
    n_pop, n_obj = arr.shape
    ranks = np.empty(n_pop, dtype=np.int32)
    crowd = np.zeros(n_pop, dtype=np.float32)
    order = np.empty(n_pop, dtype=np.int32)

    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        lib.nsga2_rank_crowding(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_pop,
            n_obj,
            ranks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            crowd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return ranks, crowd, order

    # Pure-Python fallback
    dom_set: List[List[int]] = [[] for _ in range(n_pop)]
    dom_cnt = [0] * n_pop
    fronts: List[List[int]] = [[]]
    for i in range(n_pop):
        for j in range(n_pop):
            if i == j:
                continue
            if np.all(arr[i] >= arr[j]) and np.any(arr[i] > arr[j]):
                dom_set[i].append(j)
            elif np.all(arr[i] <= arr[j]) and np.any(arr[i] < arr[j]):
                dom_cnt[i] += 1
        if dom_cnt[i] == 0:
            ranks[i] = 0
            fronts[0].append(i)
    f_idx = 0
    while f_idx < len(fronts) and fronts[f_idx]:
        nxt = []
        for p in fronts[f_idx]:
            for q in dom_set[p]:
                dom_cnt[q] -= 1
                if dom_cnt[q] == 0:
                    ranks[q] = f_idx + 1
                    nxt.append(q)
        f_idx += 1
        if nxt:
            fronts.append(nxt)
    for fr in fronts:
        if len(fr) <= 2:
            for idx in fr:
                crowd[idx] = 1e9
            continue
        for m in range(n_obj):
            sf = sorted(fr, key=lambda idx: float(arr[idx, m]))
            crowd[sf[0]] = 1e9
            crowd[sf[-1]] = 1e9
            span = float(arr[sf[-1], m] - arr[sf[0], m])
            if span < 1e-12:
                continue
            for k in range(1, len(sf) - 1):
                if crowd[sf[k]] < 1e8:
                    crowd[sf[k]] += float(arr[sf[k + 1], m] - arr[sf[k - 1], m]) / span
    order = np.array(sorted(range(n_pop), key=lambda idx: (int(ranks[idx]), -float(crowd[idx]))), dtype=np.int32)
    return ranks, crowd, order


# =============================================================================
# 3. Batch 105-dim ASO Chemical Feature Extractor
# =============================================================================
def chem_feat_batch_105(
    seqs: Sequence[str],
    chems: Sequence[str],
    chem_vocab: Dict[str, int],
    is_ps: np.ndarray,
    dg_self: np.ndarray,
    max_len: int = 22,
    use_cpp: bool = True,
) -> np.ndarray:
    """Batch 105-dim feature extraction matching Milestone 1 v3 LightGBM."""
    n = len(seqs)
    feat_dim = 23 + 16 + max_len * 3
    if n == 0:
        return np.zeros((0, feat_dim), dtype=np.float32)

    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        stride = max(max(len(s) for s in seqs), max(len(c) for c in chems), max_len) + 1
        seq_buf = bytearray(n * stride)
        chem_buf = bytearray(n * stride)
        lengths = np.empty(n, dtype=np.int32)
        for i, (s, c) in enumerate(zip(seqs, chems)):
            su = s.strip().upper().encode("ascii", errors="replace")
            cu = c.strip().encode("ascii", errors="replace")
            L = min(len(su), len(cu))
            lengths[i] = L
            off = i * stride
            seq_buf[off : off + L] = su[:L]
            chem_buf[off : off + L] = cu[:L]
        chem_lut = np.zeros(256, dtype=np.int32)
        for k, v in chem_vocab.items():
            if len(k) == 1:
                chem_lut[ord(k)] = int(v)
        ps_arr = np.ascontiguousarray(is_ps, dtype=np.float32)
        dg_arr = np.ascontiguousarray(dg_self, dtype=np.float32)
        out = np.empty((n, feat_dim), dtype=np.float32)
        lib.chem_feat_batch_105(
            bytes(seq_buf),
            bytes(chem_buf),
            lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ps_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dg_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            chem_lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            stride,
            max_len,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    # Pure-Python reference fallback
    base_vocab = {"A": 1, "C": 2, "G": 3, "T": 4, "U": 4}
    tm_bonus = {"d": 0.0, "O": 0.9, "M": 1.6, "A": 1.5, "C": 3.8, "L": 4.2}
    out = np.zeros((n, feat_dim), dtype=np.float32)
    for i, (sq, ch) in enumerate(zip(seqs, chems)):
        sq = sq.strip().upper()
        ch = ch.strip()
        L = min(len(sq), len(ch))
        sq = sq[:L]
        ch = ch[:L]
        invL = (1.0 / L) if L > 0 else 0.0
        cnts = [ch.count(x) * invL for x in ("d", "C", "L", "M", "O", "A")]
        w5 = 0
        for x in ch:
            if x != "d": w5 += 1
            else: break
        w3 = 0
        for x in reversed(ch):
            if x != "d": w3 += 1
            else: break
        max_gap, cg = 0, 0
        for x in ch:
            if x == "d": cg += 1; max_gap = max(max_gap, cg)
            else: cg = 0
        consec_hi = sum(1 for k in range(max(L - 1, 0)) if ch[k] in "LC" and ch[k + 1] in "LC")
        switches = sum(1 for k in range(max(L - 1, 0)) if ch[k] != ch[k + 1])
        gc = (sq.count("G") + sq.count("C")) * invL
        cpg = sq.count("CG") * invL
        ggg = 1.0 if "GGG" in sq else 0.0
        t_frac = sq.count("T") * invL
        mod_pos = [k * invL for k, x in enumerate(ch) if x != "d"]
        mod_c = float(np.mean(mod_pos)) if mod_pos else 0.5
        mod_s = float(np.std(mod_pos)) if mod_pos else 0.0
        bm_cnt = np.zeros(16, dtype=np.float32)
        pos_vec = np.zeros(max_len * 3, dtype=np.float32)
        tm_est = 2.0 * (sq.count("A") + sq.count("T")) + 4.0 * (sq.count("G") + sq.count("C"))
        for k in range(min(L, max_len)):
            b_ch, c_ch = sq[k], ch[k]
            bi_4 = {"A": 0, "C": 1, "G": 2, "T": 3}.get(b_ch, -1)
            ci_4 = {"d": 0, "C": 1, "L": 2, "M": 3}.get(c_ch, -1)
            if bi_4 >= 0 and ci_4 >= 0: bm_cnt[bi_4 * 4 + ci_4] += 1.0
            tm_est += tm_bonus.get(c_ch, 0.0)
            cc, bc = chem_vocab.get(c_ch, 0), base_vocab.get(b_ch, 0)
            pos_vec[k] = cc; pos_vec[max_len * 2 + k] = bc * 8 + cc
        for k in range(min(L, max_len)):
            pos_vec[max_len + k] = chem_vocab.get(ch[L - 1 - k], 0)
        dom = np.array(cnts + [
            w5, w3, w5 - w3, max_gap, consec_hi, switches, L,
            gc, cpg, ggg, t_frac, float(is_ps[i]), mod_c, mod_s,
            1.0 if (w5 > 0 and w3 > 0 and max_gap >= 7) else 0.0, float(dg_self[i]), tm_est
        ], dtype=np.float32)
        out[i] = np.concatenate([dom, bm_cnt, pos_vec])
    return out


# =============================================================================
# 4. Batch 54-dim TLR7/8 3-mer Feature Extractor
# =============================================================================
def tlr78_3mer_feat_batch(
    bases3: Sequence[str],
    chems3: Sequence[str],
    use_cpp: bool = True,
) -> np.ndarray:
    """Batch 54-dim feature extraction matching 2026 Nature Immunology TLR7/8 model."""
    n = len(bases3)
    if len(chems3) != n:
        raise ValueError(f"bases3 and chems3 length mismatch: {n} != {len(chems3)}")
    if n == 0:
        return np.zeros((0, 54), dtype=np.float32)
    for i, (b_str, c_str) in enumerate(zip(bases3, chems3)):
        if len(b_str) < 3 or len(c_str) < 3:
            raise ValueError(
                f"every TLR7/8 3-mer must have length >= 3 (index {i}: len(base)={len(b_str)}, len(chem)={len(c_str)})"
            )

    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        b_buf = "".join(b.upper()[:3] for b in bases3).encode("ascii")
        c_buf = "".join(c.lower()[:3] for c in chems3).encode("ascii")
        out = np.empty((n, 54), dtype=np.float32)
        lib.tlr78_3mer_feat_batch(
            b_buf, c_buf, n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return out

    BASES, CHEMS = ["A", "C", "G", "U"], ["m", "d", "r"]
    out = np.zeros((n, 54), dtype=np.float32)
    for i, (b_str, c_str) in enumerate(zip(bases3, chems3)):
        b_str = b_str.upper()[:3]; c_str = c_str.lower()[:3]
        parsed = [(c_str[p], b_str[p]) for p in range(3)]
        f = []
        for pos in range(3):
            ch, bs = parsed[pos]
            f.extend([1.0 if bs == b else 0.0 for b in BASES])
            f.extend([1.0 if ch == c else 0.0 for c in CHEMS])
        for b in BASES: f.append(b_str.count(b) / 3.0)
        for c in CHEMS: f.append(c_str.count(c) / 3.0)
        f.extend([
            1.0 if (parsed[0] == ("m", "G")) else 0.0,
            1.0 if (parsed[0][1] == "G" and parsed[1][1] == "C") else 0.0,
            1.0 if (parsed[0] == ("m", "G") and parsed[1][0] == "d" and parsed[1][1] == "C") else 0.0,
            1.0 if ("GU" in b_str or "UG" in b_str) else 0.0,
            1.0 if ("GC" in b_str or "CG" in b_str) else 0.0,
            1.0 if ("UU" in b_str) else 0.0,
            1.0 if (parsed[1][1] == "C" and parsed[2][1] == "C") else 0.0,
            1.0 if (parsed[1][1] == "U" and parsed[2][1] == "C") else 0.0,
            1.0 if (parsed[1][1] == "A" and parsed[2][1] == "A") else 0.0,
            1.0 if (parsed[1][0] == "d" and parsed[2][0] == "d") else 0.0,
            1.0 if (c_str == "mmm") else 0.0,
            1.0 if (c_str == "ddd") else 0.0,
            1.0 if (c_str == "mdd") else 0.0,
            1.0 if (c_str == "mrr") else 0.0,
        ])
        for pos in range(3):
            ch, bs = parsed[pos]
            is_m = 1.0 if ch == "m" else 0.0
            f.extend([is_m if bs == b else 0.0 for b in BASES])
        out[i] = f
    return out


BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}

def seq_to_onehot_ncl(seq: str) -> np.ndarray:
    """(4, L) float32 [A,C,G,T], N->0."""
    u8 = BASE_LUT[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    out = np.zeros((4, len(seq)), dtype=np.float32)
    for b in range(4):
        out[b, u8 == b] = 1.0
    return out


def _geo_reference(coords: list[int]) -> np.ndarray:
    """9 pure-geometry kinetic features per PAS (ordered 5' -> 3', K >= 2)."""
    K = len(coords)
    if K == 1:
        return np.asarray([[0,1,1,0,0,0,0,0,0]], dtype=np.float32)
    span = max(abs(coords[-1] - coords[0]), 1)
    log_span = math.log1p(span)
    log_k = math.log(K)
    out = np.zeros((K, 9), dtype=np.float32)
    for k in range(K):
        d_p0 = abs(coords[k] - coords[0])
        d_pn = abs(coords[-1] - coords[k])
        rel = d_p0 / span
        gap_up = abs(coords[k] - coords[k - 1]) if k > 0 else 0
        gap_dn = abs(coords[k + 1] - coords[k]) if k < K - 1 else 0
        out[k] = [
            rel,
            1.0 if k == 0 else 0.0,
            1.0 if k == K - 1 else 0.0,
            math.log1p(d_p0) / 10.0,
            math.log1p(d_pn) / 10.0,
            log_span / 10.0,
            math.log1p(gap_up) / 10.0,
            math.log1p(gap_dn) / 10.0,
            log_k / 3.0,
        ]
    return out


def compute_bio_from_seq1024(seq1024: str, mask_span: tuple[int, int] | None = None, mask_weight: float = 0.0) -> tuple[np.ndarray, int]:
    """
    Exact 8 pure-DNA biophysical motif features from cleavage-centered 1,024-nt window
    (cs at idx 512), plus CSE anchor_70 index! If `mask_span=(a,b)` with `mask_weight>0`,
    linearly blends WT and N-masked motif statistics by `mask_weight`.
    """
    seq1024 = seq1024.upper()
    # Anchor CSE-70 strictly on WT sequence (so reference frame never shifts!)
    up_s, up_e = 512 - 45, 512 - 5
    best_sc, best_pos = 0.0, None
    for p in range(up_s, up_e - 5):
        sc = PAS_HEXAMERS.get(seq1024[p:p + 6], 0.0)
        if sc > best_sc or (sc > 0 and sc == best_sc and abs((512 - p) - 21) < abs((512 - best_pos) - 21)):
            best_sc = sc
            best_pos = p
    anchor_70 = best_pos if best_pos is not None else (512 - 20)

    def _stats(s: str) -> np.ndarray:
        best_s = 0.0
        for p in range(up_s, up_e - 5):
            sc_ = PAS_HEXAMERS.get(s[p:p + 6], 0.0)
            if sc_ > best_s:
                best_s = sc_
        up_cfim = s[512 - 120:512 - 15]
        far_cfim = s[512 - 300:512 - 120]
        dse = s[512 + 5:512 + 80]
        mid200 = s[512 - 100:512 + 100]
        up150 = s[512 - 150:512]
        dn150 = s[512:512 + 150]
        return np.array([
            best_s,
            up_cfim.count("TGTA") / 4.0,
            far_cfim.count("TGTA") / 4.0,
            dse.count("T") / max(len(dse), 1),
            (dse.count("GT") + dse.count("TG")) / max(len(dse), 1),
            mid200.count("A") / max(len(mid200), 1),
            (up150.count("G") + up150.count("C")) / max(len(up150), 1),
            (dn150.count("G") + dn150.count("C")) / max(len(dn150), 1),
        ], dtype=np.float32)

    wt_bio = _stats(seq1024)
    if mask_span is not None and mask_weight > 0.0:
        a, b = max(0, mask_span[0]), min(1024, mask_span[1])
        if b > a:
            s_masked = seq1024[:a] + ("N" * (b - a)) + seq1024[b:]
            m_bio = _stats(s_masked)
            return ((1.0 - mask_weight) * wt_bio + mask_weight * m_bio).astype(np.float32), anchor_70
    return wt_bio, anchor_70



def _phase4_kernel(name, use_cpp):
    return getattr(_load_cpp_lib(), name, None) if use_cpp else None


def _validate_pas_coords_monotonic(pos: np.ndarray) -> None:
    """Ensure multi-PAS coordinates are monotonic along 5'->3' order with non-zero total span."""
    if len(pos) >= 2:
        diffs = np.diff(pos)
        if not (bool(np.all(diffs >= 0)) or bool(np.all(diffs <= 0))):
            raise ValueError(f"PAS coordinates must be monotonic along 5'->3' order, got {pos.tolist()}")
        if int(pos[-1]) == int(pos[0]):
            raise ValueError(f"PAS coordinates must have non-zero total span when K >= 2, got {pos.tolist()}")


def compute_pas_geo_exact(coords, use_cpp=True):
    pos = np.ascontiguousarray(coords, dtype=np.int64)
    if pos.ndim != 1 or not len(pos):
        raise ValueError("expected at least one PAS coordinate")
    _validate_pas_coords_monotonic(pos)
    fn = _phase4_kernel("compute_pas_geo_exact", use_cpp)
    if fn is None:
        return _geo_reference(pos.tolist())
    out = np.empty((len(pos), 9), np.float32)
    fn(pos, len(pos), out)
    return out


def _sequence_buffer(seqs, length):
    if any(len(s) != length for s in seqs):
        raise ValueError(f"all windows must be {length} nt")
    return "".join(seqs).encode("ascii")


def seqs_to_onehot_ncl_batch(seqs, length=None, use_cpp=True):
    if length is None:
        length = len(seqs[0]) if len(seqs) else 0
    buf = _sequence_buffer(seqs, length)
    out = np.empty((len(seqs), 4, length), np.float32)
    fn = _phase4_kernel("seqs_to_onehot_ncl_batch", use_cpp)
    if fn is not None:
        fn(buf, len(seqs), length, out)
    else:
        for i, seq in enumerate(seqs):
            out[i] = seq_to_onehot_ncl(seq)
    return out


def compute_pas_bio_batch(seqs, spans=None, weight=0.0, use_cpp=True):
    buf = _sequence_buffer(seqs, 1024)
    n = len(seqs)
    if spans is None:
        limits = np.zeros((n, 2), dtype=np.int32)
    else:
        if len(spans) != n:
            raise ValueError("expected one interval per window")
        limits = np.asarray([(0, 0) if s is None else s for s in spans], dtype=np.int32).reshape(n, 2)
    if not 0 <= weight <= 1:
        raise ValueError("mask weight must be in [0, 1]")
    out = np.empty((n, 8), np.float32)
    anchors = np.empty(n, np.int32)
    fn = _phase4_kernel("compute_pas_bio_batch", use_cpp)
    if fn is None:
        for i, seq in enumerate(seqs):
            out[i], anchors[i] = compute_bio_from_seq1024(seq, limits[i], weight)
    else:
        fn(buf, n, limits, weight, out, anchors)
    return out, anchors


def bpp_tri_to_unpaired_f64(bpp, max_bp_span, use_cpp=True):
    """Reduce ViennaRNA's 1-based upper triangle, including both ends of each pair."""
    a = np.ascontiguousarray(bpp, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 1:
        raise ValueError("expected a 1-based square BPP matrix")
    n = len(a) - 1
    span = n if max_bp_span < 0 else min(max_bp_span, n)
    out = np.zeros(n, dtype=np.float64)
    fn = _phase4_kernel("bpp_tri_to_unpaired_f64", use_cpp)
    if fn is None:
        for i in range(1, n+1):
            for j in range(i+1, min(n,i+span)+1):
                probability = a[i,j]
                if probability > 0:
                    out[i-1] += probability
                    out[j-1] += probability
        return np.clip(1.0 - out, 0.0, 1.0)
    fn(a, n, span, out)
    return out


def _splitmix64_np(x: np.ndarray) -> np.ndarray:
    """Stateless 64-bit SplitMix64 mixer matching C++ and aso_operator._splitmix64."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def immunoaso_sync_mc_project_and_bio(
    seqs1024: Sequence[str],
    pas_coords_1based: Sequence[int],
    anchors70: Sequence[int],
    bio_wt: np.ndarray,
    strand: str,
    genomic_positions: np.ndarray,
    mc_samples: int,
    mc_seed: int,
    need_oh1024: bool = True,
    need_oh205: bool = True,
    need_oh240: bool = False,
    use_cpp: bool = True,
) -> Dict[str, object]:
    """
    Fused C++17+OpenMP synchronized SplitMix64 genomic draw + multi-PAS projection +
    one-hot (1024-NLC, 205-NCL, 240-NCL) + exact 8-dim bio computation.

    Produces bit-for-bit identical outputs to the pure-Python projection pipeline
    across '+' and '-' strands and arbitrary disjoint/overlapping arm unions.
    """
    if strand not in ("+", "-"):
        raise ValueError(f"Unsupported strand: {strand}")
    K = len(seqs1024)
    M = int(mc_samples)
    if len(pas_coords_1based) != K or len(anchors70) != K:
        raise ValueError("seqs1024, pas_coords_1based, and anchors70 must have identical length")
    if K == 0 or M <= 0:
        return {
            "bio_draws": np.empty((max(0, M), K, 8), dtype=np.float32),
            "aff1024_ks": [],
            "aff205_ks": [],
            "aff240_ks": [],
            "oh1024_nlc": None,
            "oh205_ncl": None,
            "oh240_ncl": None,
            "spans1024_bounds": {},
            "spans205_bounds": {},
        }

    is_minus = 1 if strand == "-" else 0
    bio_wt_c = np.ascontiguousarray(bio_wt, dtype=np.float32).reshape(K, 8)
    coords_c = np.ascontiguousarray(pas_coords_1based, dtype=np.int64)
    anc_c = np.ascontiguousarray(anchors70, dtype=np.int32)

    g_pos = np.ascontiguousarray(genomic_positions, dtype=np.int64).reshape(-1)
    if g_pos.size > 1 and bool(np.any(g_pos[1:] <= g_pos[:-1])):
        g_pos = np.unique(g_pos).astype(np.int64, copy=False)
    n_gpos = int(g_pos.size)

    aff1024_ks: List[int] = []
    aff205_ks: List[int] = []
    aff240_ks: List[int] = []
    aff1024_map = np.full(K, -1, dtype=np.int32)
    aff205_map = np.full(K, -1, dtype=np.int32)
    aff240_map = np.full(K, -1, dtype=np.int32)
    spans1024_bounds: Dict[int, Tuple[int, int]] = {}
    spans205_bounds: Dict[int, Tuple[int, int]] = {}

    if n_gpos > 0:
        for k in range(K):
            cs0 = int(coords_c[k]) - 1
            s205_lo = min(max(int(anc_c[k]) - 70, 0), 1024 - 205)
            s205_hi = s205_lo + 205
            if not is_minus:
                w_lo = cs0 - 512
                w_hi = cs0 + 512
                lo_i = int(np.searchsorted(g_pos, w_lo, side="left"))
                hi_i = int(np.searchsorted(g_pos, w_hi, side="left"))
                if hi_i > lo_i:
                    aff1024_map[k] = len(aff1024_ks)
                    aff1024_ks.append(k)
                    spans1024_bounds[k] = (int(g_pos[lo_i] - w_lo), int(g_pos[hi_i - 1] - w_lo) + 1)

                    lo_205 = int(np.searchsorted(g_pos, w_lo + s205_lo, side="left"))
                    hi_205 = int(np.searchsorted(g_pos, w_lo + s205_hi, side="left"))
                    if hi_205 > lo_205:
                        aff205_map[k] = len(aff205_ks)
                        aff205_ks.append(k)
                        spans205_bounds[k] = (
                            int(g_pos[lo_205] - w_lo) - s205_lo,
                            int(g_pos[hi_205 - 1] - w_lo) - s205_lo + 1,
                        )
                    if need_oh240:
                        lo_240 = int(np.searchsorted(g_pos, w_lo + 392, side="left"))
                        hi_240 = int(np.searchsorted(g_pos, w_lo + 632, side="left"))
                        if hi_240 > lo_240:
                            aff240_map[k] = len(aff240_ks)
                            aff240_ks.append(k)
            else:
                w_lo = cs0 - 511
                w_hi = cs0 + 513
                lo_i = int(np.searchsorted(g_pos, w_lo, side="left"))
                hi_i = int(np.searchsorted(g_pos, w_hi, side="left"))
                if hi_i > lo_i:
                    aff1024_map[k] = len(aff1024_ks)
                    aff1024_ks.append(k)
                    spans1024_bounds[k] = (
                        int((w_hi - 1) - g_pos[hi_i - 1]),
                        int((w_hi - 1) - g_pos[lo_i]) + 1,
                    )
                    lo_205 = int(np.searchsorted(g_pos, w_hi - s205_hi, side="left"))
                    hi_205 = int(np.searchsorted(g_pos, w_hi - s205_lo, side="left"))
                    if hi_205 > lo_205:
                        aff205_map[k] = len(aff205_ks)
                        aff205_ks.append(k)
                        spans205_bounds[k] = (
                            int((w_hi - 1) - g_pos[hi_205 - 1]) - s205_lo,
                            int((w_hi - 1) - g_pos[lo_205]) - s205_lo + 1,
                        )
                    if need_oh240:
                        lo_240 = int(np.searchsorted(g_pos, w_hi - 632, side="left"))
                        hi_240 = int(np.searchsorted(g_pos, w_hi - 392, side="left"))
                        if hi_240 > lo_240:
                            aff240_map[k] = len(aff240_ks)
                            aff240_ks.append(k)

    out_bio = np.empty((M, K, 8), dtype=np.float32)
    out_oh1024 = (
        np.empty((len(aff1024_ks), M, 1024, 4), dtype=np.float32)
        if (need_oh1024 and aff1024_ks)
        else None
    )
    out_oh205 = (
        np.empty((len(aff205_ks), M, 4, 205), dtype=np.float32)
        if (need_oh205 and aff205_ks)
        else None
    )
    out_oh240 = (
        np.empty((len(aff240_ks), M, 4, 240), dtype=np.float32)
        if (need_oh240 and aff240_ks)
        else None
    )

    if not aff1024_ks:
        out_bio[:] = bio_wt_c[None, :, :]
        return {
            "bio_draws": out_bio,
            "aff1024_ks": aff1024_ks,
            "aff205_ks": aff205_ks,
            "aff240_ks": aff240_ks,
            "oh1024_nlc": out_oh1024,
            "oh205_ncl": out_oh205,
            "oh240_ncl": out_oh240,
            "spans1024_bounds": spans1024_bounds,
            "spans205_bounds": spans205_bounds,
        }

    fn = _phase4_kernel("immunoaso_sync_mc_project_and_bio", use_cpp)
    seed_u64 = int(mc_seed) & 0xFFFFFFFFFFFFFFFF
    if fn is not None:
        wt_buf = _sequence_buffer(seqs1024, 1024)
        null_f32 = ctypes.POINTER(ctypes.c_float)()
        fn(
            wt_buf,
            coords_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            anc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bio_wt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            K,
            is_minus,
            g_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_gpos,
            M,
            ctypes.c_uint64(seed_u64),
            1 if out_oh1024 is not None else 0,
            1 if out_oh205 is not None else 0,
            1 if out_oh240 is not None else 0,
            aff1024_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            aff205_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            aff240_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_bio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_oh1024.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_oh1024 is not None else null_f32,
            out_oh205.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_oh205 is not None else null_f32,
            out_oh240.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_oh240 is not None else null_f32,
        )
        return {
            "bio_draws": out_bio,
            "aff1024_ks": aff1024_ks,
            "aff205_ks": aff205_ks,
            "aff240_ks": aff240_ks,
            "oh1024_nlc": out_oh1024,
            "oh205_ncl": out_oh205,
            "oh240_ncl": out_oh240,
            "spans1024_bounds": spans1024_bounds,
            "spans205_bounds": spans205_bounds,
        }

    # Pure-Python reference fallback
    out_bio[:] = bio_wt_c[None, :, :]
    m_idx = np.arange(M, dtype=np.uint64)[:, None]
    g_u = g_pos.astype(np.uint64)[None, :]
    h_m = _splitmix64_np(np.uint64(seed_u64) ^ _splitmix64_np(m_idx))
    rand_g = ((_splitmix64_np(h_m ^ _splitmix64_np(g_u)) >> np.uint64(62)) & np.uint64(3)).astype(np.int64)
    dna_alpha = np.array(["A", "C", "G", "T"], dtype="<U1")
    rows_m = np.arange(M)[:, None]

    for sl1024, k in enumerate(aff1024_ks):
        cs0 = int(coords_c[k]) - 1
        if not is_minus:
            w_lo, w_hi = cs0 - 512, cs0 + 512
            in_w = (g_pos >= w_lo) & (g_pos < w_hi)
            s_idx = (g_pos[in_w] - w_lo).astype(np.int64)
            s_bases = rand_g[:, in_w]
        else:
            w_lo, w_hi = cs0 - 511, cs0 + 513
            in_w = (g_pos >= w_lo) & (g_pos < w_hi)
            s_idx = ((w_hi - 1) - g_pos[in_w]).astype(np.int64)
            s_bases = 3 - rand_g[:, in_w]
        order = np.argsort(s_idx)
        s_idx = s_idx[order]
        s_bases = s_bases[:, order]

        wt_oh = seq_to_onehot_ncl(seqs1024[k])
        batch_ncl = np.repeat(wt_oh[None, :, :], M, axis=0)
        batch_ncl[:, :, s_idx] = 0.0
        batch_ncl[rows_m, s_bases, s_idx[None, :]] = 1.0
        if out_oh1024 is not None:
            out_oh1024[sl1024] = np.transpose(batch_ncl, (0, 2, 1))
        sl205 = int(aff205_map[k])
        if out_oh205 is not None and sl205 >= 0:
            s205_lo = min(max(int(anc_c[k]) - 70, 0), 1024 - 205)
            out_oh205[sl205] = batch_ncl[:, :, s205_lo : s205_lo + 205]
        sl240 = int(aff240_map[k])
        if out_oh240 is not None and sl240 >= 0:
            out_oh240[sl240] = batch_ncl[:, :, 392:632]

        wt_chars = np.array(list(seqs1024[k]), dtype="<U1")
        sub_chars = dna_alpha[s_bases]
        for m in range(M):
            chars = wt_chars.copy()
            chars[s_idx] = sub_chars[m]
            out_bio[m, k], _ = compute_bio_from_seq1024("".join(chars.tolist()))

    return {
        "bio_draws": out_bio,
        "aff1024_ks": aff1024_ks,
        "aff205_ks": aff205_ks,
        "aff240_ks": aff240_ks,
        "oh1024_nlc": out_oh1024,
        "oh205_ncl": out_oh205,
        "oh240_ncl": out_oh240,
        "spans1024_bounds": spans1024_bounds,
        "spans205_bounds": spans205_bounds,
    }


def softmax_prob_mix_summary_f64(
    s_wt: np.ndarray,
    s_draws: np.ndarray,
    wui_w: np.ndarray,
    target_pas_idx: int,
    thetas: Sequence[float] | np.ndarray,
    use_cpp: bool = True,
) -> np.ndarray:
    """
    Strict IEEE float64 probability-space mixing across one or more occupancy
    weights `thetas` from shared WT logits `s_wt: (K,)` and bound draws `s_draws: (M, K)`.
    Returns float64 array of shape `(len(thetas), 12)`.
    """
    s_wt_arr = np.asarray(s_wt, dtype=np.float64)
    if s_wt_arr.ndim != 1 or s_wt_arr.shape[0] < 1:
        raise ValueError(f"s_wt must be a non-empty 1D array, got shape {s_wt_arr.shape}")
    s_wt64 = np.ascontiguousarray(s_wt_arr, dtype=np.float64)
    K = int(s_wt64.shape[0])
    s_dr_arr = np.asarray(s_draws, dtype=np.float64)
    if s_dr_arr.ndim == 1:
        s_dr_arr = s_dr_arr[None, :]
    elif s_dr_arr.ndim != 2:
        raise ValueError(f"s_draws must be 1D or 2D, got shape {s_dr_arr.shape}")
    s_dr64 = np.ascontiguousarray(s_dr_arr, dtype=np.float64)
    M = int(s_dr64.shape[0])
    if M < 1 or s_dr64.shape[1] != K:
        raise ValueError(f"s_draws must have shape (M >= 1, K={K}), got {s_dr64.shape}")
    wui_arr = np.asarray(wui_w, dtype=np.float64)
    if wui_arr.ndim != 1 or wui_arr.shape[0] != K:
        raise ValueError(f"wui_w must be 1D of length K={K}, got shape {wui_arr.shape}")
    wui_w64 = np.ascontiguousarray(wui_arr, dtype=np.float64)
    t_idx = int(target_pas_idx)
    if not (0 <= t_idx < K):
        raise ValueError(f"target_pas_idx must be in [0, {K}), got {t_idx}")
    th_arr = np.ascontiguousarray(thetas, dtype=np.float64).reshape(-1)
    n_th = int(th_arr.shape[0])
    out = np.empty((n_th, 12), dtype=np.float64)
    if n_th == 0:
        return out

    fn = _phase4_kernel("softmax_prob_mix_summary_f64", use_cpp)
    if fn is not None:
        fn(s_wt64, s_dr64, wui_w64, M, K, t_idx, th_arr, n_th, out)
        return out

    # Pure-Python strict IEEE float64 fallback
    s_t_wt = float(s_wt64[target_pas_idx])
    s_t_bound_mean = float(np.mean(s_dr64[:, target_pas_idx]))
    if K == 1:
        sig = lambda z: float(1.0 / (1.0 + math.exp(-z))) if z >= 0.0 else float(math.exp(z) / (1.0 + math.exp(z)))
        q_wt = sig(float(s_wt64[0]))
        q_bound_mean = float(np.mean([sig(float(v)) for v in s_dr64[:, 0]]))
        for ti, raw_th in enumerate(th_arr):
            th = float(np.clip(raw_th, 0.0, 1.0))
            q_obs = (1.0 - th) * q_wt + th * q_bound_mean
            out[ti] = [
                s_t_wt,
                (1.0 - th) * s_t_wt + th * s_t_bound_mean,
                th * (s_t_wt - s_t_bound_mean),
                q_wt,
                q_obs,
                q_wt - q_obs,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        return out

    def _lse(x, axis=-1):
        mx = np.max(x, axis=axis, keepdims=True)
        return np.squeeze(mx + np.log(np.sum(np.exp(x - mx), axis=axis, keepdims=True)), axis=axis)

    def _sm(x):
        xm = x - np.max(x, axis=-1, keepdims=True)
        ex = np.exp(xm)
        return ex / np.sum(ex, axis=-1, keepdims=True)

    p_wt = _sm(s_wt64)
    p_bound_mean = np.mean(_sm(s_dr64), axis=0)
    wui_wt = float(np.dot(p_wt, wui_w64))
    wui_bm = float(np.dot(p_bound_mean, wui_w64))
    other = np.ones(K, dtype=bool)
    other[target_pas_idx] = False
    lse_all_wt = float(_lse(s_wt64, axis=-1))
    lse_other_wt = float(_lse(s_wt64[other], axis=-1))
    d_t_wt = float(s_wt64[target_pas_idx] - lse_other_wt)
    log_p_wt_t = float(s_wt64[target_pas_idx] - lse_all_wt)
    log_q_wt_t = float(lse_other_wt - lse_all_wt)

    lse_all_dr = _lse(s_dr64, axis=-1)
    lse_other_dr = _lse(s_dr64[:, other], axis=-1)
    log_p_bound_t = float(_lse(s_dr64[:, target_pas_idx] - lse_all_dr, axis=0) - math.log(M))
    log_q_bound_t = float(_lse(lse_other_dr - lse_all_dr, axis=0) - math.log(M))
    wt_t_pau = float(p_wt[target_pas_idx])
    bm_t_pau = float(p_bound_mean[target_pas_idx])

    for ti, raw_th in enumerate(th_arr):
        th = float(np.clip(raw_th, 0.0, 1.0))
        aso_t_pau = (1.0 - th) * wt_t_pau + th * bm_t_pau
        wui_obs = (1.0 - th) * wui_wt + th * wui_bm
        if th <= 0.0:
            d_t_obs = d_t_wt
        elif th >= 1.0:
            d_t_obs = float(log_p_bound_t - log_q_bound_t)
        else:
            l1 = math.log(1.0 - th)
            lt = math.log(th)
            d_t_obs = float(
                np.logaddexp(l1 + log_p_wt_t, lt + log_p_bound_t)
                - np.logaddexp(l1 + log_q_wt_t, lt + log_q_bound_t)
            )
        out[ti] = [
            s_t_wt,
            (1.0 - th) * s_t_wt + th * s_t_bound_mean,
            th * (s_t_wt - s_t_bound_mean),
            wt_t_pau,
            aso_t_pau,
            wt_t_pau - aso_t_pau,
            d_t_wt,
            d_t_obs,
            d_t_wt - d_t_obs,
            wui_wt,
            wui_obs,
            wui_obs - wui_wt,
        ]
    return out
