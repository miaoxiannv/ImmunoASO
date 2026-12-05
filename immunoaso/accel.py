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


def compute_pas_geo_exact(coords, use_cpp=True):
    pos = np.ascontiguousarray(coords, dtype=np.int64)
    if pos.ndim != 1 or not len(pos):
        raise ValueError("expected at least one PAS coordinate")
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
