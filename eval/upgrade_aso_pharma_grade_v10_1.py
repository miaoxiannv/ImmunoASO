#!/usr/bin/env python3
"""
ImmunoASO-v10.1 Pharma-Grade Steric-Blocking ASO Upgrade (Zero Retraining!)
===========================================================================
Reference standards: eSkip-Finder, n-Lorem / N=1 Collaborative, Roche, Pfizer/Biogen PFRED.
  --phase gpu   : Frozen v10.1 (float32) 2-nt dense hotspot scan + 15-bp moving average +
                  n-Lorem hard sequence filters + ViennaRNA decomposed thermodynamics &
                  seed accessibility + true ViennaRNA hc_add_up (max_bp_span=150)
                  co-transcriptional refolding coupled inference + cryptic PAS escape check.
  --phase local : GGGenome (hg38, d<=2 incl. 1-nt bulge) intersected with GENCODE v46 full
                  pre-mRNA (exons+introns+ncRNA+5kb downstream termination window) +
                  Roche ΔΔG_margin + RefSeq mRNA off-targets + Ensembl gnomAD common SNP
                  check (MAF>=1%) + UCSC macFas5/mm39 cross-species alignment + MASON
                  dinucleotide-preserving GC-stratified negative controls (LowGC & MidGC).
"""
import argparse
import bisect
import csv
import gc
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "runs" / "v10_1_pharma_upgrade"

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE
MAX_PAS = 16
LOCAL_WIN = 512
MAX_SHIFT_BINS = 32
PAD = MAX_SHIFT_BINS * BIN_SIZE
FULL_LEN = SEQ_LEN + 2 * PAD
IN_CH = 7
ALL_HU = {f"chr{i}" for i in range(1, 23)}

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

_NN_DG = np.zeros((5, 5), dtype=np.float32)
_NN_DG[0, 0] = 0.93; _NN_DG[0, 1] = 2.24; _NN_DG[0, 2] = 2.08; _NN_DG[0, 3] = 1.10
_NN_DG[1, 0] = 2.11; _NN_DG[1, 1] = 3.26; _NN_DG[1, 2] = 2.36; _NN_DG[1, 3] = 2.08
_NN_DG[2, 0] = 2.35; _NN_DG[2, 1] = 3.42; _NN_DG[2, 2] = 3.26; _NN_DG[2, 3] = 2.24
_NN_DG[3, 0] = 1.33; _NN_DG[3, 1] = 2.35; _NN_DG[3, 2] = 2.11; _NN_DG[3, 3] = 0.93
_NN_DG /= 3.42

_PAIR_W = np.zeros((5, 5), dtype=np.float32)
_PAIR_W[0, 3] = 0.67; _PAIR_W[3, 0] = 0.67
_PAIR_W[1, 2] = 1.00; _PAIR_W[2, 1] = 1.00
_PAIR_W[2, 3] = 0.33; _PAIR_W[3, 2] = 0.33
_HAIRPIN_SPANS = (7, 9, 11, 13, 17, 21, 27, 35)

PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}

# Explicit empirical chemistry modification energy constants (literature-derived, never hidden!)
DG_MOE_PER_NT = -0.35   # 2'-O-MOE stabilization (~ -0.35 kcal/mol/nt, Freier & Altmann / Geary)
DG_5MC_PER_C = -0.50    # 5-methylcytosine stabilization (~ -0.50 kcal/mol per 5mC nucleotide)
DG_PS_PER_LINK = +0.15  # Phosphorothioate backbone destabilization penalty (~ +0.15 kcal/mol/linkage)

ROCHE_SWEET_LO = -38.0
ROCHE_SWEET_HI = -24.0
ROCHE_OVERBIND_WARN = -40.0

PRIORITY_5 = {
    "IFNAR1": ("Tier-1 Lead (SLE Type-I IFN, chr21 ZL)", True),
    "IFNAR2": ("Tier-1 Lead (SLE Type-I IFN, chr21 ZL)", True),
    "IKZF1":  ("Tier-1 Lead (SLE GWAS Hub)", False),
    "MAPK1":  ("Indication-Restricted (RA Synovial/Macrophage Only, chr22 ZL)", True),
    "CD40":   ("Secondary Target (SLE/RA B-Cell, Short 891-bp dUTR, chr20 ZL)", True),
}

OTHER_10 = {
    "MAVS":  ("Innate RNA / SLE", True),
    "RUNX1": ("Treg / RA-SLE", True),
    "STAT1": ("Type-I IFN / SLE", False),
    "STAT6": ("Th2 / Allergy", False),
    "TRAF6": ("NF-kB / SLE-RA", False),
    "IRF7":  ("Type-I IFN / SLE", False),
    "OAS1":  ("Type-I IFN / SLE", False),
    "LYN":   ("B-Cell / SLE", False),
    "GATA3": ("Th2 / Autoimm", False),
    "DHX9":  ("Innate RNA / SLE", False),
}


def rc(seq: str) -> str:
    return seq.upper().translate(COMP_DNA)[::-1]


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    cs = np.empty(len(arr) + 2 * pad + 1, dtype=np.float32)
    cs[0] = 0.0
    np.cumsum(np.pad(arr, (pad, pad), mode="edge"), out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def compute_rna_struct_tracks(seq_u8: np.ndarray):
    L = len(seq_u8)
    nn_ = np.empty(L, dtype=np.float32)
    nn_[:-1] = _NN_DG[seq_u8[:-1], seq_u8[1:]]
    nn_[-1] = nn_[-2]
    ch6 = _moving_avg(nn_, 31)
    ch5 = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        sm = _moving_avg(_PAIR_W[seq_u8[:-d], seq_u8[d:]], 5)
        np.maximum(ch5[:-d], sm, out=ch5[:-d])
        np.maximum(ch5[d:], sm, out=ch5[d:])
    return ch5, ch6


def compute_cis_motifs_at_pos(raw_seq: str, pas_bp: int):
    L = len(raw_seq)
    up_seg = raw_seq[max(0, pas_bp - 42):max(0, pas_bp - 8)]
    hex_sc = max((PAS_HEXAMERS.get(up_seg[i:i + 6], 0.0) for i in range(max(0, len(up_seg) - 5))), default=0.0)
    ugua_cnt = raw_seq[max(0, pas_bp - 110):max(0, pas_bp - 25)].count("TGTA")
    dse_win = raw_seq[min(L, pas_bp + 4):min(L, pas_bp + 48)]
    dse_u = dse_win.count("T") / max(len(dse_win), 1)
    dse_gu = (dse_win.count("GT") + dse_win.count("TG")) / max(len(dse_win), 1)
    return hex_sc, min(ugua_cnt / 4.0, 1.0), dse_u, dse_gu


def nlorem_sequence_audit(aso_dna: str) -> dict:
    """Strict n-Lorem / N=1 Collaborative sequence liability filter + TLR7/8/9 motif score."""
    s = aso_dna.upper()
    s_rna = s.replace("T", "U")
    L = len(s)
    gc = (s.count("G") + s.count("C")) / max(L, 1)
    pur = (s.count("A") + s.count("G")) / max(L, 1)
    pyr = (s.count("C") + s.count("T")) / max(L, 1)

    max_poly_y = max((len(m.group(0)) for m in re.finditer(r"[CT]+", s)), default=0)
    max_g_run = max((len(m.group(0)) for m in re.finditer(r"G+", s)), default=0)
    max_hp = max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", s)), default=0)
    cnt = Counter(s)
    h1 = -sum((c / L) * math.log2(c / L) for c in cnt.values())
    max_di = 1
    for i in range(L - 1):
        di = s[i:i + 2]
        if di[0] == di[1]:
            continue
        k = 1
        while i + 2 * (k + 1) <= L and s[i + 2 * k:i + 2 * (k + 1)] == di:
            k += 1
        if k > max_di:
            max_di = k

    fail_reasons = []
    if max_poly_y >= 8 or pyr >= 0.85:
        fail_reasons.append(f"polyY(run={max_poly_y},frac={pyr*100:.0f}%)")
    if max_g_run >= 3:
        fail_reasons.append(f"G_run>={max_g_run}")
    if max_hp >= 5:
        fail_reasons.append(f"homopol>={max_hp}")
    if h1 < 1.50:
        fail_reasons.append(f"lowH1({h1:.2f})")
    if max_di >= 4:
        fail_reasons.append(f"dinucRep({max_di}x)")
    if pur >= 0.85:
        fail_reasons.append(f"purine({pur*100:.0f}%)")

    tlr78_hits = (
        s_rna.count("UGUGU") * 3.0 + s_rna.count("GUGU") * 2.0 +
        s_rna.count("UGU") * 1.0 + s_rna.count("UUUU") * 2.0 +
        s_rna.count("GU") * 0.25
    )
    tlr78_risk = min(1.0, tlr78_hits / 6.0)
    cpg_count = s.count("CG")
    gc_pen = max(0.0, 0.35 - gc) * 2.0 + max(0.0, gc - 0.65) * 2.0
    stealth = max(0.0, 1.0 - 0.55 * tlr78_risk - (0.25 if max_g_run >= 3 else 0.0) - (0.15 if max_hp >= 5 else 0.0) - 0.15 * gc_pen)

    return {
        "nlorem_seq_pass": len(fail_reasons) == 0,
        "nlorem_fail_reasons": "; ".join(fail_reasons) if fail_reasons else "PASS",
        "gc_pct": round(gc * 100.0, 1),
        "purine_pct": round(pur * 100.0, 1),
        "pyrimidine_pct": round(pyr * 100.0, 1),
        "max_poly_y_run": int(max_poly_y),
        "max_g_run": int(max_g_run),
        "max_homopol": int(max_hp),
        "max_dinuc_rep": int(max_di),
        "shannon_h1": round(float(h1), 3),
        "cpg_count": int(cpg_count),
        "tlr78_risk": round(float(tlr78_risk), 4),
        "stealth_score": round(float(stealth), 4),
    }


def target_cis_motifs(aso_dna: str) -> str:
    tgt = rc(aso_dna)
    hits = []
    for hx in PAS_HEXAMERS:
        if hx in tgt:
            hits.append(f"Hex:{hx.replace('T', 'U')}")
    if "TGTA" in tgt:
        hits.append("CFIm:UGUA")
    u_frac = tgt.count("T") / len(tgt)
    gu_cnt = tgt.count("GT") + tgt.count("TG")
    if u_frac >= 0.40 or gu_cnt >= 5:
        hits.append(f"DSE_U/GU(U={u_frac*100:.0f}%)")
    return "; ".join(hits) if hits else "RBP/Cis_Flank"


def to_idt_moe_ps(seq_5to3: str) -> str:
    """Uniform 2'-MOE + 5-methyl-C (i2MOErC/52MOErC/32MOErC) + full PS backbone."""
    toks = []; L = len(seq_5to3)
    for i, b in enumerate(seq_5to3.upper()):
        if i == 0: tok = f"/52MOEr{b}/"
        elif i == L - 1: tok = f"/32MOEr{b}/"
        else: tok = f"/i2MOEr{b}/"
        toks.append(tok + ("*" if i < L - 1 else ""))
    return "".join(toks)


def compute_pharma_thermo_and_seed(aso_dna: str, local_target_context_dna: str, tgt_rel_start: int):
    """
    Native ViennaRNA decomposed thermodynamics + local opening cost + 6-nt seed accessibility.
    Explicitly separates RNA/RNA duplex, target opening, self/dimer folding, and empirical
    2'-MOE / 5mC / PS modification terms (including PS destabilization penalty!).
    """
    import RNA

    aso_dna = aso_dna.upper()
    L = len(aso_dna)
    aso_rna = aso_dna.replace("T", "U")
    tgt_rna = rc(aso_dna).replace("T", "U")

    # 1. Native RNA/RNA duplex, ASO self-fold, ASO homodimer
    dg_duplex = float(RNA.duplexfold(aso_rna, tgt_rna).energy)
    _, dg_self = RNA.fold(aso_rna); dg_self = float(dg_self)
    _, dg_dimer = RNA.cofold(f"{aso_rna}&{aso_rna}"); dg_dimer = float(dg_dimer)

    # 2. Exact target local opening energy & 6-nt seed unpaired accessibility via ViennaRNA PF (max_bp_span=150)
    ctx_rna = local_target_context_dna.upper().replace("T", "U")
    md = RNA.md()
    md.max_bp_span = 150
    fc_wt = RNA.fold_compound(ctx_rna, md)
    _, mfe_wt = fc_wt.mfe()
    fc_wt.exp_params_rescale(mfe_wt)
    fc_wt.pf()
    bpp = fc_wt.bpp()  # 1-based upper-triangular matrix
    n_ctx = len(ctx_rna)
    p_paired = np.zeros(n_ctx, dtype=np.float64)
    for i in range(1, n_ctx + 1):
        row_i = bpp[i]
        for j in range(i + 1, min(n_ctx + 1, i + 151)):
            v = row_i[j]
            if v > 0.0:
                p_paired[i - 1] += v
                p_paired[j - 1] += v
    p_unp_tgt = np.clip(1.0 - p_paired[tgt_rel_start:tgt_rel_start + L], 0.0, 1.0)
    mean_tgt_unp = float(p_unp_tgt.mean())
    max_seed_unp = float(max(p_unp_tgt[s:s + 6].mean() for s in range(0, L - 5)))

    fc_con = RNA.fold_compound(ctx_rna, md)
    st_1b = int(tgt_rel_start) + 1
    for _pos in range(st_1b, min(n_ctx + 1, st_1b + int(L))):
        fc_con.hc_add_up(_pos, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS)
    _, mfe_con = fc_con.mfe()
    dg_open = max(0.0, float(mfe_con) - float(mfe_wt))

    # 3. Explicit chemical modification decomposition
    n_c = aso_dna.count("C")
    dg_moe = round(DG_MOE_PER_NT * L, 2)
    dg_5mc = round(DG_5MC_PER_C * n_c, 2)
    dg_ps = round(DG_PS_PER_LINK * (L - 1), 2)  # Positive = destabilizing penalty!

    dg_net = dg_duplex + dg_open + max(0.0, -dg_self) + dg_moe + dg_5mc + dg_ps
    in_sweet_spot = (ROCHE_SWEET_LO <= dg_net <= ROCHE_SWEET_HI)
    overbind_warn = (dg_net < ROCHE_OVERBIND_WARN)
    thermo_gate_pass = (dg_self >= -3.5) and (dg_dimer >= -14.0) and (dg_net <= -20.0) and (max_seed_unp >= 0.35)

    # Roche sweet-spot scoring: peaks inside [-38, -24], gently penalizes <-40 over-affinity risk!
    if ROCHE_SWEET_LO <= dg_net <= ROCHE_SWEET_HI:
        aff_sc = 1.0
    elif dg_net > ROCHE_SWEET_HI:
        aff_sc = float(np.clip((-dg_net - 16.0) / 8.0, 0.0, 1.0))
    else:
        aff_sc = float(np.clip(1.0 - (-dg_net - 38.0) / 14.0, 0.45, 1.0))
    t_sc = aff_sc * (1.0 if dg_self >= -3.5 else 0.70) * (1.0 if dg_dimer >= -14.0 else 0.70) * (0.7 + 0.3 * min(max_seed_unp / 0.65, 1.0))

    return {
        "dg_duplex_kcal": round(dg_duplex, 2),
        "dg_open_kcal": round(dg_open, 2),
        "dg_aso_self_kcal": round(dg_self, 2),
        "dg_aso_dimer_kcal": round(dg_dimer, 2),
        "dg_moe_kcal": dg_moe,
        "dg_5mc_kcal": dg_5mc,
        "dg_ps_penalty_kcal": dg_ps,
        "dg_net_kcal": round(dg_net, 2),
        "mean_target_unpaired_prob": round(mean_tgt_unp, 4),
        "max_seed_unpaired_prob": round(max_seed_unp, 4),
        "in_roche_sweet_spot": bool(in_sweet_spot),
        "high_affinity_offtarget_warning": bool(overbind_warn),
        "thermo_gate_pass": bool(thermo_gate_pass),
        "thermo_score": round(float(t_sc), 4),
    }


def compute_cotrans_bpp_profile(rna_seq: str, hc_up_span=None, max_bp_span: int = 150) -> np.ndarray:
    """Compute exact per-base pairing probability via ViennaRNA PF with optional hc_add_up hard constraint."""
    import RNA

    n = len(rna_seq)
    md = RNA.md()
    md.max_bp_span = max_bp_span
    fc = RNA.fold_compound(rna_seq, md)
    if hc_up_span is not None:
        st_1based, length = hc_up_span
        st1 = int(st_1based)
        for _pos in range(st1, min(n + 1, st1 + int(length))):
            fc.hc_add_up(_pos, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    bpp = fc.bpp()
    p_pair = np.zeros(n, dtype=np.float32)
    for i in range(1, n + 1):
        row_i = bpp[i]
        hi = min(n + 1, i + max_bp_span + 1)
        for j in range(i + 1, hi):
            v = row_i[j]
            if v > 0.0:
                p_pair[i - 1] += v
                p_pair[j - 1] += v
    return np.clip(p_pair, 0.0, 1.0)


def build_v10_single(raw_seq, seq_u8, pc_sp, pas_bps, shift_bp=PAD, precomp_struct=None, duplex_span=None, struct_override=None):
    L = len(seq_u8)
    s0 = max(0, min(L - SEQ_LEN, shift_bp))
    seq_win = seq_u8[s0:s0 + SEQ_LEN]
    raw_win = raw_seq[s0:s0 + SEQ_LEN]

    x = np.zeros((IN_CH, SEQ_LEN), dtype=np.float32)
    for b in range(4):
        x[b, seq_win == b] = 1.0
    for rs, re_, sc in pc_sp:
        a, b_ = max(0, rs - s0), min(SEQ_LEN, re_ - s0)
        if b_ > a:
            x[4, a:b_] = np.maximum(x[4, a:b_], sc)
    if struct_override is not None:
        x[5] = struct_override[0]
        x[6] = struct_override[1]
    elif precomp_struct is not None:
        x[5] = precomp_struct[0][s0:s0 + SEQ_LEN]
        x[6] = precomp_struct[1][s0:s0 + SEQ_LEN]
    else:
        x[5], x[6] = compute_rna_struct_tracks(seq_win)

    if duplex_span is not None:
        ds, de = duplex_span
        x[0:4, ds:de] = 0.0
        x[5, ds:de] = 1.0

    K = len(pas_bps)
    sp_pos = np.zeros(MAX_PAS, dtype=np.int64)
    sg = np.zeros((MAX_PAS, 18), dtype=np.float32)
    sm = np.zeros(MAX_PAS, dtype=np.bool_)
    lc = np.zeros((MAX_PAS, IN_CH, LOCAL_WIN), dtype=np.float32)

    adj_bps = [int(np.clip(bp - s0, 0, SEQ_LEN - 1)) for bp in pas_bps]
    span = max(float(adj_bps[-1] - adj_bps[0]), 1.0) if K >= 2 else 1.0
    first_bp = adj_bps[0]
    half_loc = LOCAL_WIN // 2
    for k in range(K):
        bp = adj_bps[k]
        sp_pos[k] = bp
        sm[k] = True
        s_c = bp - half_loc; e_c = s_c + LOCAL_WIN
        src_s, src_e = max(0, s_c), min(SEQ_LEN, e_c)
        lc[k, :, src_s - s_c:src_s - s_c + (src_e - src_s)] = x[:, src_s:src_e]

        d_prev = float(bp - adj_bps[k - 1]) if k > 0 else 0.0
        d_next = float(adj_bps[k + 1] - bp) if k < K - 1 else 0.0
        w0, w1 = max(0, bp - 40), min(SEQ_LEN, bp + 40)
        hex_sc, ugua_n, dse_u, dse_gu = compute_cis_motifs_at_pos(raw_win, bp)
        ext = raw_win[first_bp:bp] if bp > first_bp else ""
        el = len(ext)
        are = (ext.count("ATTTA") / max(el / 100.0, 1.0)) if el > 0 else 0.0
        egc = (ext.count("G") + ext.count("C")) / max(el, 1) if el > 0 else 0.45
        eu = ext.count("T") / max(el, 1) if el > 0 else 0.25
        sg[k] = [
            k / max(K - 1, 1), 1.0 if k == 0 else 0.0, 1.0 if k == K - 1 else 0.0,
            math.log1p(d_prev) / 9.0, math.log1p(d_next) / 9.0,
            float(bp - first_bp) / span, math.log1p(float(adj_bps[-1] - bp)) / 9.0,
            float(x[4, w0:w1].mean()), float(1.0 - x[5, w0:w1].mean()), float(x[6, w0:w1].mean()),
            hex_sc, ugua_n, dse_u, dse_gu,
            math.log1p(el) / 9.0, min(are, 2.0) / 2.0, egc, eu,
        ]
    return x, lc, sp_pos, sg, sm


def find_or_dl(fname: str, urls, min_bytes: int = 50000) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dst = DATA_DIR / fname
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return dst
    for u in urls:
        print(f"  [Download] {fname}", flush=True)
        cmd = ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "25", "--max-time", "240"]
        if "hgdownload.soe.ucsc.edu" in u:
            cmd += ["--resolve", "hgdownload.soe.ucsc.edu:443:128.114.119.163"]
        cmd += ["-o", str(dst), u]
        r = subprocess.run(cmd)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            return dst
    raise RuntimeError(f"Failed to fetch {fname}")


def run_phase_gpu():
    import py2bit
    import torch
    import torch.nn.functional as F
    from immunoaso.models.v10_causal_apa import ImmunoASOv10

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Section 2 GPU] Pharma-Grade Dense 2-nt Scan + 15-bp MA + ViennaRNA hc_add_up Refolding (Device={device}) ===", flush=True)

    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    ucsc_basic = find_or_dl("wgEncodeGencodeBasicV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeBasicV46.txt.gz"], 1_000_000)
    ucsc_attrs = find_or_dl("wgEncodeGencodeAttrsV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV46.txt.gz"], 1_000_000)
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])

    ckpt_p = CKPT_DIR / "immunoaso_v10_1_causal_apa_fp16.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    rbp_names = ck["rbp_names"]
    model = ImmunoASOv10(in_channels=IN_CH, n_rbps=len(rbp_names), geom_dim=18, d_global=512, d_site=512, d_edge=64,
                         n_global_layers=8, n_comp_layers=4, n_heads=8, dropout=0.20, drop_path=0.15)
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(sd_fp32, strict=True)
    model = model.to(device).float().eval()

    # Gene map
    tx_to_gene = {}
    with gzip.open(ucsc_attrs, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5: tx_to_gene[c[4]] = (c[0].split(".")[0], c[1])
    gene_agg = {}
    with gzip.open(ucsc_basic, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or c[2] not in ALL_HU: continue
            tx_id, ch, sd, s, e, gn_fb = c[1], c[2], c[3], int(c[4]), int(c[5]), c[12]
            gid, gname = tx_to_gene.get(tx_id, (None, gn_fb))
            if not gid: continue
            key = (ch, sd, gid)
            if key not in gene_agg: gene_agg[key] = [s, e, gname]
            else:
                if s < gene_agg[key][0]: gene_agg[key][0] = s
                if e > gene_agg[key][1]: gene_agg[key][1] = e
    gene_spans = defaultdict(list)
    for (ch, sd, gid), (s, e, gname) in gene_agg.items():
        gene_spans[(ch, sd)].append((s, e, gid, gname))
    for k in gene_spans: gene_spans[k].sort(key=lambda z: z[0])
    gene_st = {k: [x[0] for x in v] for k, v in gene_spans.items()}
    del tx_to_gene, gene_agg; gc.collect()

    def lookup_gene_name(ch, sd, mid):
        gs = gene_spans.get((ch, sd))
        if not gs: return ""
        sts = gene_st[(ch, sd)]
        lo = max(0, bisect.bisect_right(sts, mid) - 40); hi = min(len(gs), bisect.bisect_right(sts, mid) + 2)
        best_gn, best_span = "", 10**12
        for s, e, _, gn in gs[lo:hi]:
            if s - 2000 <= mid <= e + 2000 and (e - s) < best_span:
                best_span = e - s; best_gn = gn
        return best_gn

    pc_raw = defaultdict(list)
    with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.split("\t")
            if len(c) < 6 or c[1] not in ALL_HU: continue
            pc_raw[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
    pc_arr = {}
    for ch, v in pc_raw.items():
        v.sort(key=lambda z: z[0])
        pc_arr[ch] = (np.array([x[0] for x in v], dtype=np.int32), np.array([x[1] for x in v], dtype=np.int32), np.array([x[2] for x in v], dtype=np.float16))
    del pc_raw; gc.collect()

    def extract_pc_spans(ch, sd, s0, e0, full_len):
        tup = pc_arr.get(ch)
        if tup is None: return []
        sts, eds, scs = tup
        lo = max(0, int(np.searchsorted(sts, s0 - 5000, side="left")))
        hi = int(np.searchsorted(sts, e0, side="right"))
        spans = []
        for idx in range(lo, hi):
            a = int(sts[idx]); b = int(eds[idx])
            if b <= s0 or a >= e0: continue
            rs, re_ = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
            if re_ > rs: spans.append((rs, re_, float(scs[idx])))
        return spans

    all_15 = {**PRIORITY_5, **OTHER_10}
    by_cs = defaultdict(list)
    with gzip.open(hu_bed, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE": continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in ALL_HU: continue
            rep = int(c[3].split(":")[1]); tpm = float(c[4])
            if tpm < 0.05: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(str(hu_2bit)); clens = tb.chroms()
    rec_by_gene = {}
    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else:
                if len(cur) >= 2: loci.append(cur)
                cur = [it]
        if len(cur) >= 2: loci.append(cur)
        clen = clens.get(ch, 0)
        for loc in loci:
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 2.0: continue
            loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            if len(loc_sorted) > MAX_PAS:
                top_i = sorted(np.argsort([x[1] for x in loc_sorted])[-MAX_PAS:])
                loc_sorted = [loc_sorted[i] for i in top_i]
            tot_tpm = sum(x[1] for x in loc_sorted)
            c_min, c_max = min(x[0] for x in loc_sorted), max(x[0] for x in loc_sorted)
            if c_max - c_min > SEQ_LEN - 2048: continue
            mid = (c_min + c_max) // 2
            gname = lookup_gene_name(ch, sd, mid).upper()
            if gname not in all_15: continue
            if gname in rec_by_gene and tot_tpm <= rec_by_gene[gname]["tot_tpm"]: continue
            s0, e0 = mid - HALF - PAD, mid + HALF + PAD
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != FULL_LEN or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, FULL_LEN - 1)) for rep, _ in loc_sorted]
            paus = np.array([x[1] / tot_tpm for x in loc_sorted], dtype=np.float32)
            seq_u8_full = BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)]
            ch5_f, ch6_f = compute_rna_struct_tracks(seq_u8_full)
            rec_by_gene[gname] = {
                "gene": gname, "ch": ch, "sd": sd, "s0": s0, "e0": e0, "K": len(pas_bps),
                "tot_tpm": tot_tpm, "paus": paus, "raw_seq": raw_seq, "seq_u8": seq_u8_full,
                "struct": (ch5_f, ch6_f), "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "pas_bps": pas_bps,
            }
    print(f"  [Targets Mapped] {len(rec_by_gene)}/15 autoimmune targets ready.", flush=True)

    refolded_pool = []
    hotspot_profiles = {}
    all_scan_stats = {}

    for gene, (tier_desc, is_zl) in list(PRIORITY_5.items()) + list(OTHER_10.items()):
        rec = rec_by_gene.get(gene)
        if rec is None:
            print(f"  [WARN] Missing {gene}", flush=True); continue
        is_prio = gene in PRIORITY_5
        step = 2 if is_prio else 6
        offsets = list(range(-180, 121, step))

        raw_full = rec["raw_seq"]; seq_u8 = rec["seq_u8"]; K = rec["K"]
        prox_i = int(np.argmax(rec["paus"][:-1]))
        dist_i = K - 1
        prox_bp = int(rec["pas_bps"][prox_i]) - PAD

        x_wt, lc_wt, sp_wt, sg_wt, sm_wt = build_v10_single(raw_full, seq_u8, rec["pc_sp"], rec["pas_bps"], shift_bp=PAD, precomp_struct=rec["struct"])
        with torch.no_grad():
            o_wt = model(torch.from_numpy(x_wt[None]).to(device).float(), torch.from_numpy(lc_wt[None]).to(device).float(),
                         torch.from_numpy(sp_wt[None]).to(device), torch.from_numpy(sg_wt[None]).to(device).float(),
                         torch.from_numpy(sm_wt[None]).to(device))
        wt_p = F.softmax(o_wt["pau_logits"].float(), dim=-1)[0, :K].cpu().numpy()
        wt_rbp = o_wt["rbp_prob"][0].cpu().numpy()

        raw_win = raw_full[PAD:PAD + SEQ_LEN]
        bx, blc, bsp, bsg, bsm, metas = [], [], [], [], [], []
        for off in offsets:
            s_bp = prox_bp + off; e_bp = s_bp + 20
            if s_bp < 450 or e_bp > SEQ_LEN - 450: continue
            tgt_dna = raw_win[s_bp:e_bp]
            if "N" in tgt_dna: continue
            raw_m_full = raw_full[:PAD + s_bp] + ("N" * 20) + raw_full[PAD + e_bp:]
            seq_m_u8 = BASE_LUT[np.frombuffer(raw_m_full.encode("ascii"), dtype=np.uint8)]
            xm, lcm, spm, sgm, smm = build_v10_single(raw_m_full, seq_m_u8, rec["pc_sp"], rec["pas_bps"], shift_bp=PAD, duplex_span=(s_bp, e_bp))
            bx.append(xm); blc.append(lcm); bsp.append(spm); bsg.append(sgm); bsm.append(smm)
            # Compute exact hg38 0-based half-open genomic coordinates for this 20-nt target!
            if rec["sd"] == "+":
                hg38_s = rec["s0"] + PAD + s_bp
                hg38_e = rec["s0"] + PAD + e_bp
            else:
                hg38_s = rec["e0"] - (PAD + e_bp)
                hg38_e = rec["e0"] - (PAD + s_bp)
            # Sanity verify genomic sequence matches tgt_dna!
            gseq = tb.sequence(rec["ch"], hg38_s, hg38_e).upper()
            if rec["sd"] == "-":
                gseq = rc(gseq)
            assert gseq == tgt_dna, f"Coord mismatch on {gene}: {gseq} != {tgt_dna}"
            metas.append((off, s_bp, e_bp, tgt_dna, hg38_s, hg38_e))

        pm_list, rbp_list = [], []
        for st in range(0, len(bx), 8):
            ed = min(len(bx), st + 8)
            with torch.no_grad():
                om = model(torch.from_numpy(np.stack(bx[st:ed])).to(device).float(), torch.from_numpy(np.stack(blc[st:ed])).to(device).float(),
                           torch.from_numpy(np.stack(bsp[st:ed])).to(device), torch.from_numpy(np.stack(bsg[st:ed])).to(device).float(),
                           torch.from_numpy(np.stack(bsm[st:ed])).to(device))
            pm_list.append(F.softmax(om["pau_logits"].float(), dim=-1)[:, :K].cpu().numpy())
            rbp_list.append(om["rbp_prob"].cpu().numpy())
        pm_arr = np.concatenate(pm_list, 0); rbp_arr = np.concatenate(rbp_list, 0)

        # Compute 15-bp moving average of (-ΔProx_raw) over the scanned profile (eSkip-Finder hotspot curve!)
        dprox_raw_arr = np.array([float(pm_arr[ti, prox_i] - wt_p[prox_i]) for ti in range(len(metas))], dtype=np.float32)
        ma_win = 7 if step == 2 else 3  # 7 * 2nt = 14-16bp (~15 bp); 3 * 6nt = 18bp
        ma15_eff = _moving_avg(-dprox_raw_arr, ma_win)

        if is_prio:
            hotspot_profiles[gene] = [
                {"offset": int(metas[ti][0]), "dprox_raw": round(float(dprox_raw_arr[ti]), 4),
                 "ma15_suppression": round(float(ma15_eff[ti]), 4)}
                for ti in range(len(metas))
            ]

        # Score every tile with n-Lorem hard filters + ViennaRNA decomposed thermo + seed accessibility
        gene_tiles = []
        n_nlorem_pass = 0
        for ti, (off, s_bp, e_bp, tgt_dna, hg38_s, hg38_e) in enumerate(metas):
            aso_dna = rc(tgt_dna)
            nl = nlorem_sequence_audit(aso_dna)
            if nl["nlorem_seq_pass"]:
                n_nlorem_pass += 1
            d_prox_raw = float(pm_arr[ti, prox_i] - wt_p[prox_i])
            d_dist_raw = float(pm_arr[ti, dist_i] - wt_p[dist_i])
            # Cryptic PAS check on raw scan (any PAS other than prox_i and dist_i)
            other_k = [k for k in range(K) if k not in (prox_i, dist_i)]
            cryptic_raw = float(max((pm_arr[ti, k] - wt_p[k] for k in other_k), default=0.0))

            b0, b1 = max(0, s_bp // BIN_SIZE - 1), min(N_BINS, e_bp // BIN_SIZE + 2)
            rbp_delta = (wt_rbp[:, b0:b1] - rbp_arr[ti, :, b0:b1]).mean(axis=1)
            top_ri = np.argsort(rbp_delta)[-3:][::-1]
            rbp_str = "; ".join(f"{rbp_names[ri]}(-{rbp_delta[ri]:.2f})" for ri in top_ri if rbp_delta[ri] > 0.02) or "Core_CPA_Steric"

            gene_tiles.append({
                "ti": ti, "gene": gene, "tier_desc": tier_desc, "is_priority5": is_prio,
                "chrom": rec["ch"], "strand": rec["sd"], "zero_leakage_chr20_22": is_zl,
                "offset_from_ppas": int(off), "s_bp": int(s_bp), "e_bp": int(e_bp),
                "target_hg38_start": int(hg38_s), "target_hg38_end": int(hg38_e),
                "target_sense_5to3": tgt_dna, "aso_seq_5to3": aso_dna, "idt_2moe_5mc_ps": to_idt_moe_ps(aso_dna),
                "wt_prox_pau": round(float(wt_p[prox_i]), 4), "wt_dist_pau": round(float(wt_p[dist_i]), 4),
                "n_pas_in_locus": int(K),
                "delta_prox_raw": round(d_prox_raw, 4), "delta_dist_raw": round(d_dist_raw, 4),
                "hotspot_ma15_suppression": round(float(ma15_eff[ti]), 4),
                "cryptic_pas_raw_max_delta": round(cryptic_raw, 4),
                "cis_motifs": target_cis_motifs(aso_dna),
                "displaced_rbps": rbp_str, "top_evicted_rbp": rbp_names[int(top_ri[0])],
                **nl,
            })

        # Compute full ViennaRNA decomposed thermo + seed accessibility on top passing tiles
        passing_tiles = [t for t in gene_tiles if t["nlorem_seq_pass"] and t["delta_prox_raw"] < -0.02]
        # Rank by combined 15-bp moving average hotspot + raw suppression to select candidate pool for refolding!
        passing_tiles.sort(key=lambda z: -(0.60 * (-z["delta_prox_raw"]) + 0.40 * z["hotspot_ma15_suppression"]))
        # Keep top 40 for priority targets (to allow microwalk 2-4 nt clusters + backup for SNP/off-target drops), top 10 for others
        eval_pool = passing_tiles[:(40 if is_prio else 10)]
        for cand in eval_pool:
            ctx_s = max(0, cand["s_bp"] - 75); ctx_e = min(SEQ_LEN, cand["e_bp"] + 75)
            th = compute_pharma_thermo_and_seed(cand["aso_seq_5to3"], raw_win[ctx_s:ctx_e], cand["s_bp"] - ctx_s)
            cand.update(th)
            eff = max(0.0, -cand["delta_prox_raw"])
            hot = max(0.0, cand["hotspot_ma15_suppression"])
            cand["pre_refold_score"] = round(
                0.35 * min(eff / 0.30, 1.0) + 0.20 * min(hot / 0.25, 1.0) +
                0.25 * cand["thermo_score"] + 0.20 * cand["stealth_score"], 4
            )

        # Select Refolding Pool:
        # For Priority 5: top 22 candidates (ensures dense 2-4 nt microwalk coverage inside the 15-bp hotspot + secondary hotspots!)
        # For Other 10  : top 4 non-overlapping candidates
        eval_pool.sort(key=lambda z: -z["pre_refold_score"])
        if is_prio:
            refold_cands = eval_pool[:22]
        else:
            refold_cands = []
            for c in eval_pool:
                if all(abs(c["offset_from_ppas"] - x["offset_from_ppas"]) >= 12 for x in refold_cands):
                    refold_cands.append(c)
                    if len(refold_cands) >= 4: break

        # ======================================================================
        # STEP 2.3: TRUE VIENNARNA hc_add_up CO-TRANSCRIPTIONAL REFOLDING (max_bp_span=150)
        # ======================================================================
        # Compute WT 800-nt co-transcriptional bpp profile ONCE per gene!
        w_s = max(0, prox_bp - 400); w_e = min(SEQ_LEN, prox_bp + 400)
        wt_rna_800 = raw_win[w_s:w_e].replace("T", "U")
        bpp_wt_800 = compute_cotrans_bpp_profile(wt_rna_800, hc_up_span=None, max_bp_span=150)
        base_ch5 = x_wt[5].copy()
        base_ch6 = x_wt[6].copy()

        rx, rlc, rsp, rsg, rsm = [], [], [], [], []
        for cand in refold_cands:
            rel_s = cand["s_bp"] - w_s
            assert 0 <= rel_s and rel_s + 20 <= len(wt_rna_800)
            bpp_aso_800 = compute_cotrans_bpp_profile(wt_rna_800, hc_up_span=(rel_s + 1, 20), max_bp_span=150)
            delta_bpp = bpp_aso_800 - bpp_wt_800  # Exact physical refolding remodeling delta!

            # Measure flanking remodeling outside the 20-nt bound site (±150 nt)
            flank_mask = np.ones(len(delta_bpp), dtype=bool)
            flank_mask[rel_s:rel_s + 20] = False
            f_lo = max(0, rel_s - 150); f_hi = min(len(delta_bpp), rel_s + 170)
            flank_d = delta_bpp[f_lo:f_hi][flank_mask[f_lo:f_hi]]
            cand["refold_flank_max_abs_dbpp"] = round(float(np.abs(flank_d).max()) if len(flank_d) else 0.0, 4)
            cand["refold_flank_mean_abs_dbpp"] = round(float(np.abs(flank_d).mean()) if len(flank_d) else 0.0, 4)

            ch5_new = base_ch5.copy()
            ch5_new[w_s:w_e] = np.clip(ch5_new[w_s:w_e] + delta_bpp, 0.0, 1.0)
            ch6_new = base_ch6.copy()
            d_stack = _moving_avg(delta_bpp, 31)
            ch6_new[w_s:w_e] = np.clip(ch6_new[w_s:w_e] * (1.0 + 0.5 * d_stack), 0.0, 1.0)

            raw_m_full = raw_full[:PAD + cand["s_bp"]] + ("N" * 20) + raw_full[PAD + cand["e_bp"]:]
            seq_m_u8 = BASE_LUT[np.frombuffer(raw_m_full.encode("ascii"), dtype=np.uint8)]
            xm, lcm, spm, sgm, smm = build_v10_single(
                raw_m_full, seq_m_u8, rec["pc_sp"], rec["pas_bps"], shift_bp=PAD,
                duplex_span=(cand["s_bp"], cand["e_bp"]), struct_override=(ch5_new, ch6_new)
            )
            rx.append(xm); rlc.append(lcm); rsp.append(spm); rsg.append(sgm); rsm.append(smm)

        # Batched float32 inference on refolded structures!
        rpm_list = []
        for st in range(0, len(rx), 8):
            ed = min(len(rx), st + 8)
            with torch.no_grad():
                om = model(torch.from_numpy(np.stack(rx[st:ed])).to(device).float(), torch.from_numpy(np.stack(rlc[st:ed])).to(device).float(),
                           torch.from_numpy(np.stack(rsp[st:ed])).to(device), torch.from_numpy(np.stack(rsg[st:ed])).to(device).float(),
                           torch.from_numpy(np.stack(rsm[st:ed])).to(device))
            rpm_list.append(F.softmax(om["pau_logits"].float(), dim=-1)[:, :K].cpu().numpy())
        rpm_arr = np.concatenate(rpm_list, 0) if rpm_list else np.zeros((0, K))

        other_k = [k for k in range(K) if k not in (prox_i, dist_i)]
        for ci, cand in enumerate(refold_cands):
            d_prox_ref = float(rpm_arr[ci, prox_i] - wt_p[prox_i])
            d_dist_ref = float(rpm_arr[ci, dist_i] - wt_p[dist_i])
            cryptic_ref = float(max((rpm_arr[ci, k] - wt_p[k] for k in other_k), default=0.0))
            cand["delta_prox_refold"] = round(d_prox_ref, 4)
            cand["delta_dist_refold"] = round(d_dist_ref, 4)
            cand["refold_shift_vs_raw"] = round(d_prox_ref - cand["delta_prox_raw"], 4)
            cand["cryptic_pas_max_delta"] = round(cryptic_ref, 4)
            cand["cryptic_pas_escape_flag"] = bool(cryptic_ref >= 0.05)
            cand.pop("ti", None)
            refolded_pool.append(cand)

        best_c = min(refold_cands, key=lambda z: z["delta_prox_refold"]) if refold_cands else None
        all_scan_stats[gene] = {
            "n_tiles_scanned": len(metas), "step_nt": step, "n_nlorem_pass": n_nlorem_pass,
            "n_refolded": len(refold_cands),
            "n_cryptic_escape_flagged": sum(1 for c in refold_cands if c["cryptic_pas_escape_flag"]),
            "peak_ma15_suppression": round(float(ma15_eff.max()), 4),
            "peak_ma15_offset": int(metas[int(np.argmax(ma15_eff))][0]),
        }
        if best_c:
            print(f"  [{gene:6s}] Scanned={len(metas):3d} (step={step}nt) | nLoremPass={n_nlorem_pass:3d} | "
                  f"PeakMA15={all_scan_stats[gene]['peak_ma15_suppression']:.4f} @ {all_scan_stats[gene]['peak_ma15_offset']:+d}nt | "
                  f"BestRefold ΔProx_raw={best_c['delta_prox_raw']:+.4f} -> refold={best_c['delta_prox_refold']:+.4f} | "
                  f"CrypticMax={best_c['cryptic_pas_max_delta']:+.4f} | ΔG_net={best_c['dg_net_kcal']:.2f} | SeedUnp={best_c['max_seed_unpaired_prob']:.2f}", flush=True)

    (OUT_DIR / "gpu_refolded_candidates.json").write_text(json.dumps({
        "scan_stats": all_scan_stats,
        "hotspot_profiles_2nt": hotspot_profiles,
        "candidates": refolded_pool,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== [DONE Section 2 GPU] {len(refolded_pool)} refolded candidates saved in {time.time()-t0:.1f}s ===", flush=True)


# ==============================================================================
# SECTION 3, 4, 5: LOCAL WINDOWS CPU PHARMA-GRADE OFF-TARGET, PFRED & MASON SCRAMBLER
# ==============================================================================
def http_get_json(url: str, timeout: int = 25, retries: int = 2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ImmunoASO-PharmaGrade/1.1", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="ignore")), None
        except Exception as e:
            last_err = str(e)
            time.sleep(1.2 * (attempt + 1))
    return None, last_err


def query_gggenome_d2(target_sense_20nt: str, cache_dir: Path):
    """Query official GGGenome hg38 d<=2 (mismatches + 1-nt insertion/deletion bulges!) with polite caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"gg_{target_sense_20nt}.json"
    if cf.exists():
        data = json.loads(cf.read_text(encoding="utf-8"))
        if data.get("_ok"):
            return data["payload"], None
    url = f"https://gggenome.dbcls.jp/hg38/2/{target_sense_20nt}.json"
    time.sleep(1.05)  # Strict polite rate-limit (~1 req/sec)
    payload, err = http_get_json(url, timeout=30, retries=2)
    if err is not None or not isinstance(payload, dict) or payload.get("error", "none") != "none":
        return None, err or str(payload.get("error") if isinstance(payload, dict) else "invalid_response")
    cf.write_text(json.dumps({"_ok": True, "payload": payload}), encoding="utf-8")
    return payload, None


def build_gencode_premRNA_termwin_index(ucsc_basic_gz: Path, ucsc_attrs_gz: Path, term_win_bp: int = 5000):
    """
    Build exact GENCODE v46 full gene-body index (exons + ALL introns + ncRNAs + 5-kb downstream
    Pol II transcription termination window) keyed by (chrom, strand).
    """
    tx_to_info = {}
    with gzip.open(ucsc_attrs_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 6:
                tx_to_info[c[4]] = (c[1].upper(), c[2])  # (gene_name, gene_type)
    gene_span = {}
    with gzip.open(ucsc_basic_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13: continue
            tx_id, ch, sd, s, e, gn_fb = c[1], c[2], c[3], int(c[4]), int(c[5]), c[12].upper()
            gn, gtype = tx_to_info.get(tx_id, (gn_fb, "unknown"))
            key = (ch, sd, gn)
            if key not in gene_span:
                gene_span[key] = [s, e, gtype]
            else:
                if s < gene_span[key][0]: gene_span[key][0] = s
                if e > gene_span[key][1]: gene_span[key][1] = e

    # Extend downstream by 5,000 bp for Pol II termination window!
    idx = defaultdict(list)
    for (ch, sd, gn), (s, e, gtype) in gene_span.items():
        if sd == "+":
            idx[(ch, sd)].append((s, e + term_win_bp, gn, gtype))
        else:
            idx[(ch, sd)].append((max(0, s - term_win_bp), e, gn, gtype))
    starts = {}
    max_ends = {}
    for k in idx:
        idx[k].sort(key=lambda z: z[0])
        starts[k] = [x[0] for x in idx[k]]
        me = []
        cur_m = 0
        for x in idx[k]:
            if x[1] > cur_m: cur_m = x[1]
            me.append(cur_m)
        max_ends[k] = me
    return idx, starts, max_ends


def lookup_overlapping_genes(idx, starts, max_ends, ch: str, sd: str, pos_s: int, pos_e: int):
    lst = idx.get((ch, sd))
    if not lst:
        return []
    sts = starts[(ch, sd)]
    me = max_ends[(ch, sd)]
    hi = bisect.bisect_right(sts, pos_e)
    hits = []
    # Walk backwards from hi while prefix max_end >= pos_s (exact O(log N + k) interval query!)
    i = hi - 1
    while i >= 0 and me[i] >= pos_s:
        s, e, gn, gtype = lst[i]
        if e >= pos_s and s <= pos_e:
            hits.append((gn, gtype))
        i -= 1
    return hits


def audit_premRNA_offtargets_and_mfe_margin(aso_dna: str, on_target_gene: str, dg_ontarget_duplex: float,
                                            genc_idx, genc_starts, genc_max_ends, cache_dir: Path,
                                            on_target_locus=None):
    """
    Uses live GGGenome hg38 d<=2 (mismatches + 1-nt bulges) intersected with GENCODE v46
    full gene bodies (pre-mRNA introns + ncRNA + 5-kb downstream termination window) and
    computes Roche ΔΔG_margin = ΔG_offtarget_min - ΔG_ontarget_duplex via native ViennaRNA!
    Excludes the exact on-target genomic coordinate itself (preventing readthrough self-counting)
    and folds strictly against hit['sbjct'] (the exact aligned off-target sequence, not 220-bp snippet).
    """
    import RNA

    tgt_sense = rc(aso_dna)
    payload, err = query_gggenome_d2(tgt_sense, cache_dir)
    if err is not None:
        return {
            "gggenome_status": f"ERROR:{err}",
            "premRNA_offtarget_d0": None, "premRNA_offtarget_d1": None, "premRNA_offtarget_d2": None,
            "premRNA_offtarget_bulge_d1_d2": None,
            "dg_offtarget_min_kcal": None, "ddg_roche_margin_kcal": None, "worst_offtarget_gene": "API_ERROR",
        }

    d0_genes, d1_genes, d2_genes, bulge_genes = set(), set(), set(), set()
    aso_rna = aso_dna.upper().replace("T", "U")
    worst_dg = 0.0
    worst_gene = "None"
    n_evaluated_off = 0

    for hit in payload.get("results", []):
        ch = hit.get("name", "")
        sd = hit.get("strand", "")
        st = int(hit.get("position", 0)) - 1  # GGGenome 1-based -> 0-based
        ed = int(hit.get("position_end", st + 20))
        # Skip the exact on-target genomic coordinate itself (even if a readthrough lncRNA shares that locus!)
        if on_target_locus is not None:
            och, osd, ost, oed = on_target_locus
            if ch == och and sd == osd and (ed >= ost - 5 and st <= oed + 5):
                continue

        d = int(hit.get("mis", 0)) + int(hit.get("ins", 0)) + int(hit.get("del", 0))
        has_bulge = (int(hit.get("ins", 0)) + int(hit.get("del", 0))) > 0

        ov_genes = lookup_overlapping_genes(genc_idx, genc_starts, genc_max_ends, ch, sd, st, ed)
        off_genes = [gn for gn, _ in ov_genes if gn != on_target_gene.upper()]
        if not off_genes:
            continue

        for gn in off_genes:
            if d == 0: d0_genes.add(gn)
            elif d == 1: d1_genes.add(gn)
            elif d == 2: d2_genes.add(gn)
            if has_bulge and d <= 2:
                bulge_genes.add(gn)

        # Compute exact ViennaRNA off-target duplex MFE against exact aligned target RNA sequence!
        # CRITICAL: GGGenome reports `sbjct` in reference '+'-strand orientation even for '-'-strand hits;
        # therefore a '-'-strand pre-mRNA transcript sequence is rc(sbjct)!
        sbjct = str(hit.get("sbjct", "")).replace("-", "").upper()
        if sd == "-":
            sbjct = rc(sbjct)
        if len(sbjct) >= 16:
            off_rna = sbjct.replace("T", "U")
            dg_off = float(RNA.duplexfold(aso_rna, off_rna).energy)
            n_evaluated_off += 1
            if dg_off < worst_dg:
                worst_dg = dg_off
                worst_gene = f"{off_genes[0]}(d={d}{',bulge' if has_bulge else ''})"

    if n_evaluated_off == 0:
        dg_off_out = None
        margin_out = None
        worst_gene = "None(0_d<=2_hits)"
    else:
        dg_off_out = round(worst_dg, 2)
        margin_out = round(worst_dg - dg_ontarget_duplex, 2) if dg_ontarget_duplex is not None else None

    return {
        "gggenome_status": "OK",
        "premRNA_offtarget_d0": len(d0_genes),
        "premRNA_offtarget_d1": len(d1_genes),
        "premRNA_offtarget_d2": len(d2_genes),
        "premRNA_offtarget_bulge_d1_d2": len(bulge_genes),
        "dg_offtarget_min_kcal": dg_off_out,
        "ddg_roche_margin_kcal": margin_out,
        "worst_offtarget_gene": worst_gene,
    }


def query_ensembl_common_snps(chrom: str, start_0: int, end_0: int, cache_dir: Path):
    """Query Ensembl REST API (batch POST pops=1 for gnomAD / TOPMed / 1000G) for common SNPs (MAF >= 1%)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ch_no = chrom.replace("chr", "")
    cf = cache_dir / f"snp_{ch_no}_{start_0}_{end_0}.json"
    if cf.exists():
        d = json.loads(cf.read_text(encoding="utf-8"))
        if d.get("_ok"):
            return d["res"]

    url = f"https://rest.ensembl.org/overlap/region/human/{ch_no}:{start_0 + 1}-{end_0}?feature=variation"
    time.sleep(0.20)
    vars_list, err = http_get_json(url, timeout=20, retries=2)
    if err is not None or not isinstance(vars_list, list):
        return {"snp_api_status": f"ERROR:{err}", "n_variants_in_20nt": None, "has_common_snp": None, "max_maf": None, "common_snp_ids": "API_ERROR"}

    rsids = sorted({v["id"] for v in vars_list if isinstance(v, dict) and str(v.get("id", "")).startswith("rs")})
    var_map = {}
    missing = []
    for rsid in rsids:
        vcf = cache_dir / f"var_{rsid}.json"
        if vcf.exists():
            var_map[rsid] = json.loads(vcf.read_text(encoding="utf-8"))
        else:
            missing.append(rsid)

    var_errors = 0
    if missing:
        # Ensembl batch POST handles up to 200 rsIDs in ONE single HTTP call!
        for st in range(0, len(missing), 150):
            batch = missing[st:st + 150]
            body = json.dumps({"ids": batch}).encode("utf-8")
            req = urllib.request.Request(
                "https://rest.ensembl.org/variation/human?pops=1",
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ImmunoASO-PharmaGrade/1.1"},
                method="POST",
            )
            time.sleep(0.25)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    bdata = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if isinstance(bdata, dict):
                    for rsid, vd in bdata.items():
                        if isinstance(vd, dict):
                            var_map[rsid] = vd
                            (cache_dir / f"var_{rsid}.json").write_text(json.dumps(vd), encoding="utf-8")
            except Exception:
                var_errors += len(batch)

    max_maf = 0.0
    common_ids = []
    for rsid in rsids:
        vdata = var_map.get(rsid)
        if not isinstance(vdata, dict):
            continue
        maf_cands = []
        if vdata.get("MAF") is not None:
            try: maf_cands.append(float(vdata["MAF"]))
            except Exception: pass
        by_pop = defaultdict(list)
        for p in vdata.get("populations", []):
            pname = str(p.get("population", ""))
            if any(tag in pname for tag in ("gnomAD", "1000GENOMES:phase_3:ALL", "TOPMed")):
                try: by_pop[pname].append(float(p["frequency"]))
                except Exception: pass
        for pname, freqs in by_pop.items():
            if len(freqs) >= 2:
                maf_cands.append(min(1.0 - max(freqs), sorted(freqs)[-2]))
            elif len(freqs) == 1:
                maf_cands.append(min(freqs[0], 1.0 - freqs[0]))
        v_maf = max(maf_cands) if maf_cands else 0.0
        if v_maf > max_maf:
            max_maf = v_maf
        if v_maf >= 0.01:
            common_ids.append(f"{rsid}({v_maf:.3f})")

    res = {
        "snp_api_status": "OK" if var_errors == 0 else f"PARTIAL({var_errors}_var_errs)",
        "n_variants_in_20nt": len(rsids),
        "has_common_snp": bool(max_maf >= 0.01),
        "max_maf": round(float(max_maf), 5),
        "common_snp_ids": "; ".join(common_ids) if common_ids else "None",
    }
    if var_errors == 0:
        cf.write_text(json.dumps({"_ok": True, "res": res}), encoding="utf-8")
    return res


def query_cross_species_mm(lo_obj, genome_name: str, chrom: str, strand: str, start_0: int, end_0: int,
                           human_target_sense: str, cache_dir: Path):
    """Exact LiftOver + UCSC sequence fetch + ungapped local-shift alignment for Cyno (macFas5) / Mouse (mm39)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"xsp_{genome_name}_{chrom}_{strand}_{start_0}_{end_0}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    # Lift both endpoints and midpoint to verify syntenic 20-bp block
    l_s = lo_obj.convert_coordinate(chrom, start_0)
    l_e = lo_obj.convert_coordinate(chrom, end_0 - 1)
    if not l_s or not l_e:
        res = {"status": "Unmapped", "mismatches": None, "ortho_seq": ""}
        cf.write_text(json.dumps(res), encoding="utf-8")
        return res
    ch_o, pos_s, sd_s = l_s[0][0], int(l_s[0][1]), l_s[0][2]
    ch_e, pos_e, sd_e = l_e[0][0], int(l_e[0][1]), l_e[0][2]
    if ch_o != ch_e or abs(pos_e - pos_s) > 40:
        res = {"status": "SplitOrIndel", "mismatches": None, "ortho_seq": ""}
        cf.write_text(json.dumps(res), encoding="utf-8")
        return res

    # Fetch orthologous sequence with ±5 bp cushion via UCSC REST API so 1-bp chain boundary shifts align cleanly
    o_lo = max(0, min(pos_s, pos_e) - 5)
    o_hi = max(pos_s, pos_e) + 6
    url = f"https://api.genome.ucsc.edu/getData/sequence?genome={genome_name};chrom={ch_o};start={o_lo};end={o_hi}"
    time.sleep(0.20)
    data, err = http_get_json(url, timeout=20, retries=2)
    if err is not None or not isinstance(data, dict) or "dna" not in data:
        return {"status": f"ERROR:{err}", "mismatches": None, "ortho_seq": ""}

    ortho_dna = data["dna"].upper()
    # Determine effective sense orientation in ortholog
    same_orient = (sd_s == "+")
    eff_strand = strand if same_orient else ("-" if strand == "+" else "+")
    if eff_strand == "-":
        ortho_dna = rc(ortho_dna)

    if len(ortho_dna) < 20:
        res = {"status": "TooShort", "mismatches": None, "ortho_seq": ortho_dna}
        cf.write_text(json.dumps(res), encoding="utf-8")
        return res

    # Best ungapped 20-nt alignment inside the ±5 bp cushion
    best_mm = 20; best_seg = ""
    for off in range(len(ortho_dna) - 19):
        seg = ortho_dna[off:off + 20]
        mm = sum(a != b for a, b in zip(seg, human_target_sense))
        if mm < best_mm:
            best_mm = mm; best_seg = seg
    res = {"status": "Mapped", "mismatches": int(best_mm), "ortho_seq": best_seg}
    cf.write_text(json.dumps(res), encoding="utf-8")
    return res


def altschul_erickson_dinuc_shuffle(seq: str, rng: random.Random) -> str:
    """Exact Eulerian-path dinucleotide-preserving shuffle (Altschul & Erickson 1985 / uShuffle / MASON style)."""
    s = seq.upper()
    L = len(s)
    if L <= 2:
        return s
    first_b, last_b = s[0], s[-1]
    # Build directed multigraph of dinucleotide edges
    for _ in range(80):
        adj = defaultdict(list)
        for i in range(L - 1):
            adj[s[i]].append(s[i + 1])
        # Choose a random spanning arborescence rooted at last_b (last-edge trick guarantees Eulerian path!)
        nodes = [b for b in adj if b != last_b]
        last_edge = {}
        ok = True
        for b in nodes:
            last_edge[b] = rng.choice(adj[b])
        # Verify every non-last node reaches last_b without cycle
        for b in nodes:
            cur = b; seen = set()
            while cur != last_b:
                if cur in seen or cur not in last_edge:
                    ok = False; break
                seen.add(cur); cur = last_edge[cur]
            if not ok: break
        if not ok:
            continue
        # Shuffle remaining edges leaving each node, keeping last_edge at the end
        rem = {}
        for b, outs in adj.items():
            lst = list(outs)
            if b in last_edge:
                lst.remove(last_edge[b])
                rng.shuffle(lst)
                lst.append(last_edge[b])
            else:
                rng.shuffle(lst)
            rem[b] = lst
        # Walk Eulerian trail from first_b
        out = [first_b]
        cur = first_b
        while rem.get(cur):
            nxt = rem[cur].pop(0)
            out.append(nxt)
            cur = nxt
        if len(out) == L:
            return "".join(out)
    # Fallback: preserve base composition if Eulerian retries exhausted
    arr = list(s); rng.shuffle(arr)
    return "".join(arr)


def stream_refseq_offtargets(queries: list[tuple[str, str]], refmrna_gz: Path, acc_to_gene: dict, cache_dir: Path = None):
    """
    Low-memory streaming RefSeq mRNA off-target scanner (28,375 human genes, <30 MB RAM!).
    queries: list of (aso_dna, on_target_gene_upper).
    Returns list of (n_20mer_genes, n_1mm_genes, n_17mer_genes) aligned with queries.
    """
    rcache = {}
    rcache_p = (cache_dir / "refseq_offtarget_cache.json") if cache_dir is not None else None
    if rcache_p is not None and rcache_p.exists():
        try:
            rcache = json.loads(rcache_p.read_text(encoding="utf-8"))
        except Exception:
            rcache = {}

    results = [None] * len(queries)
    miss_idx = []
    for i, (aso, og) in enumerate(queries):
        ck = f"{aso.upper()}|{og.upper()}"
        if ck in rcache:
            results[i] = tuple(rcache[ck])
        else:
            miss_idx.append(i)
    if not miss_idx:
        return results

    q_info = [(mi, rc(queries[mi][0]), queries[mi][1].upper()) for mi in miss_idx]
    # Index 10-mer seeds (for 20-mer & <=1mm) and 17-mer substrings
    g20 = {mi: set() for mi in miss_idx}
    g19 = {mi: set() for mi in miss_idx}
    g17 = {mi: set() for mi in miss_idx}

    q_seeds = [(qi, t, og, t[:10], t[10:], t[3:17], (t[0:17], t[1:18], t[2:19], t[3:20])) for qi, t, og in q_info]

    def scan_one(gname: str, s: str):
        L = len(s)
        if L < 20:
            return
        for qi, t, og, s1, s2, mid14, subs17 in q_seeds:
            if gname == og:
                continue
            if len(g19[qi]) < 50:
                if s1 in s:
                    p = s.find(s1, 0)
                    while p != -1:
                        if p + 20 <= L:
                            seg = s[p:p + 20]
                            mm = sum(a != b for a, b in zip(seg, t))
                            if mm == 0:
                                g20[qi].add(gname); g19[qi].add(gname); break
                            elif mm == 1:
                                g19[qi].add(gname); break
                        p = s.find(s1, p + 1)
                if gname not in g19[qi] and s2 in s:
                    p = s.find(s2, 0)
                    while p != -1:
                        st = p - 10
                        if 0 <= st and st + 20 <= L:
                            seg = s[st:st + 20]
                            mm = sum(a != b for a, b in zip(seg, t))
                            if mm == 0:
                                g20[qi].add(gname); g19[qi].add(gname); break
                            elif mm == 1:
                                g19[qi].add(gname); break
                        p = s.find(s2, p + 1)
            if len(g17[qi]) < 50 and mid14 in s:
                for sub in subs17:
                    if sub in s:
                        g17[qi].add(gname); break

    cur_acc = None; parts = []
    with gzip.open(refmrna_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if cur_acc is not None:
                    g = acc_to_gene.get(cur_acc.split(".")[0], cur_acc.split(".")[0])
                    scan_one(g, "".join(parts).upper())
                cur_acc = line[1:].split()[0]; parts = []
            else:
                parts.append(line.strip())
        if cur_acc is not None:
            g = acc_to_gene.get(cur_acc.split(".")[0], cur_acc.split(".")[0])
            scan_one(g, "".join(parts).upper())
    for mi in miss_idx:
        tup = (len(g20[mi]), len(g19[mi]), len(g17[mi]))
        results[mi] = tup
        rcache[f"{queries[mi][0].upper()}|{queries[mi][1].upper()}"] = list(tup)
    if rcache_p is not None:
        rcache_p.parent.mkdir(parents=True, exist_ok=True)
        rcache_p.write_text(json.dumps(rcache), encoding="utf-8")
    return results


def build_mason_gc_stratified_controls(low_gc_templates: list[str], mid_gc_templates: list[str],
                                       refmrna_gz: Path, acc_to_gene: dict,
                                       genc_idx, genc_starts, genc_max_ends, cache_dir: Path):
    """
    Generate 500 dinucleotide-preserving shuffled candidates per GC stratum (LowGC 30-40%, MidGC 45-55%),
    filter by n-Lorem + ΔG_self >= -1.0 + Stealth == 1.0 + 0 CpG + 0 RefSeq, and validate live via
    GGGenome hg38/2 + GENCODE v46 pre-mRNA+5kb termWin (strict d<=1 == 0)!
    """
    import RNA

    rng = random.Random(202604)
    controls = {}
    pre_pools = {}
    # Seed templates strictly within target GC strata and free of GU/TG/CpG so dinucleotide-preserving
    # Eulerian shuffles preserve exact non-immunostimulatory (Stealth=1.00, 0 CpG, balanced G) dinucleotide statistics!
    low_seeds = [
        "CAACAAGACACTAATCAGAA",  # GC=35%, G=3, C=4, 0 GT/TG/CG
        "AACAGACACTCAATAAGACA",  # GC=40%, G=3, C=5, 0 GT/TG/CG
        "TCAAGACACTACAAGACATA",  # GC=40%, G=3, C=5, 0 GT/TG/CG
    ]
    mid_seeds = [
        "CCAGAGGAAAGCAACACTGA",  # MAPK1 active Mid-GC=50% template (0 GT/TG/CG!)
        "CAGAGCAACCAGAACACTCA",  # GC=50%, G=4, C=6, 0 GT/TG/CG
        "AGACCAAGCACTCCAGAACA",  # GC=50%, G=4, C=6, 0 GT/TG/CG
    ]
    for label, gc_lo, gc_hi, templates in [
        ("IASO-CTRL-NT-LOWGC", 30.0, 40.0, low_seeds),
        ("IASO-CTRL-NT-MIDGC", 45.0, 55.0, mid_seeds),
    ]:
        pool = []; seen = set()
        for i in range(500):
            base = templates[i % len(templates)]
            cand = altschul_erickson_dinuc_shuffle(base, rng)
            if cand in seen or cand in templates or cand in low_gc_templates or cand in mid_gc_templates:
                continue
            seen.add(cand)
            nl = nlorem_sequence_audit(cand)
            if not (nl["nlorem_seq_pass"] and gc_lo <= nl["gc_pct"] <= gc_hi and nl["cpg_count"] == 0 and nl["stealth_score"] >= 0.999):
                continue
            if cand.count("G") < 2 or cand.count("G") > 6:
                continue
            _, dg_self = RNA.fold(cand.replace("T", "U"))
            _, dg_dimer = RNA.cofold(f"{cand.replace('T','U')}&{cand.replace('T','U')}")
            if float(dg_self) < -1.0 or float(dg_dimer) < -10.0:
                continue
            pool.append((cand, nl, round(float(dg_self), 2), round(float(dg_dimer), 2)))
        pre_pools[label] = (gc_lo, gc_hi, pool[:25])

    # Stream RefSeq ONCE for all MASON candidates across both GC strata!
    flat_q = []
    flat_keys = []
    for label, (_, _, plist) in pre_pools.items():
        for item in plist:
            flat_q.append((item[0], "NON_TARGET"))
            flat_keys.append((label, item))
    rs_res = stream_refseq_offtargets(flat_q, refmrna_gz, acc_to_gene, cache_dir=cache_dir)
    clean_by_label = defaultdict(list)
    for (label, item), (c20, c19, c17) in zip(flat_keys, rs_res):
        if c20 == 0 and c19 == 0 and c17 == 0:
            clean_by_label[label].append(item)

    for label, (gc_lo, gc_hi, _) in pre_pools.items():
        pool = clean_by_label[label]
        print(f"  [MASON Scrambler {label}] {len(pool)} dinuc-shuffled candidates passed local+RefSeq(0/0/0); verifying live GGGenome d<=1 == 0...", flush=True)
        chosen = None
        for cand, nl, dg_self, dg_dimer in pool[:15]:
            off = audit_premRNA_offtargets_and_mfe_margin(cand, "NON_TARGET", None, genc_idx, genc_starts, genc_max_ends, cache_dir)
            if off["gggenome_status"] == "OK" and off["premRNA_offtarget_d0"] == 0 and off["premRNA_offtarget_d1"] == 0:
                if off["ddg_roche_margin_kcal"] is None:
                    off["ddg_roche_margin_kcal"] = "N/A"
                chosen = {
                    "order_id": label,
                    "panel_section": "Negative_Control_MASON",
                    "role": f"Dinuc-Preserving Non-Targeting Control (GC {int(gc_lo)}-{int(gc_hi)}%)",
                    "gene": "NON_TARGET", "tier_desc": f"Matches {'Low-GC (IFNAR1/IFNAR2/CD40)' if 'LOW' in label else 'Mid-GC (IKZF1/MAPK1)'}",
                    "chrom": "N/A", "strand": "N/A", "offset_from_ppas": 0,
                    "target_hg38_coord": "N/A",
                    "aso_seq_5to3": cand, "idt_2moe_5mc_ps": to_idt_moe_ps(cand),
                    "delta_prox_raw": 0.0, "delta_prox_refold": 0.0, "delta_dist_refold": 0.0,
                    "hotspot_ma15_suppression": 0.0, "cryptic_pas_max_delta": 0.0, "cryptic_pas_escape_flag": False,
                    "refold_flank_max_abs_dbpp": 0.0,
                    "dg_duplex_kcal": "N/A", "dg_open_kcal": "N/A",
                    "dg_aso_self_kcal": dg_self, "dg_aso_dimer_kcal": dg_dimer,
                    "dg_moe_kcal": "N/A", "dg_5mc_kcal": "N/A", "dg_ps_penalty_kcal": "N/A",
                    "dg_net_kcal": "N/A", "in_roche_sweet_spot": "N/A", "high_affinity_offtarget_warning": False,
                    "max_seed_unpaired_prob": "N/A",
                    "gc_pct": nl["gc_pct"], "cpg_count": 0, "max_g_run": nl["max_g_run"], "max_poly_y_run": nl["max_poly_y_run"],
                    "shannon_h1": nl["shannon_h1"], "stealth_score": nl["stealth_score"], "nlorem_seq_pass": True,
                    "refseq_offtarget_20_1mm_17": "0/0/0",
                    **off,
                    "snp_api_status": "N/A", "n_variants_in_20nt": 0, "has_common_snp": False, "max_maf": 0.0, "common_snp_ids": "None",
                    "cyno_macFas5_mm": "N/A", "mouse_mm39_mm": "N/A",
                    "cis_motifs": "None (Non-Targeting)", "displaced_rbps": "None",
                }
                break
        if chosen is None:
            raise RuntimeError(f"Could not find live GGGenome-verified MASON negative control for {label}!")
        controls[label] = chosen
        print(f"    [SELECTED {label}] {chosen['aso_seq_5to3']} | GC={chosen['gc_pct']}% G={chosen['aso_seq_5to3'].count('G')} | "
              f"ΔG_self={chosen['dg_aso_self_kcal']} | Stealth={chosen['stealth_score']} | pre-mRNA d0/d1/d2={chosen['premRNA_offtarget_d0']}/{chosen['premRNA_offtarget_d1']}/{chosen['premRNA_offtarget_d2']}", flush=True)
    return controls


def run_phase_local():
    from pyliftover import LiftOver

    t0 = time.time()
    SCRATCH = Path(os.environ.get("IMMUNOASO_SCRATCH", str(ROOT / "runs" / "scratch")))
    cache_dir = SCRATCH / "pharma_api_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    gpu_json = OUT_DIR / "gpu_refolded_candidates.json"
    if not gpu_json.exists():
        gpu_json = RESULTS_DIR / "gpu_refolded_candidates.json"
    if not gpu_json.exists():
        raise FileNotFoundError(f"Missing gpu_refolded_candidates.json (run --phase gpu first!)")
    gpu_data = json.loads(gpu_json.read_text(encoding="utf-8"))
    candidates = gpu_data["candidates"]
    print(f"=== [Sections 3-5 Local] Loaded {len(candidates)} refolded candidates for Pharma-Grade Audits ===", flush=True)

    # 1. Load GENCODE v46 pre-mRNA + 5-kb termination window index
    ucsc_basic = SCRATCH / "wgEncodeGencodeBasicV46.txt.gz"
    ucsc_attrs = SCRATCH / "wgEncodeGencodeAttrsV46.txt.gz"
    genc_idx, genc_starts, genc_max_ends = build_gencode_premRNA_termwin_index(ucsc_basic, ucsc_attrs, term_win_bp=5000)
    print(f"  [GENCODE v46 pre-mRNA+5kb] Indexed {sum(len(v) for v in genc_idx.values()):,} gene bodies+termWin.", flush=True)

    # 2. Load RefSeq accession -> gene symbol map (low-memory streaming scan!)
    acc_to_gene = {}
    with gzip.open(SCRATCH / "refGene.txt.gz", "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 13: acc_to_gene[c[1].split(".")[0]] = c[12].upper()
    refmrna_gz = SCRATCH / "refMrna.fa.gz"
    print(f"  [RefSeq mRNA] Loaded {len(acc_to_gene):,} accession->gene mappings (streaming mode, <30 MB RAM).", flush=True)

    # 3. Download UCSC LiftOver chains for Cynomolgus monkey (macFas5) and Mouse (mm39)
    #    Filter chains to ONLY the 5 priority target genomic ±50 kb windows so LiftOver loads in <2s instead of 10min!
    cyno_chain = SCRATCH / "hg38ToMacFas5.over.chain.gz"
    mm39_chain = SCRATCH / "hg38ToMm39.over.chain.gz"
    for dst, url in [
        (cyno_chain, "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToMacFas5.over.chain.gz"),
        (mm39_chain, "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToMm39.over.chain.gz"),
    ]:
        if not dst.exists() or dst.stat().st_size < 100000:
            print(f"  [Download] {dst.name}", flush=True)
            subprocess.run(["curl.exe", "-fsSL", "-o", str(dst), url], check=True)

    target_windows = defaultdict(list)
    for c in candidates:
        if c["is_priority5"]:
            target_windows[c["chrom"]].append((c["target_hg38_start"] - 50000, c["target_hg38_end"] + 50000))
    merged_wins = {}
    for ch, ws in target_windows.items():
        merged_wins[ch] = (min(a for a, _ in ws), max(b for _, b in ws))

    def load_filtered_liftover(chain_gz: Path, tag: str):
        sub_p = SCRATCH / f"filtered_{tag}.over.chain"
        keep = False; n_kept = 0
        with gzip.open(chain_gz, "rt", encoding="ascii", errors="ignore") as fin, open(sub_p, "w", encoding="ascii") as fout:
            for line in fin:
                if line.startswith("chain "):
                    parts = line.split()
                    t_ch = parts[2]; t_st = int(parts[5]); t_ed = int(parts[6])
                    w = merged_wins.get(t_ch)
                    keep = (w is not None) and (t_ed >= w[0]) and (t_st <= w[1])
                    if keep:
                        n_kept += 1
                        fout.write(line)
                elif keep:
                    fout.write(line)
        print(f"  [LiftOver {tag}] Filtered to {n_kept} target-locus chains -> loading...", flush=True)
        return LiftOver(str(sub_p))

    lo_cyno = load_filtered_liftover(cyno_chain, "macFas5")
    lo_mm39 = load_filtered_liftover(mm39_chain, "mm39")
    print("  [LiftOver] macFas5 & mm39 chains loaded cleanly!", flush=True)

    # 4. Pre-rank Priority 5 candidates and run SINGLE-PASS streaming RefSeq mRNA (20/1mm/17mer) on ALL refolded priority candidates (108 total -> ~20s!)
    prio_by_gene = defaultdict(list)
    for c in candidates:
        if c["is_priority5"]:
            prio_by_gene[c["gene"]].append(c)

    flat_prio_cands = []
    flat_prio_q = []
    for gene in ("IFNAR1", "IFNAR2", "IKZF1", "MAPK1", "CD40"):
        glist = prio_by_gene[gene]
        def pre_rank(z):
            eff_r = max(0.0, -z["delta_prox_refold"])
            hot = max(0.0, z["hotspot_ma15_suppression"])
            pen = (0.15 if z["cryptic_pas_escape_flag"] else 0.0) + (0.10 if z["high_affinity_offtarget_warning"] else 0.0)
            return -(0.35 * min(eff_r / 0.30, 1.0) + 0.25 * min(hot / 0.25, 1.0) + 0.20 * z["thermo_score"] + 0.20 * z["stealth_score"] - pen)
        glist.sort(key=pre_rank)
        prio_by_gene[gene] = glist
        for c in prio_by_gene[gene]:
            flat_prio_cands.append(c)
            flat_prio_q.append((c["aso_seq_5to3"], gene))
    rs_out = stream_refseq_offtargets(flat_prio_q, refmrna_gz, acc_to_gene, cache_dir=cache_dir)
    for c, (c20, c19, c17) in zip(flat_prio_cands, rs_out):
        c["refseq_off_20"] = c20; c["refseq_off_1mm"] = c19; c["refseq_off_17"] = c17
        c["refseq_offtarget_20_1mm_17"] = f"{c20}/{c19}/{c17}"
    print(f"  [RefSeq mRNA] Stream-screened all {len(flat_prio_cands)} priority refolded candidates cleanly!", flush=True)

    # For each of the 5 priority targets, live-audit top hotspot candidates + adjacent microwalk cluster tiles
    # via LIVE GGGenome d<=2 + Ensembl gnomAD SNPs + UCSC macFas5/mm39!
    extra_hotspot_offsets = {
        "IFNAR1": {-14, -12, -10, -8, 0, 2, 4},
        "IFNAR2": {-34, -32, -30, -24, -22, -20, -16, -14},
        "IKZF1": {-34, -32, -30, -28, -26, -24, -22, -20, -18},
        "MAPK1": {-34, -32, -30, -28, -26, 6, 8, 10, 12},
        "CD40": {-56, -54, -52, -50, -48, -28, -26, -24},
    }
    final_panel_rows = []
    audited_priority_pool = {}
    api_failures = []

    for gene in ("IFNAR1", "IFNAR2", "IKZF1", "MAPK1", "CD40"):
        glist = prio_by_gene[gene]
        def rank_key(z):
            eff_r = max(0.0, -z["delta_prox_refold"])
            hot = max(0.0, z["hotspot_ma15_suppression"])
            pen = (0.35 if z["cryptic_pas_escape_flag"] else 0.0) + (0.35 if z["refseq_off_1mm"] > 0 else 0.0) + (0.10 if z["refseq_off_17"] > 0 else 0.0) + (0.15 if z["high_affinity_offtarget_warning"] else 0.0)
            return -(0.35 * min(eff_r / 0.30, 1.0) + 0.25 * min(hot / 0.25, 1.0) + 0.20 * z["thermo_score"] + 0.20 * z["stealth_score"] - pen)
        glist.sort(key=rank_key)

        base_n = 12 if gene in ("IFNAR2", "IFNAR1") else 8
        top_audit = list(glist[:base_n])
        seen_off = {c["offset_from_ppas"] for c in top_audit}
        for c in glist[base_n:]:
            if c["offset_from_ppas"] in extra_hotspot_offsets.get(gene, set()) and c["offset_from_ppas"] not in seen_off:
                top_audit.append(c)
                seen_off.add(c["offset_from_ppas"])

        print(f"\n  [Live Pharma Audit: {gene}] Auditing {len(top_audit)} refolded candidates (GGGenome d<=2 + Ensembl SNP + Cyno/Mouse)...", flush=True)
        for c in top_audit:
            off = audit_premRNA_offtargets_and_mfe_margin(
                c["aso_seq_5to3"], gene, c["dg_duplex_kcal"], genc_idx, genc_starts, genc_max_ends, cache_dir,
                on_target_locus=(c["chrom"], c["strand"], c["target_hg38_start"], c["target_hg38_end"]),
            )
            if off["gggenome_status"] != "OK":
                api_failures.append((gene, c["aso_seq_5to3"], "GGGenome", off["gggenome_status"]))
            c.update(off)

            snp = query_ensembl_common_snps(c["chrom"], c["target_hg38_start"], c["target_hg38_end"], cache_dir)
            if snp["snp_api_status"] != "OK":
                api_failures.append((gene, c["aso_seq_5to3"], "EnsemblSNP", snp["snp_api_status"]))
            c.update(snp)

            cy = query_cross_species_mm(lo_cyno, "macFas5", c["chrom"], c["strand"], c["target_hg38_start"], c["target_hg38_end"], c["target_sense_5to3"], cache_dir)
            ms = query_cross_species_mm(lo_mm39, "mm39", c["chrom"], c["strand"], c["target_hg38_start"], c["target_hg38_end"], c["target_sense_5to3"], cache_dir)
            c["cyno_macFas5_mm"] = cy["mismatches"] if cy["status"] == "Mapped" else cy["status"]
            c["mouse_mm39_mm"] = ms["mismatches"] if ms["status"] == "Mapped" else ms["status"]
            c["target_hg38_coord"] = f"{c['chrom']}:{c['target_hg38_start']}-{c['target_hg38_end']}({c['strand']})"
            print(f"    off={c['offset_from_ppas']:+4d} | {c['aso_seq_5to3']} | dProx(raw/ref)={c['delta_prox_raw']:+.4f}/{c['delta_prox_refold']:+.4f} | "
                  f"dGnet={c['dg_net_kcal']:.2f} | Seed={c['max_seed_unpaired_prob']:.2f} | "
                  f"preRNA(0/1/2/b)={c['premRNA_offtarget_d0']}/{c['premRNA_offtarget_d1']}/{c['premRNA_offtarget_d2']}/{c['premRNA_offtarget_bulge_d1_d2']} | "
                  f"ddG={c['ddg_roche_margin_kcal']} | SNP(>=1%)={c['has_common_snp']}(max={c['max_maf']}) | Cyno={c['cyno_macFas5_mm']} Ms={c['mouse_mm39_mm']}", flush=True)

        # Pharma-grade composite score with HARD clinical disqualifiers:
        #   - Common SNP (MAF >= 1%): -2.00 hard demotion (Section 4.1: auto-demote/replace!)
        #   - pre-mRNA d=0 or RefSeq <=1mm off-target: -2.00 hard demotion
        #   - Roche over-binding (<-40) / out-of-sweet-spot: explicit penalty
        #   - Cryptic PAS escape (>= +0.05): -0.30 demotion (preserved honestly in flag)
        #   - pre-mRNA d=1 count & positive Roche ΔΔG_margin + Cyno=0 NHP compatibility bonus
        def final_pharma_score(z):
            eff_r = max(0.0, -z["delta_prox_refold"])
            hot = max(0.0, z["hotspot_ma15_suppression"])
            ddg = z.get("ddg_roche_margin_kcal")
            ddg_val = float(ddg) if isinstance(ddg, (int, float)) else 0.0
            sc = (
                0.35 * min(eff_r / 0.30, 1.0)
                + 0.25 * min(hot / 0.25, 1.0)
                + 0.18 * z["thermo_score"]
                + 0.17 * z["stealth_score"]
                + 0.05 * min(max(ddg_val, 0.0), 4.0) / 4.0
            )
            if z.get("has_common_snp"): sc -= 2.00
            if (z.get("premRNA_offtarget_d0") or 0) > 0: sc -= 2.00
            if (z.get("refseq_off_20") or 0) > 0 or (z.get("refseq_off_1mm") or 0) > 0: sc -= 2.00
            if (z.get("refseq_off_17") or 0) > 0: sc -= 0.06
            if z.get("cryptic_pas_escape_flag"): sc -= 0.30
            if (z.get("premRNA_offtarget_d1") or 0) > 0: sc -= 0.04 * min(z["premRNA_offtarget_d1"], 6)
            if z.get("high_affinity_offtarget_warning"): sc -= 0.25
            if not z.get("in_roche_sweet_spot"): sc -= 0.10
            if z.get("cyno_macFas5_mm") == 0: sc += 0.05
            return round(sc, 4)

        for c in top_audit:
            c["pharma_composite_score"] = final_pharma_score(c)

        # Select optimal CONTIGUOUS 2-4 nt stepped Top-3 Microwalk Trio (Section 2.2: 3 recommended microwalk sequences staggered by 2-4 nt)
        by_off = sorted(top_audit, key=lambda z: z["offset_from_ppas"])
        best_trio = None
        best_trio_score = -1e9
        n_a = len(by_off)
        for i in range(n_a):
            for j in range(i + 1, n_a):
                d12 = by_off[j]["offset_from_ppas"] - by_off[i]["offset_from_ppas"]
                if not (2 <= d12 <= 4):
                    continue
                for k in range(j + 1, n_a):
                    d23 = by_off[k]["offset_from_ppas"] - by_off[j]["offset_from_ppas"]
                    if not (2 <= d23 <= 4):
                        continue
                    trio = [by_off[i], by_off[j], by_off[k]]
                    # Small tie-breaker (+0.005) favoring exact 2-nt tight microwalk steps
                    t_sc = sum(x["pharma_composite_score"] for x in trio) / 3.0 - 0.002 * ((d12 - 2) + (d23 - 2))
                    if t_sc > best_trio_score:
                        best_trio_score = t_sc
                        best_trio = trio

        if best_trio is not None:
            picked = best_trio
        else:
            top_audit.sort(key=lambda z: -z["pharma_composite_score"])
            picked = sorted(top_audit[:3], key=lambda z: z["offset_from_ppas"])

        top_audit.sort(key=lambda z: -z["pharma_composite_score"])
        audited_priority_pool[gene] = top_audit
        print(f"    >>> [SELECTED Top-3 Microwalk Trio for {gene}] offsets={[x['offset_from_ppas'] for x in picked]} "
              f"(steps={[picked[1]['offset_from_ppas']-picked[0]['offset_from_ppas'], picked[2]['offset_from_ppas']-picked[1]['offset_from_ppas']]} nt) | "
              f"SNPs={[x['has_common_snp'] for x in picked]} | Cyno={[x['cyno_macFas5_mm'] for x in picked]} | "
              f"dGnet={[x['dg_net_kcal'] for x in picked]}", flush=True)
        for idx_p, c in enumerate(picked, 1):
            row = {
                "order_id": f"IASO-{gene}-MW{idx_p}",
                "panel_section": "Tier1_Lead" if gene in ("IFNAR1", "IFNAR2", "IKZF1") else ("RA_Restricted" if gene == "MAPK1" else "Secondary_Target"),
                "role": f"Microwalk #{idx_p} (off={c['offset_from_ppas']:+d}nt)",
                "gene": gene, "tier_desc": c["tier_desc"],
                "chrom": c["chrom"], "strand": c["strand"], "offset_from_ppas": c["offset_from_ppas"],
                "target_hg38_coord": c["target_hg38_coord"],
                "aso_seq_5to3": c["aso_seq_5to3"], "idt_2moe_5mc_ps": c["idt_2moe_5mc_ps"],
                "delta_prox_raw": c["delta_prox_raw"], "delta_prox_refold": c["delta_prox_refold"],
                "delta_dist_refold": c["delta_dist_refold"], "hotspot_ma15_suppression": c["hotspot_ma15_suppression"],
                "cryptic_pas_max_delta": c["cryptic_pas_max_delta"], "cryptic_pas_escape_flag": c["cryptic_pas_escape_flag"],
                "refold_flank_max_abs_dbpp": c["refold_flank_max_abs_dbpp"],
                "dg_duplex_kcal": c["dg_duplex_kcal"], "dg_open_kcal": c["dg_open_kcal"],
                "dg_aso_self_kcal": c["dg_aso_self_kcal"], "dg_aso_dimer_kcal": c["dg_aso_dimer_kcal"],
                "dg_moe_kcal": c["dg_moe_kcal"], "dg_5mc_kcal": c["dg_5mc_kcal"], "dg_ps_penalty_kcal": c["dg_ps_penalty_kcal"],
                "dg_net_kcal": c["dg_net_kcal"], "in_roche_sweet_spot": c["in_roche_sweet_spot"],
                "high_affinity_offtarget_warning": c["high_affinity_offtarget_warning"],
                "max_seed_unpaired_prob": c["max_seed_unpaired_prob"],
                "gc_pct": c["gc_pct"], "cpg_count": c["cpg_count"], "max_g_run": c["max_g_run"], "max_poly_y_run": c["max_poly_y_run"],
                "shannon_h1": c["shannon_h1"], "stealth_score": c["stealth_score"], "nlorem_seq_pass": c["nlorem_seq_pass"],
                "refseq_offtarget_20_1mm_17": c["refseq_offtarget_20_1mm_17"],
                "gggenome_status": c["gggenome_status"],
                "premRNA_offtarget_d0": c["premRNA_offtarget_d0"], "premRNA_offtarget_d1": c["premRNA_offtarget_d1"],
                "premRNA_offtarget_d2": c["premRNA_offtarget_d2"], "premRNA_offtarget_bulge_d1_d2": c["premRNA_offtarget_bulge_d1_d2"],
                "dg_offtarget_min_kcal": c["dg_offtarget_min_kcal"], "ddg_roche_margin_kcal": c["ddg_roche_margin_kcal"],
                "worst_offtarget_gene": c["worst_offtarget_gene"],
                "snp_api_status": c["snp_api_status"], "n_variants_in_20nt": c["n_variants_in_20nt"],
                "has_common_snp": c["has_common_snp"], "max_maf": c["max_maf"], "common_snp_ids": c["common_snp_ids"],
                "cyno_macFas5_mm": c["cyno_macFas5_mm"], "mouse_mm39_mm": c["mouse_mm39_mm"],
                "cis_motifs": c["cis_motifs"], "displaced_rbps": c["displaced_rbps"],
            }
            final_panel_rows.append(row)

    # 5. Build MASON Dinucleotide-Preserving GC-Stratified Negative Controls (LowGC 30-40% & MidGC 45-55%)
    low_gc_tmpls = [r["aso_seq_5to3"] for r in final_panel_rows if r["gene"] in ("IFNAR1", "IFNAR2", "CD40") and 25.0 <= r["gc_pct"] <= 42.0] or ["AAACGTTTGTCTCAACTCTT", "TGTACTGTTTGCTCTTTATT", "AATTTTATTTAGCCAGTCTC"]
    mid_gc_tmpls = [r["aso_seq_5to3"] for r in final_panel_rows if r["gene"] in ("IKZF1", "MAPK1") and 40.0 <= r["gc_pct"] <= 58.0] or ["CCAGAGGAAAGCAACACTGA", "CAGAGTATTCGTTGCATTTA"]
    mason_ctrls = build_mason_gc_stratified_controls(low_gc_tmpls, mid_gc_tmpls, refmrna_gz, acc_to_gene, genc_idx, genc_starts, genc_max_ends, cache_dir)
    final_panel_rows.append(mason_ctrls["IASO-CTRL-NT-LOWGC"])
    final_panel_rows.append(mason_ctrls["IASO-CTRL-NT-MIDGC"])

    # Add clearly partitioned N=1 Consensus Universal Transfection Positive Control reference (MALAT1)
    final_panel_rows.append({
        "order_id": "REF-CTRL-MALAT1",
        "panel_section": "Positive_Transfection_Ref_Separate",
        "role": "N=1 Consensus Universal Nuclear Transfection Control (RNase H1 Gapmer; Separate from APA Panel)",
        "gene": "MALAT1", "tier_desc": "Reference nuclear transfection control only (not steric-blocking APA)",
        "chrom": "chr11", "strand": "+", "offset_from_ppas": 0, "target_hg38_coord": "Literature_Ref(N=1_Consensus)",
        "aso_seq_5to3": "SEE_N1_CONSENSUS_REF", "idt_2moe_5mc_ps": "Use standard validated MALAT1 5-10-5 2'-MOE gapmer (e.g. Ionis/IDT MALAT1 positive control) in parallel wells to verify nuclear delivery",
        "delta_prox_raw": "N/A", "delta_prox_refold": "N/A", "delta_dist_refold": "N/A", "hotspot_ma15_suppression": "N/A",
        "cryptic_pas_max_delta": "N/A", "cryptic_pas_escape_flag": "N/A", "refold_flank_max_abs_dbpp": "N/A",
        "dg_duplex_kcal": "N/A", "dg_open_kcal": "N/A", "dg_aso_self_kcal": "N/A", "dg_aso_dimer_kcal": "N/A",
        "dg_moe_kcal": "N/A", "dg_5mc_kcal": "N/A", "dg_ps_penalty_kcal": "N/A",
        "dg_net_kcal": "N/A", "in_roche_sweet_spot": "N/A", "high_affinity_offtarget_warning": "N/A",
        "max_seed_unpaired_prob": "N/A", "gc_pct": "N/A", "cpg_count": "N/A", "max_g_run": "N/A", "max_poly_y_run": "N/A",
        "shannon_h1": "N/A", "stealth_score": "N/A", "nlorem_seq_pass": "N/A",
        "refseq_offtarget_20_1mm_17": "N/A", "gggenome_status": "Reference_Only",
        "premRNA_offtarget_d0": "N/A", "premRNA_offtarget_d1": "N/A", "premRNA_offtarget_d2": "N/A", "premRNA_offtarget_bulge_d1_d2": "N/A",
        "dg_offtarget_min_kcal": "N/A", "ddg_roche_margin_kcal": "N/A", "worst_offtarget_gene": "N/A",
        "snp_api_status": "N/A", "n_variants_in_20nt": "N/A", "has_common_snp": "N/A", "max_maf": "N/A", "common_snp_ids": "N/A",
        "cyno_macFas5_mm": "N/A", "mouse_mm39_mm": "N/A",
        "cis_motifs": "Nuclear_lncRNA_Knockdown_Control", "displaced_rbps": "None (RNase_H1_Control)",
    })

    panel_csv = RESULTS_DIR / "wetlab_microwalk_panel_v10_1.csv"
    with open(panel_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(final_panel_rows[0].keys()))
        w.writeheader(); w.writerows(final_panel_rows)

    out_summary = {
        "thermo_chemistry_constants": {
            "dg_moe_per_nt_kcal": DG_MOE_PER_NT,
            "dg_5mc_per_c_kcal": DG_5MC_PER_C,
            "dg_ps_penalty_per_linkage_kcal": DG_PS_PER_LINK,
            "roche_sweet_spot_kcal": [ROCHE_SWEET_LO, ROCHE_SWEET_HI],
            "overbinding_warning_kcal": ROCHE_OVERBIND_WARN,
            "formula": "dG_net = dG_duplex(ViennaRNA) + dG_open(ViennaRNA hc_add_up) + max(0, -dG_self) + dG_MOE + dG_5mC + dG_PS",
        },
        "scan_stats_15targets": gpu_data["scan_stats"],
        "api_failures_explicit_log": api_failures,
        "n_priority_microwalk_asos": 15,
        "mason_negative_controls": mason_ctrls,
        "wetlab_microwalk_panel_v10_1": final_panel_rows,
        "audited_priority_pool_top8_per_gene": audited_priority_pool,
        "elapsed_local_s": round(time.time() - t0, 1),
    }
    pharma_json = RESULTS_DIR / "pharma_grade_upgrade_v10_1.json"
    pharma_json.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n=== [DONE Sections 3-5 Local] Exported {panel_csv.name} & {pharma_json.name} (API errors={len(api_failures)}) in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["gpu", "local"], required=True)
    args = ap.parse_args()
    if args.phase == "gpu":
        run_phase_gpu()
    else:
        run_phase_local()
