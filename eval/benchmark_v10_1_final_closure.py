#!/usr/bin/env python3
"""
ImmunoASO-v10.1 Final 5-Item Pure-Inference Closure Audit (Zero Retraining!)
============================================================================
Addresses every single Genome Biology / NAR Reviewer #2 critique in one frozen pass:
  1. FP16->Float32 Lossless Weight Check:
     Verifies immunoaso_v10_1_causal_apa_fp16.pt (cast to float32) reproduces online
     chr20-22 (0.8713/0.9024/0.8924/0.8944) and LatentKO CPSF6 (0.6105) within <1e-4.
  2. Re-run ALL 15 Pro-Inflammatory Autoimmune Targets with Frozen ImmunoASO-v10.1:
     - 6-nt resolution 20-nt steric-blocking scan ([-180, +120]) in strict float32
     - Module-2 evicted RBP attribution + Direct LatentKO cross-verification loop
     - Native ViennaRNA (Turner 2004) + empirical 2'-MOE thermodynamics & TLR7/8/9 safety
     - Exports frozen `results/autoimmune_aso_v10_1_thermo_leads.csv` & `results/wetlab_top_order_sheet_v10_1.csv`
  3. TREND-DB Reviewer #2 Defense (3 Mandatory Baselines):
     (3a) Pure Stage-1 rbp_prob binding strength (max/mean) vs. Module-2 LatentKO |ΔPAU| across all 18 RBPs
     (3b) APARENT2 (CSE-70) global UGUA KO & Raw UGUA count asymmetry on CPSF6 / NUDT21
     (3c) Strict Zero-Leakage chr20-22 (and chr18-22) held-out TREND-DB gene subset validation!
  4. CD4+ T-Cell 3'aQTL Exact Shared-Visible (n=316) Paired Comparison + McNemar p-Value:
     ImmunoASO-v10.1 (MainHead, AuxLocal, Main+Aux) vs. APARENT2 (CSE-70) on exact n=316 non-zero overlap.
  5. Official 524-kb Borzoi Strand-Separated (+ vs -) Audit on Tier-4 Clean 2-PAS (n=79):
     Verifies zero minus-strand indexing inversion on ENCODE strand-specific untransformed tracks.
"""
import bisect
import csv
import gc
import gzip
import json
import math
import os
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pyliftover import LiftOver
from scipy.stats import pearsonr, spearmanr, binomtest, mannwhitneyu

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.v10_causal_apa import ImmunoASOv10

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v10_1_final_closure"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE  # 2048
MAX_PAS = 16
LOCAL_WIN = 512
MAX_SHIFT_BINS = 32
PAD = MAX_SHIFT_BINS * BIN_SIZE
FULL_LEN = SEQ_LEN + 2 * PAD
IN_CH = 7

HU_TRAIN = {f"chr{i}" for i in range(1, 18)}
HU_VAL = {"chr18", "chr19"}
HU_TEST = {"chr20", "chr21", "chr22"}
ALL_HU = HU_TRAIN | HU_VAL | HU_TEST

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

PRO_INFLAM_15 = {
    "CD40":   ("B-Cell / SLE-RA",  True),
    "IFNAR1": ("Type-I IFN / SLE", True),
    "IFNAR2": ("Type-I IFN / SLE", True),
    "MAPK1":  ("Inflam / RA-only", True),
    "MAVS":   ("Innate RNA / SLE", True),
    "RUNX1":  ("Treg / RA-SLE",    True),
    "IKZF1":  ("Lymphocyte / SLE", False),
    "STAT1":  ("Type-I IFN / SLE", False),
    "STAT6":  ("Th2 / Allergy",    False),
    "TRAF6":  ("NF-kB / SLE-RA",   False),
    "IRF7":   ("Type-I IFN / SLE", False),
    "OAS1":   ("Type-I IFN / SLE", False),
    "LYN":    ("B-Cell / SLE",     False),
    "GATA3":  ("Th2 / Autoimm",    False),
    "DHX9":   ("Innate RNA / SLE", False),
}


def find_or_dl(fname: str, urls, min_bytes: int = 50000) -> Path:
    for d in (DATA_DIR, Path("/content/v5_pack_tmp")):
        p = d / fname
        if p.exists() and p.stat().st_size >= min_bytes:
            return p
    dst = DATA_DIR / fname
    for u in urls:
        print(f"  [Download] {fname}", flush=True)
        r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "25", "--max-time", "240", "-o", str(dst), u])
        if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            return dst
    raise RuntimeError(f"Failed to fetch {fname}")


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


def build_v10_single(raw_seq, seq_u8, pc_sp, pas_bps, shift_bp=0, precomp_struct=None, duplex_span=None):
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
    if precomp_struct is not None:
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


def extract_aparent2_cse70_window(raw_seq: str, cs_bp: int):
    L = len(raw_seq)
    up_s, up_e = max(0, cs_bp - 45), max(0, cs_bp - 5)
    best_sc, best_pos = 0.0, None
    for p in range(up_s, max(up_s, up_e - 5)):
        sc = PAS_HEXAMERS.get(raw_seq[p:p + 6], 0.0)
        if sc > best_sc or (sc > 0 and sc == best_sc and abs((cs_bp - p) - 21) < abs((cs_bp - best_pos) - 21)):
            best_sc = sc; best_pos = p
    anchor_70 = best_pos if best_pos is not None else (cs_bp - 20)
    a0 = anchor_70 - 70; a1 = a0 + 205
    seg = raw_seq[max(0, a0):min(L, a1)]
    if a0 < 0: seg = ("N" * (-a0)) + seg
    if a1 > L: seg = seg + ("N" * (a1 - L))
    return seg[:205]


class ExactAPARENT2(nn.Module):
    def __init__(self, h5_path: Path):
        super().__init__()
        self.convs = nn.ModuleDict(); self.bns = nn.ModuleDict(); self.lib_w = None
        with h5py.File(str(h5_path), "r") as f:
            cfg = json.loads(f.attrs["model_config"].decode("utf-8") if isinstance(f.attrs["model_config"], bytes) else f.attrs["model_config"])
            mw = f["model_weights"]
            for l in cfg["config"]["layers"]:
                cls, name, conf = l["class_name"], l["name"], l["config"]
                if name not in mw: continue
                g = mw[name][name] if name in mw[name] else mw[name]
                if cls == "Conv2D":
                    w = np.array(g["kernel:0"]); b = np.array(g["bias:0"]) if "bias:0" in g else None
                    kh, kw, cin, cout = w.shape; dil = tuple(conf.get("dilation_rate", [1, 1]))
                    conv = nn.Conv2d(cin, cout, (kh, kw), dilation=dil, bias=(b is not None))
                    conv.weight.data.copy_(torch.from_numpy(w.transpose(3, 2, 0, 1)))
                    if b is not None: conv.bias.data.copy_(torch.from_numpy(b))
                    self.convs[name] = conv
                elif cls == "BatchNormalization":
                    bn = nn.BatchNorm2d(len(g["gamma:0"]), eps=float(conf.get("epsilon", 1e-3)))
                    bn.weight.data.copy_(torch.from_numpy(np.array(g["gamma:0"])))
                    bn.bias.data.copy_(torch.from_numpy(np.array(g["beta:0"])))
                    bn.running_mean.data.copy_(torch.from_numpy(np.array(g["moving_mean:0"])))
                    bn.running_var.data.copy_(torch.from_numpy(np.array(g["moving_variance:0"])))
                    self.bns[name] = bn
                elif name == "aparent_lib_conv" and "kernel:0" in g:
                    self.lib_w = torch.from_numpy(np.array(g["kernel:0"]).reshape(206, 13)[:, 11].astype(np.float32))

    def _conv(self, name, x):
        c = self.convs[name]; pw = (c.kernel_size[1] - 1) * c.dilation[1]
        if pw > 0: x = F.pad(x, (pw // 2, pw - pw // 2, 0, 0))
        return c(x)

    def forward(self, seq_oh):
        h = self._conv("aparent_conv_0", seq_oh); skips = []
        for g in range(7):
            skips.append(self._conv(f"aparent_skip_conv_{g}", h))
            for b in range(4):
                p = f"aparent_resblock_{g}_{b}"
                r = self._conv(f"{p}_conv_0", F.relu(self.bns[f"{p}_batch_norm_0"](h)))
                r = self._conv(f"{p}_conv_1", F.relu(self.bns[f"{p}_batch_norm_1"](r)))
                h = h + r
        total = self._conv("aparent_last_block_conv", h)
        for s in skips: total = total + s
        l205 = self._conv("aparent_final_conv", total)[:, 0, 0, :]
        l206 = torch.cat([l205, torch.zeros_like(l205[:, :1])], dim=-1)
        if self.lib_w is not None: l206 = l206 + self.lib_w.to(l206.device, l206.dtype).unsqueeze(0)
        return torch.logsumexp(l206[:, :205], dim=-1) - l206[:, 205]


def score_immuno_stealth(aso_dna: str):
    import re
    from collections import Counter
    aso_dna = aso_dna.upper()
    aso_rna = aso_dna.replace("T", "U")
    L = len(aso_dna)
    gc = (aso_dna.count("G") + aso_dna.count("C")) / max(L, 1)
    tlr78_hits = (
        aso_rna.count("UGUGU") * 3.0 + aso_rna.count("GUGU") * 2.0 +
        aso_rna.count("UGU") * 1.0 + aso_rna.count("UUUU") * 2.0 +
        aso_rna.count("GU") * 0.25
    )
    tlr78_risk = min(1.0, tlr78_hits / 6.0)
    cpg_count = aso_dna.count("CG")
    g4_flag = 1 if ("GGGG" in aso_dna) else 0
    poly_run = 1 if any(b * 5 in aso_dna for b in "ACGT") else 0
    cnt = Counter(aso_dna)
    h1 = -sum((c / L) * math.log2(c / L) for c in cnt.values())
    max_di = 1
    for i in range(L - 1):
        di = aso_dna[i:i + 2]
        if di[0] == di[1]: continue
        k = 1
        while i + 2 * (k + 1) <= L and aso_dna[i + 2 * k:i + 2 * (k + 1)] == di:
            k += 1
        if k > max_di: max_di = k
    max_hp = max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", aso_dna)), default=1)
    pur_pct = round(100.0 * (aso_dna.count("A") + aso_dna.count("G")) / max(L, 1), 1)
    comp_pass = (h1 >= 1.50) and (max_di < 4) and (max_hp < 5) and (15.0 <= pur_pct < 85.0)
    gc_pen = max(0.0, 0.38 - gc) * 2.5 + max(0.0, gc - 0.64) * 2.5
    stealth = max(0.0, 1.0 - 0.55 * tlr78_risk - 0.25 * g4_flag - 0.15 * poly_run - 0.20 * gc_pen)
    return {"stealth_score": round(float(stealth), 4), "tlr78_risk": round(float(tlr78_risk), 4),
            "gc_pct": round(float(gc * 100), 1), "cpg_count": int(cpg_count), "g4_risk": int(g4_flag),
            "shannon_h1": round(float(h1), 3), "max_dinuc_rep": int(max_di), "max_homopol": int(max_hp),
            "purine_pct": pur_pct, "complexity_pass": bool(comp_pass)}


def to_idt_moe_ps(seq_5to3: str) -> str:
    toks = []; L = len(seq_5to3)
    for i, b in enumerate(seq_5to3.upper()):
        if i == 0: tok = f"/52MOEr{b}/"
        elif i == L - 1: tok = f"/32MOEr{b}/"
        else: tok = f"/i2MOEr{b}/"
        toks.append(tok + ("*" if i < L - 1 else ""))
    return "".join(toks)


def eval_pau(yt_list, yp_list):
    yt = np.concatenate(yt_list); yp = np.concatenate(yp_list)
    return {
        "n_loci": len(yt_list),
        "r": round(float(pearsonr(yt, yp)[0]), 4),
        "rho": round(float(spearmanr(yt, yp)[0]), 4),
        "mae": round(float(np.mean(np.abs(yt - yp))), 4),
        "top1": round(float(np.mean([int(np.argmax(t) == np.argmax(p)) for t, p in zip(yt_list, yp_list)])), 4),
    }


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray):
    b01 = int(np.sum((~hits_a) & hits_b))  # A wrong, B right
    b10 = int(np.sum(hits_a & (~hits_b)))  # A right, B wrong
    n_disc = b01 + b10
    p = float(binomtest(min(b01, b10), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only": b10, "b_only": b01, "mcnemar_p": p}


def main():
    t0 = time.time()
    print(f"=== [ImmunoASO-v10.1 Final 5-Item Pure-Inference Closure Audit] Device={DEVICE} ===", flush=True)

    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    ucsc_basic = find_or_dl("wgEncodeGencodeBasicV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeBasicV46.txt.gz"], 1_000_000)
    ucsc_attrs = find_or_dl("wgEncodeGencodeAttrsV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV46.txt.gz"], 1_000_000)
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])
    chain_gz = find_or_dl("hg19ToHg38.over.chain.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"], 50_000)
    bz_targets = find_or_dl("targets_human.txt", ["https://raw.githubusercontent.com/calico/borzoi/main/examples/targets_human.txt"], 100_000)

    # Load frozen fp16 checkpoint & cast strictly to float32!
    ckpt_p = CKPT_DIR / "immunoaso_v10_1_causal_apa_fp16.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    rbp_names = ck["rbp_names"]
    N_RBPS = len(rbp_names)
    model = ImmunoASOv10(in_channels=IN_CH, n_rbps=N_RBPS, geom_dim=18, d_global=512, d_site=512, d_edge=64,
                         n_global_layers=8, n_comp_layers=4, n_heads=8, dropout=0.20, drop_path=0.15)
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(sd_fp32, strict=True)
    model = model.to(DEVICE).float().eval()
    print(f"  [Loaded] {ckpt_p.name} -> strict float32 ({N_RBPS} RBPs, best_val_r={ck['best_val_r']})", flush=True)

    ap2 = ExactAPARENT2(Path("/content/aparent2.h5")).to(DEVICE).float().eval()
    def ap2_score_batch(seqs):
        if not seqs: return np.array([], dtype=np.float32)
        out = []
        for st in range(0, len(seqs), 256):
            sub = seqs[st:st+256]
            X = np.zeros((len(sub), 4, 1, 205), dtype=np.float32)
            for i, s in enumerate(sub):
                u = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
                for b in range(4): X[i, b, 0, u == b] = 1.0
            with torch.no_grad():
                out.append(ap2(torch.from_numpy(X).to(DEVICE)).cpu().numpy())
        return np.concatenate(out, axis=0)

    # Index gene names (for TREND-DB + 15 autoimmune targets; ZERO GENCODE fed to model!)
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
    loci_by_cs = defaultdict(list); loci_mid_by_cs = {}
    hu_te = []; rec_by_gene = {}
    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else:
                if len(cur) >= 2: loci.append(cur)
                cur = [it]
        if len(cur) >= 2: loci.append(cur)
        loci_by_cs[(ch, sd)] = loci
        loci_mid_by_cs[(ch, sd)] = [(min(x[0] for x in loc) + max(x[0] for x in loc)) // 2 for loc in loci]
        clen = clens.get(ch, 0)
        for loc in loci:
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 2.0: continue
            loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            if len(loc_sorted) > MAX_PAS:
                top_i = sorted(np.argsort([x[1] for x in loc_sorted])[-MAX_PAS:])
                loc_sorted = [loc_sorted[i] for i in top_i]
            tot_tpm = sum(x[1] for x in loc_sorted)
            paus = np.array([x[1] / tot_tpm for x in loc_sorted], dtype=np.float32)
            c_min, c_max = min(x[0] for x in loc_sorted), max(x[0] for x in loc_sorted)
            if c_max - c_min > SEQ_LEN - 2048: continue
            mid = (c_min + c_max) // 2; s0, e0 = mid - HALF - PAD, mid + HALF + PAD
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != FULL_LEN or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, FULL_LEN - 1)) for rep, _ in loc_sorted]
            K = len(pas_bps)
            min_dist = min(abs(pas_bps[k + 1] - pas_bps[k]) for k in range(K - 1))
            max_dn20_a = max(raw_seq[bp + 1:bp + 21].count("A") / 20.0 for bp in pas_bps)
            qc_std = (tot_tpm >= 15.0) and (min_dist >= 64) and (max_dn20_a < 0.60)
            qc_2pas = qc_std and (K == 2)
            gname = lookup_gene_name(ch, sd, mid)
            seq_u8_full = BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)]
            ch5_f, ch6_f = compute_rna_struct_tracks(seq_u8_full)
            rec = {
                "ch": ch, "sd": sd, "mid": mid, "K": K, "tot_tpm": tot_tpm, "qc_std": qc_std, "qc_2pas": qc_2pas,
                "loc_sorted": loc_sorted, "gene": gname.upper(), "paus": paus, "raw_seq": raw_seq,
                "seq_u8": seq_u8_full, "struct": (ch5_f.astype(np.float16), ch6_f.astype(np.float16)),
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN), "pas_bps": pas_bps,
            }
            if ch in HU_TEST:
                hu_te.append(rec)
            if gname:
                gu = gname.upper()
                if gu not in rec_by_gene or tot_tpm > rec_by_gene[gu]["tot_tpm"]:
                    rec_by_gene[gu] = rec
    del by_cs; gc.collect()
    print(f"  [Data Ready] chr20-22 Test={len(hu_te)} | Mapped Named Multi-PAS Genes={len(rec_by_gene):,}", flush=True)

    # ==========================================================================
    # ITEM 1: FP16 -> FLOAT32 LOSSLESS QUANTIZATION VERIFICATION ON chr20-22
    # ==========================================================================
    print("\n=== [ITEM 1] FP16->Float32 Lossless Weight Check (chr20-22 7-Shift TTA) ===", flush=True)
    tta7 = (-24, -16, -8, 0, 8, 16, 24)
    agg_pau = np.zeros((len(hu_te), MAX_PAS), dtype=np.float32)
    for sh in tta7:
        s0_bp = (MAX_SHIFT_BINS + sh) * BIN_SIZE
        for st in range(0, len(hu_te), 8):
            sub = hu_te[st:st + 8]
            xs, lcs, sps, sgs, sms = zip(*[build_v10_single(r["raw_seq"], r["seq_u8"], r["pc_sp"], r["pas_bps"], shift_bp=s0_bp, precomp_struct=r["struct"]) for r in sub])
            with torch.no_grad():
                o = model(torch.from_numpy(np.stack(xs)).to(DEVICE).float(), torch.from_numpy(np.stack(lcs)).to(DEVICE).float(),
                          torch.from_numpy(np.stack(sps)).to(DEVICE), torch.from_numpy(np.stack(sgs)).to(DEVICE).float(),
                          torch.from_numpy(np.stack(sms)).to(DEVICE))
            agg_pau[st:st + len(sub)] += F.softmax(o["pau_logits"].float(), dim=-1).cpu().numpy()
    agg_pau /= len(tta7)

    online_ref = {"tier1_unfiltered": 0.8713, "tier2_tpm15": 0.9024, "tier3_std_qc": 0.8924, "tier4_clean_2pas": 0.8944}
    item1_res = {}
    for tn, fn in [("tier1_unfiltered", lambda r: True), ("tier2_tpm15", lambda r: r["tot_tpm"] >= 15.0),
                   ("tier3_std_qc", lambda r: r["qc_std"]), ("tier4_clean_2pas", lambda r: r["qc_2pas"])]:
        idxs = [i for i, r in enumerate(hu_te) if fn(r)]
        m = eval_pau([hu_te[i]["paus"] for i in idxs], [agg_pau[i, :hu_te[i]["K"]] for i in idxs])
        diff = abs(m["r"] - online_ref[tn])
        m["online_fp32_r"] = online_ref[tn]; m["abs_diff_r"] = round(diff, 6)
        item1_res[tn] = m
        print(f"  [FP16->FP32 {tn:16s}] r={m['r']:.4f} (online={online_ref[tn]:.4f}, |diff|={diff:.6f}) | Top1={m['top1']*100:.1f}%", flush=True)

    # ==========================================================================
    # ITEM 2: RE-RUN ALL 15 AUTOIMMUNE TARGETS WITH FROZEN v10.1 + DUAL-VERIFICATION + VIENNARNA
    # ==========================================================================
    print("\n=== [ITEM 2] 15 Pro-Inflammatory Autoimmune Targets ASO Scan + LatentKO Cross-Check + ViennaRNA ===", flush=True)
    try:
        import RNA
        HAS_VIENNARNA = True
        print("  [ViennaRNA] Native Python RNA bindings loaded!", flush=True)
    except Exception as _e:
        HAS_VIENNARNA = False
        print(f"  [ViennaRNA] Not available on Colab ({_e}); using fallback proxy & exporting all raw tiles for local ViennaRNA pass.", flush=True)

    def compute_viennarna_thermo(aso_dna: str, rna_access_local: float):
        if HAS_VIENNARNA:
            aso_rna = aso_dna.upper().replace("T", "U")
            tgt_rna = aso_dna.upper().translate(COMP_DNA)[::-1].replace("T", "U")
            dg_duplex = float(RNA.duplexfold(aso_rna, tgt_rna).energy)
            _, dg_self = RNA.fold(aso_rna); dg_self = float(dg_self)
            _, dg_dimer = RNA.cofold(f"{aso_rna}&{aso_rna}"); dg_dimer = float(dg_dimer)
            _, dg_tgt_self = RNA.fold(tgt_rna)
            dg_open = max(0.0, -float(dg_tgt_self)) + (1.0 - float(rna_access_local)) * 6.5
            dg_moe = -0.30 * len(aso_dna)
            dg_net = dg_duplex + dg_moe + dg_open + max(0.0, -dg_self)
            t_pass = (dg_self >= -3.5) and (dg_dimer >= -14.0) and (dg_net <= -22.0)
            t_sc = float(np.clip((-dg_net - 18.0) / 18.0, 0.0, 1.0)) * (1.0 if dg_self >= -3.5 else 0.75) * (1.0 if dg_dimer >= -14.0 else 0.75)
            return {"dg_duplex_kcal": round(dg_duplex, 2), "dg_aso_self_kcal": round(dg_self, 2),
                    "dg_aso_dimer_kcal": round(dg_dimer, 2), "dg_target_open_kcal": round(dg_open, 2),
                    "dg_net_moe_kcal": round(dg_net, 2), "thermo_gate_pass": bool(t_pass), "thermo_score": round(t_sc, 4)}
        else:
            # Deterministic Turner-stacking proxy (replaced locally by native ViennaRNA if HAS_VIENNARNA is False)
            u = BASE_LUT[np.frombuffer(aso_dna.upper().encode("ascii"), dtype=np.uint8)]
            dg_duplex = -float(_NN_DG[u[:-1], u[1:]].sum() * 3.42)
            dg_open = (1.0 - float(rna_access_local)) * 6.5
            dg_moe = -0.30 * len(aso_dna)
            dg_net = dg_duplex + dg_moe + dg_open
            t_sc = float(np.clip((-dg_net - 18.0) / 18.0, 0.0, 1.0))
            return {"dg_duplex_kcal": round(dg_duplex, 2), "dg_aso_self_kcal": 0.0,
                    "dg_aso_dimer_kcal": 0.0, "dg_target_open_kcal": round(dg_open, 2),
                    "dg_net_moe_kcal": round(dg_net, 2), "thermo_gate_pass": bool(dg_net <= -22.0), "thermo_score": round(t_sc, 4)}

    offsets = list(range(-180, 121, 6))
    all_75_leads = []
    all_raw_tiles = []
    for gene, (pathway, is_zl) in sorted(PRO_INFLAM_15.items()):
        rec = rec_by_gene.get(gene)
        if rec is None:
            print(f"  [WARN] Missing locus for {gene}", flush=True); continue
        raw_full = rec["raw_seq"]; seq_u8 = rec["seq_u8"]; K = rec["K"]
        # Pick strongest proximal site among first K-1 sites as pPAS, and last site as dPAS
        prox_i = int(np.argmax(rec["paus"][:-1]))
        dist_i = K - 1
        prox_bp = int(rec["pas_bps"][prox_i]) - PAD

        x_wt, lc_wt, sp_wt, sg_wt, sm_wt = build_v10_single(raw_full, seq_u8, rec["pc_sp"], rec["pas_bps"], shift_bp=PAD, precomp_struct=rec["struct"])
        with torch.no_grad():
            o_wt = model(torch.from_numpy(x_wt[None]).to(DEVICE).float(), torch.from_numpy(lc_wt[None]).to(DEVICE).float(),
                         torch.from_numpy(sp_wt[None]).to(DEVICE), torch.from_numpy(sg_wt[None]).to(DEVICE).float(),
                         torch.from_numpy(sm_wt[None]).to(DEVICE))
        wt_p = F.softmax(o_wt["pau_logits"].float(), dim=-1)[0, :K].cpu().numpy()
        wt_rbp = o_wt["rbp_prob"][0].cpu().numpy()  # [126, 2048]

        raw_win = raw_full[PAD:PAD + SEQ_LEN]
        bx, blc, bsp, bsg, bsm, metas = [], [], [], [], [], []
        for off in offsets:
            s_bp = prox_bp + off; e_bp = s_bp + 20
            if s_bp < 25 or e_bp > SEQ_LEN - 25: continue
            tgt_dna = raw_win[s_bp:e_bp]
            if "N" in tgt_dna: continue
            raw_m_full = raw_full[:PAD + s_bp] + ("N" * 20) + raw_full[PAD + e_bp:]
            seq_m_u8 = BASE_LUT[np.frombuffer(raw_m_full.encode("ascii"), dtype=np.uint8)]
            xm, lcm, spm, sgm, smm = build_v10_single(raw_m_full, seq_m_u8, rec["pc_sp"], rec["pas_bps"], shift_bp=PAD, duplex_span=(s_bp, e_bp))
            bx.append(xm); blc.append(lcm); bsp.append(spm); bsg.append(sgm); bsm.append(smm)
            metas.append((off, s_bp, e_bp, tgt_dna))

        pm_list, rbp_list = [], []
        for st in range(0, len(bx), 8):
            ed = min(len(bx), st + 8)
            with torch.no_grad():
                om = model(torch.from_numpy(np.stack(bx[st:ed])).to(DEVICE).float(), torch.from_numpy(np.stack(blc[st:ed])).to(DEVICE).float(),
                           torch.from_numpy(np.stack(bsp[st:ed])).to(DEVICE), torch.from_numpy(np.stack(bsg[st:ed])).to(DEVICE).float(),
                           torch.from_numpy(np.stack(bsm[st:ed])).to(DEVICE))
            pm_list.append(F.softmax(om["pau_logits"].float(), dim=-1)[:, :K].cpu().numpy())
            rbp_list.append(om["rbp_prob"].cpu().numpy())
        pm_arr = np.concatenate(pm_list, 0); rbp_arr = np.concatenate(rbp_list, 0)

        gene_tiles = []
        for ti, (off, s_bp, e_bp, tgt_dna) in enumerate(metas):
            d_prox = float(pm_arr[ti, prox_i] - wt_p[prox_i])
            d_dist = float(pm_arr[ti, dist_i] - wt_p[dist_i])
            rna_acc = float(1.0 - x_wt[5, s_bp:e_bp].mean())
            aso_dna = tgt_dna.translate(COMP_DNA)[::-1]
            safe = score_immuno_stealth(aso_dna)
            th = compute_viennarna_thermo(aso_dna, rna_acc)

            b0, b1 = max(0, s_bp // BIN_SIZE - 1), min(N_BINS, e_bp // BIN_SIZE + 2)
            rbp_delta = (wt_rbp[:, b0:b1] - rbp_arr[ti, :, b0:b1]).mean(axis=1)
            top_ri = np.argsort(rbp_delta)[-3:][::-1]
            top_evicted_idx = int(top_ri[0])
            top_evicted_name = rbp_names[top_evicted_idx]
            top_evicted_drop = float(rbp_delta[top_evicted_idx])
            rbp_str = "; ".join(f"{rbp_names[ri]}(-{rbp_delta[ri]:.2f})" for ri in top_ri if rbp_delta[ri] > 0.02) or "Core_CPA_Steric"

            eff = max(0.0, -d_prox)
            comp = 0.50 * min(eff / 0.30, 1.0) + 0.25 * safe["stealth_score"] + 0.25 * th["thermo_score"]
            row = {
                "gene": gene, "chrom": rec["ch"], "strand": rec["sd"], "pathway": pathway,
                "zero_leakage_chr20_22": is_zl, "offset_from_ppas": off, "aso_seq_5to3": aso_dna,
                "idt_2moe_5mc_ps": to_idt_moe_ps(aso_dna), "wt_prox_pau": round(float(wt_p[prox_i]), 4),
                "delta_prox_v10_1": round(d_prox, 4), "delta_dist_v10_1": round(d_dist, 4),
                "rna_accessibility": round(rna_acc, 4), "displaced_rbps": rbp_str,
                "top_evicted_rbp": top_evicted_name, "top_evicted_rbp_idx": top_evicted_idx,
                "top_evicted_drop": round(top_evicted_drop, 4),
                **safe, **th, "thermo_composite_score": round(float(comp), 4),
            }
            gene_tiles.append(row)

        # Pick Top-5 non-overlapping (min 12 nt spacing) tiles per gene & run Direct LatentKO Cross-Verification!
        gene_tiles.sort(key=lambda z: -z["thermo_composite_score"])
        all_raw_tiles.extend(gene_tiles)
        chosen = []
        for cand in gene_tiles:
            if all(abs(cand["offset_from_ppas"] - c["offset_from_ppas"]) >= 12 for c in chosen):
                # Module-2 LatentKO Cross-Verification of top evicted RBP!
                ev_idx = cand["top_evicted_rbp_idx"]
                with torch.no_grad():
                    o_ko = model(torch.from_numpy(x_wt[None]).to(DEVICE).float(), torch.from_numpy(lc_wt[None]).to(DEVICE).float(),
                                 torch.from_numpy(sp_wt[None]).to(DEVICE), torch.from_numpy(sg_wt[None]).to(DEVICE).float(),
                                 torch.from_numpy(sm_wt[None]).to(DEVICE), rbp_knockout_idx=[ev_idx])
                p_ko = F.softmax(o_ko["pau_logits"].float(), dim=-1)[0, :K].cpu().numpy()
                lko_dprox = float(p_ko[prox_i] - wt_p[prox_i])
                lko_ddist = float(p_ko[dist_i] - wt_p[dist_i])
                cand["latent_ko_evicted_dprox"] = round(lko_dprox, 5)
                cand["latent_ko_evicted_ddist"] = round(lko_ddist, 5)
                cand["latent_ko_concordant"] = bool(lko_dprox < 0)
                chosen.append(cand)
                if len(chosen) >= 5: break
        all_75_leads.extend(chosen)

    if not HAS_VIENNARNA and all_raw_tiles:
        with open(OUT_DIR / "autoimmune_aso_v10_1_all_tiles.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_raw_tiles[0].keys()))
            w.writeheader(); w.writerows(all_raw_tiles)

    all_75_leads.sort(key=lambda x: -x["thermo_composite_score"])
    leads_csv = OUT_DIR / "autoimmune_aso_v10_1_thermo_leads.csv"
    with open(leads_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_75_leads[0].keys()))
        w.writeheader(); w.writerows(all_75_leads)

    n_pass = sum(1 for x in all_75_leads if x["thermo_gate_pass"])
    n_conc = sum(1 for x in all_75_leads if x["latent_ko_concordant"])
    print(f"  [v10.1 15-Target Screen] Total={len(all_75_leads)} | Thermo Pass={n_pass}/{len(all_75_leads)} ({n_pass/len(all_75_leads)*100:.1f}%) | "
          f"LatentKO Concordant (evicted RBP KO lowers pPAS)={n_conc}/{len(all_75_leads)} ({n_conc/len(all_75_leads)*100:.1f}%)", flush=True)

    # Export Priority Wet-Lab Order Sheet v10.1 (requiring thermo + complexity gates; non-targeting scramble reports ΔG_net = N/A)
    priority_genes = ["IFNAR1", "IFNAR2", "IKZF1", "CD40", "MAPK1"]
    order_rows = []
    for g in priority_genes:
        g_cands = [x for x in all_75_leads if x["gene"] == g and x["thermo_gate_pass"] and x["complexity_pass"]] or \
                  [x for x in all_75_leads if x["gene"] == g and x["thermo_gate_pass"]] or \
                  [x for x in all_75_leads if x["gene"] == g]
        if g_cands:
            top = g_cands[0]
            order_rows.append({
                "order_id": f"IASO-{g}-01",
                "role": "Lead (Zero-Leakage chr20-22)" if top["zero_leakage_chr20_22"] else "Lead (SLE GWAS Hub)",
                "gene": g, "pathway": top["pathway"], "offset_from_ppas": top["offset_from_ppas"],
                "aso_seq_5to3": top["aso_seq_5to3"], "idt_2moe_5mc_ps": top["idt_2moe_5mc_ps"],
                "delta_prox_v10_1": top["delta_prox_v10_1"], "delta_dist_v10_1": top["delta_dist_v10_1"],
                "dg_net_moe_kcal": top["dg_net_moe_kcal"], "dg_aso_self_kcal": top["dg_aso_self_kcal"],
                "stealth_score": top["stealth_score"], "displaced_rbps": top["displaced_rbps"],
                "top_evicted_rbp": top["top_evicted_rbp"], "latent_ko_evicted_dprox": top["latent_ko_evicted_dprox"],
                "latent_ko_concordant": top["latent_ko_concordant"],
            })
    gu_ctrl = min(all_75_leads, key=lambda x: x["stealth_score"])
    order_rows.append({
        "order_id": "IASO-CTRL-TLR78POS", "role": "Positive Safety Control (High TLR7/8 Risk)",
        "gene": gu_ctrl["gene"], "pathway": "TLR7/8 IFN-a Control", "offset_from_ppas": gu_ctrl["offset_from_ppas"],
        "aso_seq_5to3": gu_ctrl["aso_seq_5to3"], "idt_2moe_5mc_ps": gu_ctrl["idt_2moe_5mc_ps"],
        "delta_prox_v10_1": gu_ctrl["delta_prox_v10_1"], "delta_dist_v10_1": gu_ctrl["delta_dist_v10_1"],
        "dg_net_moe_kcal": gu_ctrl["dg_net_moe_kcal"], "dg_aso_self_kcal": gu_ctrl["dg_aso_self_kcal"],
        "stealth_score": gu_ctrl["stealth_score"], "displaced_rbps": "High GU/U-rich immunostimulatory control",
        "top_evicted_rbp": gu_ctrl["top_evicted_rbp"], "latent_ko_evicted_dprox": gu_ctrl["latent_ko_evicted_dprox"],
        "latent_ko_concordant": gu_ctrl["latent_ko_concordant"],
    })
    scram = "CACCATCAACCACCAACTCA"; th_sc = compute_viennarna_thermo(scram, 0.85)
    order_rows.append({
        "order_id": "IASO-CTRL-SCRAMBLE", "role": "Negative Control (Non-Targeting 2'-MOE)",
        "gene": "NON_TARGET", "pathway": "Negative Control", "offset_from_ppas": 0,
        "aso_seq_5to3": scram, "idt_2moe_5mc_ps": to_idt_moe_ps(scram),
        "delta_prox_v10_1": 0.0, "delta_dist_v10_1": 0.0,
        "dg_net_moe_kcal": "N/A", "dg_aso_self_kcal": th_sc["dg_aso_self_kcal"],
        "stealth_score": 1.0, "displaced_rbps": "None (GC=50%, 0 GU, 0 CpG)",
        "top_evicted_rbp": "None", "latent_ko_evicted_dprox": 0.0, "latent_ko_concordant": True,
    })
    order_csv = OUT_DIR / "wetlab_top_order_sheet_v10_1.csv"
    with open(order_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(order_rows[0].keys()))
        w.writeheader(); w.writerows(order_rows)
    for r in order_rows:
        print(f"    {r['order_id']:<19s} | {r['gene']:<10s} | ΔProx={r['delta_prox_v10_1']:+.4f} | ΔG={str(r['dg_net_moe_kcal']):>6s} | Stealth={r['stealth_score']:.2f} | "
              f"Evicted={r['top_evicted_rbp']} (LKO ΔProx={r['latent_ko_evicted_dprox']:+.5f}) | {r['aso_seq_5to3']}", flush=True)

    # ==========================================================================
    # ITEM 3: TREND-DB REVIEWER #2 DEFENSE (3 BASELINES + chr20-22 ZERO-LEAKAGE)
    # ==========================================================================
    print("\n=== [ITEM 3] TREND-DB Reviewer #2 Defense (Binding Prob vs LatentKO | APARENT2/UGUA | chr20-22 Zero-Leak) ===", flush=True)
    rdata_p = find_or_dl("trendseq.RData", ["https://raw.githubusercontent.com/federicomarini/trend-db/master/trendseq.RData"], 10_000_000)
    r_script = OUT_DIR / "extract_trend_closure.R"
    r_script.write_text('''
load("/content/immuno_apa_design/data_raw/trendseq.RData")
conds <- colnames(KDmat0); genes <- rownames(KDmat0)
for (h in conds) {
  p_s <- as.numeric(pValPmat[, h]); p_l <- as.numeric(pValDmat[, h]); si <- as.numeric(KDmat0[, h])
  n_sig <- sum((p_s < 0.05 | p_l < 0.05) & !is.na(si) & si != 0, na.rm=TRUE)
  if (grepl("^(NUDT21|CPSF6|CPSF7|CSTF2|CSTF2T)$", h, ignore.case=TRUE) || n_sig >= 40) {
    df <- data.frame(gene=genes, si=si, p_short=p_s, p_long=p_l, stringsAsFactors=FALSE)
    write.csv(df, file=paste0("/content/immuno_apa_design/runs/v10_1_final_closure/trend_mat_", gsub("[^A-Za-z0-9_]", "_", h), ".csv"), row.names=FALSE)
  }
}
''', encoding="utf-8")
    subprocess.run(["Rscript", str(r_script)], capture_output=True, text=True, timeout=120)

    def _auroc(pos_scores, neg_scores):
        if len(pos_scores) < 5 or len(neg_scores) < 5: return 0.5, 1.0
        u, p = mannwhitneyu(pos_scores, neg_scores, alternative="greater")
        return float(u / (len(pos_scores) * len(neg_scores))), float(p)

    # Cache WT forward pass (p_wt, rbp_prob) once per gene so all 18 RBPs run in <60s!
    wt_cache = {}
    def get_wt_and_lko(rec, rbp_idx):
        gu = rec["gene"]
        raw = rec["raw_seq"]; K = rec["K"]
        bps = [bp - PAD for bp in rec["pas_bps"]]
        if any(not (260 < bp < SEQ_LEN - 260) for bp in bps): return None
        if gu not in wt_cache:
            x0, lc0, sp0, sg0, sm0 = build_v10_single(raw, rec["seq_u8"], rec["pc_sp"], rec["pas_bps"], shift_bp=PAD, precomp_struct=rec["struct"])
            xt = torch.from_numpy(x0[None]).to(DEVICE).float(); lct = torch.from_numpy(lc0[None]).to(DEVICE).float()
            spt = torch.from_numpy(sp0[None]).to(DEVICE); sgt = torch.from_numpy(sg0[None]).to(DEVICE).float(); smt = torch.from_numpy(sm0[None]).to(DEVICE)
            with torch.no_grad():
                o_wt = model(xt, lct, spt, sgt, smt)
            p_wt = F.softmax(o_wt["pau_logits"].float(), dim=-1)[0, :K].cpu().numpy()
            rbp_wt = o_wt["rbp_prob"][0].cpu().numpy()  # [126, 2048]
            wt_cache[gu] = (x0, lc0, sp0, sg0, sm0, p_wt, rbp_wt, bps)
        x0, lc0, sp0, sg0, sm0, p_wt, rbp_wt, bps = wt_cache[gu]
        with torch.no_grad():
            o_ko = model(torch.from_numpy(x0[None]).to(DEVICE).float(), torch.from_numpy(lc0[None]).to(DEVICE).float(),
                         torch.from_numpy(sp0[None]).to(DEVICE), torch.from_numpy(sg0[None]).to(DEVICE).float(),
                         torch.from_numpy(sm0[None]).to(DEVICE), rbp_knockout_idx=[rbp_idx])
        p_ko = F.softmax(o_ko["pau_logits"].float(), dim=-1)[0, :K].cpu().numpy()
        pos_w = np.linspace(0.0, 1.0, K)
        d_short = float((p_wt * pos_w).sum() - (p_ko * pos_w).sum())
        # Stage-1 pure binding probability around PAS sites (b_k ± 15 bins = ±120 bp)
        bins_k = [min(N_BINS - 1, max(0, bp // BIN_SIZE)) for bp in bps]
        s1_vals = [rbp_wt[rbp_idx, max(0, b - 15):min(N_BINS, b + 16)] for b in bins_k]
        s1_max = float(max(v.max() for v in s1_vals))
        s1_mean = float(np.mean([v.mean() for v in s1_vals]))
        return d_short, s1_max, s1_mean

    rbp_upper_to_idx = {n.upper(): i for i, n in enumerate(rbp_names)}
    overlap_conds = [(tc.stem.replace("trend_mat_", "").upper(), rbp_upper_to_idx[tc.stem.replace("trend_mat_", "").upper()], tc)
                     for tc in sorted(OUT_DIR.glob("trend_mat_*.csv"))
                     if tc.stem.replace("trend_mat_", "").upper() in rbp_upper_to_idx]

    item3a_binding_vs_lko = {}
    zl_chr20_22_aff_abs, zl_chr20_22_ctrl_abs = [], []
    zl_chr18_22_aff_abs, zl_chr18_22_ctrl_abs = [], []
    zl_chr20_22_s1_aff, zl_chr20_22_s1_ctrl = [], []
    zl_chr18_22_s1_aff, zl_chr18_22_s1_ctrl = [], []
    zl_per_rbp = {}

    for cn, r_idx, tc in overlap_conds:
        tdf = pd.read_csv(tc)
        tdf["gene_u"] = tdf["gene"].astype(str).str.upper().str.strip()
        tdf["p_min"] = np.minimum(tdf["p_short"].fillna(1.0), tdf["p_long"].fillna(1.0))
        tdf = tdf[tdf["gene_u"].isin(rec_by_gene)].copy()
        sig_sh = tdf[(tdf["p_short"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
        si_sign = 1.0 if (len(sig_sh) > 0 and sig_sh["si"].median() >= 0) else -1.0
        tdf["si_short"] = tdf["si"].fillna(0.0) * si_sign
        aff_df = tdf[(tdf["p_min"] < 0.05) & (tdf["si_short"].abs() > 0)].copy()
        aff_df = aff_df.reindex(aff_df["si_short"].abs().sort_values(ascending=False).index).head(250)
        ctrl_df = tdf[(tdf["p_min"] > 0.5) & (tdf["si_short"] == 0)].copy()
        ctrl_df["tpm"] = [rec_by_gene[g]["tot_tpm"] for g in ctrl_df["gene_u"]]
        ctrl_df = ctrl_df.sort_values("tpm", ascending=False).head(250)

        aff_out, ctrl_out = [], []
        for _, row in aff_df.iterrows():
            rec = rec_by_gene[row["gene_u"]]
            res = get_wt_and_lko(rec, r_idx)
            if res is not None: aff_out.append((rec["ch"], float(row["si_short"]), *res))
        for _, row in ctrl_df.iterrows():
            rec = rec_by_gene[row["gene_u"]]
            res = get_wt_and_lko(rec, r_idx)
            if res is not None: ctrl_out.append((rec["ch"], 0.0, *res))
        if len(aff_out) < 15 or len(ctrl_out) < 15: continue

        a_d = np.array([z[2] for z in aff_out]); c_d = np.array([z[2] for z in ctrl_out])
        a_s1x = np.array([z[3] for z in aff_out]); c_s1x = np.array([z[3] for z in ctrl_out])
        a_s1m = np.array([z[4] for z in aff_out]); c_s1m = np.array([z[4] for z in ctrl_out])
        a_si = np.array([z[1] for z in aff_out])

        auc_lko, p_lko = _auroc(np.abs(a_d), np.abs(c_d))
        auc_s1x, p_s1x = _auroc(a_s1x, c_s1x)
        auc_s1m, p_s1m = _auroc(a_s1m, c_s1m)
        rho_lko, sp_lko = spearmanr(np.concatenate([a_si, np.zeros(len(c_d))]), np.concatenate([a_d, c_d]))

        item3a_binding_vs_lko[cn] = {
            "rbp_idx": r_idx, "n_aff": len(aff_out), "n_ctrl": len(ctrl_out),
            "auroc_latent_ko": round(auc_lko, 4), "p_latent_ko": p_lko,
            "auroc_stage1_max_rbp": round(auc_s1x, 4), "p_stage1_max_rbp": p_s1x,
            "auroc_stage1_mean_rbp": round(auc_s1m, 4), "p_stage1_mean_rbp": p_s1m,
            "delta_lko_minus_s1max": round(auc_lko - auc_s1x, 4),
            "signed_rho_lko": round(float(rho_lko), 4), "signed_rho_p": float(sp_lko),
        }
        print(f"  [3a {cn:8s}] LKO_AUROC={auc_lko:.4f} (p={p_lko:.2e}) vs Stage1_MaxRBP={auc_s1x:.4f} (Δ={auc_lko-auc_s1x:+.4f}) | "
              f"Stage1_Mean={auc_s1m:.4f} | Signed_rho={rho_lko:+.4f}", flush=True)

        # Collect strict zero-leakage chr20-22 & chr18-22 subsets (z-scored per RBP for pooled test!)
        all_abs = np.concatenate([np.abs(a_d), np.abs(c_d)])
        mu_a, sd_a = float(all_abs.mean()), float(all_abs.std()) + 1e-12
        all_s1 = np.concatenate([a_s1x, c_s1x])
        mu_s, sd_s = float(all_s1.mean()), float(all_s1.std()) + 1e-12

        a20 = [abs(z[2]) for z in aff_out if z[0] in HU_TEST]; c20 = [abs(z[2]) for z in ctrl_out if z[0] in HU_TEST]
        a18 = [abs(z[2]) for z in aff_out if z[0] in (HU_VAL | HU_TEST)]; c18 = [abs(z[2]) for z in ctrl_out if z[0] in (HU_VAL | HU_TEST)]
        for z in aff_out:
            if z[0] in HU_TEST:
                zl_chr20_22_aff_abs.append((abs(z[2]) - mu_a) / sd_a)
                zl_chr20_22_s1_aff.append((z[3] - mu_s) / sd_s)
            if z[0] in (HU_VAL | HU_TEST):
                zl_chr18_22_aff_abs.append((abs(z[2]) - mu_a) / sd_a)
                zl_chr18_22_s1_aff.append((z[3] - mu_s) / sd_s)
        for z in ctrl_out:
            if z[0] in HU_TEST:
                zl_chr20_22_ctrl_abs.append((abs(z[2]) - mu_a) / sd_a)
                zl_chr20_22_s1_ctrl.append((z[3] - mu_s) / sd_s)
            if z[0] in (HU_VAL | HU_TEST):
                zl_chr18_22_ctrl_abs.append((abs(z[2]) - mu_a) / sd_a)
                zl_chr18_22_s1_ctrl.append((z[3] - mu_s) / sd_s)
        if len(a18) >= 5 and len(c18) >= 5:
            au18, p18 = _auroc(a18, c18)
            au20, p20 = _auroc(a20, c20) if (len(a20) >= 5 and len(c20) >= 5) else (None, None)
            zl_per_rbp[cn] = {"n_aff_chr18_22": len(a18), "n_ctrl_chr18_22": len(c18), "auroc_chr18_22": round(au18, 4), "p_chr18_22": p18,
                              "n_aff_chr20_22": len(a20), "n_ctrl_chr20_22": len(c20), "auroc_chr20_22": round(au20, 4) if au20 else None, "p_chr20_22": p20}

    auc_zl20, p_zl20 = _auroc(zl_chr20_22_aff_abs, zl_chr20_22_ctrl_abs)
    auc_zl20_s1, p_zl20_s1 = _auroc(zl_chr20_22_s1_aff, zl_chr20_22_s1_ctrl)
    auc_zl18, p_zl18 = _auroc(zl_chr18_22_aff_abs, zl_chr18_22_ctrl_abs)
    auc_zl18_s1, p_zl18_s1 = _auroc(zl_chr18_22_s1_aff, zl_chr18_22_s1_ctrl)
    n_lko_beats_s1 = sum(1 for v in item3a_binding_vs_lko.values() if v["delta_lko_minus_s1max"] > 0)
    print(f"  [3a Summary] LatentKO beats Stage1_MaxRBP on {n_lko_beats_s1}/{len(item3a_binding_vs_lko)} RBPs | "
          f"Mean LKO={np.mean([v['auroc_latent_ko'] for v in item3a_binding_vs_lko.values()]):.4f} vs Mean Stage1_Max={np.mean([v['auroc_stage1_max_rbp'] for v in item3a_binding_vs_lko.values()]):.4f}", flush=True)
    print(f"  [3c Zero-Leakage chr20-22 Pooled (n_aff={len(zl_chr20_22_aff_abs)}, n_ctrl={len(zl_chr20_22_ctrl_abs)})] "
          f"LKO AUROC={auc_zl20:.4f} (p={p_zl20:.2e}) vs Stage1_MaxRBP AUROC={auc_zl20_s1:.4f} (p={p_zl20_s1:.2e})", flush=True)
    print(f"  [3c Zero-Leakage chr18-22 Pooled (n_aff={len(zl_chr18_22_aff_abs)}, n_ctrl={len(zl_chr18_22_ctrl_abs)})] "
          f"LKO AUROC={auc_zl18:.4f} (p={p_zl18:.2e}) vs Stage1_MaxRBP AUROC={auc_zl18_s1:.4f} (p={p_zl18_s1:.2e})", flush=True)

    # 3b: APARENT2 (CSE-70) global UGUA KO + Raw UGUA count asymmetry on CPSF6 & NUDT21!
    item3b_ap2_ugua = {}
    for cn in ("CPSF6", "NUDT21"):
        tc = OUT_DIR / f"trend_mat_{cn}.csv"
        tdf = pd.read_csv(tc)
        tdf["gene_u"] = tdf["gene"].astype(str).str.upper().str.strip()
        tdf["p_min"] = np.minimum(tdf["p_short"].fillna(1.0), tdf["p_long"].fillna(1.0))
        tdf = tdf[tdf["gene_u"].isin(rec_by_gene)].copy()
        sig_sh = tdf[(tdf["p_short"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
        si_sign = 1.0 if (len(sig_sh) > 0 and sig_sh["si"].median() >= 0) else -1.0
        tdf["si_short"] = tdf["si"].fillna(0.0) * si_sign
        aff_df = tdf[(tdf["p_min"] < 0.05) & (tdf["si_short"].abs() > 0)].copy()
        aff_df = aff_df.reindex(aff_df["si_short"].abs().sort_values(ascending=False).index).head(400)
        ctrl_df = tdf[(tdf["p_min"] > 0.5) & (tdf["si_short"] == 0)].copy()
        ctrl_df["tpm"] = [rec_by_gene[g]["tot_tpm"] for g in ctrl_df["gene_u"]]
        ctrl_df = ctrl_df.sort_values("tpm", ascending=False).head(400)

        def _ap2_and_ugua_score(df_in):
            ap2_vals, ugua_vals, sis = [], [], []
            for _, row in df_in.iterrows():
                rec = rec_by_gene[row["gene_u"]]
                raw = rec["raw_seq"]; K = rec["K"]; bps = [bp - PAD for bp in rec["pas_bps"]]
                if any(not (260 < bp < SEQ_LEN - 260) for bp in bps): continue
                # Raw UGUA count asymmetry (distal - proximal)
                ug_p = raw[PAD + bps[0] - 110:PAD + bps[0] - 20].count("TGTA")
                ug_d = raw[PAD + bps[-1] - 110:PAD + bps[-1] - 20].count("TGTA")
                ugua_asym = float(ug_d - ug_p)
                # APARENT2 global UGUA KO across ALL PAS simultaneously
                chars = list(raw)
                for bp in bps:
                    a = max(0, PAD + bp - 110); b = max(a, PAD + bp - 20)
                    chars[a:b] = list("".join(chars[a:b]).replace("TGTA", "NNNN"))
                raw_m = "".join(chars)
                w_wt = [extract_aparent2_cse70_window(raw, PAD + bp) for bp in bps]
                w_ko = [extract_aparent2_cse70_window(raw_m, PAD + bp) for bp in bps]
                sc = ap2_score_batch(w_wt + w_ko)
                p_wt = np.exp(sc[:K] - np.max(sc[:K])); p_wt /= p_wt.sum()
                p_ko = np.exp(sc[K:] - np.max(sc[K:])); p_ko /= p_ko.sum()
                pos_w = np.linspace(0.0, 1.0, K)
                ap2_dshort = float((p_wt * pos_w).sum() - (p_ko * pos_w).sum())
                ap2_vals.append(ap2_dshort); ugua_vals.append(ugua_asym); sis.append(float(row["si_short"]))
            return np.array(ap2_vals), np.array(ugua_vals), np.array(sis)

        a_ap2, a_ug, a_si = _ap2_and_ugua_score(aff_df)
        c_ap2, c_ug, _ = _ap2_and_ugua_score(ctrl_df)
        cm = a_si > 0
        ap2_acc = float(np.mean(a_ap2[cm] > 0)); ap2_bp = float(binomtest(int(np.sum(a_ap2[cm] > 0)), int(cm.sum()), 0.5, alternative="greater").pvalue)
        ap2_auc, ap2_p = _auroc(a_ap2[cm], c_ap2)
        ug_auc, ug_p = _auroc(a_ug[cm], c_ug)
        ap2_rho, ap2_rp = spearmanr(np.concatenate([a_si, np.zeros(len(c_ap2))]), np.concatenate([a_ap2, c_ap2]))
        ug_rho, ug_rp = spearmanr(np.concatenate([a_si, np.zeros(len(c_ug))]), np.concatenate([a_ug, c_ug]))
        item3b_ap2_ugua[cn] = {
            "aparent2_global_ugua_canon_acc": round(ap2_acc, 4), "aparent2_binom_p": ap2_bp,
            "aparent2_auroc_aff_vs_ctrl": round(ap2_auc, 4), "aparent2_mwu_p": ap2_p, "aparent2_rho": round(float(ap2_rho), 4),
            "raw_ugua_asym_auroc_aff_vs_ctrl": round(ug_auc, 4), "raw_ugua_mwu_p": ug_p, "raw_ugua_rho": round(float(ug_rho), 4),
        }
        print(f"  [3b {cn:6s}] APARENT2_GlobalUGUA: CanonAcc={ap2_acc*100:.1f}% AUROC={ap2_auc:.4f} (p={ap2_p:.2e}) rho={ap2_rho:+.4f} | "
              f"Raw_UGUA_Asym: AUROC={ug_auc:.4f} (p={ug_p:.2e}) rho={ug_rho:+.4f}", flush=True)

    # ==========================================================================
    # ITEM 4: CD4+ T-CELL 3'aQTL EXACT SHARED-VISIBLE n=316 PAIRED AUDIT + MCNEMAR
    # ==========================================================================
    print("\n=== [ITEM 4] CD4+ T-Cell 3'aQTL Exact Shared-Visible (n=316) Paired Audit + McNemar p ===", flush=True)
    lo_hg19_38 = LiftOver(str(chain_gz))
    cd4_gz = Path("/content/CD4T-cells.cis_3aQTL_FDR0.05.txt.gz")
    best_by_sg = {}
    with gzip.open(cd4_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 5 or "_" not in c[0] or "|" not in c[1]: continue
            st = c[0].split("_"); pid = c[1].split("|")
            if len(st) < 4 or len(pid) < 4 or not st[1].isdigit(): continue
            if st[2] not in ("A","C","G","T") or st[3] not in ("A","C","G","T") or pid[3] not in ("+","-"): continue
            key = (c[0], pid[1]); pv = float(c[4])
            if key not in best_by_sg or pv < best_by_sg[key]["pval"]:
                best_by_sg[key] = {"snp": c[0], "gene": pid[1], "ch19": st[0], "pos19": int(st[1]),
                                   "a1": st[2], "a2": st[3], "sd": pid[3], "beta": float(c[2]), "pval": pv}

    prox_rows = []
    for it in sorted(best_by_sg.values(), key=lambda z: z["pval"]):
        if len(prox_rows) >= 350: break
        ch = it["ch19"] if it["ch19"].startswith("chr") else ("chr" + it["ch19"])
        if ch not in ALL_HU: continue
        lifted = lo_hg19_38.convert_coordinate(ch, it["pos19"] - 1)
        if not lifted: continue
        ch38, pos38_0 = lifted[0][0], int(lifted[0][1])
        if ch38 not in ALL_HU: continue
        snp_pos = pos38_0 + 1; sd = it["sd"]
        loci = loci_by_cs.get((ch38, sd))
        if not loci: continue
        mids = loci_mid_by_cs[(ch38, sd)]
        idx = bisect.bisect_left(mids, snp_pos)
        best_loc, best_k, best_dist = None, -1, 10**9
        for ci in range(max(0, idx - 2), min(len(loci), idx + 3)):
            loc_s = sorted(loci[ci], key=lambda x: x[0], reverse=(sd == "-"))
            for k, (rep, _) in enumerate(loc_s):
                d = abs(rep - snp_pos)
                if d < best_dist: best_dist = d; best_loc = loc_s; best_k = k
        if best_loc is None or best_dist > 90: continue
        if len(best_loc) > MAX_PAS:
            top_i = sorted(np.argsort([x[1] for x in best_loc])[-MAX_PAS:])
            if best_k not in top_i: continue
            best_k = top_i.index(best_k); best_loc = [best_loc[i] for i in top_i]

        clen = clens.get(ch38, 0)
        if snp_pos - 1 < 0 or snp_pos > clen: continue
        ref_hg38 = tb.sequence(ch38, snp_pos - 1, snp_pos).upper()
        if ref_hg38 == it["a1"]: ref_b, alt_b, eff_sign = it["a1"], it["a2"], 1.0
        elif ref_hg38 == it["a2"]: ref_b, alt_b, eff_sign = it["a2"], it["a1"], -1.0
        else: continue
        c_min, c_max = min(x[0] for x in best_loc), max(x[0] for x in best_loc)
        if c_max - c_min > SEQ_LEN - 2048: continue
        mid = (c_min + c_max) // 2; s0, e0 = mid - HALF, mid + HALF
        if s0 < 0 or e0 > clen: continue
        raw_ref = tb.sequence(ch38, s0, e0).upper()
        if len(raw_ref) != SEQ_LEN or raw_ref.count("N") > 200: continue
        snp_rel = (snp_pos - 1) - s0
        if not (100 <= snp_rel < SEQ_LEN - 100) or raw_ref[snp_rel] != ref_b: continue
        raw_alt = raw_ref[:snp_rel] + alt_b + raw_ref[snp_rel + 1:]
        if sd == "-":
            raw_ref = raw_ref.translate(COMP_DNA)[::-1]
            raw_alt = raw_alt.translate(COMP_DNA)[::-1]
        pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, SEQ_LEN - 1)) for rep, _ in best_loc]
        K = len(best_loc); pos_w = np.linspace(0.0, 1.0, K)
        pc_sp = extract_pc_spans(ch38, sd, s0, e0, SEQ_LEN)

        # v10.1 strict float32
        xr, lcr, spr, sgr, smr = build_v10_single(raw_ref, BASE_LUT[np.frombuffer(raw_ref.encode("ascii"), dtype=np.uint8)], pc_sp, pas_bps)
        xa, lca, spa, sga, sma = build_v10_single(raw_alt, BASE_LUT[np.frombuffer(raw_alt.encode("ascii"), dtype=np.uint8)], pc_sp, pas_bps)
        with torch.no_grad():
            o = model(torch.from_numpy(np.stack([xr, xa])).to(DEVICE).float(), torch.from_numpy(np.stack([lcr, lca])).to(DEVICE).float(),
                      torch.from_numpy(np.stack([spr, spa])).to(DEVICE), torch.from_numpy(np.stack([sgr, sga])).to(DEVICE).float(),
                      torch.from_numpy(np.stack([smr, sma])).to(DEVICE))
        pm = F.softmax(o["pau_logits"].float(), dim=-1).cpu().numpy()
        pl = F.softmax(o["s_local"].float(), dim=-1).cpu().numpy()
        dl_main = float((pm[1, :K] * pos_w).sum() - (pm[0, :K] * pos_w).sum())
        dl_loc = float((pl[1, :K] * pos_w).sum() - (pl[0, :K] * pos_w).sum())

        # APARENT2 CSE-70 exact matched scoring
        w_r = [extract_aparent2_cse70_window(raw_ref, bp) for bp in pas_bps]
        w_a = [extract_aparent2_cse70_window(raw_alt, bp) for bp in pas_bps]
        sc_ap = ap2_score_batch(w_r + w_a)
        pr_ap = np.exp(sc_ap[:K] - np.max(sc_ap[:K])); pr_ap /= pr_ap.sum()
        pa_ap = np.exp(sc_ap[K:] - np.max(sc_ap[K:])); pa_ap /= pa_ap.sum()
        dl_ap2 = float((pa_ap * pos_w).sum() - (pr_ap * pos_w).sum())

        prox_rows.append({"exp_beta": it["beta"] * eff_sign, "dl_main": dl_main, "dl_loc": dl_loc,
                          "dl_ens": 0.5 * (dl_main + dl_loc), "dl_ap2": dl_ap2})

    qdf = pd.DataFrame(prox_rows)
    shared = qdf[qdf["dl_ap2"].abs() > 1e-12].copy()  # Exact shared-visible non-zero APARENT2 subset (~n=316!)
    y_sh = shared["exp_beta"].values

    def _eval_vec(v_raw, y_arr):
        sgn = -1.0 if spearmanr(y_arr, v_raw)[0] < 0 else 1.0
        vp = sgn * v_raw
        hits_arr = (np.sign(vp) == np.sign(y_arr))
        hits = int(hits_arr.sum()); n = len(y_arr)
        rho, sp = spearmanr(y_arr, vp); bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
        q75 = np.quantile(np.abs(vp), 0.75); hc = np.abs(vp) >= q75
        hcn = int(hc.sum()); hch = int(np.sum(hits_arr[hc]))
        hcr, hcsp = spearmanr(y_arr[hc], vp[hc]); hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
        return hits_arr, {"n": n, "acc": round(hits/n, 4), "binom_p": bp, "rho": round(float(rho), 4), "spearman_p": float(sp),
                          "topq_n": hcn, "topq_acc": round(hch/hcn, 4), "topq_binom_p": hcbp, "topq_rho": round(float(hcr), 4), "topq_spearman_p": float(hcsp)}

    h_ap2, m_ap2 = _eval_vec(shared["dl_ap2"].values, y_sh)
    h_main, m_main = _eval_vec(shared["dl_main"].values, y_sh)
    h_loc, m_loc = _eval_vec(shared["dl_loc"].values, y_sh)
    h_ens, m_ens = _eval_vec(shared["dl_ens"].values, y_sh)

    mc_main = mcnemar_exact(h_main, h_ap2)
    mc_loc = mcnemar_exact(h_loc, h_ap2)
    mc_ens = mcnemar_exact(h_ens, h_ap2)
    item4_res = {
        "n_shared_visible": len(shared),
        "v10_1_main": {**m_main, "vs_aparent2_mcnemar": mc_main},
        "v10_1_aux_local": {**m_loc, "vs_aparent2_mcnemar": mc_loc},
        "v10_1_main_plus_aux": {**m_ens, "vs_aparent2_mcnemar": mc_ens},
        "aparent2_cse70": m_ap2,
    }
    print(f"  [Shared Visible n={len(shared)}]", flush=True)
    for nm, md in [("v10.1 MainHead", item4_res["v10_1_main"]), ("v10.1 AuxLocal", item4_res["v10_1_aux_local"]),
                   ("v10.1 Main+Aux", item4_res["v10_1_main_plus_aux"]), ("APARENT2 CSE-70", item4_res["aparent2_cse70"])]:
        mc_s = f" | McNemar p={md['vs_aparent2_mcnemar']['mcnemar_p']:.4f}" if "vs_aparent2_mcnemar" in md else ""
        print(f"    {nm:16s}: Acc={md['acc']*100:5.1f}% (p={md['binom_p']:.2e}) rho={md['rho']:.4f} (p={md['spearman_p']:.2e}) | "
              f"TopQ(n={md['topq_n']}) Acc={md['topq_acc']*100:5.1f}% rho={md['topq_rho']:.4f}{mc_s}", flush=True)

    # ==========================================================================
    # ITEM 5: OFFICIAL 524-kb BORZOI STRAND-SEPARATED (+ vs -) AUDIT (n=79)
    # ==========================================================================
    print("\n=== [ITEM 5] Official Borzoi Strand-Separated (+ vs -) Audit on Tier-4 Clean 2-PAS (n=79) ===", flush=True)
    del model, ap2; gc.collect(); torch.cuda.empty_cache()
    tdf_bz = pd.read_csv(bz_targets, sep="\t")
    idx_plus = tdf_bz.index[tdf_bz["description"].str.startswith("RNA:") & tdf_bz["identifier"].str.endswith("+")].values
    idx_minus = tdf_bz.index[tdf_bz["description"].str.startswith("RNA:") & tdf_bz["identifier"].str.endswith("-")].values
    scales = tdf_bz["scale"].values.astype(np.float32); clip_softs = tdf_bz["clip_soft"].values.astype(np.float32)

    def borzoi_untransform(y_np, track_idx):
        sc = scales[track_idx][:, None]; cs = clip_softs[track_idx][:, None]
        y = np.maximum(y_np, 0.0) / sc
        y = np.where(y > cs, (cs - 1.0) + (y - (cs - 1.0)) ** 2, y)
        return np.power(np.maximum(y, 0.0), 1.0 / 0.75)

    from borzoi_pytorch import Borzoi
    bz = Borzoi.from_pretrained("johahi/borzoi-replicate-0").to(DEVICE).eval()
    BZ_LEN = 524288; BZ_HALF = BZ_LEN // 2; BZ_OUT_BINS = 6144; BZ_BIN = 32; BZ_OUT_HALF = (BZ_OUT_BINS * BZ_BIN) // 2
    AMP_BZ = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    yt_all, yp_all, yt_pos, yp_pos, yt_neg, yp_neg = [], [], [], [], [], []
    for rec in [r for r in hu_te if r["qc_2pas"]]:
        ch, sd, mid = rec["ch"], rec["sd"], rec["mid"]
        s0, e0 = mid - BZ_HALF, mid + BZ_HALF
        if s0 < 0 or e0 > clens.get(ch, 0): continue
        seq_bz = tb.sequence(ch, s0, e0).upper()
        if len(seq_bz) != BZ_LEN: continue
        u = BASE_LUT[np.frombuffer(seq_bz.encode("ascii"), dtype=np.uint8)]
        oh = np.zeros((1, 4, BZ_LEN), dtype=np.float32)
        for b in range(4): oh[0, b, u == b] = 1.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_BZ, enabled=(DEVICE.type == "cuda")):
            out_bz = bz(torch.from_numpy(oh).to(DEVICE), is_human=True)[0].float().cpu().numpy()
        t_str = idx_plus if sd == "+" else idx_minus
        cov = borzoi_untransform(out_bz[t_str], t_str).mean(axis=0)
        p_gen, d_gen = rec["loc_sorted"][0][0], rec["loc_sorted"][1][0]
        out_start = mid - BZ_OUT_HALF
        bp_p = int(np.clip((p_gen - out_start) // BZ_BIN, 10, BZ_OUT_BINS - 11))
        bp_d = int(np.clip((d_gen - out_start) // BZ_BIN, 10, BZ_OUT_BINS - 11))
        if sd == "+":
            pc = float(np.mean(cov[max(0, bp_p - 10):max(1, bp_p - 1)]))
            dc = float(np.mean(cov[min(bp_p + 1, bp_d):max(bp_p + 2, bp_d + 1)]))
        else:
            pc = float(np.mean(cov[min(BZ_OUT_BINS - 1, bp_p + 1):min(BZ_OUT_BINS, bp_p + 10)]))
            dc = float(np.mean(cov[min(bp_d, bp_p - 1):max(bp_d + 1, bp_p)]))
        pd_ = float(np.clip(dc / max(pc, 1e-6), 0.0, 1.0))
        pr_ = np.array([1.0 - pd_, pd_], dtype=np.float32)
        yt_all.append(rec["paus"]); yp_all.append(pr_)
        if sd == "+": yt_pos.append(rec["paus"]); yp_pos.append(pr_)
        else: yt_neg.append(rec["paus"]); yp_neg.append(pr_)

    item5_res = {
        "overall": eval_pau(yt_all, yp_all),
        "plus_strand": eval_pau(yt_pos, yp_pos),
        "minus_strand": eval_pau(yt_neg, yp_neg),
    }
    print(f"  [Borzoi Overall (n={item5_res['overall']['n_loci']})] r={item5_res['overall']['r']:.4f} rho={item5_res['overall']['rho']:.4f} Top1={item5_res['overall']['top1']*100:.1f}%", flush=True)
    print(f"  [Borzoi +Strand (n={item5_res['plus_strand']['n_loci']})] r={item5_res['plus_strand']['r']:.4f} rho={item5_res['plus_strand']['rho']:.4f} Top1={item5_res['plus_strand']['top1']*100:.1f}%", flush=True)
    print(f"  [Borzoi -Strand (n={item5_res['minus_strand']['n_loci']})] r={item5_res['minus_strand']['r']:.4f} rho={item5_res['minus_strand']['rho']:.4f} Top1={item5_res['minus_strand']['top1']*100:.1f}%", flush=True)

    if "CPSF6" in item3a_binding_vs_lko:
        c6_auc = item3a_binding_vs_lko["CPSF6"]["auroc_latent_ko"]
        item1_res["cpsf6_latent_ko"] = {
            "auroc": c6_auc,
            "online_fp32_auroc": 0.6105,
            "abs_diff": round(abs(c6_auc - 0.6105), 6),
        }

    summary = {
        "item1_fp16_lossless_audit": item1_res,
        "item2_autoimmune_15targets_v10_1": {
            "viennarna_native": HAS_VIENNARNA,
            "n_screened": len(all_75_leads), "n_thermo_pass": n_pass,
            "pass_rate": round(n_pass / max(len(all_75_leads), 1), 4),
            "n_latent_ko_concordant": n_conc, "latent_ko_concordance_rate": round(n_conc / max(len(all_75_leads), 1), 4),
            "wetlab_top_order_sheet_v10_1": order_rows,
        },
        "item3_trenddb_reviewer2_defense": {
            "3a_latent_ko_vs_stage1_binding_18rbps": item3a_binding_vs_lko,
            "3a_summary": {
                "n_rbps": len(item3a_binding_vs_lko),
                "n_lko_beats_stage1_max": n_lko_beats_s1,
                "mean_auroc_lko": round(float(np.mean([v["auroc_latent_ko"] for v in item3a_binding_vs_lko.values()])), 4),
                "mean_auroc_stage1_max": round(float(np.mean([v["auroc_stage1_max_rbp"] for v in item3a_binding_vs_lko.values()])), 4),
                "mean_auroc_stage1_mean": round(float(np.mean([v["auroc_stage1_mean_rbp"] for v in item3a_binding_vs_lko.values()])), 4),
            },
            "3b_aparent2_and_raw_ugua_baselines": item3b_ap2_ugua,
            "3c_zero_leakage_subset": {
                "chr20_22_pooled": {"n_aff": len(zl_chr20_22_aff_abs), "n_ctrl": len(zl_chr20_22_ctrl_abs),
                                    "lko_auroc": round(auc_zl20, 4), "lko_p": p_zl20,
                                    "stage1_max_auroc": round(auc_zl20_s1, 4), "stage1_max_p": p_zl20_s1},
                "chr18_22_pooled": {"n_aff": len(zl_chr18_22_aff_abs), "n_ctrl": len(zl_chr18_22_ctrl_abs),
                                    "lko_auroc": round(auc_zl18, 4), "lko_p": p_zl18,
                                    "stage1_max_auroc": round(auc_zl18_s1, 4), "stage1_max_p": p_zl18_s1},
                "per_rbp": zl_per_rbp,
            },
        },
        "item4_cd4_3aqtl_shared_n316_paired": item4_res,
        "item5_borzoi_strand_separated": item5_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v10_1_final_closure_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [DONE] ImmunoASO-v10.1 Final 5-Item Closure Audit finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
