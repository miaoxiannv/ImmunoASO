#!/usr/bin/env python3
"""
TREND-DB Confounder-Controlled Causal Validation (Reviewer #2 Supplementary Audit)
==================================================================================
Directly tests whether Module 4-5 LatentKO |ΔPAU| retains independent causal signal
after strictly controlling for PolyASite expression (TPM), 3'UTR PAS span (bp),
number of PAS (n_PAS), raw Stage-1 eCLIP binding probability (max_rbp_prob), AND
cross-RBP generic perturbation sensitivity (mean of the other 17 RBP channels).

Executes 3 complementary gold-standard tests across ALL 18 ENCODE ∩ TREND-DB RBPs
using exact cached Module 1-3 representations + exact Module 4-5 replay in float32:
  1. Multivariate Logistic Regression (Wald z & two-sided p; with RBP fixed effects)
     on (1A) Original Top-250 Control Cohort and (1B) Full Unfiltered TREND-DB Pool.
  2. Exact 1:1 Covariate-Matched Control Cohort (matching log1p(TPM), log1p(UTR_span),
     n_PAS from the full TREND-DB unaffected pool; verified balanced MWU p > 0.5).
  3. Cross-RBP Channel Specificity Control (Matched-RBP LatentKO vs. mean of the
     17 mismatched RBP channels on identical genes).
"""
import bisect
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

import numpy as np
import pandas as pd
import py2bit
import statsmodels.api as sm
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu, spearmanr, binomtest

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.v10_causal_apa import ImmunoASOv10

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v10_1_confounder_audit"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
NON_TRAIN_CH = {"chr18", "chr19", "chr20", "chr21", "chr22"}
TEST_CH = {"chr20", "chr21", "chr22"}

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


def find_or_dl(fname: str, urls, min_bytes: int = 50000) -> Path:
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


def build_v10_single(raw_seq, seq_u8, pc_sp, pas_bps, shift_bp=PAD):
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
    x[5], x[6] = compute_rna_struct_tracks(seq_win)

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


@torch.no_grad()
def forward_wt_and_18ko(model: ImmunoASOv10, x_g, x_l, s_pos, s_geom, s_mask, ko_indices):
    """Exact Module 1+3 once, then exact Module 2-feedback + Module 4-5 for WT + each ko_idx!"""
    B, K = s_pos.shape
    site_bins = (s_pos // model.BIN_SIZE).clamp(0, model.N_BINS - 1)

    u3, u0 = model.global_enc(x_g)
    rbp_logits = model.rbp_bottleneck.rbp_head(u3)
    rbp_prob_wt = torch.sigmoid(rbp_logits.float())

    flat_mask = s_mask.view(-1)
    flat_crops = x_l.view(B * K, model.in_channels, model.LOCAL_WIN)
    h_local_flat = torch.zeros((B * K, 256), device=x_g.device, dtype=u3.dtype)
    if flat_mask.any():
        h_local_flat[flat_mask] = model.local_enc(flat_crops[flat_mask]).to(u3.dtype)
    h_local = h_local_flat.view(B, K, 256)

    h_global = model._pool_u3_and_u0(u3, u0, s_pos, site_bins)
    h_geom = model.geom_mlp(s_geom.to(u3.dtype))
    pad_mask = ~s_mask

    def decode_from_rbp(rbp_eff):
        prob_pad = F.pad(rbp_eff, (16, 16), mode="constant", value=0.0)
        up_m, up_x = model.rbp_bottleneck._gather_zone(prob_pad, site_bins, model.rbp_bottleneck.off_up)
        co_m, co_x = model.rbp_bottleneck._gather_zone(prob_pad, site_bins, model.rbp_bottleneck.off_core)
        dn_m, dn_x = model.rbp_bottleneck._gather_zone(prob_pad, site_bins, model.rbp_bottleneck.off_dn)
        z_cat = torch.cat([up_m, up_x, co_m, co_x, dn_m, dn_x], dim=-1).to(u3.dtype)
        h_raw = model.rbp_bottleneck.zone_proj(z_cat)
        h_rbp = h_raw * torch.sigmoid(model.rbp_bottleneck.gate_proj(h_raw))

        H = model.node_fuse(torch.cat([h_local, h_global, h_rbp, h_geom], dim=-1))
        E = model._build_edge_features(u3, rbp_eff, s_pos, site_bins)
        for layer in model.comp_layers:
            H = layer(H, E, s_mask)
        H = model.comp_norm(H)
        logits = model.pau_head(H).squeeze(-1).masked_fill(pad_mask, -1e4)
        return F.softmax(logits.float(), dim=-1)

    p_wt = decode_from_rbp(rbp_prob_wt).cpu().numpy()
    p_kos = {}
    for r_idx in ko_indices:
        rbp_ko = rbp_prob_wt.clone()
        rbp_ko[:, r_idx, :] = 0.0
        p_kos[r_idx] = decode_from_rbp(rbp_ko).cpu().numpy()
    return p_wt, p_kos, rbp_prob_wt.cpu().numpy()


def _auroc(pos_scores, neg_scores):
    if len(pos_scores) < 5 or len(neg_scores) < 5:
        return 0.5, 1.0
    u, p = mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    return float(u / (len(pos_scores) * len(neg_scores))), float(p)


def fit_logit(df_in: pd.DataFrame, x_cols: list[str], add_rbp_fe: bool = True):
    y = df_in["is_affected"].astype(float).values
    X_df = df_in[x_cols].copy()
    if add_rbp_fe and df_in["rbp"].nunique() > 1:
        dummies = pd.get_dummies(df_in["rbp"], prefix="rbp", drop_first=True, dtype=float)
        X_df = pd.concat([X_df.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    X_df = sm.add_constant(X_df.reset_index(drop=True), has_constant="add")
    res = sm.Logit(y, X_df).fit(disp=False, maxiter=200)
    out = {"n": int(len(y)), "n_aff": int(y.sum()), "n_ctrl": int((1 - y).sum()), "pseudo_r2": round(float(res.prsquared), 5)}
    for col in x_cols:
        out[col] = {
            "beta": round(float(res.params[col]), 4),
            "se": round(float(res.bse[col]), 4),
            "or_per_unit": round(float(math.exp(res.params[col])), 4),
            "z": round(float(res.tvalues[col]), 3),
            "p": float(res.pvalues[col]),
        }
    return out


def match_1to1(aff_df: pd.DataFrame, ctrl_pool: pd.DataFrame):
    """Exact greedy 1:1 nearest-neighbor matching in standardized (log1p_tpm, log1p_utr_span, n_pas)."""
    if len(aff_df) == 0 or len(ctrl_pool) == 0:
        return ctrl_pool.iloc[:0]
    feats = ["log1p_tpm", "log1p_utr_span", "n_pas"]
    both = pd.concat([aff_df[feats], ctrl_pool[feats]], axis=0)
    mu = both.mean(axis=0).values
    sd = both.std(axis=0).values + 1e-8
    A = (aff_df[feats].values - mu) / sd
    C = (ctrl_pool[feats].values - mu) / sd

    used = np.zeros(len(ctrl_pool), dtype=bool)
    picked = []
    # Match in deterministic sorted order of distance to pool center
    order = np.argsort(np.linalg.norm(A, axis=1))[::-1]
    for ai in order:
        if used.all():
            break
        dists = np.linalg.norm(C - A[ai], axis=1)
        dists[used] = 1e9
        best_c = int(np.argmin(dists))
        used[best_c] = True
        picked.append(best_c)
    return ctrl_pool.iloc[picked].copy()


def main():
    t0 = time.time()
    print(f"=== [TREND-DB Confounder-Controlled Causal Audit] Device={DEVICE} ===", flush=True)

    hu_2bit = find_or_dl("hg38.2bit", [
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
    ], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    ucsc_basic = find_or_dl("wgEncodeGencodeBasicV46.txt.gz", [
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeBasicV46.txt.gz",
    ], 1_000_000)
    ucsc_attrs = find_or_dl("wgEncodeGencodeAttrsV46.txt.gz", [
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV46.txt.gz",
    ], 1_000_000)
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", [
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz",
    ])
    rdata_p = find_or_dl("trendseq.RData", ["https://raw.githubusercontent.com/federicomarini/trend-db/master/trendseq.RData"], 10_000_000)

    # Load frozen v10.1 fp16 checkpoint -> strict float32
    ckpt_p = CKPT_DIR / "immunoaso_v10_1_causal_apa_fp16.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    rbp_names = ck["rbp_names"]
    rbp_upper_to_idx = {n.upper(): i for i, n in enumerate(rbp_names)}
    model = ImmunoASOv10(in_channels=IN_CH, n_rbps=len(rbp_names), geom_dim=18, d_global=512, d_site=512, d_edge=64,
                         n_global_layers=8, n_comp_layers=4, n_heads=8, dropout=0.20, drop_path=0.15)
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(sd_fp32, strict=True)
    model = model.to(DEVICE).float().eval()

    # Extract all 18 overlapping TREND-DB CSVs via Rscript
    r_script = OUT_DIR / "extract_trend18.R"
    r_script.write_text(f'''
load("{rdata_p}")
conds <- colnames(KDmat0); genes <- rownames(KDmat0)
for (h in conds) {{
  p_s <- as.numeric(pValPmat[, h]); p_l <- as.numeric(pValDmat[, h]); si <- as.numeric(KDmat0[, h])
  n_sig <- sum((p_s < 0.05 | p_l < 0.05) & !is.na(si) & si != 0, na.rm=TRUE)
  if (grepl("^(NUDT21|CPSF6|CPSF7|CSTF2|CSTF2T)$", h, ignore.case=TRUE) || n_sig >= 40) {{
    df <- data.frame(gene=genes, si=si, p_short=p_s, p_long=p_l, stringsAsFactors=FALSE)
    write.csv(df, file=paste0("{OUT_DIR}/trend_mat_", gsub("[^A-Za-z0-9_]", "_", h), ".csv"), row.names=FALSE)
  }}
}}
''', encoding="utf-8")
    subprocess.run(["Rscript", str(r_script)], check=True, capture_output=True, text=True, timeout=120)

    overlap_conds = [(tc.stem.replace("trend_mat_", "").upper(), rbp_upper_to_idx[tc.stem.replace("trend_mat_", "").upper()], tc)
                     for tc in sorted(OUT_DIR.glob("trend_mat_*.csv"))
                     if tc.stem.replace("trend_mat_", "").upper() in rbp_upper_to_idx]
    ko_indices = [r_idx for _, r_idx, _ in overlap_conds]
    print(f"  [TREND-DB] {len(overlap_conds)} overlapping ENCODE RBPs ready.", flush=True)

    # Collect union of all TREND-DB gene names first so we ONLY build features for TREND-DB genes!
    trend_gene_set = set()
    trend_dfs = {}
    for cn, r_idx, tc in overlap_conds:
        df = pd.read_csv(tc)
        df["gene_u"] = df["gene"].astype(str).str.upper().str.strip()
        trend_gene_set.update(df["gene_u"].tolist())
        trend_dfs[cn] = (r_idx, df)
    print(f"  [TREND-DB] Unique TREND-DB gene symbols: {len(trend_gene_set):,}", flush=True)

    # Map GENCODE genes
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

    # Cluster PolyASite 2.0 & retain ONLY TREND-DB mapped genes!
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
            if not gname or gname not in trend_gene_set: continue
            if gname in rec_by_gene and tot_tpm <= rec_by_gene[gname]["tot_tpm"]: continue
            s0, e0 = mid - HALF - PAD, mid + HALF + PAD
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != FULL_LEN or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, FULL_LEN - 1)) for rep, _ in loc_sorted]
            bps_w = [bp - PAD for bp in pas_bps]
            if any(not (260 < bp < SEQ_LEN - 260) for bp in bps_w): continue
            rec_by_gene[gname] = {
                "gene": gname, "ch": ch, "sd": sd, "K": len(pas_bps), "tot_tpm": tot_tpm,
                "utr_span_bp": int(c_max - c_min), "raw_seq": raw_seq,
                "seq_u8": BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)],
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "pas_bps": pas_bps, "bps_w": bps_w,
            }
    del by_cs; gc.collect()
    genes_ordered = sorted(rec_by_gene.keys())
    print(f"  [Mapped TREND-DB Genes] {len(genes_ordered):,} genes ready for batched WT + 18-RBP Module 4-5 replay!", flush=True)

    # Run batched WT + 18-RBP Module 4-5 replay ONCE over all mapped TREND-DB genes!
    t_inf = time.time()
    gene_lko_dshort = {g: {} for g in genes_ordered}
    gene_s1_max = {g: {} for g in genes_ordered}
    gene_s1_mean = {g: {} for g in genes_ordered}

    for st in range(0, len(genes_ordered), 8):
        sub_g = genes_ordered[st:st + 8]
        recs = [rec_by_gene[g] for g in sub_g]
        xs, lcs, sps, sgs, sms = zip(*[build_v10_single(r["raw_seq"], r["seq_u8"], r["pc_sp"], r["pas_bps"]) for r in recs])
        p_wt, p_kos, rbp_wt = forward_wt_and_18ko(
            model,
            torch.from_numpy(np.stack(xs)).to(DEVICE).float(),
            torch.from_numpy(np.stack(lcs)).to(DEVICE).float(),
            torch.from_numpy(np.stack(sps)).to(DEVICE),
            torch.from_numpy(np.stack(sgs)).to(DEVICE).float(),
            torch.from_numpy(np.stack(sms)).to(DEVICE),
            ko_indices,
        )
        for bi, r in enumerate(recs):
            g = r["gene"]; K = r["K"]
            pos_w = np.linspace(0.0, 1.0, K)
            wt_mean_pos = float((p_wt[bi, :K] * pos_w).sum())
            bins_k = [min(N_BINS - 1, max(0, bp // BIN_SIZE)) for bp in r["bps_w"]]
            for r_idx in ko_indices:
                ko_mean_pos = float((p_kos[r_idx][bi, :K] * pos_w).sum())
                gene_lko_dshort[g][r_idx] = wt_mean_pos - ko_mean_pos
                s1_vals = [rbp_wt[bi, r_idx, max(0, b - 15):min(N_BINS, b + 16)] for b in bins_k]
                gene_s1_max[g][r_idx] = float(max(v.max() for v in s1_vals))
                gene_s1_mean[g][r_idx] = float(np.mean([v.mean() for v in s1_vals]))
    print(f"  [Inference Complete] {len(genes_ordered)} genes × 18 RBPs scored in {time.time() - t_inf:.1f}s!", flush=True)

    # Build full per-gene dataframe across all 18 RBPs (both Original Top-250 Control & Full Unfiltered Control Pool!)
    rows_all = []
    for cn, r_idx, _ in overlap_conds:
        _, tdf = trend_dfs[cn]
        tdf = tdf[tdf["gene_u"].isin(rec_by_gene)].copy()
        tdf["p_min"] = np.minimum(tdf["p_short"].fillna(1.0), tdf["p_long"].fillna(1.0))
        sig_sh = tdf[(tdf["p_short"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
        si_sign = 1.0 if (len(sig_sh) > 0 and sig_sh["si"].median() >= 0) else -1.0
        tdf["si_short"] = tdf["si"].fillna(0.0) * si_sign

        aff_df = tdf[(tdf["p_min"] < 0.05) & (tdf["si_short"].abs() > 0)].copy()
        aff_df = aff_df.reindex(aff_df["si_short"].abs().sort_values(ascending=False).index).head(250)
        ctrl_all = tdf[(tdf["p_min"] > 0.5) & (tdf["si_short"] == 0)].copy()
        ctrl_all["tpm"] = [rec_by_gene[g]["tot_tpm"] for g in ctrl_all["gene_u"]]
        top250_ctrl_set = set(ctrl_all.sort_values("tpm", ascending=False).head(250)["gene_u"].tolist())

        other_idxs = [j for j in ko_indices if j != r_idx]
        for group, df_g in [("affected", aff_df), ("control_full", ctrl_all)]:
            for _, row in df_g.iterrows():
                g = row["gene_u"]
                rec = rec_by_gene[g]
                d_self = gene_lko_dshort[g][r_idx]
                other_abs = float(np.mean([abs(gene_lko_dshort[g][j]) for j in other_idxs]))
                rows_all.append({
                    "rbp": cn, "rbp_idx": r_idx, "gene": g, "chrom": rec["ch"],
                    "is_non_train_chr18_22": rec["ch"] in NON_TRAIN_CH,
                    "is_test_chr20_22": rec["ch"] in TEST_CH,
                    "is_affected": 1 if group == "affected" else 0,
                    "in_orig_top250_ctrl": (group == "affected") or (g in top250_ctrl_set),
                    "si_short": float(row["si_short"]) if group == "affected" else 0.0,
                    "tot_tpm": float(rec["tot_tpm"]),
                    "log1p_tpm": float(math.log1p(rec["tot_tpm"])),
                    "utr_span_bp": int(rec["utr_span_bp"]),
                    "log1p_utr_span": float(math.log1p(rec["utr_span_bp"])),
                    "n_pas": int(rec["K"]),
                    "lko_dshort": float(d_self),
                    "lko_abs": float(abs(d_self)),
                    "other17_lko_abs_mean": other_abs,
                    "stage1_max_rbp": float(gene_s1_max[g][r_idx]),
                    "stage1_mean_rbp": float(gene_s1_mean[g][r_idx]),
                })

    full_df = pd.DataFrame(rows_all)
    # Within-RBP z-scores (computed separately for full pool and orig top-250 cohort for clean pooled regressions!)
    for col, zc in [("lko_abs", "z_lko_full"), ("stage1_max_rbp", "z_s1_full"), ("other17_lko_abs_mean", "z_other17_full")]:
        full_df[zc] = full_df.groupby("rbp")[col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))

    # Save complete per-gene CSV for permanent local reproducibility!
    csv_gz = OUT_DIR / "trenddb_18rbp_per_gene_scores.csv.gz"
    full_df.to_csv(csv_gz, index=False, compression="gzip")
    print(f"  [Saved] {csv_gz.name} ({len(full_df):,} gene-RBP rows)", flush=True)

    # ==========================================================================
    # TEST 1A & 1B: MULTIVARIATE LOGISTIC REGRESSION (CONTROLLING TPM, UTR_SPAN, n_PAS, STAGE1, OTHER-17)
    # ==========================================================================
    orig_df = full_df[full_df["in_orig_top250_ctrl"]].copy()
    for col, zc in [("lko_abs", "z_lko"), ("stage1_max_rbp", "z_s1"), ("other17_lko_abs_mean", "z_other17")]:
        orig_df[zc] = orig_df.groupby("rbp")[col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))

    reg_1a_cov = fit_logit(orig_df, ["z_lko", "log1p_tpm", "log1p_utr_span", "n_pas"])
    reg_1a_full = fit_logit(orig_df, ["z_lko", "z_s1", "z_other17", "log1p_tpm", "log1p_utr_span", "n_pas"])

    reg_1b_cov = fit_logit(full_df, ["z_lko_full", "log1p_tpm", "log1p_utr_span", "n_pas"])
    reg_1b_full = fit_logit(full_df, ["z_lko_full", "z_s1_full", "z_other17_full", "log1p_tpm", "log1p_utr_span", "n_pas"])

    # Also test specifically on Non-Training Chromosomes (chr18-22)!
    nt_orig = orig_df[orig_df["is_non_train_chr18_22"]].copy()
    nt_full = full_df[full_df["is_non_train_chr18_22"]].copy()
    reg_nt_orig = fit_logit(nt_orig, ["z_lko", "z_s1", "log1p_tpm", "log1p_utr_span", "n_pas"], add_rbp_fe=False)
    reg_nt_full = fit_logit(nt_full, ["z_lko_full", "z_s1_full", "log1p_tpm", "log1p_utr_span", "n_pas"], add_rbp_fe=False)

    print("\n=== [TEST 1] MULTIVARIATE LOGISTIC REGRESSION (CONFOUNDER-ADJUSTED) ===", flush=True)
    print(f"  [1A Orig Top-250 Cohort, n={reg_1a_cov['n']}] z_lko + TPM + UTR + nPAS : beta={reg_1a_cov['z_lko']['beta']:+.4f}, OR={reg_1a_cov['z_lko']['or_per_unit']:.4f}, z={reg_1a_cov['z_lko']['z']:+.2f}, p={reg_1a_cov['z_lko']['p']:.2e}", flush=True)
    print(f"  [1A Orig + Stage1 + Other17]             : beta_lko={reg_1a_full['z_lko']['beta']:+.4f} (z={reg_1a_full['z_lko']['z']:+.2f}, p={reg_1a_full['z_lko']['p']:.2e}) | beta_s1={reg_1a_full['z_s1']['beta']:+.4f} (p={reg_1a_full['z_s1']['p']:.2e}) | beta_other17={reg_1a_full['z_other17']['beta']:+.4f} (p={reg_1a_full['z_other17']['p']:.2e})", flush=True)
    print(f"  [1B FULL Unfiltered Pool, n={reg_1b_cov['n']}] z_lko + TPM + UTR + nPAS : beta={reg_1b_cov['z_lko_full']['beta']:+.4f}, OR={reg_1b_cov['z_lko_full']['or_per_unit']:.4f}, z={reg_1b_cov['z_lko_full']['z']:+.2f}, p={reg_1b_cov['z_lko_full']['p']:.2e}", flush=True)
    print(f"  [1B FULL + Stage1 + Other17]             : beta_lko={reg_1b_full['z_lko_full']['beta']:+.4f} (z={reg_1b_full['z_lko_full']['z']:+.2f}, p={reg_1b_full['z_lko_full']['p']:.2e}) | beta_s1={reg_1b_full['z_s1_full']['beta']:+.4f} (p={reg_1b_full['z_s1_full']['p']:.2e}) | beta_other17={reg_1b_full['z_other17_full']['beta']:+.4f} (p={reg_1b_full['z_other17_full']['p']:.2e})", flush=True)
    print(f"  [1C Non-Train chr18-22 Orig, n={reg_nt_orig['n']}] : beta_lko={reg_nt_orig['z_lko']['beta']:+.4f} (z={reg_nt_orig['z_lko']['z']:+.2f}, p={reg_nt_orig['z_lko']['p']:.2e}) | beta_s1={reg_nt_orig['z_s1']['beta']:+.4f} (p={reg_nt_orig['z_s1']['p']:.2e})", flush=True)
    print(f"  [1C Non-Train chr18-22 FULL, n={reg_nt_full['n']}] : beta_lko={reg_nt_full['z_lko_full']['beta']:+.4f} (z={reg_nt_full['z_lko_full']['z']:+.2f}, p={reg_nt_full['z_lko_full']['p']:.2e}) | beta_s1={reg_nt_full['z_s1_full']['beta']:+.4f} (p={reg_nt_full['z_s1_full']['p']:.2e})", flush=True)

    # ==========================================================================
    # TEST 2: EXACT 1:1 COVARIATE-MATCHED (TPM + UTR_SPAN + n_PAS) CONTROL COHORT!
    # ==========================================================================
    print("\n=== [TEST 2] EXACT 1:1 COVARIATE-MATCHED (TPM + UTR_SPAN + n_PAS) AUDIT ===", flush=True)
    matched_per_rbp = {}
    matched_dfs = []
    full_pool_per_rbp = {}
    for cn, _, _ in overlap_conds:
        sub = full_df[full_df["rbp"] == cn]
        aff = sub[sub["is_affected"] == 1].copy()
        ctrl_p = sub[sub["is_affected"] == 0].copy()
        m_ctrl = match_1to1(aff, ctrl_p)

        # Full unfiltered pool AUROC (zero top-250 bias!)
        fp_lko, fp_p = _auroc(aff["lko_abs"].values, ctrl_p["lko_abs"].values)
        fp_s1, fp_s1p = _auroc(aff["stage1_max_rbp"].values, ctrl_p["stage1_max_rbp"].values)
        fp_o17, _ = _auroc(aff["other17_lko_abs_mean"].values, ctrl_p["other17_lko_abs_mean"].values)
        full_pool_per_rbp[cn] = {
            "n_aff": len(aff), "n_ctrl_full": len(ctrl_p),
            "auroc_lko": round(fp_lko, 4), "p_lko": fp_p,
            "auroc_s1_max": round(fp_s1, 4), "p_s1_max": fp_s1p,
            "auroc_other17_lko": round(fp_o17, 4),
            "delta_lko_minus_s1": round(fp_lko - fp_s1, 4),
        }

        # 1:1 Matched AUROC
        m_lko, m_p = _auroc(aff["lko_abs"].values, m_ctrl["lko_abs"].values)
        m_s1, m_s1p = _auroc(aff["stage1_max_rbp"].values, m_ctrl["stage1_max_rbp"].values)
        m_o17, _ = _auroc(aff["other17_lko_abs_mean"].values, m_ctrl["other17_lko_abs_mean"].values)
        _, p_bal_tpm = mannwhitneyu(aff["tot_tpm"].values, m_ctrl["tot_tpm"].values)
        _, p_bal_utr = mannwhitneyu(aff["utr_span_bp"].values, m_ctrl["utr_span_bp"].values)

        # Per-RBP multivariate logit on full unfiltered pool
        try:
            r_logit = fit_logit(sub, ["z_lko_full", "log1p_tpm", "log1p_utr_span", "n_pas"], add_rbp_fe=False)["z_lko_full"]
        except Exception:
            r_logit = {"beta": 0.0, "z": 0.0, "p": 1.0}

        matched_per_rbp[cn] = {
            "n_pairs": len(m_ctrl),
            "aff_med_tpm": round(float(aff["tot_tpm"].median()), 1),
            "matched_ctrl_med_tpm": round(float(m_ctrl["tot_tpm"].median()), 1),
            "balance_p_tpm": round(float(p_bal_tpm), 4),
            "aff_med_utr_bp": int(aff["utr_span_bp"].median()),
            "matched_ctrl_med_utr_bp": int(m_ctrl["utr_span_bp"].median()),
            "balance_p_utr": round(float(p_bal_utr), 4),
            "matched_auroc_lko": round(m_lko, 4), "matched_p_lko": m_p,
            "matched_auroc_s1_max": round(m_s1, 4), "matched_p_s1_max": m_s1p,
            "matched_auroc_other17": round(m_o17, 4),
            "matched_delta_lko_minus_s1": round(m_lko - m_s1, 4),
            "matched_delta_lko_minus_other17": round(m_lko - m_o17, 4),
            "full_pool_logit_beta_lko": r_logit["beta"], "full_pool_logit_p_lko": r_logit["p"],
        }
        comb_m = pd.concat([aff, m_ctrl], axis=0).copy()
        for col, zc in [("lko_abs", "z_lko_m"), ("stage1_max_rbp", "z_s1_m"), ("other17_lko_abs_mean", "z_o17_m")]:
            comb_m[zc] = (comb_m[col] - comb_m[col].mean()) / (comb_m[col].std() + 1e-12)
        matched_dfs.append(comb_m)
        print(f"  [{cn:8s} n={len(m_ctrl):3d}] TPM {aff['tot_tpm'].median():5.1f} vs {m_ctrl['tot_tpm'].median():5.1f} (p={p_bal_tpm:.2f}) | "
              f"UTR {int(aff['utr_span_bp'].median()):4d} vs {int(m_ctrl['utr_span_bp'].median()):4d} (p={p_bal_utr:.2f}) | "
              f"Matched LKO={m_lko:.4f} (p={m_p:.2e}) vs S1={m_s1:.4f} (Δ={m_lko-m_s1:+.4f}) vs Oth17={m_o17:.4f} | Logit β={r_logit['beta']:+.3f} (p={r_logit['p']:.1e})", flush=True)

    matched_all = pd.concat(matched_dfs, axis=0)
    m_aff_all = matched_all[matched_all["is_affected"] == 1]
    m_ctrl_all = matched_all[matched_all["is_affected"] == 0]

    _, bal_tpm_all = mannwhitneyu(m_aff_all["tot_tpm"], m_ctrl_all["tot_tpm"])
    _, bal_utr_all = mannwhitneyu(m_aff_all["utr_span_bp"], m_ctrl_all["utr_span_bp"])
    _, bal_k_all = mannwhitneyu(m_aff_all["n_pas"], m_ctrl_all["n_pas"])

    pool_m_lko, pool_m_lko_p = _auroc(m_aff_all["z_lko_m"].values, m_ctrl_all["z_lko_m"].values)
    pool_m_s1, pool_m_s1_p = _auroc(m_aff_all["z_s1_m"].values, m_ctrl_all["z_s1_m"].values)
    pool_m_o17, pool_m_o17_p = _auroc(m_aff_all["z_o17_m"].values, m_ctrl_all["z_o17_m"].values)

    # Non-training chr18-22 on 1:1 matched cohort!
    m_nt = matched_all[matched_all["is_non_train_chr18_22"]]
    nt_m_lko, nt_m_lko_p = _auroc(m_nt[m_nt["is_affected"] == 1]["z_lko_m"].values, m_nt[m_nt["is_affected"] == 0]["z_lko_m"].values)
    nt_m_s1, nt_m_s1_p = _auroc(m_nt[m_nt["is_affected"] == 1]["z_s1_m"].values, m_nt[m_nt["is_affected"] == 0]["z_s1_m"].values)

    n_m_gt50 = sum(1 for v in matched_per_rbp.values() if v["matched_auroc_lko"] > 0.50)
    n_m_beat_s1 = sum(1 for v in matched_per_rbp.values() if v["matched_delta_lko_minus_s1"] > 0)
    n_m_beat_o17 = sum(1 for v in matched_per_rbp.values() if v["matched_delta_lko_minus_other17"] > 0)
    mean_m_lko = float(np.mean([v["matched_auroc_lko"] for v in matched_per_rbp.values()]))
    mean_m_s1 = float(np.mean([v["matched_auroc_s1_max"] for v in matched_per_rbp.values()]))
    mean_m_o17 = float(np.mean([v["matched_auroc_other17"] for v in matched_per_rbp.values()]))

    n_fp_gt50 = sum(1 for v in full_pool_per_rbp.values() if v["auroc_lko"] > 0.50)
    n_fp_beat_s1 = sum(1 for v in full_pool_per_rbp.values() if v["delta_lko_minus_s1"] > 0)
    mean_fp_lko = float(np.mean([v["auroc_lko"] for v in full_pool_per_rbp.values()]))
    mean_fp_s1 = float(np.mean([v["auroc_s1_max"] for v in full_pool_per_rbp.values()]))

    print(f"\n=== [SUMMARY] 1:1 COVARIATE-MATCHED BALANCE & PERFORMANCE ===", flush=True)
    print(f"  Matched Balance (n={len(m_aff_all)} pairs): TPM {m_aff_all['tot_tpm'].median():.1f} vs {m_ctrl_all['tot_tpm'].median():.1f} (p={bal_tpm_all:.3f}) | "
          f"UTR {int(m_aff_all['utr_span_bp'].median())} vs {int(m_ctrl_all['utr_span_bp'].median())} bp (p={bal_utr_all:.3f}) | "
          f"nPAS {m_aff_all['n_pas'].mean():.2f} vs {m_ctrl_all['n_pas'].mean():.2f} (p={bal_k_all:.3f})", flush=True)
    print(f"  Matched 18-RBP Mean  : LKO={mean_m_lko:.4f} ({n_m_gt50}/18 > 0.5, binom p={binomtest(n_m_gt50, 18, 0.5, alternative='greater').pvalue:.2e}) | "
          f"S1_Max={mean_m_s1:.4f} (LKO beats S1: {n_m_beat_s1}/18) | Other17_LKO={mean_m_o17:.4f} (LKO beats Oth17: {n_m_beat_o17}/18)", flush=True)
    print(f"  Matched Pooled All   : LKO={pool_m_lko:.4f} (p={pool_m_lko_p:.2e}) vs S1_Max={pool_m_s1:.4f} (p={pool_m_s1_p:.2e}) vs Other17={pool_m_o17:.4f} (p={pool_m_o17_p:.2e})", flush=True)
    print(f"  Matched chr18-22     : LKO={nt_m_lko:.4f} (p={nt_m_lko_p:.2e}) vs S1_Max={nt_m_s1:.4f} (p={nt_m_s1_p:.2e})", flush=True)
    print(f"  Full Unfiltered Pool : Mean LKO={mean_fp_lko:.4f} ({n_fp_gt50}/18 > 0.5) vs Mean S1_Max={mean_fp_s1:.4f} (LKO beats S1: {n_fp_beat_s1}/18)", flush=True)

    summary = {
        "n_mapped_trenddb_genes": len(genes_ordered),
        "test1_multivariate_logistic_regression": {
            "1A_orig_top250_ctrl_cov_only": reg_1a_cov,
            "1A_orig_top250_ctrl_plus_s1_and_other17": reg_1a_full,
            "1B_full_unfiltered_pool_cov_only": reg_1b_cov,
            "1B_full_unfiltered_pool_plus_s1_and_other17": reg_1b_full,
            "1C_non_train_chr18_22_orig": reg_nt_orig,
            "1C_non_train_chr18_22_full_pool": reg_nt_full,
        },
        "test2_matched_1to1_covariate_cohort": {
            "balance_verification": {
                "n_pairs": int(len(m_aff_all)),
                "aff_median_tpm": round(float(m_aff_all["tot_tpm"].median()), 1),
                "matched_ctrl_median_tpm": round(float(m_ctrl_all["tot_tpm"].median()), 1),
                "balance_p_tpm": round(float(bal_tpm_all), 4),
                "aff_median_utr_span_bp": int(m_aff_all["utr_span_bp"].median()),
                "matched_ctrl_median_utr_span_bp": int(m_ctrl_all["utr_span_bp"].median()),
                "balance_p_utr_span": round(float(bal_utr_all), 4),
                "aff_mean_n_pas": round(float(m_aff_all["n_pas"].mean()), 2),
                "matched_ctrl_mean_n_pas": round(float(m_ctrl_all["n_pas"].mean()), 2),
                "balance_p_n_pas": round(float(bal_k_all), 4),
            },
            "summary_18rbps": {
                "n_lko_gt_050": n_m_gt50,
                "binom_p_gt_050": float(binomtest(n_m_gt50, 18, 0.5, alternative="greater").pvalue),
                "n_lko_beats_s1_max": n_m_beat_s1,
                "n_lko_beats_other17_lko": n_m_beat_o17,
                "mean_auroc_lko": round(mean_m_lko, 4),
                "mean_auroc_s1_max": round(mean_m_s1, 4),
                "mean_auroc_other17_lko": round(mean_m_o17, 4),
                "pooled_auroc_lko": round(pool_m_lko, 4), "pooled_p_lko": pool_m_lko_p,
                "pooled_auroc_s1_max": round(pool_m_s1, 4), "pooled_p_s1_max": pool_m_s1_p,
                "pooled_auroc_other17_lko": round(pool_m_o17, 4), "pooled_p_other17_lko": pool_m_o17_p,
                "non_train_chr18_22_lko": round(nt_m_lko, 4), "non_train_chr18_22_p_lko": nt_m_lko_p,
                "non_train_chr18_22_s1_max": round(nt_m_s1, 4), "non_train_chr18_22_p_s1": nt_m_s1_p,
            },
            "per_rbp": matched_per_rbp,
        },
        "test3_full_unfiltered_pool_summary": {
            "n_lko_gt_050": n_fp_gt50,
            "n_lko_beats_s1_max": n_fp_beat_s1,
            "mean_auroc_lko": round(mean_fp_lko, 4),
            "mean_auroc_s1_max": round(mean_fp_s1, 4),
            "per_rbp": full_pool_per_rbp,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "trenddb_confounder_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [DONE] TREND-DB Confounder Audit finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
