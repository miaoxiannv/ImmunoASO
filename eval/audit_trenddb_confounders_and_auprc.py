#!/usr/bin/env python3
"""
Section 1 Audit:
  1.1 TREND-DB Confounder Control (Multivariate Logit with Wald & LRT p-values +
      Exact 1:1 TPM/UTR_span Matched Controls across 18 RBPs & non-training chr18-22)
      -- Runs 100% locally on results/trenddb_18rbp_per_gene_scores.csv.gz.
  1.2 Zero-Leakage Human chr20-22 126-RBP ENCODE eCLIP AUPRC + Prevalence Baseline
      (paired with existing AUROC = 0.9254) using frozen v10.1 fp16->float32 weights.

Usage:
  python eval/audit_trenddb_confounders_and_auprc.py --phase local
  python eval/audit_trenddb_confounders_and_auprc.py --phase gpu
"""
import argparse
import bisect
import concurrent.futures
import gc
import gzip
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, mannwhitneyu, spearmanr
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
DATA_DIR = ROOT / "data_raw"
ECLIP_DIR = DATA_DIR / "encode_eclip"
OUT_DIR = ROOT / "runs" / "v10_1_auprc_and_confounders"

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE  # 2048
MAX_PAS = 16
MAX_SHIFT_BINS = 32
PAD = MAX_SHIFT_BINS * BIN_SIZE
FULL_LEN = SEQ_LEN + 2 * PAD
FULL_BINS = FULL_LEN // BIN_SIZE
IN_CH = 7

HU_TEST = {"chr20", "chr21", "chr22"}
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


def _auroc(pos_scores, neg_scores):
    if len(pos_scores) < 5 or len(neg_scores) < 5:
        return 0.5, 1.0
    u, p = mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    return float(u / (len(pos_scores) * len(neg_scores))), float(p)


def fit_logit_wald_lrt(df_in: pd.DataFrame, target_col: str, cov_cols: list[str], add_rbp_fe: bool = True):
    """Fit full vs. reduced logistic regression to report BOTH Wald z/p AND LRT chi2/p."""
    y = df_in["is_affected"].astype(float).values
    base_cols = list(cov_cols)
    full_cols = [target_col] + base_cols

    def build_X(cols):
        Xd = df_in[cols].copy().reset_index(drop=True)
        if add_rbp_fe and df_in["rbp"].nunique() > 1:
            dum = pd.get_dummies(df_in["rbp"], prefix="rbp", drop_first=True, dtype=float).reset_index(drop=True)
            Xd = pd.concat([Xd, dum], axis=1)
        return sm.add_constant(Xd, has_constant="add")

    res_full = sm.Logit(y, build_X(full_cols)).fit(disp=False, maxiter=200)
    res_null = sm.Logit(y, build_X(base_cols)).fit(disp=False, maxiter=200)
    lrt_stat = max(0.0, 2.0 * float(res_full.llf - res_null.llf))
    lrt_p = float(chi2.sf(lrt_stat, df=1))

    beta = float(res_full.params[target_col])
    se = float(res_full.bse[target_col])
    return {
        "n": int(len(y)),
        "n_aff": int(y.sum()),
        "n_ctrl": int((1 - y).sum()),
        "beta": round(beta, 4),
        "se": round(se, 4),
        "or": round(float(math.exp(beta)), 4),
        "wald_z": round(float(res_full.tvalues[target_col]), 3),
        "wald_p": float(res_full.pvalues[target_col]),
        "lrt_chi2": round(lrt_stat, 3),
        "lrt_p": lrt_p,
        "pseudo_r2": round(float(res_full.prsquared), 5),
    }


def match_1to1_tpm_utr(aff_df: pd.DataFrame, ctrl_pool: pd.DataFrame):
    """Exact greedy 1:1 nearest-neighbor matching on (log1p_tpm, log1p_utr_span)."""
    feats = ["log1p_tpm", "log1p_utr_span"]
    both = pd.concat([aff_df[feats], ctrl_pool[feats]], axis=0)
    mu = both.mean(axis=0).values
    sd = both.std(axis=0).values + 1e-8
    A = (aff_df[feats].values - mu) / sd
    C = (ctrl_pool[feats].values - mu) / sd
    used = np.zeros(len(ctrl_pool), dtype=bool)
    picked = []
    for ai in np.argsort(np.linalg.norm(A, axis=1))[::-1]:
        if used.all():
            break
        dists = np.linalg.norm(C - A[ai], axis=1)
        dists[used] = 1e9
        best_c = int(np.argmin(dists))
        used[best_c] = True
        picked.append(best_c)
    return ctrl_pool.iloc[picked].copy()


def run_phase_local():
    print("=== [1.1] TREND-DB Confounder Control (Wald + LRT Logit & 1:1 TPM/UTR Matched) ===", flush=True)
    csv_gz = RESULTS_DIR / "trenddb_18rbp_per_gene_scores.csv.gz"
    if not csv_gz.exists():
        raise FileNotFoundError(f"Missing {csv_gz}")
    df = pd.read_csv(csv_gz)
    covs = ["log1p_tpm", "log1p_utr_span", "n_pas"]

    # Ensure clean within-RBP z-scores on full unfiltered pool and orig top-250 cohort
    orig_df = df[df["in_orig_top250_ctrl"]].copy()
    for col, zc in [("lko_abs", "z_lko_orig"), ("stage1_max_rbp", "z_s1_orig")]:
        orig_df[zc] = orig_df.groupby("rbp")[col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))

    # 1. Multivariate Logistic Regression (Wald + LRT)
    reg_summary = {
        "18rbp_full_pool_lko": fit_logit_wald_lrt(df, "z_lko_full", covs, add_rbp_fe=True),
        "18rbp_full_pool_s1": fit_logit_wald_lrt(df, "z_s1_full", covs, add_rbp_fe=True),
        "18rbp_orig_top250_lko": fit_logit_wald_lrt(orig_df, "z_lko_orig", covs, add_rbp_fe=True),
        "18rbp_orig_top250_s1": fit_logit_wald_lrt(orig_df, "z_s1_orig", covs, add_rbp_fe=True),
        "chr18_22_non_train_full_pool_lko": fit_logit_wald_lrt(df[df["is_non_train_chr18_22"]], "z_lko_full", covs, add_rbp_fe=False),
        "chr18_22_non_train_full_pool_s1": fit_logit_wald_lrt(df[df["is_non_train_chr18_22"]], "z_s1_full", covs, add_rbp_fe=False),
        "chr18_22_non_train_orig_lko": fit_logit_wald_lrt(orig_df[orig_df["is_non_train_chr18_22"]], "z_lko_orig", covs, add_rbp_fe=False),
        "chr18_22_non_train_orig_s1": fit_logit_wald_lrt(orig_df[orig_df["is_non_train_chr18_22"]], "z_s1_orig", covs, add_rbp_fe=False),
        "key_rbps_full_pool": {},
        "all_18_rbps_full_pool": {},
    }

    # 2. Exact 1:1 TPM + UTR_span Matched Controls across all 18 RBPs
    matched_per_rbp = {}
    matched_frames = []
    for rbp, sub in df.groupby("rbp"):
        aff = sub[sub["is_affected"] == 1].copy()
        ctrl_p = sub[sub["is_affected"] == 0].copy()
        m_ctrl = match_1to1_tpm_utr(aff, ctrl_p)

        _, p_tpm = mannwhitneyu(aff["tot_tpm"], m_ctrl["tot_tpm"])
        _, p_utr = mannwhitneyu(aff["utr_span_bp"], m_ctrl["utr_span_bp"])
        m_lko, m_lko_p = _auroc(aff["lko_abs"].values, m_ctrl["lko_abs"].values)
        m_s1, m_s1_p = _auroc(aff["stage1_max_rbp"].values, m_ctrl["stage1_max_rbp"].values)
        m_o17, _ = _auroc(aff["other17_lko_abs_mean"].values, m_ctrl["other17_lko_abs_mean"].values)

        r_lko = fit_logit_wald_lrt(sub, "z_lko_full", covs, add_rbp_fe=False)
        r_s1 = fit_logit_wald_lrt(sub, "z_s1_full", covs, add_rbp_fe=False)
        reg_summary["all_18_rbps_full_pool"][rbp] = {"lko": r_lko, "stage1_max_rbp": r_s1}
        if rbp in ("CPSF6", "KHSRP", "EXOSC10", "CSTF2T"):
            reg_summary["key_rbps_full_pool"][rbp] = {"lko": r_lko, "stage1_max_rbp": r_s1}

        matched_per_rbp[rbp] = {
            "n_pairs": int(len(m_ctrl)),
            "aff_med_tpm": round(float(aff["tot_tpm"].median()), 1),
            "ctrl_med_tpm": round(float(m_ctrl["tot_tpm"].median()), 1),
            "balance_p_tpm": round(float(p_tpm), 4),
            "aff_med_utr_bp": int(aff["utr_span_bp"].median()),
            "ctrl_med_utr_bp": int(m_ctrl["utr_span_bp"].median()),
            "balance_p_utr": round(float(p_utr), 4),
            "matched_lko_auroc": round(m_lko, 4), "matched_lko_p": m_lko_p,
            "matched_s1_auroc": round(m_s1, 4), "matched_s1_p": m_s1_p,
            "matched_other17_auroc": round(m_o17, 4),
            "delta_lko_minus_s1": round(m_lko - m_s1, 4),
        }
        comb = pd.concat([aff, m_ctrl], axis=0).copy()
        for c, zc in [("lko_abs", "z_lko_m"), ("stage1_max_rbp", "z_s1_m"), ("other17_lko_abs_mean", "z_o17_m")]:
            comb[zc] = (comb[c] - comb[c].mean()) / (comb[c].std() + 1e-12)
        matched_frames.append(comb)

    m_all = pd.concat(matched_frames, axis=0)
    ma = m_all[m_all["is_affected"] == 1]; mc = m_all[m_all["is_affected"] == 0]
    _, bal_tpm_all = mannwhitneyu(ma["tot_tpm"], mc["tot_tpm"])
    _, bal_utr_all = mannwhitneyu(ma["utr_span_bp"], mc["utr_span_bp"])
    pm_lko, pm_lko_p = _auroc(ma["z_lko_m"].values, mc["z_lko_m"].values)
    pm_s1, pm_s1_p = _auroc(ma["z_s1_m"].values, mc["z_s1_m"].values)
    pm_o17, pm_o17_p = _auroc(ma["z_o17_m"].values, mc["z_o17_m"].values)

    mnt = m_all[m_all["is_non_train_chr18_22"]]
    nt_lko, nt_lko_p = _auroc(mnt[mnt["is_affected"] == 1]["z_lko_m"].values, mnt[mnt["is_affected"] == 0]["z_lko_m"].values)
    nt_s1, nt_s1_p = _auroc(mnt[mnt["is_affected"] == 1]["z_s1_m"].values, mnt[mnt["is_affected"] == 0]["z_s1_m"].values)

    n_gt50 = sum(1 for v in matched_per_rbp.values() if v["matched_lko_auroc"] > 0.50)
    n_beat_s1 = sum(1 for v in matched_per_rbp.values() if v["delta_lko_minus_s1"] > 0)
    out = {
        "multivariate_logit_wald_and_lrt": reg_summary,
        "matched_1to1_tpm_utr": {
            "balance_n_pairs": int(len(ma)),
            "aff_med_tpm": round(float(ma["tot_tpm"].median()), 1),
            "ctrl_med_tpm": round(float(mc["tot_tpm"].median()), 1),
            "balance_p_tpm": round(float(bal_tpm_all), 4),
            "aff_med_utr_bp": int(ma["utr_span_bp"].median()),
            "ctrl_med_utr_bp": int(mc["utr_span_bp"].median()),
            "balance_p_utr": round(float(bal_utr_all), 4),
            "mean_18rbp_lko_auroc": round(float(np.mean([v["matched_lko_auroc"] for v in matched_per_rbp.values()])), 4),
            "mean_18rbp_s1_auroc": round(float(np.mean([v["matched_s1_auroc"] for v in matched_per_rbp.values()])), 4),
            "mean_18rbp_other17_auroc": round(float(np.mean([v["matched_other17_auroc"] for v in matched_per_rbp.values()])), 4),
            "n_lko_gt_050": n_gt50,
            "binom_p_lko_gt_050": float(binomtest(n_gt50, 18, 0.5, alternative="greater").pvalue),
            "n_lko_beats_s1": n_beat_s1,
            "pooled_lko_auroc": round(pm_lko, 4), "pooled_lko_p": pm_lko_p,
            "pooled_s1_auroc": round(pm_s1, 4), "pooled_s1_p": pm_s1_p,
            "pooled_other17_auroc": round(pm_o17, 4), "pooled_other17_p": pm_o17_p,
            "non_train_chr18_22_lko_auroc": round(nt_lko, 4), "non_train_chr18_22_lko_p": nt_lko_p,
            "non_train_chr18_22_s1_auroc": round(nt_s1, 4), "non_train_chr18_22_s1_p": nt_s1_p,
            "per_rbp": matched_per_rbp,
        },
    }
    dst = RESULTS_DIR / "trenddb_confounder_control_1_1.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"  [Full Pool 18-RBP] LKO: beta={reg_summary['18rbp_full_pool_lko']['beta']:+.4f} OR={reg_summary['18rbp_full_pool_lko']['or']:.4f} Wald_p={reg_summary['18rbp_full_pool_lko']['wald_p']:.2e} LRT_p={reg_summary['18rbp_full_pool_lko']['lrt_p']:.2e}", flush=True)
    print(f"  [Full Pool 18-RBP] S1 : beta={reg_summary['18rbp_full_pool_s1']['beta']:+.4f} OR={reg_summary['18rbp_full_pool_s1']['or']:.4f} Wald_p={reg_summary['18rbp_full_pool_s1']['wald_p']:.2e} LRT_p={reg_summary['18rbp_full_pool_s1']['lrt_p']:.2e}", flush=True)
    print(f"  [chr18-22 Non-Train Full] LKO: beta={reg_summary['chr18_22_non_train_full_pool_lko']['beta']:+.4f} LRT_p={reg_summary['chr18_22_non_train_full_pool_lko']['lrt_p']:.2e} | S1: beta={reg_summary['chr18_22_non_train_full_pool_s1']['beta']:+.4f} LRT_p={reg_summary['chr18_22_non_train_full_pool_s1']['lrt_p']:.2e}", flush=True)
    for k in ("CPSF6", "KHSRP", "EXOSC10", "CSTF2T"):
        rl = reg_summary["key_rbps_full_pool"][k]["lko"]; rs = reg_summary["key_rbps_full_pool"][k]["stage1_max_rbp"]
        mp = matched_per_rbp[k]
        print(f"  [{k:7s}] Logit LKO beta={rl['beta']:+.4f} (OR={rl['or']:.3f}, LRT_p={rl['lrt_p']:.2e}) | S1 beta={rs['beta']:+.4f} (LRT_p={rs['lrt_p']:.2e}) | 1:1 Matched LKO={mp['matched_lko_auroc']:.4f} vs S1={mp['matched_s1_auroc']:.4f} (bal_p TPM={mp['balance_p_tpm']:.2f}, UTR={mp['balance_p_utr']:.2f})", flush=True)
    print(f"  [1:1 Matched Balance n={len(ma)}] TPM={ma['tot_tpm'].median():.1f} vs {mc['tot_tpm'].median():.1f} (p={bal_tpm_all:.3f}) | UTR={int(ma['utr_span_bp'].median())} vs {int(mc['utr_span_bp'].median())} bp (p={bal_utr_all:.3f})", flush=True)
    print(f"  [1:1 Matched 18-RBP] Mean LKO={out['matched_1to1_tpm_utr']['mean_18rbp_lko_auroc']:.4f} ({n_gt50}/18 >0.5) vs Mean S1={out['matched_1to1_tpm_utr']['mean_18rbp_s1_auroc']:.4f} | Pooled LKO={pm_lko:.4f} (p={pm_lko_p:.2e}) vs S1={pm_s1:.4f} (p={pm_s1_p:.2e}) | chr18-22 LKO={nt_lko:.4f} (p={nt_lko_p:.2e})", flush=True)
    print(f"  [Saved] {dst}", flush=True)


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


def fetch_encode_eclip_chr20_22(target_rbp_names: list[str]):
    """Download official ENCODE GRCh38 eCLIP narrowPeak files and index strictly for target_rbp_names on chr20-22."""
    ECLIP_DIR.mkdir(parents=True, exist_ok=True)
    q_url = (
        "https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
        "&assembly=GRCh38&status=released&assay_title=eCLIP&output_type=peaks"
        "&field=href&field=biological_replicates&field=target.label&limit=all&format=json"
    )
    req = urllib.request.Request(q_url, headers={"Accept": "application/json", "User-Agent": "immuno-apa/10.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read().decode("utf-8"))
    by_rbp = defaultdict(list)
    for fobj in res.get("@graph", []):
        tgt = fobj.get("target", {})
        lbl = tgt.get("label") if isinstance(tgt, dict) else None
        if lbl and "href" in fobj:
            by_rbp[lbl].append((len(fobj.get("biological_replicates", [])), fobj["href"]))

    needed = set(target_rbp_names)
    selected = []
    for lbl in sorted(needed):
        if lbl in by_rbp:
            by_rbp[lbl].sort(key=lambda x: -x[0])
            selected.append((lbl, "https://www.encodeproject.org" + by_rbp[lbl][0][1]))

    def dl_one(item):
        lbl, url = item
        dst = ECLIP_DIR / f"{lbl}.bed.gz"
        if dst.exists() and dst.stat().st_size > 200:
            return lbl, dst
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "immuno-apa/10.1"}), timeout=30) as resp, open(dst, "wb") as f:
                f.write(resp.read())
            return lbl, dst
        except Exception:
            return lbl, None

    dl_files = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for lbl, dst in ex.map(dl_one, selected):
            if dst is not None:
                dl_files[lbl] = dst

    rbp_to_idx = {n: i for i, n in enumerate(target_rbp_names)}
    by_cs_list = defaultdict(list)
    for lbl, fp in dl_files.items():
        r_idx = rbp_to_idx[lbl]
        with gzip.open(fp, "rt", encoding="ascii", errors="ignore") as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                c = line.strip().split("\t")
                if len(c) < 6:
                    continue
                ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
                if ch not in HU_TEST or c[5] not in ("+", "-"):
                    continue
                by_cs_list[(ch, c[5])].append((int(c[1]), int(c[2]), r_idx))

    eclip_idx = {}
    for k, lst in by_cs_list.items():
        lst.sort(key=lambda z: z[0])
        eclip_idx[k] = (
            np.array([x[0] for x in lst], dtype=np.int32),
            np.array([x[1] for x in lst], dtype=np.int32),
            np.array([x[2] for x in lst], dtype=np.uint8),
        )
    print(f"  [ENCODE eCLIP chr20-22] Indexed {len(dl_files)}/{len(target_rbp_names)} RBPs.", flush=True)
    return eclip_idx


def run_phase_gpu():
    import py2bit
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from immunoaso.models.v10_causal_apa import ImmunoASOv10

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1.2] Zero-Leakage Human chr20-22 126-RBP AUROC + AUPRC + Prevalence (Device={device}) ===", flush=True)

    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])

    ckpt_p = CKPT_DIR / "immunoaso_v10_1_causal_apa_fp16.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    rbp_names = ck["rbp_names"]
    n_rbps = len(rbp_names)
    model = ImmunoASOv10(in_channels=IN_CH, n_rbps=n_rbps, geom_dim=18, d_global=512, d_site=512, d_edge=64,
                         n_global_layers=8, n_comp_layers=4, n_heads=8, dropout=0.20, drop_path=0.15)
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(sd_fp32, strict=True)
    model = model.to(device).float().eval()

    eclip_idx = fetch_encode_eclip_chr20_22(rbp_names)

    pc_raw = defaultdict(list)
    with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.split("\t")
            if len(c) < 6 or c[1] not in HU_TEST:
                continue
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

    def extract_rbp_bin_spans(ch, sd, s0, e0, full_bins):
        tup = eclip_idx.get((ch, sd))
        if tup is None: return []
        sts, eds, rids = tup
        lo = max(0, int(np.searchsorted(sts, s0 - 2000, side="left")))
        hi = int(np.searchsorted(sts, e0, side="right"))
        spans = []
        for idx in range(lo, hi):
            a = int(sts[idx]); b = int(eds[idx])
            if b <= s0 or a >= e0: continue
            rs, re_ = (max(0, a - s0), min(e0 - s0, b - s0)) if sd == "+" else (max(0, e0 - b), min(e0 - s0, e0 - a))
            bs = rs // BIN_SIZE; be = max(bs + 1, (re_ + BIN_SIZE - 1) // BIN_SIZE)
            if bs < full_bins and be > 0:
                spans.append((int(rids[idx]), max(0, bs), min(full_bins, be)))
        return spans

    by_cs = defaultdict(list)
    with gzip.open(hu_bed, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE": continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in HU_TEST: continue
            rep = int(c[3].split(":")[1]); tpm = float(c[4])
            if tpm < 0.05: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(str(hu_2bit)); clens = tb.chroms()
    hu_te = []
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
            c_min, c_max = min(x[0] for x in loc_sorted), max(x[0] for x in loc_sorted)
            if c_max - c_min > SEQ_LEN - 2048: continue
            mid = (c_min + c_max) // 2; s0, e0 = mid - HALF - PAD, mid + HALF + PAD
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != FULL_LEN or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            seq_u8 = BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)]
            hu_te.append({
                "seq_u8": seq_u8,
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "rbp_sp": extract_rbp_bin_spans(ch, sd, s0, e0, FULL_BINS),
            })

    print(f"  [chr20-22 Test Loci] n = {len(hu_te)} (evaluating 8-bp 126-RBP AUROC + AUPRC + Prevalence in strict float32)", flush=True)
    # Build shift=0 global inputs and targets exactly matching train_v10_causal_apa.py
    preds = np.zeros((len(hu_te), n_rbps, N_BINS), dtype=np.float16)
    targets = np.zeros((len(hu_te), n_rbps, N_BINS), dtype=np.uint8)
    s0_bp = MAX_SHIFT_BINS * BIN_SIZE
    s0_bin = MAX_SHIFT_BINS

    for st in range(0, len(hu_te), 8):
        sub = hu_te[st:st + 8]
        xs = []
        for bi, r in enumerate(sub):
            seq_win = r["seq_u8"][s0_bp:s0_bp + SEQ_LEN]
            x = np.zeros((IN_CH, SEQ_LEN), dtype=np.float32)
            for b in range(4):
                x[b, seq_win == b] = 1.0
            for rs, re_, sc in r["pc_sp"]:
                a, b_ = max(0, rs - s0_bp), min(SEQ_LEN, re_ - s0_bp)
                if b_ > a:
                    x[4, a:b_] = np.maximum(x[4, a:b_], sc)
            x[5], x[6] = compute_rna_struct_tracks(seq_win)
            xs.append(x)
            for rid, bs, be in r["rbp_sp"]:
                a, b_ = max(0, bs - s0_bin), min(N_BINS, be - s0_bin)
                if b_ > a:
                    targets[st + bi, rid, a:b_] = 1
        with torch.no_grad():
            u3, _ = model.global_enc(torch.from_numpy(np.stack(xs)).to(device).float())
            rl = model.rbp_bottleneck.rbp_head(u3)
            pr = torch.sigmoid(rl.float()).cpu().numpy().astype(np.float16)
        preds[st:st + len(sub)] = pr

    per_rbp = {}
    aucs, auprcs, prevs, enrich = [], [], [], []
    for ri, rname in enumerate(rbp_names):
        yr = targets[:, ri, :].ravel()
        pr = preds[:, ri, :].ravel().astype(np.float32)
        n_pos = int(yr.sum()); n_tot = int(len(yr))
        prev = n_pos / max(n_tot, 1)
        if n_pos >= 10 and (n_tot - n_pos) >= 10:
            auc = float(roc_auc_score(yr, pr))
            ap = float(average_precision_score(yr, pr))
            fold = ap / max(prev, 1e-12)
            aucs.append(auc); auprcs.append(ap); prevs.append(prev); enrich.append(fold)
            per_rbp[rname] = {
                "n_pos_bins": n_pos, "n_total_bins": n_tot,
                "prevalence": round(prev, 6),
                "auroc": round(auc, 4), "auprc": round(ap, 4),
                "auprc_fold_over_baseline": round(fold, 1),
            }

    out_gpu = {
        "n_test_loci_chr20_22": len(hu_te),
        "n_bins_per_locus": N_BINS,
        "n_evaluated_rbps": len(aucs),
        "mean_auroc": round(float(np.mean(aucs)), 4),
        "median_auroc": round(float(np.median(aucs)), 4),
        "mean_auprc": round(float(np.mean(auprcs)), 4),
        "median_auprc": round(float(np.median(auprcs)), 4),
        "mean_prevalence_baseline": round(float(np.mean(prevs)), 6),
        "median_prevalence_baseline": round(float(np.median(prevs)), 6),
        "mean_auprc_fold_over_baseline": round(float(np.mean(enrich)), 1),
        "median_auprc_fold_over_baseline": round(float(np.median(enrich)), 1),
        "per_rbp": per_rbp,
        "elapsed_s": round(time.time() - t0, 1),
    }
    dst = OUT_DIR / "chr20_22_rbp_auprc.json"
    dst.write_text(json.dumps(out_gpu, indent=2), encoding="utf-8")
    print(f"  [chr20-22 126-RBP (n={len(aucs)} RBPs)] Mean AUROC={out_gpu['mean_auroc']:.4f} | "
          f"Mean AUPRC={out_gpu['mean_auprc']:.4f} (Median={out_gpu['median_auprc']:.4f}) vs "
          f"Prevalence Baseline={out_gpu['mean_prevalence_baseline']:.6f} ({out_gpu['mean_auprc_fold_over_baseline']:.1f}x fold-enrichment over random!)", flush=True)
    # Print top core APA factors
    for k in ("CPSF6", "CSTF2", "CSTF2T", "KHSRP", "EXOSC10", "U2AF1", "U2AF2", "PTBP1", "TIAL1", "XRN2"):
        if k in per_rbp:
            v = per_rbp[k]
            print(f"    {k:8s}: AUROC={v['auroc']:.4f} | AUPRC={v['auprc']:.4f} | Prev={v['prevalence']:.6f} ({v['auprc_fold_over_baseline']:.1f}x)", flush=True)
    print(f"=== [DONE 1.2] Finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["local", "gpu"], required=True)
    args = ap.parse_args()
    if args.phase == "local":
        run_phase_local()
    else:
        run_phase_gpu()
