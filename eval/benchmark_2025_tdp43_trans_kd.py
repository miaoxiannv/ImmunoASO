#!/usr/bin/env python3
"""
Benchmark 1: 2025 Nature Neuroscience (PMC12586192) TDP-43 Nuclear Depletion APA Perturbation Zero-Shot Benchmark
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import py2bit
import torch
from scipy.stats import spearmanr, ttest_1samp
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DEFAULT_ROOT = Path("/content/immuno_apa_design") if os.path.exists("/content/immuno_apa_design") else Path(__file__).resolve().parent.parent
SEQ_LEN = 256
HALF = SEQ_LEN // 2
COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def resolve_ckpt(ckpt_dir: str, filename: str):
    for p in [os.path.join(ckpt_dir, "v2_production", filename), os.path.join(ckpt_dir, filename)]:
        if os.path.exists(p):
            return p
    return os.path.join(ckpt_dir, filename)


def parse_pas_id(pas_id: str):
    parts = str(pas_id).strip().split(":")
    if len(parts) != 3:
        return None
    ch, pos, sd = parts[0], int(parts[1]), parts[2]
    if not ch.startswith("chr"):
        ch = "chr" + ch
    return ch, pos, sd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=str(DEFAULT_ROOT))
    p.add_argument("--xlsx", default=None)
    args, _ = p.parse_known_args()

    root = os.path.abspath(args.project_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.v2_models import RBPFoundationEncoder, seq_to_oh_t

    data_dir = os.path.join(root, "data_raw")
    ckpt_dir = os.path.join(root, "checkpoints")
    out_dir = os.path.join(root, "runs", "v2_production")
    os.makedirs(out_dir, exist_ok=True)
    xlsx = args.xlsx or os.path.join(root, "data", "public_benchmarks", "tdp43_2025_natneuro_apa.xlsx")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    print("=== [Benchmark 1] 2025 Nature Neuroscience TDP-43 KD Zero-Shot Trans-RBP Attribution & APA Benchmark ===", flush=True)
    ckpt_r = torch.load(resolve_ckpt(ckpt_dir, "rbp100_foundation_backbone.pt"), map_location=device, weights_only=False)
    rbp_names = ckpt_r["rbps"]
    n_rbps = len(rbp_names)
    tardbp_idx = rbp_names.index("TARDBP")

    rbp_enc = RBPFoundationEncoder(n_rbps=n_rbps).to(device)
    rbp_enc.load_state_dict(ckpt_r["model"]); rbp_enc.eval()

    df_s4 = pd.read_excel(xlsx, sheet_name="S4")
    tb = py2bit.open(os.path.join(data_dir, "hg38.2bit"))
    chroms = tb.chroms()

    def extract_seq(pas_id):
        parsed = parse_pas_id(pas_id)
        if not parsed:
            return None
        ch, pos, sd = parsed
        clen = chroms.get(ch, 0)
        s0, e0 = pos - HALF, pos + HALF
        if s0 < 0 or e0 > clen:
            return None
        raw = tb.sequence(ch, s0, e0).upper()
        if sd == "-":
            raw = raw.translate(COMP_DNA)[::-1]
        if len(raw) != SEQ_LEN or raw.count("N") > 5:
            return None
        return raw

    seqs_up, seqs_dn, dirs, deltas = [], [], [], []
    for _, row in df_s4.iterrows():
        su = extract_seq(row["PAS_ID_up"])
        sdn = extract_seq(row["PAS_ID_down"])
        if su and sdn:
            seqs_up.append(su); seqs_dn.append(sdn)
            dirs.append(str(row["APA_direction"]).strip().lower())
            deltas.append(float(row["Delta_distal_PAS_usage"]))
    tb.close()
    N = len(seqs_up)
    print(f"Extracted {N:,} 2025 Nat Neurosci TDP-43 KD APA shift site pairs ({time.time()-t0:.1f}s)", flush=True)

    @torch.no_grad()
    def batch_rbp_probs(seq_list, bs=512):
        out = []
        for i in range(0, len(seq_list), bs):
            x = torch.stack([seq_to_oh_t(s) for s in seq_list[i:i + bs]]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                _, probs = rbp_enc.extract_embedding(x)
            out.append(probs.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    p_up = batch_rbp_probs(seqs_up)
    p_dn = batch_rbp_probs(seqs_dn)

    diff_mat = p_up - p_dn
    mean_diff = diff_mat.mean(axis=0)
    t_stats = np.zeros(n_rbps, dtype=np.float64)
    p_vals = np.ones(n_rbps, dtype=np.float64)
    for j in range(n_rbps):
        ts, pv = ttest_1samp(diff_mat[:, j], 0.0)
        t_stats[j] = float(ts); p_vals[j] = float(pv)

    abs_order = np.argsort(np.abs(t_stats))[::-1]
    tardbp_rank = int(np.where(abs_order == tardbp_idx)[0][0]) + 1

    is_longer = np.array([1 if d == "longer" else 0 for d in dirs], dtype=np.int32)
    tardbp_dist_minus_prox = np.where(is_longer == 1, p_up[:, tardbp_idx] - p_dn[:, tardbp_idx], p_dn[:, tardbp_idx] - p_up[:, tardbp_idx])
    auc_dir = roc_auc_score(is_longer, tardbp_dist_minus_prox)
    r_delta, p_delta = spearmanr(tardbp_dist_minus_prox, deltas)

    hi_mask = np.abs(np.array(deltas)) >= 0.25
    auc_dir_hi = roc_auc_score(is_longer[hi_mask], tardbp_dist_minus_prox[hi_mask]) if hi_mask.sum() > 20 else auc_dir
    auc_site = roc_auc_score(np.concatenate([np.ones(N), np.zeros(N)]), np.concatenate([p_up[:, tardbp_idx], p_dn[:, tardbp_idx]]))

    print(f"\n================ 2025 Nature Neuroscience TDP-43 KD Zero-Shot Blind Results ================", flush=True)
    print(f"  Blind 126-RBP causal attribution rank : TARDBP (TDP-43) = #{tardbp_rank} / {n_rbps}", flush=True)
    print(f"    TARDBP t-stat = {t_stats[tardbp_idx]:+.2f} (p = {p_vals[tardbp_idx]:.2e}) | mean ΔP(up-dn) = {mean_diff[tardbp_idx]:+.4f}", flush=True)
    for rk in range(5):
        j = abs_order[rk]
        print(f"      #{rk+1} {rbp_names[j]:10s}: t = {t_stats[j]:+7.2f}, ΔP = {mean_diff[j]:+.4f}", flush=True)
    print(f"  TARDBP KD shift direction (longer vs shorter): AUROC = {auc_dir:.4f} (|Δ|>=0.25: AUROC = {auc_dir_hi:.4f})", flush=True)
    print(f"  TARDBP repressed PAS vs control PAS          : AUROC = {auc_site:.4f}", flush=True)
    print(f"  TARDBP (Dist-Prox) vs experimental ΔDistal   : Spearman ρ = {r_delta:+.4f} (p = {p_delta:.2e})", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    ax = axes[0]
    top12 = abs_order[:12]
    vals = t_stats[top12]
    colors = ["#d62728" if j == tardbp_idx else "#4c72b0" for j in top12]
    yp = np.arange(len(top12))
    ax.barh(yp, vals, color=colors, edgecolor="black", lw=0.7)
    ax.set_yticks(yp)
    ax.set_yticklabels([f"{rbp_names[j]} (*)" if j == tardbp_idx else rbp_names[j] for j in top12], fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("Differential Binding t-statistic (PAS_up - PAS_down)")
    ax.set_title(f"A. Blind 126-RBP Causal Discovery\n(TARDBP Ranked #{tardbp_rank}/{n_rbps}, n={N:,} Genes)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    d_long = tardbp_dist_minus_prox[is_longer == 1]
    d_short = tardbp_dist_minus_prox[is_longer == 0]
    bp = ax.boxplot([d_short, d_long], labels=[f"3'UTR Shorter\n(n={len(d_short)})", f"3'UTR Longer\n(n={len(d_long)})"],
                    patch_artist=True, widths=0.5, showfliers=False)
    bp["boxes"][0].set_facecolor("#ff9896"); bp["boxes"][1].set_facecolor("#98df8a")
    ax.axhline(0, color="gray", ls="--", lw=1.0)
    ax.set_ylabel("Predicted ΔP(TARDBP): Distal PAS - Proximal PAS")
    ax.set_title(f"B. Zero-Shot Direction Prediction (TDP-43 KD)\nAUROC = {auc_dir:.3f} (|Δ|>=0.25: {auc_dir_hi:.3f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    ax.hexbin(tardbp_dist_minus_prox, deltas, gridsize=35, cmap="Blues", mincnt=1)
    ax.axhline(0, color="gray", ls="--", lw=0.9); ax.axvline(0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Predicted ΔP(TARDBP): Distal - Proximal")
    ax.set_ylabel("Experimental TDP-43 KD ΔDistal PAS Usage")
    ax.set_title(f"C. Quantitative Trans-RBP Perturbation\nSpearman ρ = {r_delta:+.3f} (p = {p_delta:.1e})", fontweight="bold")
    ax.grid(alpha=0.25)

    plt.suptitle("Zero-Shot Trans-RBP Perturbation Benchmark: 2025 Nature Neuroscience TDP-43 Nuclear Loss (PMC12586192)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "benchmark_2025_tdp43_trans_kd.png")
    plt.savefig(fig_path, bbox_inches="tight")
    print(f">>> Saved 2025 Nat Neurosci TDP-43 benchmark figure: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
