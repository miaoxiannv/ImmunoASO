#!/usr/bin/env python3
"""
Pillar B: Mechanistic Alignment and Immune Safety Audit of Real Steric-Blocking 2'-MOE ASOs
================================================================================
Data source: Lim et al., Nature Communications 2020 (PMC7347940, Stoke Therapeutics TANGO)
  - 156 real full-length 18-nt 2'-MOE steric-blocking ASOs (PCCA=56, SYNGAP1=47, immune checkpoint CD274/PD-L1=45, SCN1A=6)
Audits two core mechanistic questions:
  1. Gapmer vs. Steric domain-shift quantification: compares M3 (ASOptimizer Gapmer LightGBM) scores on the same
     18-nt sequences under "Gapmer (5-8-5)" vs. "uniform 2'-MOE steric" vs. "2'-MOE/LNA Mixmer" chemistries,
     quantifying why a pure gapmer model cannot solely drive steric-blocking design and must be decoupled and weighted
     with thermodynamic occupancy theta_occ and allosteric delta_p.
  2. Real TLR7/8 hazard survey of published steric-blocking 2'-MOE ASOs: scans all 156 published 2'-MOE ASOs from
     Lim et al. (including 45 PD-L1/CD274 immune-target ASOs) using the Nature Immunology 2026 wet-lab model to measure
     the rate of high-risk Human TLR8 activation (>=1.3x).
"""
import argparse
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import RNA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DEFAULT_ROOT = Path("/content/immuno_apa_design") if os.path.exists("/content/immuno_apa_design") else Path(__file__).resolve().parent.parent


def resolve_ckpt(ckpt_dir: str, filename: str):
    for p in [os.path.join(ckpt_dir, "v2_production", filename), os.path.join(ckpt_dir, filename)]:
        if os.path.exists(p):
            return p
    return os.path.join(ckpt_dir, filename)


def featurize_3mer(parsed):
    BASES, CHEMS = ["A", "C", "G", "U"], ["m", "d", "r"]
    f = []
    for pos in range(3):
        ch, bs = parsed[pos]
        f.extend([1.0 if bs == b else 0.0 for b in BASES])
        f.extend([1.0 if ch == c else 0.0 for c in CHEMS])
    b_str = "".join(b for _, b in parsed)
    c_str = "".join(c for c, _ in parsed)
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
    return np.array(f, dtype=np.float32)


def ens_pred(models, x2d):
    m1, m2, m3 = models
    return 0.45 * m1.predict(x2d) + 0.40 * m2.predict(x2d) + 0.15 * m3.predict(x2d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=str(DEFAULT_ROOT))
    p.add_argument("--xlsx", default=None)
    args, _ = p.parse_known_args()

    root = os.path.abspath(args.project_root)
    ckpt_dir = os.path.join(root, "checkpoints")
    out_dir = os.path.join(root, "runs", "v2_production")
    os.makedirs(out_dir, exist_ok=True)
    xlsx = args.xlsx or os.path.join(root, "data", "public_benchmarks", "41467_2020_17093_MOESM7_ESM.xlsx")

    df = pd.read_excel(xlsx, header=1)
    df = df.dropna(subset=["ASO"]).copy()
    df["ASO"] = df["ASO"].astype(str).str.strip().str.upper()
    df = df[df["ASO"].str.match(r"^[ACGTU]+$")].reset_index(drop=True)

    with open(resolve_ckpt(ckpt_dir, "milestone1_v3_lgbm.pkl"), "rb") as f:
        lgb_b = pickle.load(f)
    with open(resolve_ckpt(ckpt_dir, "tlr78_real_model.pkl"), "rb") as f:
        tlr_b = pickle.load(f)

    lgb_model = lgb_b["model"]
    chem_vocab = lgb_b["chem_vocab"]
    base_vocab = lgb_b["base_vocab"]
    tm_bonus = lgb_b["tm_bonus"]
    max_len = int(lgb_b["max_len"])

    def chem_feat(sq, ch, dg_self):
        L = max(min(len(sq), len(ch)), 1)
        cnts = [ch.count(x) / L for x in ("d", "C", "L", "M", "O", "A")]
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
        consec_hi = sum(1 for k in range(len(ch) - 1) if ch[k] in "LC" and ch[k + 1] in "LC")
        switches = sum(1 for k in range(len(ch) - 1) if ch[k] != ch[k + 1])
        gc = (sq.count("G") + sq.count("C")) / L
        cpg = sq.count("CG") / L
        ggg = 1.0 if "GGG" in sq else 0.0
        t_frac = sq.count("T") / L
        mod_pos = [k / L for k, x in enumerate(ch) if x != "d"]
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
            gc, cpg, ggg, t_frac, 1.0, mod_c, mod_s,
            1.0 if (w5 > 0 and w3 > 0 and max_gap >= 7) else 0.0, dg_self, tm_est
        ], dtype=np.float32)
        return np.concatenate([dom, bm_cnt, pos_vec])

    def lgb_win_vs_ref(f_cand, f_ref):
        pf = lgb_model.predict_proba(np.concatenate([f_cand - f_ref, f_cand + f_ref])[None])[0, 1]
        pr = lgb_model.predict_proba(np.concatenate([f_ref - f_cand, f_ref + f_cand])[None])[0, 1]
        return float(0.5 * (pf + (1.0 - pr)))

    _cache = {}
    def eval_tlr8_3mer(aso_dna):
        rna_s = aso_dna.replace("T", "U")
        t7s, t8s, ifns = [], [], []
        for k in range(len(rna_s) - 2):
            sub = rna_s[k:k + 3]
            parsed = tuple(("m", sub[j]) for j in range(3))
            if parsed not in _cache:
                lk = tlr_b["exact_lookup"].get(parsed)
                pb = tlr_b["pbmc_lookup"].get(parsed)
                x = featurize_3mer(parsed).reshape(1, -1)
                t7 = lk["hTLR7"] if lk else float(ens_pred(tlr_b["mod_t7"], x)[0])
                t8 = lk["hTLR8"] if lk else float(np.expm1(ens_pred(tlr_b["mod_t8"], x)[0]))
                ifna = pb["IFNa"] if pb else float(ens_pred(tlr_b["mod_ifna"], x)[0])
                _cache[parsed] = (float(t7), float(t8), float(ifna))
            v7, v8, vi = _cache[parsed]
            t7s.append(v7); t8s.append(v8); ifns.append(vi)
        return float(np.mean(t7s)), float(np.max(t8s)), float(np.mean(ifns))

    recs = []
    for _, row in df.iterrows():
        sq = row["ASO"].replace("U", "T")
        L = len(sq)
        dg_self = float(RNA.fold(sq.replace("T", "U"))[1])
        pat_ref = "O" * L
        pat_moe = "M" * L
        pat_mix = "".join("L" if i % 4 == 0 else "M" for i in range(L))
        pat_gap = "M" * 4 + "d" * max(L - 8, 1) + "M" * 4

        f_ref = chem_feat(sq, pat_ref, dg_self)
        s_moe = lgb_win_vs_ref(chem_feat(sq, pat_moe, dg_self), f_ref)
        s_mix = lgb_win_vs_ref(chem_feat(sq, pat_mix, dg_self), f_ref)
        s_gap = lgb_win_vs_ref(chem_feat(sq, pat_gap, dg_self), f_ref)

        m_t7, max_t8, m_ifna = eval_tlr8_3mer(sq)
        recs.append({
            "Gene": row["Gene"], "ID": row["ID"], "ASO": sq, "Len": L,
            "dg_self": dg_self, "lgb_uniform_MOE": s_moe, "lgb_MOE_LNA_mixmer": s_mix, "lgb_gapmer_585": s_gap,
            "mean_hTLR7": m_t7, "max_hTLR8": max_t8, "mean_PBMC_IFNa": m_ifna,
            "is_tlr8_danger": int(max_t8 >= 1.30),
        })

    out_df = pd.DataFrame(recs)
    csv_path = os.path.join(out_dir, "audit_lim2020_steric_2moe_alignment.csv")
    out_df.to_csv(csv_path, index=False)

    n_all = len(out_df)
    n_haz = int(out_df["is_tlr8_danger"].sum())
    cd274 = out_df[out_df["Gene"] == "CD274"]
    n_cd_haz = int(cd274["is_tlr8_danger"].sum())

    print(f"================ Pillar B: Lim et al. Nat Commun 2020 (n={n_all} Real 2'-MOE Steric ASOs) Audit ================", flush=True)
    print(f"  [1] Gapmer vs. Steric domain shift (M3 LightGBM mean score):", flush=True)
    print(f"      - 5-8-5 RNase H Gapmer chemistry  : {out_df['lgb_gapmer_585'].mean():.3f} ± {out_df['lgb_gapmer_585'].std():.3f}", flush=True)
    print(f"      - Uniform 2'-MOE steric chemistry : {out_df['lgb_uniform_MOE'].mean():.3f} ± {out_df['lgb_uniform_MOE'].std():.3f} (Gapmer bias = {out_df['lgb_gapmer_585'].mean() - out_df['lgb_uniform_MOE'].mean():+.3f})", flush=True)
    print(f"      - 2'-MOE/LNA Mixmer steric chem.  : {out_df['lgb_MOE_LNA_mixmer'].mean():.3f} ± {out_df['lgb_MOE_LNA_mixmer'].std():.3f}", flush=True)
    print(f"  [2] Real TLR8 hazard rate (>=1.3x) in published clinical-grade 2'-MOE steric ASOs:", flush=True)
    print(f"      - All 4 genes (n={n_all})           : {n_haz}/{n_all} ({n_haz/n_all*100:.1f}%) contain high-risk TLR8-activating 3-mers", flush=True)
    print(f"      - Checkpoint CD274/PD-L1 (n={len(cd274)}): {n_cd_haz}/{len(cd274)} ({n_cd_haz/max(len(cd274),1)*100:.1f}%) contain high-risk TLR8-activating 3-mers", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=180)
    ax = axes[0]
    bp = ax.boxplot(
        [out_df["lgb_gapmer_585"], out_df["lgb_uniform_MOE"], out_df["lgb_MOE_LNA_mixmer"]],
        labels=["RNase H Gapmer\n(5-8-5, In-Domain)", "Uniform 2'-MOE\n(Steric, Lim 2020)", "2'-MOE/LNA Mixmer\n(Steric, v2.0)"],
        patch_artist=True, widths=0.5
    )
    for b, c in zip(bp["boxes"], ["#aec7e8", "#ffbb78", "#98df8a"]):
        b.set_facecolor(c)
    ax.set_ylabel("ASOptimizer LightGBM Potency Score (vs 2'-OMe ref)")
    ax.set_title("A. Gapmer-to-Steric Domain Shift Audit\n(Same 156 Sequences, Different Chemistries)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    genes_show = ["PCCA", "SYNGAP1", "CD274", "SCN1A"]
    rates = []
    labels = []
    for g in genes_show:
        sub_g = out_df[out_df["Gene"] == g]
        r = sub_g["is_tlr8_danger"].mean() * 100.0 if len(sub_g) else 0.0
        rates.append(r)
        labels.append(f"{g}\n(n={len(sub_g)})")
    bars = ax.bar(labels, rates, color=["#4c72b0", "#4c72b0", "#d62728", "#4c72b0"], width=0.55, edgecolor="black", lw=0.7)
    for b, rv in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, rv + 1.8, f"{rv:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Published 2'-MOE ASOs with maxTLR8 >= 1.3x (%)")
    ax.set_title(f"B. Hidden TLR8 Hazard in Published 2'-MOE ASOs\n(Overall {n_haz}/{n_all} = {n_haz/n_all*100:.1f}%; PD-L1/CD274 = {n_cd_haz}/{len(cd274)})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("Pillar B Mechanistic Audit: Real Wet-Lab Steric-Blocking 2'-MOE ASOs (Lim et al., Nat Commun 2020)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "audit_lim2020_steric_2moe_alignment.png")
    plt.savefig(fig_path, bbox_inches="tight")
    print(f">>> Mechanistic alignment audit figure saved: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
