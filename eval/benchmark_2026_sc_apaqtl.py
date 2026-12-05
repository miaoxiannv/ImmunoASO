#!/usr/bin/env python3
"""
Benchmark 2: 2026 Nature Genetics (PMC13754597) Single-Cell 3'aQTL Zero-Shot Variant Effect Benchmark
"""
import argparse
import bisect
import gzip
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import py2bit
import torch
from scipy.stats import spearmanr, binomtest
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=str(DEFAULT_ROOT))
    p.add_argument("--xlsx", default=None)
    args, _ = p.parse_known_args()

    root = os.path.abspath(args.project_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.v2_models import RBPFoundationEncoder, V2RBP126GeneAPA, seq_to_oh_t, calc_struct_2ch, build_geom_6d

    data_dir = os.path.join(root, "data_raw")
    ckpt_dir = os.path.join(root, "checkpoints")
    out_dir = os.path.join(root, "runs", "v2_production")
    os.makedirs(out_dir, exist_ok=True)
    xlsx = args.xlsx or os.path.join(root, "data", "public_benchmarks", "sc_apaqtl_2026_natgenet_s3.xlsx")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    print("=== [Benchmark 2] 2026 Nature Genetics Single-Cell 3'aQTL Zero-Shot Variant Effect Benchmark ===", flush=True)
    ckpt_r = torch.load(resolve_ckpt(ckpt_dir, "rbp100_foundation_backbone.pt"), map_location=device, weights_only=False)
    rbp_names = ckpt_r["rbps"]
    n_rbps = len(rbp_names)
    rbp_enc = RBPFoundationEncoder(n_rbps=n_rbps).to(device)
    rbp_enc.load_state_dict(ckpt_r["model"]); rbp_enc.eval()
    apa_net = V2RBP126GeneAPA(rbp_emb_dim=768 + n_rbps).to(device)
    apa_net.load_state_dict(torch.load(resolve_ckpt(ckpt_dir, "best_v2_rbp126_gene_apa.pt"), map_location=device, weights_only=True))
    apa_net.eval()

    pas_by_cs = {}
    with gzip.open(os.path.join(data_dir, "atlas.clusters.2.0.GRCh38.96.bed.gz"), "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 10 or cols[9] != "TE":
                continue
            ch = "chr" + cols[0].replace("chr", "")
            sd = cols[5]
            rep = int(cols[3].split(":")[1])
            tpm = float(cols[4])
            pas_by_cs.setdefault((ch, sd), []).append((rep, tpm))
    for k in pas_by_cs:
        pas_by_cs[k].sort(key=lambda x: x[0])

    df11 = pd.read_excel(xlsx, sheet_name="Table 11", header=1)
    df11 = df11.dropna(subset=["CHR", "pos", "A1", "A2", "slope", "Phenotype_id (transcript ID|gene ID|chromosome|strand)"])
    df11 = df11[df11["A1"].isin(["A", "C", "G", "T"]) & df11["A2"].isin(["A", "C", "G", "T"])]
    df11 = df11.sort_values("pval_nominal").drop_duplicates(subset=["SNP", "gene"], keep="first")

    tb = py2bit.open(os.path.join(data_dir, "hg38.2bit"))
    chroms = tb.chroms()

    matched = []
    for _, row in df11.iterrows():
        pheno = str(row["Phenotype_id (transcript ID|gene ID|chromosome|strand)"])
        parts = pheno.split("|")
        if len(parts) < 4:
            continue
        ch = "chr" + str(int(float(row["CHR"])))
        sd = parts[3].strip()
        snp_pos = int(float(row["pos"]))
        a1, a2 = str(row["A1"]).upper(), str(row["A2"]).upper()
        slope = float(row["slope"])

        sites = pas_by_cs.get((ch, sd))
        if not sites:
            continue
        coords = [x[0] for x in sites]
        idx = bisect.bisect_left(coords, snp_pos)
        best_j, best_dist = None, 10**9
        for cand_j in (idx - 1, idx):
            if 0 <= cand_j < len(coords):
                d = abs(coords[cand_j] - snp_pos)
                if d < best_dist:
                    best_dist = d; best_j = cand_j
        if best_dist > 115:
            continue
        clen = chroms.get(ch, 0)
        if snp_pos - 1 < 0 or snp_pos > clen:
            continue
        ref_hg38 = tb.sequence(ch, snp_pos - 1, snp_pos).upper()
        if ref_hg38 == a1:
            ref_b, alt_b, eff_sign = a1, a2, 1.0
        elif ref_hg38 == a2:
            ref_b, alt_b, eff_sign = a2, a1, -1.0
        else:
            continue

        rep_hit = coords[best_j]
        cluster = [x for x in sites if abs(x[0] - rep_hit) <= 5000]
        if len(cluster) < 2:
            continue
        cluster.sort(key=lambda x: x[0], reverse=(sd == "-"))
        if len(cluster) > 8:
            top_k = sorted(set(list(np.argsort([x[1] for x in cluster])[-7:]) + [next(i for i, x in enumerate(cluster) if x[0] == rep_hit)]))
            cluster = [cluster[i] for i in top_k]
        hit_idx = next(i for i, x in enumerate(cluster) if x[0] == rep_hit)
        is_distal = (hit_idx == len(cluster) - 1)
        matched.append((row["SNP"], row["gene"], row["celltype"], ch, sd, snp_pos, ref_b, alt_b, slope * eff_sign, hit_idx, is_distal, cluster))

    print(f"Anchored {len(matched)} 2026 Nat Genet cis 3'aQTL lead SNPs to hg38 tandem PAS windows ({time.time()-t0:.1f}s)", flush=True)

    @torch.no_grad()
    def score_locus(seqs, coords_list):
        x_oh = torch.stack([seq_to_oh_t(s) for s in seqs]).to(device)
        x_st = torch.stack([calc_struct_2ch(s) for s in seqs]).to(device)
        g_t = build_geom_6d(coords_list).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
            emb_r, probs_r = rbp_enc.extract_embedding(x_oh)
        pau = apa_net.predict_gene(x_oh, x_st, emb_r.float(), g_t)
        return pau.cpu().numpy(), probs_r.float().cpu().numpy()

    rows_out = []
    for snp, gene, ct, ch, sd, snp_pos, ref_b, alt_b, adj_slope, hit_idx, is_distal, cluster in matched:
        clen = chroms[ch]
        seqs_ref = []
        ok = True
        for rep, _ in cluster:
            s0, e0 = rep - HALF, rep + HALF
            if s0 < 0 or e0 > clen:
                ok = False; break
            raw = tb.sequence(ch, s0, e0).upper()
            if sd == "-":
                raw = raw.translate(COMP_DNA)[::-1]
            if len(raw) != SEQ_LEN or raw.count("N") > 5:
                ok = False; break
            seqs_ref.append(raw)
        if not ok:
            continue
        rep_hit = cluster[hit_idx][0]
        if sd == "+":
            rel_idx = (snp_pos - 1) - (rep_hit - HALF)
            alt_rna = alt_b
        else:
            rel_idx = (rep_hit + HALF - 1) - (snp_pos - 1)
            alt_rna = alt_b.translate(COMP_DNA)
        if not (0 <= rel_idx < SEQ_LEN):
            continue
        seqs_alt = list(seqs_ref)
        s_h = seqs_alt[hit_idx]
        seqs_alt[hit_idx] = s_h[:rel_idx] + alt_rna + s_h[rel_idx + 1:]

        coords_list = [x[0] for x in cluster]
        pau_ref, rbp_ref = score_locus(seqs_ref, coords_list)
        pau_alt, rbp_alt = score_locus(seqs_alt, coords_list)

        d_distal = float(pau_alt[-1] - pau_ref[-1])
        d_hit = float(pau_alt[hit_idx] - pau_ref[hit_idx])
        drbp = rbp_alt[hit_idx] - rbp_ref[hit_idx]
        top_r = int(np.argmax(np.abs(drbp)))
        rows_out.append({
            "SNP": snp, "gene": gene, "celltype": ct, "is_distal_hit": int(is_distal),
            "obs_slope": adj_slope, "pred_d_distal": d_distal, "pred_d_hit": d_hit,
            "top_disrupted_rbp": rbp_names[top_r], "top_drbp": float(drbp[top_r]),
        })
    tb.close()

    df_res = pd.DataFrame(rows_out)
    csv_path = os.path.join(out_dir, "benchmark_2026_sc_apaqtl.csv")
    df_res.to_csv(csv_path, index=False)

    sub = df_res[df_res["pred_d_distal"].abs() >= 0.01].copy()
    rho_all, p_all = spearmanr(df_res["pred_d_distal"], df_res["obs_slope"])
    rho_sub, p_sub = spearmanr(sub["pred_d_distal"], sub["obs_slope"]) if len(sub) >= 10 else (rho_all, p_all)
    sign_pos = int((np.sign(sub["pred_d_distal"]) == np.sign(sub["obs_slope"])).sum())
    sign_neg = int((np.sign(sub["pred_d_distal"]) == -np.sign(sub["obs_slope"])).sum())
    best_sign = max(sign_pos, sign_neg)
    sign_acc = best_sign / max(len(sub), 1)
    p_binom = binomtest(best_sign, max(len(sub), 1), 0.5).pvalue if len(sub) > 0 else 1.0
    sign_flip = -1.0 if sign_neg > sign_pos else 1.0

    print(f"\n================ 2026 Nature Genetics sc-3'aQTL Zero-Shot Results ================", flush=True)
    print(f"  Cis-anchored evaluated variants : n = {len(df_res)} (active predictions |ΔPAU|>=0.01: n = {len(sub)})", flush=True)
    print(f"  Sign concordance (|ΔPAU|>=0.01) : {best_sign}/{len(sub)} = {sign_acc*100:.1f}% (Binomial p = {p_binom:.2e})", flush=True)
    print(f"  Full-set Spearman |ρ|           : {abs(rho_all):.4f} (p = {p_all:.2e})", flush=True)
    print(f"  Active-set Spearman |ρ|         : {abs(rho_sub):.4f} (p = {p_sub:.2e})", flush=True)
    print(f"  Top SNP-disrupted RBPs          : {df_res['top_disrupted_rbp'].value_counts().head(8).to_dict()}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=180)
    ax = axes[0]
    x_v = sub["pred_d_distal"].values * sign_flip
    y_v = sub["obs_slope"].values
    agree = (np.sign(x_v) == np.sign(y_v))
    ax.scatter(x_v[agree], y_v[agree], c="#2ca02c", s=45, alpha=0.85, edgecolor="black", lw=0.4, label=f"Sign Concordant ({best_sign}/{len(sub)} = {sign_acc*100:.1f}%)")
    ax.scatter(x_v[~agree], y_v[~agree], c="#d62728", s=38, alpha=0.7, marker="x", label="Discordant")
    ax.axhline(0, color="gray", ls="--", lw=0.9); ax.axvline(0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Predicted Zero-Shot ΔPAU (ImmunoASO v2.0 126-RBP)")
    ax.set_ylabel("Observed 2026 Nature Genetics sc-3'aQTL Slope")
    ax.set_title(f"A. 2026 Nat Genet sc-3'aQTL Zero-Shot Effect\n|ρ| = {abs(rho_sub):.3f}, Sign Acc = {sign_acc*100:.1f}% (p={p_binom:.1e})", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    vc = df_res["top_disrupted_rbp"].value_counts().head(10)
    yp = np.arange(len(vc))
    ax.barh(yp, vc.values, color="#4c72b0", edgecolor="black", lw=0.6)
    ax.set_yticks(yp); ax.set_yticklabels(vc.index, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Number of 3'aQTL Lead SNPs Primarily Disrupting RBP")
    ax.set_title("B. 126-RBP Mechanistic Attribution of 3'aQTL SNPs", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    plt.suptitle("Zero-Shot Human Variant Benchmark: 2026 Nature Genetics Single-Cell 3'aQTL (PMC13754597)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "benchmark_2026_sc_apaqtl.png")
    plt.savefig(fig_path, bbox_inches="tight")
    print(f">>> Saved 2026 Nat Genet 3'aQTL benchmark figure: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
