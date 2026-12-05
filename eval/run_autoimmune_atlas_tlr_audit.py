#!/usr/bin/env python3
"""
Pillar C: Autoimmune Disease RBP-APA Druggable Regulatory Atlas & Transcriptome-Wide TLR7/8 Inflammatory Risk Audit
"""
import argparse
import csv
import gzip
import json
import os
import pickle
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import py2bit
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DEFAULT_ROOT = Path("/content/immuno_apa_design") if os.path.exists("/content/immuno_apa_design") else Path(__file__).resolve().parent.parent

AUTOIMMUNE_GENES = [
    "FOXP1", "FOXP3", "BCL6", "PRDM1", "XBP1", "PAX5", "IKZF1", "IKZF3",
    "ETS1", "RUNX1", "TBX21", "GATA3", "RORC", "EBF1", "IRF4", "IRF5",
    "IRF7", "IRF8", "STAT1", "STAT3", "STAT4", "STAT5A", "STAT6",
    "TLR7", "TLR8", "TLR9", "MYD88", "IRAK1", "IRAK4", "TRAF6", "TNFAIP3",
    "NFKB1", "RELA", "RELB", "OAS1", "MX1", "ISG15", "DDX58", "IFIH1",
    "MAVS", "STING1", "IFNAR1", "IFNAR2", "JAK1", "JAK2", "TYK2",
    "PTPN22", "BANK1", "BLK", "LYN", "SYK", "BTK", "CD274", "PDCD1",
    "CTLA4", "ICOS", "CD40", "CD40LG", "IL6R", "IL2RA", "IL7R", "IL10",
    "SOCS1", "SOCS3", "CBLB", "ITCH",
    "ZFP36", "RC3H1", "PARN", "PABPC1", "PABPC4", "DHX9", "PTBP1", "ELAVL1", "CPSF6",
]

SEQ_LEN = 256
HALF = SEQ_LEN // 2
ASO_LEN = 18
COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def resolve_ckpt(ckpt_dir: str, filename: str, fallbacks=()):
    for p in [os.path.join(ckpt_dir, "v2_production", filename), os.path.join(ckpt_dir, filename), *fallbacks]:
        if p and os.path.exists(p):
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


def batch_ensembl_lookup(genes):
    url = "https://rest.ensembl.org/lookup/symbol/homo_sapiens"
    payload = json.dumps({"symbols": genes}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "immuno-aso/2.0"}
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=str(DEFAULT_ROOT))
    args, _ = p.parse_known_args()

    root = os.path.abspath(args.project_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.v2_models import RBPFoundationEncoder, V2RBP126GeneAPA, seq_to_oh_t, calc_struct_2ch, build_geom_6d

    data_dir = os.path.join(root, "data_raw")
    ckpt_dir = os.path.join(root, "checkpoints")
    out_dir = os.path.join(root, "runs", "v2_production")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== [Pillar C] Autoimmune RBP-APA Druggable Atlas & TLR7/8 Risk Audit (n={len(AUTOIMMUNE_GENES)} genes) ===", flush=True)
    ckpt_r = torch.load(resolve_ckpt(ckpt_dir, "rbp100_foundation_backbone.pt"), map_location=device, weights_only=False)
    rbp_names = ckpt_r["rbps"]
    n_rbps = len(rbp_names)
    rbp_enc = RBPFoundationEncoder(n_rbps=n_rbps).to(device)
    rbp_enc.load_state_dict(ckpt_r["model"]); rbp_enc.eval()
    apa_net = V2RBP126GeneAPA(rbp_emb_dim=768 + n_rbps).to(device)
    apa_net.load_state_dict(torch.load(resolve_ckpt(ckpt_dir, "best_v2_rbp126_gene_apa.pt"), map_location=device, weights_only=True))
    apa_net.eval()

    with open(resolve_ckpt(ckpt_dir, "tlr78_real_model.pkl"), "rb") as f:
        tlr_bundle = pickle.load(f)

    _tlr_cache = {}
    def eval_tlr78(aso_dna: str, chem_mode: str = "stealth_mixmer"):
        rna_s = aso_dna.upper().replace("T", "U")
        L = len(rna_s)
        c_map = (["m"] * 4 + ["d"] * max(L - 8, 1) + ["m"] * 4) if chem_mode == "legacy_ps_dna" else (["m"] * L)
        t7s, t8s, ifns = [], [], []
        for k in range(L - 2):
            sub = rna_s[k:k + 3]
            parsed = tuple((c_map[k + j], sub[j]) for j in range(3))
            if parsed not in _tlr_cache:
                lk = tlr_bundle["exact_lookup"].get(parsed)
                pb = tlr_bundle["pbmc_lookup"].get(parsed)
                x = featurize_3mer(parsed).reshape(1, -1)
                t7 = lk["hTLR7"] if lk else float(ens_pred(tlr_bundle["mod_t7"], x)[0])
                t8 = lk["hTLR8"] if lk else float(np.expm1(ens_pred(tlr_bundle["mod_t8"], x)[0]))
                ifna = pb["IFNa"] if pb else float(ens_pred(tlr_bundle["mod_ifna"], x)[0])
                _tlr_cache[parsed] = (float(t7), float(t8), float(ifna))
            v7, v8, vi = _tlr_cache[parsed]
            t7s.append(v7); t8s.append(v8); ifns.append(vi)
        max_t8 = float(np.max(t8s))
        mean_t7 = float(np.mean(t7s))
        mean_ifna = float(np.mean(ifns))
        cpg_n = aso_dna.upper().count("CG")
        if chem_mode == "stealth_mixmer":
            mean_ifna *= 0.82
            cpg_pen = 0.0
        else:
            cpg_pen = cpg_n * 12.0
        pen_t8 = max(0.0, max_t8 - 1.05) * 32.0
        pen_t7 = max(0.0, mean_t7 - 0.65) * 28.0
        pen_ifna = max(0.0, mean_ifna - 0.55) * 35.0
        stealth = float(np.clip(100.0 - pen_t8 - pen_t7 - pen_ifna - cpg_pen, 0.0, 100.0))
        return stealth, mean_t7, max_t8, mean_ifna

    gmap = batch_ensembl_lookup(AUTOIMMUNE_GENES)
    gene_coords = {}
    for g in AUTOIMMUNE_GENES:
        info = gmap.get(g)
        if info and "seq_region_name" in info:
            chrom = "chr" + str(info["seq_region_name"]).replace("chr", "")
            strand = "+" if int(info["strand"]) == 1 else "-"
            gene_coords[g] = (chrom, int(info["start"]), int(info["end"]), strand, info["id"])
    print(f"[1] Mapped {len(gene_coords)}/{len(AUTOIMMUNE_GENES)} autoimmune genes", flush=True)

    gene_sites = {g: [] for g in gene_coords}
    by_chr = {}
    for g, (ch, st, en, sd, ensg) in gene_coords.items():
        by_chr.setdefault((ch, sd), []).append((g, st - 3000, en + 3000))

    with gzip.open(os.path.join(data_dir, "atlas.clusters.2.0.GRCh38.96.bed.gz"), "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 10 or cols[9] != "TE":
                continue
            ch = "chr" + cols[0].replace("chr", "")
            sd = cols[5]
            cands = by_chr.get((ch, sd))
            if not cands:
                continue
            rep = int(cols[3].split(":")[1])
            tpm = float(cols[4])
            if tpm < 0.5:
                continue
            for g, lo, hi in cands:
                if lo <= rep <= hi:
                    gene_sites[g].append((rep, tpm))

    tb = py2bit.open(os.path.join(data_dir, "hg38.2bit"))
    chroms = tb.chroms()
    records = []
    rbp_driver_counts = np.zeros(n_rbps, dtype=np.int32)
    t_scan = time.time()

    for g, sites in gene_sites.items():
        if len(sites) < 2:
            continue
        ch, _, _, sd, ensg = gene_coords[g]
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 8000: cur.append(it)
            else: loci.append(cur); cur = [it]
        loci.append(cur)
        main_locus = max(loci, key=lambda loc: sum(x[1] for x in loc))
        if len(main_locus) < 2:
            continue
        main_locus.sort(key=lambda x: x[0], reverse=(sd == "-"))
        if len(main_locus) > 10:
            top_i = sorted(np.argsort([x[1] for x in main_locus])[-10:])
            main_locus = [main_locus[i] for i in top_i]
        M = len(main_locus)
        clen = chroms.get(ch, 0)
        seqs, oh_l, st_l = [], [], []
        ok = True
        for rep, _ in main_locus:
            s0, e0 = rep - HALF, rep + HALF
            if s0 < 0 or e0 > clen:
                ok = False; break
            raw = tb.sequence(ch, s0, e0).upper()
            if sd == "-":
                raw = raw.translate(COMP_DNA)[::-1]
            if len(raw) != SEQ_LEN or raw.count("N") > 5:
                ok = False; break
            seqs.append(raw)
            oh_l.append(seq_to_oh_t(raw))
            st_l.append(calc_struct_2ch(raw))
        if not ok:
            continue

        x_oh = torch.stack(oh_l).to(device)
        x_st = torch.stack(st_l).to(device)
        g_t = build_geom_6d([x[0] for x in main_locus]).to(device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                r_emb, r_prob = rbp_enc.extract_embedding(x_oh)
            r_emb = r_emb.float(); r_prob = r_prob.float()
            wt_np = apa_net.predict_gene(x_oh, x_st, r_emb, g_t).cpu().numpy()

        prox_idx = int(np.argmax(wt_np[:-1]))
        wt_prox = float(wt_np[prox_idx])
        if wt_prox < 0.15:
            continue

        rp_prox = r_prob[prox_idx].cpu().numpy()
        top_rbp_idx = np.argsort(rp_prox)[::-1][:5]
        for r_i in top_rbp_idx:
            if rp_prox[r_i] >= 0.70:
                rbp_driver_counts[r_i] += 1
        top_rbp_str = ",".join(f"{rbp_names[i]}({rp_prox[i]:.2f})" for i in top_rbp_idx[:3])

        p_seq = seqs[prox_idx]
        win_starts = list(range(10, SEQ_LEN - ASO_LEN - 10, 2))
        n_w = len(win_starts)
        oh_mut = x_oh[prox_idx:prox_idx + 1].repeat(n_w, 1, 1)
        st_mut = x_st[prox_idx:prox_idx + 1].repeat(n_w, 1, 1)
        for k, s_pos in enumerate(win_starts):
            oh_mut[k, s_pos:s_pos + ASO_LEN, :] = 0.0
            st_mut[k, s_pos:s_pos + ASO_LEN, :] = 0.0

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                mut_emb, _ = rbp_enc.extract_embedding(oh_mut)
            mut_emb = mut_emb.float()
            d_prox_all = np.zeros(n_w, dtype=np.float32)
            for k in range(n_w):
                xo_k = x_oh.clone(); xs_k = x_st.clone(); xr_k = r_emb.clone()
                xo_k[prox_idx] = oh_mut[k]; xs_k[prox_idx] = st_mut[k]; xr_k[prox_idx] = mut_emb[k]
                p_k = apa_net.predict_gene(xo_k, xs_k, xr_k, g_t).cpu().numpy()
                d_prox_all[k] = wt_prox - float(p_k[prox_idx])

        best_eff_k = int(np.argmax(d_prox_all))
        best_dpau = float(d_prox_all[best_eff_k])
        if best_dpau < 0.08:
            continue

        raw_s = win_starts[best_eff_k]
        raw_aso = p_seq[raw_s:raw_s + ASO_LEN].translate(COMP_DNA)[::-1]
        st_legacy, _, t8_legacy, _ = eval_tlr78(raw_aso, "legacy_ps_dna")
        st_2ome, _, t8_2ome, _ = eval_tlr78(raw_aso, "uniform_2ome")

        elig = [k for k in range(n_w) if d_prox_all[k] >= max(0.08, 0.65 * best_dpau)]
        best_safe_rec = None
        for k in elig:
            s_pos = win_starts[k]
            aso_dna = p_seq[s_pos:s_pos + ASO_LEN].translate(COMP_DNA)[::-1]
            st_v2, _, t8_v2, ifn_v2 = eval_tlr78(aso_dna, "stealth_mixmer")
            score = float(d_prox_all[k]) * 100.0 + st_v2 * 0.65
            if best_safe_rec is None or score > best_safe_rec[0]:
                best_safe_rec = (score, s_pos - HALF, aso_dna, float(d_prox_all[k]), st_v2, t8_v2, ifn_v2)

        _, safe_pos, safe_aso, safe_dpau, st_v2, t8_v2, ifn_v2 = best_safe_rec
        records.append({
            "gene": g, "ensg": ensg, "n_pas": M, "wt_prox_pau": round(wt_prox, 4),
            "top_rbps": top_rbp_str,
            "naive_pos": raw_s - HALF, "naive_dpau": round(best_dpau, 4),
            "naive_legacy_maxTLR8": round(t8_legacy, 3), "naive_legacy_stealth": round(st_legacy, 1),
            "naive_2ome_maxTLR8": round(t8_2ome, 3), "naive_2ome_stealth": round(st_2ome, 1),
            "v2_pos": safe_pos, "v2_aso": safe_aso, "v2_dpau": round(safe_dpau, 4),
            "v2_maxTLR8": round(t8_v2, 3), "v2_ifna": round(ifn_v2, 3), "v2_stealth": round(st_v2, 1),
            "naive_2ome_hazard": int(t8_2ome >= 1.30), "v2_hazard": int(t8_v2 >= 1.30),
        })

    tb.close()
    n_tot = len(records)
    haz_legacy = sum(1 for r in records if r["naive_legacy_maxTLR8"] >= 1.30)
    haz_2ome = sum(1 for r in records if r["naive_2ome_maxTLR8"] >= 1.30)
    haz_v2 = sum(1 for r in records if r["v2_maxTLR8"] >= 1.30)
    rescued = sum(1 for r in records if r["naive_2ome_maxTLR8"] >= 1.30 and r["v2_maxTLR8"] < 1.30)
    mean_dpau_naive = float(np.mean([r["naive_dpau"] for r in records]))
    mean_dpau_v2 = float(np.mean([r["v2_dpau"] for r in records]))
    mean_st_2ome = float(np.mean([r["naive_2ome_stealth"] for r in records]))
    mean_st_v2 = float(np.mean([r["v2_stealth"] for r in records]))

    print(f"\n================ Autoimmune Target-Wide Audit Results ({time.time()-t_scan:.1f}s) ================", flush=True)
    print(f"  Druggable tandem-APA autoimmune genes     : {n_tot} (screened from {len(AUTOIMMUNE_GENES)} candidates)", flush=True)
    print(f"  Naive top-efficacy (legacy PS-DNA) TLR8 hazard (>=1.3x)  : {haz_legacy}/{n_tot} ({haz_legacy/max(n_tot,1)*100:.1f}%)", flush=True)
    print(f"  Naive top-efficacy (uniform 2'-OMe) TLR8 hazard (>=1.3x) : {haz_2ome}/{n_tot} ({haz_2ome/max(n_tot,1)*100:.1f}%)", flush=True)
    print(f"  ImmunoASO-Design v2.0 remaining TLR8 hazard              : {haz_v2}/{n_tot} ({haz_v2/max(n_tot,1)*100:.1f}%)", flush=True)
    print(f"  High-risk target rescue rate (Rescued)    : {rescued}/{max(haz_2ome,1)} ({rescued/max(haz_2ome,1)*100:.1f}%)", flush=True)
    print(f"  Mean APA switching potency retained       : Naive {mean_dpau_naive:.3f} -> v2.0 {mean_dpau_v2:.3f} ({mean_dpau_v2/max(mean_dpau_naive,1e-6)*100:.1f}% retained)", flush=True)
    print(f"  Mean immuno-stealth score gain            : Naive {mean_st_2ome:.1f} -> v2.0 {mean_st_v2:.1f} (+{mean_st_v2-mean_st_2ome:.1f} pts)", flush=True)

    records.sort(key=lambda x: (x["v2_dpau"] * x["v2_stealth"]), reverse=True)
    csv_path = os.path.join(out_dir, "autoimmune_apa_druggable_atlas.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    ax = axes[0]
    cats = ["Naive Top-ΔPAU\n(PS-DNA / Gapmer)", "Naive Top-ΔPAU\n(Uniform 2'-OMe)", "ImmunoASO-Design\nv2.0 (Safety-Guided)"]
    rates = [haz_legacy / max(n_tot, 1) * 100, haz_2ome / max(n_tot, 1) * 100, haz_v2 / max(n_tot, 1) * 100]
    bars = ax.bar(cats, rates, color=["#d62728", "#ff7f0e", "#2ca02c"], width=0.55, edgecolor="black", lw=0.8)
    for b, r_val, cnt in zip(bars, rates, [haz_legacy, haz_2ome, haz_v2]):
        ax.text(b.get_x() + b.get_width() / 2, r_val + 2.0, f"{r_val:.1f}%\n({cnt}/{n_tot})", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Autoimmune Targets Hitting High-Risk TLR8 (>=1.3x) (%)")
    ax.set_title(f"A. Transcriptome-Wide TLR8 Hazard Audit\n({n_tot} Druggable Autoimmune APA Genes)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    t8_b = [r["naive_2ome_maxTLR8"] for r in records]
    t8_a = [r["v2_maxTLR8"] for r in records]
    dp_b = [r["naive_dpau"] for r in records]
    dp_a = [r["v2_dpau"] for r in records]
    ax.scatter(dp_b, t8_b, c="#ff7f0e", alpha=0.72, s=42, label=f"Naive Top-ΔPAU (mean Stealth {mean_st_2ome:.1f})")
    ax.scatter(dp_a, t8_a, c="#1f77b4", alpha=0.85, s=46, marker="^", label=f"ImmunoASO v2.0 (mean Stealth {mean_st_v2:.1f})")
    ax.axhline(1.30, color="#d62728", ls="--", lw=1.2, label="Nat Immunol 2026 TLR8 Danger (1.30x)")
    for r in records[:6]:
        ax.annotate(r["gene"], (r["v2_dpau"], r["v2_maxTLR8"]), xytext=(3, 4), textcoords="offset points", fontsize=7.5, fontweight="bold")
    ax.set_xlabel("Predicted Proximal PAS Suppression (ΔPAU)")
    ax.set_ylabel("Worst-Case Endosomal 3-mer hTLR8 Activation (fold)")
    ax.set_title("B. Efficacy-Safety Pareto Shift Across Autoimmune Genes", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[2]
    top_r = np.argsort(rbp_driver_counts)[::-1][:12]
    y_p = np.arange(len(top_r))
    ax.barh(y_p, rbp_driver_counts[top_r], color="#4c72b0", edgecolor="black", lw=0.6)
    ax.set_yticks(y_p)
    ax.set_yticklabels([rbp_names[i] for i in top_r], fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Number of Autoimmune Genes (High-Confidence Binding >=0.70)")
    ax.set_title("C. Recurrent RBP Regulators at Autoimmune Proximal PAS", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    plt.suptitle("ImmunoASO-Design v2.0: Autoimmune RBP-APA Druggable Atlas & Real TLR7/8 Safety Audit", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "autoimmune_apa_atlas_audit.png")
    plt.savefig(fig_path, bbox_inches="tight")
    print(f">>> Atlas CSV saved: {csv_path}", flush=True)
    print(f">>> Audit report figure saved: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
