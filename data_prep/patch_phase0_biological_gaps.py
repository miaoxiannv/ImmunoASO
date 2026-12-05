#!/usr/bin/env python3
"""
Phase 0 Biological Integrity Patch (Bio-1, Bio-2, Bio-4)
========================================================
Fixes the three biological/data-curation gaps identified in the top-journal red-team audit:
  1. [Bio-1 / Pillar 3] Recovers the missing core CPA machinery from TREND-DB (`NUDT21`/CFIm25,
     `CPSF7`/CFIm59, `CPSF1`, `CPSF2`, `CPSF3`, `CPSF3L`, `CPSF4`, `FIP1L1`, `CSTF1`, `CSTF3`)
     and `CPSF7` from LABRAT HepG2/K562 (strict Tandem 3'UTR + |dpsi| >= 0.05), preserving
     full compatibility with the 126 ENCODE eCLIP RBPs via `in_encode_126_eclip` &
     `is_core_cpa_machinery` flags.
  2. [Bio-4 / Pillar 2A] Rebuilds PolyASite 2.0 tissue PAU matrix excluding ALL all-zero upstream
     libraries (`col_sum == 0`) from the tissue mean denominator (eliminating the 50% TPM dilution
     in `Memory_B_cells` and `GC_B_cells`), using STRICT gene-bounded multi-PAS loci (0% cross-gene
     5-kb chimeric merging), and tagging `Myeloma_CD138` explicitly as a malignant plasma-cell proxy.
  3. [Bio-2 / Pillar 4] Annotates every entry in `literature_apa_aso_benchmark.csv` with its exact
     RNA 3'-end processing mechanism (`tandem_3utr_redirection`, `intronic_pas_splicing_competition`,
     `lncrna_rnasep_triple_helix_readthrough`, `single_pas_silencing_degradation`, or `control`)
     and corresponding `modeling_head_type` so Phase 2/4 never applies a naive tandem 2-PAS softmax
     to RNase-P-processed NEAT1_2, intronic IGHG1/TOP2A, or single-PAS DUX4.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import torch

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "causal_v2" / "raw"
OUT_V2 = ROOT / "data" / "causal_v2"
P2_DIR = OUT_V2 / "pillar2_multitissue"
P3_DIR = OUT_V2 / "pillar3_rbp_kd"
V10_CKPT = ROOT / "checkpoints" / "v2_production" / "immunoaso_v10_1_causal_apa_fp16.pt"

TRAIN_CHROMS = {f"chr{i}" for i in range(1, 18)}
VAL_CHROMS = {"chr18", "chr19"}
TEST_CHROMS = {"chr20", "chr21", "chr22"}
ALL_AUTO = TRAIN_CHROMS | VAL_CHROMS | TEST_CHROMS

CORE_CPA_ALL = {
    "NUDT21", "CPSF6", "CPSF7",
    "CPSF1", "CPSF2", "CPSF3", "CPSF3L", "CPSF4", "FIP1L1",
    "CSTF1", "CSTF2", "CSTF2T", "CSTF3",
    "PABPN1",
}


def chrom_to_split(ch: str) -> str | None:
    if not ch.startswith("chr"):
        ch = "chr" + ch
    if ch in TRAIN_CHROMS:
        return "train"
    if ch in VAL_CHROMS:
        return "val"
    if ch in TEST_CHROMS:
        return "test"
    return None


def normalize_polyasite_tissue(raw_name: str) -> str:
    s = raw_name.strip()
    low = s.lower()
    mapping = {
        "hela": "HeLa", "hela cells": "HeLa",
        "hek293": "HEK293", "hek293 cells": "HEK293", "293t": "HEK293",
        "brain": "Brain", "maqc brain": "Brain",
        "cerebellum": "Cerebellum", "liver": "Liver", "kidney": "Kidney",
        "testis": "Testis", "muscle": "Skeletal_Muscle", "skeletal muscle": "Skeletal_Muscle",
        "mcf7": "MCF7", "mcf-7": "MCF7", "mcf10a": "MCF10A", "mcf-10a": "MCF10A",
        "esc": "ESC", "undifferentiated human embryonic stem cell": "ESC", "embryonic stem cells (h9)": "ESC",
        "ksr differentiated human embryonic stem cell": "ESC_KSR_diff",
        "chir diifferentiated human embryonic stem cell": "ESC_CHIR_diff",
        "b cells cd5+ cd19+": "B_cells_CD5_CD19",
        "myeloma cells cd138+": "Myeloma_CD138",
        "naiveb cells cd19+ cd27-": "Naive_B_cells",
        "memoryb cells cd19+ cd27+": "Memory_B_cells",
        "germinal center b cells cd19+ cd38+": "GC_B_cells",
        "plasma cells cd138+": "Plasma_cells",
        "t cells cd3+": "T_cells_CD3",
        "native b cells": "Native_B_cells",
        "b-lcl cells": "B_LCL",
        "spleen": "Spleen", "lymph node": "Lymph_Node", "thymus": "Thymus",
        "k562": "K562", "nsc": "NSC", "ln229 cells": "LN229", "lncap": "LNCaP", "mewo": "MeWo",
        "rko colon cancer cell": "RKO", "htr8": "HTR8", "jeg3": "JEG3",
        "breast": "Breast", "ovary": "Ovary", "heart": "Heart", "lung": "Lung",
        "placenta": "Placenta", "pancreas": "Pancreas", "stomach": "Stomach",
        "adipose": "Adipose", "thyroid": "Thyroid", "prostate": "Prostate",
        "uterus": "Uterus", "bladder": "Bladder", "cervix": "Cervix",
        "small intestine": "Small_Intestine", "pituitary": "Pituitary",
        "mda-mb-231": "MDA_MB_231", "huh7": "Huh7", "imr90": "IMR90", "ntera2": "NTERA2",
        "neuroendocrine tumor": "Neuroendocrine_Tumor",
        "uhr": "UHR", "maqc uhr": "UHR",
    }
    return mapping.get(low, re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_"))


def load_gencode_index():
    attrs_p = RAW_DIR / "wgEncodeGencodeAttrsV46.txt.gz"
    basic_p = RAW_DIR / "wgEncodeGencodeBasicV46.txt.gz"
    tx_to_gene = {}
    with gzip.open(attrs_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5:
                tx_to_gene[c[4].strip()] = (c[0].split(".")[0], c[1].strip())

    gene_agg = {}
    gene_3ss = defaultdict(set)
    with gzip.open(basic_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or c[2] not in ALL_AUTO:
                continue
            tx, ch, sd, s, e, sym_fb = c[1], c[2], c[3], int(c[4]), int(c[5]), c[12]
            ensg, sym = tx_to_gene.get(tx, ("", sym_fb))
            if not ensg:
                continue
            exs = [int(x) for x in c[9].rstrip(",").split(",") if x]
            exe = [int(x) for x in c[10].rstrip(",").split(",") if x]
            if exs:
                gene_3ss[ensg].add(exs[-1] if sd == "+" else exe[0])
            if ensg not in gene_agg:
                gene_agg[ensg] = [ch, sd, s, e, sym]
            elif gene_agg[ensg][0] == ch and gene_agg[ensg][1] == sd:
                gene_agg[ensg][2] = min(gene_agg[ensg][2], s)
                gene_agg[ensg][3] = max(gene_agg[ensg][3], e)

    ensg_info, sym_to_ensg = {}, {}
    spans_by_cs = defaultdict(list)
    for eg, (ch, sd, s, e, sym) in gene_agg.items():
        ensg_info[eg] = {"ensg": eg, "symbol": sym, "chrom": ch, "strand": sd, "start": s, "end": e, "split": chrom_to_split(ch)}
        su = sym.upper()
        if su not in sym_to_ensg or (e - s) > (ensg_info[sym_to_ensg[su]]["end"] - ensg_info[sym_to_ensg[su]]["start"]):
            sym_to_ensg[su] = eg
        spans_by_cs[(ch, sd)].append((s, e, eg, sym))
    for k in spans_by_cs:
        spans_by_cs[k].sort(key=lambda x: x[0])
    starts_by_cs = {k: [x[0] for x in v] for k, v in spans_by_cs.items()}
    strict_tandem = {g for g, ss in gene_3ss.items() if len(ss) == 1}
    return ensg_info, sym_to_ensg, spans_by_cs, starts_by_cs, strict_tandem


def fix_pillar2_polyasite_v2(ensg_info, spans_by_cs, starts_by_cs) -> dict:
    """Fix Bio-4: drop all-zero libraries from denominator + gene-bounded loci + explicit malignant proxy label."""
    print("\n=== [Bio-4] Rebuilding PolyASite 2.0 v2 (Zero-Library Fix + Gene-Bounded Loci) ===", flush=True)
    ps_path = RAW_DIR / "atlas.clusters.2.0.GRCh38.96.tsv.gz"

    def lookup_fb(ch, sd, pos):
        gs = spans_by_cs.get((ch, sd))
        if not gs:
            return "", ""
        hi = bisect.bisect_right(starts_by_cs[(ch, sd)], pos)
        best_eg, best_sym, best_span = "", "", 10**12
        for s, e, eg, sym in gs[max(0, hi - 30):min(len(gs), hi + 2)]:
            if s - 1000 <= pos <= e + 1000 and (e - s) < best_span:
                best_eg, best_sym, best_span = eg, sym, (e - s)
        return best_eg, best_sym

    # Pass 1: load TE rows and detect ALL all-zero libraries
    with gzip.open(ps_path, "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        sample_cols = hdr[13:]
        n_libs = len(sample_cols)
        lib_to_tissue = [normalize_polyasite_tissue(c.split("|")[2] if len(c.split("|")) >= 3 else c) for c in sample_cols]

        raw_records = []
        lib_col_sums = np.zeros(n_libs, dtype=np.float64)
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 14 or c[9] != "TE":
                continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in ALL_AUTO:
                continue
            pooled_tpm = float(c[4])
            if pooled_tpm < 0.05:
                continue
            vals = np.array([float(x) for x in c[13:]], dtype=np.float32)
            lib_col_sums += vals
            raw_gids = [t.split(".")[0].strip() for t in c[11].split("|") if t.strip() and t.strip() != "NA"]
            raw_gnames = [t.strip() for t in c[10].split("|") if t.strip() and t.strip() != "NA"]
            raw_records.append((ch, c[5], int(c[6]), pooled_tpm, raw_gids, raw_gnames, vals))

    zero_lib_indices = np.flatnonzero(lib_col_sums <= 0.0)
    zero_libs_dropped = [sample_cols[i] for i in zero_lib_indices]
    active_mask = lib_col_sums > 0.0
    print(f"  Detected & excluded {len(zero_libs_dropped)} ALL-ZERO upstream libraries: {zero_libs_dropped}", flush=True)

    # Build tissue aggregation matrix STRICTLY over active (non-zero) libraries!
    active_tissues = sorted({lib_to_tissue[i] for i in range(n_libs) if active_mask[i]})
    t_to_idx = {t: i for i, t in enumerate(active_tissues)}
    active_counts = Counter(lib_to_tissue[i] for i in range(n_libs) if active_mask[i])
    M_agg = np.zeros((n_libs, len(active_tissues)), dtype=np.float32)
    for li in range(n_libs):
        if active_mask[li]:
            ti = t_to_idx[lib_to_tissue[li]]
            M_agg[li, ti] = 1.0 / active_counts[lib_to_tissue[li]]

    # Group strictly by (ch, sd, ensg) -> ZERO cross-gene merging
    sites_by_gene = defaultdict(list)
    for ch, sd, rep, pooled_tpm, raw_gids, raw_gnames, vals in raw_records:
        t_tpms = vals @ M_agg
        if not raw_gids:
            eg, sym = lookup_fb(ch, sd, rep)
            if not eg:
                continue
            raw_gids = [eg]
            raw_gnames = [sym] if sym else []
        for idx_g, eg in enumerate(raw_gids):
            sym = raw_gnames[idx_g] if idx_g < len(raw_gnames) else (ensg_info[eg]["symbol"] if eg in ensg_info else "")
            sites_by_gene[(ch, sd, eg)].append((rep, pooled_tpm, sym, t_tpms))

    catalog_rows, tissue_rows = [], []
    for (ch, sd, eg), sites in sorted(sites_by_gene.items()):
        # Deduplicate identical rep coords (keep max pooled_tpm)
        by_rep = {}
        for it in sites:
            if it[0] not in by_rep or it[1] > by_rep[it[0]][1]:
                by_rep[it[0]] = it
        uniq = sorted(by_rep.values(), key=lambda x: x[0])
        if len(uniq) < 2:
            continue
        loci, cur = [], [uniq[0]]
        for it in uniq[1:]:
            if it[0] - cur[-1][0] <= 15000:
                cur.append(it)
            else:
                if len(cur) >= 2:
                    loci.append(cur)
                cur = [it]
        if len(cur) >= 2:
            loci.append(cur)

        split = chrom_to_split(ch)
        for loc in loci:
            tot_pooled = sum(x[1] for x in loc)
            if tot_pooled < 2.0:
                continue
            loc_tx = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            if len(loc_tx) > 16:
                top16 = sorted(loc_tx, key=lambda x: -x[1])[:16]
                loc_tx = sorted(top16, key=lambda x: x[0], reverse=(sd == "-"))
            coords = [x[0] for x in loc_tx]
            utr_span = abs(coords[-1] - coords[0])
            sym = Counter([x[2] for x in loc_tx if x[2]]).most_common(1)[0][0] if any(x[2] for x in loc_tx) else ""
            locus_id = f"{ch}:{sd}:{eg}:{coords[0]}-{coords[-1]}"
            pooled_vec = np.array([x[1] for x in loc_tx], dtype=np.float64)
            pooled_pau = pooled_vec / pooled_vec.sum()
            rel_pos = np.array([abs(c_ - coords[0]) / max(utr_span, 1) for c_ in coords], dtype=np.float64)
            pooled_wui = float(np.dot(pooled_pau, rel_pos))

            catalog_rows.append({
                "locus_id": locus_id, "ensg": eg, "gene_symbol": sym, "chrom": ch, "strand": sd, "split": split,
                "n_pas": len(loc_tx), "utr_span_bp": int(utr_span), "log1p_utr_span": float(math.log1p(utr_span)),
                "pooled_total_tpm": float(tot_pooled), "log1p_tpm": float(math.log1p(tot_pooled)),
                "proximal_coord": int(coords[0]), "distal_coord": int(coords[-1]),
                "pas_coords_json": json.dumps(coords),
                "pooled_pau_json": json.dumps([round(float(v), 5) for v in pooled_pau]),
                "pooled_wui": round(pooled_wui, 5),
                "pooled_prox_pau": round(float(pooled_pau[0]), 5),
                "pooled_dist_pau": round(float(pooled_pau[-1]), 5),
            })

            mat_t = np.stack([x[3] for x in loc_tx], axis=0)
            t_sums = mat_t.sum(axis=0)
            for ti in np.flatnonzero(t_sums >= 2.0):
                tname = active_tissues[ti]
                pau_t = mat_t[:, ti] / t_sums[ti]
                bio_cls = (
                    "malignant_plasma_cell_proxy_CD138_myeloma" if tname == "Myeloma_CD138"
                    else ("primary_normal_B_lineage" if tname in {"Naive_B_cells", "GC_B_cells", "Memory_B_cells", "B_cells_CD5_CD19", "Native_B_cells"}
                          else ("ebv_transformed_B_cell_line" if tname == "B_LCL" else "other_tissue_or_cell_line"))
                )
                tissue_rows.append({
                    "locus_id": locus_id, "ensg": eg, "gene_symbol": sym, "chrom": ch, "split": split,
                    "tissue": tname, "tissue_biological_class": bio_cls,
                    "tissue_tpm": float(t_sums[ti]), "prox_pau": float(pau_t[0]), "dist_pau": float(pau_t[-1]),
                    "wui": float(np.dot(pau_t, rel_pos)),
                    "pau_vec_json": json.dumps([round(float(v), 4) for v in pau_t]),
                })

    df_cat = pd.DataFrame(catalog_rows)
    df_tis = pd.DataFrame(tissue_rows)
    df_cat.to_parquet(P2_DIR / "polyasite2_gene_pas_catalog_v2.parquet", index=False)
    df_tis.to_parquet(P2_DIR / "polyasite2_tissue_pau_v2.parquet", index=False)

    # Compare Memory_B_cells & GC_B_cells locus recovery before vs after fixing all-zero libraries!
    df_old = pd.read_parquet(P2_DIR / "polyasite2_tissue_pau.parquet", columns=["tissue", "locus_id"])
    b_recovery = {}
    for t in ["Naive_B_cells", "GC_B_cells", "Memory_B_cells", "Myeloma_CD138", "T_cells_CD3"]:
        n_old = int((df_old["tissue"] == t).sum())
        n_new = int((df_tis["tissue"] == t).sum())
        b_recovery[t] = {"old_loci": n_old, "new_v2_loci": n_new, "delta": n_new - n_old, "active_replicates": int(active_counts.get(t, 0))}
        print(f"  {t:<18s}: old={n_old:5d} -> v2={n_new:5d} (delta={n_new-n_old:+5d}, active_reps={active_counts.get(t, 0)})", flush=True)

    return {
        "zero_libraries_excluded": zero_libs_dropped,
        "v2_single_gene_loci": int(len(df_cat)),
        "v2_locus_tissue_rows": int(len(df_tis)),
        "b_lineage_locus_recovery": b_recovery,
        "myeloma_label_policy": "Explicitly segregated as `malignant_plasma_cell_proxy_CD138_myeloma`; never conflated with healthy primary Plasma_cells.",
    }


def fix_pillar3_core_cpa_recovery(ensg_info, sym_to_ensg, strict_tandem) -> dict:
    """Fix Bio-1: Recover NUDT21 (CFIm25), CPSF7 (CFIm59), CPSF1-4, FIP1L1, CSTF1/3 in TREND-DB + CPSF7 in LABRAT."""
    print("\n=== [Bio-1] Recovering Complete Core CPA Machinery in Pillar 3 (NUDT21/CPSF7/CPSF1-4/FIP1L1/CSTF1/3) ===", flush=True)
    rbp_126 = list(torch.load(V10_CKPT, map_location="cpu", weights_only=False)["rbp_names"])
    rbp_126_idx = {r.upper(): i for i, r in enumerate(rbp_126)}

    ps_cat = pd.read_parquet(P2_DIR / "polyasite2_gene_pas_catalog_v2.parquet")
    ps_dom = ps_cat[ps_cat["ensg"] != ""].sort_values("pooled_total_tpm", ascending=False).drop_duplicates("ensg")
    cov_by_ensg = ps_dom.set_index("ensg")[["locus_id", "log1p_tpm", "log1p_utr_span", "n_pas"]].to_dict("index")

    # 1. TREND-DB v2: Union of 24 ENCODE-126 RBPs + ALL 14 Core CPA subunits!
    res = pyreadr.read_r(str(RAW_DIR / "trendseq.RData"))
    kd_df, pp_df, pd_df = res["KDmat0"], res["pValPmat"], res["pValDmat"]
    target_cols = sorted(
        [str(c).strip() for c in kd_df.columns if (str(c).strip().upper() in rbp_126_idx) or (str(c).strip().upper() in CORE_CPA_ALL)],
        key=lambda x: x.upper(),
    )

    tr_rows = []
    cpa_bio_audit = {}
    for rbp_col in target_cols:
        r_u = rbp_col.upper()
        in_126 = r_u in rbp_126_idx
        r_idx = rbp_126_idx.get(r_u, -1)
        is_cpa = r_u in CORE_CPA_ALL
        si_s = pd.to_numeric(kd_df[rbp_col], errors="coerce")
        ps_s = pd.to_numeric(pp_df[rbp_col], errors="coerce")
        pl_s = pd.to_numeric(pd_df[rbp_col], errors="coerce")
        n_sig_total = int((((ps_s < 0.05) | (pl_s < 0.05)) & si_s.notna() & (si_s != 0)).sum())
        is_primary = is_cpa or (n_sig_total >= 40)

        for gene_sym, si_v, ps_v, pl_v in zip(kd_df.index, si_s.values, ps_s.values, pl_s.values):
            ensg = sym_to_ensg.get(str(gene_sym).strip().upper(), "")
            if not ensg:
                continue
            info = ensg_info[ensg]
            if info["split"] is None:
                continue
            is_sig = bool(((not np.isnan(ps_v) and ps_v < 0.05) or (not np.isnan(pl_v) and pl_v < 0.05)) and (not np.isnan(si_v) and si_v != 0.0))
            signed_len = float(-si_v) if not np.isnan(si_v) else 0.0
            direction = 0 if not is_sig else (1 if signed_len > 0 else -1)
            cov = cov_by_ensg.get(ensg, {})
            tr_rows.append({
                "source": "TREND-DB", "cell_line": "BE2C", "rbp": r_u,
                "rbp_idx_126": int(r_idx), "in_encode_126_eclip": bool(in_126),
                "is_core_cpa_machinery": bool(is_cpa), "is_primary": bool(is_primary),
                "ensg": ensg, "gene_symbol": info["symbol"], "chrom": info["chrom"], "split": info["split"],
                "is_affected": int(is_sig), "signed_lengthening": signed_len, "direction": int(direction),
                "raw_si": float(si_v) if not np.isnan(si_v) else np.nan,
                "p_short": float(ps_v) if not np.isnan(ps_v) else np.nan,
                "p_long": float(pl_v) if not np.isnan(pl_v) else np.nan,
                "locus_id": cov.get("locus_id", ""),
                "log1p_tpm": cov.get("log1p_tpm", np.nan),
                "log1p_utr_span": cov.get("log1p_utr_span", np.nan),
                "n_pas": cov.get("n_pas", np.nan),
            })

    df_tr_v2 = pd.DataFrame(tr_rows)
    df_tr_v2.to_parquet(P3_DIR / "trenddb_kd_canonical_v2.parquet", index=False)
    df_cpa = df_tr_v2[df_tr_v2["is_core_cpa_machinery"]].reset_index(drop=True)
    df_cpa.to_parquet(P3_DIR / "trenddb_core_cpa_complete.parquet", index=False)

    for r_u in sorted(CORE_CPA_ALL):
        g = df_cpa[(df_cpa["rbp"] == r_u) & (df_cpa["is_affected"] == 1)]
        if len(g):
            pct_s = round(float((g["direction"] == -1).mean() * 100), 1)
            cpa_bio_audit[r_u] = {"n_affected": int(len(g)), "pct_shortening": pct_s, "in_encode_126": bool(r_u in rbp_126_idx)}
            print(f"  TREND-DB Core CPA {r_u:<8s}: n_affected={len(g):4d} | shortening={pct_s:5.1f}% | in_encode_126={r_u in rbp_126_idx}", flush=True)

    # 2. LABRAT v2: append CPSF7 (strict Tandem + |dpsi| >= 0.05) to cleaned strict-tandem table
    df_lb_old = pd.read_parquet(P3_DIR / "labrat_tandem_cleaned_dpsi05.parquet")
    ps_te_ensgs = set(ps_cat["ensg"].dropna().unique()) - {""}
    strict_tandem_te = strict_tandem & ps_te_ensgs
    extra_lb = []
    for fn, cell in [("LABRAT_12864_2021_7781_MOESM5_ESM.xlsx", "HepG2"), ("LABRAT_12864_2021_7781_MOESM6_ESM.xlsx", "K562")]:
        df_x = pd.read_excel(RAW_DIR / fn, na_values=["NA", "      NA", "       NA", "        NA", "         NA"])
        gene_ids = df_x["Gene"].astype(str).str.split(".").str[0].tolist()
        for col in df_x.columns[1:]:
            r_u = str(col).split("_")[0].upper()
            if r_u in CORE_CPA_ALL and r_u not in rbp_126_idx:
                vals = pd.to_numeric(df_x[col], errors="coerce").values
                for gi, ensg in enumerate(gene_ids):
                    if ensg not in strict_tandem_te:
                        continue
                    info = ensg_info.get(ensg)
                    if not info or info["split"] is None:
                        continue
                    v = vals[gi]
                    is_aff = bool(not np.isnan(v) and abs(v) >= 0.05)
                    signed_len = float(v) if is_aff else 0.0
                    direction = 0 if not is_aff else (1 if signed_len > 0 else -1)
                    cov = cov_by_ensg.get(ensg, {})
                    extra_lb.append({
                        "source": f"LABRAT_{cell}", "cell_line": cell, "rbp": r_u,
                        "rbp_idx_126": -1, "ensg": ensg, "gene_symbol": info["symbol"],
                        "chrom": info["chrom"], "split": info["split"],
                        "is_affected": int(is_aff), "signed_lengthening": signed_len,
                        "direction": int(direction), "raw_dpsi": float(v) if not np.isnan(v) else np.nan,
                        "locus_id": cov.get("locus_id", ""), "log1p_tpm": cov.get("log1p_tpm", np.nan),
                        "log1p_utr_span": cov.get("log1p_utr_span", np.nan), "n_pas": cov.get("n_pas", np.nan),
                        "gene_apa_class": "strict_tandem_only",
                    })
    df_lb_v2 = pd.concat([df_lb_old, pd.DataFrame(extra_lb)], ignore_index=True) if extra_lb else df_lb_old.copy()
    df_lb_v2["in_encode_126_eclip"] = df_lb_v2["rbp_idx_126"] >= 0
    df_lb_v2["is_core_cpa_machinery"] = df_lb_v2["rbp"].isin(CORE_CPA_ALL)
    df_lb_v2.to_parquet(P3_DIR / "labrat_tandem_cleaned_dpsi05_v2.parquet", index=False)
    print(f"  LABRAT v2 strict-tandem: added {len(extra_lb):,} CPSF7 pairs -> total {df_lb_v2['rbp'].nunique()} RBPs, {int(df_lb_v2['is_affected'].sum()):,} affected (|dpsi|>=0.05)", flush=True)

    return {
        "trenddb_v2_rbps": int(df_tr_v2["rbp"].nunique()),
        "recovered_core_cpa_subunits": sorted(CORE_CPA_ALL - set(rbp_126_idx.keys())),
        "core_cpa_biological_direction_audit": cpa_bio_audit,
        "labrat_v2_rbps": int(df_lb_v2["rbp"].nunique()),
        "labrat_v2_affected_dpsi05": int(df_lb_v2["is_affected"].sum()),
    }


def fix_pillar4_mechanism_stratification() -> dict:
    """Fix Bio-2: Stratify Pillar 4 wet-lab APA-ASO benchmark into 4 distinct molecular mechanisms."""
    print("\n=== [Bio-2] Stratifying Pillar 4 Wet-Lab APA-ASO Benchmark by RNA 3'-End Mechanism ===", flush=True)
    p4_path = OUT_V2 / "literature_apa_aso_benchmark.csv"
    df = pd.read_csv(p4_path)

    mech_map = {
        "SELE": ("tandem_3utr_redirection", "multi_pas_wui_competition"),
        "AKT2": ("tandem_3utr_redirection", "multi_pas_wui_competition"),
        "MATR3": ("tandem_3utr_redirection", "multi_pas_wui_competition"),
        "RALA": ("tandem_3utr_redirection", "multi_pas_wui_competition"),
        "SEC63": ("tandem_3utr_redirection", "multi_pas_wui_competition"),
        "NEO1": ("tandem_3utr_redirection", "multi_pas_wui_competition"),
        "IGHG1": ("intronic_pas_splicing_competition", "ipa_vs_5ss_splicing_competition"),
        "TOP2A": ("intronic_pas_splicing_competition", "ipa_vs_5ss_splicing_competition"),
        "NEAT1": ("lncrna_rnasep_triple_helix_readthrough", "single_ppas_blockade_readthrough_1_minus_p"),
        "DUX4": ("single_pas_silencing_degradation", "single_pas_silencing_delta_fcis"),
    }

    mech_cls, head_cls = [], []
    for _, r in df.iterrows():
        if str(r["mechanism"]) in ("mismatch_control", "nontargeting_control"):
            mech_cls.append("negative_control")
            head_cls.append("negative_control")
        else:
            mc, hc = mech_map[str(r["target_gene"]).upper()]
            mech_cls.append(mc)
            head_cls.append(hc)

    df["apa_mechanism_class"] = mech_cls
    df["modeling_head_type"] = head_cls
    df.to_csv(p4_path, index=False)
    counts = df["apa_mechanism_class"].value_counts().to_dict()
    print(f"  Updated {p4_path.name} ({len(df)} entries) -> mechanism classes: {counts}", flush=True)
    return {"total_entries": int(len(df)), "by_apa_mechanism_class": {str(k): int(v) for k, v in counts.items()}}


def main():
    t0 = time.time()
    ensg_info, sym_to_ensg, spans_by_cs, starts_by_cs, strict_tandem = load_gencode_index()
    r_p2 = fix_pillar2_polyasite_v2(ensg_info, spans_by_cs, starts_by_cs)
    r_p3 = fix_pillar3_core_cpa_recovery(ensg_info, sym_to_ensg, strict_tandem)
    r_p4 = fix_pillar4_mechanism_stratification()

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "bio4_polyasite2_v2": r_p2,
        "bio1_pillar3_core_cpa_recovery": r_p3,
        "bio2_pillar4_mechanism_stratification": r_p4,
    }
    (OUT_V2 / "phase0_bio_integrity_patch_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL PHASE 0 BIOLOGICAL INTEGRITY PATCHES COMPLETED IN {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
