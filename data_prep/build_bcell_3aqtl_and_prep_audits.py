#!/usr/bin/env python3
"""
Phase 1 Pre-Gate Local Builder & Phase 2/3 Prep Audits:
  1. Primary Human Naive B-Cell 3'aQTL Zero-Shot Benchmark (Nat. Commun. 2023 DICE B_NAIVE)
     with hg19->hg38 LiftOver, hg38.2bit ref verification, PolyASite 2.0 <= 90 bp CSE-70
     alignment, and MANDATORY B-cell Ig (IGH/IGK/IGL) & chr6 MHC/HLA hard filtering.
  2. Primary Human CD4+ T-Cell 3'aQTL Anchor (n=350, exact byte-faithful match to closure audit).
  3. Supplementary EBV-Transformed B-Cell Line (GEUVADIS LCL, n=445 QTD000113 txrev downstream
     + APARENT GEUVADIS homozygous tandem-UTR SNPs), strictly segregated from Primary B.
  4. B vs. T Cross-Lineage Proximal 3'aQTL Overlap Audit.
  5. Local Phase 2/3 Prep Audits:
     - 5.1 LABRAT HepG2/K562 anomaly diagnosis (ALE vs. strict single-last-exon Tandem 3'UTR
           via GENCODE v46 + |dpsi| >= 0.05 cleaned table export).
     - 5.2 Permanent Pillar 4 gene-level zero-leakage exclusion manifest.
     - 5.3 Phase 2 B-cell differentiation dynamic axis audit (including all-zero library catch).
"""

import bisect
import gzip
import io
import json
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import twobitreader
except ImportError:
    twobitreader = None
try:
    from pyliftover import LiftOver
except ImportError:
    LiftOver = None

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "causal_v2" / "raw"
OUT_V2 = ROOT / "data" / "causal_v2"
NC_DIR = ROOT / "data" / "public_benchmarks" / "natcomm2023_immune_3aqtl"
B_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl"
HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
CHAIN_GZ = RAW_DIR / "hg19ToHg38.over.chain.gz"

B_DIR.mkdir(parents=True, exist_ok=True)

ALL_AUTO = {f"chr{i}" for i in range(1, 23)}
PRIMARY_CHROMS = ALL_AUTO | {"chrX", "chrY"}
MHC_CHR = "chr6"
MHC_START_HG38 = 28_510_120
MHC_END_HG38 = 33_480_577
IG_GENE_RE = re.compile(r"^IG[HKL]", re.I)

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}
MAX_PAS = 16
SEQ_LEN = 16384
HALF = SEQ_LEN // 2


def rc(s: str) -> str:
    return s.upper().translate(COMP_DNA)[::-1]


def is_ig_gene(sym: str) -> bool:
    return bool(IG_GENE_RE.match(str(sym).strip()))


def is_mhc_hla(ch: str, pos_1based: int) -> bool:
    return (ch == MHC_CHR) and (MHC_START_HG38 <= pos_1based <= MHC_END_HG38)


def extract_cse70_window(raw_seq: str, cs_bp: int) -> str:
    """Exact match to eval/benchmark_v10_1_final_closure.py::extract_aparent2_cse70_window."""
    L = len(raw_seq)
    up_s, up_e = max(0, cs_bp - 45), max(0, cs_bp - 5)
    best_sc, best_pos = 0.0, None
    for p in range(up_s, max(up_s, up_e - 5)):
        sc = PAS_HEXAMERS.get(raw_seq[p:p + 6], 0.0)
        if sc > best_sc or (sc > 0 and sc == best_sc and abs((cs_bp - p) - 21) < abs((cs_bp - best_pos) - 21)):
            best_sc = sc
            best_pos = p
    anchor_70 = best_pos if best_pos is not None else (cs_bp - 20)
    a0 = anchor_70 - 70
    a1 = a0 + 205
    seg = raw_seq[max(0, a0):min(L, a1)]
    if a0 < 0:
        seg = ("N" * (-a0)) + seg
    if a1 > L:
        seg = seg + ("N" * (a1 - L))
    return seg[:205]


def load_polyasite_loci():
    """Cluster PolyASite 2.0 autosomal TE clusters identically to v10.1 closure audit (5-kb window, >=2 PAS)."""
    ps_path = RAW_DIR / "atlas.clusters.2.0.GRCh38.96.tsv.gz"
    by_cs = defaultdict(list)
    with gzip.open(ps_path, "rt", encoding="utf-8", errors="ignore") as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE":
                continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in ALL_AUTO:
                continue
            rep = int(c[6])
            tpm = float(c[4])
            if tpm < 0.05:
                continue
            by_cs[(ch, c[5])].append((rep, tpm))

    loci_by_cs = defaultdict(list)
    loci_mid_by_cs = {}
    for (ch, sd), sites in by_cs.items():
        sites.sort(key=lambda x: x[0])
        cur = [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000:
                cur.append(it)
            else:
                if len(cur) >= 2:
                    loci_by_cs[(ch, sd)].append(cur)
                cur = [it]
        if len(cur) >= 2:
            loci_by_cs[(ch, sd)].append(cur)
        loci_mid_by_cs[(ch, sd)] = [(min(x[0] for x in loc) + max(x[0] for x in loc)) // 2 for loc in loci_by_cs[(ch, sd)]]
    return loci_by_cs, loci_mid_by_cs


def build_natcomm_3aqtl_dataset(
    gz_path: Path,
    cohort_name: str,
    loci_by_cs,
    loci_mid_by_cs,
    lo_hg19_38: LiftOver,
    tb,
    apply_ig_hla_filter: bool,
    max_n: int | None = None,
):
    """Build hg38 CSE-70 zero-shot 3'aQTL benchmark identically to closure audit."""
    best_by_sg = {}
    stats = {
        "cohort": cohort_name,
        "raw_rows": 0,
        "skipped_rsid_only_or_indel": 0,
        "unique_snp_gene_candidates": 0,
        "dropped_non_autosomal": 0,
        "dropped_liftover_failed": 0,
        "dropped_ig_locus": 0,
        "dropped_mhc_hla_chr6": 0,
        "dropped_gt_90bp_from_pas": 0,
        "dropped_ref_allele_mismatch": 0,
        "dropped_window_or_bounds": 0,
        "dropped_zero_cse70_visibility": 0,
        "flipped_ref_alt_sign": 0,
        "final_n": 0,
        "final_unique_genes": 0,
        "final_in_mhc_hla": 0,
        "final_in_ig_locus": 0,
    }

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stats["raw_rows"] += 1
            c = line.rstrip("\n").split("\t")
            if len(c) < 5 or "|" not in c[1]:
                continue
            snp_raw = c[0].strip()
            pid = c[1].split("|")
            if len(pid) < 4 or pid[3] not in ("+", "-"):
                continue
            gene_sym = pid[1].strip()
            ch_from_gene = pid[2].strip()
            sd = pid[3].strip()

            # Support both CD4T format ("chr1_1590521_G_A") and B_NAIVE format ("rs35192046:170584064:A:C")
            if "_" in snp_raw and snp_raw.startswith("chr"):
                st = snp_raw.split("_")
                if len(st) < 4 or not st[1].isdigit():
                    stats["skipped_rsid_only_or_indel"] += 1
                    continue
                ch19, pos19, a1, a2 = st[0], int(st[1]), st[2].upper(), st[3].upper()
            elif ":" in snp_raw:
                st = snp_raw.split(":")
                if len(st) < 4 or not st[1].isdigit():
                    stats["skipped_rsid_only_or_indel"] += 1
                    continue
                ch19, pos19, a1, a2 = ch_from_gene, int(st[1]), st[2].upper(), st[3].upper()
            else:
                stats["skipped_rsid_only_or_indel"] += 1
                continue

            if a1 not in ("A", "C", "G", "T") or a2 not in ("A", "C", "G", "T"):
                stats["skipped_rsid_only_or_indel"] += 1
                continue

            key = (snp_raw, gene_sym)
            try:
                pv = float(c[4])
                beta = float(c[2])
            except ValueError:
                continue
            if key not in best_by_sg or pv < best_by_sg[key]["pval"]:
                best_by_sg[key] = {
                    "snp_raw": snp_raw, "gene": gene_sym, "ch19": ch19, "pos19": pos19,
                    "a1": a1, "a2": a2, "sd": sd, "beta": beta, "pval": pv,
                }

    stats["unique_snp_gene_candidates"] = len(best_by_sg)
    rows = []
    for it in sorted(best_by_sg.values(), key=lambda z: z["pval"]):
        if max_n is not None and len(rows) >= max_n:
            break
        ch = it["ch19"] if it["ch19"].startswith("chr") else ("chr" + it["ch19"])
        if ch not in ALL_AUTO:
            stats["dropped_non_autosomal"] += 1
            continue
        lifted = lo_hg19_38.convert_coordinate(ch, it["pos19"] - 1)
        if not lifted:
            stats["dropped_liftover_failed"] += 1
            continue
        ch38, pos38_0 = lifted[0][0], int(lifted[0][1])
        if ch38 not in ALL_AUTO:
            stats["dropped_non_autosomal"] += 1
            continue
        snp_pos = pos38_0 + 1  # 1-based hg38
        sd = it["sd"]

        # Check Ig & MHC/HLA before PAS matching (so exclusion counts are crystal clear on lifted SNPs!)
        ig_flag = is_ig_gene(it["gene"])
        mhc_flag = is_mhc_hla(ch38, snp_pos)
        if apply_ig_hla_filter:
            if ig_flag:
                stats["dropped_ig_locus"] += 1
                continue
            if mhc_flag:
                stats["dropped_mhc_hla_chr6"] += 1
                continue

        loci = loci_by_cs.get((ch38, sd))
        if not loci:
            stats["dropped_gt_90bp_from_pas"] += 1
            continue
        mids = loci_mid_by_cs[(ch38, sd)]
        idx = bisect.bisect_left(mids, snp_pos)
        best_loc, best_k, best_dist = None, -1, 10**9
        for ci in range(max(0, idx - 2), min(len(loci), idx + 3)):
            loc_s = sorted(loci[ci], key=lambda x: x[0], reverse=(sd == "-"))
            for k, (rep, _) in enumerate(loc_s):
                d = abs(rep - snp_pos)
                if d < best_dist:
                    best_dist = d
                    best_loc = loc_s
                    best_k = k
        if best_loc is None or best_dist > 90:
            stats["dropped_gt_90bp_from_pas"] += 1
            continue
        if len(best_loc) > MAX_PAS:
            top_i = sorted(np.argsort([x[1] for x in best_loc])[-MAX_PAS:])
            if best_k not in top_i:
                stats["dropped_window_or_bounds"] += 1
                continue
            best_k = top_i.index(best_k)
            best_loc = [best_loc[i] for i in top_i]

        clen = len(tb[ch38])
        if snp_pos - 1 < 0 or snp_pos > clen:
            stats["dropped_window_or_bounds"] += 1
            continue
        ref_hg38 = tb[ch38][snp_pos - 1:snp_pos].upper()
        if ref_hg38 == it["a1"]:
            ref_b, alt_b, eff_sign = it["a1"], it["a2"], 1.0
        elif ref_hg38 == it["a2"]:
            ref_b, alt_b, eff_sign = it["a2"], it["a1"], -1.0
            stats["flipped_ref_alt_sign"] += 1
        else:
            stats["dropped_ref_allele_mismatch"] += 1
            continue

        c_min, c_max = min(x[0] for x in best_loc), max(x[0] for x in best_loc)
        if c_max - c_min > SEQ_LEN - 2048:
            stats["dropped_window_or_bounds"] += 1
            continue
        mid = (c_min + c_max) // 2
        s0, e0 = mid - HALF, mid + HALF
        if s0 < 0 or e0 > clen:
            stats["dropped_window_or_bounds"] += 1
            continue
        raw_ref = tb[ch38][s0:e0].upper()
        if len(raw_ref) != SEQ_LEN or raw_ref.count("N") > 200:
            stats["dropped_window_or_bounds"] += 1
            continue
        snp_rel = (snp_pos - 1) - s0
        if not (100 <= snp_rel < SEQ_LEN - 100) or raw_ref[snp_rel] != ref_b:
            stats["dropped_window_or_bounds"] += 1
            continue
        raw_alt = raw_ref[:snp_rel] + alt_b + raw_ref[snp_rel + 1:]
        if sd == "-":
            raw_ref = rc(raw_ref)
            raw_alt = rc(raw_alt)
        pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, SEQ_LEN - 1)) for rep, _ in best_loc]
        w_r = [extract_cse70_window(raw_ref, bp) for bp in pas_bps]
        w_a = [extract_cse70_window(raw_alt, bp) for bp in pas_bps]

        # Enforce zero window-drop: SNP must alter at least one CSE-70 205-nt window!
        n_changed_wins = sum(1 for a_, b_ in zip(w_r, w_a) if a_ != b_)
        if n_changed_wins == 0:
            stats["dropped_zero_cse70_visibility"] += 1
            continue

        canonical_snp_id = f"{ch38}:{snp_pos}:{ref_b}:{alt_b}"
        rows.append({
            "canonical_snp_hg38": canonical_snp_id,
            "snp_raw": it["snp_raw"],
            "gene": it["gene"],
            "chrom": ch38,
            "pos_hg38": int(snp_pos),
            "strand": sd,
            "ref_hg38": ref_b,
            "alt_hg38": alt_b,
            "eff_sign": float(eff_sign),
            "exp_beta": float(it["beta"] * eff_sign),
            "pval": float(it["pval"]),
            "dist_to_nearest_pas": int(best_dist),
            "n_pas": int(len(best_loc)),
            "nearest_pas_idx": int(best_k),
            "n_changed_cse70_wins": int(n_changed_wins),
            "in_mhc_hla": bool(mhc_flag),
            "in_ig_locus": bool(ig_flag),
            "ref_windows_json": json.dumps(w_r),
            "alt_windows_json": json.dumps(w_a),
        })

    df_out = pd.DataFrame(rows)
    stats["final_n"] = int(len(df_out))
    stats["final_unique_genes"] = int(df_out["gene"].nunique()) if len(df_out) else 0
    stats["final_in_mhc_hla"] = int(df_out["in_mhc_hla"].sum()) if len(df_out) else 0
    stats["final_in_ig_locus"] = int(df_out["in_ig_locus"].sum()) if len(df_out) else 0
    return df_out, stats


def build_geuvadis_lcl_benchmarks(loci_by_cs, loci_mid_by_cs, tb):
    """Build EBV-transformed B-cell line (LCL) supplementary benchmarks (strictly segregated from Primary B!)."""
    # A. eQTL Catalogue GEUVADIS LCL (QTD000113, n=445, txrev downstream, GRCh38 native!)
    # Map ENST -> GENCODE v46 3'-end coordinate & gene symbol so we know exact PAS targeted by ENST!
    attrs_p = RAW_DIR / "wgEncodeGencodeAttrsV46.txt.gz"
    basic_p = RAW_DIR / "wgEncodeGencodeBasicV46.txt.gz"
    tx_to_sym = {}
    with gzip.open(attrs_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5:
                tx_to_sym[c[4].split(".")[0]] = (c[0].split(".")[0], c[1].strip())
    tx_3end = {}
    with gzip.open(basic_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or c[2] not in ALL_AUTO:
                continue
            tx = c[1].split(".")[0]
            ch, sd, s, e = c[2], c[3], int(c[4]), int(c[5])
            end3 = e if sd == "+" else s
            ensg, sym = tx_to_sym.get(tx, ("", c[12]))
            tx_3end[tx] = (ch, sd, end3, ensg, sym)

    q_path = B_DIR / "GEUVADIS_LCL_QTD000113.permuted.tsv.gz"
    df_g = pd.read_csv(q_path, sep="\t")
    dn = df_g[(df_g["molecular_trait_object_id"].str.endswith(".downstream")) & (df_g["p_beta"] < 0.05)].copy()
    stats_q = {
        "source": "eQTL Catalogue QTD000113 (GEUVADIS EBV-transformed B-cell line LCL, n=445, txrev downstream, GRCh38)",
        "cell_type_label": "EBV-transformed B-cell line (LCL)",
        "raw_downstream_pbeta_lt_005": int(len(dn)),
        "dropped_ig_locus": 0,
        "dropped_mhc_hla_chr6": 0,
        "dropped_non_snv_or_autosome": 0,
        "dropped_no_gencode_tx_or_pas": 0,
        "dropped_gt_90bp_from_pas": 0,
        "dropped_ref_mismatch_or_bounds": 0,
        "dropped_zero_cse70_visibility": 0,
        "final_n": 0,
        "final_unique_genes": 0,
    }
    rows_q = []
    for _, r in dn.sort_values("pvalue").iterrows():
        parts = str(r["variant"]).split("_")
        if len(parts) != 4:
            stats_q["dropped_non_snv_or_autosome"] += 1
            continue
        ch = parts[0] if parts[0].startswith("chr") else ("chr" + parts[0])
        if ch not in ALL_AUTO:
            stats_q["dropped_non_snv_or_autosome"] += 1
            continue
        pos = int(parts[1])
        a1, a2 = parts[2].upper(), parts[3].upper()
        if a1 not in ("A", "C", "G", "T") or a2 not in ("A", "C", "G", "T"):
            stats_q["dropped_non_snv_or_autosome"] += 1
            continue
        tx_id = str(r["molecular_trait_id"]).split(".")[-1]
        tinfo = tx_3end.get(tx_id)
        if not tinfo or tinfo[0] != ch:
            stats_q["dropped_no_gencode_tx_or_pas"] += 1
            continue
        _, sd, end3, ensg, sym = tinfo

        if is_ig_gene(sym):
            stats_q["dropped_ig_locus"] += 1
            continue
        if is_mhc_hla(ch, pos):
            stats_q["dropped_mhc_hla_chr6"] += 1
            continue

        loci = loci_by_cs.get((ch, sd))
        if not loci:
            stats_q["dropped_no_gencode_tx_or_pas"] += 1
            continue
        mids = loci_mid_by_cs[(ch, sd)]
        idx = bisect.bisect_left(mids, pos)
        best_loc, best_k, best_dist = None, -1, 10**9
        for ci in range(max(0, idx - 2), min(len(loci), idx + 3)):
            loc_s = sorted(loci[ci], key=lambda x: x[0], reverse=(sd == "-"))
            for k, (rep, _) in enumerate(loc_s):
                d = abs(rep - pos)
                if d < best_dist:
                    best_dist = d
                    best_loc = loc_s
                    best_k = k
        if best_loc is None or best_dist > 90:
            stats_q["dropped_gt_90bp_from_pas"] += 1
            continue
        if len(best_loc) > MAX_PAS:
            top_i = sorted(np.argsort([x[1] for x in best_loc])[-MAX_PAS:])
            if best_k not in top_i:
                stats_q["dropped_ref_mismatch_or_bounds"] += 1
                continue
            best_k = top_i.index(best_k)
            best_loc = [best_loc[i] for i in top_i]

        # Match the txrevise ENST 3'-end coordinate to its exact PAS index `tx_pas_k` in best_loc!
        dists_tx = [abs(rep - end3) for rep, _ in best_loc]
        tx_pas_k = int(np.argmin(dists_tx))
        if dists_tx[tx_pas_k] > 500:
            stats_q["dropped_no_gencode_tx_or_pas"] += 1
            continue

        clen = len(tb[ch])
        ref_hg38 = tb[ch][pos - 1:pos].upper()
        if ref_hg38 == a1:
            ref_b, alt_b, eff_sign = a1, a2, 1.0
        elif ref_hg38 == a2:
            ref_b, alt_b, eff_sign = a2, a1, -1.0
        else:
            stats_q["dropped_ref_mismatch_or_bounds"] += 1
            continue

        c_min, c_max = min(x[0] for x in best_loc), max(x[0] for x in best_loc)
        if c_max - c_min > SEQ_LEN - 2048:
            stats_q["dropped_ref_mismatch_or_bounds"] += 1
            continue
        mid = (c_min + c_max) // 2
        s0, e0 = mid - HALF, mid + HALF
        if s0 < 0 or e0 > clen:
            stats_q["dropped_ref_mismatch_or_bounds"] += 1
            continue
        raw_ref = tb[ch][s0:e0].upper()
        snp_rel = (pos - 1) - s0
        if len(raw_ref) != SEQ_LEN or not (100 <= snp_rel < SEQ_LEN - 100) or raw_ref[snp_rel] != ref_b:
            stats_q["dropped_ref_mismatch_or_bounds"] += 1
            continue
        raw_alt = raw_ref[:snp_rel] + alt_b + raw_ref[snp_rel + 1:]
        if sd == "-":
            raw_ref = rc(raw_ref)
            raw_alt = rc(raw_alt)
        pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, SEQ_LEN - 1)) for rep, _ in best_loc]
        w_r = [extract_cse70_window(raw_ref, bp) for bp in pas_bps]
        w_a = [extract_cse70_window(raw_alt, bp) for bp in pas_bps]
        if sum(1 for x_, y_ in zip(w_r, w_a) if x_ != y_) == 0:
            stats_q["dropped_zero_cse70_visibility"] += 1
            continue

        rows_q.append({
            "canonical_snp_hg38": f"{ch}:{pos}:{ref_b}:{alt_b}",
            "snp_raw": str(r["variant"]),
            "gene": sym,
            "ensg": ensg,
            "tx_id": tx_id,
            "chrom": ch,
            "pos_hg38": int(pos),
            "strand": sd,
            "ref_hg38": ref_b,
            "alt_hg38": alt_b,
            "eff_sign": float(eff_sign),
            "exp_beta_tx_usage": float(r["beta"] * eff_sign),  # positive = alt increases usage of PAS `tx_pas_k`
            "pval": float(r["pvalue"]),
            "p_beta": float(r["p_beta"]),
            "dist_to_nearest_pas": int(best_dist),
            "n_pas": int(len(best_loc)),
            "nearest_pas_idx": int(best_k),
            "tx_pas_idx": int(tx_pas_k),
            "ref_windows_json": json.dumps(w_r),
            "alt_windows_json": json.dumps(w_a),
        })

    df_q = pd.DataFrame(rows_q)
    stats_q["final_n"] = int(len(df_q))
    stats_q["final_unique_genes"] = int(df_q["gene"].nunique()) if len(df_q) else 0

    # B. Also extract APARENT official GEUVADIS LCL homozygous tandem-UTR APA SNPs (n=82) from aparent_data.tar.gz!
    geuv_rows = []
    stats_g82 = {
        "source": "APARENT Zenodo geuvadis_processed_data (GEUVADIS EBV-transformed B-cell line LCL, n=462, tandem 3'UTR homozygous SNPs)",
        "cell_type_label": "EBV-transformed B-cell line (LCL)",
        "raw_rows": 0,
        "dropped_mhc_hla_or_non_auto": 0,
        "final_n": 0,
    }
    with tarfile.open(RAW_DIR / "aparent_data.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if "geuvadis_processed_data.tar.gz" in m.name:
                b = tf.extractfile(m).read()
                with tarfile.open(fileobj=io.BytesIO(b), mode="r:gz") as itf:
                    gdf = pd.read_csv(itf.extractfile("APA_Tandem_UTR_GEUV_With_Id_Sorted.csv"), sep="\t")
                stats_g82["raw_rows"] = int(len(gdf))
                for _, r in gdf.iterrows():
                    sid = str(r["snp_id"])
                    # Format: chr10-:102034280-102034680:102034458/SNP/A/G
                    ch_part = sid.split(":")[0]
                    ch = ch_part.rstrip("+-")
                    if ch not in ALL_AUTO:
                        stats_g82["dropped_mhc_hla_or_non_auto"] += 1
                        continue
                    # Extract 205-nt CSE-70 window from the 400-nt ref_seq / var_seq (PAS cleavage site is centered at index 200)
                    rseq = str(r["ref_seq"]).upper()
                    vseq = str(r["var_seq"]).upper()
                    if len(rseq) < 205 or len(rseq) != len(vseq):
                        continue
                    cs_bp = len(rseq) // 2
                    wr = extract_cse70_window(rseq, cs_bp)
                    wa = extract_cse70_window(vseq, cs_bp)
                    if wr == wa:
                        continue
                    geuv_rows.append({
                        "snp_id": sid,
                        "chrom": ch,
                        "isoform": str(r["isoform"]),
                        "ref_seq_205": wr,
                        "var_seq_205": wa,
                        "ref_ratio": float(r["ref_ratio"]),
                        "var_ratio": float(r["var_ratio"]),
                        "diff_ratio": float(r["diff"]),
                        "diff_logodds": float(r["diff_logodds"]),
                        "ref_samples": int(r["ref_samples"]),
                        "var_samples": int(r["var_samples"]),
                    })
                break
    df_g82 = pd.DataFrame(geuv_rows)
    stats_g82["final_n"] = int(len(df_g82))
    return df_q, stats_q, df_g82, stats_g82


def build_zero_leakage_exclusions(
    attrs_p: Path | None = None,
    basic_p: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    """
    Build permanent Pillar 4 gene-level zero-leakage exclusion manifest from GENCODE v46.
    Primary chromosomes (chr1..chr22, chrX, chrY) take strict precedence for canonical ENSG
    selection, and ALL primary + alt-contig ENSGs for every Pillar 4 gene symbol are recorded
    in `excluded_ensgs_all` (including primary autosomal DUX4/IGHG1/IGHG2/IGHG3 and both MATR3 ENSGs).
    """
    attrs_p = attrs_p or (RAW_DIR / "wgEncodeGencodeAttrsV46.txt.gz")
    basic_p = basic_p or (RAW_DIR / "wgEncodeGencodeBasicV46.txt.gz")
    out_dir = out_dir or OUT_V2

    primary_p4_genes = ["SELE", "NEAT1", "DUX4", "AKT2", "TOP2A", "IGHG1", "IGHG2", "IGHG3"]
    conserved_p4_genes = ["MATR3", "RALA", "SEC63", "NEO1"]
    all_p4_symbols = primary_p4_genes + conserved_p4_genes
    p4_set = {g.upper() for g in all_p4_symbols}

    tx_to_ensg: dict[str, str] = {}
    sym_to_all_ensgs: dict[str, set[str]] = defaultdict(set)
    with gzip.open(attrs_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5:
                ensg = c[0].split(".")[0]
                sym = c[1].strip().upper()
                tx = c[4].strip()
                tx_to_ensg[tx] = ensg
                if sym in p4_set:
                    sym_to_all_ensgs[sym].add(ensg)

    ensg_chroms: dict[str, set[str]] = defaultdict(set)
    with gzip.open(basic_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13:
                continue
            tx, ch = c[1].strip(), c[2].strip()
            ensg = tx_to_ensg.get(tx)
            if ensg:
                ensg_chroms[ensg].add(ch)

    def _resolve_gene(g: str) -> dict:
        all_ensgs = sorted(sym_to_all_ensgs.get(g.upper(), set()))
        primary_ensgs = sorted(
            eg for eg in all_ensgs if any(ch in PRIMARY_CHROMS for ch in ensg_chroms.get(eg, set()))
        )
        alt_ensgs = sorted(eg for eg in all_ensgs if eg not in primary_ensgs)
        canonical = primary_ensgs[0] if primary_ensgs else (all_ensgs[0] if all_ensgs else "")
        return {
            "gene_symbol": g,
            "ensg": canonical,
            "primary_ensgs": primary_ensgs,
            "alt_contig_ensgs": alt_ensgs,
            "all_ensgs": all_ensgs,
        }

    primary_entries = [_resolve_gene(g) for g in primary_p4_genes]
    conserved_entries = [_resolve_gene(g) for g in conserved_p4_genes]
    all_entries = primary_entries + conserved_entries
    excluded_primary_ensgs = sorted({eg for e in all_entries for eg in e["primary_ensgs"]})
    excluded_all_ensgs = sorted({eg for e in all_entries for eg in e["all_ensgs"]})

    excl = {
        "policy": "Permanent gene-level exclusion from ALL Phase 2/3 endogenous training/validation loops (zero leakage into Phase 4 wet-lab APA-ASO blind test).",
        "primary_human_pillar4_genes": primary_entries,
        "conserved_c2c12_pillar4_genes_also_flagged": conserved_entries,
        "excluded_gene_symbols_all": all_p4_symbols,
        "excluded_primary_ensgs_all": excluded_primary_ensgs,
        "excluded_ensgs_all": excluded_all_ensgs,
    }
    (out_dir / "zero_leakage_exclusions.json").write_text(json.dumps(excl, indent=2), encoding="utf-8")
    p0_path = out_dir / "phase0_audit_report.json"
    if p0_path.exists():
        p0 = json.loads(p0_path.read_text(encoding="utf-8"))
        p0["zero_leakage_pillar4_exclusions"] = excl
        p0_path.write_text(json.dumps(p0, indent=2, ensure_ascii=False), encoding="utf-8")
    return excl


def run_section5_prep_audits():
    """Run Section 5.1 (LABRAT strict Tandem vs ALE cleaning), 5.2 (Pillar 4 exclusion lock), 5.3 (B-cell axis)."""
    # ------------------------------------------------------------------
    # 5.1 LABRAT Strict Tandem 3'UTR vs. ALE Diagnosis via GENCODE v46
    # ------------------------------------------------------------------
    attrs_p = RAW_DIR / "wgEncodeGencodeAttrsV46.txt.gz"
    basic_p = RAW_DIR / "wgEncodeGencodeBasicV46.txt.gz"
    tx_to_ensg = {}
    ensg_to_sym = {}
    with gzip.open(attrs_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5:
                ensg = c[0].split(".")[0]
                tx_to_ensg[c[4].strip()] = ensg
                ensg_to_sym[ensg] = c[1].strip()

    # For each gene, collect distinct terminal exon 3'-splice acceptor coordinates across protein-coding/basic transcripts
    gene_last_exon_3ss = defaultdict(set)
    with gzip.open(basic_p, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or c[2] not in ALL_AUTO:
                continue
            tx, sd = c[1], c[3]
            ensg = tx_to_ensg.get(tx)
            if not ensg:
                continue
            ex_starts = [int(x) for x in c[9].rstrip(",").split(",") if x]
            ex_ends = [int(x) for x in c[10].rstrip(",").split(",") if x]
            if not ex_starts:
                continue
            # Terminal exon is last exon for '+' (3'ss = ex_starts[-1]), first exon for '-' (3'ss = ex_ends[0])
            last_3ss = ex_starts[-1] if sd == "+" else ex_ends[0]
            gene_last_exon_3ss[ensg].add(last_3ss)

    # A gene is STRICT TANDEM-ONLY if all annotated basic transcripts share 1 single terminal exon 3'SS (no ALE!)
    # AND it has >=2 TE PAS in PolyASite 2.0!
    ps_cat = pd.read_parquet(OUT_V2 / "pillar2_multitissue" / "polyasite2_gene_pas_catalog.parquet")
    ps_te_ensgs = set(ps_cat["ensg"].dropna().unique()) - {""}
    single_last_exon_ensgs = {g for g, s in gene_last_exon_3ss.items() if len(s) == 1}
    multi_last_exon_ale_ensgs = {g for g, s in gene_last_exon_3ss.items() if len(s) >= 2}
    strict_tandem_only = ps_te_ensgs & single_last_exon_ensgs

    df_lb = pd.read_parquet(OUT_V2 / "pillar3_rbp_kd" / "labrat_encode_kd_canonical.parquet")
    df_lb["gene_apa_class"] = np.where(
        df_lb["ensg"].isin(strict_tandem_only), "strict_tandem_only",
        np.where(df_lb["ensg"].isin(ps_te_ensgs & multi_last_exon_ale_ensgs), "mixed_tandem_plus_ALE", "non_TE_or_pure_ALE")
    )

    labrat_diag = {
        "root_cause_findings": {
            "raw_threshold_in_moesm5_6": "FDR < 0.05 with NO minimum |dpsi| cutoff (min |dpsi| = 0.00000; 45.8% of HepG2 and 51.8% of K562 calls have |dpsi| < 0.05), inflating overall significant rate to 19.8%.",
            "ale_contamination_breakdown_genes": {
                cell: {
                    k: int(df_lb[(df_lb["cell_line"] == cell) & (df_lb["gene_apa_class"] == k)]["ensg"].nunique())
                    for k in ("strict_tandem_only", "mixed_tandem_plus_ALE", "non_TE_or_pure_ALE")
                }
                for cell in ("HepG2", "K562")
            },
        },
        "key_rbps_breakdown": {},
    }

    for cell in ("HepG2", "K562"):
        sub = df_lb[df_lb["cell_line"] == cell]
        labrat_diag["key_rbps_breakdown"][cell] = {}
        for rbp in ["CPSF6", "CSTF2", "CSTF2T", "PABPN1", "KHSRP"]:
            g = sub[(sub["rbp"] == rbp) & (sub["is_affected"] == 1)]
            if len(g) == 0:
                continue
            def _st(d):
                return {"n": int(len(d)), "pct_short": round(float((d["direction"] == -1).mean() * 100), 1) if len(d) else None}
            g_st = g[g["gene_apa_class"] == "strict_tandem_only"]
            g_mx = g[g["gene_apa_class"] == "mixed_tandem_plus_ALE"]
            g_al = g[g["gene_apa_class"] == "non_TE_or_pure_ALE"]
            g_st_05 = g_st[g_st["raw_dpsi"].abs() >= 0.05]
            g_st_10 = g_st[g_st["raw_dpsi"].abs() >= 0.10]
            g_te_05 = g[g["ensg"].isin(ps_te_ensgs) & (g["raw_dpsi"].abs() >= 0.05)]
            labrat_diag["key_rbps_breakdown"][cell][rbp] = {
                "raw_all": _st(g),
                "strict_tandem_only": _st(g_st),
                "mixed_tandem_plus_ALE": _st(g_mx),
                "non_TE_or_pure_ALE": _st(g_al),
                "strict_tandem_dpsi_ge_005": _st(g_st_05),
                "strict_tandem_dpsi_ge_010": _st(g_st_10),
                "all_TE_dpsi_ge_005": _st(g_te_05),
            }

    # Export cleaned strict-Tandem + |dpsi|>=0.05 LABRAT table (re-labeling |dpsi|<0.05 as unaffected=0)
    df_lb_clean = df_lb[df_lb["gene_apa_class"] == "strict_tandem_only"].copy()
    weak_mask = (df_lb_clean["is_affected"] == 1) & (df_lb_clean["raw_dpsi"].abs() < 0.05)
    df_lb_clean.loc[weak_mask, "is_affected"] = 0
    df_lb_clean.loc[weak_mask, "direction"] = 0
    df_lb_clean.loc[weak_mask, "signed_lengthening"] = 0.0
    df_lb_clean.to_parquet(OUT_V2 / "pillar3_rbp_kd" / "labrat_tandem_cleaned_dpsi05.parquet", index=False)

    labrat_diag["cleaned_strict_tandem_dpsi05_summary"] = {
        "output_file": "data/causal_v2/pillar3_rbp_kd/labrat_tandem_cleaned_dpsi05.parquet",
        "n_unique_rbps": int(df_lb_clean["rbp"].nunique()),
        "n_unique_genes": int(df_lb_clean["ensg"].nunique()),
        "total_pairs": int(len(df_lb_clean)),
        "affected_pairs_dpsi_ge_005": int(df_lb_clean["is_affected"].sum()),
        "effective_sig_rate_pct": round(float(df_lb_clean["is_affected"].mean() * 100), 2),
        "by_split": {
            sp_: {
                "pairs": int((df_lb_clean["split"] == sp_).sum()),
                "affected": int(((df_lb_clean["split"] == sp_) & (df_lb_clean["is_affected"] == 1)).sum()),
            }
            for sp_ in ("train", "val", "test")
        },
    }

    # ------------------------------------------------------------------
    # 5.2 Permanent Pillar 4 Gene-Level Zero-Leakage Exclusion Lock
    # ------------------------------------------------------------------
    excl = build_zero_leakage_exclusions(attrs_p=attrs_p, basic_p=basic_p, out_dir=OUT_V2)
    # Also attach LABRAT strict tandem audit to phase0_audit_report.json
    p0_path = OUT_V2 / "phase0_audit_report.json"
    if p0_path.exists():
        p0 = json.loads(p0_path.read_text(encoding="utf-8"))
        p0["zero_leakage_pillar4_exclusions"] = excl
        p0["labrat_strict_tandem_audit"] = labrat_diag
        p0_path.write_text(json.dumps(p0, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5.3 Phase 2 B-Cell Differentiation Dynamic Axis Pre-Audit
    # ------------------------------------------------------------------
    ps_tis = pd.read_parquet(OUT_V2 / "pillar2_multitissue" / "polyasite2_tissue_pau.parquet")
    ps_piv = ps_tis.pivot_table(index=["locus_id", "ensg", "gene_symbol", "chrom", "split"], columns="tissue", values="wui").reset_index()
    b_axis = {
        "polyasite2_upstream_zero_library_finding": {
            "Plasma_cells_CD138_GSM3028283_GSM3028284": "ALL-ZERO (0 non-zero TE clusters in upstream PolyASite 2.0 TSV); replaced in trajectory by CD138+ Myeloma_CD138 (15 active libraries, 2,510 loci).",
            "single_zero_replicates_noted": ["GSM3028280 (MemoryB rep2 = all-zero)", "GSM3028281 (GC_B rep1 = all-zero) — Phase 2 loader should average only non-zero replicates!"],
        },
        "polyasite2_contrasts": {},
        "natcomm2023_immune_contrasts": {},
    }
    for tA, tB in [
        ("Naive_B_cells", "GC_B_cells"),
        ("Naive_B_cells", "Memory_B_cells"),
        ("Naive_B_cells", "Myeloma_CD138"),
        ("Memory_B_cells", "Myeloma_CD138"),
        ("B_cells_CD5_CD19", "Myeloma_CD138"),
        ("Naive_B_cells", "T_cells_CD3"),
        ("Brain", "Naive_B_cells"),
    ]:
        if tA in ps_piv.columns and tB in ps_piv.columns:
            sub = ps_piv[[tA, tB, "split"]].dropna()
            dv = (sub[tA] - sub[tB]).abs()
            sub_te = sub[sub["split"] == "test"]
            dv_te = (sub_te[tA] - sub_te[tB]).abs()
            b_axis["polyasite2_contrasts"][f"{tA}_vs_{tB}"] = {
                "all_n": int(len(sub)), "all_ge_010": int((dv >= 0.10).sum()),
                "chr20_22_n": int(len(sub_te)), "chr20_22_ge_010": int((dv_te >= 0.10).sum()),
                "chr20_22_ge_005": int((dv_te >= 0.05).sum()),
            }

    df_im = pd.read_parquet(OUT_V2 / "pillar2_multitissue" / "natcomm2023_immune_dynamic_pdui.parquet")
    for col, nm in [("delta_cd4_vs_bnaive", "Naive_CD4T_vs_Naive_B"), ("delta_cd4_stim_vs_naive", "CD4T_Stim_vs_Naive")]:
        all_v = df_im[col].dropna().abs()
        te_v = df_im.loc[df_im["split"] == "test", col].dropna().abs()
        b_axis["natcomm2023_immune_contrasts"][nm] = {
            "all_valid": int(len(all_v)), "all_ge_010": int((all_v >= 0.10).sum()),
            "chr20_22_valid": int(len(te_v)), "chr20_22_ge_010": int((te_v >= 0.10).sum()),
            "chr20_22_ge_005": int((te_v >= 0.05).sum()),
        }
    return labrat_diag, excl, b_axis


def main():
    t0 = time.time()
    print("=== [Build B-Cell 3'aQTL Zero-Shot Benchmarks + Phase 2/3 Prep Audits] ===", flush=True)
    loci_by_cs, loci_mid_by_cs = load_polyasite_loci()
    lo_hg19_38 = LiftOver(str(CHAIN_GZ))
    tb = twobitreader.TwoBitFile(str(HG38_2BIT))

    # 1. Primary Human Naive B Cells (B_NAIVE, DICE, Nat. Commun. 2023) — WITH mandatory Ig & MHC/HLA QC!
    df_b, st_b = build_natcomm_3aqtl_dataset(
        NC_DIR / "B_NAIVE.cis_3aQTL_FDR0.05.txt.gz", "Primary_Naive_B_DICE_NatComm2023",
        loci_by_cs, loci_mid_by_cs, lo_hg19_38, tb, apply_ig_hla_filter=True, max_n=None,
    )
    df_b.to_parquet(B_DIR / "primary_naive_b_3aqtl_hg38_qc.parquet", index=False)
    print(f"  [Primary Naive B (Ig/HLA filtered)] final_n={st_b['final_n']} ({st_b['final_unique_genes']} genes) | removed_Ig={st_b['dropped_ig_locus']}, removed_MHC={st_b['dropped_mhc_hla_chr6']}", flush=True)

    # 2. Primary Human CD4+ T Cells (CD4T-cells, Nat. Commun. 2023) — Exact locked n=350 Gate-1 anchor!
    df_t, st_t = build_natcomm_3aqtl_dataset(
        NC_DIR / "CD4T-cells.cis_3aQTL_FDR0.05.txt.gz", "Primary_CD4T_NatComm2023_n350_anchor",
        loci_by_cs, loci_mid_by_cs, lo_hg19_38, tb, apply_ig_hla_filter=False, max_n=350,
    )
    df_t.to_parquet(B_DIR / "primary_cd4_t_3aqtl_hg38_n350.parquet", index=False)
    print(f"  [Primary CD4+ T (locked n=350 anchor)] final_n={st_t['final_n']} ({st_t['final_unique_genes']} genes) | in_MHC={st_t['final_in_mhc_hla']}, in_Ig={st_t['final_in_ig_locus']}", flush=True)

    # Also build FULL unfiltered-cap CD4+ T (with Ig/HLA filter) for fair B vs T cross-lineage overlap audit!
    df_t_all, st_t_all = build_natcomm_3aqtl_dataset(
        NC_DIR / "CD4T-cells.cis_3aQTL_FDR0.05.txt.gz", "Primary_CD4T_full_IgHLA_filtered",
        loci_by_cs, loci_mid_by_cs, lo_hg19_38, tb, apply_ig_hla_filter=True, max_n=None,
    )
    df_t_all.to_parquet(B_DIR / "primary_cd4_t_3aqtl_hg38_full_qc.parquet", index=False)

    # 3. Supplementary GEUVADIS LCL (EBV-transformed B-cell line, strictly segregated!)
    df_geuv_q, st_geuv_q, df_geuv_82, st_geuv_82 = build_geuvadis_lcl_benchmarks(loci_by_cs, loci_mid_by_cs, tb)
    df_geuv_q.to_parquet(B_DIR / "geuvadis_lcl_qtd000113_3aqtl_hg38_qc.parquet", index=False)
    df_geuv_82.to_parquet(B_DIR / "geuvadis_lcl_aparent_hom_qc.parquet", index=False)
    print(f"  [GEUVADIS LCL (EBV B-cell line)] QTD000113_downstream n={st_geuv_q['final_n']} ({st_geuv_q['final_unique_genes']} genes) | APARENT_hom_tandem n={st_geuv_82['final_n']}", flush=True)

    # 4. B vs. T Cross-Lineage Overlap Audit
    b_snps = set(df_b["canonical_snp_hg38"].tolist())
    t350_snps = set(df_t["canonical_snp_hg38"].tolist())
    tall_snps = set(df_t_all["canonical_snp_hg38"].tolist())
    b_genes = set(df_b["gene"].tolist())
    tall_genes = set(df_t_all["gene"].tolist())

    bt_overlap = {
        "primary_naive_b_qc_n_snps": len(b_snps),
        "primary_naive_b_qc_n_genes": len(b_genes),
        "primary_cd4t_n350_anchor_n_snps": len(t350_snps),
        "primary_cd4t_full_qc_n_snps": len(tall_snps),
        "primary_cd4t_full_qc_n_genes": len(tall_genes),
        "vs_cd4t_n350": {
            "shared_snps": len(b_snps & t350_snps),
            "b_specific_snps": len(b_snps - t350_snps),
            "t350_specific_snps": len(t350_snps - b_snps),
        },
        "vs_cd4t_full_qc": {
            "shared_snps": len(b_snps & tall_snps),
            "b_specific_snps": len(b_snps - tall_snps),
            "t_full_specific_snps": len(tall_snps - b_snps),
            "shared_genes": len(b_genes & tall_genes),
            "b_specific_genes": len(b_genes - tall_genes),
            "t_full_specific_genes": len(tall_genes - b_genes),
        },
    }
    print(f"  [B vs T Overlap] Naive_B({len(b_snps)}) vs CD4T_full_QC({len(tall_snps)}): shared={bt_overlap['vs_cd4t_full_qc']['shared_snps']}, B-only={bt_overlap['vs_cd4t_full_qc']['b_specific_snps']}, T-only={bt_overlap['vs_cd4t_full_qc']['t_full_specific_snps']}", flush=True)

    # 5. Section 5 Local Prep Audits
    labrat_diag, excl, b_axis = run_section5_prep_audits()

    summary = {
        "primary_naive_b": st_b,
        "primary_cd4t_n350_anchor": st_t,
        "primary_cd4t_full_qc": st_t_all,
        "geuvadis_lcl_qtd000113": st_geuv_q,
        "geuvadis_lcl_aparent_hom": st_geuv_82,
        "b_vs_t_cross_lineage_overlap": bt_overlap,
        "section5_1_labrat_anomaly": labrat_diag,
        "section5_2_pillar4_exclusions": excl,
        "section5_3_bcell_diff_axis": b_axis,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = B_DIR / "bcell_3aqtl_and_prep_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [DONE] Saved {out_json} in {summary['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    import sys
    if "--only-zero-leakage" in sys.argv:
        res = build_zero_leakage_exclusions()
        print(f"Updated zero_leakage_exclusions.json: {len(res['excluded_gene_symbols_all'])} symbols, {len(res['excluded_primary_ensgs_all'])} primary ENSGs, {len(res['excluded_ensgs_all'])} total ENSGs")
    else:
        main()
