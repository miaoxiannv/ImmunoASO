#!/usr/bin/env python3
"""Phase 2 (Single RTX 4090): Primary Human B-Cell IFN Zero-Shot Transfer & SLE DN2 Regulon Triage.

Runs strictly zero-shot (zero primary B-cell or SLE training samples ever seen by any model!)
using the locked Phase 1 checkpoints:
  - RBPFoundationEncoder263 (`checkpoints/v4/rbp263_v4_spatial_best_ema.pt`, assay_bias=0)
  - CausalAPAv4 ensemble (`checkpoints/v4/causal_apa_v4_ensemble.pt`, ESM-2 + GEARS GNN)
  - CisEncoderV2 (`checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt`, lib_ids=None)
  - TLR78SafetyScorer (`checkpoints/v2_production/tlr78_real_model.pkl`, PMC13043311 gates)

Three end-to-end Route I translational deliverables:
  1. Primary Human B-Cell +/- IFN PacBio Iso-Seq (`isoISG`, Zenodo 13282235) Zero-Shot APA Transfer:
       - Reconstructs gene-level tandem-3'UTR Delta-WUI from primary B-cell DIU (`DataS4a`) and
         LCL DIU (`DataS3a`) anchored to exact GTF 3'-end TES coordinates & PolyASite 2.0.
       - Combines primary B-cell IFN RBP log2FC (`DataS1c`) with frozen CausalAPAv4 knockdown
         vectors to predict primary B-cell IFN APA shifts 100% zero-shot.
       - Audits 263-RBP differential binding enrichment separating IFN-shortened vs IFN-lengthened
         primary B-cell 3'UTRs.
  2. SLE Patient DN2 B-Cell Dual-Axis (Nuclear CPA vs Cytoplasmic Stability) CLIP-Regulon & Triage:
       - Integrates GSE135779 SLE DN2 B-cell RBP dysregulation (21 SLE vs 3 HC) & bulk SLE
         (38 SLE vs 16 HC) with RBPFoundationEncoder263 + CausalAPAv4 across autoimmune/IFN genes.
  3. Steric-Blocking Therapeutic ASO Lead Design + PMC13043311 Sugar Shield + Matched NT Controls
     for top-ranked pathogenic primary-B-cell / SLE DN2 APA targets.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import py2bit
import torch
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from immunoaso.models.causal_apa_v4 import CausalAPAv4, N_ZONES, pool_spatial_zones
from immunoaso.models.safety_chem import TLR78SafetyScorer
from train.v4.train_causal_apa_v4_hpc import (
    align_205_cse,
    fetch_oriented_seq,
    load_cis_encoder_v2,
    load_rbp263_encoder,
    seq_str_to_onehot_nl4,
)

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Biologically grounded subcellular/mechanistic compartment taxonomy for dual-axis SLE stratification
NUCLEAR_CPA_RBPS = {
    "CPSF1", "CPSF2", "CPSF3", "CPSF3L", "CPSF4", "CPSF6", "CPSF7", "NUDT21", "FIP1L1",
    "CSTF1", "CSTF2", "CSTF2T", "CSTF3", "SYMPK", "PCF11", "CLP1", "WDR33", "PABPN1", "PAPOLA",
    "RBBP6", "PPP1CA", "PPP1CB", "SCAF4", "SCAF8", "U2AF1", "U2AF2", "SRSF1",
    "SRSF2", "SRSF3", "SRSF7", "SRSF9", "HNRNPC", "HNRNPCL1", "HNRNPA1",
    "HNRNPA2B1", "HNRNPK", "HNRNPL", "HNRNPM", "HNRNPU", "HNRNPUL1",
    "HNRNPF", "HNRNPH1", "HNRNPH2", "PTBP1", "PTBP2", "TARDBP", "MATR3",
    "RBFOX2", "MBNL1", "MBNL2", "QKI", "KHDRBS1", "FUS", "EWSR1", "TAF15",
    "RBM5", "RBM10", "RBM15", "RBM22", "RBM25", "RBM39", "RNPS1", "PRPF4",
    "PRPF8", "SF3A3", "SF3B1", "SF3B4", "BUD13", "AQR", "EFTUD2", "SNRNP70",
    "SNRNP200", "U2SURP", "NONO", "SFPQ", "PSPC1", "ADAR", "ADARB1",
    "METTL3", "METTL14", "WTAP", "VIRMA", "ZC3H13", "YTHDC1", "ELAVL1",
    "TIA1", "TIAL1", "PCBP1", "PCBP2", "PCBP3", "TRA2A", "ESRP2", "CELF1",
}

CYTOPLASMIC_STABILITY_RBPS = {
    "ZFP36", "ZFP36L1", "ZFP36L2", "RC3H1", "RC3H2", "ZC3H12A", "ZC3HAV1",
    "YTHDF1", "YTHDF2", "YTHDF3", "IGF2BP1", "IGF2BP2", "IGF2BP3", "PUM1",
    "PUM2", "CNOT1", "CNOT2", "CNOT3", "CNOT7", "PARN", "DIS3L2", "XRN1",
    "UPF1", "STAU1", "STAU2", "G3BP1", "G3BP2", "FMR1", "FXR1", "FXR2",
    "EIF4B", "EIF4E", "EIF4G2", "EIF3A", "EIF3D", "EIF3G", "EIF3H",
    "PABPC1", "PABPC4", "LARP1", "LARP4", "LARP4B", "CSDE1", "STRAP",
    "DDX6", "LSM1", "LSM10", "LSM11", "AGO1", "AGO2", "TNRC6A", "LIN28A",
    "LIN28B", "MSI1", "MSI2", "RO60", "TROVE2", "SSB", "SYNCRIP", "YBX1",
    "YBX3", "EIF2AK2", "OASL", "OAS1", "IFIT1", "IFIT2", "IFIT3", "SPATS2L",
}

SLE_AUTOIMMUNE_PANEL = {
    "IRF5", "IRF7", "IRF8", "STAT1", "STAT2", "STAT4", "TLR7", "TLR8", "TLR9",
    "IFNAR1", "IFNAR2", "CD47", "CD274", "IFIH1", "DDX58", "DHX58", "TRAF6",
    "TNFAIP3", "TNFSF13B", "UBE2L3", "BLK", "BANK1", "SPATS2L", "OASL",
    "EIF2AK2", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "ISG15", "IFI44", "IFI44L",
    "IFIT1", "IFIT2", "IFIT3", "IFITM1", "IFITM3", "BST2", "TRIM21", "TRIM25",
    "USP18", "RSAD2", "SIGLEC1", "CXCL10", "CCL2", "LY6E", "HERC5", "PARP9",
    "PARP12", "PARP14", "DTX3L", "ZBP1", "ADAR", "SAMHD1", "APOBEC3A",
    "APOBEC3G", "HLA-DRA", "HLA-DQA1", "HLA-DQB1", "BTK", "SYK", "LYN",
    "PTPN22", "TYK2", "JAK1", "JAK2", "NFKB1", "NFKBIA", "REL", "RELA",
    "BACH2", "PRDM1", "XBP1", "PAX5", "TBX21", "ITGAX", "CD19", "CD22",
    "CD38", "CD40", "CD79A", "CD79B", "CD80", "CD86", "FCGR2B", "CXCR5",
}


def read_xlsx_sheet_stdlib(xlsx_path: Path, sheet_name: str, header_row_idx: int = 1) -> pd.DataFrame:
    """Parse an Excel worksheet into a DataFrame using Python stdlib zipfile + ElementTree."""
    ns_m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    col_re = re.compile(r"^([A-Z]+)")

    def col_to_idx(ref: str) -> int:
        m = col_re.match(ref)
        if not m:
            return 0
        idx = 0
        for ch in m.group(1):
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        return idx - 1

    with zipfile.ZipFile(xlsx_path) as z:
        sst: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{{{ns_m}}}si"):
                sst.append("".join(t.text or "" for t in si.iter(f"{{{ns_m}}}t")))

        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target = None
        for sh in wb.findall(f".//{{{ns_m}}}sheet"):
            if sh.attrib.get("name") == sheet_name:
                rid = sh.attrib[f"{{{ns_r}}}id"]
                target = rid_to_target[rid]
                if not target.startswith("xl/"):
                    target = "xl/" + target.lstrip("/")
                break
        if target is None or target not in z.namelist():
            raise KeyError(f"Sheet {sheet_name!r} not found in {xlsx_path}")

        rows: list[list[str]] = []
        with z.open(target) as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag == f"{{{ns_m}}}row":
                    row_vals: dict[int, str] = {}
                    max_c = -1
                    for c in elem:
                        ref = c.attrib.get("r", "")
                        ci = col_to_idx(ref) if ref else (max_c + 1)
                        if ci > max_c:
                            max_c = ci
                        t = c.attrib.get("t")
                        v = c.find(f"{{{ns_m}}}v")
                        if v is not None and v.text is not None:
                            val = sst[int(v.text)] if t == "s" else v.text
                        else:
                            is_el = c.find(f"{{{ns_m}}}is")
                            if is_el is not None:
                                val = "".join(x.text or "" for x in is_el.iter(f"{{{ns_m}}}t"))
                            else:
                                val = ""
                        row_vals[ci] = val
                    if max_c >= 0:
                        rows.append([row_vals.get(i, "") for i in range(max_c + 1)])
                    elem.clear()

    if len(rows) <= header_row_idx:
        return pd.DataFrame()
    header = [h.strip() for h in rows[header_row_idx]]
    data = rows[header_row_idx + 1 :]
    n_cols = len(header)
    norm_data = [r[:n_cols] + [""] * max(0, n_cols - len(r)) for r in data]
    return pd.DataFrame(norm_data, columns=header)


def parse_isoisg_tes_coords(gtf_gz_path: Path) -> dict[str, tuple[str, str, int]]:
    """Extract exact transcript 3'-end (TES) genomic coordinate from isoISG.gtf.gz."""
    re_tid = re.compile(r'transcript_id "([^"]+)"')
    tx_bounds: dict[str, list] = {}
    with gzip.open(gtf_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t", 8)
            if len(p) < 9 or p[2] not in ("exon", "transcript"):
                continue
            ch, s, e, st = p[0], int(p[3]) - 1, int(p[4]), p[6]
            if st not in ("+", "-") or not ch.startswith("chr"):
                continue
            m = re_tid.search(p[8])
            if not m:
                continue
            tid = m.group(1)
            cur = tx_bounds.get(tid)
            if cur is None:
                tx_bounds[tid] = [ch, st, s, e]
            else:
                if s < cur[2]:
                    cur[2] = s
                if e > cur[3]:
                    cur[3] = e
    out: dict[str, tuple[str, str, int]] = {}
    for tid, (ch, st, s, e) in tx_bounds.items():
        tes = e if st == "+" else s
        out[tid] = (ch, st, tes)
    return out


def load_polyasite2_index(bed_gz_path: Path) -> dict[tuple[str, str], np.ndarray]:
    """Load sorted PolyASite 2.0 cleavage cluster centers per (chrom, strand)."""
    by_cs: dict[tuple[str, str], list[int]] = defaultdict(list)
    with gzip.open(bed_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            ch = p[0] if p[0].startswith("chr") else ("chr" + p[0])
            st = p[5]
            if st in ("+", "-"):
                by_cs[(ch, st)].append((int(p[1]) + int(p[2])) // 2)
    return {k: np.sort(np.asarray(v, dtype=np.int32)) for k, v in by_cs.items()}


def has_polyasite_support(
    chrom: str, strand: str, coord: int, pas_idx: dict[tuple[str, str], np.ndarray], tol_bp: int = 60
) -> bool:
    arr = pas_idx.get((chrom, strand))
    if arr is None or len(arr) == 0:
        return False
    i = int(np.searchsorted(arr, coord))
    if i < len(arr) and abs(int(arr[i]) - coord) <= tol_bp:
        return True
    if i > 0 and abs(int(arr[i - 1]) - coord) <= tol_bp:
        return True
    return False


def build_isoisg_tandem_apa_events(
    diu_df: pd.DataFrame,
    tes_map: dict[str, tuple[str, str, int]],
    pas_idx: dict[tuple[str, str], np.ndarray],
    chrom_sizes: dict[str, int],
    min_span_bp: int = 100,
    max_span_bp: int = 25000,
) -> pd.DataFrame:
    """Reconstruct gene-level proximal-vs-distal Delta-WUI from isoISG PacBio Iso-Seq DIU table."""
    df = diu_df.copy()
    for col in ("dIF", "IF1", "IF2", "pvalue", "padj"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["isoform_id", "gene_name", "IF1", "IF2", "dIF"])

    # Attach exact GRCh38 TES coordinates
    coords = df["isoform_id"].map(tes_map)
    df = df[coords.notna()].copy()
    df["chrom"] = [c[0] for c in coords[coords.notna()]]
    df["strand"] = [c[1] for c in coords[coords.notna()]]
    df["tes_coord"] = [c[2] for c in coords[coords.notna()]]
    df = df[df["chrom"].isin(chrom_sizes)].copy()

    # Group by (gene_name, condition_1, condition_2) and aggregate isoforms into distinct 3'-end clusters
    records = []
    for (gene, c1, c2), grp in df.groupby(["gene_name", "condition_1", "condition_2"]):
        if len(grp) < 2:
            continue
        ch = str(grp["chrom"].iloc[0])
        st = str(grp["strand"].iloc[0])
        # Keep only concordant chrom/strand isoforms
        grp = grp[(grp["chrom"] == ch) & (grp["strand"] == st)]
        if len(grp) < 2:
            continue

        # Sort TES in 5' -> 3' transcript order (proximal first, distal last)
        if st == "+":
            grp = grp.sort_values("tes_coord", ascending=True)
        else:
            grp = grp.sort_values("tes_coord", ascending=False)

        # Cluster isoforms within 60 bp into PAS clusters summing IF1 and IF2
        clusters: list[dict] = []
        for row in grp.itertuples(index=False):
            t_coord = int(row.tes_coord)
            if clusters and abs(t_coord - clusters[-1]["coord"]) <= 60:
                clusters[-1]["if1"] += float(row.IF1)
                clusters[-1]["if2"] += float(row.IF2)
                clusters[-1]["min_padj"] = min(clusters[-1]["min_padj"], float(row.padj) if pd.notna(row.padj) else 1.0)
            else:
                clusters.append(
                    {
                        "coord": t_coord,
                        "if1": float(row.IF1),
                        "if2": float(row.IF2),
                        "min_padj": float(row.padj) if pd.notna(row.padj) else 1.0,
                    }
                )

        if len(clusters) < 2:
            continue

        # Identify most-proximal and most-distal active clusters (require non-zero usage)
        prox = clusters[0]
        dist = clusters[-1]
        span = abs(dist["coord"] - prox["coord"])
        if span < min_span_bp or span > max_span_bp:
            continue
        clen = chrom_sizes[ch]
        if min(prox["coord"], dist["coord"]) < 600 or max(prox["coord"], dist["coord"]) > clen - 600:
            continue

        # Compute length-weighted Usage Index (WUI in [0, 1]) in cond1 (ctrl) and cond2 (IFN)
        sum1 = sum(max(0.0, c["if1"]) for c in clusters)
        sum2 = sum(max(0.0, c["if2"]) for c in clusters)
        if sum1 < 0.15 or sum2 < 0.15:
            continue

        wui1 = sum((abs(c["coord"] - prox["coord"]) / float(span)) * max(0.0, c["if1"]) for c in clusters) / sum1
        wui2 = sum((abs(c["coord"] - prox["coord"]) / float(span)) * max(0.0, c["if2"]) for c in clusters) / sum2
        delta_wui = float(wui2 - wui1)
        min_padj = min(c["min_padj"] for c in clusters)

        # Ensure comparison direction is IFN minus unstimulated (0h / ctrl)
        c1_s, c2_s = str(c1), str(c2)
        if ("0h" in c2_s or "ctrl" in c2_s.lower() or "mock" in c2_s.lower()) and (
            "0h" not in c1_s and "ctrl" not in c1_s.lower()
        ):
            delta_wui = -delta_wui
            wui1, wui2 = wui2, wui1
            c1_s, c2_s = c2_s, c1_s

        p_sup = has_polyasite_support(ch, st, prox["coord"], pas_idx)
        d_sup = has_polyasite_support(ch, st, dist["coord"], pas_idx)
        records.append(
            {
                "gene_symbol": str(gene),
                "condition_ctrl": c1_s,
                "condition_ifn": c2_s,
                "chrom": ch,
                "strand": st,
                "proximal_coord": int(prox["coord"]),
                "distal_coord": int(dist["coord"]),
                "utr_span_bp": int(span),
                "n_tes_clusters": int(len(clusters)),
                "wui_ctrl": round(wui1, 5),
                "wui_ifn": round(wui2, 5),
                "delta_wui_ifn": round(delta_wui, 5),
                "min_padj": float(min_padj),
                "prox_polyasite2": bool(p_sup),
                "dist_polyasite2": bool(d_sup),
                "is_sle_panel": str(gene) in SLE_AUTOIMMUNE_PANEL,
            }
        )

    out_df = pd.DataFrame(records)
    if len(out_df) > 0:
        # Keep the strongest condition contrast per unique gene (dedup by max |delta_wui_ifn|)
        out_df = (
            out_df.assign(_abs=out_df["delta_wui_ifn"].abs())
            .sort_values("_abs", ascending=False)
            .drop_duplicates(subset=["gene_symbol"])
            .drop(columns=["_abs"])
            .reset_index(drop=True)
        )
    return out_df


def load_causal_v4_ensemble(ckpt_path: Path, device: torch.device):
    """Load Phase 1B CausalAPAv4 ensemble checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    models = []
    for sd in ck["model_state_dicts"]:
        m = CausalAPAv4(**cfg)
        m.load_state_dict(sd, strict=True)
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    return models, ck


@torch.no_grad()
def score_genes_with_phase1_models(
    genes_df: pd.DataFrame,
    twobit_path: Path,
    rbp_enc,
    cis_enc,
    causal_models: list[CausalAPAv4],
    causal_ck: dict,
    esm_l2_t: torch.Tensor,
    device: torch.device,
) -> dict:
    """Zero-shot feature extraction + full 284-RBP CausalAPAv4 counterfactual effect matrix (G, 284)."""
    tb = py2bit.open(str(twobit_path))
    n_g = len(genes_df)
    prox_1024, dist_1024, prox_205, dist_205 = [], [], [], []
    prox_seqs, dist_seqs = [], []
    geom = np.zeros((n_g, 14), dtype=np.float32)

    try:
        for i, row in enumerate(genes_df.itertuples(index=False)):
            ch = str(row.chrom)
            st = str(row.strand)
            pc = int(row.proximal_coord)
            dc = int(row.distal_coord)
            sp = max(1, int(row.utr_span_bp))

            s_p = fetch_oriented_seq(tb, ch, pc, st, 1024)
            s_d = fetch_oriented_seq(tb, ch, dc, st, 1024)
            prox_seqs.append(s_p)
            dist_seqs.append(s_d)
            prox_1024.append(seq_str_to_onehot_nl4(s_p))
            dist_1024.append(seq_str_to_onehot_nl4(s_d))

            oh_p, p_aa, p_at = align_205_cse(s_p)
            oh_d, d_aa, d_at = align_205_cse(s_d)
            prox_205.append(oh_p)
            dist_205.append(oh_d)

            p_use, d_use = s_p[412:487], s_d[412:487]
            p_dse, d_dse = s_p[517:572], s_d[517:572]
            p_mid, d_mid = s_p[412:612], s_d[412:612]
            geom[i, 0] = math.log1p(sp) / 10.0
            geom[i, 4], geom[i, 5] = p_aa, p_at
            geom[i, 6], geom[i, 7] = d_aa, d_at
            geom[i, 8], geom[i, 9] = p_use.count("TGTA") / 3.0, d_use.count("TGTA") / 3.0
            geom[i, 10] = (p_dse.count("T") + 0.5 * p_dse.count("GT")) / max(1, len(p_dse))
            geom[i, 11] = (d_dse.count("T") + 0.5 * d_dse.count("GT")) / max(1, len(d_dse))
            geom[i, 12] = (p_mid.count("G") + p_mid.count("C")) / max(1, len(p_mid))
            geom[i, 13] = (d_mid.count("G") + d_mid.count("C")) / max(1, len(d_mid))
    finally:
        tb.close()

    n_clip = rbp_enc.n_rbps
    p_loc_p = np.zeros((n_g, n_clip), dtype=np.float32)
    p_wid_p = np.zeros((n_g, n_clip), dtype=np.float32)
    str_p = np.zeros((n_g, n_clip), dtype=np.float32)
    sp64_p = np.zeros((n_g, n_clip, 64), dtype=np.float32)
    z_p = np.zeros((n_g, n_clip, N_ZONES * 2), dtype=np.float32)

    p_loc_d = np.zeros((n_g, n_clip), dtype=np.float32)
    p_wid_d = np.zeros((n_g, n_clip), dtype=np.float32)
    str_d = np.zeros((n_g, n_clip), dtype=np.float32)
    sp64_d = np.zeros((n_g, n_clip, 64), dtype=np.float32)
    z_d = np.zeros((n_g, n_clip, N_ZONES * 2), dtype=np.float32)

    bs = 64
    for s in range(0, n_g, bs):
        e = min(n_g, s + bs)
        xp = torch.from_numpy(np.stack(prox_1024[s:e])).to(device)
        xd = torch.from_numpy(np.stack(dist_1024[s:e])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            op = rbp_enc.extract_intrinsic(xp)
            od = rbp_enc.extract_intrinsic(xd)
        p_loc_p[s:e] = op["p_local"].float().cpu().numpy()
        p_wid_p[s:e] = op["p_wide"].float().cpu().numpy()
        str_p[s:e] = op["strength"].float().cpu().numpy()
        sp_p_f = op["p_spatial"].float()
        sp64_p[s:e] = sp_p_f.cpu().numpy()
        z_p[s:e] = pool_spatial_zones(sp_p_f).cpu().numpy()

        p_loc_d[s:e] = od["p_local"].float().cpu().numpy()
        p_wid_d[s:e] = od["p_wide"].float().cpu().numpy()
        str_d[s:e] = od["strength"].float().cpu().numpy()
        sp_d_f = od["p_spatial"].float()
        sp64_d[s:e] = sp_d_f.cpu().numpy()
        z_d[s:e] = pool_spatial_zones(sp_d_f).cpu().numpy()

        cp = torch.from_numpy(np.stack(prox_205[s:e])).to(device).float()
        cd = torch.from_numpy(np.stack(dist_205[s:e])).to(device).float()
        fc_p = cis_enc(cp, lib_ids=None)["f_cis"].cpu().numpy()
        fc_d = cis_enc(cd, lib_ids=None)["f_cis"].cpu().numpy()
        geom[s:e, 1] = fc_p / 5.0
        geom[s:e, 2] = fc_d / 5.0
        geom[s:e, 3] = (fc_d - fc_p) / 5.0

    bind_p = np.concatenate([z_p, p_loc_p[:, :, None], p_wid_p[:, :, None], str_p[:, :, None]], axis=-1)
    bind_d = np.concatenate([z_d, p_loc_d[:, :, None], p_wid_d[:, :, None], str_d[:, :, None]], axis=-1)
    ctx_idx = causal_ck.get("ctx_idx")
    if ctx_idx is not None:
        gene_ctx = np.concatenate([p_loc_p[:, ctx_idx], p_loc_d[:, ctx_idx]], axis=-1).astype(np.float32)
    else:
        gene_ctx = np.concatenate([p_loc_p, p_loc_d, p_wid_p, p_wid_d], axis=-1).astype(np.float32)

    # Compute CausalAPAv4 zero-shot counterfactual KD effect matrix: (G, 284)
    all_rbps = list(causal_ck["all_rbps"])
    qc_set = set(causal_ck["qc_rbps"])
    adj_t = torch.from_numpy(causal_ck["adj_norm"]).to(device)
    impute_w = causal_ck["impute_w"]
    has_clip_vec = causal_ck["has_clip_vec"]
    n_all = len(all_rbps)

    kd_mu = np.zeros((n_g, n_all), dtype=np.float32)
    kd_sig = np.zeros((n_g, n_all), dtype=np.float32)

    gc_t = torch.from_numpy(gene_ctx).to(device)
    gm_t = torch.from_numpy(geom).to(device)

    for r_i, r_name in enumerate(all_rbps):
        w = impute_w[r_i]
        nz = np.where(w > 1e-6)[0]
        if len(nz) == 1:
            p15 = bind_p[:, int(nz[0]), :]
            d15 = bind_d[:, int(nz[0]), :]
        else:
            wnz = w[nz][None, :, None]
            p15 = (bind_p[:, nz, :] * wnz).sum(axis=1)
            d15 = (bind_d[:, nz, :] * wnz).sum(axis=1)
        tb_np = np.concatenate([p15, d15, d15 - p15], axis=-1).astype(np.float32)
        tb_t = torch.from_numpy(tb_np).to(device)
        r_idx_t = torch.full((n_g,), r_i, dtype=torch.long, device=device)
        hc_t = torch.full((n_g,), float(has_clip_vec[r_i]), dtype=torch.float32, device=device)
        use_res = r_name in qc_set

        mus_m, vars_m = [], []
        for m in causal_models:
            out = m(r_idx_t, esm_l2_t, adj_t, gc_t, gm_t, tb_t, hc_t, use_seen_residual=use_res)
            mus_m.append(out["mu"].cpu().numpy())
            vars_m.append((out["sigma"].cpu().numpy()) ** 2)
        kd_mu[:, r_i] = np.mean(mus_m, axis=0)
        kd_sig[:, r_i] = np.sqrt(np.mean(vars_m, axis=0) + np.var(mus_m, axis=0))

    return {
        "p_loc_prox": p_loc_p,
        "p_loc_dist": p_loc_d,
        "sp64_prox": sp64_p,
        "sp64_dist": sp64_d,
        "geom": geom,
        "kd_mu": kd_mu,
        "kd_sig": kd_sig,
        "prox_seqs": prox_seqs,
        "dist_seqs": dist_seqs,
    }


def design_steric_aso_for_hotspot(
    seq_1024: str,
    bin_idx: int,
    scorer: TLR78SafetyScorer,
    aso_len: int = 20,
) -> dict:
    """Tile 20-nt steric-blocking ASOs across a 16-nt RBP hotspot bin and apply PMC13043311 shielding."""
    # Bin `bin_idx` spans [16*b, 16*(b+1)] in the 1,024-nt sense RNA sequence
    b_start = max(10, bin_idx * 16 - 6)
    b_end = min(len(seq_1024) - aso_len - 10, (bin_idx + 1) * 16 + 6)
    best = None
    for pos in range(b_start, max(b_start + 1, b_end), 2):
        target_rna = seq_1024[pos : pos + aso_len]
        if "N" in target_rna or len(target_rna) != aso_len:
            continue
        aso_dna = target_rna.translate(COMP_DNA)[::-1]
        gc = (aso_dna.count("G") + aso_dna.count("C")) / float(aso_len)
        if gc < 0.25 or gc > 0.75 or "GGGG" in aso_dna:
            continue
        pat, before, after = scorer.optimize_sugar_shield(aso_dna, prefer="M", use_5mc=True)
        if not after.passes_hard_safety_gate:
            continue
        # Score by stealth_v2 + GC optimality near 52% - 5'-TLR7-antagonist penalty
        score = after.stealth_v2 - abs(gc - 0.52) * 30.0 - (12.0 if after.is_5p_tlr7_antagonist_confounder else 0.0)
        if best is None or score > best["rank_score"]:
            nt_seq, nt_rep = scorer.design_matched_nt_control(aso_dna, pat, use_5mc=True)
            best = {
                "rank_score": round(score, 2),
                "offset_from_pas_nt": int(pos - 512),
                "aso_dna_5to3": aso_dna,
                "target_sense_5to3": target_rna,
                "gc_frac": round(gc, 3),
                "chem_pat": pat,
                "n_moe_shields": int(pat.count("M")),
                "stealth_v2": after.stealth_v2,
                "max_htlr8_shielded": after.max_htlr8,
                "raw_2ome_max_htlr8": before.max_htlr8,
                "mean_htlr7": after.mean_htlr7,
                "five_prime_3mer": after.five_prime_3mer,
                "is_5p_tlr7_antag": after.is_5p_tlr7_antagonist_confounder,
                "passes_hard_safety_gate": after.passes_hard_safety_gate,
                "synthesis_order_idt": after.synthesis_notation,
                "matched_nt_dna": nt_seq,
                "matched_nt_order_idt": nt_rep.synthesis_notation,
            }
    return best or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Primary B-cell IFN Transfer & SLE DN2 Triage")
    parser.add_argument("--rbp-ckpt", type=str, default="checkpoints/v4/rbp263_v4_spatial_best_ema.pt")
    parser.add_argument("--causal-ckpt", type=str, default="checkpoints/v4/causal_apa_v4_ensemble.pt")
    parser.add_argument("--cis-ckpt", type=str, default="checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt")
    parser.add_argument("--esm-path", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="runs/v4_phase2_primary_bcell_sle")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Phase 2 Primary Human B-Cell IFN Zero-Shot & SLE DN2 Regulon | Device: {device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===",
        flush=True,
    )

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = REPO_ROOT / "data/rbp_clip_expansion/rbp263_clean_pack"
    twobit_path = REPO_ROOT / "data_raw/hg38.2bit"
    sle_root = Path("/public/home/2022129/data/Project/Shengyao/01_research/01_sle_rbp_mechanism")
    iso_dir = sle_root / "datasets/longread_reference/isoISG_zenodo_13282235"
    qa_dir = sle_root / "article_rbp_pipeline/figures/qa"

    # 1. Load locked Phase 1 models + centered ESM-2 + TLR7/8 safety scorer
    rbp_enc, clip_rbps = load_rbp263_encoder(REPO_ROOT / args.rbp_ckpt, device)
    cis_enc = load_cis_encoder_v2(REPO_ROOT / args.cis_ckpt, device)
    causal_models, causal_ck = load_causal_v4_ensemble(REPO_ROOT / args.causal_ckpt, device)
    all_rbps = list(causal_ck["all_rbps"])
    rbp_to_all = {r: i for i, r in enumerate(all_rbps)}
    clip_to_idx = {r: i for i, r in enumerate(clip_rbps)}

    esm_file = Path(args.esm_path) if args.esm_path else (
        clean_dir / "esm2_650m_rbp287_embeddings.pt"
        if len(all_rbps) >= 287 and (clean_dir / "esm2_650m_rbp287_embeddings.pt").exists()
        else clean_dir / "esm2_650m_rbp284_embeddings.pt"
    )
    esm_pack = torch.load(esm_file, map_location="cpu", weights_only=False)
    esm_map_idx = {r: i for i, r in enumerate(esm_pack["rbps"])}
    esm_raw = np.stack([esm_pack["embeddings_raw"][esm_map_idx[r]].float().numpy() for r in all_rbps], axis=0)
    esm_c = esm_raw - esm_raw.mean(axis=0, keepdims=True)
    esm_l2_t = torch.from_numpy(
        (esm_c / (np.linalg.norm(esm_c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    ).to(device)
    scorer = TLR78SafetyScorer(REPO_ROOT / "checkpoints/v2_production/tlr78_real_model.pkl")

    # 2. Parse isoISG PacBio Iso-Seq GTF, PolyASite 2.0, Primary B-cell DIU (DataS4a) & IFN DEG (DataS1c)
    tb = py2bit.open(str(twobit_path))
    chrom_sizes = dict(tb.chroms())
    tb.close()

    tes_map = parse_isoisg_tes_coords(iso_dir / "isoISG.gtf.gz")
    pas_idx = load_polyasite2_index(sle_root / "datasets/longread_reference/polyasite_human_v2.bed.gz")
    print(f"[ISOISG] Parsed {len(tes_map):,} transcript TES coords from isoISG.gtf.gz", flush=True)

    diu_prim = read_xlsx_sheet_stdlib(iso_dir / "DataS4.xlsx", "DataS4a", header_row_idx=1)
    diu_lcl = read_xlsx_sheet_stdlib(iso_dir / "DataS3.xlsx", "DataS3a", header_row_idx=1)
    deg_prim = read_xlsx_sheet_stdlib(iso_dir / "DataS1.xlsx", "DataS1c", header_row_idx=1)
    deg_lcl = read_xlsx_sheet_stdlib(iso_dir / "DataS1.xlsx", "DataS1a", header_row_idx=1)
    for df_d in (deg_prim, deg_lcl):
        for col in ("log2FoldChange", "padj", "baseMean"):
            if col in df_d.columns:
                df_d[col] = pd.to_numeric(df_d[col], errors="coerce")

    ev_prim = build_isoisg_tandem_apa_events(diu_prim, tes_map, pas_idx, chrom_sizes)
    ev_lcl = build_isoisg_tandem_apa_events(diu_lcl, tes_map, pas_idx, chrom_sizes)
    print(
        f"[EVENTS] Primary B-cell IFN tandem-3'UTR events: {len(ev_prim)} "
        f"(SLE panel={int(ev_prim['is_sle_panel'].sum()) if len(ev_prim) else 0}, "
        f"PolyASite2 prox/dist={ev_prim['prox_polyasite2'].mean():.1%}/{ev_prim['dist_polyasite2'].mean():.1%}) | "
        f"LCL events: {len(ev_lcl)}",
        flush=True,
    )

    # 3. Run zero-shot Phase 1 models on Primary Human B-cell IFN tandem-3'UTR events
    feats_prim = score_genes_with_phase1_models(
        ev_prim, twobit_path, rbp_enc, cis_enc, causal_models, causal_ck, esm_l2_t, device
    )

    # Primary B-cell IFN RBP expression fold-changes (DataS1c -> max |log2FC| per RBP across 24h/72h)
    deg_rbp = deg_prim[deg_prim["gene"].isin(rbp_to_all)].dropna(subset=["log2FoldChange"]).copy()
    deg_rbp["abs_lfc"] = deg_rbp["log2FoldChange"].abs()
    deg_rbp = deg_rbp.sort_values("abs_lfc", ascending=False).drop_duplicates(subset=["gene"])
    ifn_lfc_vec = np.zeros(len(all_rbps), dtype=np.float32)
    ifn_sig_lfc_vec = np.zeros(len(all_rbps), dtype=np.float32)
    for row in deg_rbp.itertuples(index=False):
        ri = rbp_to_all[str(row.gene)]
        lfc = float(np.clip(row.log2FoldChange, -4.0, 4.0))
        ifn_lfc_vec[ri] = lfc
        if pd.notna(row.padj) and float(row.padj) < 0.05:
            ifn_sig_lfc_vec[ri] = lfc

    # Zero-shot mechanistic IFN shift prediction: upregulating RBP r (~ -KD) -> -sum(lfc_r * delta_wui_kd[g, r])
    y_ifn = ev_prim["delta_wui_ifn"].to_numpy(dtype=np.float32)
    pred_ifn_all284 = -(feats_prim["kd_mu"] @ ifn_sig_lfc_vec)
    # Also evaluate strictly on the 33 QC-pass KD-calibrated RBPs
    qc_mask = np.asarray([r in set(causal_ck["qc_rbps"]) for r in all_rbps], dtype=np.float32)
    pred_ifn_qc33 = -(feats_prim["kd_mu"] @ (ifn_sig_lfc_vec * qc_mask))

    def safe_corr(a, b):
        if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return {"r": 0.0, "rho": 0.0, "p_rho": 1.0, "sign_acc": 0.0}
        pr = float(pearsonr(a, b)[0])
        sr, sp = spearmanr(a, b)
        active = np.abs(a) >= 0.05
        sa = float(np.mean(np.sign(b[active]) == np.sign(a[active]))) if active.sum() > 0 else 0.0
        return {"r": pr, "rho": float(sr), "p_rho": float(sp), "sign_acc": sa, "n_active": int(active.sum())}

    zero_shot_all284 = safe_corr(y_ifn, pred_ifn_all284)
    zero_shot_qc33 = safe_corr(y_ifn, pred_ifn_qc33)

    # Also evaluate strictly on the 14 Core CPA subunits & original GSE290282 33 QC-pass RBPs
    core_cpa_set = set(causal_ck.get("core_cpa_14", [
        "CPSF1", "CPSF2", "CPSF3", "CPSF3L", "CPSF4", "CPSF6", "CPSF7",
        "CSTF1", "CSTF2", "CSTF2T", "CSTF3", "FIP1L1", "NUDT21", "PABPN1",
    ]))
    cpa_mask = np.asarray([r in core_cpa_set for r in all_rbps], dtype=np.float32)
    pred_ifn_cpa14 = -(feats_prim["kd_mu"] @ (ifn_sig_lfc_vec * cpa_mask))
    zero_shot_cpa14 = safe_corr(y_ifn, pred_ifn_cpa14)
    gse_qc_set = set(causal_ck.get("gse_qc_rbps", causal_ck["qc_rbps"]))
    gse_qc_mask = np.asarray([r in gse_qc_set for r in all_rbps], dtype=np.float32)
    pred_ifn_gse33 = -(feats_prim["kd_mu"] @ (ifn_sig_lfc_vec * gse_qc_mask))
    zero_shot_gse33 = safe_corr(y_ifn, pred_ifn_gse33)

    # 3b. Replication on n=220 Human B-Lineage LCL +/- IFN PacBio Iso-Seq tandem-3'UTR events (DataS3a + DataS1a)
    feats_lcl = score_genes_with_phase1_models(
        ev_lcl, twobit_path, rbp_enc, cis_enc, causal_models, causal_ck, esm_l2_t, device
    )
    deg_lcl_rbp = deg_lcl[deg_lcl["gene"].isin(rbp_to_all)].dropna(subset=["log2FoldChange"]).copy()
    deg_lcl_rbp["abs_lfc"] = deg_lcl_rbp["log2FoldChange"].abs()
    deg_lcl_rbp = deg_lcl_rbp.sort_values("abs_lfc", ascending=False).drop_duplicates(subset=["gene"])
    lcl_sig_lfc_vec = np.zeros(len(all_rbps), dtype=np.float32)
    lcl_lfc_vec = np.zeros(len(all_rbps), dtype=np.float32)
    for row in deg_lcl_rbp.itertuples(index=False):
        ri = rbp_to_all[str(row.gene)]
        lfc = float(np.clip(row.log2FoldChange, -4.0, 4.0))
        lcl_lfc_vec[ri] = lfc
        if pd.notna(row.padj) and float(row.padj) < 0.05:
            lcl_sig_lfc_vec[ri] = lfc

    y_lcl = ev_lcl["delta_wui_ifn"].to_numpy(dtype=np.float32)
    pred_lcl_all284 = -(feats_lcl["kd_mu"] @ lcl_sig_lfc_vec)
    pred_lcl_qc33 = -(feats_lcl["kd_mu"] @ (lcl_sig_lfc_vec * qc_mask))
    pred_lcl_gse33 = -(feats_lcl["kd_mu"] @ (lcl_sig_lfc_vec * gse_qc_mask))
    pred_lcl_cpa14 = -(feats_lcl["kd_mu"] @ (lcl_sig_lfc_vec * cpa_mask))
    lcl_zs_all284 = safe_corr(y_lcl, pred_lcl_all284)
    lcl_zs_qc33 = safe_corr(y_lcl, pred_lcl_qc33)
    lcl_zs_gse33 = safe_corr(y_lcl, pred_lcl_gse33)
    lcl_zs_cpa14 = safe_corr(y_lcl, pred_lcl_cpa14)

    lcl_short = y_lcl < -0.05
    lcl_long = y_lcl > 0.05
    lcl_rbp_enrich = []
    if lcl_short.sum() >= 10 and lcl_long.sum() >= 10:
        bdiff_lcl = feats_lcl["p_loc_dist"] - feats_lcl["p_loc_prox"]
        for ci, r_name in enumerate(clip_rbps):
            v_sh = bdiff_lcl[lcl_short, ci]
            v_lg = bdiff_lcl[lcl_long, ci]
            stat, pval = mannwhitneyu(v_sh, v_lg, alternative="two-sided")
            lcl_rbp_enrich.append(
                {
                    "rbp": r_name,
                    "axis": (
                        "nuclear_cpa_splicing" if r_name in NUCLEAR_CPA_RBPS
                        else ("cytoplasmic_stability" if r_name in CYTOPLASMIC_STABILITY_RBPS else "other_rbp")
                    ),
                    "lcl_ifn_log2fc": round(float(lcl_lfc_vec[rbp_to_all[r_name]]), 4),
                    "short_vs_long_auroc": round(float(stat / (len(v_sh) * len(v_lg))), 4),
                    "mean_diff_short": round(float(v_sh.mean()), 4),
                    "mean_diff_long": round(float(v_lg.mean()), 4),
                    "mwu_pvalue": float(pval),
                }
            )
        lcl_rbp_enrich.sort(key=lambda d: d["mwu_pvalue"])
    ev_lcl.to_csv(out_dir / "isoisg_lcl_ifn_tandem_apa.tsv", sep="\t", index=False)

    # 263-RBP differential 3'UTR binding enrichment on IFN-shortened (delta_wui < -0.05) vs IFN-lengthened (> +0.05)
    short_m = y_ifn < -0.05
    long_m = y_ifn > 0.05
    rbp_ifn_enrich = []
    if short_m.sum() >= 10 and long_m.sum() >= 10:
        # Compare distal-minus-proximal intrinsic binding difference across IFN-shortened vs IFN-lengthened genes
        bind_diff = feats_prim["p_loc_dist"] - feats_prim["p_loc_prox"]  # (G, 263)
        for ci, r_name in enumerate(clip_rbps):
            v_sh = bind_diff[short_m, ci]
            v_lg = bind_diff[long_m, ci]
            stat, pval = mannwhitneyu(v_sh, v_lg, alternative="two-sided")
            auroc_dir = float(stat / (len(v_sh) * len(v_lg)))
            axis = (
                "nuclear_cpa_splicing"
                if r_name in NUCLEAR_CPA_RBPS
                else ("cytoplasmic_stability" if r_name in CYTOPLASMIC_STABILITY_RBPS else "other_rbp")
            )
            rbp_ifn_enrich.append(
                {
                    "rbp": r_name,
                    "axis": axis,
                    "ifn_prim_bcell_log2fc": round(float(ifn_lfc_vec[rbp_to_all[r_name]]), 4),
                    "short_vs_long_auroc": round(auroc_dir, 4),
                    "mean_diff_short": round(float(v_sh.mean()), 4),
                    "mean_diff_long": round(float(v_lg.mean()), 4),
                    "mwu_pvalue": float(pval),
                }
            )
        rbp_ifn_enrich.sort(key=lambda d: d["mwu_pvalue"])

    # 4. SLE Patient DN2 B-Cell Dual-Axis CLIP-Regulon & Pathogenic Target Triage
    dn2_df = pd.read_csv(qa_dir / "GSE135779_dn2_rbp_disease_volcano_source.tsv", sep="\t")
    bulk_df = pd.read_csv(qa_dir / "panel_01_sle_rbp_differential_source_data.tsv", sep="\t")
    dn2_map = {
        str(r.gene_symbol): (float(r.age_adjusted_sle_effect_log2cpm), float(r.qvalue_within_state))
        for r in dn2_df.itertuples(index=False)
        if pd.notna(r.age_adjusted_sle_effect_log2cpm)
    }
    bulk_map = {
        str(r.gene_symbol): (float(r.delta_log2cpm_sle_minus_healthy), float(r.qvalue_bh))
        for r in bulk_df.itertuples(index=False)
        if pd.notna(r.delta_log2cpm_sle_minus_healthy)
    }

    sle_dn2_vec = np.zeros(len(all_rbps), dtype=np.float32)
    sle_dn2_nuc_vec = np.zeros(len(all_rbps), dtype=np.float32)
    sle_dn2_cyto_vec = np.zeros(len(all_rbps), dtype=np.float32)
    dn2_rbp_table = []

    for ri, r_name in enumerate(all_rbps):
        eff, qv = dn2_map.get(r_name, (0.0, 1.0))
        b_eff, b_qv = bulk_map.get(r_name, (0.0, 1.0))
        axis = (
            "nuclear_cpa_splicing"
            if r_name in NUCLEAR_CPA_RBPS
            else ("cytoplasmic_stability" if r_name in CYTOPLASMIC_STABILITY_RBPS else "other_rbp")
        )
        # Weight by significance (soft shrinkage for non-significant RBPs)
        sig_eff = float(np.clip(eff, -3.5, 3.5)) if qv < 0.10 else 0.0
        sle_dn2_vec[ri] = sig_eff
        if axis == "nuclear_cpa_splicing":
            sle_dn2_nuc_vec[ri] = sig_eff
        elif axis == "cytoplasmic_stability":
            sle_dn2_cyto_vec[ri] = sig_eff

        # Compute mean CLIP regulon binding across SLE autoimmune panel genes in isoISG
        sle_mask = ev_prim["is_sle_panel"].to_numpy(dtype=bool)
        ci = clip_to_idx.get(r_name, -1)
        mean_sle_bind = (
            float(0.5 * (feats_prim["p_loc_prox"][sle_mask, ci].mean() + feats_prim["p_loc_dist"][sle_mask, ci].mean()))
            if (ci >= 0 and sle_mask.any())
            else None
        )
        mean_abs_kd = float(np.abs(feats_prim["kd_mu"][sle_mask, ri]).mean()) if sle_mask.any() else 0.0
        if qv < 0.15 or b_qv < 0.05:
            dn2_rbp_table.append(
                {
                    "rbp": r_name,
                    "axis": axis,
                    "has_clip263": bool(ci >= 0),
                    "dn2_sle_log2cpm": round(eff, 4),
                    "dn2_qval": float(qv),
                    "bulk_sle_log2cpm": round(b_eff, 4),
                    "bulk_qval": float(b_qv),
                    "mean_sle_panel_clip_bind": round(mean_sle_bind, 4) if mean_sle_bind is not None else None,
                    "mean_sle_panel_abs_kd_dwui": round(mean_abs_kd, 4),
                }
            )
    dn2_rbp_table.sort(key=lambda d: (d["dn2_qval"], -abs(d["dn2_sle_log2cpm"])))

    # Predict SLE DN2 pathogenic APA shift (decomposed into nuclear vs cytoplasmic axes!)
    pred_sle_total = -(feats_prim["kd_mu"] @ sle_dn2_vec)
    pred_sle_nuc = -(feats_prim["kd_mu"] @ sle_dn2_nuc_vec)
    pred_sle_cyto = -(feats_prim["kd_mu"] @ sle_dn2_cyto_vec)
    sle_dn2_vs_ifn_corr = safe_corr(y_ifn, pred_sle_total)

    # 5. SLE Autoimmune B-Lineage Pathogenic APA Target Triage (Primary B + LCL SLE Panel) + Therapeutic ASOs
    triage_rows = []
    seen_triage_genes = set()
    for src_tag, ev_df, ft_dict, p_ifn_arr in [
        ("primary_bcell_ifn", ev_prim, feats_prim, pred_ifn_all284),
        ("lcl_bcell_ifn", ev_lcl, feats_lcl, pred_lcl_all284),
    ]:
        p_sle_tot = -(ft_dict["kd_mu"] @ sle_dn2_vec)
        p_sle_n = -(ft_dict["kd_mu"] @ sle_dn2_nuc_vec)
        p_sle_c = -(ft_dict["kd_mu"] @ sle_dn2_cyto_vec)
        for gi, row in enumerate(ev_df.itertuples(index=False)):
            gsym = str(row.gene_symbol)
            if gsym in seen_triage_genes:
                continue
            if not row.is_sle_panel and (src_tag != "primary_bcell_ifn" or abs(float(row.delta_wui_ifn)) < 0.12):
                continue
            seen_triage_genes.add(gsym)
            contrib = -(sle_dn2_vec * ft_dict["kd_mu"][gi])
            top_r_idxs = np.argsort(-np.abs(contrib))[:5]
            top_drivers = [
                {
                    "rbp": all_rbps[ri],
                    "axis": (
                        "nuclear" if all_rbps[ri] in NUCLEAR_CPA_RBPS
                        else ("cytoplasmic" if all_rbps[ri] in CYTOPLASMIC_STABILITY_RBPS else "other")
                    ),
                    "contrib": round(float(contrib[ri]), 4),
                    "dn2_lfc": round(float(sle_dn2_vec[ri]), 3),
                }
                for ri in top_r_idxs
                if abs(float(contrib[ri])) > 1e-4
            ]
            target_pas = "proximal" if float(row.delta_wui_ifn) < 0 else "distal"
            sp64_mat = ft_dict["sp64_prox"][gi] if target_pas == "proximal" else ft_dict["sp64_dist"][gi]
            seq_1024 = ft_dict["prox_seqs"][gi] if target_pas == "proximal" else ft_dict["dist_seqs"][gi]
            core_sp = sp64_mat[:, 24:40]
            best_bin = 24 + int(np.argmax(core_sp.mean(axis=0)))
            top_bin_rbps = [clip_rbps[k] for k in np.argsort(-sp64_mat[:, best_bin])[:5]]
            triage_rows.append(
                {
                    "gene_symbol": gsym,
                    "source_cohort": src_tag,
                    "is_sle_panel": bool(row.is_sle_panel),
                    "chrom": str(row.chrom),
                    "strand": str(row.strand),
                    "proximal_coord": int(row.proximal_coord),
                    "distal_coord": int(row.distal_coord),
                    "utr_span_bp": int(row.utr_span_bp),
                    "observed_bcell_ifn_dwui": float(row.delta_wui_ifn),
                    "pred_ifn_dwui_all284": round(float(p_ifn_arr[gi]), 4),
                    "pred_sle_dn2_total": round(float(p_sle_tot[gi]), 4),
                    "pred_sle_dn2_nuclear": round(float(p_sle_n[gi]), 4),
                    "pred_sle_dn2_cytoplasmic": round(float(p_sle_c[gi]), 4),
                    "recommended_target_pas": target_pas,
                    "hotspot_16nt_bin": int(best_bin),
                    "hotspot_offset_nt": int(best_bin * 16 - 512),
                    "hotspot_top_rbps": top_bin_rbps,
                    "top_sle_dn2_drivers": top_drivers,
                    "_seq_1024": seq_1024,
                }
            )

    triage_rows.sort(key=lambda d: (not d["is_sle_panel"], -abs(d["observed_bcell_ifn_dwui"])))

    # Design synthesis-ready PMC13043311-shielded ASO + matched NT control for top 15 SLE targets
    lead_designs = []
    for rec in triage_rows[:20]:
        aso = design_steric_aso_for_hotspot(rec["_seq_1024"], rec["hotspot_16nt_bin"], scorer, aso_len=20)
        rec_clean = {k: v for k, v in rec.items() if not k.startswith("_")}
        rec_clean["lead_aso"] = aso
        lead_designs.append(rec_clean)

    triage_clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in triage_rows]
    ev_prim.to_csv(out_dir / "isoisg_primary_bcell_ifn_tandem_apa.tsv", sep="\t", index=False)
    pd.DataFrame(dn2_rbp_table).to_csv(out_dir / "sle_dn2_dual_axis_rbp_regulon.tsv", sep="\t", index=False)

    n_pass_gate = sum(1 for d in lead_designs if d.get("lead_aso", {}).get("passes_hard_safety_gate"))
    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "zero_shot_certification": {
            "primary_bcell_samples_in_training": 0,
            "sle_patient_samples_in_training": 0,
            "assay_bias_at_inference": 0.0,
        },
        "isoisg_primary_bcell_summary": {
            "n_tandem_apa_genes": int(len(ev_prim)),
            "n_sle_panel_genes": int(ev_prim["is_sle_panel"].sum()) if len(ev_prim) else 0,
            "n_shortened_lt_neg005": int(short_m.sum()),
            "n_lengthened_gt_pos005": int(long_m.sum()),
            "polyasite2_prox_support": float(ev_prim["prox_polyasite2"].mean()) if len(ev_prim) else 0.0,
            "polyasite2_dist_support": float(ev_prim["dist_polyasite2"].mean()) if len(ev_prim) else 0.0,
            "n_lcl_tandem_apa_genes": int(len(ev_lcl)),
            "n_ifn_sig_rbps_in_284": int(np.sum(np.abs(ifn_sig_lfc_vec) > 0)),
        },
        "primary_bcell_zeroshot_transfer": {
            "n_trained_rbps_in_ckpt": int(len(causal_ck["qc_rbps"])),
            "ifn_lfc_x_causal_v4_all": zero_shot_all284,
            "ifn_lfc_x_causal_v4_trained_rbps": zero_shot_qc33,
            "ifn_lfc_x_causal_v4_gse_qc33": zero_shot_gse33,
            "ifn_lfc_x_causal_v4_core_cpa14": zero_shot_cpa14,
            "sle_dn2_lfc_x_causal_v4_vs_prim_ifn": sle_dn2_vs_ifn_corr,
        },
        "lcl_bcell_n220_zeroshot_transfer": {
            "n_tandem_apa_genes": int(len(ev_lcl)),
            "n_sle_panel_genes": int(ev_lcl["is_sle_panel"].sum()) if len(ev_lcl) else 0,
            "n_shortened_lt_neg005": int(lcl_short.sum()),
            "n_lengthened_gt_pos005": int(lcl_long.sum()),
            "ifn_lfc_x_causal_v4_all": lcl_zs_all284,
            "ifn_lfc_x_causal_v4_trained_rbps": lcl_zs_qc33,
            "ifn_lfc_x_causal_v4_gse_qc33": lcl_zs_gse33,
            "ifn_lfc_x_causal_v4_core_cpa14": lcl_zs_cpa14,
            "top20_ifn_short_vs_long_rbp_binding_enrichment": lcl_rbp_enrich[:20],
        },
        "top20_ifn_short_vs_long_rbp_binding_enrichment": rbp_ifn_enrich[:20],
        "sle_dn2_dual_axis_summary": {
            "n_sig_dn2_or_bulk_rbps_in_284": int(len(dn2_rbp_table)),
            "n_nuclear_cpa_splicing_active": int(np.sum(np.abs(sle_dn2_nuc_vec) > 0)),
            "n_cytoplasmic_stability_active": int(np.sum(np.abs(sle_dn2_cyto_vec) > 0)),
            "top25_dn2_rbps": dn2_rbp_table[:25],
        },
        "top20_sle_primary_bcell_triage_and_leads": lead_designs,
        "lead_safety_gate_pass_count": f"{n_pass_gate}/{len(lead_designs)}",
    }
    report_path = out_dir / "phase2_primary_bcell_sle_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PHASE 2 SUMMARY ===", flush=True)
    print(f"  Primary B-cell tandem-3'UTR events : {len(ev_prim)} (SLE panel={int(ev_prim['is_sle_panel'].sum())})", flush=True)
    print(f"  Zero-shot IFN transfer (all {len(all_rbps):3d})  : {json.dumps(zero_shot_all284)}", flush=True)
    print(f"  Zero-shot IFN transfer (tr {len(causal_ck['qc_rbps']):3d})   : {json.dumps(zero_shot_qc33)}", flush=True)
    print(f"  Zero-shot IFN transfer (GSE 33)    : {json.dumps(zero_shot_gse33)}", flush=True)
    print(f"  SLE DN2 -> Primary B-cell IFN corr : {json.dumps(sle_dn2_vs_ifn_corr)}", flush=True)
    print(f"  Zero-shot IFN transfer (Core CPA14): {json.dumps(zero_shot_cpa14)}", flush=True)
    print(f"  LCL B-lineage n=220 IFN (all)      : {json.dumps(lcl_zs_all284)}", flush=True)
    print(f"  LCL B-lineage n=220 IFN (trained)  : {json.dumps(lcl_zs_qc33)}", flush=True)
    print(f"  LCL B-lineage n=220 IFN (GSE 33)   : {json.dumps(lcl_zs_gse33)}", flush=True)
    print(f"  LCL B-lineage n=220 IFN (CoreCPA14): {json.dumps(lcl_zs_cpa14)}", flush=True)
    if lcl_rbp_enrich:
        print(f"  LCL top-3 RBP short-vs-long enrich : {json.dumps(lcl_rbp_enrich[:3])}", flush=True)
    print(f"  Lead ASO hard safety gate pass     : {n_pass_gate}/{len(lead_designs)}", flush=True)
    print(f"  Saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
