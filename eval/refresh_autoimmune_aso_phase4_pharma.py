#!/usr/bin/env python3
"""
Phase 4 Wave 4: Canonical Terminal-Exon Tandem-3'UTR Autoimmune B-Cell ASO Pipeline
===================================================================================
End-to-end Wave 4 remediation of the autoimmune pharma-grade ASO panel:
  1. `--phase audit` (local, internet required):
       - Queries Ensembl GRCh38 REST (`lookup/symbol/homo_sapiens/<SYM>?expand=1`) across all
         prior + candidate autoimmune/B-cell genes.
       - Enforces strict canonical protein-coding terminal-exon 3'UTR tandem-APA gating:
           * Removes ALL non-3'UTR PolyASite 2.0 clusters (intronic, upstream exon, CDS).
           * Explicitly logs disqualifications (`IFNAR2` intron-8 / dominant-negative `IFNAR2b`
             alternative last exon `ENST00000382264`; `CD40` 817-bp 3'UTR with 141-bp major
             PAS spacing; `IKZF1` sub-distal `50404437` and `50403326` wui_w=0.499 > 0.45;
             plus anti-inflammatory negative-regulator genes such as `TNFAIP3`/A20).
           * Requires `utr_extension_bp >= 500` from target `pPAS` to downstream major `dPAS`,
             and terminal-exon proximal `wui_w <= 0.45` with `pooled_pau >= 0.10`.
       - Tiles 20-nt antisense sequences (`2-nt` step over `offset in [-50, +30]`) around each
         qualifying gene's canonical proximal 3'UTR PAS and applies `nlorem_sequence_audit`.
  2. `--phase gpu` (HPC Slurm `Gnode4090`, strict `float32`, `NVIDIA_TF32_OVERRIDE=0`, offline):
       - Consumes Wave 3 `aso_operator.py` outputs (`M0_raw_seq_mask`, `M1_duplex_weighted_mask`,
         `M2_thermo_opening`, `M3_pure_neural_rbp_evict`, `M3b_plus_masked_h1kb`, 37C
         `PHYSICAL_RT_37C_KCAL=0.61632`, partition-function `fc.pf()` `dg_open_kcal`, pure neural
         `MC16` RBP occlusion, ZERO asymmetric `ds_refold`).
       - Fixes nearest-PAS snapping bug by passing explicit `target_pas_coord` and asserting
         `abs(oligo_mid - target_pas_coord) <= 100`.
       - Scores all passing tiles on Wave 2 frozen `CausalAPA-v2 Phase 3 (B_NAIVE)` + `Phase 2` +
         `Phase 1 f_cis` + `TLR78SafetyScorer`, plus exact 20-nt partition-function Roche net
         duplex energy (`[-38, -24] kcal/mol`) and 6-nt seed unpaired accessibility.
  3. `--phase finalize` (local, internet required):
       - Runs live external annotations (`GGGenome` hg38/2 pre-mRNA/bulge + GENCODE v46 + 5kb
         termination window + ViennaRNA Roche `ddg_roche_margin_kcal`, streaming RefSeq mRNA
         20/1mm/17mer, Ensembl/gnomAD `MAF < 1%` common SNPs, UCSC LiftOver `macFas5` & `mm39`)
         on top Roche-sweet-spot positive-dWUI candidates for the curated 5-gene panel.
       - Selects contiguous `2-4 nt` stepped microwalk trios (5 genes x 3 = 15 active oligos),
         preserves the 2 `MASON` GC-stratified negative controls + `REF-CTRL-MALAT1` (18 rows),
         verifies ALL mandatory Wave 4 assertions, and writes strict RFC-8259 (`allow_nan=False`)
         `results/autoimmune_aso_causal_v2_phase4_pharma_summary.json` and
         `results/wetlab_microwalk_panel_causal_v2_phase4.csv`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.upgrade_aso_pharma_grade_v10_1 import (
    DG_5MC_PER_C,
    DG_MOE_PER_NT,
    DG_PS_PER_LINK,
    ROCHE_OVERBIND_WARN,
    ROCHE_SWEET_HI,
    ROCHE_SWEET_LO,
    audit_premRNA_offtargets_and_mfe_margin,
    build_gencode_premRNA_termwin_index,
    nlorem_sequence_audit,
    query_cross_species_mm,
    query_ensembl_common_snps,
    stream_refseq_offtargets,
    target_cis_motifs,
    to_idt_moe_ps,
)
from immunoaso.device import select_inference_device
from immunoaso.models.aso_operator import (
    MU_HYB_KCAL,
    PHYSICAL_RT_37C_KCAL,
    _compute_bpp_unpaired,
    compute_aso_viennarna_physics,
    evaluate_aso_on_locus,
    rc,
)
from immunoaso.models.causal_apa_v2 import (
    CausalAPAv2Endogenous,
    CausalAPAv2Interventional,
    CisEncoderV2,
)
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024
from immunoaso.models.safety_chem import TLR78SafetyScorer
from immunoaso.twobit import open_twobit

HG38_2BIT = ROOT / "data_raw" / "hg38.2bit"
CAT_V2 = ROOT / "data" / "causal_v2" / "pillar2_multitissue" / "polyasite2_gene_pas_catalog_v2.parquet"
P2_H5 = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_loci.h5"
P2_META = ROOT / "data" / "causal_v2" / "phase2_pack" / "phase2_endogenous_meta.json"
PHARMA_CACHE_V10 = ROOT / "results" / "pharma_grade_upgrade_v10_1.json"

CKPT_FCIS = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
CKPT_P2 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase2_best_ema.pt"
CKPT_P3 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase3_best_ema.pt"
CKPT_TLR78 = ROOT / "checkpoints" / "v2_production" / "tlr78_real_model.pkl"
CSV_TLR78 = ROOT / "data" / "tlr78_real" / "natimmunol2026_tlr78_180_clean.csv"

RUN_DIR = ROOT / "runs" / "phase4_pharma_refresh"
AUDIT_MANIFEST_JSON = RUN_DIR / "phase4_audit_manifest.json"
GPU_SCORED_JSON = RUN_DIR / "phase4_gpu_scored.json"

OUT_PANEL_CSV = ROOT / "results" / "wetlab_microwalk_panel_causal_v2_phase4.csv"
OUT_JSON = ROOT / "results" / "autoimmune_aso_causal_v2_phase4_pharma_summary.json"

# Comprehensive gene audit roster:
# Prior 5 + scan_stats_15targets other 10 + candidate tandem-3'UTR B-cell/immune genes
AUDITED_IMMUNE_GENES = [
    # Prior 5
    "IFNAR1", "IFNAR2", "IKZF1", "MAPK1", "CD40",
    # Other 10 from scan_stats_15targets
    "MAVS", "RUNX1", "STAT1", "STAT6", "TRAF6", "IRF7", "OAS1", "LYN", "GATA3", "DHX9",
    # Prompt B-cell / autoimmune tandem-3'UTR candidates
    "BANK1", "BTK", "IRF5", "FOXP1", "BLK", "TNFAIP3", "JAK1", "SYK", "CXCR4", "ETS1",
    "PRDM1", "REL", "IRF8", "CD19", "BCL6", "TLR7", "TLR9",
    # Additional clinically validated / SLE-RA GWAS pro-inflammatory B-cell / NF-kB / BCR targets
    "UBE2L3", "TNFRSF13C", "MAP3K7", "IRAK4", "MALT1", "BIRC3", "HMGB1", "MAPK8", "BACH2",
]

# Therapeutic directionality exclusions: anti-inflammatory brakes where 3'UTR lengthening /
# destabilization would exacerbate autoimmunity (mirroring IFNAR2b BIO-P0-1 check).
ANTI_INFLAMMATORY_DIRECTION_EXCLUDE = {
    "TNFAIP3": "Anti-inflammatory NF-kB negative regulator (A20); 3'UTR lengthening/destabilization risks worsening autoimmunity",
    "BACH2": "Anti-inflammatory B-cell/Treg homeostasis repressor; dampening BACH2 risks promoting autoreactive plasma-cell differentiation",
}

GENE_TIERS = {
    "IFNAR1": ("Tier1_Lead", "Tier-1 Lead (SLE Type-I IFN Receptor, Anifrolumab-validated, chr21 ZL)"),
    "MAPK1": ("RA_Restricted", "Indication-Restricted (RA Synovial/Macrophage & BCR ERK2, chr22 ZL)"),
    "UBE2L3": ("Tier1_Lead", "Tier-1 Lead (SLE/RA GWAS B-Cell LUBAC/NF-kB Hub, chr22 ZL)"),
    "TNFRSF13C": ("Tier1_Lead", "Tier-1 Lead (SLE B-Cell BAFF-R, Belimumab/Ianalumab-validated, chr22 ZL)"),
    "MAVS": ("Tier1_Lead", "Tier-1 Lead (SLE Innate RNA->Type-I IFN Adaptor, +8.1kb 3'UTR, chr20 ZL)"),
    "MALT1": ("Tier1_Lead", "Tier-1 Lead (BCR->CBM->NF-kB Signalosome Paracaspase, chr18 ZL)"),
    "PRDM1": ("Tier1_Lead", "Tier-1 Lead (SLE GWAS Plasma-Cell Master TF BLIMP-1, chr6)"),
    "TRAF6": ("Tier1_Lead", "Tier-1 Lead (TLR7/CD40->NF-kB E3 Ubiquitin Ligase, chr11)"),
    "IRAK4": ("Tier1_Lead", "Tier-1 Lead (SLE/RA Clinical TLR7/8-MyD88 Kinase, chr12)"),
    "MAP3K7": ("Tier1_Lead", "Tier-1 Lead (BCR/TLR->NF-kB TAK1 Kinase, chr6)"),
    "BIRC3": ("Secondary_Target", "Secondary Target (NF-kB cIAP2 Survival Adaptor, chr11)"),
    "RUNX1": ("Secondary_Target", "Secondary Target (Autoimmune GWAS TF, chr21 ZL)"),
    "HMGB1": ("Secondary_Target", "Secondary Target (SLE Nuclear Alarmin / TLR4-RAGE Ligand, chr13)"),
    "MAPK8": ("Secondary_Target", "Secondary Target (JNK1 Inflammatory Kinase, chr10)"),
}

DEFAULT_PANEL_5 = ["IFNAR1", "MAPK1", "UBE2L3", "PRDM1", "MAP3K7"]

_WORKER_TB = None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False)
    # Round-trip sanity check to enforce strict RFC-8259 compliance
    json.loads(text)
    path.write_text(text, encoding="utf-8")


def fetch_ensembl_symbol(sym: str, cache_dir: Path) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"{sym}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    url = f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{sym}?expand=1;content-type=application/json"
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "CausalAPA-v2-Wave4Audit/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cf.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.15)
            return data
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Ensembl REST lookup failed for {sym}: {last_err}")


def compute_roche_true20(
    dg_duplex: float,
    dg_open_true20: float,
    dg_self: float,
    dg_moe: float,
    dg_5mc: float,
    dg_ps: float,
) -> tuple[float, bool]:
    dg_net = (
        float(dg_duplex)
        + float(dg_open_true20)
        + max(0.0, -float(dg_self))
        + float(dg_moe)
        + float(dg_5mc)
        + float(dg_ps)
    )
    return round(dg_net, 2), bool(ROCHE_SWEET_LO <= dg_net <= ROCHE_SWEET_HI)


def tile_genomic_span_from_ppas(strand: str, ppas_1based: int, offset_5to3: int, length: int = 20) -> tuple[int, int]:
    """
    Exact inverse of `aso_operator.map_genomic_span_to_1024`:
    maps 5'->3' sense offset relative to cleavage site (idx 512) to 0-based half-open [s0, e0).
    """
    cs0 = int(ppas_1based) - 1
    if strand == "+":
        s0 = cs0 + int(offset_5to3)
        e0 = s0 + int(length)
    else:
        e0 = cs0 + 1 - int(offset_5to3)
        s0 = e0 - int(length)
    return int(s0), int(e0)


def run_phase_audit(cache_dir: Path, out_manifest: Path) -> None:
    t0 = time.time()
    print("=== [Wave 4 Phase 1: Ensembl GRCh38 Canonical Terminal-Exon 3'UTR Audit & Tiling] ===", flush=True)
    cat = pd.read_parquet(CAT_V2)
    tb = open_twobit(str(HG38_2BIT))

    isoform_audit: dict[str, Any] = {}
    qualifying_loci: dict[str, Any] = {}
    disqualifications: list[dict[str, Any]] = []

    for sym in AUDITED_IMMUNE_GENES:
        d = fetch_ensembl_symbol(sym, cache_dir)
        txs = [t for t in d.get("Transcript", []) if t.get("biotype") == "protein_coding"]
        canon = next((t for t in txs if t.get("is_canonical") == 1), None)
        if canon is None and txs:
            canon = max(txs, key=lambda t: int(t.get("end", 0)) - int(t.get("start", 0)))
        if canon is None:
            isoform_audit[sym] = {"status": "NO_PROTEIN_CODING_TX", "qualifies": False}
            continue

        sd = "+" if int(canon["strand"]) == 1 else "-"
        ch = "chr" + str(d["seq_region_name"])
        exons = sorted(canon["Exon"], key=lambda e: int(e["start"]))
        term_ex = exons[-1] if sd == "+" else exons[0]
        te_s, te_e = int(term_ex["start"]), int(term_ex["end"])
        tr = canon.get("Translation") or {}
        cds_start = int(tr.get("start", te_s))
        cds_end = int(tr.get("end", te_e))
        if sd == "+":
            # Canonical terminal exon 3'UTR: [cds_end + 1, tx_end] (1-based)
            utr3_s = max(te_s, cds_end + 1)
            utr3_e = te_e
        else:
            # On '-' strand, Translation['start'] is genomic stop-codon coordinate; 3'UTR is [tx_start, cds_start - 1]
            # Wait: if stop codon is in an upstream exon (cds_start > te_e), whole terminal exon is 3'UTR.
            utr3_s = te_s
            utr3_e = min(te_e, cds_start - 1) if cds_start <= te_e else te_e
        utr3_len_bp = max(0, utr3_e - utr3_s + 1) if utr3_e >= utr3_s else 0

        sub = cat[cat["gene_symbol"] == sym].sort_values("pooled_total_tpm", ascending=False)
        if len(sub) == 0:
            isoform_audit[sym] = {
                "ensg": str(d.get("id", "")),
                "chrom": ch,
                "strand": sd,
                "canonical_transcript": str(canon["id"]),
                "canonical_protein_aa": int(tr.get("length", 0)),
                "n_exons_canonical": len(exons),
                "terminal_exon_1based": [te_s, te_e],
                "cds_bounds_1based": [cds_start, cds_end],
                "canonical_3utr_1based": [utr3_s, utr3_e],
                "canonical_3utr_len_bp": int(utr3_len_bp),
                "in_polyasite2_catalog": False,
                "qualifies_canonical_tandem_3utr": False,
                "disqualification_reason": "Not present in PolyASite 2.0 multi-PAS gene catalog v2",
            }
            continue

        row = sub.iloc[0]
        raw_coords = [int(x) for x in json.loads(row["pas_coords_json"])]
        raw_paus = [float(x) for x in json.loads(row["pooled_pau_json"])]
        pairs = sorted(zip(raw_coords, raw_paus), key=lambda z: z[0], reverse=(sd == "-"))

        # Strict canonical terminal-exon 3'UTR membership:
        # Must lie strictly downstream of stop codon AND inside canonical terminal exon
        # (allowing +50 bp 3' cleavage-site fuzz beyond annotated tx_end, ZERO upstream/intronic/CDS allowance).
        utr_pairs = []
        excluded_clusters = []
        for c, p in pairs:
            if sd == "+":
                in_utr = (utr3_s <= c <= utr3_e + 50)
            else:
                in_utr = (utr3_s - 50 <= c <= utr3_e)
            if in_utr:
                utr_pairs.append((c, p))
            else:
                # Classify excluded site
                if (sd == "+" and c < te_s) or (sd == "-" and c > te_e):
                    loc_cls = "UPSTREAM_INTRON_OR_EXON_OR_ALE"
                elif cds_start <= c <= cds_end:
                    loc_cls = "CDS_INTERNAL"
                else:
                    loc_cls = "DOWNSTREAM_INTERGENIC"
                excluded_clusters.append({"coord": int(c), "raw_pau": round(float(p), 4), "location": loc_cls})

        tot_utr_pau = sum(p for _, p in utr_pairs)
        utr_coords = [int(c) for c, _ in utr_pairs]
        utr_paus_renorm = [float(p / tot_utr_pau) for _, p in utr_pairs] if tot_utr_pau > 0 else []
        utr_span = abs(utr_coords[-1] - utr_coords[0]) if len(utr_coords) >= 2 else 0
        wui_ws = [abs(c - utr_coords[0]) / max(utr_span, 1) for c in utr_coords] if len(utr_coords) >= 2 else [0.0] * len(utr_coords)

        # Find best qualifying proximal PAS in canonical terminal-exon 3'UTR:
        #   - terminal-exon wui_w <= 0.45
        #   - pooled_pau (both raw and renormalized) >= 0.10
        #   - downstream major distal PAS (renorm_pau >= 0.10) with utr_extension_bp >= 500
        qual_cands = []
        for idx, (c, p_raw) in enumerate(utr_pairs[:-1]):
            w_i = wui_ws[idx]
            p_ren = utr_paus_renorm[idx]
            major_down = [
                (j, utr_coords[j], utr_paus_renorm[j], abs(utr_coords[j] - c))
                for j in range(idx + 1, len(utr_pairs))
                if abs(utr_coords[j] - c) >= 500 and utr_paus_renorm[j] >= 0.10
            ]
            if w_i <= 0.45 and p_raw >= 0.10 and p_ren >= 0.10 and major_down:
                dj, dc, dp, ext = major_down[-1]
                qual_cands.append({
                    "ppas_idx": idx,
                    "ppas_coord": int(c),
                    "ppas_wui_w": round(float(w_i), 4),
                    "ppas_pooled_pau_raw": round(float(p_raw), 4),
                    "ppas_pooled_pau_utr": round(float(p_ren), 4),
                    "dpas_idx": dj,
                    "dpas_coord": int(dc),
                    "dpas_pooled_pau_utr": round(float(dp), 4),
                    "utr_extension_bp": int(ext),
                })

        # Special explicit forensic audit records for BIO-P0-1 / BIO-P0-2 genes
        extra_notes = []
        if sym == "IFNAR2":
            alt_tx = next((t for t in txs if t["id"] == "ENST00000382264"), None)
            extra_notes.append(
                f"DISQUALIFIED (BIO-P0-1): Prior target PAS chr21:33262756 lies inside Intron 8 of canonical "
                f"ENST00000342136 (Exon 8 end=33260727, Exon 9 start=33262793, 515aa IFNAR2c) and terminates "
                f"alternative dominant-negative isoform ENST00000382264 (IFNAR2b, {alt_tx['Translation']['length'] if alt_tx and alt_tx.get('Translation') else 331}aa). "
                f"Blocking 33262756 risks suppressing dominant-negative IFNAR2b / shifting toward pro-inflammatory IFNAR2c. "
                f"After removing intronic/ALE sites, canonical 3'UTR has no proximal PAS >= 0.10 PAU (90.3% distal 33265675)."
            )
        elif sym == "CD40":
            extra_notes.append(
                "DISQUALIFIED (BIO-P0-2): Canonical 3'UTR is only 817-818 bp (46129041-46129858) with major proximal "
                "PAS 46129533 (60.9%) and major distal PAS 46129674 (31.3%) separated by only 141 bp (< 500 bp gate); "
                "upstream CDS cluster 46128981 removed."
            )
        elif sym == "IKZF1":
            extra_notes.append(
                "DISQUALIFIED (BIO-P0-2): Prior sub-distal PAS 50404437 lies at wui_w=0.813 (3,810 bp into 4.5 kb 3'UTR, "
                "661 bp from distal end -> negative dWUI). Even upstream major proximal PAS 50403326 (PAU=0.212) has "
                "terminal-exon wui_w=0.499 (> 0.45 gate) due to canonical upstream cluster 50401560."
            )
        if sym in ANTI_INFLAMMATORY_DIRECTION_EXCLUDE:
            extra_notes.append(f"DISQUALIFIED (THERAPEUTIC_DIRECTION): {ANTI_INFLAMMATORY_DIRECTION_EXCLUDE[sym]}")

        # Check isoform safety across ALL Ensembl protein-coding transcripts
        selected_ppas = None
        qualifies = False
        disq_reason = None
        if sym in ANTI_INFLAMMATORY_DIRECTION_EXCLUDE:
            disq_reason = ANTI_INFLAMMATORY_DIRECTION_EXCLUDE[sym]
        elif qual_cands:
            # Prefer highest proximal PAU (with tie-break on larger UTR extension)
            selected_ppas = max(qual_cands, key=lambda x: (x["ppas_pooled_pau_utr"], x["utr_extension_bp"]))
            qualifies = True
        else:
            if extra_notes:
                disq_reason = " | ".join(extra_notes)
            elif len(utr_coords) < 2:
                disq_reason = f"Fewer than 2 PAS clusters inside canonical terminal-exon 3'UTR (k_utr={len(utr_coords)})"
            else:
                disq_reason = "No canonical terminal-exon proximal PAS satisfies wui_w<=0.45, pooled_pau>=0.10, and downstream major dPAS >=500 bp"

        isoform_conflicts = []
        if selected_ppas is not None:
            pp = selected_ppas["ppas_coord"]
            for t in txs:
                tex = sorted(t["Exon"], key=lambda e: int(e["start"]))
                ttr = t.get("Translation") or {}
                tc_lo, tc_hi = int(ttr.get("start", 0)), int(ttr.get("end", 0))
                t_term = tex[-1] if sd == "+" else tex[0]
                in_t_utr = (sd == "+" and max(t_term["start"], tc_hi) < pp <= t_term["end"] + 50) or (
                    sd == "-" and t_term["start"] - 50 <= pp < min(t_term["end"], tc_lo)
                )
                if not in_t_utr and int(t["start"]) <= pp <= int(t["end"]):
                    in_ex = any(int(e["start"]) <= pp <= int(e["end"]) for e in tex)
                    in_cds = tc_lo <= pp <= tc_hi
                    if in_cds or not in_ex:
                        isoform_conflicts.append(f"{t['id']}({'CDS' if in_cds else 'intron/nonterm'})")

        rec = {
            "ensg": str(d.get("id", "")),
            "chrom": ch,
            "strand": sd,
            "split": str(row["split"]),
            "zero_leakage_chr20_22": ch in ("chr20", "chr21", "chr22"),
            "pooled_total_tpm": round(float(row["pooled_total_tpm"]), 2),
            "canonical_transcript": str(canon["id"]),
            "canonical_protein_aa": int(tr.get("length", 0)),
            "n_exons_canonical": len(exons),
            "terminal_exon_1based": [te_s, te_e],
            "cds_bounds_1based": [cds_start, cds_end],
            "canonical_3utr_1based": [utr3_s, utr3_e],
            "canonical_3utr_len_bp": int(utr3_len_bp),
            "in_polyasite2_catalog": True,
            "n_pas_raw": len(pairs),
            "n_pas_canonical_3utr": len(utr_coords),
            "excluded_non_3utr_clusters": excluded_clusters,
            "canonical_3utr_pas_coords_5to3": utr_coords,
            "canonical_3utr_pooled_pau_renorm": [round(float(x), 4) for x in utr_paus_renorm],
            "canonical_3utr_wui_weights": [round(float(x), 4) for x in wui_ws],
            "selected_tandem_pair": selected_ppas,
            "other_pc_isoform_conflicts": isoform_conflicts,
            "qualifies_canonical_tandem_3utr": bool(qualifies),
            "disqualification_reason": disq_reason,
            "forensic_notes": extra_notes,
        }
        isoform_audit[sym] = rec

        if not qualifies:
            if sym in ("IFNAR2", "CD40", "IKZF1") or sym in ANTI_INFLAMMATORY_DIRECTION_EXCLUDE:
                disqualifications.append({
                    "gene": sym,
                    "chrom": ch,
                    "strand": sd,
                    "canonical_transcript": str(canon["id"]),
                    "canonical_3utr_1based": [utr3_s, utr3_e],
                    "canonical_3utr_len_bp": int(utr3_len_bp),
                    "reason": disq_reason,
                })
            continue

        # Tile 20-nt ASOs (2-nt step over offset in [-50, +30]) around target pPAS
        ppas = selected_ppas["ppas_coord"]
        tiles = []
        n_total_tiles = 0
        for off in range(-50, 31, 2):
            s0, e0 = tile_genomic_span_from_ppas(sd, ppas, off, length=20)
            gseq = tb[ch][s0:e0].upper()
            if len(gseq) != 20 or "N" in gseq:
                continue
            n_total_tiles += 1
            tgt_sense = rc(gseq) if sd == "-" else gseq
            aso_dna = rc(tgt_sense)
            nl = nlorem_sequence_audit(aso_dna)
            n_c = aso_dna.count("C")
            dg_moe = round(DG_MOE_PER_NT * 20, 2)
            dg_5mc = round(DG_5MC_PER_C * n_c, 2)
            dg_ps = round(DG_PS_PER_LINK * 19, 2)
            tiles.append({
                "gene": sym,
                "chrom": ch,
                "strand": sd,
                "offset_from_ppas": int(off),
                "target_pas_coord": int(ppas),
                "target_hg38_start": int(s0),
                "target_hg38_end": int(e0),
                "target_hg38_coord": f"{ch}:{s0}-{e0}({sd})",
                "target_sense_5to3": tgt_sense,
                "aso_seq_5to3": aso_dna,
                "idt_2moe_5mc_ps": to_idt_moe_ps(aso_dna),
                "dg_moe_kcal": dg_moe,
                "dg_5mc_kcal": dg_5mc,
                "dg_ps_penalty_kcal": dg_ps,
                "cis_motifs": target_cis_motifs(aso_dna),
                **nl,
            })
        n_nl_pass = sum(1 for t in tiles if t["nlorem_seq_pass"])
        qualifying_loci[sym] = {
            "gene": sym,
            "ensg": rec["ensg"],
            "chrom": ch,
            "strand": sd,
            "split": rec["split"],
            "zero_leakage_chr20_22": rec["zero_leakage_chr20_22"],
            "pooled_total_tpm": rec["pooled_total_tpm"],
            "canonical_transcript": rec["canonical_transcript"],
            "terminal_exon_1based": rec["terminal_exon_1based"],
            "canonical_3utr_1based": rec["canonical_3utr_1based"],
            "canonical_3utr_len_bp": rec["canonical_3utr_len_bp"],
            "pas_coords_5to3": utr_coords,
            "pooled_pau_utr": [round(float(x), 4) for x in utr_paus_renorm],
            "wui_weights_utr": [round(float(x), 4) for x in wui_ws],
            "target_pas_coord": int(ppas),
            "target_pas_idx": int(selected_ppas["ppas_idx"]),
            "distal_pas_coord": int(selected_ppas["dpas_coord"]),
            "utr_extension_bp": int(selected_ppas["utr_extension_bp"]),
            "ppas_wui_w": float(selected_ppas["ppas_wui_w"]),
            "ppas_pooled_pau": float(selected_ppas["ppas_pooled_pau_utr"]),
            "n_excluded_non_3utr_clusters": len(excluded_clusters),
            "n_tiles_scanned": n_total_tiles,
            "n_nlorem_pass": n_nl_pass,
            "tiles": tiles,
        }
        print(
            f"  [QUALIFY {sym:<10s}] {ch}({sd}) split={rec['split']:<5s} canon={rec['canonical_transcript']} "
            f"K_utr={len(utr_coords):2d}(excl={len(excluded_clusters)}) | pPAS={ppas}(w={selected_ppas['ppas_wui_w']:.2f},pau={selected_ppas['ppas_pooled_pau_utr']:.2f}) "
            f"-> dPAS={selected_ppas['dpas_coord']}(+{selected_ppas['utr_extension_bp']}bp) | tiles_nlorem={n_nl_pass}/{n_total_tiles}",
            flush=True,
        )

    manifest = {
        "meta": {
            "phase": "audit",
            "n_genes_audited": len(AUDITED_IMMUNE_GENES),
            "n_genes_qualified": len(qualifying_loci),
            "qualified_genes": list(qualifying_loci.keys()),
            "tiling_offsets_5to3": [-50, 30, 2],
            "gates": {
                "canonical_last_exon_3utr_only": True,
                "utr_extension_bp_min": 500,
                "ppas_wui_w_max": 0.45,
                "ppas_pooled_pau_min": 0.10,
                "dpas_pooled_pau_min": 0.10,
            },
            "elapsed_s": round(time.time() - t0, 1),
        },
        "ensembl_grch38_isoform_audit": isoform_audit,
        "explicit_disqualifications": disqualifications,
        "qualifying_loci": qualifying_loci,
    }
    _write_strict_json(out_manifest, manifest)
    print(f"\n=== SAVED AUDIT MANIFEST ({len(qualifying_loci)}/{len(AUDITED_IMMUNE_GENES)} qualified) -> {out_manifest} in {manifest['meta']['elapsed_s']}s ===", flush=True)


def _init_fold_worker() -> None:
    global _WORKER_TB
    _WORKER_TB = open_twobit(str(HG38_2BIT))


def _fold_candidate_job(item):
    import RNA

    ckey, linfo, aso_seq, s0, e0 = item
    th = compute_aso_viennarna_physics(
        _WORKER_TB,
        linfo["chrom"],
        linfo["strand"],
        linfo["pas_coords_5to3"],
        aso_seq,
        int(s0),
        int(e0),
    )
    # Also compute exact homodimer energy & 6-nt seed unpaired accessibility from fc.pf()
    aso_rna = aso_seq.upper().replace("T", "U")
    _, dg_dimer = RNA.cofold(f"{aso_rna}&{aso_rna}")
    ch_len = len(_WORKER_TB[linfo["chrom"]])
    lo = max(0, int(s0) - 150)
    hi = min(ch_len, int(e0) + 150)
    raw_s = _WORKER_TB[linfo["chrom"]][lo:hi].upper()
    ctx_sense = rc(raw_s) if linfo["strand"] == "-" else raw_s
    ctx_rna = ctx_sense.replace("T", "U")
    if linfo["strand"] == "+":
        t_s, t_e = int(s0) - lo, int(e0) - lo
    else:
        t_s, t_e = hi - int(e0), hi - int(s0)
    _, p_unp_wt = _compute_bpp_unpaired(ctx_rna, hc_up=None, max_bp_span=150)
    p_unp_tgt = p_unp_wt[t_s:t_e]
    max_seed_unp = float(max(p_unp_tgt[i : i + 6].mean() for i in range(max(1, len(p_unp_tgt) - 5))))
    return ckey, th, round(float(dg_dimer), 2), round(max_seed_unp, 4)


@torch.no_grad()
def run_phase_gpu(manifest_path: Path, out_gpu_path: Path, device_arg: str, mask_mode: str, genes_filter: list[str] | None) -> None:
    t0 = time.time()
    # Enforce strict float32 determinism on NVIDIA GPUs
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = select_inference_device(device_arg)
    print(f"=== [Wave 4 Phase 2: HPC GPU Scoring | CausalAPA-v2 Phase 3 (B_NAIVE) + TLR7/8 | device={device} | mask={mask_mode}] ===", flush=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    qual_loci = manifest["qualifying_loci"]
    target_genes = genes_filter if genes_filter else list(qual_loci.keys())
    for g in target_genes:
        assert g in qual_loci, f"Gene {g} not in qualified canonical terminal-exon 3'UTR loci!"

    meta2 = json.loads(P2_META.read_text(encoding="utf-8"))
    with h5py.File(P2_H5, "r") as hf:
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).to(device, dtype=torch.float32)
    rbp126 = list(meta2["rbp_126_names"])
    wb_idx = meta2["gtex_tissues"].index("Whole_Blood")

    ck_fc = torch.load(CKPT_FCIS, map_location="cpu", weights_only=False)
    fcis = CisEncoderV2(**ck_fc["config"]).to(device, dtype=torch.float32).eval()
    fcis.load_state_dict(ck_fc["model_state_dict"], strict=True)

    ck_rbp = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(
        n_rbps=len(ck_rbp["rbps"]),
        d_model=int(ck_rbp["d_model"]),
        seq_len=int(ck_rbp["seq_len"]),
    ).to(device, dtype=torch.float32).eval()
    rbp.load_state_dict(ck_rbp["model"], strict=True)

    ck_p2 = torch.load(CKPT_P2, map_location="cpu", weights_only=False)
    p2 = CausalAPAv2Endogenous(**ck_p2["config"]).to(device, dtype=torch.float32).eval()
    p2.load_state_dict(ck_p2["model_state_dict"], strict=True)

    ck_p3 = torch.load(CKPT_P3, map_location="cpu", weights_only=False)
    p3 = CausalAPAv2Interventional(**ck_p3["config"]).to(device, dtype=torch.float32).eval()
    p3.load_state_dict(ck_p3["model_state_dict"], strict=True)

    tlr_scorer = TLR78SafetyScorer(CKPT_TLR78, clean_csv=CSV_TLR78)

    # Primary Human B_NAIVE state (im_state = 2) anchored on GTEx Whole_Blood
    a_b2, gl_b2 = p2.get_immune_activity(torch.tensor([2], device=device), gtex_rbp_z[wb_idx], use_delta=True)
    a_b3, gl_b3 = p3.get_immune_activity(torch.tensor([2], device=device), gtex_rbp_z[wb_idx], use_delta=True)

    tb = open_twobit(str(HG38_2BIT))

    # Build parallel ViennaRNA partition-function folding jobs for ALL nlorem-passing tiles
    unique_jobs = {}
    for g in target_genes:
        linfo = qual_loci[g]
        for tile in linfo["tiles"]:
            if not tile["nlorem_seq_pass"]:
                continue
            ck = (g, str(tile["aso_seq_5to3"]).upper(), int(tile["target_hg38_start"]), int(tile["target_hg38_end"]))
            unique_jobs[ck] = (ck, linfo, ck[1], ck[2], ck[3])

    job_list = list(unique_jobs.values())
    workers = min(max(1, len(job_list)), int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    thermo_cache = {}
    t_fold = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_fold_worker) as pool:
            for ck, th, dg_dimer, max_seed_unp in pool.map(_fold_candidate_job, job_list):
                thermo_cache[ck] = (th, dg_dimer, max_seed_unp)
    else:
        _init_fold_worker()
        for item in job_list:
            ck, th, dg_dimer, max_seed_unp = _fold_candidate_job(item)
            thermo_cache[ck] = (th, dg_dimer, max_seed_unp)
    print(f"  [ViennaRNA PF true20] Folded {len(thermo_cache)} nlorem-passing ASOs across {workers} workers in {time.time() - t_fold:.1f}s", flush=True)

    scored_by_gene: dict[str, list[dict[str, Any]]] = {}
    gene_summaries: dict[str, dict[str, Any]] = {}

    for g in target_genes:
        linfo = qual_loci[g]
        pas_coords = [int(x) for x in linfo["pas_coords_5to3"]]
        target_pas_coord = int(linfo["target_pas_coord"])
        # Explicit target_pas_coord lookup — NEVER snap blindly to nearest PAS!
        assert target_pas_coord in pas_coords, f"{g}: target_pas_coord {target_pas_coord} not in {pas_coords}"
        t_idx = pas_coords.index(target_pas_coord)

        scored_tiles = []
        for tile in linfo["tiles"]:
            if not tile["nlorem_seq_pass"]:
                continue
            aso_seq = str(tile["aso_seq_5to3"]).upper()
            s0, e0 = int(tile["target_hg38_start"]), int(tile["target_hg38_end"])
            oligo_mid = 0.5 * (s0 + e0)
            assert abs(oligo_mid - float(target_pas_coord)) <= 100.0, (
                f"Snapping guard failed for {g} {aso_seq}: |{oligo_mid} - {target_pas_coord}| > 100"
            )
            ckey = (g, aso_seq, s0, e0)
            th_obj, dg_dimer, max_seed_unp = thermo_cache[ckey]

            ev = evaluate_aso_on_locus(
                tb=tb,
                chrom=linfo["chrom"],
                strand=linfo["strand"],
                pas_coords_5to3=pas_coords,
                target_pas_idx=t_idx,
                aso_seq_5to3=aso_seq,
                aso_s0=s0,
                aso_e0=e0,
                fcis_model=fcis,
                rbp_model=rbp,
                p2_model=p2,
                p3_model=p3,
                ap2_model=None,
                polya_model=None,
                state_a_p2=a_b2,
                state_gl_p2=gl_b2,
                state_a_p3=a_b3,
                state_gl_p3=gl_b3,
                rbp_names=rbp126,
                thermo=th_obj,
                device=device,
                mask_mode=mask_mode,
            )

            p3_m = ev["models"]["phase3_causal_apa_v2"]
            p2_m = ev["models"]["phase2_causal_apa_v2"]
            m0 = p3_m["M0_raw_seq_mask"]
            m1 = p3_m["M1_duplex_weighted_mask"]
            m2 = p3_m["M2_thermo_opening"]
            m3 = p3_m["M3_pure_neural_rbp_evict"]
            m3b = p3_m["M3b_plus_masked_h1kb"]
            p1 = ev["models"]["phase1_fcis_thermo"]
            th = ev["thermo"]

            roche_t20, sweet_t20 = compute_roche_true20(
                th["dg_duplex_kcal"],
                th["dg_open_kcal"],
                th["dg_self_kcal"],
                tile["dg_moe_kcal"],
                tile["dg_5mc_kcal"],
                tile["dg_ps_penalty_kcal"],
            )
            overbind_warn = bool(roche_t20 < ROCHE_OVERBIND_WARN)
            thermo_gate_pass = bool(
                th["dg_self_kcal"] >= -3.5
                and dg_dimer >= -14.0
                and sweet_t20
                and max_seed_unp >= 0.25
            )
            tlr_rep = tlr_scorer.score_aso(aso_seq, chem_pat="M" * len(aso_seq), use_5mc=True)

            rec = {
                **tile,
                "canonical_transcript": linfo["canonical_transcript"],
                "utr_extension_bp": int(linfo["utr_extension_bp"]),
                "ppas_wui_w": float(linfo["ppas_wui_w"]),
                "ppas_pooled_pau": float(linfo["ppas_pooled_pau"]),
                "target_pas_idx": int(t_idx),
                "n_pas_locus": len(pas_coords),
                "oligo_dist_to_target_pas_bp": round(abs(oligo_mid - float(target_pas_coord)), 1),
                # Partition-function 37C thermodynamics
                "dg_duplex_kcal": th["dg_duplex_kcal"],
                "p3_dg_open_true20_kcal": th["dg_open_kcal"],
                "p3_dg_open_mfe_true20_kcal": th["dg_open_mfe_kcal"],
                "dg_aso_self_kcal": th["dg_self_kcal"],
                "dg_aso_dimer_kcal": dg_dimer,
                "p3_dg_eff_true20_kcal": th["dg_eff_kcal"],
                "p3_theta_seq_only": th["theta_seq_only"],
                "p3_theta_thermo": th["theta_thermo"],
                "p3_flank_max_abs_dbpp_true20": th["flank_max_abs_dbpp"],
                "mean_target_unpaired_prob": th["mean_tgt_unp_wt"],
                "max_seed_unpaired_prob": max_seed_unp,
                "p3_roche_dg_net_true20_kcal": roche_t20,
                "p3_in_roche_sweet_spot_true20": sweet_t20,
                "high_affinity_offtarget_warning": overbind_warn,
                "thermo_gate_pass": thermo_gate_pass,
                # Wave 3 Pure-Neural Phase 3 (B_NAIVE) causal APA ablation ladder (ZERO asymmetric ds_refold!)
                "p3_bnaive_wt_target_pau": m3["wt_target_pau"],
                "p3_bnaive_wt_wui": m3["wt_wui"],
                "p3_bnaive_m0_pau_drop": m0["target_pau_drop"],
                "p3_bnaive_m1_pau_drop": m1["target_pau_drop"],
                "p3_bnaive_m2_pau_drop": m2["target_pau_drop"],
                "p3_bnaive_m3_pau_drop": m3["target_pau_drop"],
                "p3_bnaive_m3_logit_drop": m3["target_logit_drop"],
                "p3_bnaive_m3_delta_wui": m3["delta_wui"],
                "p3_bnaive_m3b_pau_drop": m3b["target_pau_drop"],
                "p3_bnaive_m3b_delta_wui": m3b["delta_wui"],
                # Phase 2 & Phase 1 cross-model confirmation
                "p2_bnaive_m3_pau_drop": p2_m["M3_pure_neural_rbp_evict"]["target_pau_drop"],
                "p2_bnaive_m3_delta_wui": p2_m["M3_pure_neural_rbp_evict"]["delta_wui"],
                "p1_fcis_strength_drop": p1["target_strength_drop"],
                "p1_fcis_delta_wui": p1["delta_wui"],
                "p3_top_evicted_rbps": "; ".join(f"{r}(-{v:.2f})" for r, v in ev["top_evicted_rbps"][:3]) or "Core_CPA_Steric",
                # Real 2026 Nature Immunology TLR7/8/PBMC IFN-a Safety Scorer
                "tlr78_stealth_v2": tlr_rep.stealth_v2,
                "tlr78_mean_htlr7": tlr_rep.mean_htlr7,
                "tlr78_max_htlr8": tlr_rep.max_htlr8,
                "tlr78_mean_pbmc_ifna": tlr_rep.mean_pbmc_ifna,
                "tlr78_is_tlr8_hazard": bool(tlr_rep.is_tlr8_hazard),
            }
            scored_tiles.append(rec)

        scored_by_gene[g] = scored_tiles
        valid_pos = [
            x for x in scored_tiles
            if x["p3_in_roche_sweet_spot_true20"]
            and x["p3_bnaive_m3_delta_wui"] > 0.0
            and x["p3_bnaive_m3_pau_drop"] > 0.0
            and not x["tlr78_is_tlr8_hazard"]
        ]
        # Count contiguous 2-4 nt valid trios
        by_off = sorted(valid_pos, key=lambda z: z["offset_from_ppas"])
        n_trios = 0
        best_trio = None
        best_trio_dwui = -1.0
        for i in range(len(by_off)):
            for j in range(i + 1, len(by_off)):
                d12 = by_off[j]["offset_from_ppas"] - by_off[i]["offset_from_ppas"]
                if not (2 <= d12 <= 4):
                    continue
                for k in range(j + 1, len(by_off)):
                    d23 = by_off[k]["offset_from_ppas"] - by_off[j]["offset_from_ppas"]
                    if not (2 <= d23 <= 4):
                        continue
                    n_trios += 1
                    mdw = float(np.mean([by_off[i]["p3_bnaive_m3_delta_wui"], by_off[j]["p3_bnaive_m3_delta_wui"], by_off[k]["p3_bnaive_m3_delta_wui"]]))
                    if mdw > best_trio_dwui:
                        best_trio_dwui = mdw
                        best_trio = [by_off[i], by_off[j], by_off[k]]

        best_tile = max(valid_pos, key=lambda z: (z["p3_bnaive_m3_delta_wui"] + z["p3_bnaive_m3_pau_drop"])) if valid_pos else None
        gene_summaries[g] = {
            "chrom": linfo["chrom"],
            "strand": linfo["strand"],
            "split": linfo["split"],
            "zero_leakage_chr20_22": linfo["zero_leakage_chr20_22"],
            "utr_extension_bp": linfo["utr_extension_bp"],
            "n_scored": len(scored_tiles),
            "n_sweet_pos_dwui_pau": len(valid_pos),
            "n_contiguous_trios": n_trios,
            "best_trio_mean_dwui": round(best_trio_dwui, 4) if best_trio else None,
            "best_trio_offsets": [x["offset_from_ppas"] for x in best_trio] if best_trio else [],
            "best_tile_dwui": best_tile["p3_bnaive_m3_delta_wui"] if best_tile else None,
            "best_tile_pau_drop": best_tile["p3_bnaive_m3_pau_drop"] if best_tile else None,
            "best_tile_roche_net": best_tile["p3_roche_dg_net_true20_kcal"] if best_tile else None,
            "best_tile_wt_pau": best_tile["p3_bnaive_wt_target_pau"] if best_tile else None,
        }
        print(
            f"  [GPU {g:<10s}] {linfo['chrom']}({linfo['strand']}) split={linfo['split']:<5s} | "
            f"valid={len(valid_pos):2d}/{len(scored_tiles):2d} trios={n_trios:3d} | "
            f"best_trio_dWUI={gene_summaries[g]['best_trio_mean_dwui']} offs={gene_summaries[g]['best_trio_offsets']} | "
            f"top1: WT_PAU={gene_summaries[g]['best_tile_wt_pau']} dPAU={gene_summaries[g]['best_tile_pau_drop']} "
            f"dWUI={gene_summaries[g]['best_tile_dwui']} Roche={gene_summaries[g]['best_tile_roche_net']}",
            flush=True,
        )

    # Also score the 2 MASON negative controls with TLR78SafetyScorer for complete control safety reporting
    mason_tlr78 = {}
    if PHARMA_CACHE_V10.exists():
        pg_v10 = json.loads(PHARMA_CACHE_V10.read_text(encoding="utf-8"))
        for cid, cdict in pg_v10.get("mason_negative_controls", {}).items():
            seq = str(cdict["aso_seq_5to3"]).upper()
            rep = tlr_scorer.score_aso(seq, chem_pat="M" * len(seq), use_5mc=True)
            mason_tlr78[cid] = {
                "tlr78_stealth_v2": rep.stealth_v2,
                "tlr78_mean_htlr7": rep.mean_htlr7,
                "tlr78_max_htlr8": rep.max_htlr8,
                "tlr78_mean_pbmc_ifna": rep.mean_pbmc_ifna,
                "tlr78_is_tlr8_hazard": bool(rep.is_tlr8_hazard),
            }

    out_payload = {
        "meta": {
            "phase": "gpu",
            "model": "CausalAPA-v2 Phase 3 (causal_apa_v2_phase3_best_ema.pt, Wave 2 frozen)",
            "operator": "Wave 3 aso_operator.py (M0..M3b, 37C PHYSICAL_RT_37C_KCAL=0.61632, fc.pf() dg_open_kcal, pure neural MC16 RBP eviction, ZERO asymmetric ds_refold)",
            "safety_scorer": "TLR78SafetyScorer (2026 Nature Immunology PMC13043311, 2'-MOE + 5mC)",
            "device": str(device),
            "mask_mode": mask_mode,
            "physical_rt_37c_kcal": PHYSICAL_RT_37C_KCAL,
            "mu_hyb_kcal": MU_HYB_KCAL,
            "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE", "0"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "cell_state": "Primary Human B_NAIVE (NatComm 2023 state_id=2 anchored on GTEx Whole_Blood)",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "gene_summaries": gene_summaries,
        "scored_by_gene": scored_by_gene,
        "mason_tlr78_safety": mason_tlr78,
    }
    _write_strict_json(out_gpu_path, out_payload)
    print(f"\n=== SAVED GPU SCORED CANDIDATES -> {out_gpu_path} in {out_payload['meta']['elapsed_s']}s ===", flush=True)


def _find_annotation_file(fname: str, search_dirs: list[Path]) -> Path:
    for d in search_dirs:
        p = d / fname
        if p.exists() and p.stat().st_size > 0:
            return p
    raise FileNotFoundError(f"Missing required local annotation file {fname} in {[str(d) for d in search_dirs]}")


def run_phase_finalize(
    manifest_path: Path,
    gpu_path: Path,
    panel_genes: list[str],
    scratch_dir: Path,
    api_cache_dir: Path,
    top_k_audit_per_gene: int = 16,
) -> None:
    from pyliftover import LiftOver

    t0 = time.time()
    assert len(panel_genes) == 5, f"Expected exactly 5 curated genes, got {panel_genes}"
    print(f"=== [Wave 4 Phase 3: External Pharma Audit & Final 18-Row Panel Assembly | genes={panel_genes}] ===", flush=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gpu_data = json.loads(gpu_path.read_text(encoding="utf-8"))
    pg_v10 = json.loads(PHARMA_CACHE_V10.read_text(encoding="utf-8"))

    search_dirs = [
        scratch_dir,
        ROOT / "data" / "causal_v2" / "raw",
        ROOT / "data_raw",
        RUN_DIR,
    ]
    ucsc_basic = _find_annotation_file("wgEncodeGencodeBasicV46.txt.gz", search_dirs)
    ucsc_attrs = _find_annotation_file("wgEncodeGencodeAttrsV46.txt.gz", search_dirs)
    refgene_gz = _find_annotation_file("refGene.txt.gz", search_dirs)
    refmrna_gz = _find_annotation_file("refMrna.fa.gz", search_dirs)
    cyno_chain = _find_annotation_file("hg38ToMacFas5.over.chain.gz", search_dirs)
    mm39_chain = _find_annotation_file("hg38ToMm39.over.chain.gz", search_dirs)

    genc_idx, genc_starts, genc_max_ends = build_gencode_premRNA_termwin_index(ucsc_basic, ucsc_attrs, term_win_bp=5000)
    print(f"  [GENCODE v46 pre-mRNA+5kb] Indexed {sum(len(v) for v in genc_idx.values()):,} gene bodies+termWin.", flush=True)

    acc_to_gene = {}
    with gzip.open(refgene_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 13:
                acc_to_gene[c[1].split(".")[0]] = c[12].upper()
    print(f"  [RefSeq mRNA] Loaded {len(acc_to_gene):,} accession->gene mappings.", flush=True)

    # Filter LiftOver chains strictly to our 5 curated target windows (±50 kb) for fast loading
    target_windows = defaultdict(list)
    for g in panel_genes:
        linfo = manifest["qualifying_loci"][g]
        pp = int(linfo["target_pas_coord"])
        target_windows[linfo["chrom"]].append((pp - 50000, pp + 50000))

    def load_filtered_liftover(chain_gz: Path, tag: str) -> LiftOver:
        sub_p = RUN_DIR / f"filtered_wave4_{tag}.over.chain"
        sub_p.parent.mkdir(parents=True, exist_ok=True)
        keep = False
        n_kept = 0
        with gzip.open(chain_gz, "rt", encoding="ascii", errors="ignore") as fin, open(sub_p, "w", encoding="ascii") as fout:
            for line in fin:
                if line.startswith("chain "):
                    parts = line.split()
                    t_ch, t_st, t_ed = parts[2], int(parts[5]), int(parts[6])
                    wins = target_windows.get(t_ch, [])
                    keep = any(t_ed >= w0 and t_st <= w1 for w0, w1 in wins)
                    if keep:
                        n_kept += 1
                        fout.write(line)
                elif keep:
                    fout.write(line)
        print(f"  [LiftOver {tag}] Filtered to {n_kept} target-locus chains -> loading...", flush=True)
        return LiftOver(str(sub_p))

    lo_cyno = load_filtered_liftover(cyno_chain, "macFas5")
    lo_mm39 = load_filtered_liftover(mm39_chain, "mm39")

    # Select candidate pool per gene (all tiles passing Roche sweet spot + positive dWUI + positive dPAU + nlorem)
    # Prioritize contiguous 2-4 nt microwalk neighborhoods!
    pool_by_gene: dict[str, list[dict[str, Any]]] = {}
    flat_cands: list[dict[str, Any]] = []
    flat_refseq_q: list[tuple[str, str]] = []

    for g in panel_genes:
        tiles = gpu_data["scored_by_gene"][g]
        passing = [
            dict(x) for x in tiles
            if bool(x["nlorem_seq_pass"])
            and bool(x["p3_in_roche_sweet_spot_true20"])
            and float(x["p3_bnaive_m3_delta_wui"]) > 0.0
            and float(x["p3_bnaive_m3_pau_drop"]) > 0.0
            and float(x["dg_aso_self_kcal"]) >= -3.5
            and float(x["dg_aso_dimer_kcal"]) >= -14.0
        ]
        assert len(passing) >= 3, f"Gene {g} has only {len(passing)} tiles passing GPU+Roche gates!"
        # Rank by GPU potency + TLR7/8 stealth so high-stealth hotspots are guaranteed in the audit pool
        def _gpu_rank(z):
            return -(
                1.20 * z["p3_bnaive_m3_delta_wui"]
                + 0.80 * z["p3_bnaive_m3_pau_drop"]
                + 0.05 * z["p3_bnaive_m3_logit_drop"]
                + 0.004 * z["tlr78_stealth_v2"]
                - (0.15 if z["tlr78_stealth_v2"] < 70.0 else 0.0)
            )
        passing.sort(key=_gpu_rank)
        chosen = passing[:top_k_audit_per_gene]
        chosen_offs = {x["offset_from_ppas"] for x in chosen}
        # Ensure contiguous 2-4 nt neighbors of top-4 anchors are included in audit pool
        anchor_offs = [x["offset_from_ppas"] for x in chosen[:4]]
        for cand in passing[top_k_audit_per_gene:]:
            if any(2 <= abs(cand["offset_from_ppas"] - ao) <= 4 for ao in anchor_offs):
                if cand["offset_from_ppas"] not in chosen_offs and len(chosen) < top_k_audit_per_gene + 2:
                    chosen.append(cand)
                    chosen_offs.add(cand["offset_from_ppas"])
        pool_by_gene[g] = chosen
        for c in chosen:
            flat_cands.append(c)
            flat_refseq_q.append((c["aso_seq_5to3"], g))

    # Single-pass streaming RefSeq mRNA scan across all audit-pool candidates
    rs_out = stream_refseq_offtargets(flat_refseq_q, refmrna_gz, acc_to_gene, cache_dir=api_cache_dir)
    for c, (c20, c19, c17) in zip(flat_cands, rs_out):
        c["refseq_off_20"] = int(c20)
        c["refseq_off_1mm"] = int(c19)
        c["refseq_off_17"] = int(c17)
        c["refseq_offtarget_20_1mm_17"] = f"{c20}/{c19}/{c17}"
    print(f"  [RefSeq mRNA] Screened {len(flat_cands)} candidates cleanly.", flush=True)

    api_failures: list[dict[str, Any]] = []
    audited_pool: dict[str, list[dict[str, Any]]] = {}
    top_leads_summary: dict[str, dict[str, Any]] = {}
    final_panel_rows: list[dict[str, Any]] = []

    for g in panel_genes:
        panel_sec, tier_desc = GENE_TIERS.get(g, ("Tier1_Lead", f"Verified Canonical Tandem-3'UTR Target ({g})"))
        linfo = manifest["qualifying_loci"][g]
        glist = pool_by_gene[g]
        print(f"\n  [Live Pharma Audit: {g}] Auditing {len(glist)} candidates (GGGenome d<=2 + Ensembl SNP + Cyno/Mouse)...", flush=True)
        for c in glist:
            # Query 3 independent REST servers concurrently (1 polite request per server at a time)
            with ThreadPoolExecutor(max_workers=3) as api_pool:
                f_off = api_pool.submit(
                    audit_premRNA_offtargets_and_mfe_margin,
                    c["aso_seq_5to3"],
                    g,
                    c["dg_duplex_kcal"],
                    genc_idx,
                    genc_starts,
                    genc_max_ends,
                    api_cache_dir,
                    (c["chrom"], c["strand"], int(c["target_hg38_start"]), int(c["target_hg38_end"])),
                )
                f_snp = api_pool.submit(
                    query_ensembl_common_snps,
                    c["chrom"],
                    int(c["target_hg38_start"]),
                    int(c["target_hg38_end"]),
                    api_cache_dir,
                )
                def _xsp_pair():
                    cy_ = query_cross_species_mm(
                        lo_cyno, "macFas5", c["chrom"], c["strand"],
                        int(c["target_hg38_start"]), int(c["target_hg38_end"]),
                        c["target_sense_5to3"], api_cache_dir,
                    )
                    ms_ = query_cross_species_mm(
                        lo_mm39, "mm39", c["chrom"], c["strand"],
                        int(c["target_hg38_start"]), int(c["target_hg38_end"]),
                        c["target_sense_5to3"], api_cache_dir,
                    )
                    return cy_, ms_
                f_xsp = api_pool.submit(_xsp_pair)
                off = f_off.result()
                snp = f_snp.result()
                cy, ms = f_xsp.result()
            if off["gggenome_status"] != "OK":
                api_failures.append({"gene": g, "aso": c["aso_seq_5to3"], "api": "GGGenome", "error": off["gggenome_status"]})
            c.update(off)
            if snp["snp_api_status"] != "OK":
                api_failures.append({"gene": g, "aso": c["aso_seq_5to3"], "api": "EnsemblSNP", "error": snp["snp_api_status"]})
            c.update(snp)
            if str(cy["status"]).startswith("ERROR"):
                api_failures.append({"gene": g, "aso": c["aso_seq_5to3"], "api": "UCSC_macFas5", "error": cy["status"]})
            if str(ms["status"]).startswith("ERROR"):
                api_failures.append({"gene": g, "aso": c["aso_seq_5to3"], "api": "UCSC_mm39", "error": ms["status"]})
            c["cyno_macFas5_mm"] = cy["mismatches"] if cy["status"] == "Mapped" else cy["status"]
            c["mouse_mm39_mm"] = ms["mismatches"] if ms["status"] == "Mapped" else ms["status"]

            # Hard pharma-safe gate
            pharma_safe = (
                bool(c["nlorem_seq_pass"])
                and bool(c["p3_in_roche_sweet_spot_true20"])
                and float(c["p3_bnaive_m3_delta_wui"]) > 0.0
                and float(c["p3_bnaive_m3_pau_drop"]) > 0.0
                and c["gggenome_status"] == "OK"
                and c["snp_api_status"] == "OK"
                and (not bool(c["has_common_snp"]))
                and int(c["premRNA_offtarget_d0"]) == 0
                and int(c["refseq_off_20"]) == 0
                and int(c["refseq_off_1mm"]) == 0
            )
            c["causal_v2_p3_pharma_safe"] = bool(pharma_safe)

            ddg = c.get("ddg_roche_margin_kcal")
            ddg_val = float(ddg) if isinstance(ddg, (int, float)) else 6.0  # 0 off-target d<=2 hits => excellent margin
            potency = (
                1.00 * max(0.0, float(c["p3_bnaive_m3_pau_drop"]))
                + 1.20 * max(0.0, float(c["p3_bnaive_m3_delta_wui"]))
                + 0.12 * max(0.0, float(c["p3_bnaive_m3_logit_drop"]))
            )
            margin_mult = 1.0 if ddg_val >= 1.5 else (0.92 if ddg_val >= 0.5 else (0.78 if ddg_val >= 0.0 else 0.45))
            d1_pen = max(0.70, 1.0 - 0.04 * min(int(c.get("premRNA_offtarget_d1") or 0), 6))
            tlr_mult = (0.75 if float(c["tlr78_stealth_v2"]) < 65.0 else (0.90 + 0.10 * (float(c["tlr78_stealth_v2"]) / 100.0)))
            cyno_bonus = 1.04 if c["cyno_macFas5_mm"] == 0 else (1.02 if c["cyno_macFas5_mm"] == 1 else 1.0)
            c["causal_v2_p3_composite_score"] = round(
                potency * (1.0 if pharma_safe else 0.10) * margin_mult * d1_pen * tlr_mult * cyno_bonus,
                4,
            )
            print(
                f"    off={c['offset_from_ppas']:+3d} | {c['aso_seq_5to3']} | "
                f"M3: dPAU={c['p3_bnaive_m3_pau_drop']:+.4f} dWUI={c['p3_bnaive_m3_delta_wui']:+.4f} dLogit={c['p3_bnaive_m3_logit_drop']:+.2f} | "
                f"Roche_t20={c['p3_roche_dg_net_true20_kcal']:.2f}(pf_open={c['p3_dg_open_true20_kcal']:.2f}) | "
                f"preRNA={c['premRNA_offtarget_d0']}/{c['premRNA_offtarget_d1']}/{c['premRNA_offtarget_d2']}/b{c['premRNA_offtarget_bulge_d1_d2']} "
                f"ddG={c['ddg_roche_margin_kcal']} | SNP={c['has_common_snp']} | TLR8_haz={c['tlr78_is_tlr8_hazard']}(st={c['tlr78_stealth_v2']}) | "
                f"Cyno={c['cyno_macFas5_mm']} Ms={c['mouse_mm39_mm']} | safe={pharma_safe}",
                flush=True,
            )

        # Select optimal CONTIGUOUS 2-4 nt stepped microwalk trio strictly from pharma_safe candidates!
        safe_only = [x for x in glist if x["causal_v2_p3_pharma_safe"]]
        assert len(safe_only) >= 3, f"Gene {g} has fewer than 3 pharma-safe candidates ({len(safe_only)})!"
        # Prefer trios where ALL 3 have non-negative ddG margin and zero TLR8 hazard when available
        def _pick_best_trio(cand_list):
            by_off = sorted(cand_list, key=lambda z: z["offset_from_ppas"])
            best_trio = None
            best_sc = -1e9
            n_a = len(by_off)
            for i in range(n_a):
                for j in range(i + 1, n_a):
                    d12 = by_off[j]["offset_from_ppas"] - by_off[i]["offset_from_ppas"]
                    if not (2 <= d12 <= 4):
                        continue
                    for k in range(j + 1, n_a):
                        d23 = by_off[k]["offset_from_ppas"] - by_off[j]["offset_from_ppas"]
                        if not (2 <= d23 <= 4):
                            continue
                        trio = [by_off[i], by_off[j], by_off[k]]
                        t_sc = sum(x["causal_v2_p3_composite_score"] for x in trio) / 3.0 - 0.002 * ((d12 - 2) + (d23 - 2))
                        if t_sc > best_sc:
                            best_sc = t_sc
                            best_trio = trio
            return best_trio

        clean_tier1 = [
            x for x in safe_only
            if (x["ddg_roche_margin_kcal"] is None or float(x["ddg_roche_margin_kcal"]) >= 1.0)
            and float(x["tlr78_stealth_v2"]) >= 75.0
        ]
        picked = _pick_best_trio(clean_tier1)
        if picked is None:
            clean_tier2 = [
                x for x in safe_only
                if (x["ddg_roche_margin_kcal"] is None or float(x["ddg_roche_margin_kcal"]) >= 0.5)
                and float(x["tlr78_stealth_v2"]) >= 65.0
            ]
            picked = _pick_best_trio(clean_tier2)
        if picked is None:
            clean_tier3 = [
                x for x in safe_only
                if (x["ddg_roche_margin_kcal"] is None or float(x["ddg_roche_margin_kcal"]) >= 0.0)
            ]
            picked = _pick_best_trio(clean_tier3)
        if picked is None:
            picked = _pick_best_trio(safe_only)
        assert picked is not None, f"Could not find a contiguous 2-4 nt pharma-safe microwalk trio for {g}!"

        glist.sort(key=lambda z: -z["causal_v2_p3_composite_score"])
        audited_pool[g] = glist
        best = max(picked, key=lambda z: z["causal_v2_p3_composite_score"])
        top_leads_summary[g] = {
            "chrom": linfo["chrom"],
            "strand": linfo["strand"],
            "split": linfo["split"],
            "zero_leakage_chr20_22": bool(linfo["zero_leakage_chr20_22"]),
            "canonical_transcript": linfo["canonical_transcript"],
            "terminal_exon_1based": linfo["terminal_exon_1based"],
            "canonical_3utr_1based": linfo["canonical_3utr_1based"],
            "target_pas_coord": int(linfo["target_pas_coord"]),
            "distal_pas_coord": int(linfo["distal_pas_coord"]),
            "utr_extension_bp": int(linfo["utr_extension_bp"]),
            "ppas_wui_w": float(linfo["ppas_wui_w"]),
            "ppas_pooled_pau": float(linfo["ppas_pooled_pau"]),
            "n_pas_canonical_3utr": len(linfo["pas_coords_5to3"]),
            "n_excluded_non_3utr_clusters": int(linfo["n_excluded_non_3utr_clusters"]),
            "n_candidates_audited": len(glist),
            "n_pharma_safe_true20": len(safe_only),
            "microwalk_offsets": [int(x["offset_from_ppas"]) for x in picked],
            "microwalk_steps_nt": [
                int(picked[1]["offset_from_ppas"] - picked[0]["offset_from_ppas"]),
                int(picked[2]["offset_from_ppas"] - picked[1]["offset_from_ppas"]),
            ],
            "top1_aso_seq": best["aso_seq_5to3"],
            "top1_offset": int(best["offset_from_ppas"]),
            "top1_coord": best["target_hg38_coord"],
            "top1_p3_wt_pau": best["p3_bnaive_wt_target_pau"],
            "top1_p3_pau_drop": best["p3_bnaive_m3_pau_drop"],
            "top1_p3_logit_drop": best["p3_bnaive_m3_logit_drop"],
            "top1_p3_delta_wui": best["p3_bnaive_m3_delta_wui"],
            "top1_dg_open_true20_kcal": best["p3_dg_open_true20_kcal"],
            "top1_dg_open_mfe_true20_kcal": best["p3_dg_open_mfe_true20_kcal"],
            "top1_dg_eff_true20_kcal": best["p3_dg_eff_true20_kcal"],
            "top1_roche_dg_net_true20_kcal": best["p3_roche_dg_net_true20_kcal"],
            "top1_in_roche_sweet_spot_true20": bool(best["p3_in_roche_sweet_spot_true20"]),
            "top1_tlr78_stealth_v2": best["tlr78_stealth_v2"],
            "top1_tlr78_is_tlr8_hazard": bool(best["tlr78_is_tlr8_hazard"]),
            "top1_evicted_rbps": best["p3_top_evicted_rbps"],
            "top1_ddg_margin_kcal": best["ddg_roche_margin_kcal"],
            "top1_premRNA_d0_d1_bulge": f"{best['premRNA_offtarget_d0']}/{best['premRNA_offtarget_d1']}/{best['premRNA_offtarget_bulge_d1_d2']}",
            "top1_has_common_snp": bool(best["has_common_snp"]),
            "top1_cyno_mm": best["cyno_macFas5_mm"],
            "top1_mouse_mm": best["mouse_mm39_mm"],
        }

        for idx_p, c in enumerate(picked, 1):
            final_panel_rows.append({
                "order_id": f"IASO-{g}-MW{idx_p}",
                "panel_section": panel_sec,
                "role": f"Microwalk #{idx_p} (off={c['offset_from_ppas']:+d}nt)",
                "gene": g,
                "tier_desc": tier_desc,
                "canonical_transcript": linfo["canonical_transcript"],
                "chrom": c["chrom"],
                "strand": c["strand"],
                "target_pas_coord": int(linfo["target_pas_coord"]),
                "distal_pas_coord": int(linfo["distal_pas_coord"]),
                "utr_extension_bp": int(linfo["utr_extension_bp"]),
                "offset_from_ppas": int(c["offset_from_ppas"]),
                "target_hg38_coord": c["target_hg38_coord"],
                "aso_seq_5to3": c["aso_seq_5to3"],
                "idt_2moe_5mc_ps": c["idt_2moe_5mc_ps"],
                "target_pas_idx": int(c["target_pas_idx"]),
                "n_pas_locus": int(c["n_pas_locus"]),
                "p3_bnaive_wt_target_pau": c["p3_bnaive_wt_target_pau"],
                "p3_bnaive_wt_wui": c["p3_bnaive_wt_wui"],
                "p3_bnaive_m0_pau_drop": c["p3_bnaive_m0_pau_drop"],
                "p3_bnaive_m1_pau_drop": c["p3_bnaive_m1_pau_drop"],
                "p3_bnaive_m2_pau_drop": c["p3_bnaive_m2_pau_drop"],
                "p3_bnaive_m3_pau_drop": c["p3_bnaive_m3_pau_drop"],
                "p3_bnaive_m3_logit_drop": c["p3_bnaive_m3_logit_drop"],
                "p3_bnaive_m3_delta_wui": c["p3_bnaive_m3_delta_wui"],
                "p3_bnaive_m3b_pau_drop": c["p3_bnaive_m3b_pau_drop"],
                "p3_bnaive_m3b_delta_wui": c["p3_bnaive_m3b_delta_wui"],
                "p2_bnaive_m3_pau_drop": c["p2_bnaive_m3_pau_drop"],
                "p2_bnaive_m3_delta_wui": c["p2_bnaive_m3_delta_wui"],
                "p1_fcis_strength_drop": c["p1_fcis_strength_drop"],
                "dg_duplex_kcal": c["dg_duplex_kcal"],
                "p3_dg_open_true20_kcal": c["p3_dg_open_true20_kcal"],
                "p3_dg_open_mfe_true20_kcal": c["p3_dg_open_mfe_true20_kcal"],
                "dg_aso_self_kcal": c["dg_aso_self_kcal"],
                "dg_aso_dimer_kcal": c["dg_aso_dimer_kcal"],
                "dg_moe_kcal": c["dg_moe_kcal"],
                "dg_5mc_kcal": c["dg_5mc_kcal"],
                "dg_ps_penalty_kcal": c["dg_ps_penalty_kcal"],
                "p3_dg_eff_true20_kcal": c["p3_dg_eff_true20_kcal"],
                "p3_roche_dg_net_true20_kcal": c["p3_roche_dg_net_true20_kcal"],
                "p3_in_roche_sweet_spot_true20": bool(c["p3_in_roche_sweet_spot_true20"]),
                "p3_theta_thermo": c["p3_theta_thermo"],
                "p3_flank_max_abs_dbpp_true20": c["p3_flank_max_abs_dbpp_true20"],
                "max_seed_unpaired_prob": c["max_seed_unpaired_prob"],
                "gc_pct": c["gc_pct"],
                "cpg_count": c["cpg_count"],
                "max_g_run": c["max_g_run"],
                "max_poly_y_run": c["max_poly_y_run"],
                "shannon_h1": c["shannon_h1"],
                "stealth_score": c["stealth_score"],
                "tlr78_stealth_v2": c["tlr78_stealth_v2"],
                "tlr78_mean_htlr7": c["tlr78_mean_htlr7"],
                "tlr78_max_htlr8": c["tlr78_max_htlr8"],
                "tlr78_mean_pbmc_ifna": c["tlr78_mean_pbmc_ifna"],
                "tlr78_is_tlr8_hazard": bool(c["tlr78_is_tlr8_hazard"]),
                "nlorem_seq_pass": bool(c["nlorem_seq_pass"]),
                "refseq_offtarget_20_1mm_17": c["refseq_offtarget_20_1mm_17"],
                "gggenome_status": c["gggenome_status"],
                "premRNA_offtarget_d0": int(c["premRNA_offtarget_d0"]),
                "premRNA_offtarget_d1": int(c["premRNA_offtarget_d1"]),
                "premRNA_offtarget_d2": int(c["premRNA_offtarget_d2"]),
                "premRNA_offtarget_bulge_d1_d2": int(c["premRNA_offtarget_bulge_d1_d2"]),
                "dg_offtarget_min_kcal": c["dg_offtarget_min_kcal"],
                "ddg_roche_margin_kcal": c["ddg_roche_margin_kcal"],
                "worst_offtarget_gene": c["worst_offtarget_gene"],
                "snp_api_status": c["snp_api_status"],
                "n_variants_in_20nt": int(c["n_variants_in_20nt"]),
                "has_common_snp": bool(c["has_common_snp"]),
                "max_maf": c["max_maf"],
                "common_snp_ids": c["common_snp_ids"],
                "cyno_macFas5_mm": c["cyno_macFas5_mm"],
                "mouse_mm39_mm": c["mouse_mm39_mm"],
                "cis_motifs": c["cis_motifs"],
                "p3_top_evicted_rbps": c["p3_top_evicted_rbps"],
            })

    # Append the 2 verified MASON GC-stratified negative controls + REF-CTRL-MALAT1 (18 rows total)
    mason_ctrls = {}
    mason_tlr = gpu_data.get("mason_tlr78_safety", {})
    for cid in ("IASO-CTRL-NT-LOWGC", "IASO-CTRL-NT-MIDGC"):
        mc = dict(pg_v10["mason_negative_controls"][cid])
        tlr_m = mason_tlr.get(cid, {})
        ctrl_row = {
            "order_id": cid,
            "panel_section": "Negative_Control_MASON",
            "role": mc["role"],
            "gene": "NON_TARGET",
            "tier_desc": f"GC-stratified MASON control for 5-gene canonical panel ({'30-40% GC' if 'LOW' in cid else '45-55% GC'})",
            "canonical_transcript": "N/A",
            "chrom": "N/A",
            "strand": "N/A",
            "target_pas_coord": 0,
            "distal_pas_coord": 0,
            "utr_extension_bp": 0,
            "offset_from_ppas": 0,
            "target_hg38_coord": "N/A",
            "aso_seq_5to3": mc["aso_seq_5to3"],
            "idt_2moe_5mc_ps": mc["idt_2moe_5mc_ps"],
            "target_pas_idx": -1,
            "n_pas_locus": 0,
            "p3_bnaive_wt_target_pau": 0.0,
            "p3_bnaive_wt_wui": 0.0,
            "p3_bnaive_m0_pau_drop": 0.0,
            "p3_bnaive_m1_pau_drop": 0.0,
            "p3_bnaive_m2_pau_drop": 0.0,
            "p3_bnaive_m3_pau_drop": 0.0,
            "p3_bnaive_m3_logit_drop": 0.0,
            "p3_bnaive_m3_delta_wui": 0.0,
            "p3_bnaive_m3b_pau_drop": 0.0,
            "p3_bnaive_m3b_delta_wui": 0.0,
            "p2_bnaive_m3_pau_drop": 0.0,
            "p2_bnaive_m3_delta_wui": 0.0,
            "p1_fcis_strength_drop": 0.0,
            "dg_duplex_kcal": None,
            "p3_dg_open_true20_kcal": 0.0,
            "p3_dg_open_mfe_true20_kcal": 0.0,
            "dg_aso_self_kcal": mc["dg_aso_self_kcal"],
            "dg_aso_dimer_kcal": mc["dg_aso_dimer_kcal"],
            "dg_moe_kcal": round(DG_MOE_PER_NT * 20, 2),
            "dg_5mc_kcal": round(DG_5MC_PER_C * str(mc["aso_seq_5to3"]).upper().count("C"), 2),
            "dg_ps_penalty_kcal": round(DG_PS_PER_LINK * 19, 2),
            "p3_dg_eff_true20_kcal": 0.0,
            "p3_roche_dg_net_true20_kcal": 0.0,
            "p3_in_roche_sweet_spot_true20": False,
            "p3_theta_thermo": 0.0,
            "p3_flank_max_abs_dbpp_true20": 0.0,
            "max_seed_unpaired_prob": None,
            "gc_pct": mc["gc_pct"],
            "cpg_count": mc["cpg_count"],
            "max_g_run": mc["max_g_run"],
            "max_poly_y_run": mc["max_poly_y_run"],
            "shannon_h1": mc["shannon_h1"],
            "stealth_score": mc["stealth_score"],
            "tlr78_stealth_v2": tlr_m.get("tlr78_stealth_v2", 100.0),
            "tlr78_mean_htlr7": tlr_m.get("tlr78_mean_htlr7", 0.0),
            "tlr78_max_htlr8": tlr_m.get("tlr78_max_htlr8", 0.0),
            "tlr78_mean_pbmc_ifna": tlr_m.get("tlr78_mean_pbmc_ifna", 0.0),
            "tlr78_is_tlr8_hazard": bool(tlr_m.get("tlr78_is_tlr8_hazard", False)),
            "nlorem_seq_pass": True,
            "refseq_offtarget_20_1mm_17": mc["refseq_offtarget_20_1mm_17"],
            "gggenome_status": mc["gggenome_status"],
            "premRNA_offtarget_d0": int(mc["premRNA_offtarget_d0"]),
            "premRNA_offtarget_d1": int(mc["premRNA_offtarget_d1"]),
            "premRNA_offtarget_d2": int(mc["premRNA_offtarget_d2"]),
            "premRNA_offtarget_bulge_d1_d2": int(mc["premRNA_offtarget_bulge_d1_d2"]),
            "dg_offtarget_min_kcal": mc["dg_offtarget_min_kcal"],
            "ddg_roche_margin_kcal": None,
            "worst_offtarget_gene": mc["worst_offtarget_gene"],
            "snp_api_status": "N/A",
            "n_variants_in_20nt": 0,
            "has_common_snp": False,
            "max_maf": 0.0,
            "common_snp_ids": "None",
            "cyno_macFas5_mm": "N/A",
            "mouse_mm39_mm": "N/A",
            "cis_motifs": "None (Non-Targeting)",
            "p3_top_evicted_rbps": "NONE (Control)",
        }
        mason_ctrls[cid] = ctrl_row
        final_panel_rows.append(ctrl_row)

    # REF-CTRL-MALAT1 universal nuclear transfection reference control
    final_panel_rows.append({
        "order_id": "REF-CTRL-MALAT1",
        "panel_section": "Positive_Transfection_Ref_Separate",
        "role": "N=1 Consensus Universal Nuclear Transfection Control (RNase H1 Gapmer; Separate from APA Panel)",
        "gene": "MALAT1",
        "tier_desc": "Reference nuclear transfection control only (not steric-blocking APA)",
        "canonical_transcript": "NR_002819",
        "chrom": "chr11",
        "strand": "+",
        "target_pas_coord": 0,
        "distal_pas_coord": 0,
        "utr_extension_bp": 0,
        "offset_from_ppas": 0,
        "target_hg38_coord": "Literature_Ref(N=1_Consensus)",
        "aso_seq_5to3": "SEE_N1_CONSENSUS_REF",
        "idt_2moe_5mc_ps": "Use standard validated MALAT1 5-10-5 2'-MOE gapmer (e.g. Ionis/IDT MALAT1 positive control) in parallel wells to verify nuclear delivery",
        "target_pas_idx": -1,
        "n_pas_locus": 0,
        "p3_bnaive_wt_target_pau": 0.0,
        "p3_bnaive_wt_wui": 0.0,
        "p3_bnaive_m0_pau_drop": 0.0,
        "p3_bnaive_m1_pau_drop": 0.0,
        "p3_bnaive_m2_pau_drop": 0.0,
        "p3_bnaive_m3_pau_drop": 0.0,
        "p3_bnaive_m3_logit_drop": 0.0,
        "p3_bnaive_m3_delta_wui": 0.0,
        "p3_bnaive_m3b_pau_drop": 0.0,
        "p3_bnaive_m3b_delta_wui": 0.0,
        "p2_bnaive_m3_pau_drop": 0.0,
        "p2_bnaive_m3_delta_wui": 0.0,
        "p1_fcis_strength_drop": 0.0,
        "dg_duplex_kcal": None,
        "p3_dg_open_true20_kcal": 0.0,
        "p3_dg_open_mfe_true20_kcal": 0.0,
        "dg_aso_self_kcal": None,
        "dg_aso_dimer_kcal": None,
        "dg_moe_kcal": None,
        "dg_5mc_kcal": None,
        "dg_ps_penalty_kcal": None,
        "p3_dg_eff_true20_kcal": 0.0,
        "p3_roche_dg_net_true20_kcal": 0.0,
        "p3_in_roche_sweet_spot_true20": False,
        "p3_theta_thermo": 0.0,
        "p3_flank_max_abs_dbpp_true20": 0.0,
        "max_seed_unpaired_prob": None,
        "gc_pct": None,
        "cpg_count": None,
        "max_g_run": None,
        "max_poly_y_run": None,
        "shannon_h1": None,
        "stealth_score": None,
        "tlr78_stealth_v2": None,
        "tlr78_mean_htlr7": None,
        "tlr78_max_htlr8": None,
        "tlr78_mean_pbmc_ifna": None,
        "tlr78_is_tlr8_hazard": None,
        "nlorem_seq_pass": None,
        "refseq_offtarget_20_1mm_17": "N/A",
        "gggenome_status": "Reference_Only",
        "premRNA_offtarget_d0": None,
        "premRNA_offtarget_d1": None,
        "premRNA_offtarget_d2": None,
        "premRNA_offtarget_bulge_d1_d2": None,
        "dg_offtarget_min_kcal": None,
        "ddg_roche_margin_kcal": None,
        "worst_offtarget_gene": "N/A",
        "snp_api_status": "N/A",
        "n_variants_in_20nt": None,
        "has_common_snp": None,
        "max_maf": None,
        "common_snp_ids": "N/A",
        "cyno_macFas5_mm": "N/A",
        "mouse_mm39_mm": "N/A",
        "cis_motifs": "Nuclear_lncRNA_Knockdown_Control",
        "p3_top_evicted_rbps": "NONE (Control)",
    })

    # =========================================================================
    # MANDATORY WAVE 4 VERIFICATION ASSERTIONS
    # =========================================================================
    assert len(final_panel_rows) == 18, f"Expected 18 rows in final panel, got {len(final_panel_rows)}"
    assert len(api_failures) == 0, f"Non-zero API failures detected: {api_failures}"
    active_rows = final_panel_rows[:15]
    assert len({r["gene"] for r in active_rows}) == 5, "Must cover exactly 5 curated genes"
    for g in panel_genes:
        au = manifest["ensembl_grch38_isoform_audit"][g]
        assert au["qualifies_canonical_tandem_3utr"] is True, f"{g} failed canonical LAST_EXON 3UTR check"
        assert au["selected_tandem_pair"]["utr_extension_bp"] >= 500, f"{g} utr_extension_bp < 500"
        assert au["selected_tandem_pair"]["ppas_wui_w"] <= 0.45, f"{g} ppas_wui_w > 0.45"
        assert au["selected_tandem_pair"]["ppas_pooled_pau_utr"] >= 0.10, f"{g} ppas_pooled_pau < 0.10"
    for r in active_rows:
        oid = r["order_id"]
        assert float(r["p3_bnaive_m3_delta_wui"]) > 0.0, f"{oid}: dWUI <= 0 ({r['p3_bnaive_m3_delta_wui']})"
        assert float(r["p3_bnaive_m3_pau_drop"]) > 0.0, f"{oid}: pau_drop <= 0 ({r['p3_bnaive_m3_pau_drop']})"
        assert bool(r["p3_in_roche_sweet_spot_true20"]) is True, f"{oid}: outside Roche sweet spot ({r['p3_roche_dg_net_true20_kcal']})"
        assert ROCHE_SWEET_LO <= float(r["p3_roche_dg_net_true20_kcal"]) <= ROCHE_SWEET_HI, f"{oid}: Roche net energy out of [-38, -24]"
        assert bool(r["nlorem_seq_pass"]) is True, f"{oid}: nlorem_seq_pass is False"
        assert bool(r["has_common_snp"]) is False, f"{oid}: has_common_snp is True"
        assert int(r["premRNA_offtarget_d0"]) == 0, f"{oid}: premRNA_offtarget_d0 != 0"
        assert r["gggenome_status"] == "OK", f"{oid}: gggenome_status != OK"
        assert r["snp_api_status"] == "OK", f"{oid}: snp_api_status != OK"

    panel_df = pd.DataFrame(final_panel_rows)
    panel_df.to_csv(OUT_PANEL_CSV, index=False, encoding="utf-8")

    summary_payload = {
        "meta": {
            "wave": "Wave 4 Canonical Terminal-Exon Tandem-3'UTR Remediation",
            "model": gpu_data["meta"]["model"],
            "operator": gpu_data["meta"]["operator"],
            "safety_scorer": gpu_data["meta"]["safety_scorer"],
            "device": gpu_data["meta"]["device"],
            "mask_mode": gpu_data["meta"]["mask_mode"],
            "hc_add_up_mode": "true_20nt_per_base_CONSTRAINT_CONTEXT_ALL_LOOPS",
            "opening_energy_mode": "ViennaRNA_partition_function_fc_pf_max_bp_span_150",
            "physical_rt_37c_kcal": PHYSICAL_RT_37C_KCAL,
            "mu_hyb_kcal": MU_HYB_KCAL,
            "nvidia_tf32_override": gpu_data["meta"]["nvidia_tf32_override"],
            "slurm_job_id": gpu_data["meta"]["slurm_job_id"],
            "cell_state": gpu_data["meta"]["cell_state"],
            "curated_5_gene_panel": panel_genes,
            "n_zero_leakage_chr20_22_targets": sum(
                1 for g in panel_genes if manifest["ensembl_grch38_isoform_audit"][g]["zero_leakage_chr20_22"]
            ),
            "n_genes_audited_ensembl_grch38": len(manifest["ensembl_grch38_isoform_audit"]),
            "api_error_count": len(api_failures),
            "roche_sweet_spot_kcal": [ROCHE_SWEET_LO, ROCHE_SWEET_HI],
            "elapsed_gpu_s": gpu_data["meta"]["elapsed_s"],
            "elapsed_finalize_s": round(time.time() - t0, 1),
        },
        "verification_assertions": {
            "all_5_genes_canonical_last_exon_3utr": True,
            "all_5_genes_utr_extension_ge_500bp": True,
            "all_5_genes_zero_intronic_ale_cds_pas_retained": True,
            "active_15_positive_delta_wui": f"{sum(1 for r in active_rows if r['p3_bnaive_m3_delta_wui'] > 0)}/15",
            "active_15_positive_pau_drop": f"{sum(1 for r in active_rows if r['p3_bnaive_m3_pau_drop'] > 0)}/15",
            "active_15_in_roche_sweet_spot_true20": f"{sum(1 for r in active_rows if r['p3_in_roche_sweet_spot_true20'])}/15",
            "active_15_nlorem_pass": f"{sum(1 for r in active_rows if r['nlorem_seq_pass'])}/15",
            "active_15_zero_common_snp": f"{sum(1 for r in active_rows if not r['has_common_snp'])}/15",
            "active_15_zero_premRNA_d0": f"{sum(1 for r in active_rows if r['premRNA_offtarget_d0'] == 0)}/15",
            "zero_api_errors": len(api_failures) == 0,
            "strict_rfc8259_json_allow_nan_false": True,
        },
        "ensembl_grch38_isoform_audit": manifest["ensembl_grch38_isoform_audit"],
        "explicit_disqualifications": manifest["explicit_disqualifications"],
        "top_leads_per_target": top_leads_summary,
        "mason_negative_controls": mason_ctrls,
        "refreshed_18_panel": final_panel_rows,
        "audited_priority_pool_5genes": audited_pool,
        "api_failures_explicit_log": api_failures,
    }
    _write_strict_json(OUT_JSON, summary_payload)

    print("\n=== [FINAL VERIFIED 18-ROW WET-LAB MICROWALK PANEL (Wave 4, Canonical 3'UTR, B_NAIVE, PF-37C + MC16)] ===", flush=True)
    for r in final_panel_rows:
        print(
            f"  {r['order_id']:<20s} | {r['gene']:<10s} off={str(r['offset_from_ppas']):>4s} | "
            f"M3: dPAU={r['p3_bnaive_m3_pau_drop']:+6.4f} dWUI={r['p3_bnaive_m3_delta_wui']:+6.4f} dLogit={r['p3_bnaive_m3_logit_drop']:+5.2f} | "
            f"pfOpen={r['p3_dg_open_true20_kcal']:4.1f} Roche={r['p3_roche_dg_net_true20_kcal']:6.2f}(sw={r['p3_in_roche_sweet_spot_true20']}) | "
            f"preRNA={r['premRNA_offtarget_d0']}/{r['premRNA_offtarget_d1']}/b{r['premRNA_offtarget_bulge_d1_d2']} ddG={r['ddg_roche_margin_kcal']} | "
            f"SNP={r['has_common_snp']} | TLRst={r['tlr78_stealth_v2']} | Cyno={r['cyno_macFas5_mm']}",
            flush=True,
        )
    print(f"\n=== SAVED WAVE 4 PHARMA PANEL -> {OUT_PANEL_CSV} & {OUT_JSON} (ALL ASSERTIONS PASSED) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4 Canonical 3'UTR Autoimmune ASO Pipeline")
    parser.add_argument("--phase", required=True, choices=["audit", "gpu", "finalize"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mask-mode", default="mc16", choices=["mc16", "unif025", "zero"])
    parser.add_argument("--manifest", default=str(AUDIT_MANIFEST_JSON))
    parser.add_argument("--gpu-out", default=str(GPU_SCORED_JSON))
    parser.add_argument("--genes", default="", help="Optional comma-separated gene subset for --phase gpu")
    parser.add_argument("--panel-genes", default=",".join(DEFAULT_PANEL_5), help="Exact 5 curated genes for --phase finalize")
    parser.add_argument("--scratch-dir", default=os.environ.get("IMMUNOASO_SCRATCH", str(RUN_DIR)))
    parser.add_argument("--api-cache-dir", default=os.environ.get("IMMUNOASO_API_CACHE", str(RUN_DIR / "pharma_api_cache")))
    parser.add_argument("--ensembl-cache-dir", default=os.environ.get("IMMUNOASO_ENSEMBL_CACHE", str(RUN_DIR / "ensembl_lookup_cache")))
    parser.add_argument("--top-k-audit", type=int, default=6)
    args = parser.parse_args()

    if args.phase == "audit":
        run_phase_audit(Path(args.ensembl_cache_dir), Path(args.manifest))
    elif args.phase == "gpu":
        gf = [x.strip().upper() for x in args.genes.split(",") if x.strip()] or None
        run_phase_gpu(Path(args.manifest), Path(args.gpu_out), args.device, args.mask_mode, gf)
    elif args.phase == "finalize":
        pg = [x.strip().upper() for x in args.panel_genes.split(",") if x.strip()]
        run_phase_finalize(
            Path(args.manifest),
            Path(args.gpu_out),
            pg,
            Path(args.scratch_dir),
            Path(args.api_cache_dir),
            top_k_audit_per_gene=args.top_k_audit,
        )


if __name__ == "__main__":
    main()
