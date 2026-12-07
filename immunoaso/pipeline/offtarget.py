"""Streaming transcriptome & clinical nuclear pre-mRNA off-target scanner (C++17 + OpenMP + Kim Nature 2023).

Supports:
  1. Exact 0/1/2-mismatch Watson-Crick scanning via C++17 + OpenMP 2-bit XOR/popcount (`scan_fasta_offtargets`).
  2. Kim et al. (Nature 2023, PMC10371869) nuclear pre-mRNA clinical specificity profiling:
       - Full-length (L-nt) + end-trimmed core (14-mer / up to 6-nt overhang trim) scanning;
       - G-U wobble-aware duplex thermodynamics via ViennaRNA `RNA.duplexfold` (`ddg_margin_kcal >= +2.5`);
       - Consequence stratification by nuclear feature class (`EXON`, `INTRON_5KB`, `PAS_250NT`,
         `SPLICE_JUNCTION`, `SNRNA_SNORNA`);
       - Direct clinical reference calibration against FDA-approved `nusinersen` (SMN2 ISS-N1)
         and clinical N-of-1 `milasen` (MFSD8).
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from immunoaso.accel import scan_offtargets_2bit

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Clinical steric-blocking reference ASOs (Kim et al., Nature 2023; FDA-approved nusinersen)
CLINICAL_REFERENCE_ASOS: Dict[str, Dict[str, str]] = {
    "nusinersen": {
        "aso_dna": "TCACTTTCATAATGCTGG",
        "target_gene": "SMN2",
        "chemistry": "2'-MOE-PS",
        "role": "FDA-approved splice-switching steric ASO (ISS-N1)",
    },
    "milasen": {
        "aso_dna": "CCAAGTGGTCCATGGTGGT",
        "target_gene": "MFSD8",
        "chemistry": "2'-MOE-PS",
        "role": "N-of-1 clinical steric ASO (Kim et al. NEJM 2019 / Nature 2023)",
    },
}

# Nuclear pre-mRNA consequence weights for steric-blocking ASOs
FEATURE_CONSEQUENCE_WEIGHTS: Dict[str, float] = {
    "SPLICE_JUNCTION": 3.0,
    "PAS_250NT": 2.5,
    "EXON": 2.0,
    "SNRNA_SNORNA": 2.5,
    "INTRON_5KB": 1.0,
    "OTHER": 0.5,
}

ROCHE_KIM_DDG_MARGIN_KCAL = 2.5


def aso_to_target_sense(aso_dna: str) -> str:
    """Convert 5'->3' ASO DNA sequence to its reverse-complement target RNA/cDNA sense strand."""
    return aso_dna.strip().upper().translate(COMP_DNA)[::-1]


def classify_nuclear_feature_header(header: str) -> str:
    """Infer nuclear pre-mRNA feature class from FASTA header annotations."""
    h = header.upper()
    if any(k in h for k in ("SPLICE", "5SS", "3SS", "DONOR", "ACCEPTOR", "JUNCTION")):
        return "SPLICE_JUNCTION"
    if any(k in h for k in ("PAS", "POLYA", "3UTR", "3_UTR", "ISOISG")):
        return "PAS_250NT"
    if any(k in h for k in ("SNRNA", "SNORNA", "U1_", "U2_", "U4_", "U6_")):
        return "SNRNA_SNORNA"
    if "INTRON" in h:
        return "INTRON_5KB"
    if any(k in h for k in ("EXON", "CDS", "TRANSCRIPT", "ENST", "GENE_SYMBOL")):
        return "EXON"
    return "OTHER"


def count_mismatches_and_gu_wobbles(aso_dna: str, target_sense_dna: str) -> Tuple[int, int, int]:
    """Compare 5'->3' ASO DNA against 5'->3' target sense DNA of identical length.

    ASO binds antiparallel to target RNA: aso[i] pairs with target_rna[L - 1 - i].
    Returns:
      (wc_mismatches, gu_wobbles, non_wobble_mismatches)
    where G-U wobble pairs are (ASO='G', target='T'/'U') or (ASO='T'/'U', target='G').
    """
    a = aso_dna.strip().upper().replace("U", "T")
    t = target_sense_dna.strip().upper().replace("U", "T")
    if len(a) != len(t):
        raise ValueError(f"Length mismatch: aso={len(a)} vs target={len(t)}")
    L = len(a)
    wc_pairs = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}
    gu_pairs = {("G", "T"), ("T", "G")}
    wc_mm = 0
    gu_wob = 0
    for i in range(L):
        pair = (a[i], t[L - 1 - i])
        if pair in wc_pairs:
            continue
        wc_mm += 1
        if pair in gu_pairs:
            gu_wob += 1
    return wc_mm, gu_wob, wc_mm - gu_wob


def evaluate_offtarget_duplex_ddg(aso_dna: str, off_target_sense_dna: str) -> Tuple[float, float, float, int]:
    """Evaluate RNA:ASO duplex free energy margin (ddG = dG_offtarget - dG_ontarget) via ViennaRNA.

    Positive ddG means the off-target duplex is LESS stable than the perfect on-target duplex
    (safer; clinical margin target >= +2.5 kcal/mol).
    Returns: (dg_ontarget, dg_offtarget, ddg_margin_kcal, gu_wobble_count)
    """
    import RNA

    aso_rna = aso_dna.strip().upper().replace("T", "U")
    on_target_rna = aso_to_target_sense(aso_dna).replace("T", "U")
    off_rna = off_target_sense_dna.strip().upper().replace("T", "U")
    dg_on = float(RNA.duplexfold(aso_rna, on_target_rna).energy)
    dg_off = float(RNA.duplexfold(aso_rna, off_rna).energy)
    gu_wob = 0
    if len(aso_dna.strip()) == len(off_target_sense_dna.strip()):
        _, gu_wob, _ = count_mismatches_and_gu_wobbles(aso_dna, off_target_sense_dna)
    return dg_on, dg_off, float(dg_off - dg_on), gu_wob


def generate_end_trimmed_cores(aso_dna: str, core_len: int = 14, max_trim_total: int = 6) -> List[str]:
    """Generate unique contiguous core sub-oligos with <= max_trim_total combined 5'/3' end trimming.

    Follows Kim et al. (Nature 2023) clinical off-target specification (e.g., 20-nt ASO -> 14-mer cores).
    """
    seq = aso_dna.strip().upper()
    L = len(seq)
    eff_core = min(L, max(core_len, L - max_trim_total))
    if eff_core >= L:
        return [seq]
    seen = set()
    cores = []
    for i in range(0, L - eff_core + 1):
        sub = seq[i : i + eff_core]
        if sub not in seen:
            seen.add(sub)
            cores.append(sub)
    return cores


@dataclass
class NuclearOffTargetReport:
    aso_dna: str
    full_0mm: int
    full_1mm: int
    full_2mm: int
    core_len: int
    core_0mm_max: int
    core_1mm_max: int
    core_0mm_sum: int
    weighted_nuclear_burden: float
    feature_0mm_counts: Dict[str, int] = field(default_factory=dict)
    feature_1mm_counts: Dict[str, int] = field(default_factory=dict)
    clinical_risk_tier: str = "LOW"
    passes_nuclear_specificity_gate: bool = True


def scan_fasta_offtargets(
    aso_seqs: Sequence[str],
    fasta_path: Path,
    exclude_substrings: Sequence[str] = (),
    chunk_transcripts: int = 8192,
) -> Tuple[np.ndarray, int, int]:
    """
    Stream a plain or .gz cDNA/pre-mRNA FASTA file and compute exact 0/1/2-mismatch off-target counts
    for all ASO sequences using the C++17 + OpenMP 2-bit XOR/popcount engine.

    Returns:
      counts: int32 array [len(aso_seqs), 3] -> (0mm, 1mm, 2mm)
      n_transcripts: total scanned non-excluded transcripts
      total_nt: total scanned nucleotides
    """
    target_queries = [aso_to_target_sense(s) for s in aso_seqs]
    total_counts = np.zeros((len(target_queries), 3), dtype=np.int32)
    n_tx = 0
    total_nt = 0

    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    batch: List[bytes] = []
    cur_parts: List[bytes] = []
    skip = False

    def flush():
        nonlocal batch
        if not batch:
            return
        total_counts[:] += scan_offtargets_2bit(target_queries, batch, use_cpp=True)
        batch = []

    with opener(fasta_path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if cur_parts and not skip:
                    seq_b = b"".join(cur_parts)
                    batch.append(seq_b)
                    n_tx += 1
                    total_nt += len(seq_b)
                    if len(batch) >= chunk_transcripts:
                        flush()
                cur_parts = []
                hdr = line.decode("ascii", errors="ignore")
                skip = any(ex in hdr for ex in exclude_substrings if ex)
            elif not skip:
                cur_parts.append(line.strip())
        if cur_parts and not skip:
            seq_b = b"".join(cur_parts)
            batch.append(seq_b)
            n_tx += 1
            total_nt += len(seq_b)
        flush()

    return total_counts, n_tx, total_nt


def scan_nuclear_offtargets_clinical(
    aso_seqs: Sequence[str],
    fasta_path: Path,
    exclude_substrings: Sequence[str] = (),
    core_len: int = 14,
    max_trim_total: int = 6,
    chunk_transcripts: int = 4096,
) -> Tuple[List[NuclearOffTargetReport], int, int]:
    """Kim et al. (Nature 2023) clinical nuclear pre-mRNA off-target profiling.

    Single-pass streaming over plain or .gz FASTA (supports pre-mRNA exon + 5kb intron + PAS/snRNA
    references), computing:
      - Full-length 0/1/2-mm hits stratified by nuclear feature class (SPLICE_JUNCTION, PAS_250NT,
        EXON, SNRNA_SNORNA, INTRON_5KB, OTHER);
      - End-trimmed core (14-mer / <=6-nt trim) 0/1-mm hits;
      - Consequence-weighted nuclear burden and clinical risk tier (LOW / MODERATE / HIGH).
    """
    seqs = [s.strip().upper() for s in aso_seqs]
    n_aso = len(seqs)
    if n_aso == 0:
        return [], 0, 0

    full_queries = [aso_to_target_sense(s) for s in seqs]
    core_slices: List[Tuple[int, int, int]] = []  # (aso_idx, start_q, end_q)
    core_queries: List[str] = []
    for i, s in enumerate(seqs):
        cs = generate_end_trimmed_cores(s, core_len=core_len, max_trim_total=max_trim_total)
        q0 = len(core_queries)
        core_queries.extend([aso_to_target_sense(c) for c in cs])
        core_slices.append((i, q0, len(core_queries)))

    # Accumulators per feature class for full-length queries
    feat_names = list(FEATURE_CONSEQUENCE_WEIGHTS.keys())
    feat_counts = {fn: np.zeros((n_aso, 3), dtype=np.int32) for fn in feat_names}
    core_counts = np.zeros((len(core_queries), 3), dtype=np.int32)

    batches_by_feat: Dict[str, List[bytes]] = {fn: [] for fn in feat_names}
    n_tx = 0
    total_nt = 0

    def flush_feat(fn: str):
        b = batches_by_feat[fn]
        if not b:
            return
        feat_counts[fn][:] += scan_offtargets_2bit(full_queries, b, use_cpp=True)
        if core_queries:
            core_counts[:] += scan_offtargets_2bit(core_queries, b, use_cpp=True)
        batches_by_feat[fn] = []

    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    cur_parts: List[bytes] = []
    cur_feat = "OTHER"
    skip = False

    with opener(fasta_path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if cur_parts and not skip:
                    seq_b = b"".join(cur_parts)
                    batches_by_feat[cur_feat].append(seq_b)
                    n_tx += 1
                    total_nt += len(seq_b)
                    if len(batches_by_feat[cur_feat]) >= chunk_transcripts:
                        flush_feat(cur_feat)
                cur_parts = []
                hdr = line.decode("ascii", errors="ignore")
                skip = any(ex in hdr for ex in exclude_substrings if ex)
                cur_feat = classify_nuclear_feature_header(hdr)
            elif not skip:
                cur_parts.append(line.strip())
        if cur_parts and not skip:
            seq_b = b"".join(cur_parts)
            batches_by_feat[cur_feat].append(seq_b)
            n_tx += 1
            total_nt += len(seq_b)
        for fn in feat_names:
            flush_feat(fn)

    reports: List[NuclearOffTargetReport] = []
    for i, seq in enumerate(seqs):
        f0_map = {fn: int(feat_counts[fn][i, 0]) for fn in feat_names if int(feat_counts[fn][i, 0]) > 0}
        f1_map = {fn: int(feat_counts[fn][i, 1]) for fn in feat_names if int(feat_counts[fn][i, 1]) > 0}
        full_0 = sum(int(feat_counts[fn][i, 0]) for fn in feat_names)
        full_1 = sum(int(feat_counts[fn][i, 1]) for fn in feat_names)
        full_2 = sum(int(feat_counts[fn][i, 2]) for fn in feat_names)

        _, q0, q1 = core_slices[i]
        c_sub = core_counts[q0:q1]
        c0_max = int(c_sub[:, 0].max()) if len(c_sub) else 0
        c1_max = int(c_sub[:, 1].max()) if len(c_sub) else 0
        c0_sum = int(c_sub[:, 0].sum()) if len(c_sub) else 0

        burden = 0.0
        for fn, w in FEATURE_CONSEQUENCE_WEIGHTS.items():
            burden += w * (
                10.0 * int(feat_counts[fn][i, 0])
                + 2.0 * int(feat_counts[fn][i, 1])
                + 0.25 * int(feat_counts[fn][i, 2])
            )
        burden += 1.5 * c0_max

        if full_0 > 0 or burden >= 15.0:
            tier = "HIGH"
            passes = False
        elif full_1 >= 3 or c0_max >= 5 or burden >= 6.0:
            tier = "MODERATE"
            passes = True
        else:
            tier = "LOW"
            passes = True

        reports.append(
            NuclearOffTargetReport(
                aso_dna=seq,
                full_0mm=full_0,
                full_1mm=full_1,
                full_2mm=full_2,
                core_len=min(len(seq), max(core_len, len(seq) - max_trim_total)),
                core_0mm_max=c0_max,
                core_1mm_max=c1_max,
                core_0mm_sum=c0_sum,
                weighted_nuclear_burden=round(burden, 2),
                feature_0mm_counts=f0_map,
                feature_1mm_counts=f1_map,
                clinical_risk_tier=tier,
                passes_nuclear_specificity_gate=passes,
            )
        )

    return reports, n_tx, total_nt
