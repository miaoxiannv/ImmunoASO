"""Streaming transcriptome-wide exact 0/1/2-mismatch off-target scanner (C++17 + OpenMP)."""
import gzip
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from immunoaso.accel import scan_offtargets_2bit

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def aso_to_target_sense(aso_dna: str) -> str:
    """Convert 5'->3' ASO DNA sequence to its reverse-complement target RNA/cDNA sense strand."""
    return aso_dna.strip().upper().translate(COMP_DNA)[::-1]


def scan_fasta_offtargets(
    aso_seqs: Sequence[str],
    fasta_path: Path,
    exclude_substrings: Sequence[str] = (),
    chunk_transcripts: int = 8192,
) -> Tuple[np.ndarray, int, int]:
    """
    Stream a plain or .gz cDNA FASTA file and compute exact 0/1/2-mismatch off-target counts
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
