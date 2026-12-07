#!/usr/bin/env python3
"""Phase 1B Prep: Extract frozen ESM-2 (650M) embeddings for all 284 RBPs on HPC GPU.

Handles arbitrary-length proteins (>1,022 aa) via overlapping 1,020-aa windows (stride 512)
with residue-level mean pooling across valid non-special tokens, producing L2-normalized and
raw 1,280-dim embeddings plus exact protein cosine similarity audit on known RBP paralog pairs
(NUDT21/CPSF6/CPSF7, MBNL1/MBNL2, PTBP1/PTBP2, ZFP36/ZFP36L1/ZFP36L2, YTHDF1/YTHDF2).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def embed_protein_sequence(
    seq: str,
    tokenizer,
    model,
    device: torch.device,
    win_aa: int = 1020,
    stride_aa: int = 512,
) -> torch.Tensor:
    """Mean-pool residue representations across full sequence (overlapping chunks if > win_aa)."""
    seq_clean = "".join(ch for ch in seq.strip().upper() if ch.isalpha())
    L = len(seq_clean)
    if L == 0:
        raise ValueError("Empty protein sequence encountered")

    if L <= win_aa:
        chunks = [seq_clean]
    else:
        chunks = []
        pos = 0
        while pos < L:
            end = min(L, pos + win_aa)
            chunks.append(seq_clean[pos:end])
            if end == L:
                break
            pos += stride_aa

    weighted_sum = None
    total_res = 0
    for ch in chunks:
        toks = tokenizer(ch, return_tensors="pt", add_special_tokens=True)
        toks = {k: v.to(device) for k, v in toks.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(**toks)
        # Strip <cls> (index 0) and <eos> (last index)
        h = out.last_hidden_state[0, 1:-1, :].float()
        n_res = h.size(0)
        if weighted_sum is None:
            weighted_sum = h.sum(dim=0)
        else:
            weighted_sum = weighted_sum + h.sum(dim=0)
        total_res += n_res

    return (weighted_sum / float(max(1, total_res))).cpu()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = REPO_ROOT / "checkpoints/pretrained/esm2_t33_650M_UR50D"
    clean_dir = REPO_ROOT / "data/rbp_clip_expansion/rbp263_clean_pack"
    uni_path = clean_dir / "rbp_uniprot_sequences.json"
    out_path = clean_dir / "esm2_650m_rbp284_embeddings.pt"
    audit_path = clean_dir / "esm2_650m_rbp284_audit.json"

    print(
        f"=== Extracting ESM-2 (650M) Embeddings | Device: {device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===",
        flush=True,
    )
    uni_raw = json.loads(uni_path.read_text(encoding="utf-8"))
    seq_map = uni_raw["sequences"] if ("sequences" in uni_raw and isinstance(uni_raw["sequences"], dict)) else uni_raw

    rbps = sorted(seq_map.keys())
    print(f"[UNIPROT] Loaded {len(rbps)} RBP protein sequences", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
    model.eval()
    print(f"[MODEL] Loaded local ESM-2 650M from {model_dir} in {time.time()-t0:.1f}s", flush=True)

    embs = []
    lengths = []
    for i, rbp in enumerate(rbps):
        entry = seq_map[rbp]
        seq = entry["sequence"] if isinstance(entry, dict) else str(entry)
        e = embed_protein_sequence(seq, tokenizer, model, device)
        embs.append(e)
        lengths.append(len(seq))
        if (i + 1) % 50 == 0 or (i + 1) == len(rbps):
            print(f"  Embedded {i+1:3d}/{len(rbps)} RBPs ({time.time()-t0:.1f}s)", flush=True)

    raw_mat = torch.stack(embs, dim=0)  # (N, 1280)
    norm_mat = F.normalize(raw_mat, p=2, dim=-1)
    assert torch.isfinite(raw_mat).all(), "Non-finite values in ESM-2 embeddings!"

    cos_sim = (norm_mat @ norm_mat.T).numpy()
    rbp_to_idx = {r: i for i, r in enumerate(rbps)}

    sanity_pairs = [
        ("MBNL1", "MBNL2"),
        ("PTBP1", "PTBP2"),
        ("CPSF6", "CPSF7"),
        ("NUDT21", "CPSF6"),
        ("CSTF2", "CSTF2T"),
        ("ZFP36", "ZFP36L1"),
        ("ZFP36L1", "ZFP36L2"),
        ("YTHDF1", "YTHDF2"),
        ("HNRNPA1", "HNRNPA2B1"),
        ("U2AF1", "U2AF2"),
    ]
    pair_sims = {}
    for a, b in sanity_pairs:
        if a in rbp_to_idx and b in rbp_to_idx:
            pair_sims[f"{a}__vs__{b}"] = float(cos_sim[rbp_to_idx[a], rbp_to_idx[b]])

    off_diag = cos_sim[~np.eye(len(rbps), dtype=bool)]
    payload = {
        "model_name": "facebook/esm2_t33_650M_UR50D",
        "rbps": rbps,
        "lengths_aa": lengths,
        "embeddings_raw": raw_mat,
        "embeddings_l2": norm_mat,
        "dim": int(raw_mat.size(1)),
    }
    torch.save(payload, out_path)

    audit = {
        "n_rbps": len(rbps),
        "dim": int(raw_mat.size(1)),
        "mean_offdiag_cosine": float(off_diag.mean()),
        "std_offdiag_cosine": float(off_diag.std()),
        "paralog_sanity_cosines": pair_sims,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} ({raw_mat.shape}) | audit: {json.dumps(audit)}", flush=True)


if __name__ == "__main__":
    main()
