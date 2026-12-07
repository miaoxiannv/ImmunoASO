"""ImmunoASO v4 Zero-Friction Therapeutic Design, Variant Scoring, and Wet-Lab Order Audit Pipeline."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from immunoaso.models.safety_chem import TLR78SafetyScorer

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

CSE_HEXAMERS = (
    "AATAAA", "ATTAAA", "TATAAA", "AGTAAA", "AATACA", "CATAAA",
    "AATATA", "GATAAA", "AATGAA", "AATAAG", "ACTAAA", "AAGAAA",
)


def seq_to_onehot_nl4(seq: str) -> np.ndarray:
    """Strict N -> [0, 0, 0, 0] one-hot (L, 4) float32."""
    arr = BASE_LUT[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    oh = np.zeros((len(arr), 4), dtype=np.float32)
    for b in range(4):
        oh[arr == b, b] = 1.0
    return oh


def align_205_cse_from_1024(seq_1024: str) -> np.ndarray:
    """Align 205-nt CisEncoderV2 window (4, 205) with canonical CSE hexamer at index 70."""
    center = len(seq_1024) // 2
    up_win = seq_1024[max(0, center - 45) : max(0, center - 5)]
    cse_pos = None
    for hx in CSE_HEXAMERS:
        idx = up_win.rfind(hx)
        if idx >= 0:
            cse_pos = max(0, center - 45) + idx
            break
    if cse_pos is None:
        cse_pos = center - 20
    s205 = cse_pos - 70
    e205 = s205 + 205
    if s205 < 0:
        sub = ("N" * (-s205)) + seq_1024[:e205]
    elif e205 > len(seq_1024):
        sub = seq_1024[s205:] + ("N" * (e205 - len(seq_1024)))
    else:
        sub = seq_1024[s205:e205]
    return seq_to_onehot_nl4(sub).T


@dataclass
class OrderAuditRow:
    name: str
    aso_dna: str
    input_chem: str
    input_gate_pass: bool
    input_max_htlr8: float
    input_hazards: str
    is_5p_tlr7_antagonist: bool
    is_human_mouse_tlr7_divergent: bool
    shielded_chem: str
    shielded_gate_pass: bool
    shielded_max_htlr8: float
    shielded_stealth_v2: float
    shielded_order_idt: str
    matched_nt_dna: str
    matched_nt_order_idt: str


def audit_wetlab_order_table(
    rows: list[dict[str, str]],
    scorer: TLR78SafetyScorer,
    prefer_shield: str = "M",
    use_5mc: bool = True,
) -> list[OrderAuditRow]:
    """Audit a batch of candidate ASO sequences against PMC13043311 gates and compute shielded rescues."""
    out: list[OrderAuditRow] = []
    for i, r in enumerate(rows):
        name = str(r.get("name") or r.get("id") or f"ASO_{i+1:03d}")
        seq = str(r.get("aso_dna") or r.get("seq") or r.get("sequence") or "").strip().upper()
        if not seq:
            continue
        in_chem = str(r.get("chem_pat") or r.get("chem") or ("O" * len(seq))).strip()
        pat, before, after = scorer.optimize_sugar_shield(
            seq, base_chem_pat=in_chem, prefer=prefer_shield, use_5mc=use_5mc
        )
        nt_seq, nt_rep = scorer.design_matched_nt_control(seq, pat, use_5mc=use_5mc)
        out.append(
            OrderAuditRow(
                name=name,
                aso_dna=after.aso_dna,
                input_chem=before.chem_pat,
                input_gate_pass=before.passes_hard_safety_gate,
                input_max_htlr8=before.max_htlr8,
                input_hazards="; ".join(before.hazard_reasons) if before.hazard_reasons else "NONE",
                is_5p_tlr7_antagonist=after.is_5p_tlr7_antagonist_confounder,
                is_human_mouse_tlr7_divergent=after.is_human_mouse_tlr7_divergent,
                shielded_chem=pat,
                shielded_gate_pass=after.passes_hard_safety_gate,
                shielded_max_htlr8=after.max_htlr8,
                shielded_stealth_v2=after.stealth_v2,
                shielded_order_idt=after.synthesis_notation,
                matched_nt_dna=nt_seq,
                matched_nt_order_idt=nt_rep.synthesis_notation,
            )
        )
    return out


def design_steric_asos_from_sequence(
    sense_seq_1024: str,
    scorer: TLR78SafetyScorer,
    rbp_spatial_64: Optional[np.ndarray] = None,
    rbp_names: Optional[list[str]] = None,
    aso_len: int = 20,
    window_half_nt: int = 128,
    step_nt: int = 2,
    top_k: int = 10,
    prefer_shield: str = "M",
    use_5mc: bool = True,
) -> list[dict[str, Any]]:
    """Tile steric-blocking ASOs across a 1,024-nt PAS sequence, scored by RBP spatial leverage + safety."""
    seq = sense_seq_1024.strip().upper().replace("U", "T")
    L = len(seq)
    center = L // 2
    lo = max(0, center - window_half_nt)
    hi = min(L - aso_len, center + window_half_nt - aso_len)

    cands: list[dict[str, Any]] = []
    for pos in range(lo, hi + 1, max(1, step_nt)):
        target_sense = seq[pos : pos + aso_len]
        if len(target_sense) != aso_len or "N" in target_sense:
            continue
        aso_dna = target_sense.translate(COMP_DNA)[::-1]
        gc = (aso_dna.count("G") + aso_dna.count("C")) / float(aso_len)
        if gc < 0.30 or gc > 0.75 or "GGGG" in aso_dna:
            continue

        pat, before, after = scorer.optimize_sugar_shield(aso_dna, prefer=prefer_shield, use_5mc=use_5mc)
        if not after.passes_hard_safety_gate:
            continue

        # Compute 16-nt RBP footprint coverage score if RBPFoundationEncoder263 profile provided
        rbp_cov = 0.0
        top_evicted: list[str] = []
        if rbp_spatial_64 is not None and rbp_spatial_64.ndim == 2 and rbp_spatial_64.shape[1] == 64:
            b0 = max(0, min(63, pos // 16))
            b1 = max(b0, min(63, (pos + aso_len - 1) // 16))
            span_prof = rbp_spatial_64[:, b0 : b1 + 1].max(axis=1)
            rbp_cov = float(span_prof.mean())
            if rbp_names:
                top_idx = np.argsort(-span_prof)[:5]
                top_evicted = [rbp_names[int(k)] for k in top_idx if span_prof[int(k)] > 0.15]

        # Favor core PAS regulatory region ([-100, +80] nt), strong RBP footprint, high stealth, optimal GC
        rel_off = pos - center
        pas_prox_bonus = 1.0 if (-100 <= rel_off <= 80) else 0.5
        antag_pen = 10.0 if after.is_5p_tlr7_antagonist_confounder else 0.0
        rank_score = (
            after.stealth_v2 * 0.50
            + rbp_cov * 120.0
            + pas_prox_bonus * 12.0
            - abs(gc - 0.52) * 35.0
            - antag_pen
        )
        nt_seq, nt_rep = scorer.design_matched_nt_control(aso_dna, pat, use_5mc=use_5mc)
        cands.append(
            {
                "rank_score": round(float(rank_score), 2),
                "offset_from_pas_nt": int(rel_off),
                "aso_dna_5to3": aso_dna,
                "target_sense_5to3": target_sense,
                "gc_frac": round(gc, 3),
                "rbp_footprint_score": round(rbp_cov, 4),
                "top_evicted_rbps": top_evicted,
                "chem_pat": pat,
                "raw_2ome_max_htlr8": before.max_htlr8,
                "shielded_max_htlr8": after.max_htlr8,
                "stealth_v2": after.stealth_v2,
                "five_prime_3mer": after.five_prime_3mer,
                "is_5p_tlr7_antag": after.is_5p_tlr7_antagonist_confounder,
                "passes_hard_safety_gate": after.passes_hard_safety_gate,
                "synthesis_order_idt": after.synthesis_notation,
                "matched_nt_dna": nt_seq,
                "matched_nt_order_idt": nt_rep.synthesis_notation,
            }
        )

    cands.sort(key=lambda d: -d["rank_score"])
    # Greedy non-overlapping selection (min 6 nt spacing between chosen leads)
    selected: list[dict[str, Any]] = []
    for c in cands:
        if all(abs(c["offset_from_pas_nt"] - s["offset_from_pas_nt"]) >= 6 for s in selected):
            selected.append(c)
            if len(selected) >= top_k:
                break
    return selected


@torch.no_grad()
def score_3utr_variant_v4(
    wt_seq_1024: str,
    alt_seq_1024: str,
    rbp_encoder=None,
    rbp_names: Optional[list[str]] = None,
    cis_encoder=None,
    device: Optional[torch.device] = None,
    top_k_rbps: int = 10,
) -> dict[str, Any]:
    """Score a 3'UTR variant (WT vs ALT 1,024-nt sense RNA) with CisEncoderV2 + RBPFoundationEncoder263."""
    dev = device or torch.device("cpu")
    wt = wt_seq_1024.strip().upper().replace("U", "T")
    alt = alt_seq_1024.strip().upper().replace("U", "T")
    if len(wt) != 1024 or len(alt) != 1024:
        raise ValueError(f"Expected 1,024-nt WT and ALT sequences, got {len(wt)} and {len(alt)}")

    result: dict[str, Any] = {
        "n_diffs": int(sum(a != b for a, b in zip(wt, alt))),
    }

    if cis_encoder is not None:
        x_cis = torch.from_numpy(
            np.stack([align_205_cse_from_1024(wt), align_205_cse_from_1024(alt)], axis=0)
        ).to(dev).float()
        fc = cis_encoder(x_cis, lib_ids=None)["f_cis"].cpu().numpy()
        result["cis_f_wt"] = round(float(fc[0]), 4)
        result["cis_f_alt"] = round(float(fc[1]), 4)
        result["delta_f_cis"] = round(float(fc[1] - fc[0]), 4)

    if rbp_encoder is not None:
        x_rbp = torch.from_numpy(
            np.stack([seq_to_onehot_nl4(wt), seq_to_onehot_nl4(alt)], axis=0)
        ).to(dev).float()
        intr = rbp_encoder.extract_intrinsic(x_rbp)
        dp_loc = (intr["p_local"][1] - intr["p_local"][0]).cpu().numpy()
        dp_sp = (intr["p_spatial"][1] - intr["p_spatial"][0]).cpu().numpy()  # (R, 64)
        names = rbp_names or [f"RBP_{i}" for i in range(len(dp_loc))]

        order_gain = np.argsort(-dp_loc)[:top_k_rbps]
        order_loss = np.argsort(dp_loc)[:top_k_rbps]
        result["top_gained_rbps"] = [
            {
                "rbp": names[int(i)],
                "delta_p_local": round(float(dp_loc[int(i)]), 4),
                "max_delta_spatial_bin": int(np.argmax(dp_sp[int(i)])),
                "max_delta_spatial_val": round(float(dp_sp[int(i)].max()), 4),
            }
            for i in order_gain
        ]
        result["top_lost_rbps"] = [
            {
                "rbp": names[int(i)],
                "delta_p_local": round(float(dp_loc[int(i)]), 4),
                "min_delta_spatial_bin": int(np.argmin(dp_sp[int(i)])),
                "min_delta_spatial_val": round(float(dp_sp[int(i)].min()), 4),
            }
            for i in order_loss
        ]
    return result


def write_order_audit_tsv(rows: list[OrderAuditRow], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
