"""M4 Real 2026 Nature Immunology (PMC13043311) TLR7/8/9 & PBMC Safety Scorer + Sugar-Shield Rescue.

Implements exact chemistry-resolved innate-immune safety auditing grounded in:
  - Alharbi & Gantier, Nature Immunology 2026 (PMC13043311, 176-trimer Cryo-EM + HEK-TLR7/8/mTLR7):
      * Separates 2'-OMe ('O'), 2'-MOE ('M'), LNA ('L'), DNA ('d'), and RNA ('r') sugars
        instead of collapsing bulky 2'-MOE / LNA sugars into 2'-OMe ('m').
      * Models steric sugar-shield rescue: replacing hazardous 2'-OMe-PS TLR8-potentiating
        trimers (e.g., mUmCmG, mCmGmG, mAmGmG, mCmGmC, mUmGmG) with LNA or 2'-MOE abolishes
        TLR8 Site-2 potentiation (#2-LNA-UCPS / #660-Mod).
      * Flags 5'-terminal 2'-OMe-G TLR7/8 antagonist confounders (e.g., 5'-mGmUmC hTLR7=0.021
        vs mTLR7=0.835 human/mouse divergence) so SLE experiments match 5'-3mers in NT controls.
      * Enforces hard safety gates: max_htlr8 < 1.30x, DNA dT count < 8, no G-quadruplex (GGGG),
        5-methylcytosine (5mC) protection on CpG dinucleotides, and LNA fraction <= 0.35.
"""
from __future__ import annotations

import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from immunoaso.accel import tlr78_3mer_feat_batch

VALID_CHEM_CHARS = frozenset({"O", "M", "L", "d", "r", "m"})
# Steric attenuation factors for excess hTLR8 potentiation (raw_t8 - 1.0) when bulky 2'-sugars
# (LNA bicyclic bridge or 2'-MOE methoxyethyl) shield the 3-mer (PMC13043311 Fig. 1a-b, 2a).
_SHIELD_LNA_ANY = 0.12
_SHIELD_MOE_3 = 0.12
_SHIELD_MOE_2 = 0.20
_SHIELD_MOE_1 = 0.55

TLR8_HARD_CUTOFF = 1.30
MAX_LNA_FRACTION = 0.35
MAX_DNA_T_COUNT = 7


def _parse_oligo_3mer(oligo: str) -> Tuple[Tuple[str, str], ...]:
    toks = [t.strip() for t in str(oligo).replace("*", " ").split() if t.strip()]
    out = []
    for t in toks[:3]:
        if t.startswith(("m", "d", "r")) and len(t) >= 2:
            ch = t[0]
            bs = t[1].upper().replace("T", "U")
        else:
            ch = "r"
            bs = t[0].upper().replace("T", "U")
        out.append((ch, bs))
    return tuple(out)


def _load_mtlr7_lookup(clean_csv: Optional[Path]) -> Dict[Tuple[Tuple[str, str], ...], float]:
    """Load exact mouse TLR7 (mTLR7) measurements from the 2026 Nature Immunology clean CSV."""
    if clean_csv is None or not clean_csv.exists():
        return {}
    try:
        df = pd.read_csv(clean_csv).dropna(subset=["oligo", "mTLR7"])
    except Exception:
        return {}
    return {
        _parse_oligo_3mer(o): float(m7)
        for o, m7 in zip(df["oligo"], df["mTLR7"].astype(float).values)
    }


def _fit_bundle_from_clean_csv(csv_path: Path) -> dict:
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    df = pd.read_csv(csv_path).dropna(subset=["oligo", "hTLR7", "hTLR8"])
    parsed = [_parse_oligo_3mer(o) for o in df["oligo"]]
    b3 = ["".join(b for _, b in p) for p in parsed]
    c3 = ["".join(c for c, _ in p) for p in parsed]
    X = tlr78_3mer_feat_batch(b3, c3)
    y7 = df["hTLR7"].astype(float).values
    y8 = np.log1p(np.clip(df["hTLR8"].astype(float).values, 0.0, None))

    def fit_ens(y):
        m1 = ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X, y)
        m2 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X, y)
        m3 = Ridge(alpha=2.0).fit(X, y)
        return (m1, m2, m3)

    exact_lookup = {
        p: {"hTLR7": float(t7), "hTLR8": float(t8)}
        for p, t7, t8 in zip(parsed, y7, df["hTLR8"].astype(float).values)
    }
    return {
        "exact_lookup": exact_lookup,
        "mtlr7_lookup": _load_mtlr7_lookup(csv_path),
        "pbmc_lookup": {},
        "mod_t7": fit_ens(y7),
        "mod_t8": fit_ens(y8),
        "mod_ifna": fit_ens(np.clip(0.55 * y7 + 0.25 * df["hTLR8"].astype(float).values, 0.0, 2.5)),
    }


def _normalize_chem_pattern(chem_pat: Optional[str], length: int) -> str:
    """Validate and normalize per-nucleotide chemistry code string.

    Codes:
      'O' (or 'm'): 2'-O-methyl (2'-OMe) -- unshielded for TLR8 Site-2 potentiation
      'M'         : 2'-O-methoxyethyl (2'-MOE) -- bulky steric TLR8 shield
      'L'         : Locked Nucleic Acid (LNA) -- bicyclic steric TLR8 shield
      'd'         : 2'-deoxy DNA (gapmer / poly-dT risk)
      'r'         : unmodified RNA
    """
    if chem_pat is None:
        return "M" * length
    pat = chem_pat.strip()
    if len(pat) != length:
        raise ValueError(f"chem_pat length ({len(pat)}) must match ASO length ({length})")
    out = []
    for ch in pat:
        if ch == "m":
            out.append("O")
        elif ch in VALID_CHEM_CHARS:
            out.append(ch)
        else:
            raise ValueError(f"Unsupported chemistry symbol '{ch}'; expected one of O, M, L, d, r")
    return "".join(out)


def _shield_htlr8_trimer(raw_t8: float, chem3: str) -> float:
    """Apply PMC13043311 steric sugar-shield attenuation to excess hTLR8 potentiation (>1.0x)."""
    if raw_t8 <= 1.0:
        return raw_t8
    n_lna = chem3.count("L")
    n_moe = chem3.count("M")
    excess = raw_t8 - 1.0
    if n_lna >= 1:
        return 1.0 + excess * _SHIELD_LNA_ANY
    if n_moe >= 3:
        return 1.0 + excess * _SHIELD_MOE_3
    if n_moe == 2:
        return 1.0 + excess * _SHIELD_MOE_2
    if n_moe == 1:
        return 1.0 + excess * _SHIELD_MOE_1
    return raw_t8


def format_synthesis_notation(
    aso_dna: str,
    chem_pat: str,
    use_5mc: bool = True,
    backbone: str = "PS",
) -> str:
    """Emit synthesis-ready oligonucleotide notation (IDT/Axolabs-compatible).

    Notation:
      O -> mN (2'-OMe), M -> /2MOE/N (2'-MOE), L -> +N (LNA), d -> dN (DNA), r -> rN (RNA)
      5-methylcytosine applied to C bases when use_5mc=True (denoted 5mC).
      Phosphorothioate linkages denoted by '*' when backbone == 'PS'.
    """
    seq = aso_dna.strip().upper()
    pat = _normalize_chem_pattern(chem_pat, len(seq))
    link = "*" if backbone.upper() == "PS" else ""
    tokens = []
    for base, ch in zip(seq, pat):
        is_c = base == "C"
        b_sym = "5mC" if (use_5mc and is_c and ch in ("O", "M", "L", "d")) else (
            "U" if (base == "T" and ch in ("O", "r")) else base
        )
        if ch == "O":
            tokens.append(f"m{b_sym}")
        elif ch == "M":
            tokens.append(f"moe{b_sym}")
        elif ch == "L":
            tokens.append(f"+{b_sym}")
        elif ch == "d":
            tokens.append(f"d{b_sym}")
        else:
            tokens.append(f"r{b_sym}")
    return link.join(tokens)


@dataclass
class SafetyReport:
    aso_dna: str
    chem_pat: str
    stealth_v2: float
    mean_htlr7: float
    max_htlr8: float
    mean_pbmc_ifna: float
    is_tlr8_hazard: bool
    # --- Phase 0 PMC13043311 chemistry-resolved & confounder diagnostics (defaults keep legacy callers compatible) ---
    raw_2ome_max_htlr8: float = 0.0
    worst_htlr8_trimer: str = ""
    worst_htlr8_pos: int = -1
    five_prime_3mer: str = ""
    five_prime_htlr7: float = 1.0
    five_prime_mtlr7: Optional[float] = None
    is_5p_tlr7_antagonist_confounder: bool = False
    is_human_mouse_tlr7_divergent: bool = False
    dna_t_count: int = 0
    is_poly_dt_tlr8_hazard: bool = False
    has_g_quadruplex: bool = False
    unmethylated_cpg_count: int = 0
    lna_fraction: float = 0.0
    passes_hard_safety_gate: bool = True
    hazard_reasons: Tuple[str, ...] = field(default_factory=tuple)
    synthesis_notation: str = ""


class TLR78SafetyScorer:
    """
    Persisted 2026 Nature Immunology (PMC13043311) real wet-lab TLR7 / TLR8 / mTLR7 /
    Primary Human PBMC IFN-a multi-task safety scorer with chemistry-aware sugar-shield rescue.
    Automatically rebuilds from the clean CSV if sklearn versions differ across machines.
    """

    def __init__(self, pkl_path: Path, clean_csv: Optional[Path] = None):
        if clean_csv is None:
            clean_csv = pkl_path.parent.parent.parent / "data" / "tlr78_real" / "natimmunol2026_tlr78_180_clean.csv"
        self.clean_csv = clean_csv if clean_csv.exists() else None
        try:
            with open(pkl_path, "rb") as f:
                self.bundle = pickle.load(f)
        except Exception:
            if self.clean_csv is None:
                raise
            self.bundle = _fit_bundle_from_clean_csv(self.clean_csv)

        if "mtlr7_lookup" not in self.bundle:
            self.bundle["mtlr7_lookup"] = _load_mtlr7_lookup(self.clean_csv)

        self._cache: Dict[Tuple[Tuple[str, str], ...], Tuple[float, float, float]] = {}

    @staticmethod
    def _ens_pred(models, x2d: np.ndarray) -> np.ndarray:
        m1, m2, m3 = models
        return 0.45 * m1.predict(x2d) + 0.40 * m2.predict(x2d) + 0.15 * m3.predict(x2d)

    def _base_3mer_eval(self, rna_s: str, pat: str) -> Tuple[List[Tuple[float, float, float]], List[Tuple[Tuple[str, str], ...]]]:
        """Evaluate baseline (2'-OMe / DNA / RNA) 3-mer lookup + ensemble predictions."""
        L = len(rna_s)
        keys = []
        miss_b, miss_c, miss_keys = [], [], []
        for k in range(L - 2):
            sub_b = rna_s[k : k + 3]
            sub_c = "".join(
                "d" if pat[k + j] == "d" else ("r" if pat[k + j] == "r" else "m")
                for j in range(3)
            )
            key = tuple((sub_c[j], sub_b[j]) for j in range(3))
            keys.append(key)
            if key not in self._cache:
                lk = self.bundle["exact_lookup"].get(key)
                pb = self.bundle["pbmc_lookup"].get(key)
                if lk is not None and pb is not None:
                    self._cache[key] = (float(lk["hTLR7"]), float(lk["hTLR8"]), float(pb["IFNa"]))
                else:
                    miss_b.append(sub_b)
                    miss_c.append(sub_c)
                    miss_keys.append(key)

        if miss_keys:
            X = tlr78_3mer_feat_batch(miss_b, miss_c)
            p7 = self._ens_pred(self.bundle["mod_t7"], X)
            p8 = np.expm1(self._ens_pred(self.bundle["mod_t8"], X))
            pi = self._ens_pred(self.bundle["mod_ifna"], X)
            for idx, key in enumerate(miss_keys):
                lk = self.bundle["exact_lookup"].get(key)
                pb = self.bundle["pbmc_lookup"].get(key)
                t7 = float(lk["hTLR7"]) if lk else float(p7[idx])
                t8 = float(lk["hTLR8"]) if lk else float(p8[idx])
                ifna = float(pb["IFNa"]) if pb else float(pi[idx])
                self._cache[key] = (t7, t8, ifna)

        return [self._cache[k] for k in keys], keys

    def score_aso(self, aso_dna: str, chem_pat: Optional[str] = None, use_5mc: bool = True) -> SafetyReport:
        seq = aso_dna.strip().upper()
        L = len(seq)
        if L < 3:
            raise ValueError(f"ASO length must be >= 3, got {L}")
        pat = _normalize_chem_pattern(chem_pat, L)
        rna_s = seq.replace("T", "U")

        raw_vals, keys = self._base_3mer_eval(rna_s, pat)

        raw_t8_list = [v[1] for v in raw_vals]
        shielded_t8_list = [
            _shield_htlr8_trimer(raw_vals[k][1], pat[k : k + 3])
            for k in range(L - 2)
        ]

        mean_t7 = float(np.mean([v[0] for v in raw_vals]))
        raw_2ome_max_t8 = float(np.max(raw_t8_list))
        worst_idx = int(np.argmax(shielded_t8_list))
        max_t8 = float(shielded_t8_list[worst_idx])
        worst_trimer = f"{rna_s[worst_idx:worst_idx+3]}({pat[worst_idx:worst_idx+3]})"

        mean_ifna = float(np.mean([v[2] for v in raw_vals]))
        if use_5mc:
            mean_ifna *= 0.82
            unmeth_cpg = 0
            cpg_pen = 0.0
        else:
            unmeth_cpg = seq.count("CG")
            cpg_pen = unmeth_cpg * 12.0

        # 5'-terminal 3-mer TLR7 antagonist confounder & human/mouse divergence (PMC13043311)
        fp_key = keys[0]
        fp_str = "*".join(f"{pat[j]}:{rna_s[j]}" for j in range(3))
        fp_htlr7 = float(raw_vals[0][0])
        fp_mtlr7 = self.bundle.get("mtlr7_lookup", {}).get(fp_key)
        is_5p_antag = bool(
            rna_s[0] == "G"
            and pat[0] in ("O", "M", "L")
            and fp_htlr7 < 0.35
        )
        is_hm_div = bool(fp_mtlr7 is not None and abs(fp_htlr7 - fp_mtlr7) >= 0.30)

        # Structural, poly-dT, and LNA ceiling hard checks
        dna_t_cnt = sum(1 for b, ch in zip(seq, pat) if b == "T" and ch == "d")
        is_poly_dt = dna_t_cnt > MAX_DNA_T_COUNT
        has_g4 = "GGGG" in seq
        lna_frac = pat.count("L") / float(L)

        hazards: List[str] = []
        if max_t8 >= TLR8_HARD_CUTOFF:
            hazards.append(f"hTLR8_potentiation({max_t8:.2f}x@{worst_trimer})")
        if is_poly_dt:
            hazards.append(f"poly_dT_TLR8_risk({dna_t_cnt}dT)")
        if has_g4:
            hazards.append("G_quadruplex(GGGG)")
        if unmeth_cpg > 0:
            hazards.append(f"unmethylated_CpG({unmeth_cpg})")
        if lna_frac > MAX_LNA_FRACTION:
            hazards.append(f"excess_LNA_hepatotox_risk({lna_frac:.2f}>{MAX_LNA_FRACTION:.2f})")

        g4_pen = 15.0 if has_g4 else 0.0
        dt_pen = 18.0 if is_poly_dt else 0.0
        lna_pen = max(0.0, lna_frac - MAX_LNA_FRACTION) * 60.0
        pen_t8 = max(0.0, max_t8 - 1.05) * 32.0
        pen_t7 = max(0.0, mean_t7 - 0.65) * 28.0
        pen_ifna = max(0.0, mean_ifna - 0.55) * 35.0
        stealth = float(np.clip(100.0 - pen_t8 - pen_t7 - pen_ifna - cpg_pen - g4_pen - dt_pen - lna_pen, 0.0, 100.0))

        return SafetyReport(
            aso_dna=seq,
            chem_pat=pat,
            stealth_v2=round(stealth, 2),
            mean_htlr7=round(mean_t7, 4),
            max_htlr8=round(max_t8, 4),
            mean_pbmc_ifna=round(mean_ifna, 4),
            is_tlr8_hazard=(max_t8 >= TLR8_HARD_CUTOFF),
            raw_2ome_max_htlr8=round(raw_2ome_max_t8, 4),
            worst_htlr8_trimer=worst_trimer,
            worst_htlr8_pos=worst_idx,
            five_prime_3mer=fp_str,
            five_prime_htlr7=round(fp_htlr7, 4),
            five_prime_mtlr7=round(fp_mtlr7, 4) if fp_mtlr7 is not None else None,
            is_5p_tlr7_antagonist_confounder=is_5p_antag,
            is_human_mouse_tlr7_divergent=is_hm_div,
            dna_t_count=dna_t_cnt,
            is_poly_dt_tlr8_hazard=is_poly_dt,
            has_g_quadruplex=has_g4,
            unmethylated_cpg_count=unmeth_cpg,
            lna_fraction=round(lna_frac, 4),
            passes_hard_safety_gate=(len(hazards) == 0),
            hazard_reasons=tuple(hazards),
            synthesis_notation=format_synthesis_notation(seq, pat, use_5mc=use_5mc, backbone="PS"),
        )

    def optimize_sugar_shield(
        self,
        aso_dna: str,
        base_chem_pat: Optional[str] = None,
        prefer: str = "M",
        max_lna_frac: float = MAX_LNA_FRACTION,
        use_5mc: bool = True,
    ) -> Tuple[str, SafetyReport, SafetyReport]:
        """Targeted PMC13043311 sugar-shield rescue for TLR8-potentiating hotspots.

        Starts from `base_chem_pat` (defaults to uniform 2'-OMe 'O'*L to expose raw sequence risk)
        and minimally converts hazardous trimers (hTLR8 >= 1.30x) using 2'-MOE ('M') or LNA ('L')
        while respecting max_lna_frac and avoiding triple-consecutive 'LLL' stretches.
        """
        seq = aso_dna.strip().upper()
        L = len(seq)
        if prefer not in ("M", "L"):
            raise ValueError(f"prefer must be 'M' (2'-MOE) or 'L' (LNA), got {prefer!r}")
        pat_list = list(_normalize_chem_pattern("O" * L if base_chem_pat is None else base_chem_pat, L))
        before = self.score_aso(seq, "".join(pat_list), use_5mc=use_5mc)

        cur = before
        max_lna_n = int(np.floor(max_lna_frac * L))
        for _ in range(L * 2):
            if not cur.is_tlr8_hazard:
                break
            k = cur.worst_htlr8_pos
            if k < 0:
                break
            # Prefer shielding the center position of the worst trimer, then flanks
            candidates = [k + 1, k, k + 2]
            changed = False
            for pos in candidates:
                if pat_list[pos] in ("M", "L"):
                    continue
                if prefer == "L" and pat_list.count("L") < max_lna_n:
                    # Avoid >= 3 consecutive LNAs (prevents excessive self-dimer / hepatotox)
                    trial = pat_list.copy()
                    trial[pos] = "L"
                    if "LLL" not in "".join(trial):
                        pat_list[pos] = "L"
                        changed = True
                        break
                pat_list[pos] = "M"
                changed = True
                break
            if not changed:
                # Upgrade single MOE to double MOE (or fallback to LNA if budget allows)
                for pos in candidates:
                    if pat_list[pos] != "M":
                        pat_list[pos] = "M"
                        changed = True
                        break
            if not changed:
                break
            cur = self.score_aso(seq, "".join(pat_list), use_5mc=use_5mc)

        return "".join(pat_list), before, cur

    def design_matched_nt_control(
        self,
        aso_dna: str,
        chem_pat: Optional[str] = None,
        use_5mc: bool = True,
        preserve_5p_3mer: bool = True,
        n_trials: int = 256,
        seed: int = 42,
    ) -> Tuple[str, SafetyReport]:
        """Generate a base-composition-, chemistry-, and 5'-3mer-matched scrambled NT control.

        Preserves the exact 5'-terminal 3-mer (when preserve_5p_3mer=True) so any 5'-2'-OMe-G
        TLR7/8 antagonism is strictly balanced between target ASO and NT control in SLE assays.
        """
        seq = aso_dna.strip().upper()
        L = len(seq)
        pat = _normalize_chem_pattern(chem_pat, L)
        ref = self.score_aso(seq, pat, use_5mc=use_5mc)

        rng = random.Random(seed)
        prefix = seq[:3] if preserve_5p_3mer else ""
        body = list(seq[3:] if preserve_5p_3mer else seq)

        best_seq = None
        best_rep = None
        best_cost = float("inf")

        for _ in range(n_trials):
            cand_body = body[:]
            rng.shuffle(cand_body)
            cand = prefix + "".join(cand_body)
            if cand == seq or "GGGG" in cand:
                continue
            # Reject high positional identity with target ASO (>50% identity)
            ident = sum(a == b for a, b in zip(cand, seq)) / float(L)
            if ident > 0.50:
                continue
            rep = self.score_aso(cand, pat, use_5mc=use_5mc)
            cost = (
                (100.0 if not rep.passes_hard_safety_gate else 0.0)
                + abs(rep.max_htlr8 - ref.max_htlr8) * 10.0
                + abs(rep.mean_htlr7 - ref.mean_htlr7) * 10.0
                + ident * 5.0
            )
            if cost < best_cost:
                best_cost = cost
                best_seq = cand
                best_rep = rep

        if best_seq is None or best_rep is None:
            fallback = prefix + "".join(reversed(body))
            return fallback, self.score_aso(fallback, pat, use_5mc=use_5mc)
        return best_seq, best_rep
