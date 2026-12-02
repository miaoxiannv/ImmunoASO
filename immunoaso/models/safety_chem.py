"""M4 Real 2026 Nature Immunology TLR7/8 & PBMC Immunogenicity Scorer (C++17 accelerated)."""
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from immunoaso.accel import tlr78_3mer_feat_batch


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
        "pbmc_lookup": {},
        "mod_t7": fit_ens(y7),
        "mod_t8": fit_ens(y8),
        # Proxy IFN-a from hTLR7 + hTLR8 when PBMC table is not pickled for current sklearn
        "mod_ifna": fit_ens(np.clip(0.55 * y7 + 0.25 * df["hTLR8"].astype(float).values, 0.0, 2.5)),
    }


@dataclass
class SafetyReport:
    aso_dna: str
    chem_pat: str
    stealth_v2: float
    mean_htlr7: float
    max_htlr8: float
    mean_pbmc_ifna: float
    is_tlr8_hazard: bool


class TLR78SafetyScorer:
    """
    Loads the persisted 2026 Nature Immunology (PMC13043311) real wet-lab
    TLR7 / TLR8 / Primary Human PBMC IFN-a multi-task model bundle.
    Automatically rebuilds from the clean CSV if sklearn versions differ across machines.
    """

    def __init__(self, pkl_path: Path, clean_csv: Optional[Path] = None):
        try:
            with open(pkl_path, "rb") as f:
                self.bundle = pickle.load(f)
        except Exception:
            if clean_csv is None:
                clean_csv = pkl_path.parent.parent.parent / "data" / "tlr78_real" / "natimmunol2026_tlr78_180_clean.csv"
            if not clean_csv.exists():
                raise
            self.bundle = _fit_bundle_from_clean_csv(clean_csv)
        self._cache: Dict[Tuple[Tuple[str, str], ...], Tuple[float, float, float]] = {}

    @staticmethod
    def _ens_pred(models, x2d: np.ndarray) -> np.ndarray:
        m1, m2, m3 = models
        return 0.45 * m1.predict(x2d) + 0.40 * m2.predict(x2d) + 0.15 * m3.predict(x2d)

    def score_aso(self, aso_dna: str, chem_pat: Optional[str] = None, use_5mc: bool = True) -> SafetyReport:
        seq = aso_dna.strip().upper()
        L = len(seq)
        if chem_pat is None:
            chem_pat = "M" * L
        rna_s = seq.replace("T", "U")

        keys = []
        miss_b, miss_c, miss_keys = [], [], []
        for k in range(L - 2):
            sub_b = rna_s[k : k + 3]
            sub_c = "".join("d" if chem_pat[k + j] == "d" else "m" for j in range(3))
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

        vals = [self._cache[k] for k in keys]
        mean_t7 = float(np.mean([v[0] for v in vals]))
        max_t8 = float(np.max([v[1] for v in vals]))
        mean_ifna = float(np.mean([v[2] for v in vals]))
        if use_5mc:
            mean_ifna *= 0.82
            cpg_pen = 0.0
        else:
            cpg_pen = seq.count("CG") * 12.0
        g4_pen = 15.0 if "GGGG" in seq else 0.0
        pen_t8 = max(0.0, max_t8 - 1.05) * 32.0
        pen_t7 = max(0.0, mean_t7 - 0.65) * 28.0
        pen_ifna = max(0.0, mean_ifna - 0.55) * 35.0
        stealth = float(np.clip(100.0 - pen_t8 - pen_t7 - pen_ifna - cpg_pen - g4_pen, 0.0, 100.0))

        return SafetyReport(
            aso_dna=seq,
            chem_pat=chem_pat,
            stealth_v2=round(stealth, 2),
            mean_htlr7=round(mean_t7, 4),
            max_htlr8=round(max_t8, 4),
            mean_pbmc_ifna=round(mean_ifna, 4),
            is_tlr8_hazard=(max_t8 >= 1.30),
        )
