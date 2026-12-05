#!/usr/bin/env python3
"""
Milestone 2: Train TLR7 / TLR8 / primary human PBMC immune safety prediction model
(Immuno-Stealth v2.0) on real wet-lab data from Nature Immunology 2026
(PMC13043311, Alharbi & Gantier).
================================================================================
Data sources (100% real public wet-lab raw data downloaded via the Europe PMC API):
  1. 41590_2026_2429_MOESM4_ESM.xlsx:
     - Screens 2'OME   : Full set of 64 2'-OMe 3-mers (Human TLR7, Mouse TLR7, Human TLR8, THP-1)
     - Screens DNA     : Full set of 64 DNA 3-mers (Human TLR7, Human TLR8)
     - Screens Hybrids : 34 mG*dN*dN hybrid 3-mers (Human/Mouse TLR7, Human TLR8)
     - Screens RNA     : 18 mG*rN*rN RNA 3-mers (Human TLR7, Human TLR8)
  2. 41590_2026_2429_MOESM5_ESM.xlsx:
     - PBMCs           : Measured regulation of IFN-α / TNF-α / IFN-γ / IL-12 / TLR9 by 37 2'-OMe 3-mers in primary human PBMCs

Biological mechanism (Nature Immunology 2026):
  Endosomal nucleases degrade full-length 18-20 nt ASOs into 3-mer fragments that bind TLR7/TLR8 pockets:
  - Low TLR7/TLR8 activity (<0.4) -> actively antagonizes TLR7/8 and suppresses key SLE/RA pathogenic cytokines IFN-α and TNF-α (autoimmune-protective)
  - High TLR8 activity (>1.3~4.5x) -> strongly activates the TLR8 inflammatory pathway (e.g., mG*dC*dC = 4.52x, high autoimmune risk!)
"""
import os
import pickle
import re
import warnings
import numpy as np
import pandas as pd
import openpyxl
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = "/content/immuno_apa_design/runs/tlr78_real"
OUT_DIR = DATA_DIR
os.makedirs(OUT_DIR, exist_ok=True)


def parse_oligo_3mer(raw: str):
    """Parse strings like 'mG*dC*dC', 'mA*mA*mU', 'dA*dG*dT', 'mG*rA*rC' into [(chem, base), ...]."""
    s = str(raw).strip()
    parts = [p.strip() for p in re.split(r"[\*\-\s]+", s) if p.strip()]
    if len(parts) != 3:
        return None
    out = []
    for p in parts:
        m = re.match(r"^([mdr])([ACGTUacgtu])$", p)
        if not m:
            return None
        ch = m.group(1)
        bs = m.group(2).upper().replace("T", "U")
        out.append((ch, bs))
    return out


def featurize_3mer(parsed):
    """Construct a 52-dim exact chemistry-base feature vector for any 3-mer [(chem, base) x 3]."""
    BASES = ["A", "C", "G", "U"]
    CHEMS = ["m", "d", "r"]
    f = []
    # 1. Per-position base one-hot (12) + per-position chemistry one-hot (9) + compressed (chem x base) interactions
    for pos in range(3):
        ch, bs = parsed[pos]
        f.extend([1.0 if bs == b else 0.0 for b in BASES])
        f.extend([1.0 if ch == c else 0.0 for c in CHEMS])
    # 2. Dinucleotide features at positions 0-1 and 1-2 (key: 5' mG binding pocket + pos 2/3 C/U/A recognition)
    b_str = "".join(b for _, b in parsed)
    c_str = "".join(c for c, _ in parsed)
    # Composition statistics
    for b in BASES:
        f.append(b_str.count(b) / 3.0)
    for c in CHEMS:
        f.append(c_str.count(c) / 3.0)
    # Key mechanistic interaction terms (Nature Immunology 2026 & NAR 2020)
    f.append(1.0 if (parsed[0] == ("m", "G")) else 0.0)             # 5' 2'-OMe-G (canonical TLR7 antagonist anchor)
    f.append(1.0 if (parsed[0][1] == "G" and parsed[1][1] == "C") else 0.0)
    f.append(1.0 if (parsed[0] == ("m", "G") and parsed[1][0] == "d" and parsed[1][1] == "C") else 0.0)  # mG*dC*dN potent TLR8 activator
    f.append(1.0 if ("GU" in b_str or "UG" in b_str) else 0.0)
    f.append(1.0 if ("GC" in b_str or "CG" in b_str) else 0.0)
    f.append(1.0 if ("UU" in b_str) else 0.0)
    f.append(1.0 if (parsed[1][1] == "C" and parsed[2][1] == "C") else 0.0)
    f.append(1.0 if (parsed[1][1] == "U" and parsed[2][1] == "C") else 0.0)
    f.append(1.0 if (parsed[1][1] == "A" and parsed[2][1] == "A") else 0.0)
    f.append(1.0 if (parsed[1][0] == "d" and parsed[2][0] == "d") else 0.0)
    f.append(1.0 if (c_str == "mmm") else 0.0)
    f.append(1.0 if (c_str == "ddd") else 0.0)
    f.append(1.0 if (c_str == "mdd") else 0.0)
    f.append(1.0 if (c_str == "mrr") else 0.0)
    # Position x base x 2'-OMe interactions (12)
    for pos in range(3):
        ch, bs = parsed[pos]
        is_m = 1.0 if ch == "m" else 0.0
        f.extend([is_m if bs == b else 0.0 for b in BASES])
    return np.array(f, dtype=np.float32)


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


print("=== [1] Parsing real wet-lab data from Nature Immunology 2026 (MOESM4 & MOESM5) ===", flush=True)
wb4 = openpyxl.load_workbook(os.path.join(DATA_DIR, "MOESM4_ESM.xlsx"), data_only=True)
records = []

# Sheet 1: Screens 2'OME (64 3-mers)
ws = wb4["Screens 2'OME"]
for row in ws.iter_rows(min_row=3, values_only=True):
    if not row or not row[0]: continue
    p = parse_oligo_3mer(row[0])
    if p is None: continue
    records.append({
        "oligo": str(row[0]).strip(), "parsed": p, "chem_class": "2'-OMe",
        "hTLR7": to_float(row[1]), "hTLR7_low": to_float(row[2]),
        "mTLR7": to_float(row[3]), "hTLR8": to_float(row[5]),
        "hTLR8_low": to_float(row[6]),
    })

# Sheet 2: Screens Hybrids (34 3-mers)
ws = wb4["Screens Hybrids"]
for row in ws.iter_rows(min_row=2, values_only=True):
    if not row or not row[0]: continue
    p = parse_oligo_3mer(row[0])
    if p is None: continue
    records.append({
        "oligo": str(row[0]).strip(), "parsed": p, "chem_class": "Hybrid(mG-dN-dN)",
        "hTLR7": to_float(row[1]), "hTLR7_low": to_float(row[2]),
        "mTLR7": to_float(row[3]), "hTLR8": to_float(row[5]),
        "hTLR8_low": to_float(row[6]),
    })

# Sheet 3: Screens RNA (18 3-mers)
ws = wb4["Screens RNA"]
for row in ws.iter_rows(min_row=2, values_only=True):
    if not row or not row[0]: continue
    p = parse_oligo_3mer(row[0])
    if p is None: continue
    records.append({
        "oligo": str(row[0]).strip(), "parsed": p, "chem_class": "RNA(mG-rN-rN)",
        "hTLR7": to_float(row[1]), "hTLR7_low": np.nan,
        "mTLR7": np.nan, "hTLR8": to_float(row[2]),
        "hTLR8_low": np.nan,
    })

# Sheet 4: Screens DNA (64 3-mers)
ws = wb4["Screens DNA"]
for row in ws.iter_rows(min_row=2, values_only=True):
    if not row or not row[0]: continue
    p = parse_oligo_3mer(row[0])
    if p is None: continue
    records.append({
        "oligo": str(row[0]).strip(), "parsed": p, "chem_class": "DNA",
        "hTLR7": to_float(row[1]), "hTLR7_low": np.nan,
        "mTLR7": np.nan, "hTLR8": to_float(row[2]),
        "hTLR8_low": np.nan,
    })

df = pd.DataFrame(records)
# Merge duplicate entries by averaging
df_clean = df.groupby(["oligo", "chem_class"], as_index=False).agg({
    "hTLR7": "mean", "mTLR7": "mean", "hTLR8": "mean"
})
df_clean["parsed"] = df_clean["oligo"].map(parse_oligo_3mer)
df_clean = df_clean.dropna(subset=["hTLR7", "hTLR8"]).reset_index(drop=True)
print(f"MOESM4 parsed: {len(df_clean)} unique chemically modified 3-mers (with measured hTLR7 & hTLR8)", flush=True)
print(df_clean["chem_class"].value_counts().to_string(), flush=True)

# Parse MOESM5 (primary human PBMCs IFN-a / TNF-a / IFN-g / IL-12)
wb5 = openpyxl.load_workbook(os.path.join(DATA_DIR, "MOESM5_ESM.xlsx"), data_only=True)
ws5 = wb5["PBMCs"]
pbmc_rows = []
for row in ws5.iter_rows(min_row=4, values_only=True):
    if not row or not row[0]: continue
    p = parse_oligo_3mer(row[0])
    if p is None: continue
    pbmc_rows.append({
        "oligo": str(row[0]).strip(), "parsed": p,
        "IFNa_ss40": to_float(row[1]), "IFNa_92s": to_float(row[2]),
        "TNF_ss40": to_float(row[3]),  "TNF_92s": to_float(row[4]),
        "IFNg_ss40": to_float(row[5]), "IL12_ss40": to_float(row[7]),
        "TLR9_IFNa": to_float(row[9]),
    })
df_pbmc = pd.DataFrame(pbmc_rows).dropna(subset=["IFNa_92s", "TNF_92s"]).reset_index(drop=True)
df_pbmc["IFNa_mean"] = 0.5 * (df_pbmc["IFNa_ss40"] + df_pbmc["IFNa_92s"])
df_pbmc["TNF_mean"] = 0.5 * (df_pbmc["TNF_ss40"] + df_pbmc["TNF_92s"])
print(f"MOESM5 primary human PBMCs parsed: {len(df_pbmc)} 2'-OMe 3-mers with measured cytokine profiles", flush=True)

# =============================================================================
# 2. Train multi-task TLR7 / TLR8 / PBMC safety models with strict 5-fold CV
# =============================================================================
print("\n=== [2] Training measured TLR7 / TLR8 / PBMC prediction models with strict 5-fold CV ===", flush=True)
X_all = np.stack([featurize_3mer(p) for p in df_clean["parsed"]])
y_t7 = df_clean["hTLR7"].values.astype(np.float32)
y_t8 = np.log1p(np.maximum(df_clean["hTLR8"].values.astype(np.float32), 0.0))  # log1p smooths extreme 4.5x hyper-activation values

def cv_train_ensemble(X, y, n_splits=5, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float32)
    models = []
    for tr, va in kf.split(X):
        m1 = ExtraTreesRegressor(n_estimators=300, max_features=0.7, min_samples_leaf=2, random_state=seed, n_jobs=-1)
        m2 = GradientBoostingRegressor(n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=seed)
        m3 = Ridge(alpha=3.0)
        m1.fit(X[tr], y[tr]); m2.fit(X[tr], y[tr]); m3.fit(X[tr], y[tr])
        oof[va] = 0.45 * m1.predict(X[va]) + 0.40 * m2.predict(X[va]) + 0.15 * m3.predict(X[va])
        models.append((m1, m2, m3))
    # Retrain final deployment models on full dataset
    f1 = ExtraTreesRegressor(n_estimators=400, max_features=0.7, min_samples_leaf=2, random_state=seed, n_jobs=-1).fit(X, y)
    f2 = GradientBoostingRegressor(n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=seed).fit(X, y)
    f3 = Ridge(alpha=3.0).fit(X, y)
    r = float(np.corrcoef(oof, y)[0, 1])
    rho = float(spearmanr(oof, y).statistic)
    return oof, (f1, f2, f3), r, rho

oof_t7, mod_t7, r_t7, rho_t7 = cv_train_ensemble(X_all, y_t7)
oof_t8_log, mod_t8, r_t8_log, rho_t8 = cv_train_ensemble(X_all, y_t8)
oof_t8 = np.expm1(oof_t8_log)
raw_t8 = df_clean["hTLR8"].values
r_t8 = float(np.corrcoef(oof_t8, raw_t8)[0, 1])

# Classification metrics: identify potent TLR7 antagonists (<0.5) and dangerous TLR8 activators (>1.3x)
auc_t7_antag = roc_auc_score((y_t7 < 0.5).astype(int), -oof_t7)
auc_t8_hyper = roc_auc_score((raw_t8 > 1.3).astype(int), oof_t8)

# Primary human PBMC models (37 samples, 5-fold CV)
X_pb = np.stack([featurize_3mer(p) for p in df_pbmc["parsed"]])
y_ifna = df_pbmc["IFNa_mean"].values.astype(np.float32)
y_tnf = df_pbmc["TNF_mean"].values.astype(np.float32)
oof_ifna, mod_ifna, r_ifna, rho_ifna = cv_train_ensemble(X_pb, y_ifna)
oof_tnf, mod_tnf, r_tnf, rho_tnf = cv_train_ensemble(X_pb, y_tnf)

print(f"  [5-Fold CV] Human TLR7 prediction : Pearson r = {r_t7:.4f} | Spearman ρ = {rho_t7:.4f} | Antagonist AUROC = {auc_t7_antag:.4f}", flush=True)
print(f"  [5-Fold CV] Human TLR8 prediction : Pearson r = {r_t8:.4f} | Spearman ρ = {rho_t8:.4f} | Hyper-activation (>1.3x) AUROC = {auc_t8_hyper:.4f}", flush=True)
print(f"  [5-Fold CV] Primary human PBMC IFN-α: Pearson r = {r_ifna:.4f} | Spearman ρ = {rho_ifna:.4f}", flush=True)
print(f"  [5-Fold CV] Primary human PBMC TNF-α: Pearson r = {r_tnf:.4f} | Spearman ρ = {rho_tnf:.4f}", flush=True)

# Build hybrid deployment bundle combining exact lookup tables and ML generalization
exact_lookup = {}
for _, row in df_clean.iterrows():
    key = tuple(row["parsed"])
    exact_lookup[key] = {"hTLR7": float(row["hTLR7"]), "hTLR8": float(row["hTLR8"])}
pbmc_lookup = {}
for _, row in df_pbmc.iterrows():
    key = tuple(row["parsed"])
    pbmc_lookup[key] = {"IFNa": float(row["IFNa_mean"]), "TNF": float(row["TNF_mean"])}

bundle = {
    "mod_t7": mod_t7, "mod_t8": mod_t8, "mod_ifna": mod_ifna, "mod_tnf": mod_tnf,
    "exact_lookup": exact_lookup, "pbmc_lookup": pbmc_lookup,
    "metrics": {
        "r_t7": r_t7, "rho_t7": rho_t7, "auc_t7_antag": float(auc_t7_antag),
        "r_t8": r_t8, "rho_t8": rho_t8, "auc_t8_hyper": float(auc_t8_hyper),
        "r_ifna": r_ifna, "rho_ifna": rho_ifna, "r_tnf": r_tnf, "rho_tnf": rho_tnf,
        "n_moesm4": int(len(df_clean)), "n_pbmc": int(len(df_pbmc)),
    },
}
pkl_path = os.path.join(OUT_DIR, "tlr78_real_model.pkl")
with open(pkl_path, "wb") as f:
    pickle.dump(bundle, f)
print(f"\n>>> Real TLR7/8/PBMC safety model saved: {pkl_path}", flush=True)

# Export cleaned wet-lab CSVs for reference
df_clean.drop(columns=["parsed"]).to_csv(os.path.join(OUT_DIR, "natimmunol2026_tlr78_180_clean.csv"), index=False)
df_pbmc.drop(columns=["parsed"]).to_csv(os.path.join(OUT_DIR, "natimmunol2026_pbmc_37_clean.csv"), index=False)

# =============================================================================
# 3. Plot Milestone 2 three-panel wet-lab validation figure
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=180)
cls_colors = {
    "2'-OMe": "#1f77b4",
    "DNA": "#7f7f7f",
    "Hybrid(mG-dN-dN)": "#d62728",
    "RNA(mG-rN-rN)": "#2ca02c",
}

# Panel A: Human TLR7 5-Fold CV
ax = axes[0]
for cls, col in cls_colors.items():
    m = df_clean["chem_class"] == cls
    ax.scatter(y_t7[m], oof_t7[m], c=col, s=36, alpha=0.82, edgecolors="white", lw=0.4, label=cls)
ax.plot([0, 1.5], [0, 1.5], "k--", lw=1.0, alpha=0.6)
ax.axvline(0.5, color="#1f77b4", ls=":", lw=1.0)
ax.set_xlabel("Measured Human TLR7 Activity (HEK 2uM)")
ax.set_ylabel("5-Fold CV Predicted Human TLR7")
ax.set_title(f"A. Real Human TLR7 (n={len(df_clean)}, r={r_t7:.3f}, AUC={auc_t7_antag:.3f})", fontweight="bold")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.25)

# Panel B: Human TLR8 5-Fold CV (highlighting dangerous hyper-activators >1.3x!)
ax = axes[1]
for cls, col in cls_colors.items():
    m = df_clean["chem_class"] == cls
    ax.scatter(raw_t8[m], oof_t8[m], c=col, s=36, alpha=0.82, edgecolors="white", lw=0.4, label=cls)
ax.plot([0, 4.8], [0, 4.8], "k--", lw=1.0, alpha=0.6)
ax.axvline(1.3, color="#d62728", ls=":", lw=1.1)
ax.text(1.45, 0.35, "TLR8 Hyper-Activation\nDanger Zone (>1.3x)", color="#d62728", fontsize=8.5, fontweight="bold")
ax.set_xlabel("Measured Human TLR8 Activity (HEK 5uM)")
ax.set_ylabel("5-Fold CV Predicted Human TLR8")
ax.set_title(f"B. Real Human TLR8 (r={r_t8:.3f}, Danger AUC={auc_t8_hyper:.3f})", fontweight="bold")
ax.grid(alpha=0.25)

# Panel C: Primary Human PBMC IFN-alpha & TNF-alpha (Nature Immunology 2026)
ax = axes[2]
ax.scatter(y_ifna, oof_ifna, c="#1f77b4", s=45, alpha=0.85, edgecolors="white", lw=0.5, label=f"PBMC IFN-α (r={r_ifna:.3f})")
ax.scatter(y_tnf, oof_tnf, c="#ff7f0e", s=45, marker="^", alpha=0.85, edgecolors="white", lw=0.5, label=f"PBMC TNF-α (r={r_tnf:.3f})")
ax.plot([0, 1.5], [0, 1.5], "k--", lw=1.0, alpha=0.6)
ax.set_xlabel("Measured Primary Human PBMC Cytokine Ratio")
ax.set_ylabel("5-Fold CV Predicted Cytokine Ratio")
ax.set_title(f"C. Primary Human PBMCs (n={len(df_pbmc)} 2'-OMe 3-mers)", fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25)

plt.suptitle("Milestone 2: Real Wet-Lab TLR7 / TLR8 / Primary Human PBMC Safety Model (Nature Immunology 2026)",
             fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "milestone2_tlr78_real_report.png")
plt.savefig(fig_path, bbox_inches="tight")
print(f">>> Milestone 2 report figure saved: {fig_path}", flush=True)
