#!/usr/bin/env python3
"""
M4 (2026 Nature Immunology TLR7/8 真实湿实验模型) 严格零泄露审计
====================================================================
对比三种交叉验证切分，彻底暴露并量化 3-mer 基序跨化学修饰泄露:
  1) Random 5-Fold CV (原报告口径)
  2) Strict GroupKFold (按 3-mer 碱基序列分组: 训练集与测试集 0% 重叠 3-mer!)
  3) Leave-One-Chemistry-Out (留一化学修饰零样本: 3 种化学训练 -> 第 4 种未见化学测试)
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, GroupKFold

from immunoaso.accel import tlr78_3mer_feat_batch

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "tlr78_real" / "natimmunol2026_tlr78_180_clean.csv"
df = pd.read_csv(CSV_PATH)


def oligo_to_base3(oligo: str) -> str:
    # 例如 dA*dG*dT / mA*mG*mU / +A*+G*+T -> AGT (U->T 统一为 DNA 3-mer 分组键)
    bases = re.findall(r"[ACGTU]", str(oligo).upper())
    return "".join(bases[:3]).replace("U", "T")


df["base3"] = df["oligo"].map(oligo_to_base3)
CHEM_MAP = {"DNA": "DNA", "2OMe": "2OMe", "2MOE": "2MOE", "LNA": "LNA"}

# 使用与线上完全一致的 54 维 C++17 特征
X = tlr78_3mer_feat_batch(df["base3"].tolist(), [CHEM_MAP.get(c, "2OMe") for c in df["chem_class"]])
y7 = df["hTLR7"].values.astype(np.float32)
y8 = df["hTLR8"].values.astype(np.float32)
groups = df["base3"].values
chems = df["chem_class"].values


def eval_splits(splitter, name: str):
    p7 = np.zeros_like(y7)
    p8 = np.zeros_like(y8)
    for tr, te in splitter:
        m7 = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42, n_jobs=-1)
        m8 = ExtraTreesRegressor(n_estimators=300, max_features=0.7, random_state=42, n_jobs=-1)
        m7.fit(X[tr], y7[tr]); p7[te] = m7.predict(X[te])
        m8.fit(X[tr], y8[tr]); p8[te] = m8.predict(X[te])
    r7 = float(np.corrcoef(p7, y7)[0, 1])
    rho7 = float(spearmanr(p7, y7).statistic)
    auc7_antag = float(roc_auc_score((y7 < 0.5).astype(int), -p7))
    r8 = float(np.corrcoef(p8, y8)[0, 1])
    rho8 = float(spearmanr(p8, y8).statistic)
    auc8_haz = float(roc_auc_score((y8 >= 1.3).astype(int), p8))
    print(f"  {name:<36s} | hTLR7 r={r7:.4f} ρ={rho7:.4f} Antag_AUC={auc7_antag:.4f} | "
          f"hTLR8 r={r8:.4f} ρ={rho8:.4f} Haz(>=1.3x)_AUC={auc8_haz:.4f}")
    return {"split": name, "hTLR7_r": r7, "hTLR7_rho": rho7, "hTLR7_antag_auc": auc7_antag,
            "hTLR8_r": r8, "hTLR8_rho": rho8, "hTLR8_haz_auc": auc8_haz}


print("=== [M4 2026 Nature Immunology TLR7/8 零泄露审计] ===")
print(f"  样本数={len(df)} | 独立 3-mer 基序数={df['base3'].nunique()} | 化学修饰={sorted(df['chem_class'].unique())}")
res = []
res.append(eval_splits(list(KFold(n_splits=5, shuffle=True, random_state=42).split(X)), "1. Random 5-Fold (原口径)"))
res.append(eval_splits(list(GroupKFold(n_splits=5).split(X, y8, groups)), "2. Strict GroupKFold (by 3-mer)"))

loco_splits = [(np.where(chems != c)[0], np.where(chems == c)[0]) for c in sorted(df["chem_class"].unique())]
res.append(eval_splits(loco_splits, "3. Leave-One-Chemistry-Out (全集)"))

out_csv = ROOT / "runs" / "v2_production" / "audit_m4_zero_leakage.csv"
pd.DataFrame(res).to_csv(out_csv, index=False)
print(f"  [已保存] {out_csv}")
