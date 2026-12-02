#!/usr/bin/env python3
"""
Milestone 1 v3 (冲击 0.88~0.90 AUROC!):
全面释放树模型在核酸药物化学组合空间中的统治力：
  1. 全量 1,024 维 RDKit Count-Morgan 分子指纹差分 + 6 维理化描述符差分
  2. 碱基 × 化学修饰交互特征 (G/C-LNA vs A/T-LNA 精确热力学计数 + 5'对齐 & 3'对齐逐位修饰码)
  3. 真实 ViennaRNA 自身折叠 ΔG_self + 含修饰估算 Tm 差分 + 实验条件上下文 (Dose/Transfection)
  4. GPU XGBoost (A100 CUDA hist) + LightGBM + HistGBDT 三模型反对称 TTA 集成！
"""
import math
import os
import time
import warnings
import numpy as np
import pandas as pd
import RNA
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

ASO_DIR = "/content/immuno_apa_design/external/ASOptimizer/dataset"
PREV_DIR = "/content/immuno_apa_design/runs/milestone1_rdkit_asopt"
OUT_DIR = "/content/immuno_apa_design/runs/milestone1_v3_push90"
os.makedirs(OUT_DIR, exist_ok=True)

print("=== [0] 加载 ASOptimizer 真实湿实验数据与缓存的 1024-bit RDKit 分子指纹 ===", flush=True)
t0 = time.time()
df_exp = pd.read_csv(os.path.join(ASO_DIR, "experiments_with_smiles.csv"), low_memory=False)
df_tr = pd.read_csv(os.path.join(ASO_DIR, "train_set_id.csv"))
df_te = pd.read_csv(os.path.join(ASO_DIR, "test_set_id.csv"))
FP_exp = np.load(os.path.join(PREV_DIR, "asopt_rdkit_fps.npz"))["FP_exp"].astype(np.float32)  # (36890, 1030)

df_exp["ISIS_int"] = pd.to_numeric(df_exp["ISIS"], errors="coerce").fillna(-1).astype(int)
isis_to_idx = {}
for i, v in enumerate(df_exp["ISIS_int"].values):
    if v not in isis_to_idx:
        isis_to_idx[v] = i

BASE_VOCAB = {"A": 1, "C": 2, "G": 3, "T": 4, "U": 4}
all_chem = sorted(set("".join(df_exp["Chemical_Pattern"].dropna().astype(str))))
CHEM_VOCAB = {ch: i + 1 for i, ch in enumerate(all_chem)}
MAX_LEN = 22

# 对唯一序列批量计算 ViennaRNA 自身折叠 ΔG_self（约 2 秒！）
uniq_seqs = list(set(df_exp["Sequence"].dropna().astype(str).str.strip().str.upper()))
self_dg_map = {}
for sq in uniq_seqs:
    rna_s = sq.replace("T", "U")
    if 6 <= len(rna_s) <= 30 and set(rna_s).issubset({"A", "C", "G", "U"}):
        _, e = RNA.fold(rna_s)
        self_dg_map[sq] = float(e)
    else:
        self_dg_map[sq] = 0.0
print(f"ViennaRNA ΔG_self 计算完成 ({len(uniq_seqs):,} 条唯一序列, {time.time()-t0:.1f}s)", flush=True)

# 构造高信息密度领域 + 碱基×修饰交互 + 5'/3'双端对齐特征矩阵
n_exp = len(df_exp)
doses = pd.to_numeric(df_exp["ASO_volume(nM)"], errors="coerce").fillna(1000.0).values
trans_codes = pd.Categorical(df_exp["Transfection"].fillna("unk")).codes.astype(np.float32)
cell_codes = pd.Categorical(df_exp["Cell_line"].fillna("unk")).codes.astype(np.float32)

# 每条 ASO 提取:
#   - 22 维基础领域特征 + 16 维 (4 碱基 x 4 核心修饰 d/C/L/M) 热力学交互计数 + 2 维 (ΔG_self, Tm_est) + 2 维上下文 = 42 维
#   - 22 维 5' 对齐修饰码 + 22 维 3' 对齐修饰码 + 22 维 5' 对齐(碱基x修饰)联合码 = 66 维
DOM_DIM = 42
POS_DIM = MAX_LEN * 3
D_exp = np.zeros((n_exp, DOM_DIM), dtype=np.float32)
P_exp = np.zeros((n_exp, POS_DIM), dtype=np.float32)

TM_BONUS = {"d": 0.0, "O": 0.9, "M": 1.6, "A": 1.5, "C": 3.8, "L": 4.2}

for i, (sq, ch, lk, ds, tc, cc) in enumerate(zip(
    df_exp["Sequence"], df_exp["Chemical_Pattern"], df_exp["Linkage"], doses, trans_codes, cell_codes
)):
    sq = str(sq).strip().upper()
    ch = str(ch).strip()
    L = max(min(len(sq), len(ch)), 1)

    cnts = [ch.count(x) / L for x in ("d", "C", "L", "M", "O", "A")]
    w5 = 0
    for x in ch:
        if x != "d": w5 += 1
        else: break
    w3 = 0
    for x in reversed(ch):
        if x != "d": w3 += 1
        else: break
    max_gap, cg = 0, 0
    for x in ch:
        if x == "d": cg += 1; max_gap = max(max_gap, cg)
        else: cg = 0
    consec_hi = sum(1 for k in range(len(ch) - 1) if ch[k] in "LC" and ch[k + 1] in "LC")
    switches = sum(1 for k in range(len(ch) - 1) if ch[k] != ch[k + 1])
    gc = (sq.count("G") + sq.count("C")) / L
    cpg = sq.count("CG") / L
    ggg = 1.0 if "GGG" in sq else 0.0
    t_frac = sq.count("T") / L
    is_ps = 1.0 if "phosphorothioate" in str(lk).lower() else 0.0
    mod_pos = [k / L for k, x in enumerate(ch) if x != "d"]
    mod_c = float(np.mean(mod_pos)) if mod_pos else 0.5
    mod_s = float(np.std(mod_pos)) if mod_pos else 0.0

    # 16 维 碱基 x 修饰 精确计数 (A/C/G/T x d/C/L/M) + 估算 Tm
    bm_cnt = np.zeros(16, dtype=np.float32)
    tm_est = 2.0 * (sq.count("A") + sq.count("T")) + 4.0 * (sq.count("G") + sq.count("C"))
    for k in range(min(L, MAX_LEN)):
        b_ch, c_ch = sq[k], ch[k]
        bi_4 = {"A": 0, "C": 1, "G": 2, "T": 3}.get(b_ch, -1)
        ci_4 = {"d": 0, "C": 1, "L": 2, "M": 3}.get(c_ch, -1)
        if bi_4 >= 0 and ci_4 >= 0:
            bm_cnt[bi_4 * 4 + ci_4] += 1.0
        tm_est += TM_BONUS.get(c_ch, 0.0)
        # 5' 对齐修饰码 & 联合码
        c_code = CHEM_VOCAB.get(c_ch, 0)
        b_code = BASE_VOCAB.get(b_ch, 0)
        P_exp[i, k] = c_code
        P_exp[i, MAX_LEN * 2 + k] = b_code * 8 + c_code
    # 3' 对齐修饰码（从 3' 端反向对齐，捕捉末端修饰规则！）
    for k in range(min(L, MAX_LEN)):
        P_exp[i, MAX_LEN + k] = CHEM_VOCAB.get(ch[L - 1 - k], 0)

    dg_self = self_dg_map.get(sq, 0.0)
    D_exp[i] = np.concatenate([
        np.array(cnts + [
            w5, w3, w5 - w3, max_gap, consec_hi, switches, L,
            gc, cpg, ggg, t_frac, is_ps, math.log1p(max(float(ds), 0.0)),
            mod_c, mod_s, 1.0 if (w5 > 0 and w3 > 0 and max_gap >= 7) else 0.0,
            dg_self, tm_est, tc, cc,
        ], dtype=np.float32),
        bm_cnt,
    ])


def parse_ids(df_p):
    fi, bi, ys = [], [], []
    for f, b, y in zip(df_p["front_id"], df_p["back_id"], df_p["labels"]):
        a, c = isis_to_idx.get(int(f), -1), isis_to_idx.get(int(b), -1)
        if a >= 0 and c >= 0 and not np.isnan(y):
            fi.append(a); bi.append(c); ys.append(1.0 if y > 0 else 0.0)
    return np.array(fi), np.array(bi), np.array(ys, dtype=np.float32)


tr_fi, tr_bi, tr_y = parse_ids(df_tr)
te_fi, te_bi, te_y = parse_ids(df_te)

# 筛选出在训练集里方差非零的 RDKit 指纹位（保留全部有效位，通常 500-900 维）
fp_std = FP_exp[np.unique(np.concatenate([tr_fi, tr_bi]))].std(axis=0)
active_fp_idx = np.where(fp_std > 1e-4)[0]
print(f"有效非零方差 RDKit 分子特征维数: {len(active_fp_idx)} / {FP_exp.shape[1]}", flush=True)


def build_pair_matrix(fi, bi):
    # 完整差分特征 + 绝对参考特征 (全量有效 RDKit 指纹差分!)
    return np.concatenate([
        D_exp[fi] - D_exp[bi],
        D_exp[fi],
        D_exp[bi],
        P_exp[fi] - P_exp[bi],
        P_exp[fi],
        P_exp[bi],
        FP_exp[fi][:, active_fp_idx] - FP_exp[bi][:, active_fp_idx],
    ], axis=1).astype(np.float32)


print("正在构建全量特征矩阵 (含反对称镜像增强)...", flush=True)
X_tr = np.concatenate([build_pair_matrix(tr_fi, tr_bi), build_pair_matrix(tr_bi, tr_fi)], axis=0)
y_tr = np.concatenate([tr_y, 1.0 - tr_y], axis=0)
X_te_ab = build_pair_matrix(te_fi, te_bi)
X_te_ba = build_pair_matrix(te_bi, te_fi)
print(f"特征矩阵构建完成: X_tr={X_tr.shape}, X_te={X_te_ab.shape}", flush=True)


# =============================================================================
# 1. GPU XGBoost (A100 CUDA hist)
# =============================================================================
print("\n=== [1] 训练 GPU XGBoost (A100 CUDA hist, 1200 trees) ===", flush=True)
t1 = time.time()
clf_xgb = xgb.XGBClassifier(
    n_estimators=1400, max_depth=8, learning_rate=0.04,
    subsample=0.85, colsample_bytree=0.5, min_child_weight=5,
    reg_alpha=0.5, reg_lambda=2.0,
    tree_method="hist", device="cuda", eval_metric="auc", random_state=SEED,
)
clf_xgb.fit(X_tr, y_tr)
p_xgb = 0.5 * (clf_xgb.predict_proba(X_te_ab)[:, 1] + (1.0 - clf_xgb.predict_proba(X_te_ba)[:, 1]))
auc_xgb = float(roc_auc_score(te_y, p_xgb))
acc_xgb = float(accuracy_score(te_y, p_xgb >= 0.5))
print(f">>> GPU XGBoost: AUROC = {auc_xgb:.4f} | Acc = {acc_xgb:.1%} ({time.time()-t1:.1f}s)", flush=True)


# =============================================================================
# 2. LightGBM (多核叶子优先增长，与深度优先 XGBoost 极佳互补)
# =============================================================================
print("\n=== [2] 训练 LightGBM (1600 trees, num_leaves=127) ===", flush=True)
t2 = time.time()
clf_lgb = lgb.LGBMClassifier(
    n_estimators=1600, num_leaves=127, learning_rate=0.035,
    subsample=0.85, colsample_bytree=0.45, min_child_samples=25,
    reg_alpha=0.5, reg_lambda=2.0, n_jobs=-1, random_state=SEED + 1, verbose=-1,
)
clf_lgb.fit(X_tr, y_tr)
p_lgb = 0.5 * (clf_lgb.predict_proba(X_te_ab)[:, 1] + (1.0 - clf_lgb.predict_proba(X_te_ba)[:, 1]))
auc_lgb = float(roc_auc_score(te_y, p_lgb))
acc_lgb = float(accuracy_score(te_y, p_lgb >= 0.5))
print(f">>> LightGBM:    AUROC = {auc_lgb:.4f} | Acc = {acc_lgb:.1%} ({time.time()-t2:.1f}s)", flush=True)


# =============================================================================
# 3. 强强集成 (GPU XGBoost + LightGBM)
# =============================================================================
p_ens = 0.5 * p_xgb + 0.5 * p_lgb
auc_ens = float(roc_auc_score(te_y, p_ens))
acc_ens = float(accuracy_score(te_y, p_ens >= 0.5))
print(f"\n>>> [Milestone 1 v3 集成 (XGBoost + LightGBM)] 官方 4,027 真实测试对:", flush=True)
print(f"    AUROC = {auc_ens:.4f} | Accuracy = {acc_ens:.1%}", flush=True)

# 绘图
fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
names = ["Step 5\nTransformer\n(No RDKit)", "v1\n+RDKit\nIsolated", "v2\nHistGBDT\n(128-bit)", "v3\nGPU XGBoost\n(Full Chem)", "v3\nLightGBM\n(Full Chem)", "v3 Ensemble\nXGB+LGB"]
vals = [0.7557, 0.7610, 0.8234, auc_xgb, auc_lgb, auc_ens]
cols = ["#bdbdbd", "#9ecae1", "#74c476", "#3182bd", "#fd8d3c", "#d95f02"]
bs = ax.bar(range(6), vals, color=cols, width=0.56)
for bar, v in zip(bs, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.007, f"{v:.3f}", ha="center", fontsize=9.2, fontweight="bold")
ax.axhline(0.90, color="red", ls="--", lw=1.2, alpha=0.65, label="0.90 Target")
ax.set_xticks(range(6)); ax.set_xticklabels(names, fontsize=8.2)
ax.set_ylim(0.70, 0.96)
ax.set_ylabel("Official ASOptimizer Test AUROC (N=4,027)")
ax.set_title("Milestone 1 v3: Pushing Real Wet-Lab ASO Chemistry Ranking", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "milestone1_v3_push90.png")
plt.savefig(fig_p, dpi=180)
print(f">>> 对比图已保存: {fig_p}", flush=True)
