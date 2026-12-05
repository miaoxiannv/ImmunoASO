#!/usr/bin/env python3
"""
Standalone training and weight-export script for the Milestone 1 v3 wet-lab ASO
chemistry potency scorer (LightGBM 108-dim).
================================================================================
- Data source: Spidercores/ASOptimizer (36,890 real wet-lab ASOs, 34,055 train / 4,027 official test pairs)
- Features: 108-dim (23-dim domain + thermodynamic features + 16-dim base x modification interaction counts + 66-dim 5'/3' bidirectional position encodings)
- Output: self-contained model bundle milestone1_v3_lgbm.pkl (model, vocabularies, official test AUROC/Acc metrics),
  ready for fast loading by pipeline/design_steric_aso_v2.py without retraining on every run.
"""
import argparse
import os
import pickle
import subprocess
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

try:
    import RNA
except ImportError:
    print("[0] Installing ViennaRNA ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "viennarna"], check=True)
    import RNA

warnings.filterwarnings("ignore")

SEED = 42
MAX_LEN = 22
BASE_VOCAB = {"A": 1, "C": 2, "G": 3, "T": 4, "U": 4}
TM_BONUS = {"d": 0.0, "O": 0.9, "M": 1.6, "A": 1.5, "C": 3.8, "L": 4.2}


def ensure_asoptimizer(aso_root: str) -> str:
    dataset_dir = os.path.join(aso_root, "dataset")
    if os.path.exists(os.path.join(dataset_dir, "experiments_with_smiles.csv")):
        return dataset_dir
    os.makedirs(os.path.dirname(aso_root), exist_ok=True)
    print(f"[1] Cloning Spidercores/ASOptimizer to {aso_root} ...", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/Spidercores/ASOptimizer.git", aso_root],
        check=True,
    )
    return dataset_dir


def chem_feat_108(
    sq: str,
    ch: str,
    chem_vocab: dict,
    self_dg_map: dict,
    is_ps: float = 1.0,
    dg_self: float = None,
) -> np.ndarray:
    sq = str(sq).strip().upper()
    ch = str(ch).strip()
    L = max(min(len(sq), len(ch)), 1)
    cnts = [ch.count(x) / L for x in ("d", "C", "L", "M", "O", "A")]
    w5 = 0
    for x in ch:
        if x != "d":
            w5 += 1
        else:
            break
    w3 = 0
    for x in reversed(ch):
        if x != "d":
            w3 += 1
        else:
            break
    max_gap, cg = 0, 0
    for x in ch:
        if x == "d":
            cg += 1
            max_gap = max(max_gap, cg)
        else:
            cg = 0
    consec_hi = sum(1 for k in range(len(ch) - 1) if ch[k] in "LC" and ch[k + 1] in "LC")
    switches = sum(1 for k in range(len(ch) - 1) if ch[k] != ch[k + 1])
    gc = (sq.count("G") + sq.count("C")) / L
    cpg = sq.count("CG") / L
    ggg = 1.0 if "GGG" in sq else 0.0
    t_frac = sq.count("T") / L
    mod_pos = [k / L for k, x in enumerate(ch) if x != "d"]
    mod_c = float(np.mean(mod_pos)) if mod_pos else 0.5
    mod_s = float(np.std(mod_pos)) if mod_pos else 0.0
    bm_cnt = np.zeros(16, dtype=np.float32)
    pos_vec = np.zeros(MAX_LEN * 3, dtype=np.float32)
    tm_est = 2.0 * (sq.count("A") + sq.count("T")) + 4.0 * (sq.count("G") + sq.count("C"))
    for k in range(min(L, MAX_LEN)):
        b_ch, c_ch = sq[k], ch[k]
        bi_4 = {"A": 0, "C": 1, "G": 2, "T": 3}.get(b_ch, -1)
        ci_4 = {"d": 0, "C": 1, "L": 2, "M": 3}.get(c_ch, -1)
        if bi_4 >= 0 and ci_4 >= 0:
            bm_cnt[bi_4 * 4 + ci_4] += 1.0
        tm_est += TM_BONUS.get(c_ch, 0.0)
        cc, bc = chem_vocab.get(c_ch, 0), BASE_VOCAB.get(b_ch, 0)
        pos_vec[k] = cc
        pos_vec[MAX_LEN * 2 + k] = bc * 8 + cc
    for k in range(min(L, MAX_LEN)):
        pos_vec[MAX_LEN + k] = chem_vocab.get(ch[L - 1 - k], 0)
    if dg_self is None:
        dg_self = self_dg_map.get(sq, float(RNA.fold(sq.replace("T", "U"))[1]))
    dom = np.array(
        cnts
        + [
            w5,
            w3,
            w5 - w3,
            max_gap,
            consec_hi,
            switches,
            L,
            gc,
            cpg,
            ggg,
            t_frac,
            is_ps,
            mod_c,
            mod_s,
            1.0 if (w5 > 0 and w3 > 0 and max_gap >= 7) else 0.0,
            dg_self,
            tm_est,
        ],
        dtype=np.float32,
    )
    return np.concatenate([dom, bm_cnt, pos_vec])


def build_pairs(df_pairs: pd.DataFrame, isis_to_idx: dict, F_exp: np.ndarray):
    fi, bi, ys = [], [], []
    for f_id, b_id, y in zip(df_pairs["front_id"], df_pairs["back_id"], df_pairs["labels"]):
        a, c = isis_to_idx.get(int(f_id), -1), isis_to_idx.get(int(b_id), -1)
        if a >= 0 and c >= 0 and not np.isnan(y):
            fi.append(a)
            bi.append(c)
            ys.append(1.0 if y > 0 else 0.0)
    fi, bi, ys = np.array(fi), np.array(bi), np.array(ys, dtype=np.float32)
    X_fwd = np.concatenate([F_exp[fi] - F_exp[bi], F_exp[fi] + F_exp[bi]], axis=1)
    X_rev = np.concatenate([F_exp[bi] - F_exp[fi], F_exp[bi] + F_exp[fi]], axis=1)
    return X_fwd, X_rev, ys


def main():
    parser = argparse.ArgumentParser(description="Train and export Milestone 1 v3 LightGBM model bundle")
    parser.add_argument("--aso-root", default="/content/immuno_apa_design/external/ASOptimizer")
    parser.add_argument("--out-pkl", default="/content/immuno_apa_design/checkpoints/milestone1_v3_lgbm.pkl")
    args, _ = parser.parse_known_args()

    t0 = time.time()
    dataset_dir = ensure_asoptimizer(args.aso_root)
    df_exp = pd.read_csv(os.path.join(dataset_dir, "experiments_with_smiles.csv"), low_memory=False)
    df_tr = pd.read_csv(os.path.join(dataset_dir, "train_set_id.csv"))
    df_te = pd.read_csv(os.path.join(dataset_dir, "test_set_id.csv"))

    df_exp["ISIS_int"] = pd.to_numeric(df_exp["ISIS"], errors="coerce").fillna(-1).astype(int)
    isis_to_idx = {}
    for i, v in enumerate(df_exp["ISIS_int"].values):
        if v not in isis_to_idx:
            isis_to_idx[v] = i

    all_chem = sorted(set("".join(df_exp["Chemical_Pattern"].dropna().astype(str))))
    chem_vocab = {ch: i + 1 for i, ch in enumerate(all_chem)}

    uniq_seqs = list(set(df_exp["Sequence"].dropna().astype(str).str.strip().str.upper()))
    self_dg_map = {}
    for sq in uniq_seqs:
        rs = sq.replace("T", "U")
        if 6 <= len(rs) <= 30 and set(rs).issubset({"A", "C", "G", "U"}):
            self_dg_map[sq] = float(RNA.fold(rs)[1])
        else:
            self_dg_map[sq] = 0.0
    print(f"[2] ViennaRNA ΔG_self complete ({len(uniq_seqs):,} unique sequences, {time.time()-t0:.1f}s)", flush=True)

    F_exp = np.stack(
        [
            chem_feat_108(
                sq,
                ch,
                chem_vocab,
                self_dg_map,
                1.0 if "phosphorothioate" in str(lk).lower() else 0.0,
            )
            for sq, ch, lk in zip(df_exp["Sequence"], df_exp["Chemical_Pattern"], df_exp["Linkage"])
        ]
    )
    print(f"[3] Feature matrix built: {F_exp.shape}", flush=True)

    X_tr, _, y_tr = build_pairs(df_tr, isis_to_idx, F_exp)
    X_te_fwd, X_te_rev, y_te = build_pairs(df_te, isis_to_idx, F_exp)

    t1 = time.time()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=700,
        learning_rate=0.04,
        num_leaves=63,
        subsample_for_bin=50000,
        subsample=0.85,
        colsample_bytree=0.75,
        min_child_samples=25,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(X_tr, y_tr)

    p_fwd = lgb_model.predict_proba(X_te_fwd)[:, 1]
    p_rev = lgb_model.predict_proba(X_te_rev)[:, 1]
    p_tta = 0.5 * (p_fwd + (1.0 - p_rev))
    auc = roc_auc_score(y_te, p_tta)
    acc = accuracy_score(y_te, (p_tta >= 0.5).astype(int))
    print(
        f"[4] LightGBM training & official evaluation complete ({time.time()-t1:.1f}s): "
        f"Train={len(y_tr):,} pairs | Official Test={len(y_te):,} pairs | AUROC={auc:.4f} | Acc={acc*100:.2f}%",
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out_pkl), exist_ok=True)
    bundle = {
        "model": lgb_model,
        "chem_vocab": chem_vocab,
        "base_vocab": BASE_VOCAB,
        "tm_bonus": TM_BONUS,
        "max_len": MAX_LEN,
        "feature_dim": int(F_exp.shape[1]),
        "metrics": {
            "official_test_auroc": float(auc),
            "official_test_acc": float(acc),
            "n_train_pairs": int(len(y_tr)),
            "n_test_pairs": int(len(y_te)),
        },
        "source": "Spidercores/ASOptimizer (36,890 real ASOs, 34,055 train / 4,027 official test pairs)",
        "version": "milestone1_v3_lgbm_105d",
    }
    with open(args.out_pkl, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    sz_mb = os.path.getsize(args.out_pkl) / (1024 * 1024)
    print(f"[5] Exported model bundle: {args.out_pkl} ({sz_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
