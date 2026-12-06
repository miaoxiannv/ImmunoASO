#!/usr/bin/env python3
"""
Phase 4 Wave 3: Unified 100%-Paired 4-External-SOTA + CausalAPA-v2 (Phase 1/2/3) `v2_clean` 3'aQTL Table
========================================================================================================
Aligns EVERY model onto 100% of ALL `v2_clean` 1-Lead-SNP-per-Gene benchmarks (0 missing Borzoi loci!):
  - GEUVADIS EBV-LCL (`n=88/88` 100% paired)
  - Primary CD4+ T (`n=227/227` 100% paired)
  - Primary Naive B (`n=58/58` 100% paired)

Wave 3 Remediation Enforced (`EVAL-P0-7/8`, `P1-3`, `P1-10`, `P1-12`, `P2`):
  1. Strict `float64` softmax aggregation across ALL models + explicit `n_zero_preds` logging
     (eliminating exact-zero `float32` underflow on extreme-margin loci such as `SLC12A6`).
  2. Renamed misleading `aparent2_narrow_77_127` -> `aparent2_wide_77_127`.
  3. Fixed `training_overlap` (`EVAL-P0-7`): stratifies strictly by TRUE chromosome
     (`chr1-17` vs unseen `chr18-22` vs `chr18-19` vs blind `chr20-22`) AND ENSG-level Phase 2/3
     training membership (NEVER misclassifying `chr1-17` `absent_from_pack` genes like `UNKL`/`SEMA4D` as unseen!).
  4. Added `is_strict_tandem_3utr` vs `potential_ALE` stratification across ALL 3 cohorts and ALL models.
  5. 100% Borzoi pairing against Wave 3 official `unclip=False` + `--rc` `borzoi_524kb_qtl_scores.json`
     (plus per-track log-ratio and explicit `unclip=True` ablation), with exact two-sided McNemar tests
     reporting BOTH unadjusted `mcnemar_p` AND within-cohort Benjamini-Hochberg FDR-adjusted `mcnemar_fdr_bh`,
     and explicit documentation that `binom_p` is one-sided (H1: acc > 0.50).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.device import phase4_device
from immunoaso.models.causal_apa_v2 import ImmunoASOUnified, load_unified_checkpoint
from immunoaso.models.external_sota import (
    ExactAPARENT2,
    ExactPolyaStrength,
    seqs_to_u8,
    u8_to_onehot_ncl,
)
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

V2_QTL_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
P2_PACK = ROOT / "data" / "causal_v2" / "phase2_pack"
AP2_H5 = ROOT / "data" / "public_benchmarks" / "aparent2_official" / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
PS_H5 = ROOT / "data" / "public_benchmarks" / "external_sota" / "PolyaStrength.h5"
BORZOI_JSON = ROOT / "results" / "borzoi_524kb_qtl_scores.json"

CKPT_UNIFIED = ROOT / "checkpoints" / "causal_v2" / "immunoaso_unified_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
OUT_JSON = ROOT / "results" / "causal_v2_phase4_unified_4sota_3aqtl.json"

TRAIN_CHROMS = {f"chr{i}" for i in range(1, 18)}
VAL_CHROMS = {"chr18", "chr19"}
TEST_CHROMS = {"chr20", "chr21", "chr22"}
UNSEEN_CHROMS = VAL_CHROMS | TEST_CHROMS

DEVICE = torch.device("cpu")
MAX_K = 16


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict:
    a_only = int(np.sum(hits_a & (~hits_b)))
    b_only = int(np.sum((~hits_a) & hits_b))
    nd = a_only + b_only
    p = float(binomtest(min(a_only, b_only), nd, 0.5, alternative="two-sided").pvalue) if nd > 0 else 1.0
    return {"a_only_wins": a_only, "b_only_wins": b_only, "n_discordant": nd, "mcnemar_p": p}


def apply_bh_fdr(mcnemar_map: dict[str, dict]) -> dict[str, dict]:
    """Attach Benjamini-Hochberg FDR-adjusted `mcnemar_fdr_bh` alongside unadjusted `mcnemar_p`."""
    keys = list(mcnemar_map.keys())
    m = len(keys)
    if m == 0:
        return mcnemar_map
    pvals = np.array([float(mcnemar_map[k]["mcnemar_p"]) for k in keys], dtype=np.float64)
    order = np.argsort(pvals)
    ranked_p = pvals[order]
    bh = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked_p[i] * m / (i + 1))
        bh[i] = min(1.0, val)
        prev = bh[i]
    out = {}
    fdr_by_idx = np.empty(m, dtype=np.float64)
    fdr_by_idx[order] = bh
    for i, k in enumerate(keys):
        d = dict(mcnemar_map[k])
        d["mcnemar_fdr_bh"] = float(fdr_by_idx[i])
        out[k] = d
    return out


def eval_vec(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    if not (np.isfinite(pred).all() and np.isfinite(y).all()):
        raise ValueError("non-finite prediction or measured effect")
    n = len(y)
    ha = np.sign(pred) == np.sign(y)
    hits = int(ha.sum())
    n_zero = int(np.sum(pred == 0.0))
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue) if n > 0 else 1.0
    rho, sp_p = spearmanr(y, pred) if n >= 3 else (0.0, 1.0)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    q75 = np.quantile(np.abs(pred), 0.75) if n > 0 else 0.0
    hc = np.abs(pred) >= q75
    hcn, hch = int(hc.sum()), int(ha[hc].sum())
    hcr, _ = spearmanr(y[hc], pred[hc]) if hcn >= 3 else (0.0, 1.0)
    hcr = 0.0 if np.isnan(hcr) else float(hcr)
    return ha, {
        "n": n,
        "acc": round(hits / n, 4) if n else None,
        "hits": hits,
        "binom_p": bp,
        "rho": round(rho, 4),
        "spearman_p": sp_p,
        "n_zero_preds": n_zero,
        "topq_n": hcn,
        "topq_hits": hch,
        "topq_acc": round(hch / hcn, 4) if hcn else None,
        "topq_rho": round(hcr, 4),
    }


def eval_subset_metrics(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "hits": 0, "acc": None, "binom_p": None, "rho": None, "spearman_p": None, "n_zero_preds": 0}
    ps, ys = pred[mask], y[mask]
    ha = np.sign(ps) == np.sign(ys)
    hits = int(ha.sum())
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    rho, sp_p = spearmanr(ys, ps) if n >= 3 else (0.0, 1.0)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    return {
        "n": n,
        "hits": hits,
        "acc": round(hits / n, 4),
        "binom_p": bp,
        "rho": round(rho, 4),
        "spearman_p": sp_p,
        "n_zero_preds": int(np.sum(ps == 0.0)),
    }


@torch.no_grad()
def extract_unified_feats(unified: ImmunoASOUnified, rbp: RBPFoundationEncoder1024, u205: np.ndarray, u1024: np.ndarray, batch_size: int = 128) -> dict[str, np.ndarray]:
    N = len(u205)
    fc_o, fcb_o = np.empty(N, np.float32), np.empty(N, np.float32)
    rl_o, rw_o = np.empty((N, 126), np.float32), np.empty((N, 126), np.float32)
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        x205 = u8_to_onehot_ncl(torch.from_numpy(u205[i:j]).to(DEVICE))
        fc, fcb = unified.encode_cis_205(x205)
        fc_o[i:j] = fc.float().cpu().numpy()
        fcb_o[i:j] = fcb.float().cpu().numpy()
        x1024 = F.one_hot(torch.from_numpy(u1024[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].float().to(DEVICE)
        _, pl, pw = rbp.extract_embedding(x1024)
        rl_o[i:j] = pl.float().cpu().numpy()
        rw_o[i:j] = pw.float().cpu().numpy()
    return {"f_cis": fc_o, "f_cis_band": fcb_o, "rbp_loc": rl_o, "rbp_wid": rw_o}


def pad_loci(slices, feats, geo_f, bio_f, coords_f, wui_w_f):
    N = len(slices)
    f_cis = np.zeros((N, MAX_K), np.float32)
    f_cis_b = np.zeros((N, MAX_K), np.float32)
    geo = np.zeros((N, MAX_K, 9), np.float32)
    bio = np.zeros((N, MAX_K, 8), np.float32)
    rloc = np.zeros((N, MAX_K, 126), np.float32)
    rwid = np.zeros((N, MAX_K, 126), np.float32)
    coords = np.zeros((N, MAX_K), np.int64)
    wui_w = np.zeros((N, MAX_K), np.float32)
    vm = np.zeros((N, MAX_K), bool)
    for li in range(N):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        s1 = s0 + K
        f_cis[li, :K] = feats["f_cis"][s0:s1]
        f_cis_b[li, :K] = feats["f_cis_band"][s0:s1]
        geo[li, :K] = geo_f[s0:s1]
        bio[li, :K] = bio_f[s0:s1]
        rloc[li, :K] = feats["rbp_loc"][s0:s1]
        rwid[li, :K] = feats["rbp_wid"][s0:s1]
        coords[li, :K] = coords_f[s0:s1]
        wui_w[li, :K] = wui_w_f[s0:s1]
        vm[li, :K] = True
    return {
        "f_cis": torch.from_numpy(f_cis),
        "f_cis_band": torch.from_numpy(f_cis_b),
        "geo": torch.from_numpy(geo),
        "bio": torch.from_numpy(bio),
        "rbp_loc": torch.from_numpy(rloc),
        "rbp_wid": torch.from_numpy(rwid),
        "coords": torch.from_numpy(coords),
        "wui_w": torch.from_numpy(wui_w),
        "valid_mask": torch.from_numpy(vm),
    }


def _softmax_f64_delta(logits_r: torch.Tensor, logits_a: torch.Tensor, vm: torch.Tensor, ww: torch.Tensor, mode: str, tx_pas_idx: np.ndarray | None) -> np.ndarray:
    """Strict float64 softmax over valid PASs per locus (eliminates float32 underflow!)."""
    lr = logits_r.detach().cpu().numpy().astype(np.float64)
    la = logits_a.detach().cpu().numpy().astype(np.float64)
    vm_np = vm.detach().cpu().numpy()
    ww_np = ww.detach().cpu().numpy().astype(np.float64)
    N = lr.shape[0]
    out = np.zeros(N, dtype=np.float64)
    for li in range(N):
        k_mask = vm_np[li]
        vr = lr[li, k_mask]
        va = la[li, k_mask]
        er = np.exp(vr - vr.max())
        pr = er / er.sum()
        ea = np.exp(va - va.max())
        pa = ea / ea.sum()
        if mode == "wui":
            w = ww_np[li, k_mask]
            out[li] = float(np.dot(pa, w) - np.dot(pr, w))
        else:
            k_tx = int(tx_pas_idx[li])
            out[li] = float(pa[k_tx] - pr[k_tx])
    return out


@torch.no_grad()
def main():
    global DEVICE
    DEVICE = phase4_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    print("=== [ImmunoASO Unified: 100%-Paired 4-External-SOTA `v2_clean` 3'aQTL Alignment] ===", flush=True)
    meta2 = json.loads((P2_PACK / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    with h5py.File(P2_PACK / "phase2_endogenous_loci.h5", "r") as hf:
        positions = hf["pas_coords"][:]
        locus_splits = hf["locus_split"][:]
        registry = {}
        ensg_train_set: set[str] = set()
        ensg_any_split: dict[str, set[int]] = {}
        for gene, chrom, (offset, count), split in zip(
            meta2["locus_ensgs"], meta2["locus_chroms"], hf["locus_slices"][:], locus_splits, strict=True
        ):
            sp = int(split)
            key = (gene, chrom, tuple(int(x) for x in positions[offset : offset + count]))
            registry[key] = sp
            ensg_any_split.setdefault(gene, set()).add(sp)
            if sp == 0:
                ensg_train_set.add(gene)
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).to(DEVICE, dtype=torch.float32)
    g_t2i = {t: i for i, t in enumerate(meta2["gtex_tissues"])}
    wb_idx = g_t2i["Whole_Blood"]
    lcl_idx = g_t2i["Cells_EBV-transformed_lymphocytes"]

    ck_u = torch.load(CKPT_UNIFIED, map_location="cpu", weights_only=False)
    unified = ImmunoASOUnified(**ck_u["config"]).to(DEVICE, dtype=torch.float32).eval()
    load_unified_checkpoint(unified, CKPT_UNIFIED, map_location=DEVICE, allow_legacy_gtex_head_migration=False)
    assert unified.use_h1kb is False

    ck_rbp = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(
        n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])
    ).to(DEVICE, dtype=torch.float32).eval()
    rbp.load_state_dict(ck_rbp["model"], strict=True)

    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).to(DEVICE, dtype=torch.float32).eval()
    polya = ExactPolyaStrength(PS_H5).to(DEVICE, dtype=torch.float32).eval()
    borzoi_payload = json.loads(BORZOI_JSON.read_text(encoding="utf-8"))
    borzoi_per_loc = borzoi_payload["per_locus_scores"]

    def _get_states(m: ImmunoASOUnified):
        ab, gb = m.get_immune_activity(torch.tensor([2], device=DEVICE), gtex_rbp_z[wb_idx], use_delta=True)
        at, gt = m.get_immune_activity(torch.tensor([0], device=DEVICE), gtex_rbp_z[wb_idx], use_delta=True)
        al, gl = m.get_gtex_activity(gtex_rbp_z[lcl_idx : lcl_idx + 1], tissue_ids=None, use_delta=False)
        return {"naive_b_lead": (ab, gb), "cd4t_lead": (at, gt), "lcl_lead": (al, gl)}

    st_u = _get_states(unified)

    cohorts_out = {}
    for tag, qfn, mode, exp_n in [
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas", 88),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui", 227),
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui", 58),
    ]:
        df = pd.read_parquet(V2_QTL_DIR / qfn)
        assert len(df) == exp_n and df["ensg"].nunique() == len(df) and df["canonical_snp_hg38"].nunique() == len(df)
        N = len(df)
        y = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)
        tx_pas_arr = df["tx_pas_idx"].values.astype(np.int64) if mode == "tx_pas" else None

        # Verify 100% Borzoi pairing against Wave 3 official borzoi_524kb_qtl_scores.json!
        bkeys = df["borzoi_key"].astype(str).tolist()
        bz_mask = np.array([bk in borzoi_per_loc for bk in bkeys], dtype=bool)
        assert bz_mask.all(), f"{tag}: expected 100% Borzoi pairing ({N}/{N}), got {int(bz_mask.sum())}/{N}!"

        with h5py.File(P2_PACK / f"qtl_v2clean_{tag}_pack.h5", "r") as hf:
            r1024, a1024 = hf["ref_1024_u8"][:], hf["alt_1024_u8"][:]
            r205, a205 = hf["ref_205_u8"][:], hf["alt_205_u8"][:]
            bio_r, bio_a = hf["bio_ref"][:], hf["bio_alt"][:]
            geo_f, slices = hf["geo"][:], hf["slices"][:]

        # EVAL-P0-7 FIXED: TRUE chromosome AND ENSG-level Phase 2/3 training membership strata!
        chroms = df["chrom"].astype(str).values
        ensgs = df["ensg"].astype(str).values
        is_chr1_17 = np.array([c in TRAIN_CHROMS for c in chroms], dtype=bool)
        is_chr18_19 = np.array([c in VAL_CHROMS for c in chroms], dtype=bool)
        is_chr20_22 = np.array([c in TEST_CHROMS for c in chroms], dtype=bool)
        is_chr18_22 = is_chr18_19 | is_chr20_22
        is_ensg_p2_train = np.array([g in ensg_train_set for g in ensgs], dtype=bool)
        exact_split_ids = np.array(
            [registry.get((r.ensg, r.chrom, tuple(int(x) for x in json.loads(r.pas_coords_json))), -1) for r in df.itertuples()],
            dtype=np.int32,
        )
        overlap_strata = {
            "chrom_chr1_17_train_region": is_chr1_17,
            "chrom_chr18_22_unseen_all": is_chr18_22,
            "chrom_chr18_19_val": is_chr18_19,
            "chrom_chr20_22_blind_test": is_chr20_22,
            "ensg_in_p2_train": is_ensg_p2_train,
            "ensg_not_in_p2_train_chr1_17": (~is_ensg_p2_train) & is_chr1_17,
            "ensg_not_in_p2_train_chr18_22": (~is_ensg_p2_train) & is_chr18_22,
            "exact_locus_in_p2_train_ref": exact_split_ids == 0,
        }

        # P1-3 / P1-10: Strict tandem 3'UTR vs potential ALE stratification
        is_tandem = df["is_strict_tandem_3utr"].astype(bool).values
        tandem_strata = {
            "strict_tandem_3utr": is_tandem,
            "potential_ALE": ~is_tandem,
        }

        def _build_strata_table(preds_dict: dict[str, np.ndarray], strata_masks: dict[str, np.ndarray]) -> dict:
            out = {}
            for sname, smask in strata_masks.items():
                out[sname] = {k: eval_subset_metrics(pv, y, smask) for k, pv in preds_dict.items()}
            return out

        # 1. Single unified ImmunoASO predictions (strict float32 forward -> float64 softmax; h_1kb=None)
        fr = extract_unified_feats(unified, rbp, r205, r1024)
        fa = extract_unified_feats(unified, rbp, a205, a1024)
        coords, wui_w_f, zones = [], [], []
        seqs205_r, seqs205_a, seqs240_r, seqs240_a = [], [], [], []
        for i in range(N):
            coords.extend(json.loads(df.iloc[i]["pas_coords_json"]))
            wui_w_f.extend(json.loads(df.iloc[i]["wui_weights_json"]))
            wr, wa = json.loads(df.iloc[i]["ref_windows_json"]), json.loads(df.iloc[i]["alt_windows_json"])
            wr240, wa240 = json.loads(df.iloc[i]["ref_240_json"]), json.loads(df.iloc[i]["alt_240_json"])
            seqs205_r.extend(wr)
            seqs205_a.extend(wa)
            seqs240_r.extend(wr240)
            seqs240_a.extend(wa240)
            pos_l = [p for sr_, sa_ in zip(wr, wa) if sr_ != sa_ for p, (c1, c2) in enumerate(zip(sr_, sa_)) if c1 != c2]
            zones.append("Core_PAS_45_125" if any(45 <= p <= 125 for p in pos_l) else "Far_flank")
        coords = np.array(coords, np.int64)
        wui_w_f = np.array(wui_w_f, np.float32)
        zones = np.array(zones)

        pad_r = {k: v.to(DEVICE) for k, v in pad_loci(slices, fr, geo_f, bio_r, coords, wui_w_f).items()}
        pad_a = {k: v.to(DEVICE) for k, v in pad_loci(slices, fa, geo_f, bio_a, coords, wui_w_f).items()}
        vm, ww = pad_r["valid_mask"], pad_r["wui_w"]

        br = unified.compute_locus_base_terms(
            pad_r["f_cis"], pad_r["f_cis_band"], pad_r["geo"], pad_r["bio"], None, pad_r["rbp_loc"], pad_r["rbp_wid"], pad_r["coords"], vm
        )
        ba = unified.compute_locus_base_terms(
            pad_a["f_cis"], pad_a["f_cis_band"], pad_a["geo"], pad_a["bio"], None, pad_a["rbp_loc"], pad_a["rbp_wid"], pad_a["coords"], vm
        )
        a_st, gl_st = st_u[tag]
        o_full_r = unified.compose_state_logits(br, vm, ww, a_st.expand(N, -1), gl_st.expand(N))
        o_full_a = unified.compose_state_logits(ba, vm, ww, a_st.expand(N, -1), gl_st.expand(N))
        o_t12_r = unified.compose_state_logits(br, vm, ww, a_rbp=None)
        o_t12_a = unified.compose_state_logits(ba, vm, ww, a_rbp=None)

        d_immunoaso = _softmax_f64_delta(o_full_r["logits"], o_full_a["logits"], vm, ww, mode, tx_pas_arr)
        d_immunoaso_t12 = _softmax_f64_delta(o_t12_r["logits"], o_t12_a["logits"], vm, ww, mode, tx_pas_arr)
        d_immunoaso_cis = _softmax_f64_delta(pad_r["f_cis"], pad_a["f_cis"], vm, ww, mode, tx_pas_arr)

        # 2. External SOTAs: APARENT2 official [80:110] & wide [77:127] & PolyaStrength (cal T=2.0 & raw T=1.0)
        def _ap2_scores_both(seqs):
            u = seqs_to_u8(seqs, 205)
            o80, o77 = [], []
            for i in range(0, len(seqs), 256):
                xb = u8_to_onehot_ncl(torch.from_numpy(u[i : i + 256]).to(DEVICE)).unsqueeze(2)
                l206 = ap2.forward_logits_206(xb).float()
                pr_ = F.softmax(l206, dim=-1)
                p80 = pr_[:, 80:110].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
                p77 = pr_[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
                o80.append(torch.log(p80 / (1.0 - p80)).cpu().numpy())
                o77.append(torch.log(p77 / (1.0 - p77)).cpu().numpy())
            return np.concatenate(o80).astype(np.float64), np.concatenate(o77).astype(np.float64)

        def _ps_scores(seqs):
            u = seqs_to_u8(seqs, 240)
            outs = []
            for i in range(0, len(seqs), 256):
                xb = u8_to_onehot_ncl(torch.from_numpy(u[i : i + 256]).to(DEVICE))
                outs.append(polya(xb).float().cpu().numpy())
            return np.concatenate(outs).astype(np.float64)

        ap2_r, ap2_77_r = _ap2_scores_both(seqs205_r)
        ap2_a, ap2_77_a = _ap2_scores_both(seqs205_a)
        ps_r, ps_a = _ps_scores(seqs240_r), _ps_scores(seqs240_a)

        def _agg_flat_f64(sr: np.ndarray, sa: np.ndarray, logit_scale: float = 1.0) -> np.ndarray:
            """Strict float64 softmax aggregation (eliminates float32 SLC12A6 exact-zero underflow!)."""
            sr64 = np.asarray(sr, dtype=np.float64)
            sa64 = np.asarray(sa, dtype=np.float64)
            out = np.zeros(N, dtype=np.float64)
            for li in range(N):
                s0, K = int(slices[li, 0]), int(slices[li, 1])
                vr = sr64[s0 : s0 + K] * logit_scale
                va = sa64[s0 : s0 + K] * logit_scale
                er = np.exp(vr - vr.max())
                pr = er / er.sum()
                ea = np.exp(va - va.max())
                pa = ea / ea.sum()
                if mode == "wui":
                    w = wui_w_f[s0 : s0 + K].astype(np.float64)
                    out[li] = float(np.dot(pa, w) - np.dot(pr, w))
                else:
                    k_tx = int(tx_pas_arr[li])
                    out[li] = float(pa[k_tx] - pr[k_tx])
            return out

        # 3. 100%-paired Borzoi 524-kb scores (PRIMARY = official unclip=False + --rc!)
        dl_bz_imm = np.zeros(N, dtype=np.float64)
        dl_bz_all = np.zeros(N, dtype=np.float64)
        dl_bz_ptl = np.zeros(N, dtype=np.float64)
        dl_bz_ut = np.zeros(N, dtype=np.float64)
        dl_bz_c3 = np.zeros(N, dtype=np.float64) if mode == "tx_pas" else None
        for i, bk in enumerate(bkeys):
            br = borzoi_per_loc[bk]
            if mode == "wui":
                dl_bz_imm[i] = float(br["delta_wui_immune"])
                dl_bz_all[i] = float(br["delta_wui_all_rna"])
                dl_bz_ptl[i] = float(br["delta_wui_immune_pertrack_log"])
                dl_bz_ut[i] = float(br["delta_wui_immune_unclip_true_ablation"])
            else:
                k_tx = int(tx_pas_arr[i])
                dl_bz_imm[i] = float(br["delta_pas_immune"][k_tx])
                dl_bz_all[i] = float(br["delta_pas_all_rna"][k_tx])
                dl_bz_ptl[i] = float(br["delta_pas_immune_pertrack_log"][k_tx])
                dl_bz_ut[i] = float(br["delta_pas_immune_unclip_true_ablation"][k_tx])
                dl_bz_c3[i] = float(br["delta_pas_covr3_immune"][k_tx])

        preds_primary: dict[str, np.ndarray] = {
            "immunoaso": d_immunoaso,
            "aparent2_official_80_110": _agg_flat_f64(ap2_r, ap2_a, 1.0),
            "aparent2_wide_77_127": _agg_flat_f64(ap2_77_r, ap2_77_a, 1.0),
            "polyastrength_cal_T20": _agg_flat_f64(ps_r, ps_a, 0.5),
            "polyastrength_raw_T10": _agg_flat_f64(ps_r, ps_a, 1.0),
            "borzoi_524kb_immune_rna": dl_bz_imm,
            "borzoi_524kb_all_rna": dl_bz_all,
            "borzoi_524kb_immune_pertrack_log": dl_bz_ptl,
            "borzoi_524kb_immune_unclip_true_ablation": dl_bz_ut,
        }
        if dl_bz_c3 is not None:
            preds_primary["borzoi_524kb_covr3_immune"] = dl_bz_c3

        preds_ablations: dict[str, np.ndarray] = {
            "immunoaso_cis_only": d_immunoaso_cis,
            "immunoaso_term12": d_immunoaso_t12,
        }

        hits_all, met_all = {}, {}
        for k, pv in preds_primary.items():
            ha, ma = eval_vec(pv, y)
            hits_all[k] = ha
            met_all[k] = ma

        hits_ab, met_ab = {}, {}
        for k, pv in preds_ablations.items():
            ha, ma = eval_vec(pv, y)
            hits_ab[k] = ha
            met_ab[k] = ma

        cm, fm = zones == "Core_PAS_45_125", zones == "Far_flank"
        zone_table = {}
        for k in preds_primary:
            ha = hits_all[k]
            zone_table[k] = {
                "core_n": int(cm.sum()),
                "core_acc": round(float(ha[cm].mean()), 4) if cm.sum() else None,
                "far_n": int(fm.sum()),
                "far_acc": round(float(ha[fm].mean()), 4) if fm.sum() else None,
            }
        zone_table_ab = {}
        for k in preds_ablations:
            ha = hits_ab[k]
            zone_table_ab[k] = {
                "core_n": int(cm.sum()),
                "core_acc": round(float(ha[cm].mean()), 4) if cm.sum() else None,
                "far_n": int(fm.sum()),
                "far_acc": round(float(ha[fm].mean()), 4) if fm.sum() else None,
            }

        # Exact pairwise two-sided McNemar tests + within-cohort Benjamini-Hochberg FDR adjustment
        # strictly for primary `immunoaso` vs EVERY external SOTA!
        external_sotas = [
            "aparent2_official_80_110",
            "aparent2_wide_77_127",
            "polyastrength_cal_T20",
            "polyastrength_raw_T10",
            "borzoi_524kb_immune_rna",
            "borzoi_524kb_all_rna",
            "borzoi_524kb_immune_pertrack_log",
        ]
        mcnemar_raw = {f"immunoaso_vs_{other}": mcnemar_exact(hits_all["immunoaso"], hits_all[other]) for other in external_sotas}
        mcnemar_full = apply_bh_fdr(mcnemar_raw)

        mcnemar_ab = apply_bh_fdr({
            "immunoaso_vs_immunoaso_cis_only": mcnemar_exact(hits_all["immunoaso"], hits_ab["immunoaso_cis_only"]),
            "immunoaso_vs_immunoaso_term12": mcnemar_exact(hits_all["immunoaso"], hits_ab["immunoaso_term12"]),
            "immunoaso_cis_only_vs_borzoi_immune": mcnemar_exact(hits_ab["immunoaso_cis_only"], hits_all["borzoi_524kb_immune_rna"]),
            "immunoaso_term12_vs_borzoi_immune": mcnemar_exact(hits_ab["immunoaso_term12"], hits_all["borzoi_524kb_immune_rna"]),
        })

        training_overlap_tbl = _build_strata_table(preds_primary, overlap_strata)
        tandem_ale_tbl = _build_strata_table(preds_primary, tandem_strata)
        training_overlap_ab = _build_strata_table(preds_ablations, overlap_strata)
        tandem_ale_ab = _build_strata_table(preds_ablations, tandem_strata)

        # Keep borzoi_exact_paired_subset populated (100% == full cohort)
        bz_out = {
            "n_exact_paired": N,
            "pairing_coverage_pct": 100.0,
            "training_overlap": training_overlap_tbl,
            "tandem_vs_ale": tandem_ale_tbl,
            "metrics": met_all,
            "zones": zone_table,
            "mcnemar": mcnemar_full,
        }

        cohorts_out[tag] = {
            "n_full": N,
            "n_borzoi_paired": N,
            "mode": mode,
            "metrics_full": met_all,
            "training_overlap_full": training_overlap_tbl,
            "tandem_vs_ale_full": tandem_ale_tbl,
            "zones_full": zone_table,
            "mcnemar_full": mcnemar_full,
            "ablations": {
                "metrics_full": met_ab,
                "training_overlap_full": training_overlap_ab,
                "tandem_vs_ale_full": tandem_ale_ab,
                "zones_full": zone_table_ab,
                "mcnemar": mcnemar_ab,
            },
            "borzoi_exact_paired_subset": bz_out,
        }

        print(f"\n=== [{tag.upper()} | 100% Paired n={N}/{N}] ===", flush=True)
        for k in [
            "immunoaso",
            "aparent2_official_80_110",
            "aparent2_wide_77_127",
            "polyastrength_cal_T20",
            "polyastrength_raw_T10",
            "borzoi_524kb_immune_rna",
            "borzoi_524kb_immune_pertrack_log",
            "borzoi_524kb_all_rna",
            "borzoi_524kb_immune_unclip_true_ablation",
        ]:
            m = met_all[k]
            u18 = training_overlap_tbl["chrom_chr18_22_unseen_all"][k]
            u20 = training_overlap_tbl["chrom_chr20_22_blind_test"][k]
            td = tandem_ale_tbl["strict_tandem_3utr"][k]
            al = tandem_ale_tbl["potential_ALE"][k]
            print(
                f"  {k:<40s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p1={m['binom_p']:.1e}, z0={m['n_zero_preds']}) ρ={m['rho']:+.3f} | "
                f"chr18-22={u18['hits']:2d}/{u18['n']:2d}({(u18['acc'] or 0)*100:4.1f}%) chr20-22={u20['hits']:2d}/{u20['n']:2d}({(u20['acc'] or 0)*100:4.1f}%) | "
                f"Tandem={td['hits']:3d}/{td['n']:3d}({(td['acc'] or 0)*100:4.1f}%) ALE={al['hits']:2d}/{al['n']:2d}({(al['acc'] or 0)*100:4.1f}%)",
                flush=True,
            )
        print("  [Internal Ablations]:", flush=True)
        for k in ("immunoaso_cis_only", "immunoaso_term12"):
            m = met_ab[k]
            u20 = training_overlap_ab["chrom_chr20_22_blind_test"][k]
            td = tandem_ale_ab["strict_tandem_3utr"][k]
            al = tandem_ale_ab["potential_ALE"][k]
            print(
                f"    {k:<38s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p1={m['binom_p']:.1e}) ρ={m['rho']:+.3f} | "
                f"chr20-22={u20['hits']:2d}/{u20['n']:2d}({(u20['acc'] or 0)*100:4.1f}%) | "
                f"Tandem={td['hits']:3d}/{td['n']:3d}({(td['acc'] or 0)*100:4.1f}%) ALE={al['hits']:2d}/{al['n']:2d}({(al['acc'] or 0)*100:4.1f}%)",
                flush=True,
            )
        print(
            "  McNemar (ImmunoASO vs External SOTAs, unadj p / BH-FDR):",
            {
                k: f"p={v['mcnemar_p']:.4g}, fdr={v['mcnemar_fdr_bh']:.4g} ({v['a_only_wins']}:{v['b_only_wins']})"
                for k, v in mcnemar_full.items()
                if k in (
                    "immunoaso_vs_aparent2_official_80_110",
                    "immunoaso_vs_aparent2_wide_77_127",
                    "immunoaso_vs_polyastrength_cal_T20",
                    "immunoaso_vs_borzoi_524kb_immune_rna",
                )
            },
            flush=True,
        )

    payload = {
        "meta": {
            "task": "ImmunoASO Unified 100%-Paired 4-External-SOTA v2_clean 3'aQTL Benchmark",
            "model_class": "ImmunoASOUnified",
            "checkpoint": "checkpoints/causal_v2/immunoaso_unified_best_ema.pt",
            "n_parameters": int(unified.count_parameters()),
            "use_h1kb": False,
            "geo_uses_rbp": bool(unified.geo_uses_rbp),
            "device": str(DEVICE),
            "eval_dtype": "strict_float32_tf32_off_with_float64_softmax",
            "post_hoc_sign_flipping": False,
            "borzoi_pairing": "100% paired across all 373/373 v2_clean lead loci (88/88 LCL, 227/227 CD4+ T, 58/58 Naive B); primary Borzoi keys use official calico/borzoi unclip=False + --rc.",
            "training_overlap_protocol": "Stratified strictly by TRUE chromosome (chr1-17 vs unseen chr18-22 vs chr18-19 vs blind chr20-22) AND ENSG-level training membership (never misclassifying chr1-17 genes as unseen).",
            "tandem_vs_ale_protocol": "Stratified by is_strict_tandem_3utr (strict_tandem_3utr vs potential_ALE) across all 3 cohorts and all models.",
            "binom_p_note": "One-sided exact binomial test (H1: directional accuracy > 0.50).",
            "mcnemar_note": "Exact two-sided binomial test on discordant pairs for primary `immunoaso` vs each external SOTA; both unadjusted `mcnemar_p` and within-cohort Benjamini-Hochberg FDR-adjusted `mcnemar_fdr_bh` reported.",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "cohorts": cohorts_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== SAVED IMMUNOASO UNIFIED 4-SOTA 3'aQTL ALIGNMENT -> {OUT_JSON} in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
