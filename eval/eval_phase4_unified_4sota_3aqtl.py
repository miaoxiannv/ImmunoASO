#!/usr/bin/env python3
"""
Phase 4 Requirement #2: Unified 4-External-SOTA + CausalAPA-v2 (Phase 1/2/3) `v2_clean` 3'aQTL Table
====================================================================================================
Aligns EVERY model onto the EXACT SAME `v2_clean` 1-Lead-SNP-per-Gene benchmarks:
  - GEUVADIS EBV-LCL (`n=88` full; exact Borzoi-paired subset)
  - Primary CD4+ T (`n=227` full; exact Borzoi-paired subset `n=188`)
  - Primary Naive B (`n=58` full; exact Borzoi-paired subset)

Models evaluated on identical loci, strict float32, ZERO post-hoc sign flipping (`physical_sign = +1.0`):
  1. `Phase 1 (CisEncoderV2 f_cis)`
  2. `Phase 2 (CausalAPA-v2 Endogenous Full)`
  3. `Phase 3 (CausalAPA-v2 Interventional Full)` + `Phase 3 Term1+2` + `Phase 3 ref_h1kb`
  4. `APARENT2 (Official [80:110] + bias:0)`
  5. `PolyaStrength (Calibrated T=2.0 & Raw T=1.0)`
  6. `Borzoi (524-kb, Immune RNA & All RNA tracks — strictly exact-coordinate-paired subset!)`

Computes exact two-sided McNemar `p` values (via exact binomial test on discordant pairs) for
`CausalAPA-v2 Phase 3` vs. EVERY competitor (`APARENT2`, `PolyaStrength`, `Borzoi`, `Phase 1`, `Phase 2`)
on BOTH full cohorts AND exact Borzoi-paired subsets, PLUS Core_PAS (`45..125`) vs. Far_flank (`outside 45..125`)!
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
from immunoaso.models.causal_apa_v2 import CisEncoderV2, CausalAPAv2Endogenous, CausalAPAv2Interventional
from immunoaso.models.external_sota import ExactAPARENT2, ExactPolyaStrength, seqs_to_u8, u8_to_onehot_ncl
from immunoaso.models.rbp_encoder import RBPFoundationEncoder1024

V2_QTL_DIR = ROOT / "data" / "public_benchmarks" / "bcell_3aqtl" / "v2_clean"
P2_PACK = ROOT / "data" / "causal_v2" / "phase2_pack"
AP2_H5 = ROOT / "data" / "public_benchmarks" / "aparent2_official" / "aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5"
PS_H5 = ROOT / "data" / "public_benchmarks" / "external_sota" / "PolyaStrength.h5"
BORZOI_JSON = ROOT / "results" / "borzoi_524kb_qtl_scores.json"

CKPT_FCIS = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_fcis_v2_best_ema.pt"
CKPT_RBP = ROOT / "checkpoints" / "v2_production" / "rbp126_v3_1024nt_backbone.pt"
CKPT_P2 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase2_best_ema.pt"
CKPT_P3 = ROOT / "checkpoints" / "causal_v2" / "causal_apa_v2_phase3_best_ema.pt"
OUT_JSON = ROOT / "results" / "causal_v2_phase4_unified_4sota_3aqtl.json"

DEVICE = torch.device("cpu")
MAX_K = 16


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict:
    a_only = int(np.sum(hits_a & (~hits_b)))
    b_only = int(np.sum((~hits_a) & hits_b))
    nd = a_only + b_only
    p = float(binomtest(min(a_only, b_only), nd, 0.5, alternative="two-sided").pvalue) if nd > 0 else 1.0
    return {"a_only_wins": a_only, "b_only_wins": b_only, "n_discordant": nd, "mcnemar_p": p}


def eval_vec(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    if not (np.isfinite(pred).all() and np.isfinite(y).all()):
        raise ValueError("non-finite prediction or measured effect")
    n = len(y)
    ha = np.sign(pred) == np.sign(y)
    hits = int(ha.sum())
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    rho, sp_p = spearmanr(y, pred)
    rho = 0.0 if np.isnan(rho) else float(rho)
    sp_p = 1.0 if np.isnan(sp_p) else float(sp_p)
    q75 = np.quantile(np.abs(pred), 0.75)
    hc = np.abs(pred) >= q75
    hcn, hch = int(hc.sum()), int(ha[hc].sum())
    hcr, _ = spearmanr(y[hc], pred[hc])
    hcr = 0.0 if np.isnan(hcr) else float(hcr)
    return ha, {
        "n": n, "acc": round(hits / n, 4), "hits": hits, "binom_p": bp,
        "rho": round(rho, 4), "spearman_p": sp_p,
        "topq_n": hcn, "topq_hits": hch, "topq_acc": round(hch / hcn, 4), "topq_rho": round(hcr, 4),
    }


@torch.no_grad()
def extract_p2p3_feats(fcis, rbp, u205: np.ndarray, u1024: np.ndarray, batch_size: int = 128) -> dict[str, np.ndarray]:
    N = len(u205)
    fc_o, fcb_o = np.empty(N, np.float32), np.empty(N, np.float32)
    h1_o = np.empty((N, 1280), np.float32)
    rl_o, rw_o = np.empty((N, 126), np.float32), np.empty((N, 126), np.float32)
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        x205 = u8_to_onehot_ncl(torch.from_numpy(u205[i:j]).to(DEVICE))
        oc = fcis.forward(x205, lib_ids=None)
        fc_o[i:j] = oc["f_cis"].float().cpu().numpy()
        pb = oc["cut_probs_206"].float()[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
        fcb_o[i:j] = torch.log(pb / (1.0 - pb)).cpu().numpy()
        x1024 = F.one_hot(torch.from_numpy(u1024[i:j]).long().clamp(0, 4), num_classes=5)[..., :4].float().to(DEVICE)
        ec, pl, pw = rbp.extract_embedding(x1024)
        h1_o[i:j] = ec[:, :1280].float().cpu().numpy()
        rl_o[i:j] = pl.float().cpu().numpy()
        rw_o[i:j] = pw.float().cpu().numpy()
    return {"f_cis": fc_o, "f_cis_band": fcb_o, "h_1kb": h1_o, "rbp_loc": rl_o, "rbp_wid": rw_o}


def pad_loci(slices, feats, geo_f, bio_f, coords_f, wui_w_f):
    N = len(slices)
    f_cis = np.zeros((N, MAX_K), np.float32)
    f_cis_b = np.zeros((N, MAX_K), np.float32)
    geo = np.zeros((N, MAX_K, 9), np.float32)
    bio = np.zeros((N, MAX_K, 8), np.float32)
    h1k = np.zeros((N, MAX_K, 1280), np.float32)
    rloc = np.zeros((N, MAX_K, 126), np.float32)
    rwid = np.zeros((N, MAX_K, 126), np.float32)
    coords = np.zeros((N, MAX_K), np.int32)
    wui_w = np.zeros((N, MAX_K), np.float32)
    vm = np.zeros((N, MAX_K), bool)
    for li in range(N):
        s0, K = int(slices[li, 0]), int(slices[li, 1])
        s1 = s0 + K
        f_cis[li, :K] = feats["f_cis"][s0:s1]
        f_cis_b[li, :K] = feats["f_cis_band"][s0:s1]
        geo[li, :K] = geo_f[s0:s1]
        bio[li, :K] = bio_f[s0:s1]
        h1k[li, :K] = feats["h_1kb"][s0:s1]
        rloc[li, :K] = feats["rbp_loc"][s0:s1]
        rwid[li, :K] = feats["rbp_wid"][s0:s1]
        coords[li, :K] = coords_f[s0:s1]
        wui_w[li, :K] = wui_w_f[s0:s1]
        vm[li, :K] = True
    return {
        "f_cis": torch.from_numpy(f_cis), "f_cis_band": torch.from_numpy(f_cis_b),
        "geo": torch.from_numpy(geo), "bio": torch.from_numpy(bio), "h_1kb": torch.from_numpy(h1k),
        "rbp_loc": torch.from_numpy(rloc), "rbp_wid": torch.from_numpy(rwid),
        "coords": torch.from_numpy(coords), "wui_w": torch.from_numpy(wui_w), "valid_mask": torch.from_numpy(vm),
    }


@torch.no_grad()
def main():
    global DEVICE
    DEVICE = phase4_device()
    t0 = time.time()
    print("=== [Phase 4: Unified 4-SOTA + Phase 1/2/3 `v2_clean` 3'aQTL Alignment Table] ===", flush=True)
    meta2 = json.loads((P2_PACK / "phase2_endogenous_meta.json").read_text(encoding="utf-8"))
    with h5py.File(P2_PACK / "phase2_endogenous_loci.h5", "r") as hf:
        positions = hf["pas_coords"][:]
        registry = {}
        for gene, chrom, (offset, count), split in zip(
            meta2["locus_ensgs"], meta2["locus_chroms"], hf["locus_slices"][:], hf["locus_split"][:], strict=True
        ):
            key = (gene, chrom, tuple(positions[offset:offset+count]))
            registry[key] = int(split)
        gtex_rbp_z = torch.from_numpy(hf["gtex_rbp_z"][:]).to(DEVICE, dtype=torch.float32)
    g_t2i = {t: i for i, t in enumerate(meta2["gtex_tissues"])}
    wb_idx = g_t2i["Whole_Blood"]
    lcl_idx = g_t2i["Cells_EBV-transformed_lymphocytes"]

    ck_fc = torch.load(CKPT_FCIS, map_location="cpu", weights_only=False)
    fcis = CisEncoderV2(**ck_fc["config"]).to(DEVICE, dtype=torch.float32).eval()
    fcis.load_state_dict(ck_fc["model_state_dict"], strict=True)

    ck_rbp = torch.load(CKPT_RBP, map_location="cpu", weights_only=False)
    rbp = RBPFoundationEncoder1024(n_rbps=len(ck_rbp["rbps"]), d_model=int(ck_rbp["d_model"]), seq_len=int(ck_rbp["seq_len"])).to(DEVICE, dtype=torch.float32).eval()
    rbp.load_state_dict(ck_rbp["model"], strict=True)

    ck_p2 = torch.load(CKPT_P2, map_location="cpu", weights_only=False)
    p2 = CausalAPAv2Endogenous(**ck_p2["config"]).to(DEVICE, dtype=torch.float32).eval()
    p2.load_state_dict(ck_p2["model_state_dict"], strict=True)

    ck_p3 = torch.load(CKPT_P3, map_location="cpu", weights_only=False)
    p3 = CausalAPAv2Interventional(**ck_p3["config"]).to(DEVICE, dtype=torch.float32).eval()
    p3.load_state_dict(ck_p3["model_state_dict"], strict=True)

    ap2 = ExactAPARENT2(AP2_H5, lib_idx=11).to(DEVICE, dtype=torch.float32).eval()
    polya = ExactPolyaStrength(PS_H5).to(DEVICE, dtype=torch.float32).eval()
    borzoi_per_loc = json.loads(BORZOI_JSON.read_text(encoding="utf-8"))["per_locus_scores"]

    def _get_states(m):
        ab, gb = m.get_immune_activity(torch.tensor([2], device=DEVICE), gtex_rbp_z[wb_idx], use_delta=True)
        at, gt = m.get_immune_activity(torch.tensor([0], device=DEVICE), gtex_rbp_z[wb_idx], use_delta=True)
        al, gl = m.get_gtex_activity(gtex_rbp_z[lcl_idx:lcl_idx + 1], tissue_ids=None, use_delta=False)
        return {"naive_b_lead": (ab, gb), "cd4t_lead": (at, gt), "lcl_lead": (al, gl)}

    st_p2 = _get_states(p2)
    st_p3 = _get_states(p3)

    cohorts_out = {}
    for tag, qfn, mode in [
        ("lcl_lead", "geuvadis_lcl_v2_lead_per_gene.parquet", "tx_pas"),
        ("cd4t_lead", "primary_cd4t_v2_lead_per_gene.parquet", "wui"),
        ("naive_b_lead", "primary_naive_b_v2_lead_per_gene.parquet", "wui"),
    ]:
        df = pd.read_parquet(V2_QTL_DIR / qfn)
        assert df["ensg"].nunique() == len(df) and df["canonical_snp_hg38"].nunique() == len(df)
        N = len(df)
        y = df["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(np.float64)

        with h5py.File(P2_PACK / f"qtl_v2clean_{tag}_pack.h5", "r") as hf:
            r1024, a1024 = hf["ref_1024_u8"][:], hf["alt_1024_u8"][:]
            r205, a205 = hf["ref_205_u8"][:], hf["alt_205_u8"][:]
            bio_r, bio_a = hf["bio_ref"][:], hf["bio_alt"][:]
            geo_f, slices = hf["geo"][:], hf["slices"][:]

        # Phase 3 is warm-started from Phase 2 and uses a subset of the same loci.
        split_ids = np.array([
            registry.get((r.ensg, r.chrom, tuple(json.loads(r.pas_coords_json))), -1)
            for r in df.itertuples()
        ])
        strata = {
            "seen_chr1_17_train": split_ids == 0,
            "unseen_chr18_22_or_absent": split_ids != 0,
            "val_chr18_19": split_ids == 1,
            "test_chr20_22": split_ids == 2,
            "absent_from_pack": split_ids == -1,
        }
        def stratified(hits, indices):
            out = {}
            for name, membership in strata.items():
                mask = membership[indices]
                n = int(mask.sum())
                out[name] = {
                    k: {"n": n, "hits": int(v[mask].sum()), "acc": round(float(v[mask].mean()), 4) if n else None}
                    for k, v in hits.items()
                }
            return out

        # 1. Phase 1 / Phase 2 / Phase 3 predictions
        fr = extract_p2p3_feats(fcis, rbp, r205, r1024)
        fa = extract_p2p3_feats(fcis, rbp, a205, a1024)
        coords, wui_w_f, zones = [], [], []
        seqs205_r, seqs205_a, seqs240_r, seqs240_a = [], [], [], []
        for i in range(N):
            coords.extend(json.loads(df.iloc[i]["pas_coords_json"]))
            wui_w_f.extend(json.loads(df.iloc[i]["wui_weights_json"]))
            wr, wa = json.loads(df.iloc[i]["ref_windows_json"]), json.loads(df.iloc[i]["alt_windows_json"])
            wr240, wa240 = json.loads(df.iloc[i]["ref_240_json"]), json.loads(df.iloc[i]["alt_240_json"])
            seqs205_r.extend(wr); seqs205_a.extend(wa)
            seqs240_r.extend(wr240); seqs240_a.extend(wa240)
            pos_l = [p for sr_, sa_ in zip(wr, wa) if sr_ != sa_ for p, (c1, c2) in enumerate(zip(sr_, sa_)) if c1 != c2]
            zones.append("Core_PAS_45_125" if any(45 <= p <= 125 for p in pos_l) else "Far_flank")
        coords = np.array(coords, np.int32)
        wui_w_f = np.array(wui_w_f, np.float32)
        zones = np.array(zones)

        pad_r = pad_loci(slices, fr, geo_f, bio_r, coords, wui_w_f)
        pad_a = pad_loci(slices, fa, geo_f, bio_a, coords, wui_w_f)
        pad_r = {k: v.to(DEVICE) for k, v in pad_r.items()}
        pad_a = {k: v.to(DEVICE) for k, v in pad_a.items()}
        vm, ww = pad_r["valid_mask"], pad_r["wui_w"]

        def _delta(pr_t, pa_t):
            if mode == "wui":
                return ((pa_t * ww).sum(dim=-1) - (pr_t * ww).sum(dim=-1)).cpu().numpy()
            k_arr = torch.as_tensor(df["tx_pas_idx"].values, device=DEVICE, dtype=torch.long)
            return (pa_t[torch.arange(N, device=DEVICE), k_arr] - pr_t[torch.arange(N, device=DEVICE), k_arr]).cpu().numpy()

        d_p1 = _delta(F.softmax(pad_r["f_cis"].masked_fill(~vm, -1e9), dim=-1), F.softmax(pad_a["f_cis"].masked_fill(~vm, -1e9), dim=-1))

        def _run_endog(m, pr, pa, a_st, gl_st, use_state=True, ref_h1k=False):
            br = m.compute_locus_base_terms(pr["f_cis"], pr["f_cis_band"], pr["geo"], pr["bio"], pr["h_1kb"], pr["rbp_loc"], pr["rbp_wid"], pr["coords"], vm)
            h_alt = pr["h_1kb"] if ref_h1k else pa["h_1kb"]
            ba = m.compute_locus_base_terms(pa["f_cis"], pa["f_cis_band"], pa["geo"], pa["bio"], h_alt, pa["rbp_loc"], pa["rbp_wid"], pa["coords"], vm)
            if use_state:
                or_ = m.compose_state_logits(br, vm, ww, a_st.expand(N, -1), gl_st.expand(N))
                oa_ = m.compose_state_logits(ba, vm, ww, a_st.expand(N, -1), gl_st.expand(N))
            else:
                or_ = m.compose_state_logits(br, vm, ww, a_rbp=None)
                oa_ = m.compose_state_logits(ba, vm, ww, a_rbp=None)
            return _delta(or_["probs"], oa_["probs"])

        d_p2_full = _run_endog(p2, pad_r, pad_a, *st_p2[tag], use_state=True)
        d_p3_t12 = _run_endog(p3, pad_r, pad_a, *st_p3[tag], use_state=False)
        d_p3_full = _run_endog(p3, pad_r, pad_a, *st_p3[tag], use_state=True)
        d_p3_refh = _run_endog(p3, pad_r, pad_a, *st_p3[tag], use_state=True, ref_h1k=True)

        # 2. External SOTAs: APARENT2 official [80:110] & [77:127] & PolyaStrength (cal T=2.0 & raw T=1.0)
        def _ap2_scores_both(seqs):
            u = seqs_to_u8(seqs, 205)
            o80, o77 = [], []
            for i in range(0, len(seqs), 256):
                xb = u8_to_onehot_ncl(torch.from_numpy(u[i:i + 256]).to(DEVICE)).unsqueeze(2)
                l206 = ap2.forward_logits_206(xb).float()
                pr_ = F.softmax(l206, dim=-1)
                p80 = pr_[:, 80:110].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
                p77 = pr_[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
                o80.append(torch.log(p80 / (1.0 - p80)).cpu().numpy())
                o77.append(torch.log(p77 / (1.0 - p77)).cpu().numpy())
            return np.concatenate(o80), np.concatenate(o77)

        def _ps_scores(seqs):
            u = seqs_to_u8(seqs, 240)
            outs = []
            for i in range(0, len(seqs), 256):
                xb = u8_to_onehot_ncl(torch.from_numpy(u[i:i + 256]).to(DEVICE))
                outs.append(polya(xb).float().cpu().numpy())
            return np.concatenate(outs)

        ap2_r, ap2_77_r = _ap2_scores_both(seqs205_r)
        ap2_a, ap2_77_a = _ap2_scores_both(seqs205_a)
        ps_r, ps_a = _ps_scores(seqs240_r), _ps_scores(seqs240_a)

        def _agg_flat(sr, sa, scale=1.0):
            out = np.zeros(N, dtype=np.float64)
            for li in range(N):
                s0, K = int(slices[li, 0]), int(slices[li, 1])
                vr = torch.from_numpy(sr[s0:s0 + K] * scale).float()
                va = torch.from_numpy(sa[s0:s0 + K] * scale).float()
                pr, pa = F.softmax(vr, dim=-1).cpu().numpy(), F.softmax(va, dim=-1).cpu().numpy()
                if mode == "wui":
                    w = wui_w_f[s0:s0 + K]
                    out[li] = float(np.dot(pa, w) - np.dot(pr, w))
                else:
                    k_tx = int(df.iloc[li]["tx_pas_idx"])
                    out[li] = float(pa[k_tx] - pr[k_tx])
            return out

        preds_all = {
            "phase1_fcis": d_p1,
            "phase2_full": d_p2_full,
            "phase3_term12": d_p3_t12,
            "phase3_full": d_p3_full,
            "phase3_ref_h1kb": d_p3_refh,
            "aparent2_official_80_110": _agg_flat(ap2_r, ap2_a, 1.0),
            "aparent2_narrow_77_127": _agg_flat(ap2_77_r, ap2_77_a, 1.0),
            "polyastrength_cal_T20": _agg_flat(ps_r, ps_a, 0.5),
            "polyastrength_raw_T10": _agg_flat(ps_r, ps_a, 1.0),
        }

        hits_all, met_all = {}, {}
        for k, pv in preds_all.items():
            ha, ma = eval_vec(pv, y)
            hits_all[k] = ha
            met_all[k] = ma

        # Zone breakdown (Core_PAS vs Far_flank) across ALL models
        cm, fm = zones == "Core_PAS_45_125", zones == "Far_flank"
        zone_table = {}
        for k, pv in preds_all.items():
            ha = hits_all[k]
            zone_table[k] = {
                "core_n": int(cm.sum()), "core_acc": round(float(ha[cm].mean()), 4),
                "far_n": int(fm.sum()), "far_acc": round(float(ha[fm].mean()), 4),
            }

        # Exact pairwise McNemar tests on full cohort: Phase 3 Full vs EVERY competitor!
        mcnemar_full = {
            f"p3_full_vs_{other}": mcnemar_exact(hits_all["phase3_full"], hits_all[other])
            for other in ["phase1_fcis", "phase2_full", "aparent2_official_80_110", "aparent2_narrow_77_127", "polyastrength_cal_T20", "polyastrength_raw_T10"]
        }
        mcnemar_full["p3_t12_vs_aparent2"] = mcnemar_exact(hits_all["phase3_term12"], hits_all["aparent2_official_80_110"])
        mcnemar_full["p3_t12_vs_polya_T20"] = mcnemar_exact(hits_all["phase3_term12"], hits_all["polyastrength_cal_T20"])

        mcnemar_full["p3_t12_vs_polya_T10"] = mcnemar_exact(hits_all["phase3_term12"], hits_all["polyastrength_raw_T10"])

        # 3. Exact Borzoi 524-kb paired subset (EXACT same loci for ALL 7 models + Borzoi!)
        bz_mask = df["borzoi_exact_avail"].values.astype(bool)
        bz_idx = np.flatnonzero(bz_mask)
        bz_out = {"n_exact_paired": int(len(bz_idx))}
        if len(bz_idx):
            dl_bz_i = np.zeros(len(bz_idx), dtype=np.float64)
            dl_bz_a = np.zeros(len(bz_idx), dtype=np.float64)
            sample_br = borzoi_per_loc[str(df.iloc[bz_idx[0]]["borzoi_key"])]
            has_unclip_false = ("delta_wui_immune_unclip_false" in sample_br) if mode == "wui" else ("delta_pas_immune_unclip_false" in sample_br)
            dl_bz_uf = np.zeros(len(bz_idx), dtype=np.float64) if has_unclip_false else None
            has_covr3 = (mode != "wui") and ("delta_pas_covr3_immune" in sample_br)
            dl_bz_c3 = np.zeros(len(bz_idx), dtype=np.float64) if has_covr3 else None
            for j, i in enumerate(bz_idx):
                br = borzoi_per_loc[str(df.iloc[i]["borzoi_key"])]
                if mode == "wui":
                    dl_bz_i[j] = float(br["delta_wui_immune"])
                    dl_bz_a[j] = float(br["delta_wui_all_rna"])
                    if has_unclip_false:
                        dl_bz_uf[j] = float(br["delta_wui_immune_unclip_false"])
                else:
                    k_tx = int(df.iloc[i]["tx_pas_idx"])
                    dl_bz_i[j] = float(br["delta_pas_immune"][k_tx])
                    dl_bz_a[j] = float(br["delta_pas_all_rna"][k_tx])
                    if has_unclip_false:
                        dl_bz_uf[j] = float(br["delta_pas_immune_unclip_false"][k_tx])
                    if has_covr3:
                        dl_bz_c3[j] = float(br["delta_pas_covr3_immune"][k_tx])
            y_sub = y[bz_idx]
            z_sub = zones[bz_idx]
            cm_s, fm_s = z_sub == "Core_PAS_45_125", z_sub == "Far_flank"

            preds_bz = {k: v[bz_idx] for k, v in preds_all.items()}
            if has_unclip_false:
                preds_bz["borzoi_524kb_official_unclip_false"] = dl_bz_uf
            preds_bz["borzoi_524kb_immune_rna"] = dl_bz_i
            preds_bz["borzoi_524kb_all_rna"] = dl_bz_a
            if has_covr3:
                preds_bz["borzoi_524kb_covr3_immune"] = dl_bz_c3

            hits_bz, met_bz, zone_bz = {}, {}, {}
            for k, pv in preds_bz.items():
                hb, mb = eval_vec(pv, y_sub)
                hits_bz[k] = hb
                met_bz[k] = mb
                zone_bz[k] = {
                    "core_n": int(cm_s.sum()), "core_acc": round(float(hb[cm_s].mean()), 4),
                    "far_n": int(fm_s.sum()), "far_acc": round(float(hb[fm_s].mean()), 4) if fm_s.sum() else None,
                }
            bz_competitors = ["phase1_fcis", "phase2_full", "aparent2_official_80_110", "aparent2_narrow_77_127", "polyastrength_cal_T20", "polyastrength_raw_T10", "borzoi_524kb_immune_rna", "borzoi_524kb_all_rna"]
            if has_unclip_false:
                bz_competitors.append("borzoi_524kb_official_unclip_false")
            mcnemar_bz = {
                f"p3_full_vs_{other}": mcnemar_exact(hits_bz["phase3_full"], hits_bz[other])
                for other in bz_competitors
            }
            mcnemar_bz["p3_refh_vs_borzoi_immune"] = mcnemar_exact(hits_bz["phase3_ref_h1kb"], hits_bz["borzoi_524kb_immune_rna"])
            mcnemar_bz["p1_fcis_vs_borzoi_immune"] = mcnemar_exact(hits_bz["phase1_fcis"], hits_bz["borzoi_524kb_immune_rna"])
            if has_unclip_false:
                mcnemar_bz["p1_fcis_vs_borzoi_official_unclip_false"] = mcnemar_exact(hits_bz["phase1_fcis"], hits_bz["borzoi_524kb_official_unclip_false"])
            bz_out.update({"training_overlap": stratified(hits_bz, bz_idx), "metrics": met_bz, "zones": zone_bz, "mcnemar": mcnemar_bz})

        cohorts_out[tag] = {
            "n_full": N,
            "mode": mode,
            "metrics_full": met_all,
            "training_overlap_full": stratified(hits_all, slice(None)),
            "zones_full": zone_table,
            "mcnemar_full": mcnemar_full,
            "borzoi_exact_paired_subset": bz_out,
        }

        print(f"\n=== [{tag.upper()} | Full n={N} | Borzoi-Paired n={len(bz_idx)}] ===", flush=True)
        for k in ["phase3_full", "phase3_term12", "phase3_ref_h1kb", "phase2_full", "phase1_fcis", "aparent2_official_80_110", "polyastrength_cal_T20", "polyastrength_raw_T10"]:
            m = met_all[k]; z = zone_table[k]
            print(f"  FULL  {k:<25s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p={m['binom_p']:.1e}) ρ={m['rho']:+.3f} | TopQ={m['topq_acc']*100:5.1f}% ({m['topq_rho']:+.3f}) | Core={z['core_acc']*100:5.1f}% Far={z['far_acc']*100:5.1f}%", flush=True)
        print("  McNemar FULL (P3 Full vs others):", mcnemar_full, flush=True)
        if "metrics" in bz_out:
            for k in ["phase3_full", "phase3_ref_h1kb", "phase1_fcis", "aparent2_official_80_110", "aparent2_narrow_77_127", "polyastrength_cal_T20", "polyastrength_raw_T10", "borzoi_524kb_official_unclip_false", "borzoi_524kb_immune_rna"]:
                if k not in bz_out["metrics"]:
                    continue
                m = bz_out["metrics"][k]; z = bz_out["zones"][k]
                print(f"  BZ-PR {k:<35s}: Acc={m['acc']*100:5.1f}% ({m['hits']:3d}/{m['n']:3d}, p={m['binom_p']:.1e}) ρ={m['rho']:+.3f} | TopQ={m['topq_acc']*100:5.1f}% | Core={z['core_acc']*100:5.1f}% Far={z['far_acc']*100 if z['far_acc'] is not None else 0:5.1f}%", flush=True)
            print("  McNemar BZ-PAIRED (P3 Full vs Borzoi/AP2/Polya):", {k: v for k, v in bz_out["mcnemar"].items() if "borzoi" in k or "aparent2" in k or "polya" in k}, flush=True)

    payload = {
        "meta": {
            "task": "Unified 4-SOTA + CausalAPA-v2 (Phase 1/2/3) v2_clean 3'aQTL Alignment with Exact McNemar p",
            "device": str(DEVICE),
            "training_overlap_key": "Phase 2/3 pack: ENSG, chromosome and exact ordered PAS coordinates; val/test are pack members, absent reported separately",
            "eval_dtype": "strict_float32",
            "post_hoc_sign_flipping": False,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "cohorts": cohorts_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== SAVED UNIFIED 4-SOTA 3'aQTL ALIGNMENT -> {OUT_JSON} in {payload['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
