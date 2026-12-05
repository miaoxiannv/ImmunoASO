#!/usr/bin/env python3
"""
Standalone OpenI CloudBrain Inference Script: Official Borzoi (Nature Genetics 2025, 524-kb)
Evaluates `johahi/borzoi-replicate-0` in strict float32 on all 674 unique 524,288-bp hg38
3'aQTL loci (Primary Naive B n=116, GEUVADIS LCL n=90, Primary CD4+ T n=350 & Full-QC n=543).
"""
import gc
import importlib
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, spearmanr


def ensure_packages():
    missing = []
    for mod, pkg in [("pyarrow", "pyarrow"), ("borzoi_pytorch", "borzoi-pytorch")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[Borzoi] Installing {missing}...", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", *missing])
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def extract_v2sota_only(dataset_root: Path, work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    # Only extract v2sota_*.zip + p1data_*.zip (need bcell_3aqtl parquets & borzoi_524kb_qtl_packed.npz)
    for arc in sorted(dataset_root.rglob("*.zip")):
        with zipfile.ZipFile(arc, "r") as zf:
            zf.extractall(work_dir)
    for prefix in ["p1data.part", "v2sota.part"]:
        parts = sorted(list(dataset_root.rglob(f"{prefix}*")) + list(work_dir.rglob(f"{prefix}*")), key=lambda p: p.name)
        uniq, seen = [], set()
        for p in parts:
            if p.name not in seen:
                seen.add(p.name)
                uniq.append(p)
        if uniq:
            reasm = work_dir / f"{prefix.replace('.', '_')}.zip"
            with open(reasm, "wb") as out_f:
                for p in uniq:
                    out_f.write(p.read_bytes())
            with zipfile.ZipFile(reasm, "r") as zf:
                for name in zf.namelist():
                    if any(k in name for k in ["bcell_3aqtl/", "borzoi_524kb_qtl_packed.npz", "_sota_aux.parquet"]):
                        zf.extract(name, work_dir)
            reasm.unlink(missing_ok=True)


def unpack_2bit_onehot(packed: np.ndarray, n_pos: np.ndarray, snp_off: int, allele_idx: int) -> torch.Tensor:
    u = np.empty(packed.size * 4, dtype=np.uint8)
    u[0::4] = packed & 3
    u[1::4] = (packed >> 2) & 3
    u[2::4] = (packed >> 4) & 3
    u[3::4] = (packed >> 6) & 3
    if len(n_pos) > 0:
        u[n_pos] = 4
    u[snp_off] = allele_idx
    oh = np.zeros((4, u.size), dtype=np.float32)
    for b in range(4):
        oh[b, u == b] = 1.0
    return torch.from_numpy(oh).unsqueeze(0)


def eval_qtl_vector(pred_raw: np.ndarray, y_true: np.ndarray, physical_sign: float = 1.0) -> dict:
    """Strictly a-priori physical sign (+1.0: distal/proximal lengthening = +exp_beta; ZERO test-set peeking)."""
    raw_rho = float(spearmanr(y_true, pred_raw)[0])
    sgn = float(physical_sign)
    vp = sgn * pred_raw
    hits_arr = (np.sign(vp) == np.sign(y_true))
    n = len(y_true)
    hits = int(hits_arr.sum())
    rho, sp_p = spearmanr(y_true, vp)
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    q75 = np.quantile(np.abs(vp), 0.75)
    hc = np.abs(vp) >= q75
    hcn = int(hc.sum())
    hch = int(np.sum(hits_arr[hc]))
    hcr, hcsp = spearmanr(y_true[hc], vp[hc])
    hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
    return {
        "n": int(n), "raw_rho_no_flip": round(raw_rho, 4), "applied_sign": float(sgn),
        "acc": round(hits / n, 4), "hits": hits, "binom_p": bp,
        "rho": round(float(rho), 4), "spearman_p": float(sp_p),
        "topq_n": hcn, "topq_hits": hch, "topq_acc": round(hch / hcn, 4),
        "topq_binom_p": hcbp, "topq_rho": round(float(hcr), 4), "topq_spearman_p": float(hcsp),
    }


def main():
    t0 = time.time()
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    print("=== [OpenI Borzoi 524-kb 3'aQTL Evaluation (Nature Genetics 2025)] ===", flush=True)
    subprocess.run("nvidia-smi", shell=True)
    ensure_packages()

    from c2net.context import prepare, upload_output
    ctx = prepare()
    dataset_path = Path(ctx.dataset_path)
    output_path = Path(ctx.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/borzoi_eval")
    extract_v2sota_only(dataset_path, work_dir)

    import borzoi_pytorch
    from borzoi_pytorch import Borzoi

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pkg_dir = Path(borzoi_pytorch.__file__).resolve().parent
    t_path = pkg_dir / "precomputed" / "targets.txt"
    tdf = pd.read_csv(t_path, sep="\t")
    print(f"  [Borzoi] targets.txt shape={tdf.shape}, cols={list(tdf.columns)}", flush=True)

    # Identify strand robustly across borzoi_pytorch targets.txt schemas:
    # - Unstranded GTEx RNA-seq: strand_pair == index (or no +/- suffix in identifier)
    # - Stranded ENCODE RNA-seq: identifier ends with '+' or '-'
    idx_col = tdf["index"].values if "index" in tdf.columns else np.arange(len(tdf))
    ident = tdf["identifier"].astype(str) if "identifier" in tdf.columns else pd.Series([""] * len(tdf))
    desc = tdf["description"].astype(str) if "description" in tdf.columns else pd.Series([""] * len(tdf))
    if "strand" in tdf.columns:
        strand_s = tdf["strand"].astype(str)
    else:
        strand_s = pd.Series([
            "+" if s.endswith("+") else ("-" if s.endswith("-") else ".")
            for s in ident
        ])
    rna_mask = desc.str.startswith("RNA:")
    imm_kw = "blood|lymphocyte|EBV|B cell|B-cell|CD4|T cell|T-cell|GM12878|spleen|leukocyte|PBMC"
    imm_mask = rna_mask & desc.str.contains(imm_kw, case=False, na=False)
    gtex_mask = rna_mask & ident.str.contains("GTEX|ENCFF", case=False, na=False)

    def _strand_tracks(base_mask):
        out = {}
        for sd in ["+", "-"]:
            m = base_mask & strand_s.isin([sd, "."])
            if m.sum() == 0:
                m = base_mask
            idx = idx_col[m.values].astype(np.int64)
            sc = tdf.loc[m, "scale"].values.astype(np.float32) if "scale" in tdf.columns else np.full(len(idx), 0.01, dtype=np.float32)
            cs = tdf.loc[m, "clip_soft"].values.astype(np.float32) if "clip_soft" in tdf.columns else np.full(len(idx), 384.0, dtype=np.float32)
            out[sd] = (idx, sc, cs)
        return out

    imm_tracks = _strand_tracks(imm_mask)
    all_tracks = _strand_tracks(gtex_mask if gtex_mask.sum() > 20 else rna_mask)
    print(f"  [Borzoi] Matched immune/blood/LCL RNA tracks: (+:{len(imm_tracks['+'][0])}, -:{len(imm_tracks['-'][0])}) | All RNA: (+:{len(all_tracks['+'][0])}, -:{len(all_tracks['-'][0])})", flush=True)
    print(f"  [Borzoi] Sample immune tracks: {desc[imm_mask].head(6).tolist()}", flush=True)

    borzoi = Borzoi.from_pretrained("johahi/borzoi-replicate-0").to(device).float().eval()
    print(f"  [Borzoi] Model loaded on {device} in {time.time()-t0:.1f}s", flush=True)

    bz_npz = work_dir / "external_sota" / "borzoi_524kb_qtl_packed.npz"
    dat = np.load(bz_npz, allow_pickle=True)
    packed_mat = dat["packed_2bit"]
    n_pos_concat = dat["n_pos_concat"]
    n_pos_counts = dat["n_pos_counts"]
    meta_list = json.loads(str(dat["meta_json"]))
    n_loci = len(meta_list)

    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    CROP_START = (524_288 - 6144 * 32) // 2

    def _score_tracks(pred_t: torch.Tensor, track_info, pas_bins: list[int], sd: str) -> tuple[float, list[float]]:
        idx, sc, cs = track_info
        y = pred_t[0, idx, :]
        sc_t = torch.from_numpy(sc).to(y.device).unsqueeze(-1)
        cs_t = torch.from_numpy(cs).to(y.device).unsqueeze(-1)
        y = torch.where(y > cs_t, (y - cs_t) ** 2 + cs_t, y)
        y = (y.clamp_min(0.0) ** (4.0 / 3.0)) / sc_t.clamp_min(1e-6)
        y_mean = y.mean(dim=0)

        b0, b_last = pas_bins[0], pas_bins[-1]
        if sd == "+":
            p_s, p_e = max(0, b0 - 32), max(1, b0)
            d_s, d_e = min(6140, b0), min(6144, max(b0 + 4, b_last + 1))
        else:
            p_s, p_e = min(6143, b0 + 1), min(6144, b0 + 33)
            d_s, d_e = max(0, min(b0 - 4, b_last)), max(1, b0 + 1)
        cov_prox = float(y_mean[p_s:p_e].mean().item())
        cov_dist = float(y_mean[d_s:d_e].mean().item())
        wui_ratio = math.log((cov_dist + 1e-4) / (cov_prox + 1e-4))

        per_pas_ratios = []
        for bk in pas_bins:
            if sd == "+":
                up_c = float(y_mean[max(0, bk - 16):max(1, bk)].mean().item())
                dn_c = float(y_mean[min(6143, bk + 1):min(6144, bk + 17)].mean().item())
            else:
                up_c = float(y_mean[min(6143, bk + 1):min(6144, bk + 17)].mean().item())
                dn_c = float(y_mean[max(0, bk - 16):max(1, bk)].mean().item())
            per_pas_ratios.append(math.log((up_c + 1e-4) / (dn_c + 1e-4)))
        return wui_ratio, per_pas_ratios

    results = {}
    cursor = 0
    t_inf = time.time()
    try:
        with torch.no_grad():
            for li, m in enumerate(meta_list):
                nc = int(n_pos_counts[li])
                npos = n_pos_concat[cursor:cursor + nc]
                cursor += nc
                sd = m["strand"]
                w_start = int(m["window_start_0based"])
                pas_bins = [int(np.clip((int(p) - 1 - w_start - CROP_START) // 32, 0, 6143)) for p in m["pas_coords_hg38"]]

                x_ref = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["ref_hg38"]]).to(device)
                x_alt = unpack_2bit_onehot(packed_mat[li], npos, int(m["snp_offset"]), b2i[m["alt_hg38"]]).to(device)
                xb = torch.cat([x_ref, x_alt], dim=0)
                # Forward in float32 (Borzoi final head is strictly float32)
                out = borzoi(xb, is_human=True).float()

                imm_r, imm_pas_r = _score_tracks(out[0:1], imm_tracks[sd], pas_bins, sd)
                imm_a, imm_pas_a = _score_tracks(out[1:2], imm_tracks[sd], pas_bins, sd)
                all_r, all_pas_r = _score_tracks(out[0:1], all_tracks[sd], pas_bins, sd)
                all_a, all_pas_a = _score_tracks(out[1:2], all_tracks[sd], pas_bins, sd)

                results[m["bkey"]] = {
                    "delta_wui_immune": imm_a - imm_r,
                    "delta_wui_all_rna": all_a - all_r,
                    "delta_pas_immune": [a - r for a, r in zip(imm_pas_a, imm_pas_r)],
                    "delta_pas_all_rna": [a - r for a, r in zip(all_pas_a, all_pas_r)],
                }
                if (li + 1) in (25, 100, 250, 450, n_loci):
                    dt = time.time() - t_inf
                    print(f"  [Borzoi] Scored {li+1}/{n_loci} unique 524-kb loci ({(li+1)/dt:.2f} loci/s, elapsed={dt:.1f}s)", flush=True)

        # Evaluate all 4 3'aQTL tables and print summary!
        qtl_dir = work_dir / "bcell_3aqtl"
        sota_dir = work_dir / "external_sota"
        summary = {}
        for tag, qfn, afn, mode in [
            ("table3a_primary_naive_b_n116", "primary_naive_b_3aqtl_hg38_qc.parquet", "primary_naive_b_sota_aux.parquet", "wui"),
            ("table3b_ebv_lcl_geuvadis_n90", "geuvadis_lcl_qtd000113_3aqtl_hg38_qc.parquet", "geuvadis_lcl_sota_aux.parquet", "tx_pas"),
            ("table4a_primary_cd4t_n350", "primary_cd4_t_3aqtl_hg38_n350.parquet", "primary_cd4t_n350_sota_aux.parquet", "wui"),
            ("table4b_primary_cd4t_full_qc_n543", "primary_cd4_t_3aqtl_hg38_full_qc.parquet", "primary_cd4t_full_qc_sota_aux.parquet", "wui"),
        ]:
            df_q = pd.read_parquet(qtl_dir / qfn)
            df_a = pd.read_parquet(sota_dir / afn)
            y_true = df_q["exp_beta" if mode == "wui" else "exp_beta_tx_usage"].values.astype(float)
            dl_i, dl_a = np.zeros(len(df_q)), np.zeros(len(df_q))
            for i in range(len(df_q)):
                br = results[str(df_a.iloc[i]["borzoi_key"])]
                if mode == "wui":
                    dl_i[i] = float(br["delta_wui_immune"])
                    dl_a[i] = float(br["delta_wui_all_rna"])
                else:
                    k_tx = int(df_q.iloc[i]["tx_pas_idx"])
                    dl_i[i] = float(br["delta_pas_immune"][k_tx])
                    dl_a[i] = float(br["delta_pas_all_rna"][k_tx])
            mi = eval_qtl_vector(dl_i, y_true)
            ma = eval_qtl_vector(dl_a, y_true)
            summary[tag] = {"borzoi_immune_rna": mi, "borzoi_all_rna": ma}
            print(f"  [{tag}] Borzoi-Immune: Acc={mi['acc']*100:5.1f}% (p={mi['binom_p']:.2e}) rho={mi['rho']:+.4f} (raw={mi['raw_rho_no_flip']:+.4f}) | TopQ({mi['topq_n']}) Acc={mi['topq_acc']*100:5.1f}% rho={mi['topq_rho']:+.4f}", flush=True)
            print(f"  [{tag}] Borzoi-AllRNA: Acc={ma['acc']*100:5.1f}% (p={ma['binom_p']:.2e}) rho={ma['rho']:+.4f} (raw={ma['raw_rho_no_flip']:+.4f}) | TopQ({ma['topq_n']}) Acc={ma['topq_acc']*100:5.1f}% rho={ma['topq_rho']:+.4f}", flush=True)

        out_payload = {"elapsed_s": round(time.time() - t0, 1), "summary": summary, "per_locus_scores": results}
        (output_path / "borzoi_524kb_qtl_scores.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"=== Saved borzoi_524kb_qtl_scores.json ({n_loci} loci) in {out_payload['elapsed_s']}s ===", flush=True)
    finally:
        print("[Borzoi] Calling upload_output()...", flush=True)
        upload_output()
        print("[Borzoi] upload_output() finished.", flush=True)


if __name__ == "__main__":
    main()
