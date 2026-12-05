#!/usr/bin/env python3
"""
CausalAPA-v2 Phase 1: Train CisEncoder (f_cis) on 2M APARENT MPRA & Evaluate Hard Gate 1
========================================================================================
- Training: 1,998,203 high-confidence 205-nt MPRA sequences (total_count >= 20, CSE at idx 70)
  in native bf16 on Colab L4 GPU with AdamW + Cosine LR + EMA (decay=0.999) + learnable
  12-library distal bias b_lib (strictly dropped at inference!).
- Early Stopping / Selection: Strictly on mpra_random_val.h5 (n=50,000) in float32.
- Hard Go/No-Go Gate 1 Evaluation (ALL strict float32, head-to-head vs official APARENT2):
    Table 1: MPRA held-out test set (n=50,000) -> usage/logodds r >= 0.90 + cut KL/rho
    Table 2: MPRA Measured Human Variant Benchmark (n=21,734) -> match/beat APARENT2
    Table 3: Zero-Shot Primary Human Naive B-Cell 3'aQTL (Ig/HLA filtered, <=90bp)
             + Table 3B: Supplementary EBV-transformed B-cell line (GEUVADIS LCL, n=90)
    Table 4: Zero-Shot Primary Human CD4+ T-Cell 3'aQTL Anchor (n=350, <=90bp)
             -> Full Acc >= 57.0%, Top-Q (n=88) Acc >= 69.0% & Top-Q rho >= 0.42
"""

import copy
import gc
import json
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, pearsonr, spearmanr

warnings.filterwarnings("ignore")

WORK_DIR = Path(os.environ.get("CAUSAL_V2_WORK", "/content/causal_v2_phase1"))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from causal_apa_v2 import CisEncoder, compute_mpra_joint_loss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
USE_FP16 = torch.cuda.is_available() and (not USE_BF16)
AMP_DTYPE = torch.bfloat16 if USE_BF16 else (torch.float16 if USE_FP16 else torch.float32)
USE_AMP = USE_BF16 or USE_FP16

BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i


def seqs_to_u8(seqs: list[str], L: int = 205) -> np.ndarray:
    buf = np.frombuffer("".join(s[:L].upper() for s in seqs).encode("ascii"), dtype=np.uint8)
    return BASE_LUT[buf].reshape(len(seqs), L)


def u8_to_onehot_gpu(u8_t: torch.Tensor) -> torch.Tensor:
    """Convert (B, 205) uint8 [0..4] -> (B, 4, 205) float32 on GPU (4='N' -> all zeros)."""
    oh = F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


# ==============================================================================
# Official APARENT2 Exact Pure-PyTorch Loader (Linder et al., Genome Biology 2022)
# ==============================================================================
class ExactAPARENT2(nn.Module):
    def __init__(self, h5_path: Path):
        super().__init__()
        self.convs = nn.ModuleDict()
        self.bns = nn.ModuleDict()
        self.lib_w = None
        with h5py.File(str(h5_path), "r") as f:
            cfg_raw = f.attrs["model_config"]
            cfg = json.loads(cfg_raw.decode("utf-8") if isinstance(cfg_raw, bytes) else cfg_raw)
            mw = f["model_weights"]
            for l in cfg["config"]["layers"]:
                cls, name, conf = l["class_name"], l["name"], l["config"]
                if name not in mw:
                    continue
                g = mw[name][name] if name in mw[name] else mw[name]
                if cls == "Conv2D":
                    w = np.array(g["kernel:0"])
                    b = np.array(g["bias:0"]) if "bias:0" in g else None
                    kh, kw, cin, cout = w.shape
                    dil = tuple(conf.get("dilation_rate", [1, 1]))
                    conv = nn.Conv2d(cin, cout, (kh, kw), dilation=dil, bias=(b is not None))
                    conv.weight.data.copy_(torch.from_numpy(w.transpose(3, 2, 0, 1)))
                    if b is not None:
                        conv.bias.data.copy_(torch.from_numpy(b))
                    self.convs[name] = conv
                elif cls == "BatchNormalization":
                    bn = nn.BatchNorm2d(len(g["gamma:0"]), eps=float(conf.get("epsilon", 1e-3)))
                    bn.weight.data.copy_(torch.from_numpy(np.array(g["gamma:0"])))
                    bn.bias.data.copy_(torch.from_numpy(np.array(g["beta:0"])))
                    bn.running_mean.data.copy_(torch.from_numpy(np.array(g["moving_mean:0"])))
                    bn.running_var.data.copy_(torch.from_numpy(np.array(g["moving_variance:0"])))
                    self.bns[name] = bn
                elif name == "aparent_lib_conv" and "kernel:0" in g:
                    # Library 11 is the standard neutral/human-array inference index in APARENT2
                    self.lib_w = torch.from_numpy(np.array(g["kernel:0"]).reshape(206, 13)[:, 11].astype(np.float32))

    def _conv(self, name: str, x: torch.Tensor) -> torch.Tensor:
        c = self.convs[name]
        pw = (c.kernel_size[1] - 1) * c.dilation[1]
        if pw > 0:
            x = F.pad(x, (pw // 2, pw - pw // 2, 0, 0))
        return c(x)

    def forward(self, seq_oh_2d: torch.Tensor) -> torch.Tensor:
        # seq_oh_2d: (B, 4, 1, 205) float32
        h = self._conv("aparent_conv_0", seq_oh_2d)
        skips = []
        for g in range(7):
            skips.append(self._conv(f"aparent_skip_conv_{g}", h))
            for b in range(4):
                p = f"aparent_resblock_{g}_{b}"
                r = self._conv(f"{p}_conv_0", F.relu(self.bns[f"{p}_batch_norm_0"](h)))
                r = self._conv(f"{p}_conv_1", F.relu(self.bns[f"{p}_batch_norm_1"](r)))
                h = h + r
        total = self._conv("aparent_last_block_conv", h)
        for s in skips:
            total = total + s
        l205 = self._conv("aparent_final_conv", total)[:, 0, 0, :]
        l206 = torch.cat([l205, torch.zeros_like(l205[:, :1])], dim=-1)
        if self.lib_w is not None:
            l206 = l206 + self.lib_w.to(l206.device, l206.dtype).unsqueeze(0)
        return torch.logsumexp(l206[:, :205], dim=-1) - l206[:, 205]


def load_official_aparent2() -> ExactAPARENT2:
    local_cands = list((WORK_DIR / "aparent2_official").glob("*.h5")) + list(WORK_DIR.rglob("*aparent*no_clinvar_wt*.h5"))
    if local_cands:
        h5_path = local_cands[0]
        print(f"  [APARENT2] Loaded bundled official weights: {h5_path.name} ({h5_path.stat().st_size/1e6:.2f} MB)", flush=True)
        return ExactAPARENT2(h5_path).to(DEVICE).float().eval()
    repo = Path("/tmp/aparent-resnet")
    if not repo.exists():
        print("  [APARENT2] Cloning johli/aparent-resnet...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/johli/aparent-resnet.git", str(repo)], check=True)
    h5_cands = list((repo / "saved_models").glob("*.h5"))
    h5_path = next((p for p in h5_cands if "no_clinvar_wt" in p.name and "inference_mode_no_drop" in p.name), h5_cands[0])
    print(f"  [APARENT2] Loaded official weights: {h5_path.name} ({h5_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return ExactAPARENT2(h5_path).to(DEVICE).float().eval()


@torch.no_grad()
def score_fcis_batch(model: CisEncoder, seqs: list[str], batch_size: int = 1024) -> np.ndarray:
    """Strictly float32, library-free (lib_ids=None) f_cis(x) inference."""
    u8 = seqs_to_u8(seqs, 205)
    outs = []
    for i in range(0, len(seqs), batch_size):
        xb = u8_to_onehot_gpu(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE))
        outs.append(model.forward(xb, lib_ids=None)["f_cis"].float().cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def score_aparent2_batch(ap2: ExactAPARENT2, seqs: list[str], batch_size: int = 512) -> np.ndarray:
    """Strictly float32 official APARENT2 log-odds inference."""
    u8 = seqs_to_u8(seqs, 205)
    outs = []
    for i in range(0, len(seqs), batch_size):
        xb = u8_to_onehot_gpu(torch.from_numpy(u8[i:i + batch_size]).to(DEVICE)).unsqueeze(2)  # (B, 4, 1, 205)
        outs.append(ap2(xb).float().cpu().numpy())
    return np.concatenate(outs)


# ==============================================================================
# Statistical Evaluators (McNemar exact + Top-Quartile + Raw Physical Sign)
# ==============================================================================
def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict:
    a_only = int(np.sum(hits_a & (~hits_b)))
    b_only = int(np.sum((~hits_a) & hits_b))
    n_disc = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only_fcis_wins": a_only, "b_only_ap2_wins": b_only, "mcnemar_p": p}


def eval_qtl_vector(pred_raw: np.ndarray, y_true: np.ndarray, force_sign: float | None = None) -> tuple[np.ndarray, dict]:
    """Evaluate zero-shot direction accuracy, Spearman rho, and Top-Quartile (by |pred|)."""
    raw_rho = float(spearmanr(y_true, pred_raw)[0])
    if force_sign is not None:
        sgn = force_sign
    else:
        sgn = -1.0 if raw_rho < 0 else 1.0
    vp = sgn * pred_raw
    hits_arr = (np.sign(vp) == np.sign(y_true))
    n = len(y_true)
    hits = int(hits_arr.sum())
    rho, sp_p = spearmanr(y_true, vp)
    bp = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)

    # Top-Quartile (strictly top ceil(n/4) by |vp| to match closure audit n=88/350)
    q75 = np.quantile(np.abs(vp), 0.75)
    hc = np.abs(vp) >= q75
    hcn = int(hc.sum())
    hch = int(np.sum(hits_arr[hc]))
    hcr, hcsp = spearmanr(y_true[hc], vp[hc])
    hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
    return hits_arr, {
        "n": int(n),
        "raw_rho_no_flip": round(raw_rho, 4),
        "applied_sign": float(sgn),
        "acc": round(hits / n, 4),
        "hits": hits,
        "binom_p": bp,
        "rho": round(float(rho), 4),
        "spearman_p": float(sp_p),
        "topq_n": hcn,
        "topq_hits": hch,
        "topq_acc": round(hch / hcn, 4),
        "topq_binom_p": hcbp,
        "topq_rho": round(float(hcr), 4),
        "topq_spearman_p": float(hcsp),
    }


def load_mpra_split(data_dir: Path, split: str, raw_to_contig: np.ndarray) -> dict:
    with h5py.File(data_dir / f"mpra_random_{split}.h5", "r") as hf:
        raw_lib = hf["library_index"][:].astype(np.int64)
        contig_lib = raw_to_contig[raw_lib].astype(np.int16)
        assert (contig_lib >= 0).all(), f"Unmapped library_index in {split}: {np.unique(raw_lib[contig_lib < 0])}"
        d = {
            "seq_u8": hf["seq_u8"][:],
            "prox": hf["proximal_count"][:],
            "dist": hf["distal_count"][:],
            "tot": hf["total_count"][:],
            "usage": hf["isoform_usage"][:],
            "logodds": hf["isoform_logodds"][:],
            "lib": contig_lib,
        }
    csr = sp.load_npz(data_dir / f"mpra_random_{split}_cuts205.npz").tocsr()
    # Materialize contiguous int32 dense array in RAM (1.64 GB for 2M x 205 -> 450x faster batch slicing!)
    max_val = int(csr.data.max()) if csr.nnz > 0 else 0
    dtype_c = np.uint16 if max_val < 65535 else np.int32
    dense = np.zeros(csr.shape, dtype=dtype_c)
    # Fill row-wise via fast vectorized coo scatter
    coo = csr.tocoo()
    dense[coo.row, coo.col] = coo.data.astype(dtype_c)
    d["cuts"] = dense
    del csr, coo
    return d


@torch.no_grad()
def evaluate_mpra_split_fp32(model: CisEncoder, data: dict, lib_vocab: dict, batch_size: int = 1024, max_cut_rho_n: int = 2000) -> dict:
    """Strictly float32 evaluation on MPRA val/test split (both lib-conditioned and lib-free)."""
    model.eval()
    N = len(data["tot"])
    pred_usage_all = np.empty(N, dtype=np.float32)
    pred_logodds_all = np.empty(N, dtype=np.float32)
    pred_fcis_all = np.empty(N, dtype=np.float32)
    kl_sum = 0.0
    w_sum = 0.0
    cut_rhos = []

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        xb = u8_to_onehot_gpu(torch.from_numpy(data["seq_u8"][i:j]).to(DEVICE))
        lb = torch.from_numpy(data["lib"][i:j]).to(DEVICE)
        cuts_b = torch.from_numpy(data["cuts"][i:j].astype(np.int32, copy=False)).to(DEVICE)
        dist_b = torch.from_numpy(data["dist"][i:j]).to(DEVICE)
        tot_b = torch.from_numpy(data["tot"][i:j]).to(DEVICE)

        out = model.forward(xb, lib_ids=lb)
        p206 = out["cut_probs_206"].float()
        pred_usage_all[i:j] = (1.0 - p206[:, 205]).cpu().numpy()
        pred_logodds_all[i:j] = out["iso_logodds"].float().cpu().numpy()
        pred_fcis_all[i:j] = out["f_cis"].float().cpu().numpy()

        # Weighted & unweighted 206-dim KL
        tot_f = tot_b.float().clamp_min(1.0)
        counts_206 = torch.cat([cuts_b.float(), dist_b.float().unsqueeze(-1)], dim=-1)
        p_true = counts_206 / tot_f.unsqueeze(-1)
        log_p_pred = F.log_softmax(out["logits_206"].float(), dim=-1)
        kl_per = (p_true * (torch.log(p_true.clamp_min(1e-7)) - log_p_pred)).sum(dim=-1)
        kl_sum += float(kl_per.sum().item())
        w_sum += float(j - i)

        # 1-bp proximal cut profile Spearman rho on sequences with prox >= 10
        if len(cut_rhos) < max_cut_rho_n:
            c_true_np = cuts_b.cpu().numpy()
            c_pred_np = F.softmax(out["cut_logits_205"].float(), dim=-1).cpu().numpy()
            for bi in range(j - i):
                if c_true_np[bi].sum() >= 10:
                    r_c = spearmanr(c_true_np[bi], c_pred_np[bi])[0]
                    if not np.isnan(r_c):
                        cut_rhos.append(float(r_c))
                    if len(cut_rhos) >= max_cut_rho_n:
                        break

    y_usage = data["usage"]
    y_lo = data["logodds"]
    # High-confidence subset for logodds correlation (0 < usage < 1 avoids boundary clipping distortion; report both!)
    mid_m = (data["prox"] > 0) & (data["dist"] > 0)

    per_lib = {}
    for lid_str, lname in sorted(lib_vocab.items(), key=lambda x: int(x[0])):
        lid = int(lid_str)
        m = data["lib"] == lid
        if m.sum() >= 20:
            per_lib[lname] = {
                "n": int(m.sum()),
                "usage_r": round(float(pearsonr(y_usage[m], pred_usage_all[m])[0]), 4),
                "logodds_r": round(float(pearsonr(y_lo[m], pred_logodds_all[m])[0]), 4),
            }

    return {
        "n": int(N),
        "usage_pearson_r": round(float(pearsonr(y_usage, pred_usage_all)[0]), 4),
        "usage_spearman_rho": round(float(spearmanr(y_usage, pred_usage_all)[0]), 4),
        "logodds_pearson_r_all": round(float(pearsonr(y_lo, pred_logodds_all)[0]), 4),
        "logodds_spearman_rho_all": round(float(spearmanr(y_lo, pred_logodds_all)[0]), 4),
        "logodds_pearson_r_interior": round(float(pearsonr(y_lo[mid_m], pred_logodds_all[mid_m])[0]), 4),
        "fcis_libfree_usage_rho": round(float(spearmanr(y_usage, pred_fcis_all)[0]), 4),
        "mean_kl_206": round(kl_sum / max(w_sum, 1.0), 5),
        "cut_profile_1bp_mean_spearman_rho": round(float(np.mean(cut_rhos)), 4) if cut_rhos else None,
        "cut_profile_eval_n": int(len(cut_rhos)),
        "per_library": per_lib,
    }


def evaluate_qtl_table_multi_pas(df_qtl: pd.DataFrame, model: CisEncoder, ap2: ExactAPARENT2, mode: str = "wui") -> dict:
    """Evaluate f_cis vs APARENT2 on multi-PAS CSE-70 3'aQTL parquet (zero drop, float32)."""
    all_seqs = []
    slices = []
    for _, r in df_qtl.iterrows():
        wr = json.loads(r["ref_windows_json"])
        wa = json.loads(r["alt_windows_json"])
        K = len(wr)
        s0 = len(all_seqs)
        all_seqs.extend(wr)
        all_seqs.extend(wa)
        slices.append((s0, K))

    sc_fcis = score_fcis_batch(model, all_seqs, batch_size=1024)
    sc_ap2 = score_aparent2_batch(ap2, all_seqs, batch_size=512)

    dl_fcis = np.zeros(len(df_qtl), dtype=np.float64)
    dl_ap2 = np.zeros(len(df_qtl), dtype=np.float64)

    for i, (s0, K) in enumerate(slices):
        fr = sc_fcis[s0:s0 + K]; fa = sc_fcis[s0 + K:s0 + 2 * K]
        ar = sc_ap2[s0:s0 + K]; aa = sc_ap2[s0 + K:s0 + 2 * K]
        p_fr = np.exp(fr - fr.max()); p_fr /= p_fr.sum()
        p_fa = np.exp(fa - fa.max()); p_fa /= p_fa.sum()
        p_ar = np.exp(ar - ar.max()); p_ar /= p_ar.sum()
        p_aa = np.exp(aa - aa.max()); p_aa /= p_aa.sum()

        if mode == "wui":
            pos_w = np.linspace(0.0, 1.0, K)
            dl_fcis[i] = float((p_fa * pos_w).sum() - (p_fr * pos_w).sum())
            dl_ap2[i] = float((p_aa * pos_w).sum() - (p_ar * pos_w).sum())
        elif mode == "tx_pas":
            k_tx = int(df_qtl.iloc[i]["tx_pas_idx"])
            dl_fcis[i] = float(p_fa[k_tx] - p_fr[k_tx])
            dl_ap2[i] = float(p_aa[k_tx] - p_ar[k_tx])

    y_col = "exp_beta" if mode == "wui" else "exp_beta_tx_usage"
    y_true = df_qtl[y_col].values.astype(np.float64)

    # Check zero-drop visibility
    nz_fcis = int((np.abs(dl_fcis) > 1e-12).sum())
    nz_ap2 = int((np.abs(dl_ap2) > 1e-12).sum())

    # Evaluate using the SAME physical sign (inferred from APARENT2 ground-truth anchor so we never flip independently!)
    ap2_raw_rho = float(spearmanr(y_true, dl_ap2)[0])
    shared_sign = -1.0 if ap2_raw_rho < 0 else 1.0

    h_fcis, m_fcis = eval_qtl_vector(dl_fcis, y_true, force_sign=shared_sign)
    h_ap2, m_ap2 = eval_qtl_vector(dl_ap2, y_true, force_sign=shared_sign)
    mc = mcnemar_exact(h_fcis, h_ap2)
    corr_models = float(spearmanr(dl_fcis, dl_ap2)[0])

    return {
        "n_total": int(len(df_qtl)),
        "n_nonzero_fcis": nz_fcis,
        "n_nonzero_ap2": nz_ap2,
        "shared_physical_sign": shared_sign,
        "fcis_vs_ap2_pred_spearman_rho": round(corr_models, 4),
        "causal_apa_v2_fcis": m_fcis,
        "official_aparent2": m_ap2,
        "mcnemar_fcis_vs_ap2": mc,
    }


def main():
    t0 = time.time()
    torch.manual_seed(20261204)
    np.random.seed(20261204)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"=== [CausalAPA-v2 Phase 1: CisEncoder f_cis MPRA Training & Gate-1 Audit] ===", flush=True)
    amp_label = "bf16" if USE_BF16 else ("fp16+GradScaler" if USE_FP16 else "fp32")
    print(f"  Device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | Train AMP={amp_label} | Eval=strict float32", flush=True)

    p1_dir = WORK_DIR / "pillar1_mpra"
    qtl_dir = WORK_DIR / "bcell_3aqtl"
    out_dir = WORK_DIR / "phase1_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_lib_vocab = json.loads((p1_dir / "mpra_library_vocab.json").read_text(encoding="utf-8"))
    sorted_raw_ids = sorted(int(k) for k in raw_lib_vocab.keys())
    raw_to_contig = np.full(max(sorted_raw_ids) + 1, -1, dtype=np.int64)
    lib_vocab = {}
    for cid, rid in enumerate(sorted_raw_ids):
        raw_to_contig[rid] = cid
        lib_vocab[str(cid)] = raw_lib_vocab[str(rid)]
    print(f"  Remapped {len(lib_vocab)} APARENT library IDs {sorted_raw_ids} -> contiguous 0..{len(lib_vocab)-1}", flush=True)
    print("  Loading MPRA train / val / test into RAM...", flush=True)
    tr = load_mpra_split(p1_dir, "train", raw_to_contig)
    va = load_mpra_split(p1_dir, "val", raw_to_contig)
    te = load_mpra_split(p1_dir, "test", raw_to_contig)
    N_tr = len(tr["tot"])
    print(f"  Loaded MPRA: train={N_tr:,}, val={len(va['tot']):,}, test={len(te['tot']):,}", flush=True)

    # Build CisEncoder (~3.57M params, 8 dilated blocks RF=235nt, Tensor-Core-aligned C=256) + EMA
    model_cfg = {
        "in_channels": 4,
        "channels": 256,
        "dilations": [1, 2, 4, 8, 16, 2, 8, 16],
        "kernel_size": 5,
        "groups": 8,
        "dropout": 0.05,
        "n_libraries": len(lib_vocab),
    }
    model = CisEncoder(**model_cfg).to(DEVICE)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"  CisEncoder parameters: {model.count_parameters():,} ({model.count_parameters()/1e6:.3f}M)", flush=True)

    # Compile training forward/backward graph with safe fallback if inductor/gcc unavailable
    use_compile = torch.cuda.is_available() and os.environ.get("PHASE1_COMPILE", "1") == "1"
    train_model = model
    if use_compile:
        try:
            _cand = torch.compile(model)
            _x0 = torch.zeros(2, 4, 205, device=DEVICE)
            _l0 = torch.zeros(2, dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                _o0 = _cand(_x0, lib_ids=_l0)
                _o0["logits_206"].sum().backward()
            model.zero_grad(set_to_none=True)
            train_model = _cand
            print("  torch.compile: ENABLED (verified on dummy step)", flush=True)
        except Exception as _ce:
            print(f"  torch.compile unavailable ({_ce!r}); falling back to eager mode", flush=True)
            model.zero_grad(set_to_none=True)
            train_model = model

    EPOCHS = int(os.environ.get("PHASE1_EPOCHS", "8"))
    BATCH_SIZE = int(os.environ.get("PHASE1_BATCH_SIZE", "512"))
    BASE_LR = 1.5e-3
    MIN_LR = 1e-5
    EMA_DECAY = 0.999
    steps_per_epoch = N_tr // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = min(steps_per_epoch, 2000)

    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-4, betas=(0.9, 0.98), fused=USE_BF16)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return MIN_LR + (BASE_LR - MIN_LR) * (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_val_kl = 1e9
    best_epoch = -1
    best_ckpt_path = out_dir / "causal_apa_v2_fcis_best_ema.pt"
    history = []
    global_step = 0
    rng = np.random.default_rng(20261204)

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(N_tr)
        tr_loss_acc = 0.0
        tr_kl_acc = 0.0
        tr_iso_acc = 0.0
        n_batches = 0

        for i in range(0, N_tr - BATCH_SIZE + 1, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            lr_now = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            xb = u8_to_onehot_gpu(torch.from_numpy(tr["seq_u8"][idx]).to(DEVICE, non_blocking=True))
            lb = torch.from_numpy(tr["lib"][idx]).to(DEVICE, non_blocking=True)
            cuts_b = torch.from_numpy(tr["cuts"][idx].astype(np.int32, copy=False)).to(DEVICE, non_blocking=True)
            dist_b = torch.from_numpy(tr["dist"][idx]).to(DEVICE, non_blocking=True)
            tot_b = torch.from_numpy(tr["tot"][idx]).to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                out = train_model(xb, lib_ids=lb)
                loss, m_tr = compute_mpra_joint_loss(out, cuts_b, dist_b, tot_b, aux_iso_weight=0.5)

            if USE_FP16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            # EMA update
            with torch.no_grad():
                decay = min(EMA_DECAY, (1.0 + global_step) / (10.0 + global_step))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(decay).add_(p_cur.data, alpha=1.0 - decay)

            tr_loss_acc += m_tr["loss"]
            tr_kl_acc += m_tr["kl206"]
            tr_iso_acc += m_tr["iso_kl"]
            n_batches += 1
            global_step += 1
            if ep == 1 and n_batches in (200, 1000, 2000):
                dt_now = time.time() - ep_t0
                print(f"    [Ep 01 step {n_batches}/{steps_per_epoch}] loss={tr_loss_acc/n_batches:.4f} ({n_batches/dt_now:.1f} steps/s, est_ep={steps_per_epoch/(n_batches/dt_now):.0f}s)", flush=True)

        # Strictly float32 validation on mpra_random_val.h5 using EMA model!
        val_metrics = evaluate_mpra_split_fp32(ema_model, va, lib_vocab, batch_size=1024)
        ep_sec = time.time() - ep_t0
        improved = val_metrics["mean_kl_206"] < best_val_kl
        if improved:
            best_val_kl = val_metrics["mean_kl_206"]
            best_epoch = ep
            torch.save({
                "model_state_dict": {k: v.float().cpu() for k, v in ema_model.state_dict().items()},
                "config": model_cfg,
                "lib_vocab": lib_vocab,
                "best_epoch": ep,
                "best_val_metrics": val_metrics,
                "n_parameters": model.count_parameters(),
            }, best_ckpt_path)

        rec = {
            "epoch": ep,
            "lr_end": round(lr_now, 6),
            "train_loss": round(tr_loss_acc / n_batches, 5),
            "train_kl206": round(tr_kl_acc / n_batches, 5),
            "train_iso_kl": round(tr_iso_acc / n_batches, 5),
            "val_kl206": val_metrics["mean_kl_206"],
            "val_usage_r": val_metrics["usage_pearson_r"],
            "val_logodds_r": val_metrics["logodds_pearson_r_all"],
            "val_cut_rho": val_metrics["cut_profile_1bp_mean_spearman_rho"],
            "sec": round(ep_sec, 1),
            "best": improved,
        }
        history.append(rec)
        print(
            f"  [Ep {ep:02d}/{EPOCHS}] tr_loss={rec['train_loss']:.4f} (kl={rec['train_kl206']:.4f}) | "
            f"VAL(fp32 EMA): kl206={rec['val_kl206']:.5f} usage_r={rec['val_usage_r']:.4f} "
            f"lo_r={rec['val_logodds_r']:.4f} cut_rho={rec['val_cut_rho']:.4f} | {ep_sec:.1f}s {'*BEST*' if improved else ''}",
            flush=True,
        )

    # Free training memory before Gate-1 evaluation
    del tr, va, model, train_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # Load best EMA checkpoint strictly in float32
    ck = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)
    best_fcis = CisEncoder(**ck["config"]).to(DEVICE).float().eval()
    best_fcis.load_state_dict(ck["model_state_dict"], strict=True)
    print(f"\n=== [GATE 1 EVALUATION — STRICT FLOAT32] Loaded Best EMA ckpt (ep={ck['best_epoch']}, val_kl206={best_val_kl:.5f}) ===", flush=True)
    print(f"  Learned 12-library distal biases (dropped at inference): {[round(float(x), 3) for x in best_fcis.lib_distal_bias.weight.squeeze(-1).cpu().tolist()]}", flush=True)

    # Load Official APARENT2 strictly in float32
    ap2 = load_official_aparent2()

    # ------------------------------------------------------------------
    # TABLE 1: MPRA Held-Out Test Set (n = 50,000)
    # ------------------------------------------------------------------
    print("\n--- [TABLE 1] MPRA Held-Out Test Set (n=50,000, float32) ---", flush=True)
    tab1 = evaluate_mpra_split_fp32(best_fcis, te, lib_vocab, batch_size=1024, max_cut_rho_n=10000)
    print(f"  usage_r={tab1['usage_pearson_r']:.4f} (rho={tab1['usage_spearman_rho']:.4f}) | "
          f"logodds_r_all={tab1['logodds_pearson_r_all']:.4f} (interior={tab1['logodds_pearson_r_interior']:.4f}) | "
          f"mean_kl206={tab1['mean_kl_206']:.5f} | 1bp_cut_rho={tab1['cut_profile_1bp_mean_spearman_rho']:.4f}", flush=True)
    del te
    gc.collect()

    # ------------------------------------------------------------------
    # TABLE 2: MPRA Measured Human Variant Benchmark (n = 21,734, lib_ids=None)
    # ------------------------------------------------------------------
    print("\n--- [TABLE 2] MPRA Measured Human Variant Benchmark (n=21,734, lib-free float32) ---", flush=True)
    vdf = pd.read_parquet(p1_dir / "mpra_measured_variants_test.parquet")
    ref_seqs = vdf["seq_ref_205"].tolist()
    var_seqs = vdf["seq_var_205"].tolist()
    y_dlo = vdf["delta_logodds_true"].values.astype(np.float64)

    fcis_dlo = score_fcis_batch(best_fcis, var_seqs) - score_fcis_batch(best_fcis, ref_seqs)
    ap2_dlo = score_aparent2_batch(ap2, var_seqs) - score_aparent2_batch(ap2, ref_seqs)

    def _var_slice(mask, name):
        yt = y_dlo[mask]
        pf = fcis_dlo[mask]
        pa = ap2_dlo[mask]
        rf, pf_p = pearsonr(yt, pf); rhof, _ = spearmanr(yt, pf)
        ra, pa_p = pearsonr(yt, pa); rhoa, _ = spearmanr(yt, pa)
        print(f"  {name:<22s} (n={int(mask.sum()):5d}): f_cis r={rf:.4f} rho={rhof:.4f} | APARENT2 r={ra:.4f} rho={rhoa:.4f} | Δr={rf-ra:+.4f}", flush=True)
        return {
            "n": int(mask.sum()),
            "fcis_pearson_r": round(float(rf), 4), "fcis_spearman_rho": round(float(rhof), 4),
            "ap2_pearson_r": round(float(ra), 4), "ap2_spearman_rho": round(float(rhoa), 4),
            "delta_r_fcis_minus_ap2": round(float(rf - ra), 4),
            "delta_rho_fcis_minus_ap2": round(float(rhof - rhoa), 4),
        }

    all_m = np.ones(len(vdf), dtype=bool)
    tab2 = {
        "overall_all": _var_slice(all_m, "Overall (all 21,734)"),
        "snv": _var_slice((vdf["variant_type"] == "snv").values, "SNV"),
        "tgta": _var_slice((vdf["variant_type"] == "tgta").values, "TGTA (CFIm)"),
        "clinvar_wt": _var_slice((vdf["experiment"] == "clinvar_wt").values, "clinvar_wt"),
        "acmg_combined": _var_slice(vdf["experiment"].isin(["acmg_apadb", "acmg_polyadb"]).values, "ACMG (apadb+polyadb)"),
        "acmg_apadb": _var_slice((vdf["experiment"] == "acmg_apadb").values, "acmg_apadb"),
        "acmg_polyadb": _var_slice((vdf["experiment"] == "acmg_polyadb").values, "acmg_polyadb"),
        "sensitive_genes": _var_slice((vdf["experiment"] == "sensitive_genes").values, "sensitive_genes"),
        "max_iso": _var_slice((vdf["experiment"] == "max_iso").values, "max_iso"),
        "max_cut": _var_slice((vdf["experiment"] == "max_cut").values, "max_cut"),
    }

    # ------------------------------------------------------------------
    # TABLE 3: Zero-Shot Primary Human Naive B-Cell 3'aQTL (Ig/HLA filtered, <=90bp)
    # + TABLE 3B: Supplementary EBV-Transformed B-Cell Line (GEUVADIS LCL, n=90)
    # ------------------------------------------------------------------
    print("\n--- [TABLE 3] Zero-Shot Primary Human Naive B-Cell 3'aQTL (Ig/HLA filtered, float32) ---", flush=True)
    df_b = pd.read_parquet(qtl_dir / "primary_naive_b_3aqtl_hg38_qc.parquet")
    tab3_primary_b = evaluate_qtl_table_multi_pas(df_b, best_fcis, ap2, mode="wui")
    for lbl, k in [("CausalAPA-v2 f_cis", "causal_apa_v2_fcis"), ("Official APARENT2 ", "official_aparent2")]:
        m = tab3_primary_b[k]
        print(f"  [Primary Naive B n={m['n']}] {lbl}: Acc={m['acc']*100:5.1f}% (p={m['binom_p']:.2e}) rho={m['rho']:+.4f} (raw={m['raw_rho_no_flip']:+.4f}) | TopQ(n={m['topq_n']}) Acc={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}", flush=True)
    print(f"    McNemar (f_cis vs APARENT2): {tab3_primary_b['mcnemar_fcis_vs_ap2']}", flush=True)

    df_geuv = pd.read_parquet(qtl_dir / "geuvadis_lcl_qtd000113_3aqtl_hg38_qc.parquet")
    tab3b_geuv_lcl = evaluate_qtl_table_multi_pas(df_geuv, best_fcis, ap2, mode="tx_pas")
    for lbl, k in [("CausalAPA-v2 f_cis", "causal_apa_v2_fcis"), ("Official APARENT2 ", "official_aparent2")]:
        m = tab3b_geuv_lcl[k]
        print(f"  [EBV LCL GEUVADIS n={m['n']}] {lbl}: Acc={m['acc']*100:5.1f}% (p={m['binom_p']:.2e}) rho={m['rho']:+.4f} (raw={m['raw_rho_no_flip']:+.4f}) | TopQ(n={m['topq_n']}) Acc={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}", flush=True)
    print(f"    McNemar (f_cis vs APARENT2): {tab3b_geuv_lcl['mcnemar_fcis_vs_ap2']}", flush=True)

    # ------------------------------------------------------------------
    # TABLE 4: Zero-Shot Primary Human CD4+ T-Cell 3'aQTL Anchor (n=350, <=90bp)
    # + Supplementary Ig/HLA-filtered Full CD4+ T (n=543)
    # ------------------------------------------------------------------
    print("\n--- [TABLE 4] Zero-Shot Primary Human CD4+ T-Cell 3'aQTL Anchor (n=350, float32) ---", flush=True)
    df_t350 = pd.read_parquet(qtl_dir / "primary_cd4_t_3aqtl_hg38_n350.parquet")
    tab4_cd4_350 = evaluate_qtl_table_multi_pas(df_t350, best_fcis, ap2, mode="wui")
    for lbl, k in [("CausalAPA-v2 f_cis", "causal_apa_v2_fcis"), ("Official APARENT2 ", "official_aparent2")]:
        m = tab4_cd4_350[k]
        print(f"  [CD4+ T n={m['n']}] {lbl}: Acc={m['acc']*100:5.1f}% (p={m['binom_p']:.2e}) rho={m['rho']:+.4f} (raw={m['raw_rho_no_flip']:+.4f}) | TopQ(n={m['topq_n']}) Acc={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}", flush=True)
    print(f"    McNemar (f_cis vs APARENT2): {tab4_cd4_350['mcnemar_fcis_vs_ap2']}", flush=True)

    df_tfull = pd.read_parquet(qtl_dir / "primary_cd4_t_3aqtl_hg38_full_qc.parquet")
    tab4b_cd4_full = evaluate_qtl_table_multi_pas(df_tfull, best_fcis, ap2, mode="wui")
    for lbl, k in [("CausalAPA-v2 f_cis", "causal_apa_v2_fcis"), ("Official APARENT2 ", "official_aparent2")]:
        m = tab4b_cd4_full[k]
        print(f"  [CD4+ T Full-QC n={m['n']}] {lbl}: Acc={m['acc']*100:5.1f}% (p={m['binom_p']:.2e}) rho={m['rho']:+.4f} | TopQ(n={m['topq_n']}) Acc={m['topq_acc']*100:5.1f}% rho={m['topq_rho']:+.4f}", flush=True)

    # Hard Go/No-Go Gate 1 Decision Check
    g1_mpra_pass = (tab1["usage_pearson_r"] >= 0.90) or (tab1["logodds_pearson_r_all"] >= 0.90)
    g1_var_pass = (tab2["overall_all"]["fcis_pearson_r"] >= tab2["overall_all"]["ap2_pearson_r"] - 0.01)
    m_cd4 = tab4_cd4_350["causal_apa_v2_fcis"]
    g1_cd4_pass = (m_cd4["acc"] >= 0.570) and (m_cd4["topq_acc"] >= 0.690) and (m_cd4["topq_rho"] >= 0.42)
    gate1_verdict = {
        "gate1_mpra_r_ge_090": bool(g1_mpra_pass),
        "gate1_variant_match_aparent2": bool(g1_var_pass),
        "gate1_cd4_acc_ge_570": bool(m_cd4["acc"] >= 0.570),
        "gate1_cd4_topq_acc_ge_690": bool(m_cd4["topq_acc"] >= 0.690),
        "gate1_cd4_topq_rho_ge_042": bool(m_cd4["topq_rho"] >= 0.42),
        "ALL_HARD_GATES_PASSED": bool(g1_mpra_pass and g1_var_pass and g1_cd4_pass),
    }

    report = {
        "meta": {
            "model": "CausalAPA-v2 CisEncoder (f_cis)",
            "n_parameters": int(ck["n_parameters"]),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "train_amp": "bfloat16" if USE_BF16 else ("float16_gradscaler" if USE_FP16 else "float32"),
            "eval_dtype": "strict_float32",
            "epochs": EPOCHS,
            "best_epoch": int(ck["best_epoch"]),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "training_history": history,
        "table1_mpra_test_50k": tab1,
        "table2_measured_variants_21734": tab2,
        "table3_primary_naive_b_3aqtl": tab3_primary_b,
        "table3b_ebv_lcl_geuvadis_3aqtl": tab3b_geuv_lcl,
        "table4_primary_cd4t_n350_anchor": tab4_cd4_350,
        "table4b_primary_cd4t_full_qc": tab4b_cd4_full,
        "gate1_verdict": gate1_verdict,
    }
    res_json = out_dir / "phase1_gate1_results.json"
    res_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== [PHASE 1 GATE-1 VERDICT] {gate1_verdict} ===", flush=True)
    print(f"=== Saved results -> {res_json} & ckpt -> {best_ckpt_path} in {report['meta']['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
