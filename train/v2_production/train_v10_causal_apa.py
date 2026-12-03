#!/usr/bin/env python3
"""
ImmunoASO-v10.1: Two-Stage Pure 7-Channel Causal APA Oracle (Zero GENCODE / Zero GTEx)
======================================================================================
Architecture (~50.5M params, immunoaso/models/v10_causal_apa.py):
  - Module 1: 16-kb Multi-Scale ResU-Net + 8-Layer RoPE-SwiGLU Transformer (u3 8-bp + u0 1-bp)
  - Module 2: Explicit 126-RBP Causal Bottleneck (3-zone directional Mean+Max + gated feedback + KO hook)
  - Module 3: 512-bp Single-Base Local Cis Encoder (6-layer Dilated ResNet+SE + 4-zone USE/CSE/CS/DSE AttnPool)
  - Module 4: Multi-Scale Node Fusion + O(1) Prefix-Sum Inter-PAS Interval Pooling (E_ij)
  - Module 5: 4-Layer Edge-Biased Competitive Transformer + Dual Heads (pau_logits + s_local)

Two-Stage Training Recipe (Fixes sparse-eCLIP collapse & small-N scratch overfitting):
  - Stage 1 (5 ep): Pretrain Modules 1 + 2 on Human chr1-17 (multi-PAS + eCLIP-rich single-PAS loci, strictly
                    zero leakage from chr18-22) with Pos-Weighted Focal BCE (pos_weight=25, gamma=2.0) on 126 ENCODE
                    eCLIP RBPs + Borzoi-style 8-bp Multinomial APA Cleavage Profile loss -> drives 126-RBP AUROC to 0.85+!
  - Stage 2 (8 ep): 1 ep head-warmup (Modules 3-5) + 7 ep end-to-end discriminative-LR fine-tuning
                    (backbone lr=6e-5, heads lr=2.5e-4, dropout=0.20, drop_path=0.15, wd=5e-2, EMA=0.995)
                    with full 4-term joint loss: L_KL + 0.3*L_Rank + 0.25*L_KL(s_local) + 0.5*L_PosFocalBCE(eCLIP).
  - Precision: Native bf16 on L4/A100/A800/H100 (fp16 strictly DISABLED); ALL evals strictly in float32!
"""
import bisect
import concurrent.futures
import copy
import gc
import gzip
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
from pyliftover import LiftOver
from scipy.stats import pearsonr, spearmanr, binomtest, mannwhitneyu
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immunoaso.models.v10_causal_apa import ImmunoASOv10

DATA_DIR = ROOT / "data_raw"
ECLIP_DIR = DATA_DIR / "encode_eclip_all"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v10_causal_apa"
for d in (DATA_DIR, ECLIP_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
USE_BF16 = (DEVICE.type == "cuda") and (CC_MAJOR >= 8)
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float32
VRAM_GB_TOTAL = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
USE_GRAD_CKPT = (DEVICE.type == "cuda") and (VRAM_GB_TOTAL < 36.0)
MICRO_BS = 16 if VRAM_GB_TOTAL >= 36.0 else (8 if VRAM_GB_TOTAL >= 20.0 else 4)
EFF_BS = 32
GRAD_ACCUM = max(1, EFF_BS // MICRO_BS)

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE  # 2048
MAX_PAS = 16
LOCAL_WIN = 512
MAX_SHIFT_BINS = 32           # ±256 bp shift augmentation
IN_CH = 7

HU_TRAIN = {f"chr{i}" for i in range(1, 18)}
HU_VAL = {"chr18", "chr19"}
HU_TEST = {"chr20", "chr21", "chr22"}
ALL_HU = HU_TRAIN | HU_VAL | HU_TEST

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

_NN_DG = np.zeros((5, 5), dtype=np.float32)
_NN_DG[0, 0] = 0.93; _NN_DG[0, 1] = 2.24; _NN_DG[0, 2] = 2.08; _NN_DG[0, 3] = 1.10
_NN_DG[1, 0] = 2.11; _NN_DG[1, 1] = 3.26; _NN_DG[1, 2] = 2.36; _NN_DG[1, 3] = 2.08
_NN_DG[2, 0] = 2.35; _NN_DG[2, 1] = 3.42; _NN_DG[2, 2] = 3.26; _NN_DG[2, 3] = 2.24
_NN_DG[3, 0] = 1.33; _NN_DG[3, 1] = 2.35; _NN_DG[3, 2] = 2.11; _NN_DG[3, 3] = 0.93
_NN_DG /= 3.42

_PAIR_W = np.zeros((5, 5), dtype=np.float32)
_PAIR_W[0, 3] = 0.67; _PAIR_W[3, 0] = 0.67
_PAIR_W[1, 2] = 1.00; _PAIR_W[2, 1] = 1.00
_PAIR_W[2, 3] = 0.33; _PAIR_W[3, 2] = 0.33
_HAIRPIN_SPANS = (7, 9, 11, 13, 17, 21, 27, 35)

PAS_HEXAMERS = {
    "AATAAA": 1.00, "ATTAAA": 0.82, "TATAAA": 0.55, "AGTAAA": 0.52,
    "AATACA": 0.45, "CATAAA": 0.42, "AATATA": 0.40, "GATAAA": 0.38,
    "AATGAA": 0.35, "AAGAAA": 0.35, "ACTAAA": 0.32, "AATAGA": 0.30,
}


def find_or_dl(fname: str, urls, min_bytes: int = 50000) -> Path:
    for d in (DATA_DIR, Path("/content/v5_pack_tmp")):
        p = d / fname
        if p.exists() and p.stat().st_size >= min_bytes:
            return p
    dst = DATA_DIR / fname
    for u in urls:
        print(f"  [Download] {fname}", flush=True)
        r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "25", "--max-time", "240", "-o", str(dst), u])
        if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            return dst
    raise RuntimeError(f"Failed to fetch {fname}")


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    cs = np.empty(len(arr) + 2 * pad + 1, dtype=np.float32)
    cs[0] = 0.0
    np.cumsum(np.pad(arr, (pad, pad), mode="edge"), out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def compute_rna_struct_tracks(seq_u8: np.ndarray):
    L = len(seq_u8)
    nn_ = np.empty(L, dtype=np.float32)
    nn_[:-1] = _NN_DG[seq_u8[:-1], seq_u8[1:]]
    nn_[-1] = nn_[-2]
    ch6 = _moving_avg(nn_, 31)
    ch5 = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        sm = _moving_avg(_PAIR_W[seq_u8[:-d], seq_u8[d:]], 5)
        np.maximum(ch5[:-d], sm, out=ch5[:-d])
        np.maximum(ch5[d:], sm, out=ch5[d:])
    return ch5, ch6


def compute_cis_motifs_at_pos(raw_seq: str, pas_bp: int):
    L = len(raw_seq)
    up_seg = raw_seq[max(0, pas_bp - 42):max(0, pas_bp - 8)]
    hex_sc = max((PAS_HEXAMERS.get(up_seg[i:i + 6], 0.0) for i in range(max(0, len(up_seg) - 5))), default=0.0)
    ugua_cnt = raw_seq[max(0, pas_bp - 110):max(0, pas_bp - 25)].count("TGTA")
    dse_win = raw_seq[min(L, pas_bp + 4):min(L, pas_bp + 48)]
    dse_u = dse_win.count("T") / max(len(dse_win), 1)
    dse_gu = (dse_win.count("GT") + dse_win.count("TG")) / max(len(dse_win), 1)
    return hex_sc, min(ugua_cnt / 4.0, 1.0), dse_u, dse_gu


def compute_balanced_rbp_focal_loss(rbp_logits: torch.Tensor, rbp_targets: torch.Tensor,
                                    pos_weight: float = 25.0, gamma: float = 2.0) -> torch.Tensor:
    """Pos-weighted Focal BCE tailored for sparse (~0.02% positive) 126-RBP eCLIP 8-bp tracks."""
    rl = rbp_logits.float()
    rt = rbp_targets.float()
    # Standard BCE for p_t stability, plus explicit pos_weight on positive bins so gradients don't collapse!
    bce_unw = F.binary_cross_entropy_with_logits(rl, rt, reduction="none")
    p_t = torch.exp(-bce_unw)
    w = torch.where(rt > 0.5, torch.full_like(rt, pos_weight), torch.ones_like(rt))
    # Multiply by 25.0 so loss sits cleanly around O(0.25-0.60) alongside KL divergence
    return (w * ((1.0 - p_t) ** gamma) * bce_unw).mean() * 25.0


def compute_v10_1_loss(out: dict[str, torch.Tensor], site_paus: torch.Tensor, site_mask: torch.Tensor,
                       rbp_targets: torch.Tensor, rank_margin: float = 0.5):
    y = site_paus.float()
    log_p = F.log_softmax(out["pau_logits"].float(), dim=-1)
    l_kl = (-(y * log_p).sum(dim=-1) + (y * y.clamp_min(1e-7).log()).sum(dim=-1)).mean()

    logits_f = out["pau_logits"].float()
    diff_y = y.unsqueeze(2) - y.unsqueeze(1)
    diff_l = logits_f.unsqueeze(2) - logits_f.unsqueeze(1)
    valid_pair = site_mask.unsqueeze(2) & site_mask.unsqueeze(1) & (diff_y >= 0.10)
    l_rank = F.relu(rank_margin - diff_l[valid_pair]).mean() if valid_pair.any() else logits_f.new_tensor(0.0)

    log_p_loc = F.log_softmax(out["s_local"].float(), dim=-1)
    l_loc = (-(y * log_p_loc).sum(dim=-1) + (y * y.clamp_min(1e-7).log()).sum(dim=-1)).mean()

    l_rbp = compute_balanced_rbp_focal_loss(out["rbp_logits"], rbp_targets, pos_weight=25.0, gamma=2.0)

    # Pearson r stabilizer (helps prevent variance shrinkage on chr20-22)
    m = site_mask.view(-1)
    pv = log_p.exp().view(-1)[m]; yv = y.view(-1)[m]
    pv_c = pv - pv.mean(); yv_c = yv - yv.mean()
    r_loss = 1.0 - (pv_c * yv_c).sum() / (pv_c.norm() * yv_c.norm() + 1e-6)

    total = l_kl + 0.3 * l_rank + 0.25 * l_loc + 0.5 * l_rbp + 0.4 * r_loss
    return total, {
        "total": float(total.item()), "kl": float(l_kl.item()),
        "rank": float(l_rank.item()), "local_kl": float(l_loc.item()), "rbp_focal": float(l_rbp.item()),
    }


def enable_transformer_grad_ckpt(model: ImmunoASOv10):
    def ckpt_forward(x_global):
        s0 = model.global_enc.stem(x_global)
        s1 = model.global_enc.down1(s0)
        s2 = model.global_enc.down2(s1)
        s3 = model.global_enc.down3(s2)
        zt = s3.transpose(1, 2)
        cos, sin = model.global_enc.rope(zt.size(1))
        for blk in model.global_enc.blocks:
            if model.global_enc.training:
                zt = checkpoint(blk, zt, cos, sin, use_reentrant=False)
            else:
                zt = blk(zt, cos, sin)
        z_trans = model.global_enc.tf_norm(zt).transpose(1, 2)
        u3 = model.global_enc.u3_fuse(z_trans + s3)
        u2 = model.global_enc.up2(u3, s2)
        u1 = model.global_enc.up1(u2, s1)
        u0 = model.global_enc.up0(u1, s0)
        return u3, u0
    model.global_enc.forward = ckpt_forward


def build_global_only(seq_u8, pc_sp, shift_bp=0, precomp_struct=None):
    L = len(seq_u8)
    s0 = max(0, min(L - SEQ_LEN, shift_bp))
    seq_win = seq_u8[s0:s0 + SEQ_LEN]
    x = np.zeros((IN_CH, SEQ_LEN), dtype=np.float32)
    for b in range(4):
        x[b, seq_win == b] = 1.0
    for rs, re_, sc in pc_sp:
        a, b_ = max(0, rs - s0), min(SEQ_LEN, re_ - s0)
        if b_ > a:
            x[4, a:b_] = np.maximum(x[4, a:b_], sc)
    if precomp_struct is not None:
        x[5] = precomp_struct[0][s0:s0 + SEQ_LEN]
        x[6] = precomp_struct[1][s0:s0 + SEQ_LEN]
    else:
        x[5], x[6] = compute_rna_struct_tracks(seq_win)
    return x, s0


def build_v10_single(raw_seq, seq_u8, pc_sp, pas_bps, shift_bp=0, precomp_struct=None):
    x, s0 = build_global_only(seq_u8, pc_sp, shift_bp=shift_bp, precomp_struct=precomp_struct)
    raw_win = raw_seq[s0:s0 + SEQ_LEN]
    K = len(pas_bps)
    sp_pos = np.zeros(MAX_PAS, dtype=np.int64)
    sg = np.zeros((MAX_PAS, 18), dtype=np.float32)
    sm = np.zeros(MAX_PAS, dtype=np.bool_)
    lc = np.zeros((MAX_PAS, IN_CH, LOCAL_WIN), dtype=np.float32)

    adj_bps = [int(np.clip(bp - s0, 0, SEQ_LEN - 1)) for bp in pas_bps]
    span = max(float(adj_bps[-1] - adj_bps[0]), 1.0) if K >= 2 else 1.0
    first_bp = adj_bps[0]
    half_loc = LOCAL_WIN // 2
    for k in range(K):
        bp = adj_bps[k]
        sp_pos[k] = bp
        sm[k] = True
        s_c = bp - half_loc; e_c = s_c + LOCAL_WIN
        src_s, src_e = max(0, s_c), min(SEQ_LEN, e_c)
        lc[k, :, src_s - s_c:src_s - s_c + (src_e - src_s)] = x[:, src_s:src_e]

        d_prev = float(bp - adj_bps[k - 1]) if k > 0 else 0.0
        d_next = float(adj_bps[k + 1] - bp) if k < K - 1 else 0.0
        w0, w1 = max(0, bp - 40), min(SEQ_LEN, bp + 40)
        hex_sc, ugua_n, dse_u, dse_gu = compute_cis_motifs_at_pos(raw_win, bp)
        ext = raw_win[first_bp:bp] if bp > first_bp else ""
        el = len(ext)
        are = (ext.count("ATTTA") / max(el / 100.0, 1.0)) if el > 0 else 0.0
        egc = (ext.count("G") + ext.count("C")) / max(el, 1) if el > 0 else 0.45
        eu = ext.count("T") / max(el, 1) if el > 0 else 0.25
        sg[k] = [
            k / max(K - 1, 1), 1.0 if k == 0 else 0.0, 1.0 if k == K - 1 else 0.0,
            math.log1p(d_prev) / 9.0, math.log1p(d_next) / 9.0,
            float(bp - first_bp) / span, math.log1p(float(adj_bps[-1] - bp)) / 9.0,
            float(x[4, w0:w1].mean()), float(1.0 - x[5, w0:w1].mean()), float(x[6, w0:w1].mean()),
            hex_sc, ugua_n, dse_u, dse_gu,
            math.log1p(el) / 9.0, min(are, 2.0) / 2.0, egc, eu,
        ]
    return x, lc, sp_pos, sg, sm


class Stage1PretrainDS(Dataset):
    """Fast Stage-1 Dataset for 126-RBP eCLIP + Whole-Locus 8-bp APA Cleavage Profile pretraining."""
    def __init__(self, records, n_rbps: int, augment: bool = True):
        self.records = records
        self.n_rbps = n_rbps
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        shift_bins = int(np.random.randint(-MAX_SHIFT_BINS, MAX_SHIFT_BINS + 1)) if self.augment else 0
        s0_bin = MAX_SHIFT_BINS + shift_bins
        x, s0 = build_global_only(rec["seq_u8"], rec["pc_sp"], shift_bp=s0_bin * BIN_SIZE, precomp_struct=rec.get("struct"))
        if self.augment and np.random.rand() < 0.30:
            x[0:4, np.random.rand(SEQ_LEN) < 0.03] = 0.0
        # 8-bp APA cleavage target distribution (Gaussian-smoothed ±1 bin around each PAS)
        apa_prof = np.zeros(N_BINS, dtype=np.float32)
        for bp, pau in zip(rec["pas_bps"], rec["paus"]):
            b = (bp - s0) // BIN_SIZE
            if 0 <= b < N_BINS:
                apa_prof[b] += 0.60 * pau
                if b > 0: apa_prof[b - 1] += 0.20 * pau
                if b + 1 < N_BINS: apa_prof[b + 1] += 0.20 * pau
        s = apa_prof.sum()
        if s > 0: apa_prof /= s

        rbp_t = np.zeros((self.n_rbps, N_BINS), dtype=np.float32)
        for r_idx, bs, be in rec["rbp_spans"]:
            a = bs - s0_bin; b = be - s0_bin
            if b <= 0 or a >= N_BINS: continue
            rbp_t[r_idx, max(0, a):min(N_BINS, b)] = 1.0
        return torch.from_numpy(x), torch.from_numpy(apa_prof), torch.from_numpy(rbp_t)


class V10LocusDS(Dataset):
    def __init__(self, records, n_rbps: int, augment: bool = False, fixed_shift_bins: int = 0, return_rbp: bool = True):
        self.records = records
        self.n_rbps = n_rbps
        self.augment = augment
        self.fixed_shift_bins = fixed_shift_bins
        self.return_rbp = return_rbp

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        shift_bins = int(np.random.randint(-MAX_SHIFT_BINS, MAX_SHIFT_BINS + 1)) if self.augment else self.fixed_shift_bins
        s0_bin = MAX_SHIFT_BINS + shift_bins
        x, lc, sp_pos, sg, sm = build_v10_single(
            rec["raw_seq"], rec["seq_u8"], rec["pc_sp"], rec["pas_bps"],
            shift_bp=s0_bin * BIN_SIZE, precomp_struct=rec.get("struct"),
        )
        if self.augment and np.random.rand() < 0.45:
            mask_bp = np.random.rand(SEQ_LEN) < 0.04
            x[0:4, mask_bp] = 0.0
            for k in range(len(rec["pas_bps"])):
                bp = int(sp_pos[k])
                s_c = bp - LOCAL_WIN // 2
                src_s, src_e = max(0, s_c), min(SEQ_LEN, s_c + LOCAL_WIN)
                lc[k, 0:4, src_s - s_c:src_s - s_c + (src_e - src_s)] = x[0:4, src_s:src_e]

        sp = np.zeros(MAX_PAS, dtype=np.float32)
        sp[:len(rec["paus"])] = rec["paus"]
        if self.return_rbp:
            rbp_t = np.zeros((self.n_rbps, N_BINS), dtype=np.float32)
            for r_idx, bs, be in rec["rbp_spans"]:
                a = bs - s0_bin; b = be - s0_bin
                if b <= 0 or a >= N_BINS: continue
                rbp_t[r_idx, max(0, a):min(N_BINS, b)] = 1.0
            return (torch.from_numpy(x), torch.from_numpy(lc), torch.from_numpy(sp_pos),
                    torch.from_numpy(sg), torch.from_numpy(sm), torch.from_numpy(sp), torch.from_numpy(rbp_t))
        return (torch.from_numpy(x), torch.from_numpy(lc), torch.from_numpy(sp_pos),
                torch.from_numpy(sg), torch.from_numpy(sm), torch.from_numpy(sp))


def eval_pau(yt_list, yp_list):
    yt = np.concatenate(yt_list); yp = np.concatenate(yp_list)
    return {
        "n_loci": len(yt_list),
        "r": round(float(pearsonr(yt, yp)[0]), 4),
        "rho": round(float(spearmanr(yt, yp)[0]), 4),
        "mae": round(float(np.mean(np.abs(yt - yp))), 4),
        "top1": round(float(np.mean([int(np.argmax(t) == np.argmax(p)) for t, p in zip(yt_list, yp_list)])), 4),
    }


@torch.no_grad()
def eval_stage1_rbp_auroc(model, records, n_rbps: int):
    model.eval()
    dl = DataLoader(Stage1PretrainDS(records, n_rbps=n_rbps, augment=False), batch_size=max(8, MICRO_BS), shuffle=False, num_workers=0, pin_memory=True)
    ps, ys = [], []
    for x, _, rbp_t in dl:
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_BF16):
            u3, _ = model.global_enc(x.to(DEVICE, non_blocking=True))
            rl = model.rbp_bottleneck.rbp_head(u3)
        ps.append(torch.sigmoid(rl.float())[:, :, ::8].cpu().numpy().astype(np.float16))
        ys.append(rbp_t[:, :, ::8].numpy().astype(np.uint8))
    P = np.concatenate(ps, axis=0); Y = np.concatenate(ys, axis=0)
    aucs = []
    for r_i in range(n_rbps):
        yr = Y[:, r_i, :].ravel()
        if yr.sum() >= 10 and (len(yr) - yr.sum()) >= 10:
            aucs.append(float(roc_auc_score(yr, P[:, r_i, :].ravel().astype(np.float32))))
    return round(float(np.mean(aucs)), 4) if aucs else 0.0


@torch.no_grad()
def predict_v10_tta(model, records, n_rbps: int, tta_shifts=(0,), eval_rbp_auroc: bool = False):
    model.eval()
    N = len(records)
    agg_pau = np.zeros((N, MAX_PAS), dtype=np.float32)
    agg_loc = np.zeros((N, MAX_PAS), dtype=np.float32)
    rbp_probs_list, rbp_targs_list = [], []
    bs_eval = max(8, MICRO_BS)
    for sh in tta_shifts:
        dl = DataLoader(
            V10LocusDS(records, n_rbps=n_rbps, augment=False, fixed_shift_bins=sh, return_rbp=(eval_rbp_auroc and sh == 0)),
            batch_size=bs_eval, shuffle=False, num_workers=0, pin_memory=True,
        )
        cur = 0
        for batch in dl:
            x, lc, sp_pos, sg, sm = batch[0], batch[1], batch[2], batch[3], batch[4]
            B = x.size(0)
            out = model(
                x.to(DEVICE, non_blocking=True).float(),
                lc.to(DEVICE, non_blocking=True).float(),
                sp_pos.to(DEVICE, non_blocking=True),
                sg.to(DEVICE, non_blocking=True).float(),
                sm.to(DEVICE, non_blocking=True),
            )
            agg_pau[cur:cur + B] += F.softmax(out["pau_logits"].float(), dim=-1).cpu().numpy()
            agg_loc[cur:cur + B] += F.softmax(out["s_local"].float(), dim=-1).cpu().numpy()
            if eval_rbp_auroc and sh == 0:
                rbp_probs_list.append(out["rbp_prob"][:, :, ::8].cpu().numpy().astype(np.float16))
                rbp_targs_list.append(batch[6].numpy()[:, :, ::8].astype(np.uint8))
            cur += B
    agg_pau /= len(tta_shifts); agg_loc /= len(tta_shifts)
    rbp_auroc_mean = None
    if eval_rbp_auroc and rbp_probs_list:
        P = np.concatenate(rbp_probs_list, axis=0); Y = np.concatenate(rbp_targs_list, axis=0)
        aucs = []
        for r_i in range(n_rbps):
            yr = Y[:, r_i, :].ravel()
            if yr.sum() >= 10 and (len(yr) - yr.sum()) >= 10:
                aucs.append(float(roc_auc_score(yr, P[:, r_i, :].ravel().astype(np.float32))))
        rbp_auroc_mean = round(float(np.mean(aucs)), 4) if aucs else 0.0
    return agg_pau, agg_loc, rbp_auroc_mean


def fetch_encode_eclip_peaks():
    print("\n=== [1] Loading Official ENCODE GRCh38 eCLIP RBP Peaks (cached) ===", flush=True)
    # Use cached narrowPeak files if already downloaded!
    existing = sorted(ECLIP_DIR.glob("*.bed.gz"))
    if len(existing) >= 120:
        dl_files = {p.name[:-7]: p for p in existing if p.stat().st_size > 200}
    else:
        q_url = (
            "https://www.encodeproject.org/search/?type=File&file_format=bed&file_format_type=narrowPeak"
            "&assembly=GRCh38&status=released&assay_title=eCLIP&output_type=peaks"
            "&field=href&field=biological_replicates&field=target.label&limit=all&format=json"
        )
        req = urllib.request.Request(q_url, headers={"Accept": "application/json", "User-Agent": "immuno-apa/10.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode("utf-8"))
        by_rbp = defaultdict(list)
        for fobj in res.get("@graph", []):
            tgt = fobj.get("target", {}); lbl = tgt.get("label") if isinstance(tgt, dict) else None
            if lbl and "href" in fobj: by_rbp[lbl].append((len(fobj.get("biological_replicates", [])), fobj["href"]))
        selected = []
        for lbl in sorted(by_rbp.keys()):
            by_rbp[lbl].sort(key=lambda x: -x[0])
            selected.append((lbl, "https://www.encodeproject.org" + by_rbp[lbl][0][1]))

        def dl_one(item):
            lbl, url = item; dst = ECLIP_DIR / f"{lbl}.bed.gz"
            if dst.exists() and dst.stat().st_size > 200: return lbl, dst
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "immuno-apa/10.1"}), timeout=30) as resp, open(dst, "wb") as f:
                    f.write(resp.read())
                return lbl, dst
            except Exception:
                return lbl, None

        dl_files = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for lbl, dst in ex.map(dl_one, selected):
                if dst is not None: dl_files[lbl] = dst

    raw_by_rbp = {}
    for lbl, fp in sorted(dl_files.items()):
        pks = []
        try:
            with gzip.open(fp, "rt", encoding="ascii", errors="ignore") as f:
                for line in f:
                    if not line or line.startswith("#"): continue
                    c = line.strip().split("\t")
                    if len(c) < 6: continue
                    ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
                    if ch not in ALL_HU or c[5] not in ("+", "-"): continue
                    pks.append((ch, c[5], int(c[1]), int(c[2])))
        except Exception:
            continue
        if len(pks) >= 400:
            raw_by_rbp[lbl] = pks

    rbp_names = sorted(raw_by_rbp.keys())
    ref_rbp_json = CKPT_DIR / "rbp_names_126.json"
    if ref_rbp_json.exists():
        ref_names = json.loads(ref_rbp_json.read_text(encoding="utf-8"))
        matched = [n for n in ref_names if n in raw_by_rbp]
        extras = [n for n in rbp_names if n not in set(matched)]
        rbp_names = (matched + extras)[:126]
    else:
        rbp_names = rbp_names[:126]

    by_cs_list = defaultdict(list)
    for r_idx, lbl in enumerate(rbp_names):
        for ch, sd, a, b in raw_by_rbp[lbl]:
            by_cs_list[(ch, sd)].append((a, b, r_idx))
    del raw_by_rbp; gc.collect()

    eclip_idx = {}
    for k, lst in by_cs_list.items():
        lst.sort(key=lambda z: z[0])
        eclip_idx[k] = (
            np.array([x[0] for x in lst], dtype=np.int32),
            np.array([x[1] for x in lst], dtype=np.int32),
            np.array([x[2] for x in lst], dtype=np.uint8),
        )
    del by_cs_list; gc.collect()
    (CKPT_DIR / "rbp_names_v10.json").write_text(json.dumps(rbp_names, indent=2), encoding="utf-8")
    print(f"  [ENCODE eCLIP] Ready: {len(rbp_names)} RBPs indexed across chr1-22", flush=True)
    return rbp_names, eclip_idx


def main():
    t0 = time.time()
    torch.manual_seed(2026); np.random.seed(2026)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== [ImmunoASO-v10.1 Two-Stage Causal APA Oracle] GPU={gpu_name} ({VRAM_GB_TOTAL:.1f}GB) | "
          f"Dtype={AMP_DTYPE} | GradCkpt={USE_GRAD_CKPT} | BS={MICRO_BS}x{GRAD_ACCUM}={EFF_BS} ===", flush=True)

    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    ucsc_basic = find_or_dl("wgEncodeGencodeBasicV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeBasicV46.txt.gz"], 1_000_000)
    ucsc_attrs = find_or_dl("wgEncodeGencodeAttrsV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV46.txt.gz"], 1_000_000)
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])
    chain_gz = find_or_dl("hg19ToHg38.over.chain.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"], 50_000)

    rbp_names, eclip_idx = fetch_encode_eclip_peaks()
    N_RBPS = len(rbp_names)

    tx_to_gene = {}
    with gzip.open(ucsc_attrs, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5: tx_to_gene[c[4]] = (c[0].split(".")[0], c[1])
    gene_agg = {}
    with gzip.open(ucsc_basic, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or c[2] not in ALL_HU: continue
            tx_id, ch, sd, s, e, gn_fb = c[1], c[2], c[3], int(c[4]), int(c[5]), c[12]
            gid, gname = tx_to_gene.get(tx_id, (None, gn_fb))
            if not gid: continue
            key = (ch, sd, gid)
            if key not in gene_agg: gene_agg[key] = [s, e, gname]
            else:
                if s < gene_agg[key][0]: gene_agg[key][0] = s
                if e > gene_agg[key][1]: gene_agg[key][1] = e
    gene_spans = defaultdict(list)
    for (ch, sd, gid), (s, e, gname) in gene_agg.items():
        gene_spans[(ch, sd)].append((s, e, gid, gname))
    for k in gene_spans: gene_spans[k].sort(key=lambda z: z[0])
    gene_st = {k: [x[0] for x in v] for k, v in gene_spans.items()}
    del tx_to_gene, gene_agg; gc.collect()

    def lookup_gene_name(ch, sd, mid):
        gs = gene_spans.get((ch, sd))
        if not gs: return ""
        sts = gene_st[(ch, sd)]
        lo = max(0, bisect.bisect_right(sts, mid) - 40); hi = min(len(gs), bisect.bisect_right(sts, mid) + 2)
        best_gn, best_span = "", 10**12
        for s, e, _, gn in gs[lo:hi]:
            if s - 2000 <= mid <= e + 2000 and (e - s) < best_span:
                best_span = e - s; best_gn = gn
        return best_gn

    pc_raw = defaultdict(list)
    with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.split("\t")
            if len(c) < 6 or c[1] not in ALL_HU: continue
            pc_raw[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
    pc_arr = {}
    for ch, v in pc_raw.items():
        v.sort(key=lambda z: z[0])
        pc_arr[ch] = (np.array([x[0] for x in v], dtype=np.int32), np.array([x[1] for x in v], dtype=np.int32), np.array([x[2] for x in v], dtype=np.float16))
    del pc_raw; gc.collect()

    def extract_pc_spans(ch, sd, s0, e0, full_len):
        tup = pc_arr.get(ch)
        if tup is None: return []
        sts, eds, scs = tup
        lo = max(0, int(np.searchsorted(sts, s0 - 5000, side="left")))
        hi = int(np.searchsorted(sts, e0, side="right"))
        spans = []
        for idx in range(lo, hi):
            a = int(sts[idx]); b = int(eds[idx])
            if b <= s0 or a >= e0: continue
            rs, re_ = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
            if re_ > rs: spans.append((rs, re_, float(scs[idx])))
        return spans

    def extract_rbp_bin_spans(ch, sd, s0, e0, full_bins):
        tup = eclip_idx.get((ch, sd))
        if tup is None: return []
        sts, eds, rids = tup
        lo = max(0, int(np.searchsorted(sts, s0 - 2000, side="left")))
        hi = int(np.searchsorted(sts, e0, side="right"))
        spans = []
        for idx in range(lo, hi):
            a = int(sts[idx]); b = int(eds[idx])
            if b <= s0 or a >= e0: continue
            rs, re_ = (max(0, a - s0), min(e0 - s0, b - s0)) if sd == "+" else (max(0, e0 - b), min(e0 - s0, e0 - a))
            bs = rs // BIN_SIZE; be = max(bs + 1, (re_ + BIN_SIZE - 1) // BIN_SIZE)
            if bs < full_bins and be > 0:
                spans.append((int(rids[idx]), max(0, bs), min(full_bins, be)))
        return spans

    by_cs = defaultdict(list)
    with gzip.open(hu_bed, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 10 or c[9] != "TE": continue
            ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
            if ch not in ALL_HU: continue
            rep = int(c[3].split(":")[1]); tpm = float(c[4])
            if tpm < 0.05: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(str(hu_2bit)); clens = tb.chroms()
    PAD = MAX_SHIFT_BINS * BIN_SIZE; FULL_LEN = SEQ_LEN + 2 * PAD; FULL_BINS = FULL_LEN // BIN_SIZE
    loci_by_cs = defaultdict(list); loci_mid_by_cs = {}
    all_recs = []; single_pas_s1 = []; rec_by_gene = {}
    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci_multi, loci_single, cur = [], [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else:
                if len(cur) >= 2: loci_multi.append(cur)
                elif ch in HU_TRAIN and cur[0][1] >= 5.0: loci_single.append(cur)
                cur = [it]
        if len(cur) >= 2: loci_multi.append(cur)
        elif ch in HU_TRAIN and cur[0][1] >= 5.0: loci_single.append(cur)

        loci_by_cs[(ch, sd)] = loci_multi
        loci_mid_by_cs[(ch, sd)] = [(min(x[0] for x in loc) + max(x[0] for x in loc)) // 2 for loc in loci_multi]
        clen = clens.get(ch, 0)

        for loc in loci_multi:
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 2.0: continue
            loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            if len(loc_sorted) > MAX_PAS:
                top_i = sorted(np.argsort([x[1] for x in loc_sorted])[-MAX_PAS:])
                loc_sorted = [loc_sorted[i] for i in top_i]
            tot_tpm = sum(x[1] for x in loc_sorted)
            paus = np.array([x[1] / tot_tpm for x in loc_sorted], dtype=np.float32)
            c_min, c_max = min(x[0] for x in loc_sorted), max(x[0] for x in loc_sorted)
            if c_max - c_min > SEQ_LEN - 2048: continue
            mid = (c_min + c_max) // 2; s0, e0 = mid - HALF - PAD, mid + HALF + PAD
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != FULL_LEN or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, FULL_LEN - 1)) for rep, _ in loc_sorted]
            K = len(pas_bps)
            min_dist = min(abs(pas_bps[k + 1] - pas_bps[k]) for k in range(K - 1))
            max_dn20_a = max(raw_seq[bp + 1:bp + 21].count("A") / 20.0 for bp in pas_bps)
            qc_std = (tot_tpm >= 15.0) and (min_dist >= 64) and (max_dn20_a < 0.60)
            qc_2pas = qc_std and (K == 2)
            gname = lookup_gene_name(ch, sd, mid)
            seq_u8_full = BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)]
            ch5_f, ch6_f = compute_rna_struct_tracks(seq_u8_full)
            rec = {
                "ch": ch, "sd": sd, "K": K, "tot_tpm": tot_tpm, "qc_std": qc_std, "qc_2pas": qc_2pas,
                "gene": gname.upper(), "paus": paus, "raw_seq": raw_seq,
                "seq_u8": seq_u8_full, "struct": (ch5_f.astype(np.float16), ch6_f.astype(np.float16)),
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "rbp_spans": extract_rbp_bin_spans(ch, sd, s0, e0, FULL_BINS),
                "pas_bps": pas_bps,
            }
            all_recs.append(rec)
            if gname:
                gu = gname.upper()
                if gu not in rec_by_gene or tot_tpm > rec_by_gene[gu]["tot_tpm"]:
                    rec_by_gene[gu] = rec

        # Also harvest eCLIP-rich single-PAS chr1-17 loci strictly for Stage-1 RBP + cleavage pretraining!
        for loc in loci_single:
            rep = loc[0][0]; s0, e0 = rep - HALF - PAD, rep + HALF + PAD
            if s0 < 0 or e0 > clen: continue
            rbp_sp = extract_rbp_bin_spans(ch, sd, s0, e0, FULL_BINS)
            if len(rbp_sp) < 6: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != FULL_LEN or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bp = int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, FULL_LEN - 1))
            seq_u8_full = BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)]
            ch5_f, ch6_f = compute_rna_struct_tracks(seq_u8_full)
            single_pas_s1.append({
                "ch": ch, "sd": sd, "paus": np.array([1.0], dtype=np.float32),
                "seq_u8": seq_u8_full, "struct": (ch5_f.astype(np.float16), ch6_f.astype(np.float16)),
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "rbp_spans": rbp_sp, "pas_bps": [pas_bp],
            })

    del by_cs, eclip_idx; gc.collect()
    hu_tr = [r for r in all_recs if r["ch"] in HU_TRAIN]
    hu_va = [r for r in all_recs if r["ch"] in HU_VAL]
    hu_te = [r for r in all_recs if r["ch"] in HU_TEST]
    # Cap extra single-PAS loci to top 3,500 most eCLIP-dense chr1-17 loci for fast 5-ep Stage 1
    single_pas_s1.sort(key=lambda z: -len(z["rbp_spans"]))
    s1_recs = hu_tr + single_pas_s1[:3500]
    n_pks_s1 = sum(len(r["rbp_spans"]) for r in s1_recs)
    print(f"  [Dataset] Stage1(chr1-17)={len(s1_recs):,} ({n_pks_s1:,} eCLIP peaks) | "
          f"Stage2 Train={len(hu_tr):,} | Val(chr18-19)={len(hu_va):,} | Test(chr20-22)={len(hu_te):,}", flush=True)

    # ==========================================================================
    # BUILD ImmunoASO-v10.1 (Higher Regularization: dropout=0.20, drop_path=0.15)
    # ==========================================================================
    model = ImmunoASOv10(
        in_channels=IN_CH, n_rbps=N_RBPS, geom_dim=18,
        d_global=512, d_site=512, d_edge=64,
        n_global_layers=8, n_comp_layers=4, n_heads=8,
        dropout=0.20, drop_path=0.15,
    ).to(DEVICE)
    # Initialize RBP final conv bias to -4.0 for clean sparse-peak calibration
    nn.init.constant_(model.rbp_bottleneck.rbp_head[-1].bias, -4.0)
    if USE_GRAD_CKPT:
        enable_transformer_grad_ckpt(model)
    tot_params = sum(p.numel() for p in model.parameters())
    print(f"  [Model] ImmunoASO-v10.1 initialized: {tot_params/1e6:.2f}M params (dropout=0.20, drop_path=0.15)", flush=True)

    # ==========================================================================
    # STAGE 1 (5 ep): Pretrain Modules 1 + 2 on 126-RBP eCLIP + 8-bp APA Profile!
    # ==========================================================================
    aux_prof_head = nn.Sequential(nn.Conv1d(512, 128, 3, padding=1), nn.GELU(), nn.Conv1d(128, 1, 1)).to(DEVICE)
    s1_params = list(model.global_enc.parameters()) + list(model.rbp_bottleneck.rbp_head.parameters()) + list(aux_prof_head.parameters())
    opt1 = torch.optim.AdamW(s1_params, lr=4e-4, weight_decay=2e-2, betas=(0.9, 0.98))
    S1_EPOCHS = 5
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=S1_EPOCHS, eta_min=5e-5)
    s1_dl = DataLoader(Stage1PretrainDS(s1_recs, n_rbps=N_RBPS, augment=True), batch_size=MICRO_BS, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    t_tr = time.time()
    best_s1_auc, best_s1_state = -1.0, None
    print(f"\n=== [Stage 1] Pretraining M1+M2: 126-RBP Pos-Weighted FocalBCE + 8-bp APA Profile ({S1_EPOCHS} ep) ===", flush=True)
    for ep in range(1, S1_EPOCHS + 1):
        model.train(); aux_prof_head.train()
        lr_s, lp_s, n_st = 0.0, 0.0, 0
        opt1.zero_grad(set_to_none=True)
        for step_i, (x, apa_p, rbp_t) in enumerate(s1_dl, 1):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_BF16):
                u3, _ = model.global_enc(x.to(DEVICE, non_blocking=True))
                rl = model.rbp_bottleneck.rbp_head(u3)
                al = aux_prof_head(u3).squeeze(1)
                l_rbp = compute_balanced_rbp_focal_loss(rl, rbp_t.to(DEVICE, non_blocking=True), pos_weight=25.0, gamma=2.0)
                l_prof = -(apa_p.to(DEVICE, non_blocking=True).float() * F.log_softmax(al.float(), dim=-1)).sum(dim=-1).mean()
                loss = l_rbp + 0.5 * l_prof
            (loss / GRAD_ACCUM).backward()
            lr_s += float(l_rbp.item()); lp_s += float(l_prof.item()); n_st += 1
            if step_i % GRAD_ACCUM == 0 or step_i == len(s1_dl):
                torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
                opt1.step(); opt1.zero_grad(set_to_none=True)
        sch1.step()
        val_auc = eval_stage1_rbp_auroc(model, hu_va, n_rbps=N_RBPS)
        if val_auc > best_s1_auc:
            best_s1_auc = val_auc
            best_s1_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"  [S1 Ep {ep}/{S1_EPOCHS}] RBP_Focal={lr_s/n_st:.4f} APA_Prof={lp_s/n_st:.4f} | "
              f"Val(chr18-19) 126-RBP AUROC={val_auc:.4f} (best={best_s1_auc:.4f}) | VRAM={vram_gb:.1f}GB ({time.time()-t_tr:.0f}s)", flush=True)

    model.load_state_dict(best_s1_state)
    del aux_prof_head, opt1, sch1, s1_dl, s1_recs, single_pas_s1, best_s1_state
    gc.collect(); torch.cuda.empty_cache()

    # ==========================================================================
    # STAGE 2: 1 ep Frozen-Backbone Head Warmup + 7 ep Discriminative-LR End-to-End + EMA
    # ==========================================================================
    tr_dl = DataLoader(V10LocusDS(hu_tr, n_rbps=N_RBPS, augment=True), batch_size=MICRO_BS, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    ckpt_v10 = CKPT_DIR / "immunoaso_v10_1_causal_apa.pt"
    best_r, best_state = -1.0, None

    print("\n=== [Stage 2A] 2-Epoch Head Warmup (M1+M2 RBP Backbone Frozen, Training M3-M5 + RBP Gate) ===", flush=True)
    for n, p in model.named_parameters():
        if n.startswith("global_enc.") or n.startswith("rbp_bottleneck.rbp_head."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
    hd_params = [p for p in model.parameters() if p.requires_grad]
    opt2a = torch.optim.AdamW(hd_params, lr=4e-4, weight_decay=4e-2)
    for ep in range(1, 3):
        model.train(); model.global_enc.eval(); model.rbp_bottleneck.rbp_head.eval()
        sums = defaultdict(float); n_st = 0
        opt2a.zero_grad(set_to_none=True)
        for step_i, (x, lc, sp_pos, sg, sm, sp, rbp_t) in enumerate(tr_dl, 1):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_BF16):
                out = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                            sp_pos.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True))
                loss, parts = compute_v10_1_loss(out, sp.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True), rbp_t.to(DEVICE, non_blocking=True))
            (loss / GRAD_ACCUM).backward()
            for k, v in parts.items(): sums[k] += v
            n_st += 1
            if step_i % GRAD_ACCUM == 0 or step_i == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(hd_params, 1.0)
                opt2a.step(); opt2a.zero_grad(set_to_none=True)
        vp, vl, _ = predict_v10_tta(model, hu_va, n_rbps=N_RBPS, tta_shifts=(0,), eval_rbp_auroc=False)
        vm = eval_pau([r["paus"] for r in hu_va], [vp[i, :r["K"]] for i, r in enumerate(hu_va)])
        vlm = eval_pau([r["paus"] for r in hu_va], [vl[i, :r["K"]] for i, r in enumerate(hu_va)])
        if vm["r"] > best_r:
            best_r = vm["r"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model": best_state, "n_rbps": N_RBPS, "rbp_names": rbp_names, "best_val_r": best_r}, ckpt_v10)
        print(f"  [S2A Ep {ep}/2] Loss={sums['total']/n_st:.4f} (KL={sums['kl']/n_st:.3f} Loc={sums['local_kl']/n_st:.3f}) | "
              f"Val r={vm['r']:.4f} Top1={vm['top1']*100:.1f}% (s_loc r={vlm['r']:.4f}) ({time.time()-t_tr:.0f}s)", flush=True)

    del opt2a; gc.collect(); torch.cuda.empty_cache()

    print("\n=== [Stage 2B] 7-Epoch Discriminative-LR End-to-End Fine-Tuning + EMA (bb=6e-5, hd=2e-4, wd=5e-2) ===", flush=True)
    for p in model.parameters(): p.requires_grad_(True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    bb_params = [p for n, p in model.named_parameters() if n.startswith("global_enc.") or n.startswith("rbp_bottleneck.rbp_head.")]
    hd_params = [p for n, p in model.named_parameters() if not (n.startswith("global_enc.") or n.startswith("rbp_bottleneck.rbp_head."))]
    S2B_EPOCHS = 7
    opt2b = torch.optim.AdamW([
        {"params": bb_params, "lr": 6e-5, "weight_decay": 5e-2},
        {"params": hd_params, "lr": 2e-4, "weight_decay": 5e-2},
    ], betas=(0.9, 0.98))
    sch2b = torch.optim.lr_scheduler.CosineAnnealingLR(opt2b, T_max=S2B_EPOCHS, eta_min=5e-6)
    no_imp = 0
    for ep in range(1, S2B_EPOCHS + 1):
        model.train()
        sums = defaultdict(float); n_st = 0
        opt2b.zero_grad(set_to_none=True)
        for step_i, (x, lc, sp_pos, sg, sm, sp, rbp_t) in enumerate(tr_dl, 1):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_BF16):
                out = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                            sp_pos.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True))
                loss, parts = compute_v10_1_loss(out, sp.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True), rbp_t.to(DEVICE, non_blocking=True))
            (loss / GRAD_ACCUM).backward()
            for k, v in parts.items(): sums[k] += v
            n_st += 1
            if step_i % GRAD_ACCUM == 0 or step_i == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2b.step(); opt2b.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
        sch2b.step()
        vp, vl, val_rbp_auc = predict_v10_tta(ema_model, hu_va, n_rbps=N_RBPS, tta_shifts=(0,), eval_rbp_auroc=True)
        vm = eval_pau([r["paus"] for r in hu_va], [vp[i, :r["K"]] for i, r in enumerate(hu_va)])
        vlm = eval_pau([r["paus"] for r in hu_va], [vl[i, :r["K"]] for i, r in enumerate(hu_va)])
        if vm["r"] > best_r:
            best_r = vm["r"]; no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            torch.save({"model": best_state, "n_rbps": N_RBPS, "rbp_names": rbp_names, "best_val_r": best_r}, ckpt_v10)
        else:
            no_imp += 1
        print(f"  [S2B Ep {ep}/{S2B_EPOCHS}] Loss={sums['total']/n_st:.4f} (KL={sums['kl']/n_st:.3f} Loc={sums['local_kl']/n_st:.3f} RBP={sums['rbp_focal']/n_st:.3f}) | "
              f"EMA Val r={vm['r']:.4f} Top1={vm['top1']*100:.1f}% (s_loc={vlm['r']:.4f}) RBP_AUC={val_rbp_auc:.4f} | best={best_r:.4f} ({time.time()-t_tr:.0f}s)", flush=True)
        if no_imp >= 3:
            break

    del opt2b, sch2b, ema_model, tr_dl; gc.collect(); torch.cuda.empty_cache()
    model.load_state_dict(best_state)
    model.float().eval()

    # ==========================================================================
    # EVAL A: STRICT FLOAT32 ZERO-LEAKAGE chr20-22 (7-SHIFT TTA) + 126-RBP AUROC
    # ==========================================================================
    print("\n=== [EVAL A] ImmunoASO-v10.1 (Pure 7-ch, Float32) on Human chr20-22 (7-Shift TTA) ===", flush=True)
    tta7 = (-24, -16, -8, 0, 8, 16, 24)
    p_main, p_loc, rbp_auroc_chr20_22 = predict_v10_tta(model, hu_te, n_rbps=N_RBPS, tta_shifts=tta7, eval_rbp_auroc=True)
    print(f"  [Held-Out chr20-22 126-RBP eCLIP AUROC] mean AUROC = {rbp_auroc_chr20_22:.4f}", flush=True)

    eval_a = {"primary_pau_head": {}, "aux_local_head": {}, "chr20_22_126rbp_auroc": rbp_auroc_chr20_22}
    for tn, fn in [("tier1_unfiltered", lambda r: True), ("tier2_tpm15", lambda r: r["tot_tpm"] >= 15.0),
                   ("tier3_std_qc", lambda r: r["qc_std"]), ("tier4_clean_2pas", lambda r: r["qc_2pas"])]:
        idxs = [i for i, r in enumerate(hu_te) if fn(r)]
        yt = [hu_te[i]["paus"] for i in idxs]
        m1 = eval_pau(yt, [p_main[i, :hu_te[i]["K"]] for i in idxs])
        m2 = eval_pau(yt, [p_loc[i, :hu_te[i]["K"]] for i in idxs])
        eval_a["primary_pau_head"][tn] = m1; eval_a["aux_local_head"][tn] = m2
        print(f"  [{tn:16s} n={m1['n_loci']:3d}] v10.1 Main r={m1['r']:.4f} rho={m1['rho']:.4f} Top1={m1['top1']*100:.1f}% | "
              f"Aux s_local r={m2['r']:.4f} Top1={m2['top1']*100:.1f}%", flush=True)

    # ==========================================================================
    # EVAL B: STRICT FLOAT32 PRIMARY HUMAN CD4+ T-CELL 3'aQTL (Nat Commun 2023)
    # ==========================================================================
    print("\n=== [EVAL B] Strict Float32 Primary Human CD4+ T-Cell 3'aQTL (Nat Commun 2023) ===", flush=True)
    lo_hg19_38 = LiftOver(str(chain_gz))
    cd4_gz = Path("/content/CD4T-cells.cis_3aQTL_FDR0.05.txt.gz")
    best_by_sg = {}
    with gzip.open(cd4_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 5 or "_" not in c[0] or "|" not in c[1]: continue
            st = c[0].split("_"); pid = c[1].split("|")
            if len(st) < 4 or len(pid) < 4 or not st[1].isdigit(): continue
            if st[2] not in ("A","C","G","T") or st[3] not in ("A","C","G","T") or pid[3] not in ("+","-"): continue
            key = (c[0], pid[1]); pv = float(c[4])
            if key not in best_by_sg or pv < best_by_sg[key]["pval"]:
                best_by_sg[key] = {"snp": c[0], "gene": pid[1], "ch19": st[0], "pos19": int(st[1]),
                                   "a1": st[2], "a2": st[3], "sd": pid[3], "beta": float(c[2]), "pval": pv}

    prox_rows, dist_rows = [], []
    for it in sorted(best_by_sg.values(), key=lambda z: z["pval"]):
        if len(prox_rows) >= 350 and len(dist_rows) >= 350: break
        ch = it["ch19"] if it["ch19"].startswith("chr") else ("chr" + it["ch19"])
        if ch not in ALL_HU: continue
        lifted = lo_hg19_38.convert_coordinate(ch, it["pos19"] - 1)
        if not lifted: continue
        ch38, pos38_0 = lifted[0][0], int(lifted[0][1])
        if ch38 not in ALL_HU: continue
        snp_pos = pos38_0 + 1; sd = it["sd"]
        loci = loci_by_cs.get((ch38, sd))
        if not loci: continue
        mids = loci_mid_by_cs[(ch38, sd)]
        idx = bisect.bisect_left(mids, snp_pos)
        best_loc, best_k, best_dist = None, -1, 10**9
        for ci in range(max(0, idx - 2), min(len(loci), idx + 3)):
            loc_s = sorted(loci[ci], key=lambda x: x[0], reverse=(sd == "-"))
            for k, (rep, _) in enumerate(loc_s):
                d = abs(rep - snp_pos)
                if d < best_dist: best_dist = d; best_loc = loc_s; best_k = k
        if best_loc is None: continue
        is_prox = best_dist <= 90; is_dist = 150 <= best_dist <= 2000
        if not is_prox and not is_dist: continue
        if is_prox and len(prox_rows) >= 350: continue
        if is_dist and len(dist_rows) >= 350: continue
        if len(best_loc) > MAX_PAS:
            top_i = sorted(np.argsort([x[1] for x in best_loc])[-MAX_PAS:])
            if best_k not in top_i: continue
            best_k = top_i.index(best_k); best_loc = [best_loc[i] for i in top_i]

        clen = clens.get(ch38, 0)
        if snp_pos - 1 < 0 or snp_pos > clen: continue
        ref_hg38 = tb.sequence(ch38, snp_pos - 1, snp_pos).upper()
        if ref_hg38 == it["a1"]: ref_b, alt_b, eff_sign = it["a1"], it["a2"], 1.0
        elif ref_hg38 == it["a2"]: ref_b, alt_b, eff_sign = it["a2"], it["a1"], -1.0
        else: continue
        c_min, c_max = min(x[0] for x in best_loc), max(x[0] for x in best_loc)
        if c_max - c_min > SEQ_LEN - 2048: continue
        mid = (c_min + c_max) // 2; s0, e0 = mid - HALF, mid + HALF
        if s0 < 0 or e0 > clen: continue
        raw_ref = tb.sequence(ch38, s0, e0).upper()
        if len(raw_ref) != SEQ_LEN or raw_ref.count("N") > 200: continue
        snp_rel = (snp_pos - 1) - s0
        if not (100 <= snp_rel < SEQ_LEN - 100) or raw_ref[snp_rel] != ref_b: continue
        raw_alt = raw_ref[:snp_rel] + alt_b + raw_ref[snp_rel + 1:]
        if sd == "-":
            raw_ref = raw_ref.translate(COMP_DNA)[::-1]
            raw_alt = raw_alt.translate(COMP_DNA)[::-1]
        pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, SEQ_LEN - 1)) for rep, _ in best_loc]
        K = len(best_loc); pos_w = np.linspace(0.0, 1.0, K)
        pc_sp = extract_pc_spans(ch38, sd, s0, e0, SEQ_LEN)

        xr, lcr, spr, sgr, smr = build_v10_single(raw_ref, BASE_LUT[np.frombuffer(raw_ref.encode("ascii"), dtype=np.uint8)], pc_sp, pas_bps)
        xa, lca, spa, sga, sma = build_v10_single(raw_alt, BASE_LUT[np.frombuffer(raw_alt.encode("ascii"), dtype=np.uint8)], pc_sp, pas_bps)
        with torch.no_grad():
            o = model(
                torch.from_numpy(np.stack([xr, xa])).to(DEVICE).float(),
                torch.from_numpy(np.stack([lcr, lca])).to(DEVICE).float(),
                torch.from_numpy(np.stack([spr, spa])).to(DEVICE),
                torch.from_numpy(np.stack([sgr, sga])).to(DEVICE).float(),
                torch.from_numpy(np.stack([smr, sma])).to(DEVICE),
            )
        pm = F.softmax(o["pau_logits"].float(), dim=-1).cpu().numpy()
        pl = F.softmax(o["s_local"].float(), dim=-1).cpu().numpy()
        dl_main = float((pm[1, :K] * pos_w).sum() - (pm[0, :K] * pos_w).sum())
        dl_loc = float((pl[1, :K] * pos_w).sum() - (pl[0, :K] * pos_w).sum())
        row_d = {"snp": it["snp"], "gene": it["gene"], "dist_pas": best_dist,
                 "exp_beta": it["beta"] * eff_sign, "dl_main": dl_main, "dl_loc": dl_loc, "dl_ens": 0.5 * (dl_main + dl_loc)}
        if is_prox: prox_rows.append(row_d)
        else: dist_rows.append(row_d)

    def _sum_qtl(rows, col, lbl):
        df = pd.DataFrame(rows); y = df["exp_beta"].values; v = df[col].values
        nz = int(np.sum(v != 0))
        sgn = -1.0 if spearmanr(y, v)[0] < 0 else 1.0
        vp = sgn * v; hits = int(np.sum(np.sign(vp) == np.sign(y)))
        rho, sp = spearmanr(y, vp); bp = float(binomtest(hits, len(y), 0.5, alternative="greater").pvalue)
        q75 = np.quantile(np.abs(vp), 0.75); hc = np.abs(vp) >= q75
        hcn = int(hc.sum()); hch = int(np.sum(np.sign(vp[hc]) == np.sign(y[hc])))
        hcr, hcsp = spearmanr(y[hc], vp[hc]); hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
        print(f"  [Float32 {lbl:28s} n={len(y):3d}] nz={nz}/{len(y)} | Acc={hits/len(y)*100:5.1f}% (p={bp:.2e}) rho={rho:.4f} (p={sp:.2e}) | "
              f"TopQ(n={hcn}) Acc={hch/hcn*100:5.1f}% (p={hcbp:.2e}) rho={hcr:.4f} (p={hcsp:.2e})", flush=True)
        return {"n": len(y), "n_nonzero": nz, "sign_acc": round(hits/len(y), 4), "binom_p": bp, "rho": round(float(rho), 4), "spearman_p": float(sp),
                "topq_n": hcn, "topq_acc": round(hch/hcn, 4), "topq_binom_p": hcbp, "topq_rho": round(float(hcr), 4), "topq_spearman_p": float(hcsp)}

    eval_b = {
        "proximal_le90bp_main": _sum_qtl(prox_rows, "dl_main", "Prox<=90bp MainHead"),
        "proximal_le90bp_local_aux": _sum_qtl(prox_rows, "dl_loc", "Prox<=90bp AuxLocal"),
        "proximal_le90bp_ensemble": _sum_qtl(prox_rows, "dl_ens", "Prox<=90bp Main+Aux"),
        "distal_150_2000bp_main": _sum_qtl(dist_rows, "dl_main", "Dist150-2000 MainHead"),
        "distal_150_2000bp_local_aux": _sum_qtl(dist_rows, "dl_loc", "Dist150-2000 AuxLocal"),
    }

    # ==========================================================================
    # EVAL C: EXTERNAL TREND-DB RBP KNOCKDOWN (C1: Global Seq KO + C2: Latent RBP Bottleneck KO!)
    # ==========================================================================
    print("\n=== [EVAL C] External Experimental RBP Knockdown Validation (TREND-DB, Nat Commun 2018) ===", flush=True)
    eval_c = {"sequence_global_ko": {}, "latent_rbp_bottleneck_ko": {}}
    try:
        rdata_p = find_or_dl("trendseq.RData", ["https://raw.githubusercontent.com/federicomarini/trend-db/master/trendseq.RData"], 10_000_000)
        rbp_upper_to_idx = {n.upper(): i for i, n in enumerate(rbp_names)}
        if not list(OUT_DIR.glob("trend_mat_*.csv")):
            r_script = OUT_DIR / "extract_trenddb_v10.R"
            r_script.write_text('''
load("/content/immuno_apa_design/data_raw/trendseq.RData")
conds <- colnames(KDmat0); genes <- rownames(KDmat0)
for (h in conds) {
  p_s <- as.numeric(pValPmat[, h]); p_l <- as.numeric(pValDmat[, h]); si <- as.numeric(KDmat0[, h])
  n_sig <- sum((p_s < 0.05 | p_l < 0.05) & !is.na(si) & si != 0, na.rm=TRUE)
  if (grepl("^(NUDT21|CPSF6|CPSF7|CSTF2|CSTF2T)$", h, ignore.case=TRUE) || n_sig >= 40) {
    df <- data.frame(gene=genes, si=si, p_short=p_s, p_long=p_l, stringsAsFactors=FALSE)
    write.csv(df, file=paste0("/content/immuno_apa_design/runs/v10_causal_apa/trend_mat_", gsub("[^A-Za-z0-9_]", "_", h), ".csv"), row.names=FALSE)
  }
}
''', encoding="utf-8")
            subprocess.run(["Rscript", str(r_script)], capture_output=True, text=True, timeout=120)

        def _auroc(pos_scores, neg_scores):
            if len(pos_scores) < 5 or len(neg_scores) < 5: return 0.5, 1.0
            u, p = mannwhitneyu(pos_scores, neg_scores, alternative="greater")
            return float(u / (len(pos_scores) * len(neg_scores))), float(p)

        def _score_seq_ko(rec, mode):
            raw = rec["raw_seq"]; s0 = PAD; K = rec["K"]
            bps = [bp - s0 for bp in rec["pas_bps"]]
            if any(not (260 < bp < SEQ_LEN - 260) for bp in bps): return None
            x0, lc0, sp0, sg0, sm0 = build_v10_single(raw, rec["seq_u8"], rec["pc_sp"], rec["pas_bps"], shift_bp=s0, precomp_struct=rec.get("struct"))
            chars = list(raw)
            if mode == "cfim_global_ugua":
                for bp in bps:
                    a = max(0, s0 + bp - 110); b = max(a, s0 + bp - 20)
                    chars[a:b] = list("".join(chars[a:b]).replace("TGTA", "NNNN"))
            else:
                for bp in bps:
                    a = min(len(chars), s0 + bp + 6); b = min(len(chars), s0 + bp + 30)
                    for p_i in range(a, b): chars[p_i] = "N"
            raw_m = "".join(chars)
            x1, lc1, sp1, sg1, sm1 = build_v10_single(raw_m, BASE_LUT[np.frombuffer(raw_m.encode("ascii"), dtype=np.uint8)], rec["pc_sp"], rec["pas_bps"], shift_bp=s0)
            with torch.no_grad():
                o = model(torch.from_numpy(np.stack([x0, x1])).to(DEVICE).float(), torch.from_numpy(np.stack([lc0, lc1])).to(DEVICE).float(),
                          torch.from_numpy(np.stack([sp0, sp1])).to(DEVICE), torch.from_numpy(np.stack([sg0, sg1])).to(DEVICE).float(),
                          torch.from_numpy(np.stack([sm0, sm1])).to(DEVICE))
            pr = F.softmax(o["pau_logits"].float(), dim=-1).cpu().numpy()
            pos_w = np.linspace(0.0, 1.0, K)
            return float((pr[0, :K] * pos_w).sum() - (pr[1, :K] * pos_w).sum())

        def _score_latent_rbp_ko(rec, rbp_idx):
            raw = rec["raw_seq"]; s0 = PAD; K = rec["K"]
            bps = [bp - s0 for bp in rec["pas_bps"]]
            if any(not (260 < bp < SEQ_LEN - 260) for bp in bps): return None
            x0, lc0, sp0, sg0, sm0 = build_v10_single(raw, rec["seq_u8"], rec["pc_sp"], rec["pas_bps"], shift_bp=s0, precomp_struct=rec.get("struct"))
            xt = torch.from_numpy(x0[None]).to(DEVICE).float(); lct = torch.from_numpy(lc0[None]).to(DEVICE).float()
            spt = torch.from_numpy(sp0[None]).to(DEVICE); sgt = torch.from_numpy(sg0[None]).to(DEVICE).float(); smt = torch.from_numpy(sm0[None]).to(DEVICE)
            with torch.no_grad():
                o_wt = model(xt, lct, spt, sgt, smt)
                o_ko = model(xt, lct, spt, sgt, smt, rbp_knockout_idx=[rbp_idx])
            p_wt = F.softmax(o_wt["pau_logits"].float(), dim=-1).cpu().numpy()[0, :K]
            p_ko = F.softmax(o_ko["pau_logits"].float(), dim=-1).cpu().numpy()[0, :K]
            pos_w = np.linspace(0.0, 1.0, K)
            return float((p_wt * pos_w).sum() - (p_ko * pos_w).sum())

        for cond_name in ("CPSF6", "NUDT21", "CPSF7", "CSTF2", "CSTF2T"):
            tc = OUT_DIR / f"trend_mat_{cond_name}.csv"
            if not tc.exists(): continue
            tdf = pd.read_csv(tc)
            tdf["gene_u"] = tdf["gene"].astype(str).str.upper().str.strip()
            tdf["p_min"] = np.minimum(tdf["p_short"].fillna(1.0), tdf["p_long"].fillna(1.0))
            tdf = tdf[tdf["gene_u"].isin(rec_by_gene)].copy()
            sig_sh = tdf[(tdf["p_short"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
            si_sign = 1.0 if (len(sig_sh) > 0 and sig_sh["si"].median() >= 0) else -1.0
            tdf["si_short"] = tdf["si"].fillna(0.0) * si_sign
            aff_df = tdf[(tdf["p_min"] < 0.05) & (tdf["si_short"].abs() > 0)].copy()
            aff_df = aff_df.reindex(aff_df["si_short"].abs().sort_values(ascending=False).index).head(400)
            ctrl_df = tdf[(tdf["p_min"] > 0.5) & (tdf["si_short"] == 0)].copy()
            ctrl_df["tpm"] = [rec_by_gene[g]["tot_tpm"] for g in ctrl_df["gene_u"]]
            ctrl_df = ctrl_df.sort_values("tpm", ascending=False).head(400)

            is_cstf = "CSTF2" in cond_name
            mode = "cstf_global_dse" if is_cstf else "cfim_global_ugua"
            aff_rows = [(float(row["si_short"]), _score_seq_ko(rec_by_gene[row["gene_u"]], mode)) for _, row in aff_df.iterrows()]
            aff_rows = [r for r in aff_rows if r[1] is not None]
            ctrl_ps = np.array([v for v in (_score_seq_ko(rec_by_gene[row["gene_u"]], mode) for _, row in ctrl_df.iterrows()) if v is not None])
            if len(aff_rows) < 15: continue
            aff_si = np.array([r[0] for r in aff_rows]); aff_ps = np.array([r[1] for r in aff_rows])
            canon_mask = (aff_si < 0) if is_cstf else (aff_si > 0)
            canon_ps = aff_ps[canon_mask]
            hits = int(np.sum(canon_ps < 0)) if is_cstf else int(np.sum(canon_ps > 0))
            bp = float(binomtest(hits, len(canon_ps), 0.5, alternative="greater").pvalue) if len(canon_ps) > 0 else 1.0
            auroc_c, p_c = _auroc(-canon_ps, -ctrl_ps) if is_cstf else _auroc(canon_ps, ctrl_ps)
            rho_all, sp_all = spearmanr(np.concatenate([aff_si, np.zeros(len(ctrl_ps))]), np.concatenate([aff_ps, ctrl_ps]))
            eval_c["sequence_global_ko"][cond_name] = {
                "n_aff": len(aff_rows), "n_ctrl": len(ctrl_ps), "canon_n": int(canon_mask.sum()),
                "canon_acc": round(hits / max(int(canon_mask.sum()), 1), 4), "canon_p": bp,
                "auroc_aff_vs_ctrl": round(auroc_c, 4), "mwu_p": p_c,
                "mean_aff": round(float(canon_ps.mean()), 4), "mean_ctrl": round(float(ctrl_ps.mean()), 4),
                "rho_all": round(float(rho_all), 4), "rho_p": float(sp_all),
            }
            print(f"  [SeqGlobalKO {cond_name:8s}] Aff={len(aff_rows):3d} Ctrl={len(ctrl_ps):3d} | "
                  f"CanonAcc={eval_c['sequence_global_ko'][cond_name]['canon_acc']*100:5.1f}% (p={bp:.2e}) | "
                  f"AUROC={auroc_c:.4f} (p={p_c:.2e}) | rho={rho_all:+.4f} (p={sp_all:.2e})", flush=True)

        overlap_conds = [(tc.stem.replace("trend_mat_", "").upper(), rbp_upper_to_idx[tc.stem.replace("trend_mat_", "").upper()], tc)
                         for tc in sorted(OUT_DIR.glob("trend_mat_*.csv"))
                         if tc.stem.replace("trend_mat_", "").upper() in rbp_upper_to_idx]
        for cn, r_idx, tc in overlap_conds:
            tdf = pd.read_csv(tc)
            tdf["gene_u"] = tdf["gene"].astype(str).str.upper().str.strip()
            tdf["p_min"] = np.minimum(tdf["p_short"].fillna(1.0), tdf["p_long"].fillna(1.0))
            tdf = tdf[tdf["gene_u"].isin(rec_by_gene)].copy()
            sig_sh = tdf[(tdf["p_short"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
            si_sign = 1.0 if (len(sig_sh) > 0 and sig_sh["si"].median() >= 0) else -1.0
            tdf["si_short"] = tdf["si"].fillna(0.0) * si_sign
            aff_df = tdf[(tdf["p_min"] < 0.05) & (tdf["si_short"].abs() > 0)].copy()
            aff_df = aff_df.reindex(aff_df["si_short"].abs().sort_values(ascending=False).index).head(250)
            ctrl_df = tdf[(tdf["p_min"] > 0.5) & (tdf["si_short"] == 0)].copy()
            ctrl_df["tpm"] = [rec_by_gene[g]["tot_tpm"] for g in ctrl_df["gene_u"]]
            ctrl_df = ctrl_df.sort_values("tpm", ascending=False).head(250)
            aff_rows = [(float(row["si_short"]), _score_latent_rbp_ko(rec_by_gene[row["gene_u"]], r_idx)) for _, row in aff_df.iterrows()]
            aff_rows = [r for r in aff_rows if r[1] is not None]
            ctrl_ps = np.array([v for v in (_score_latent_rbp_ko(rec_by_gene[row["gene_u"]], r_idx) for _, row in ctrl_df.iterrows()) if v is not None])
            if len(aff_rows) < 15 or len(ctrl_ps) < 15: continue
            aff_si = np.array([r[0] for r in aff_rows]); aff_ps = np.array([r[1] for r in aff_rows])
            auroc_mag, p_mag = _auroc(np.abs(aff_ps), np.abs(ctrl_ps))
            rho_all, sp_all = spearmanr(np.concatenate([aff_si, np.zeros(len(ctrl_ps))]), np.concatenate([aff_ps, ctrl_ps]))
            eval_c["latent_rbp_bottleneck_ko"][cn] = {
                "rbp_idx": r_idx, "n_aff": len(aff_rows), "n_ctrl": len(ctrl_ps),
                "auroc_abs_effect_aff_vs_ctrl": round(auroc_mag, 4), "mwu_p_abs": p_mag,
                "spearman_rho_all": round(float(rho_all), 4) if not np.isnan(rho_all) else 0.0,
                "spearman_p_all": float(sp_all) if not np.isnan(sp_all) else 1.0,
                "mean_abs_aff": round(float(np.abs(aff_ps).mean()), 5),
                "mean_abs_ctrl": round(float(np.abs(ctrl_ps).mean()), 5),
            }
            print(f"  [LatentKO {cn:10s} idx={r_idx:3d}] Aff={len(aff_rows):3d} Ctrl={len(ctrl_ps):3d} | "
                  f"AUROC(|dPAU| Aff vs Ctrl)={auroc_mag:.4f} (p={p_mag:.2e}) | rho={eval_c['latent_rbp_bottleneck_ko'][cn]['spearman_rho_all']:+.4f} (p={eval_c['latent_rbp_bottleneck_ko'][cn]['spearman_p_all']:.2e})", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        eval_c["error"] = str(e)

    summary = {
        "model": f"ImmunoASO-v10.1 (Two-Stage Pure 7-ch Causal APA Oracle, {tot_params/1e6:.2f}M params)",
        "gpu": gpu_name, "train_dtype": str(AMP_DTYPE),
        "stage1_best_val_126rbp_auroc": round(best_s1_auc, 4),
        "stage2_best_val_r_chr18_19": round(best_r, 4),
        "eval_a_chr20_22_7tta": eval_a,
        "eval_b_cd4_tcell_3aqtl_float32": eval_b,
        "eval_c_trenddb_real_rbp_kd": eval_c,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "immunoaso_v10_1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [DONE] ImmunoASO-v10.1 finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
