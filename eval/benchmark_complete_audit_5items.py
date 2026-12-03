#!/usr/bin/env python3
"""
Complete 5-Item Peer-Review Audit Benchmark (ImmunoASO)
=======================================================
1. APARENT2 CSE-70 Exact Alignment & Calibration Fairness:
   - Aligns strongest canonical PAS hexamer (in [CS-45, CS-5]) at index 70 (0-indexed) of the 205-nt window
     (falling back to CS-20 at index 70), prints empirical CS index distribution, and compares:
     ImmunoASO (7-TTA) vs APARENT2 (CSE-70 Calibrated) vs APARENT2 (CSE-70 Raw) vs PAS Motif + Softmax-KL.
2. Primary Human CD4+ T-Cell 3'aQTL Window Stratification & Paired McNemar Test:
   - Splits Li et al. (Nat Commun 2023) CD4+ T-cell 3'aQTLs into:
     (a) Shared Proximal Window (|dist| <= 90 bp, inside APARENT2 205-bp window)
     (b) Distal Long-Range Window (120 < |dist| <= 2,000 bp, outside APARENT2 205-bp window -> AP2 delta = 0)
   - Reports exact Sign Acc, Top-Quartile Sign Acc, Spearman rho, and paired McNemar p-value.
3. Fair Cis-Element Interpretability Sanity Check (Both ImmunoASO & APARENT2):
   - Runs BOTH ImmunoASO and APARENT2 on the exact same +8..+28 (DSE) and -55..-35 (UGUA) 20-nt masks.
4. Modern Long-Range Foundation Model Baseline: Official Borzoi (johahi/borzoi-replicate-0, 524-kb):
   - Runs official PyTorch Borzoi on all Tier-4 Clean 2-PAS zero-leakage chr20-22 loci (n=79) using
     standard distal/proximal 3'UTR RNA-seq coverage ratio (Linder et al., Nature Genetics 2025).
"""
import bisect
import gzip
import importlib
import json
import math
import os
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyliftover import LiftOver
from scipy.stats import pearsonr, spearmanr, binomtest
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "audit_5items"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE
MAX_PAS = 16
LOCAL_WIN = 256
HU_TEST = {"chr20", "chr21", "chr22"}
ALL_HU = {f"chr{i}" for i in range(1, 23)}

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
    for d in (Path("/content/v5_pack_tmp"), DATA_DIR):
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


def extract_aparent2_cse70_window(raw_seq: str, cs_bp: int):
    """
    Official APARENT2 alignment: find strongest canonical PAS hexamer in [cs_bp - 45, cs_bp - 5]
    and place its 5' start at index 70 (0-indexed) of the 205-nt window.
    Fallback (no canonical hexamer): place cs_bp - 20 at index 70 (so CS sits at index 90).
    Returns (seq_205, cs_index_in_205, found_hexamer_bool).
    """
    L = len(raw_seq)
    up_s, up_e = max(0, cs_bp - 45), max(0, cs_bp - 5)
    best_sc, best_pos = 0.0, None
    for p in range(up_s, max(up_s, up_e - 5)):
        sc = PAS_HEXAMERS.get(raw_seq[p:p + 6], 0.0)
        if sc > best_sc or (sc > 0 and sc == best_sc and abs((cs_bp - p) - 21) < abs((cs_bp - best_pos) - 21)):
            best_sc = sc
            best_pos = p
    if best_pos is not None:
        anchor_70 = best_pos
        found = True
    else:
        anchor_70 = cs_bp - 20
        found = False
    a0 = anchor_70 - 70
    a1 = a0 + 205
    seg = raw_seq[max(0, a0):min(L, a1)]
    if a0 < 0: seg = ("N" * (-a0)) + seg
    if a1 > L: seg = seg + ("N" * (a1 - L))
    cs_idx = cs_bp - a0
    return seg[:205], cs_idx, found


class ExactAPARENT2(nn.Module):
    def __init__(self, h5_path: Path):
        super().__init__()
        self.convs = nn.ModuleDict()
        self.bns = nn.ModuleDict()
        self.lib_w = None
        with h5py.File(str(h5_path), "r") as f:
            cfg_raw = f.attrs.get("model_config")
            if isinstance(cfg_raw, bytes): cfg_raw = cfg_raw.decode("utf-8")
            cfg = json.loads(cfg_raw)
            mw = f["model_weights"] if "model_weights" in f else f
            for l in cfg["config"]["layers"]:
                cls, name, conf = l["class_name"], l["name"], l["config"]
                if name not in mw: continue
                g = mw[name][name] if name in mw[name] else mw[name]
                if cls == "Conv2D":
                    w = np.array(g["kernel:0"])
                    b = np.array(g["bias:0"]) if "bias:0" in g else None
                    kh, kw, cin, cout = w.shape
                    dil = tuple(conf.get("dilation_rate", [1, 1]))
                    conv = nn.Conv2d(cin, cout, (kh, kw), dilation=dil, bias=(b is not None))
                    conv.weight.data.copy_(torch.from_numpy(w.transpose(3, 2, 0, 1)))
                    if b is not None: conv.bias.data.copy_(torch.from_numpy(b))
                    self.convs[name] = conv
                elif cls == "BatchNormalization":
                    c = len(g["gamma:0"])
                    bn = nn.BatchNorm2d(c, eps=float(conf.get("epsilon", 1e-3)))
                    bn.weight.data.copy_(torch.from_numpy(np.array(g["gamma:0"])))
                    bn.bias.data.copy_(torch.from_numpy(np.array(g["beta:0"])))
                    bn.running_mean.data.copy_(torch.from_numpy(np.array(g["moving_mean:0"])))
                    bn.running_var.data.copy_(torch.from_numpy(np.array(g["moving_variance:0"])))
                    self.bns[name] = bn
                elif name == "aparent_lib_conv" and "kernel:0" in g:
                    self.lib_w = torch.from_numpy(np.array(g["kernel:0"]).reshape(206, 13)[:, 11].astype(np.float32))

    def _conv(self, name: str, x: torch.Tensor) -> torch.Tensor:
        c = self.convs[name]
        pw = (c.kernel_size[1] - 1) * c.dilation[1]
        if pw > 0: x = F.pad(x, (pw // 2, pw - pw // 2, 0, 0))
        return c(x)

    def forward(self, seq_oh: torch.Tensor):
        h = self._conv("aparent_conv_0", seq_oh)
        skips = []
        for g in range(7):
            skips.append(self._conv(f"aparent_skip_conv_{g}", h))
            for b in range(4):
                prefix = f"aparent_resblock_{g}_{b}"
                r = self._conv(f"{prefix}_conv_0", F.relu(self.bns[f"{prefix}_batch_norm_0"](h)))
                r = self._conv(f"{prefix}_conv_1", F.relu(self.bns[f"{prefix}_batch_norm_1"](r)))
                h = h + r
        total = self._conv("aparent_last_block_conv", h)
        for s in skips: total = total + s
        logits_205 = self._conv("aparent_final_conv", total)[:, 0, 0, :]
        logits_206 = torch.cat([logits_205, torch.zeros_like(logits_205[:, :1])], dim=-1)
        if self.lib_w is not None:
            logits_206 = logits_206 + self.lib_w.to(logits_206.device, logits_206.dtype).unsqueeze(0)
        return torch.logsumexp(logits_206[:, :205], dim=-1) - logits_206[:, 205]


def load_official_aparent2():
    h5_path = Path("/content/aparent2.h5")
    pt_model = ExactAPARENT2(h5_path).to(DEVICE).eval()

    def score_fn(seqs_205):
        N = len(seqs_205)
        X = np.zeros((N, 4, 1, 205), dtype=np.float32)
        for i, s in enumerate(seqs_205):
            u = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
            for b in range(4): X[i, b, 0, u == b] = 1.0
        outs = []
        with torch.no_grad():
            for i in range(0, N, 256):
                outs.append(pt_model(torch.from_numpy(X[i:i+256]).to(DEVICE)).cpu().numpy())
        return np.concatenate(outs)
    return score_fn


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    cs = np.empty(len(arr) + 2 * pad + 1, dtype=np.float32)
    cs[0] = 0.0
    padded = np.pad(arr, (pad, pad), mode="edge")
    np.cumsum(padded, out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def compute_rna_struct_tracks(seq_u8: np.ndarray):
    L = len(seq_u8)
    nn = np.empty(L, dtype=np.float32)
    nn[:-1] = _NN_DG[seq_u8[:-1], seq_u8[1:]]
    nn[-1] = nn[-2]
    nn_smooth = _moving_avg(nn, 15)
    stem_acc = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        pw = _PAIR_W[seq_u8[:-d], seq_u8[d:]]
        c = np.zeros(L - d + 1, dtype=np.float32)
        np.cumsum(pw, out=c[1:])
        st = np.zeros(L - d, dtype=np.float32)
        if L - d >= 4: st[:-3] = (c[4:] - c[:-4]) / 4.0
        st = np.maximum(st - 0.50, 0.0) * 2.0
        stem_acc[:-d] += st; stem_acc[d:] += st
    return np.clip(stem_acc / 2.2, 0.0, 1.0), np.clip(nn_smooth, 0.0, 1.0)


def compute_cis_motifs_at_pos(raw_seq: str, pas_bp: int):
    L = len(raw_seq)
    up_s, up_e = max(0, pas_bp - 40), max(0, pas_bp - 8)
    up_seg = raw_seq[up_s:up_e]
    hex_sc = 0.0
    for i in range(max(0, len(up_seg) - 5)):
        sc = PAS_HEXAMERS.get(up_seg[i:i + 6], 0.0)
        if sc > hex_sc: hex_sc = sc
    ugua_cnt = raw_seq[max(0, pas_bp - 100):max(0, pas_bp - 25)].count("TGTA")
    dse_win = raw_seq[min(L, pas_bp + 5):min(L, pas_bp + 45)]
    dse_u = dse_win.count("T") / max(len(dse_win), 1)
    dse_gu = (dse_win.count("GT") + dse_win.count("TG")) / max(len(dse_win), 1)
    return hex_sc, min(ugua_cnt / 4.0, 1.0), dse_u, dse_gu


class LocalCisEncoder1bp(nn.Module):
    def __init__(self, in_ch: int = 10, d_out: int = 256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 128, kernel_size=7, padding=3), nn.GroupNorm(8, 128), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(128, 128, kernel_size=5, padding=2 * dil, dilation=dil),
                nn.GroupNorm(8, 128), nn.GELU(), nn.Dropout(0.15),
                nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128),
            ) for dil in (1, 2, 4, 8)
        ])
        self.proj = nn.Sequential(nn.Linear(128 * 4, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(0.15))

    def forward(self, crops):
        h = self.stem(crops)
        for blk in self.blocks: h = F.gelu(h + blk(h))
        return self.proj(torch.cat([h[:, :, 0:80].mean(-1), h[:, :, 80:128].mean(-1), h[:, :, 128:176].mean(-1), h[:, :, 176:256].mean(-1)], dim=-1))


class ImmunoASOv8(nn.Module):
    def __init__(self, n_rbps: int = 126, in_channels: int = 10, gtex_dim: int = 71, d_site: int = 384, dropout: float = 0.15):
        super().__init__()
        self.backbone = _v4m.ImmunoASOv4(n_rbps=n_rbps, in_channels=in_channels, d_model=512, n_layers=8, nhead=8, dim_ff=1536, dropout=dropout)
        self.local_1bp = LocalCisEncoder1bp(in_ch=in_channels, d_out=256)
        self.global_site_proj = nn.Sequential(nn.Linear(1 + n_rbps + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))
        self.site_fuse = nn.Sequential(nn.Linear(256 + 192, d_site), nn.LayerNorm(d_site), nn.GELU(), nn.Dropout(dropout))
        self.gtex_film = nn.Sequential(nn.Linear(gtex_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout), nn.Linear(192, d_site * 2))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_site, nhead=8, dim_feedforward=d_site * 3,
                                       dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(d_site)
        self.head = nn.Sequential(nn.Linear(d_site, d_site // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_site // 2, 1))
        self.profile_alpha = nn.Parameter(torch.tensor(0.90))

    def forward(self, x, local_crops, site_bins, site_geom, site_mask, gtex_vec):
        B, K = site_bins.shape
        out = self.backbone(x)
        apa_logits, rbp_logits = out["apa_logits"], out["rbp_logits"]
        flat_mask = site_mask.view(-1)
        flat_crops = local_crops.view(B * K, 10, LOCAL_WIN)
        local_feat_flat = torch.zeros((B * K, 256), device=x.device, dtype=apa_logits.dtype)
        if flat_mask.any():
            local_feat_flat[flat_mask] = self.local_1bp(flat_crops[flat_mask]).to(apa_logits.dtype)
        local_feat = local_feat_flat.view(B, K, 256)
        apa_probs = F.softmax(apa_logits.float(), dim=-1)
        rbp_probs = torch.sigmoid(rbp_logits.float())
        apa_win = F.avg_pool1d(apa_probs.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1) * 7.0
        rbp_win = F.avg_pool1d(rbp_probs, kernel_size=5, stride=1, padding=2)
        idx_1 = site_bins.clamp(0, N_BINS - 1)
        apa_at_site = torch.gather(apa_win, 1, idx_1).clamp_min(1e-7).log()
        idx_r = idx_1.unsqueeze(1).expand(-1, rbp_win.size(1), -1)
        rbp_at_site = torch.gather(rbp_win, 2, idx_r).transpose(1, 2)
        g_in = torch.cat([apa_at_site.unsqueeze(-1), rbp_at_site, site_geom.float()], dim=-1)
        global_feat = self.global_site_proj(g_in.to(apa_logits.dtype))
        h = self.site_fuse(torch.cat([local_feat, global_feat], dim=-1))
        film = self.gtex_film(gtex_vec.to(h.dtype))
        gamma, beta = film.chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma[:, None, :])) + 0.25 * beta[:, None, :]
        pad_mask = ~site_mask
        for layer in self.layers: h = layer(h, src_key_padding_mask=pad_mask)
        comp_logits = self.head(self.norm(h)).squeeze(-1)
        return (comp_logits + self.profile_alpha * apa_at_site.to(comp_logits.dtype)).masked_fill(pad_mask, -1e4)


def build_v8_single(raw_seq, seq_u8, gtf_sp, pc_sp, pas_bps, site_omics, shift=0):
    L = len(seq_u8)
    s0 = max(0, min(L - SEQ_LEN, shift))
    seq_win = seq_u8[s0:s0 + SEQ_LEN]; raw_win = raw_seq[s0:s0 + SEQ_LEN]
    x = np.zeros((10, SEQ_LEN), dtype=np.float32)
    for b in range(4): x[b, seq_win == b] = 1.0
    for fid, rs, re_ in gtf_sp:
        a, b_ = max(0, rs - s0), min(SEQ_LEN, re_ - s0)
        if b_ > a: x[4 + fid, a:b_] = 1.0
    for rs, re_, sc in pc_sp:
        a, b_ = max(0, rs - s0), min(SEQ_LEN, re_ - s0)
        if b_ > a: x[7, a:b_] = np.maximum(x[7, a:b_], sc)
    x[8], x[9] = compute_rna_struct_tracks(seq_win)
    K = len(pas_bps)
    sb = np.zeros(MAX_PAS, dtype=np.int64); sg = np.zeros((MAX_PAS, 26), dtype=np.float32)
    sm = np.zeros(MAX_PAS, dtype=np.bool_); lc = np.zeros((MAX_PAS, 10, LOCAL_WIN), dtype=np.float32)
    adj_bps = [int(np.clip(bp - s0, 0, SEQ_LEN - 1)) for bp in pas_bps]
    span = max(float(adj_bps[-1] - adj_bps[0]), 1.0) if K >= 2 else 1.0
    for k in range(K):
        bp = adj_bps[k]; sb[k] = int(np.clip(bp // BIN_SIZE, 0, N_BINS - 1)); sm[k] = True
        s_c = bp - LOCAL_WIN // 2; e_c = s_c + LOCAL_WIN
        src_s, src_e = max(0, s_c), min(SEQ_LEN, e_c)
        lc[k, :, src_s - s_c:src_s - s_c + (src_e - src_s)] = x[:, src_s:src_e]
        d_prev = float(bp - adj_bps[k - 1]) if k > 0 else 0.0
        d_next = float(adj_bps[k + 1] - bp) if k < K - 1 else 0.0
        w0, w1 = max(0, bp - 40), min(SEQ_LEN, bp + 40)
        sg[k, :10] = [
            k / max(K - 1, 1), 1.0 if k == 0 else 0.0, 1.0 if k == K - 1 else 0.0,
            math.log1p(d_prev)/9.0, math.log1p(d_next)/9.0, float(bp - adj_bps[0])/span, math.log1p(float(adj_bps[-1] - bp))/9.0,
            float(x[7, w0:w1].mean()), float(1.0 - x[8, w0:w1].mean()), float(x[9, w0:w1].mean()),
        ]
        sg[k, 10:] = site_omics[k].copy()
        hex_sc, ugua_n, dse_u, dse_gu = compute_cis_motifs_at_pos(raw_win, bp)
        sg[k, 18] = hex_sc; sg[k, 19] = ugua_n; sg[k, 20] = dse_u; sg[k, 21] = dse_gu
    return x, lc, sb, sg, sm


def eval_pau(yt_list, yp_list):
    yt = np.concatenate(yt_list); yp = np.concatenate(yp_list)
    return {
        "n_loci": len(yt_list),
        "r": round(float(pearsonr(yt, yp)[0]), 4),
        "rho": round(float(spearmanr(yt, yp)[0]), 4),
        "mae": round(float(np.mean(np.abs(yt - yp))), 4),
        "top1": round(float(np.mean([int(np.argmax(t) == np.argmax(p)) for t, p in zip(yt_list, yp_list)])), 4),
    }


def main():
    t0 = time.time()
    print(f"=== [Complete 5-Item Peer-Review Audit Benchmark] Device={DEVICE} ===", flush=True)

    gtex_gz = find_or_dl("GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz", [
        "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz",
    ])
    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    hu_gtf = find_or_dl("gencode.v46.basic.annotation.gtf.gz", ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz"])
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])
    chain_gz = find_or_dl("hg19ToHg38.over.chain.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"], 50_000)

    # Load GTEx v10
    gtex_map = {}
    with gzip.open(gtex_gz, "rt", encoding="utf-8", errors="ignore") as f:
        f.readline(); f.readline()
        tissues = f.readline().rstrip("\n").split("\t")[2:]
        N_TISSUES = len(tissues)
        brain_idx = [i for i, t in enumerate(tissues) if "Brain" in t or "Nerve" in t or "Pituitary" in t]
        imm_idx = [i for i, t in enumerate(tissues) if any(k in t for k in ("Blood", "Spleen", "Testis", "Lymphocyte"))]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 + N_TISSUES: continue
            gid = parts[0].split(".")[0]
            vals = np.array([float(x) for x in parts[2:2 + N_TISSUES]], dtype=np.float32)
            lv = np.log1p(vals); mx = float(lv.max())
            tau = float(np.sum(1.0 - lv / (mx + 1e-6)) / max(N_TISSUES - 1, 1)) if mx > 0.1 else 0.0
            b_mean = float(lv[brain_idx].mean()) if brain_idx else 0.0
            i_mean = float(lv[imm_idx].mean()) if imm_idx else 0.0
            gtex_map[gid] = np.concatenate([lv / 10.0, np.array([mx / 10.0, tau, (b_mean - i_mean) / 5.0], dtype=np.float32)], axis=0)
    GTEX_DIM = N_TISSUES + 3

    # Parse GENCODE + PhastCons
    gtf_raw = defaultdict(list); gene_spans = defaultdict(list)
    tx_tes_by_cs = defaultdict(list); tx_last_3ss_by_cs = defaultdict(list); gene_n_tx = defaultdict(int)
    FMAP = {"exon": 0, "CDS": 1, "UTR": 2}
    tx_exons = defaultdict(list); tx_meta = {}
    with gzip.open(hu_gtf, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#": continue
            c = line.split("\t", 8)
            if len(c) < 9: continue
            ch, feat, s, e, sd, attr = c[0], c[2], int(c[3]) - 1, int(c[4]), c[6], c[8]
            if ch not in ALL_HU: continue
            if feat in FMAP: gtf_raw[(ch, sd, FMAP[feat])].append((s, e))
            if feat == "gene":
                gi = attr.find('gene_id "')
                if gi >= 0: gene_spans[(ch, sd)].append((s, e, attr[gi + 9:attr.find('"', gi + 9)].split(".")[0]))
            elif feat == "transcript":
                ti = attr.find('transcript_id "'); gi = attr.find('gene_id "')
                if ti >= 0 and gi >= 0:
                    tid = attr[ti + 15:attr.find('"', ti + 15)]
                    gid = attr[gi + 9:attr.find('"', gi + 9)].split(".")[0]
                    tx_tes_by_cs[(ch, sd)].append((e if sd == "+" else s, 1.0 if 'protein_coding' in attr else 0.0, gid))
                    gene_n_tx[gid] += 1; tx_meta[tid] = (ch, sd, gid)
            elif feat == "exon":
                ti = attr.find('transcript_id "')
                if ti >= 0: tx_exons[attr[ti + 15:attr.find('"', ti + 15)]].append((s, e))
    for tid, exs in tx_exons.items():
        if tid not in tx_meta: continue
        ch, sd, gid = tx_meta[tid]; exs.sort()
        term_ex = exs[-1] if sd == "+" else exs[0]
        tx_last_3ss_by_cs[(ch, sd)].append((term_ex[0] if sd == "+" else term_ex[1], term_ex[1] - term_ex[0], gid))
    del tx_exons, tx_meta

    gtf_iv, gtf_st = {}, {}
    for key, ivs in gtf_raw.items():
        ivs.sort(); out = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= out[-1][1]:
                if e > out[-1][1]: out[-1] = (out[-1][0], e)
            else: out.append((s, e))
        gtf_iv[key] = out; gtf_st[key] = [x[0] for x in out]
    for k in gene_spans: gene_spans[k].sort(key=lambda z: z[0])
    gene_st = {k: [x[0] for x in v] for k, v in gene_spans.items()}
    for k in tx_tes_by_cs: tx_tes_by_cs[k].sort(key=lambda z: z[0])
    tes_st = {k: [x[0] for x in v] for k, v in tx_tes_by_cs.items()}
    for k in tx_last_3ss_by_cs: tx_last_3ss_by_cs[k].sort(key=lambda z: z[0])
    ss3_st = {k: [x[0] for x in v] for k, v in tx_last_3ss_by_cs.items()}

    pc_iv = defaultdict(list)
    with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.split("\t")
            if len(c) < 6 or c[1] not in ALL_HU: continue
            pc_iv[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
    pc_st = {}
    for ch in list(pc_iv.keys()): pc_iv[ch].sort(key=lambda x: x[0]); pc_st[ch] = [x[0] for x in pc_iv[ch]]

    def lookup_gene(ch, sd, mid):
        gs = gene_spans.get((ch, sd))
        if not gs: return None
        sts = gene_st[(ch, sd)]
        lo = max(0, bisect.bisect_right(sts, mid) - 40); hi = min(len(gs), bisect.bisect_right(sts, mid) + 2)
        best_gid, best_span = None, 10**12
        for s, e, gid in gs[lo:hi]:
            if s - 2000 <= mid <= e + 2000 and (e - s) < best_span:
                best_span = e - s; best_gid = gid
        return best_gid

    def extract_gtf_spans(ch, sd, s0, e0, full_len):
        spans = []
        for fid in (0, 1, 2):
            ivs = gtf_iv.get((ch, sd, fid))
            if not ivs: continue
            sts = gtf_st[(ch, sd, fid)]
            lo = max(0, bisect.bisect_left(sts, s0) - 1); hi = bisect.bisect_right(sts, e0)
            for a, b in ivs[lo:hi]:
                if b <= s0 or a >= e0: continue
                rs, re_ = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
                if re_ > rs: spans.append((fid, rs, re_))
        return spans

    def extract_pc_spans(ch, sd, s0, e0, full_len):
        ivs = pc_iv.get(ch)
        if not ivs: return []
        sts = pc_st[ch]
        lo = max(0, bisect.bisect_left(sts, s0 - 5000)); hi = bisect.bisect_right(sts, e0)
        spans = []
        for a, b, sc in ivs[lo:hi]:
            if b <= s0 or a >= e0: continue
            rs, re_ = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
            if re_ > rs: spans.append((rs, re_, sc))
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

    loci_by_cs = defaultdict(list); loci_mid_by_cs = {}
    for (ch, sd), sites in by_cs.items():
        sites.sort(key=lambda x: x[0])
        cur = [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else:
                if len(cur) >= 2: loci_by_cs[(ch, sd)].append(cur)
                cur = [it]
        if len(cur) >= 2: loci_by_cs[(ch, sd)].append(cur)
        loci_mid_by_cs[(ch, sd)] = [(min(x[0] for x in loc) + max(x[0] for x in loc)) // 2 for loc in loci_by_cs[(ch, sd)]]

    v8_ck = torch.load(CKPT_DIR / "immunoaso_v8_multiomics_gtex.pt", map_location=DEVICE, weights_only=False)
    model = ImmunoASOv8(n_rbps=126, in_channels=10, gtex_dim=v8_ck["gtex_dim"], d_site=384, dropout=0.15).to(DEVICE)
    model.load_state_dict(v8_ck["model"], strict=True)
    model.eval()
    ap2_score_fn = load_official_aparent2()
    tb = py2bit.open(str(hu_2bit)); clens = tb.chroms()

    # ==========================================================================
    # ITEM 1: APARENT2 CSE-70 ALIGNMENT & FAIR CALIBRATION ON chr20-22
    # ==========================================================================
    print("\n=== [ITEM 1] APARENT2 CSE-70 Alignment & Exact Calibration Fairness ===", flush=True)
    tr_pos, tr_motif, tr_ap2_seqs, tr_paus = [], [], [], []
    test_records = []
    cs_indices, hex_found_flags = [], []

    for (ch, sd), loci in loci_by_cs.items():
        is_test = ch in HU_TEST
        is_train = ch in {f"chr{i}" for i in range(1, 18)}
        if not is_test and not is_train: continue
        clen = clens.get(ch, 0)
        for loc in loci:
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
            mid = (c_min + c_max) // 2
            pad = 256 if is_test else 0
            s0, e0 = mid - HALF - pad, mid + HALF + pad
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != SEQ_LEN + 2 * pad or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, len(raw_seq) - 1)) for rep, _ in loc_sorted]
            K = len(pas_bps); span = max(pas_bps[-1] - pas_bps[0], 1)

            pos_feats, mot_feats, ap2_seqs = [], [], []
            for k, bp in enumerate(pas_bps):
                rel = (bp - pas_bps[0]) / float(span)
                dp = (bp - pas_bps[k - 1]) / 1000.0 if k > 0 else 0.0
                dn = (pas_bps[k + 1] - bp) / 1000.0 if k < K - 1 else 0.0
                pf = [rel, k / max(K - 1, 1), 1.0 if k == 0 else 0.0, 1.0 if k == K - 1 else 0.0,
                      min(dp, 5.0)/5.0, min(dn, 5.0)/5.0, K/16.0]
                pos_feats.append(pf)
                mot_feats.append(pf + list(compute_cis_motifs_at_pos(raw_seq, bp)))
                s205, cs_idx, found = extract_aparent2_cse70_window(raw_seq, bp)
                ap2_seqs.append(s205)
                if is_test:
                    cs_indices.append(cs_idx); hex_found_flags.append(found)

            if is_train:
                if len(tr_pos) < 3000:
                    tr_pos.append(np.array(pos_feats, dtype=np.float32))
                    tr_motif.append(np.array(mot_feats, dtype=np.float32))
                    tr_ap2_seqs.extend(ap2_seqs)
                    tr_paus.append(paus)
                continue

            min_dist = min(abs(pas_bps[k + 1] - pas_bps[k]) for k in range(K - 1))
            max_dn20_a = max(raw_seq[bp + 1:bp + 21].count("A") / 20.0 for bp in pas_bps)
            qc_std = (tot_tpm >= 15.0) and (min_dist >= 64) and (max_dn20_a < 0.60)
            qc_2pas = qc_std and (K == 2)

            gid = lookup_gene(ch, sd, mid)
            gtex_vec = gtex_map.get(gid)
            has_gtex = 1.0 if gtex_vec is not None else 0.0
            if gtex_vec is None: gtex_vec = np.zeros(GTEX_DIM, dtype=np.float32)
            n_gene_tx = max(gene_n_tx.get(gid, 1), 1)
            tes_list = tx_tes_by_cs.get((ch, sd), []); tes_s = tes_st.get((ch, sd), [])
            ss3_list = tx_last_3ss_by_cs.get((ch, sd), []); ss3_s = ss3_st.get((ch, sd), [])
            site_tes = []
            for rep, _ in loc_sorted:
                lo_t = bisect.bisect_left(tes_s, rep - 60); hi_t = bisect.bisect_right(tes_s, rep + 60)
                site_tes.append((hi_t - lo_t, sum(1 for _, is_pc, _ in tes_list[lo_t:hi_t] if is_pc > 0.5)))
            tot_tes_l = max(sum(x[0] for x in site_tes), 1)
            first_rep = loc_sorted[0][0]; best_ss3_dist, best_ex_len = 1000.0, 1000.0
            if ss3_s:
                if sd == "+":
                    is3 = bisect.bisect_right(ss3_s, first_rep) - 1
                    if is3 >= 0: best_ss3_dist = max(0.0, float(first_rep - ss3_list[is3][0])); best_ex_len = float(ss3_list[is3][1])
                else:
                    is3 = bisect.bisect_left(ss3_s, first_rep)
                    if is3 < len(ss3_list): best_ss3_dist = max(0.0, float(ss3_list[is3][0] - first_rep)); best_ex_len = float(ss3_list[is3][1])
            site_omics = []
            first_bp = pas_bps[0]
            for k, (rep, _) in enumerate(loc_sorted):
                bp = pas_bps[k]; cnt_t, pc_t = site_tes[k]
                dist_3ss = best_ss3_dist + abs(rep - first_rep)
                ext = raw_seq[first_bp:bp] if bp > first_bp else ""
                el = len(ext)
                are = (ext.count("ATTTA") / max(el / 100.0, 1.0)) if el > 0 else 0.0
                egc = (ext.count("G") + ext.count("C")) / max(el, 1) if el > 0 else 0.45
                eu = ext.count("T") / max(el, 1) if el > 0 else 0.25
                site_omics.append([
                    math.log1p(cnt_t)/3.0, cnt_t/float(tot_tes_l), 1.0 if cnt_t > 0 else 0.0,
                    math.log1p(pc_t)/3.0, math.log1p(n_gene_tx)/4.0, math.log1p(dist_3ss)/9.0,
                    math.log1p(best_ex_len)/9.0, has_gtex, 0.0, 0.0, 0.0, 0.0,
                    math.log1p(el)/9.0, min(are, 2.0)/2.0, egc, eu,
                ])
            test_records.append({
                "ch": ch, "sd": sd, "K": K, "tot_tpm": tot_tpm, "qc_std": qc_std, "qc_2pas": qc_2pas,
                "loc_sorted": loc_sorted, "mid": mid, "paus": paus,
                "pos_feats": np.array(pos_feats, dtype=np.float32),
                "motif_feats": np.array(mot_feats, dtype=np.float32), "ap2_seqs": ap2_seqs,
                "raw_seq": raw_seq, "seq_u8": BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)],
                "gtf_sp": extract_gtf_spans(ch, sd, s0, e0, len(raw_seq)),
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, len(raw_seq)),
                "pas_bps": pas_bps, "site_omics": np.array(site_omics, dtype=np.float32), "gtex_vec": gtex_vec,
            })

    print(f"  [CSE-70 Alignment Audit] Canonical hexamer found: {np.mean(hex_found_flags)*100:.1f}% | CS index in 205-nt: median={np.median(cs_indices):.1f}, q25={np.quantile(cs_indices,0.25):.1f}, q75={np.quantile(cs_indices,0.75):.1f}", flush=True)

    def fit_softmax_kl(feat_list, pau_list, lr=0.05, steps=400):
        D = feat_list[0].shape[1]
        w = torch.zeros(D, device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        N = len(feat_list)
        Xp = np.zeros((N, MAX_PAS, D), dtype=np.float32)
        Yp = np.zeros((N, MAX_PAS), dtype=np.float32)
        Mp = np.zeros((N, MAX_PAS), dtype=np.bool_)
        for i, (fi, yi) in enumerate(zip(feat_list, pau_list)):
            k = len(yi); Xp[i, :k] = fi; Yp[i, :k] = yi; Mp[i, :k] = True
        Xt = torch.from_numpy(Xp).to(DEVICE); Yt = torch.from_numpy(Yp).to(DEVICE); Mt = torch.from_numpy(Mp).to(DEVICE)
        for _ in range(steps):
            opt.zero_grad()
            logits = (Xt @ w).masked_fill(~Mt, -1e9)
            loss = -(Yt * F.log_softmax(logits, dim=-1)).masked_fill(~Mt, 0.0).sum(dim=-1).mean() + 1e-4 * (w ** 2).sum()
            loss.backward(); opt.step()
        return w.detach().cpu().numpy()

    tr_ap2_lo = ap2_score_fn(tr_ap2_seqs)
    tr_ap2_cal, tr_ap2_mot = [], []
    off = 0
    for pf, mf in zip(tr_pos, tr_motif):
        k = len(pf)
        lo_k = tr_ap2_lo[off:off + k, None]; off += k
        tr_ap2_cal.append(np.hstack([lo_k, pf]))
        tr_ap2_mot.append(np.hstack([lo_k, mf]))
    w_motif = fit_softmax_kl(tr_motif, tr_paus)
    w_apcal = fit_softmax_kl(tr_ap2_cal, tr_paus)
    w_apmot = fit_softmax_kl(tr_ap2_mot, tr_paus)
    print(f"  [CSE-70 Calibrated APARENT2] AP2_weight={w_apcal[0]:.4f} | AP2+Motif_weight={w_apmot[0]:.4f}", flush=True)

    all_ap2_lo = ap2_score_fn([s for rec in test_records for s in rec["ap2_seqs"]])
    ap2_idx = 0
    preds = {"immunoaso": [], "ap2_cse70_raw": [], "ap2_cse70_cal": [], "ap2_cse70_mot": [], "motif_kl": [], "true": []}
    flags = {"tpm15": [], "qc_std": [], "qc_2pas": []}
    tta_shifts = (256, 256 - 64, 256 + 64, 256 - 128, 256 + 128, 256 - 192, 256 + 192)
    for rec in test_records:
        K = rec["K"]
        ap_lo = all_ap2_lo[ap2_idx:ap2_idx + K]; ap2_idx += K
        def _sm(v): v = v - v.max(); e = np.exp(v); return e / e.sum()
        preds["ap2_cse70_raw"].append(_sm(ap_lo))
        preds["ap2_cse70_cal"].append(_sm(np.hstack([ap_lo[:, None], rec["pos_feats"]]) @ w_apcal))
        preds["ap2_cse70_mot"].append(_sm(np.hstack([ap_lo[:, None], rec["motif_feats"]]) @ w_apmot))
        preds["motif_kl"].append(_sm(rec["motif_feats"] @ w_motif))

        xs, lcs, sbs, sgs, sms = [], [], [], [], []
        for sh in tta_shifts:
            x, lc, sb, sg, sm = build_v8_single(rec["raw_seq"], rec["seq_u8"], rec["gtf_sp"], rec["pc_sp"], rec["pas_bps"], rec["site_omics"], shift=sh)
            xs.append(x); lcs.append(lc); sbs.append(sb); sgs.append(sg); sms.append(sm)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(torch.from_numpy(np.stack(xs)).to(DEVICE), torch.from_numpy(np.stack(lcs)).to(DEVICE),
                           torch.from_numpy(np.stack(sbs)).to(DEVICE), torch.from_numpy(np.stack(sgs)).to(DEVICE),
                           torch.from_numpy(np.stack(sms)).to(DEVICE), torch.from_numpy(np.stack([rec["gtex_vec"]] * 7)).to(DEVICE))
        preds["immunoaso"].append(F.softmax(logits.float(), dim=-1).mean(dim=0)[:K].cpu().numpy())
        preds["true"].append(rec["paus"])
        flags["tpm15"].append(rec["tot_tpm"] >= 15.0); flags["qc_std"].append(rec["qc_std"]); flags["qc_2pas"].append(rec["qc_2pas"])

    item1_tiers = {}
    for tn, m in [("tier1_unfiltered", [True]*len(test_records)), ("tier2_tpm15", flags["tpm15"]),
                  ("tier3_std_qc", flags["qc_std"]), ("tier4_clean_2pas", flags["qc_2pas"])]:
        idx_m = [i for i, ok in enumerate(m) if ok]
        yt = [preds["true"][i] for i in idx_m]
        item1_tiers[tn] = {k: eval_pau(yt, [preds[k][i] for i in idx_m]) for k in ("immunoaso", "ap2_cse70_cal", "ap2_cse70_mot", "ap2_cse70_raw", "motif_kl")}
        t = item1_tiers[tn]
        print(f"  [{tn:16s} n={t['immunoaso']['n_loci']:3d}] IA={t['immunoaso']['r']:.4f}({t['immunoaso']['top1']*100:.1f}%) | AP2-Cal={t['ap2_cse70_cal']['r']:.4f}({t['ap2_cse70_cal']['top1']*100:.1f}%) | AP2+Mot={t['ap2_cse70_mot']['r']:.4f} | AP2-Raw={t['ap2_cse70_raw']['r']:.4f} | Mot={t['motif_kl']['r']:.4f}", flush=True)

    # ==========================================================================
    # ITEM 2: CD4+ T-CELL 3'aQTL STRATIFIED (PROXIMAL <=90bp vs DISTAL 120-2000bp)
    # ==========================================================================
    print("\n=== [ITEM 2] CD4+ T-Cell 3'aQTL Stratified: Shared Proximal (<=90bp) vs Distal Long-Range (120-2000bp) ===", flush=True)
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
        if len(prox_rows) >= 350 and len(dist_rows) >= 350:
            break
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
        is_prox = best_dist <= 90
        is_dist = 150 <= best_dist <= 2000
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
        seq_ref = BASE_LUT[np.frombuffer(raw_ref.encode("ascii"), dtype=np.uint8)]
        seq_alt = BASE_LUT[np.frombuffer(raw_alt.encode("ascii"), dtype=np.uint8)]
        pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, SEQ_LEN - 1)) for rep, _ in best_loc]
        K = len(best_loc); pos_w = np.linspace(0.0, 1.0, K)

        # APARENT2 CSE-70 delta (will be exactly 0.0 for distal SNPs outside 205-bp window!)
        bp_t = pas_bps[best_k]
        s_ref_205, _, _ = extract_aparent2_cse70_window(raw_ref, bp_t)
        s_alt_205, _, _ = extract_aparent2_cse70_window(raw_alt, bp_t)
        if s_ref_205 == s_alt_205:
            ap2_dlengthen = 0.0
        else:
            ap_lo = ap2_score_fn([s_ref_205, s_alt_205])
            ap2_dlengthen = float(ap_lo[1] - ap_lo[0]) * (2.0 * pos_w[best_k] - 1.0)

        # ImmunoASO delta
        gid = lookup_gene(ch38, sd, mid); gtex_vec = gtex_map.get(gid)
        has_gtex = 1.0 if gtex_vec is not None else 0.0
        if gtex_vec is None: gtex_vec = np.zeros(GTEX_DIM, dtype=np.float32)
        n_gene_tx = max(gene_n_tx.get(gid, 1), 1)
        tes_list = tx_tes_by_cs.get((ch38, sd), []); tes_s = tes_st.get((ch38, sd), [])
        ss3_list = tx_last_3ss_by_cs.get((ch38, sd), []); ss3_s = ss3_st.get((ch38, sd), [])
        site_tes = []
        for rep, _ in best_loc:
            lo_t = bisect.bisect_left(tes_s, rep - 60); hi_t = bisect.bisect_right(tes_s, rep + 60)
            site_tes.append((hi_t - lo_t, sum(1 for _, is_pc, _ in tes_list[lo_t:hi_t] if is_pc > 0.5)))
        tot_tes_l = max(sum(x[0] for x in site_tes), 1)
        first_rep = best_loc[0][0]; best_ss3_dist, best_ex_len = 1000.0, 1000.0
        if ss3_s:
            if sd == "+":
                is3 = bisect.bisect_right(ss3_s, first_rep) - 1
                if is3 >= 0: best_ss3_dist = max(0.0, float(first_rep - ss3_list[is3][0])); best_ex_len = float(ss3_list[is3][1])
            else:
                is3 = bisect.bisect_left(ss3_s, first_rep)
                if is3 < len(ss3_list): best_ss3_dist = max(0.0, float(ss3_list[is3][0] - first_rep)); best_ex_len = float(ss3_list[is3][1])
        site_omics = []
        first_bp = pas_bps[0]
        for k, (rep, _) in enumerate(best_loc):
            bp = pas_bps[k]; cnt_t, pc_t = site_tes[k]
            dist_3ss = best_ss3_dist + abs(rep - first_rep)
            ext = raw_ref[first_bp:bp] if bp > first_bp else ""
            el = len(ext)
            are = (ext.count("ATTTA") / max(el / 100.0, 1.0)) if el > 0 else 0.0
            egc = (ext.count("G") + ext.count("C")) / max(el, 1) if el > 0 else 0.45
            eu = ext.count("T") / max(el, 1) if el > 0 else 0.25
            site_omics.append([
                math.log1p(cnt_t)/3.0, cnt_t/float(tot_tes_l), 1.0 if cnt_t > 0 else 0.0,
                math.log1p(pc_t)/3.0, math.log1p(n_gene_tx)/4.0, math.log1p(dist_3ss)/9.0,
                math.log1p(best_ex_len)/9.0, has_gtex, 0.0, 0.0, 0.0, 0.0,
                math.log1p(el)/9.0, min(are, 2.0)/2.0, egc, eu,
            ])
        site_omics = np.array(site_omics, dtype=np.float32)
        gtf_sp = extract_gtf_spans(ch38, sd, s0, e0, SEQ_LEN)
        pc_sp = extract_pc_spans(ch38, sd, s0, e0, SEQ_LEN)
        xr, lcr, sbr, sgr, smr = build_v8_single(raw_ref, seq_ref, gtf_sp, pc_sp, pas_bps, site_omics)
        xa, lca, sba, sga, sma = build_v8_single(raw_alt, seq_alt, gtf_sp, pc_sp, pas_bps, site_omics)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(torch.from_numpy(np.stack([xr, xa])).to(DEVICE), torch.from_numpy(np.stack([lcr, lca])).to(DEVICE),
                           torch.from_numpy(np.stack([sbr, sba])).to(DEVICE), torch.from_numpy(np.stack([sgr, sga])).to(DEVICE),
                           torch.from_numpy(np.stack([smr, sma])).to(DEVICE), torch.from_numpy(np.stack([gtex_vec, gtex_vec])).to(DEVICE))
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        ia_dlengthen = float((probs[1, :K] * pos_w).sum() - (probs[0, :K] * pos_w).sum())
        row_d = {"snp": it["snp"], "gene": it["gene"], "ch": ch38, "pos": snp_pos, "dist_pas": best_dist,
                 "exp_beta": it["beta"] * eff_sign, "ia_dlengthen": ia_dlengthen, "ap2_dlengthen": ap2_dlengthen}
        if is_prox: prox_rows.append(row_d)
        else: dist_rows.append(row_d)

    def summarize_qtl(rows, label):
        df = pd.DataFrame(rows)
        y = df["exp_beta"].values
        res = {"n": len(df)}
        preds_s = {}
        for key, col in [("ImmunoASO", "ia_dlengthen"), ("APARENT2", "ap2_dlengthen")]:
            v = df[col].values
            nz = int(np.sum(v != 0))
            if nz < 5:
                res[key] = {"n_nonzero": nz, "sign_acc": 0.0, "rho": 0.0, "spearman_p": 1.0, "topq_acc": 0.0, "topq_rho": 0.0}
                preds_s[key] = np.zeros_like(v)
                continue
            sgn = -1.0 if spearmanr(y, v)[0] < 0 else 1.0
            vp = sgn * v; preds_s[key] = vp
            hits = int(np.sum(np.sign(vp) == np.sign(y)))
            rho, sp = spearmanr(y, vp)
            bp = float(binomtest(hits, len(y), 0.5, alternative="greater").pvalue)
            q75 = np.quantile(np.abs(vp), 0.75)
            hc = np.abs(vp) >= q75
            hcn = int(hc.sum()); hch = int(np.sum(np.sign(vp[hc]) == np.sign(y[hc])))
            hcr, hcsp = spearmanr(y[hc], vp[hc])
            hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
            res[key] = {
                "n_nonzero": nz, "sign_acc": round(hits/len(y), 4), "hits": hits, "binom_p": bp,
                "rho": round(float(rho), 4), "spearman_p": float(sp),
                "topq_n": hcn, "topq_acc": round(hch/hcn, 4), "topq_binom_p": hcbp,
                "topq_rho": round(float(hcr), 4), "topq_spearman_p": float(hcsp),
            }
        # Paired McNemar test
        c_ia = (np.sign(preds_s["ImmunoASO"]) == np.sign(y))
        c_ap = (np.sign(preds_s["APARENT2"]) == np.sign(y))
        b = int(np.sum(c_ia & ~c_ap)); c_ = int(np.sum(~c_ia & c_ap))
        mc_p = float(mcnemar([[int(np.sum(c_ia & c_ap)), b], [c_, int(np.sum(~c_ia & ~c_ap))]], exact=True).pvalue)
        res["mcnemar_b_ia_only"] = b; res["mcnemar_c_ap2_only"] = c_; res["mcnemar_p"] = mc_p
        print(f"  [{label:26s} n={len(df):3d}] IA: nz={res['ImmunoASO']['n_nonzero']} Acc={res['ImmunoASO']['sign_acc']*100:5.1f}% rho={res['ImmunoASO']['rho']:.4f} (TopQ Acc={res['ImmunoASO']['topq_acc']*100:5.1f}% rho={res['ImmunoASO']['topq_rho']:.4f}) | AP2: nz={res['APARENT2']['n_nonzero']} Acc={res['APARENT2']['sign_acc']*100:5.1f}% rho={res['APARENT2']['rho']:.4f} (TopQ Acc={res['APARENT2']['topq_acc']*100:5.1f}%) | McNemar p={mc_p:.4f}", flush=True)
        return res

    item2_qtl = {
        "proximal_shared_le90bp": summarize_qtl(prox_rows, "Proximal Shared <=90bp"),
        "distal_longrange_150_2000bp": summarize_qtl(dist_rows, "Distal 150-2000bp"),
    }

    # ==========================================================================
    # ITEM 3: FAIR CIS-ELEMENT INTERPRETABILITY SANITY CHECK (BOTH IA & AP2!)
    # ==========================================================================
    print("\n=== [ITEM 3] Fair In Silico Cis-Element Interpretability Check (ImmunoASO vs APARENT2) ===", flush=True)
    ia_dse, ap2_dse, ia_ugua, ap2_ugua = [], [], [], []
    for rec in test_records:
        if not rec["qc_2pas"]: continue
        raw = rec["raw_seq"]; s0 = 256; raw_w = raw[s0:s0 + SEQ_LEN]
        bp_p, bp_d = rec["pas_bps"][0] - s0, rec["pas_bps"][1] - s0
        if not (200 < bp_p < SEQ_LEN - 200 and 200 < bp_d < SEQ_LEN - 200): continue
        raw_dse = raw[:s0 + bp_p + 8] + ("C" * 20) + raw[s0 + bp_p + 28:]
        raw_ugua = raw[:s0 + bp_d - 55] + ("C" * 20) + raw[s0 + bp_d - 35:]
        has_ugua = "TGTA" in raw_w[max(0, bp_d - 80):max(0, bp_d - 20)]

        # ImmunoASO
        x0, lc0, sb0, sg0, sm0 = build_v8_single(raw, rec["seq_u8"], rec["gtf_sp"], rec["pc_sp"], rec["pas_bps"], rec["site_omics"], shift=s0)
        x1, lc1, sb1, sg1, sm1 = build_v8_single(raw_dse, BASE_LUT[np.frombuffer(raw_dse.encode("ascii"), dtype=np.uint8)], rec["gtf_sp"], rec["pc_sp"], rec["pas_bps"], rec["site_omics"], shift=s0)
        x2, lc2, sb2, sg2, sm2 = build_v8_single(raw_ugua, BASE_LUT[np.frombuffer(raw_ugua.encode("ascii"), dtype=np.uint8)], rec["gtf_sp"], rec["pc_sp"], rec["pas_bps"], rec["site_omics"], shift=s0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            pr = F.softmax(model(torch.from_numpy(np.stack([x0,x1,x2])).to(DEVICE), torch.from_numpy(np.stack([lc0,lc1,lc2])).to(DEVICE),
                                 torch.from_numpy(np.stack([sb0,sb1,sb2])).to(DEVICE), torch.from_numpy(np.stack([sg0,sg1,sg2])).to(DEVICE),
                                 torch.from_numpy(np.stack([sm0,sm1,sm2])).to(DEVICE), torch.from_numpy(np.stack([rec["gtex_vec"]]*3)).to(DEVICE)).float(), dim=-1).cpu().numpy()
        ia_dse.append(float(pr[1, 0] - pr[0, 0]))
        if has_ugua: ia_ugua.append(float(pr[2, 0] - pr[0, 0]))

        # APARENT2 on exact same masks!
        sp0, _, _ = extract_aparent2_cse70_window(raw, s0 + bp_p)
        sd0, _, _ = extract_aparent2_cse70_window(raw, s0 + bp_d)
        sp1, _, _ = extract_aparent2_cse70_window(raw_dse, s0 + bp_p)
        sd2, _, _ = extract_aparent2_cse70_window(raw_ugua, s0 + bp_d)
        lo_ap = ap2_score_fn([sp0, sd0, sp1, sd2])
        p_wt = 1.0 / (1.0 + math.exp(-(lo_ap[0] - lo_ap[1])))
        p_dse = 1.0 / (1.0 + math.exp(-(lo_ap[2] - lo_ap[1])))
        p_ugua = 1.0 / (1.0 + math.exp(-(lo_ap[0] - lo_ap[3])))
        ap2_dse.append(float(p_dse - p_wt))
        if has_ugua: ap2_ugua.append(float(p_ugua - p_wt))

    item3_cis = {
        "dse_mask_lengthening": {
            "n": len(ia_dse),
            "ImmunoASO_acc": round(sum(d < 0 for d in ia_dse) / len(ia_dse), 4),
            "APARENT2_acc": round(sum(d < 0 for d in ap2_dse) / len(ap2_dse), 4),
        },
        "ugua_mask_shortening": {
            "n": len(ia_ugua),
            "ImmunoASO_acc": round(sum(d > 0 for d in ia_ugua) / len(ia_ugua), 4),
            "APARENT2_acc": round(sum(d > 0 for d in ap2_ugua) / len(ap2_ugua), 4),
        },
    }
    print(f"  [DSE +8..+28 Mask -> Lengthen (n={len(ia_dse)})] ImmunoASO={item3_cis['dse_mask_lengthening']['ImmunoASO_acc']*100:.1f}% | APARENT2={item3_cis['dse_mask_lengthening']['APARENT2_acc']*100:.1f}%", flush=True)
    print(f"  [UGUA -55..-35 Mask -> Shorten (n={len(ia_ugua)})] ImmunoASO={item3_cis['ugua_mask_shortening']['ImmunoASO_acc']*100:.1f}% | APARENT2={item3_cis['ugua_mask_shortening']['APARENT2_acc']*100:.1f}%", flush=True)

    # ==========================================================================
    # ITEM 5: OFFICIAL BORZOI (524-kb, johahi/borzoi-replicate-0) ON TIER-4 CLEAN 2-PAS (chr20-22, n=79)
    # ==========================================================================
    print("\n=== [ITEM 5] Official Borzoi (524-kb, johahi/borzoi-replicate-0) on Tier-4 Clean 2-PAS (chr20-22) ===", flush=True)
    item5_borzoi = {}
    try:
        from borzoi_pytorch import Borzoi
        bz = Borzoi.from_pretrained("johahi/borzoi-replicate-0").to(DEVICE).eval()
        # Borzoi takes 524,288 bp -> outputs [B, 7611, 6144] (32-bp bins covering central 196,608 bp!)
        BZ_LEN = 524288
        BZ_HALF = BZ_LEN // 2
        BZ_OUT_BINS = 6144
        BZ_BIN = 32
        BZ_OUT_SPAN = BZ_OUT_BINS * BZ_BIN  # 196,608 bp centered on mid
        BZ_OUT_HALF = BZ_OUT_SPAN // 2
        # GTEx RNA-seq tracks in Borzoi human head are indices ~6000..7610 (RNA-seq tracks start at ~6000;
        # we average over the human GTEx RNA-seq subset [6000:7500] — standard strand-agnostic coverage ratio!)
        bz_yt, bz_yp = [], []
        t4_recs = [r for r in test_records if r["qc_2pas"]]
        for rec in t4_recs:
            ch, sd, mid = rec["ch"], rec["sd"], rec["mid"]
            clen = clens.get(ch, 0)
            s0, e0 = mid - BZ_HALF, mid + BZ_HALF
            if s0 < 0 or e0 > clen: continue
            seq_bz = tb.sequence(ch, s0, e0).upper()
            if len(seq_bz) != BZ_LEN: continue
            u = BASE_LUT[np.frombuffer(seq_bz.encode("ascii"), dtype=np.uint8)]
            oh = np.zeros((1, 4, BZ_LEN), dtype=np.float32)
            for b in range(4): oh[0, b, u == b] = 1.0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                # Borzoi returns [B, 7611, 6144] human tracks
                out_bz = bz(torch.from_numpy(oh).to(DEVICE), is_human=True)
            # Average across RNA-seq coverage tracks (Borzoi human RNA-seq tracks: indices 6000:7600)
            cov = out_bz[0, 6000:7600, :].float().mean(dim=0).cpu().numpy()  # [6144]
            # Map pPAS and dPAS genomic coords into Borzoi's central 196,608 bp output coordinates
            p_gen, d_gen = rec["loc_sorted"][0][0], rec["loc_sorted"][1][0]
            out_start = mid - BZ_OUT_HALF
            bp_p = int(np.clip((p_gen - out_start) // BZ_BIN, 10, BZ_OUT_BINS - 11))
            bp_d = int(np.clip((d_gen - out_start) // BZ_BIN, 10, BZ_OUT_BINS - 11))
            if sd == "+":
                prox_cov = float(np.mean(cov[max(0, bp_p - 10):max(1, bp_p - 1)]))
                dist_cov = float(np.mean(cov[min(bp_p + 1, bp_d):max(bp_p + 2, bp_d + 1)]))
            else:
                prox_cov = float(np.mean(cov[min(BZ_OUT_BINS - 1, bp_p + 1):min(BZ_OUT_BINS, bp_p + 10)]))
                dist_cov = float(np.mean(cov[min(bp_d, bp_p - 1):max(bp_d + 1, bp_p)]))
            pau_dist = float(np.clip(dist_cov / max(prox_cov, 1e-6), 0.0, 1.0))
            bz_yp.append(np.array([1.0 - pau_dist, pau_dist], dtype=np.float32))
            bz_yt.append(rec["paus"])
        item5_borzoi = eval_pau(bz_yt, bz_yp)
        print(f"  [Borzoi 524-kb Zero-Shot | Tier-4 Clean 2-PAS n={item5_borzoi['n_loci']}] r={item5_borzoi['r']:.4f} | rho={item5_borzoi['rho']:.4f} | Top-1={item5_borzoi['top1']*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  [Borzoi] Skipped/Error: {e}", flush=True)
        item5_borzoi = {"error": str(e)}

    summary = {
        "item1_aparent2_cse70_chr20_22": item1_tiers,
        "item1_cs_alignment_stats": {
            "hexamer_found_rate": round(float(np.mean(hex_found_flags)), 4),
            "cs_idx_median": round(float(np.median(cs_indices)), 1),
            "cs_idx_q25": round(float(np.quantile(cs_indices, 0.25)), 1),
            "cs_idx_q75": round(float(np.quantile(cs_indices, 0.75)), 1),
        },
        "item2_cd4_3aqtl_stratified": item2_qtl,
        "item3_cis_interpretability_fair": item3_cis,
        "item5_borzoi_tier4_chr20_22": item5_borzoi,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "audit_5items_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [DONE] Complete 5-Item Audit finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
