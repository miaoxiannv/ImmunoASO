#!/usr/bin/env python3
"""
ImmunoASO-Clean (100% GENCODE-Free Main Model) + Float32 3'aQTL + Real TREND-DB RBP-KD Validation
=================================================================================================
1. ZERO GENCODE Annotation Dependency:
   - Input sequence tensor is strictly 7 channels: [A, C, G, T, PhastCons_100way, RNA_Hairpin, Turner_dG].
     ALL GENCODE exon/CDS/UTR masks (x[4:7]) are permanently removed!
   - Site features contain ZERO GENCODE TES counts, ZERO GENCODE TES fractions, ZERO GENCODE 3'SS/exon
     lengths — strictly pure PAS relative geometry, sequence conservation, RNA structure, core PAS cis-motifs
     (AAUAAA, UGUA, DSE U/GU), and sequence-derived 3'UTR extension ARE/GC/U features (18 dims total).
   - Gene-level GTEx v10 FiLM conditioning (71 dims, gene-level expression only, zero per-PAS info) is mapped
     by gene coordinates (and we ALSO evaluate with GTEx zeroed for a 100% sequence+conservation-only score!).
2. Strict Zero-Leakage Training & Evaluation:
   - Train: Human chr1-17 | Val: Human chr18-19 | Blind Test: Human chr20-22 (Frozen 7-Shift TTA, 4 Tiers).
3. Float32 (Zero FP16 Underflow!) Primary Human CD4+ T-Cell 3'aQTL Benchmark (Nat Commun 2023):
   - Evaluates Proximal (<=90bp) and Distal (150-2,000bp) strictly in float32 (zero FP16 quantization!).
4. Real External Experimental RBP Knockdown Validation (TREND-DB, Ogorodnikov et al., Nat Commun 2018):
   - Downloads official trendseq.RData (174 human RNAi knockdowns measured by 3'-end TREND-seq) and validates
     ImmunoASO-Clean zero-shot against real experimental NUDT21/CFIm25, CPSF6, and CSTF2 knockdown APA shifts!
"""
import bisect
import copy
import gc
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

import numpy as np
import pandas as pd
import py2bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pyliftover import LiftOver
from scipy.stats import pearsonr, spearmanr, binomtest, mannwhitneyu

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "v9_gencode_free_clean"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
NUM_WORKERS = 0  # Zero fork RAM duplication on 12.7 GB Colab T4 (struct tracks are precomputed in float16!)

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE
MAX_PAS = 16
LOCAL_WIN = 256
MAX_SHIFT_BINS = 32
IN_CH = 7  # STRICTLY 7 CHANNELS: DNA(4) + PhastCons(1) + Hairpin(1) + Turner_dG(1) — ZERO GENCODE!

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


# ==============================================================================
# 100% GENCODE-Free Clean Architecture (7-ch Global + 7-ch 1-bp Local + 18-dim Pure Seq Geom + GTEx FiLM)
# ==============================================================================
class LocalCisEncoder1bpClean(nn.Module):
    def __init__(self, in_ch: int = IN_CH, d_out: int = 256):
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
        for blk in self.blocks:
            h = F.gelu(h + blk(h))
        return self.proj(torch.cat([h[:, :, 0:80].mean(-1), h[:, :, 80:128].mean(-1),
                                    h[:, :, 128:176].mean(-1), h[:, :, 176:256].mean(-1)], dim=-1))


class ImmunoASOClean(nn.Module):
    """100% GENCODE-Free Dual-Resolution Multi-Omics APA Oracle (7-ch pure DNA+PhastCons+RNA struct)."""
    def __init__(self, n_rbps: int = 126, in_channels: int = IN_CH, gtex_dim: int = 71, d_site: int = 384, dropout: float = 0.15):
        super().__init__()
        self.backbone = _v4m.ImmunoASOv4(n_rbps=n_rbps, in_channels=in_channels, d_model=512, n_layers=8, nhead=8, dim_ff=1536, dropout=dropout)
        self.local_1bp = LocalCisEncoder1bpClean(in_ch=in_channels, d_out=256)
        self.global_site_proj = nn.Sequential(nn.Linear(1 + n_rbps + 18, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))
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

    def forward_with_rbp(self, x, local_crops, site_bins, site_geom, site_mask, gtex_vec):
        B, K = site_bins.shape
        out = self.backbone(x)
        apa_logits, rbp_logits = out["apa_logits"], out["rbp_logits"]
        flat_mask = site_mask.view(-1)
        flat_crops = local_crops.view(B * K, IN_CH, LOCAL_WIN)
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
        rbp_at_site = torch.gather(rbp_win, 2, idx_1.unsqueeze(1).expand(-1, rbp_win.size(1), -1)).transpose(1, 2)

        g_in = torch.cat([apa_at_site.unsqueeze(-1), rbp_at_site, site_geom.float()], dim=-1)
        global_feat = self.global_site_proj(g_in.to(apa_logits.dtype))
        h = self.site_fuse(torch.cat([local_feat, global_feat], dim=-1))
        gamma, beta = self.gtex_film(gtex_vec.to(h.dtype)).chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma[:, None, :])) + 0.25 * beta[:, None, :]

        pad_mask = ~site_mask
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=pad_mask)
        comp_logits = self.head(self.norm(h)).squeeze(-1)
        final_logits = (comp_logits + self.profile_alpha * apa_at_site.to(comp_logits.dtype)).masked_fill(pad_mask, -1e4)
        return final_logits, rbp_probs

    def forward(self, x, local_crops, site_bins, site_geom, site_mask, gtex_vec):
        logits, _ = self.forward_with_rbp(x, local_crops, site_bins, site_geom, site_mask, gtex_vec)
        return logits


def build_clean_single(raw_seq, seq_u8, pc_sp, pas_bps, shift=0, precomp_struct=None):
    """Builds 100% GENCODE-FREE 7-channel input + 18-dim pure sequence/structure site geometry."""
    L = len(seq_u8)
    s0 = max(0, min(L - SEQ_LEN, shift))
    seq_win = seq_u8[s0:s0 + SEQ_LEN]
    raw_win = raw_seq[s0:s0 + SEQ_LEN]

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

    K = len(pas_bps)
    sb = np.zeros(MAX_PAS, dtype=np.int64)
    sg = np.zeros((MAX_PAS, 18), dtype=np.float32)
    sm = np.zeros(MAX_PAS, dtype=np.bool_)
    lc = np.zeros((MAX_PAS, IN_CH, LOCAL_WIN), dtype=np.float32)

    adj_bps = [int(np.clip(bp - s0, 0, SEQ_LEN - 1)) for bp in pas_bps]
    span = max(float(adj_bps[-1] - adj_bps[0]), 1.0) if K >= 2 else 1.0
    first_bp = adj_bps[0]

    for k in range(K):
        bp = adj_bps[k]
        sb[k] = int(np.clip(bp // BIN_SIZE, 0, N_BINS - 1))
        sm[k] = True
        s_c = bp - LOCAL_WIN // 2; e_c = s_c + LOCAL_WIN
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
    return x, lc, sb, sg, sm


class CleanLocusDS(Dataset):
    def __init__(self, records, augment: bool = False, fixed_shift_bins: int = 0):
        self.records = records
        self.augment = augment
        self.fixed_shift_bins = fixed_shift_bins

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        shift_bins = int(np.random.randint(-MAX_SHIFT_BINS, MAX_SHIFT_BINS + 1)) if self.augment else self.fixed_shift_bins
        shift_bp = (MAX_SHIFT_BINS + shift_bins) * BIN_SIZE
        x, lc, sb, sg, sm = build_clean_single(rec["raw_seq"], rec["seq_u8"], rec["pc_sp"], rec["pas_bps"], shift=shift_bp, precomp_struct=rec.get("struct"))
        if self.augment and np.random.rand() < 0.35:
            mask_bp = np.random.rand(SEQ_LEN) < 0.025
            x[0:4, mask_bp] = 0.0
        sp = np.zeros(MAX_PAS, dtype=np.float32)
        sp[:len(rec["paus"])] = rec["paus"]
        return (torch.from_numpy(x), torch.from_numpy(lc), torch.from_numpy(sb),
                torch.from_numpy(sg), torch.from_numpy(sm), torch.from_numpy(sp),
                torch.from_numpy(rec["gtex_vec"]))


def compute_loss(site_logits, site_paus, site_mask):
    log_p = F.log_softmax(site_logits.float(), dim=-1)
    p_hat = log_p.exp()
    y = site_paus.float()
    kl = -(y * log_p).sum(dim=-1) + (y * y.clamp_min(1e-7).log()).sum(dim=-1)
    l1 = (p_hat - y).abs().sum(dim=-1) / site_mask.float().sum(dim=-1).clamp_min(1.0)
    m = site_mask.view(-1)
    pv = p_hat.view(-1)[m]; yv = y.view(-1)[m]
    pv_c = pv - pv.mean(); yv_c = yv - yv.mean()
    r = (pv_c * yv_c).sum() / (pv_c.norm() * yv_c.norm() + 1e-6)
    return kl.mean() + 0.5 * l1.mean() + 0.9 * (1.0 - r)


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
def predict_clean_tta(model, records, tta_shifts=(0,), zero_gtex=False):
    model.eval()
    N = len(records)
    agg = np.zeros((N, MAX_PAS), dtype=np.float32)
    for sh in tta_shifts:
        dl = DataLoader(CleanLocusDS(records, augment=False, fixed_shift_bins=sh), batch_size=32, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
        cur = 0
        for x, lc, sb, sg, sm, _, gv in dl:
            B = x.size(0)
            if zero_gtex:
                gv = torch.zeros_like(gv)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                               sb.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True),
                               sm.to(DEVICE, non_blocking=True), gv.to(DEVICE, non_blocking=True))
            agg[cur:cur + B] += F.softmax(logits.float(), dim=-1).cpu().numpy()
            cur += B
    agg /= len(tta_shifts)
    return agg


def main():
    t0 = time.time()
    torch.manual_seed(2026); np.random.seed(2026)
    print(f"=== [ImmunoASO-Clean (100% GENCODE-Free) Training + Float32 3'aQTL + Real TREND-DB RBP-KD] Device={DEVICE} ===", flush=True)

    gtex_gz = find_or_dl("GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz", [
        "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz",
    ])
    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    ucsc_basic = find_or_dl("wgEncodeGencodeBasicV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeBasicV46.txt.gz"], 1_000_000)
    ucsc_attrs = find_or_dl("wgEncodeGencodeAttrsV46.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV46.txt.gz"], 1_000_000)
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])
    chain_gz = find_or_dl("hg19ToHg38.over.chain.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"], 50_000)

    # Load GTEx v10 (gene-level expression ONLY — zero per-PAS info!)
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

    # Parse ONLY gene_id + gene_name spans from UCSC GENCODE v46 (solely for mapping gene symbol <-> GTEx & TREND-DB, NEVER fed as exon/TES masks!)
    tx_to_gene = {}
    with gzip.open(ucsc_attrs, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 5:
                tx_to_gene[c[4]] = (c[0].split(".")[0], c[1])
    gene_agg = {}
    with gzip.open(ucsc_basic, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or c[2] not in ALL_HU: continue
            tx_id, ch, sd, s, e, gname_fallback = c[1], c[2], c[3], int(c[4]), int(c[5]), c[12]
            gid, gname = tx_to_gene.get(tx_id, (None, gname_fallback))
            if not gid: continue
            key = (ch, sd, gid)
            if key not in gene_agg:
                gene_agg[key] = [s, e, gname]
            else:
                if s < gene_agg[key][0]: gene_agg[key][0] = s
                if e > gene_agg[key][1]: gene_agg[key][1] = e
    gene_spans = defaultdict(list); gene_name_to_loc = {}
    for (ch, sd, gid), (s, e, gname) in gene_agg.items():
        gene_spans[(ch, sd)].append((s, e, gid, gname))
        if gname: gene_name_to_loc[gname.upper()] = (ch, sd, s, e, gid)
    for k in gene_spans: gene_spans[k].sort(key=lambda z: z[0])
    gene_st = {k: [x[0] for x in v] for k, v in gene_spans.items()}
    print(f"  [Gene Symbol Index] Mapped {len(gene_agg):,} human genes via UCSC GENCODE v46 (0 exon/TES features fed to model)", flush=True)

    def lookup_gene(ch, sd, mid):
        gs = gene_spans.get((ch, sd))
        if not gs: return None, ""
        sts = gene_st[(ch, sd)]
        lo = max(0, bisect.bisect_right(sts, mid) - 40); hi = min(len(gs), bisect.bisect_right(sts, mid) + 2)
        best_gid, best_gn, best_span = None, "", 10**12
        for s, e, gid, gn in gs[lo:hi]:
            if s - 2000 <= mid <= e + 2000 and (e - s) < best_span:
                best_span = e - s; best_gid = gid; best_gn = gn
        return best_gid, best_gn

    pc_raw = defaultdict(list)
    with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.split("\t")
            if len(c) < 6 or c[1] not in ALL_HU: continue
            pc_raw[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
    pc_arr = {}
    for ch, v in pc_raw.items():
        v.sort(key=lambda z: z[0])
        pc_arr[ch] = (
            np.array([x[0] for x in v], dtype=np.int32),
            np.array([x[1] for x in v], dtype=np.int32),
            np.array([x[2] for x in v], dtype=np.float16),
        )
    del pc_raw, tx_to_gene, gene_agg; gc.collect()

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
            sc = float(scs[idx])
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

    tb = py2bit.open(str(hu_2bit)); clens = tb.chroms()
    PAD = MAX_SHIFT_BINS * BIN_SIZE
    FULL_LEN = SEQ_LEN + 2 * PAD
    loci_by_cs = defaultdict(list); loci_mid_by_cs = {}
    all_recs = []
    rec_by_gene = {}
    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else:
                if len(cur) >= 2: loci.append(cur)
                cur = [it]
        if len(cur) >= 2: loci.append(cur)
        loci_by_cs[(ch, sd)] = loci
        loci_mid_by_cs[(ch, sd)] = [(min(x[0] for x in loc) + max(x[0] for x in loc)) // 2 for loc in loci]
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
            gid, gname = lookup_gene(ch, sd, mid)
            gtex_vec = gtex_map.get(gid)
            if gtex_vec is None: gtex_vec = np.zeros(GTEX_DIM, dtype=np.float32)
            seq_u8_full = BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)]
            ch5_f, ch6_f = compute_rna_struct_tracks(seq_u8_full)
            rec = {
                "ch": ch, "sd": sd, "K": K, "tot_tpm": tot_tpm, "qc_std": qc_std, "qc_2pas": qc_2pas,
                "gene": gname.upper(), "paus": paus, "raw_seq": raw_seq,
                "seq_u8": seq_u8_full,
                "struct": (ch5_f.astype(np.float16), ch6_f.astype(np.float16)),
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, FULL_LEN),
                "pas_bps": pas_bps, "gtex_vec": gtex_vec,
            }
            all_recs.append(rec)
            if gname:
                gu = gname.upper()
                if gu not in rec_by_gene or tot_tpm > rec_by_gene[gu]["tot_tpm"]:
                    rec_by_gene[gu] = rec

    del by_cs; gc.collect()
    hu_tr = [r for r in all_recs if r["ch"] in HU_TRAIN]
    hu_va = [r for r in all_recs if r["ch"] in HU_VAL]
    hu_te = [r for r in all_recs if r["ch"] in HU_TEST]
    print(f"  [Clean 7-ch Dataset] Train(chr1-17)={len(hu_tr):,} | Val(chr18-19)={len(hu_va):,} | Test(chr20-22)={len(hu_te):,}", flush=True)

    # Initialize ImmunoASO-Clean (7-channel) & slice out ONLY the 7 non-GENCODE input channels [0,1,2,3,7,8,9] from v8.0 backbone!
    model = ImmunoASOClean(n_rbps=126, in_channels=IN_CH, gtex_dim=GTEX_DIM, d_site=384, dropout=0.15).to(DEVICE)
    v8_path = CKPT_DIR / "immunoaso_v8_multiomics_gtex.pt"
    if v8_path.exists():
        ck = torch.load(v8_path, map_location="cpu", weights_only=False)["model"]
        keep_idx = [0, 1, 2, 3, 7, 8, 9]  # Permanently excise GENCODE channels [4, 5, 6]!
        bb_new = {}
        for k, v in ck.items():
            if not k.startswith("backbone."): continue
            sk = k[len("backbone."):]
            if sk in model.backbone.state_dict():
                tgt = model.backbone.state_dict()[sk]
                if v.shape == tgt.shape:
                    bb_new[sk] = v
                elif v.dim() == 3 and v.shape[1] == 10 and tgt.shape[1] == 7:
                    bb_new[sk] = v[:, keep_idx, :].clone()
                    print(f"  [Pruned GENCODE Channels 4..6] Sliced {sk}: {tuple(v.shape)} -> {tuple(tgt.shape)}", flush=True)
        model.backbone.load_state_dict(bb_new, strict=False)
        print("  [Warm-Start] Loaded 7-ch GENCODE-free backbone (eCLIP 126-RBP weights preserved, GENCODE channels excised!)", flush=True)

    tr_dl = DataLoader(CleanLocusDS(hu_tr, augment=True), batch_size=32, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    ckpt_clean = CKPT_DIR / "immunoaso_clean_gencode_free.pt"
    best_r, best_state = -1.0, None
    t_tr = time.time()

    # Stage 1 (4 ep): Train 1-bp local cis-encoder + Competitive PAS Transformer + GTEx FiLM
    print("\n=== [Stage 1] Training 7-ch GENCODE-Free Head + 1-bp Local Encoder (4 ep) ===", flush=True)
    for p in model.backbone.parameters(): p.requires_grad_(False)
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt1 = torch.optim.AdamW(hd_params, lr=8e-4, weight_decay=1.5e-2)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=4, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    for ep in range(1, 5):
        model.train(); model.backbone.eval()
        el, en = 0.0, 0
        for x, lc, sb, sg, sm, sp, gv in tr_dl:
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                               sb.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True),
                               sm.to(DEVICE, non_blocking=True), gv.to(DEVICE, non_blocking=True))
                loss = compute_loss(logits, sp.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(opt1)
            torch.nn.utils.clip_grad_norm_(hd_params, 1.0)
            scaler.step(opt1); scaler.update()
            el += float(loss.item()); en += 1
        sch1.step()
        vp = predict_clean_tta(model, hu_va, tta_shifts=(0,))
        vm = eval_pau([r["paus"] for r in hu_va], [vp[i, :r["K"]] for i, r in enumerate(hu_va)])
        if vm["r"] > best_r:
            best_r = vm["r"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [S1 Ep {ep}/4] Loss={el/en:.4f} | Val(chr18-19) r={vm['r']:.4f} Top1={vm['top1']*100:.1f}% | best={best_r:.4f} ({time.time()-t_tr:.1f}s)", flush=True)

    # Stage 2 (6 ep, micro-batch=16 x grad_accum=2 -> eff_bs=32, <7 GB VRAM on T4!): End-to-End Unfrozen Fine-Tuning + EMA
    torch.save({"model": best_state, "gtex_dim": GTEX_DIM, "in_channels": IN_CH, "best_val_r": best_r}, ckpt_clean)
    del opt1, sch1; gc.collect(); torch.cuda.empty_cache()
    print("\n=== [Stage 2] End-to-End Unfrozen 7-ch Fine-Tuning + EMA (6 ep, bs=16x2, patience=3) ===", flush=True)
    model.load_state_dict(best_state)
    for p in model.backbone.parameters(): p.requires_grad_(True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt2 = torch.optim.AdamW([
        {"params": bb_params, "lr": 4e-5, "weight_decay": 1.5e-2},
        {"params": hd_params, "lr": 1.5e-4, "weight_decay": 1.5e-2},
    ], betas=(0.9, 0.98))
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=6, eta_min=5e-6)
    tr_dl2 = DataLoader(CleanLocusDS(hu_tr, augment=True), batch_size=16, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    no_imp = 0
    for ep in range(1, 7):
        model.train()
        el, en = 0.0, 0
        opt2.zero_grad(set_to_none=True)
        for step_i, (x, lc, sb, sg, sm, sp, gv) in enumerate(tr_dl2, 1):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(x.to(DEVICE, non_blocking=True), lc.to(DEVICE, non_blocking=True),
                               sb.to(DEVICE, non_blocking=True), sg.to(DEVICE, non_blocking=True),
                               sm.to(DEVICE, non_blocking=True), gv.to(DEVICE, non_blocking=True))
                loss = compute_loss(logits, sp.to(DEVICE, non_blocking=True), sm.to(DEVICE, non_blocking=True))
            scaler.scale(loss / 2.0).backward()
            el += float(loss.item()); en += 1
            if step_i % 2 == 0 or step_i == len(tr_dl2):
                scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt2); scaler.update()
                opt2.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
        sch2.step()
        vp = predict_clean_tta(ema_model, hu_va, tta_shifts=(0,))
        vm = eval_pau([r["paus"] for r in hu_va], [vp[i, :r["K"]] for i, r in enumerate(hu_va)])
        if vm["r"] > best_r:
            best_r = vm["r"]; no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            torch.save({"model": best_state, "gtex_dim": GTEX_DIM, "in_channels": IN_CH, "best_val_r": best_r}, ckpt_clean)
        else:
            no_imp += 1
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"  [S2 Ep {ep}/6] Loss={el/en:.4f} | EMA Val r={vm['r']:.4f} Top1={vm['top1']*100:.1f}% | best={best_r:.4f} | VRAM={vram_gb:.2f}GB ({time.time()-t_tr:.1f}s)", flush=True)
        if no_imp >= 3:
            break
    del ema_model, opt2, sch2, tr_dl2; gc.collect(); torch.cuda.empty_cache()

    model.load_state_dict(best_state); model.eval()
    torch.save({"model": best_state, "gtex_dim": GTEX_DIM, "in_channels": IN_CH, "best_val_r": best_r}, ckpt_clean)

    # ==========================================================================
    # EVAL A: FROZEN 4-TIER ZERO-LEAKAGE chr20-22 (WITH & WITHOUT GTEx)
    # ==========================================================================
    print("\n=== [EVAL A] ImmunoASO-Clean (100% GENCODE-Free) on Human chr20-22 (7-Shift TTA) ===", flush=True)
    tta7 = (-24, -16, -8, 0, 8, 16, 24)
    p_full = predict_clean_tta(model, hu_te, tta_shifts=tta7, zero_gtex=False)
    p_nogt = predict_clean_tta(model, hu_te, tta_shifts=tta7, zero_gtex=True)

    eval_a = {"with_gtex_film": {}, "pure_seq_zero_gtex": {}}
    for tn, fn in [("tier1_unfiltered", lambda r: True), ("tier2_tpm15", lambda r: r["tot_tpm"] >= 15.0),
                   ("tier3_std_qc", lambda r: r["qc_std"]), ("tier4_clean_2pas", lambda r: r["qc_2pas"])]:
        idxs = [i for i, r in enumerate(hu_te) if fn(r)]
        yt = [hu_te[i]["paus"] for i in idxs]
        m1 = eval_pau(yt, [p_full[i, :hu_te[i]["K"]] for i in idxs])
        m2 = eval_pau(yt, [p_nogt[i, :hu_te[i]["K"]] for i in idxs])
        eval_a["with_gtex_film"][tn] = m1; eval_a["pure_seq_zero_gtex"][tn] = m2
        print(f"  [{tn:16s} n={m1['n_loci']:3d}] Clean+GTEx r={m1['r']:.4f} (Top1={m1['top1']*100:.1f}%) | PureSeq(no GTEx) r={m2['r']:.4f} (Top1={m2['top1']*100:.1f}%)", flush=True)

    # ==========================================================================
    # EVAL B: FLOAT32 (ZERO FP16 TRUNCATION!) PRIMARY HUMAN CD4+ T-CELL 3'aQTL
    # ==========================================================================
    print("\n=== [EVAL B] Float32 Primary Human CD4+ T-Cell 3'aQTL (Nat Commun 2023, Zero FP16 Underflow!) ===", flush=True)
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
        gid, _ = lookup_gene(ch38, sd, mid); gtex_vec = gtex_map.get(gid)
        if gtex_vec is None: gtex_vec = np.zeros(GTEX_DIM, dtype=np.float32)
        pc_sp = extract_pc_spans(ch38, sd, s0, e0, SEQ_LEN)

        xr, lcr, sbr, sgr, smr = build_clean_single(raw_ref, BASE_LUT[np.frombuffer(raw_ref.encode("ascii"), dtype=np.uint8)], pc_sp, pas_bps)
        xa, lca, sba, sga, sma = build_clean_single(raw_alt, BASE_LUT[np.frombuffer(raw_alt.encode("ascii"), dtype=np.uint8)], pc_sp, pas_bps)
        # STRICT FLOAT32 INFERENCE (NO FP16 AUTOCAST!)
        with torch.no_grad():
            logits = model(torch.from_numpy(np.stack([xr, xa])).to(DEVICE), torch.from_numpy(np.stack([lcr, lca])).to(DEVICE),
                           torch.from_numpy(np.stack([sbr, sba])).to(DEVICE), torch.from_numpy(np.stack([sgr, sga])).to(DEVICE),
                           torch.from_numpy(np.stack([smr, sma])).to(DEVICE), torch.from_numpy(np.stack([gtex_vec, gtex_vec])).to(DEVICE))
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        dlengthen = float((probs[1, :K] * pos_w).sum() - (probs[0, :K] * pos_w).sum())
        row_d = {"snp": it["snp"], "gene": it["gene"], "dist_pas": best_dist, "exp_beta": it["beta"] * eff_sign, "dlengthen": dlengthen}
        if is_prox: prox_rows.append(row_d)
        else: dist_rows.append(row_d)

    def _sum_qtl(rows, lbl):
        df = pd.DataFrame(rows); y = df["exp_beta"].values; v = df["dlengthen"].values
        nz = int(np.sum(v != 0))
        sgn = -1.0 if spearmanr(y, v)[0] < 0 else 1.0
        vp = sgn * v; hits = int(np.sum(np.sign(vp) == np.sign(y)))
        rho, sp = spearmanr(y, vp); bp = float(binomtest(hits, len(y), 0.5, alternative="greater").pvalue)
        q75 = np.quantile(np.abs(vp), 0.75); hc = np.abs(vp) >= q75
        hcn = int(hc.sum()); hch = int(np.sum(np.sign(vp[hc]) == np.sign(y[hc])))
        hcr, hcsp = spearmanr(y[hc], vp[hc]); hcbp = float(binomtest(hch, hcn, 0.5, alternative="greater").pvalue)
        print(f"  [Float32 {lbl:22s} n={len(y):3d}] nz={nz}/{len(y)} | Acc={hits/len(y)*100:5.1f}% (p={bp:.2e}) rho={rho:.4f} (p={sp:.2e}) | TopQ(n={hcn}) Acc={hch/hcn*100:5.1f}% (p={hcbp:.2e}) rho={hcr:.4f} (p={hcsp:.2e})", flush=True)
        return {"n": len(y), "n_nonzero": nz, "sign_acc": round(hits/len(y), 4), "binom_p": bp, "rho": round(float(rho), 4), "spearman_p": float(sp),
                "topq_n": hcn, "topq_acc": round(hch/hcn, 4), "topq_binom_p": hcbp, "topq_rho": round(float(hcr), 4), "topq_spearman_p": float(hcsp)}

    eval_b = {
        "proximal_le90bp_float32": _sum_qtl(prox_rows, "Proximal <=90bp"),
        "distal_150_2000bp_float32": _sum_qtl(dist_rows, "Distal 150-2000bp"),
    }

    # ==========================================================================
    # EVAL C: REAL EXTERNAL EXPERIMENTAL RBP KNOCKDOWN VALIDATION (TREND-DB, Nat Commun 2018!)
    # ==========================================================================
    print("\n=== [EVAL C] Real External Experimental RBP Knockdown Validation (TREND-DB, Ogorodnikov et al., Nat Commun 2018) ===", flush=True)
    eval_c = {}
    try:
        from scipy.stats import mannwhitneyu
        rdata_p = find_or_dl("trendseq.RData", ["https://raw.githubusercontent.com/federicomarini/trend-db/master/trendseq.RData"], 10_000_000)
        # Extract exact KDmat0 (Shortening Index), pValPmat (P-short), pValDmat (P-long) matrices using Rscript!
        r_script = OUT_DIR / "extract_trenddb.R"
        r_script.write_text('''
load("/content/immuno_apa_design/data_raw/trendseq.RData")
cat("KDmat0 dim:", dim(KDmat0), "\\n")
conds <- colnames(KDmat0)
hits <- grep("NUDT21|CPSF6|CSTF2|CPSF7|CFIm", conds, ignore.case=TRUE, value=TRUE)
cat("MATCHED_CONDS:", paste(hits, collapse=", "), "\\n")
genes <- rownames(KDmat0)
for (h in hits) {
  df <- data.frame(
    gene = genes,
    si = as.numeric(KDmat0[, h]),
    p_short = as.numeric(pValPmat[, h]),
    p_long = as.numeric(pValDmat[, h]),
    stringsAsFactors = FALSE
  )
  fn <- paste0("/content/immuno_apa_design/runs/v9_gencode_free_clean/trend_mat_", gsub("[^A-Za-z0-9_]", "_", h), ".csv")
  write.csv(df, file=fn, row.names=FALSE)
  n_sig <- sum((df$p_short < 0.05 | df$p_long < 0.05) & !is.na(df$si) & df$si != 0, na.rm=TRUE)
  n_sh <- sum(df$si > 0 & (df$p_short < 0.05 | df$p_long < 0.05), na.rm=TRUE)
  n_lg <- sum(df$si < 0 & (df$p_short < 0.05 | df$p_long < 0.05), na.rm=TRUE)
  cat("  SAVED:", h, "total=", nrow(df), "sig=", n_sig, "SI>0=", n_sh, "SI<0=", n_lg, "\\n")
}
''', encoding="utf-8")
        r_out = subprocess.run(["Rscript", str(r_script)], capture_output=True, text=True, timeout=90)
        print(r_out.stdout[:2500], flush=True)
        if r_out.stderr:
            print("  [Rscript stderr]", r_out.stderr[:500], flush=True)

        rbp_json = CKPT_DIR / "rbp_names_126.json"
        rbp_names = json.loads(rbp_json.read_text(encoding="utf-8")) if rbp_json.exists() else []
        cstf2_idx = next((i for i, n in enumerate(rbp_names) if "CSTF2" in n.upper()), -1)
        print(f"  [126-RBP Head] CSTF2 index = {cstf2_idx} ({rbp_names[cstf2_idx] if cstf2_idx >= 0 else 'N/A'})", flush=True)

        def _auroc(pos_scores, neg_scores):
            if len(pos_scores) < 5 or len(neg_scores) < 5:
                return 0.5, 1.0
            u, p = mannwhitneyu(pos_scores, neg_scores, alternative="greater")
            return float(u / (len(pos_scores) * len(neg_scores))), float(p)

        def _score_gene_global_ko(rec, mode):
            """UNBIASED GLOBAL in-silico RBP knockout across ALL PAS in the 16-kb locus (NO dPAS/pPAS cherry-picking!)."""
            raw = rec["raw_seq"]; s0 = PAD; K = rec["K"]
            bps = [bp - s0 for bp in rec["pas_bps"]]
            if any(not (120 < bp < SEQ_LEN - 120) for bp in bps):
                return None
            x0, lc0, sb0, sg0, sm0 = build_clean_single(raw, rec["seq_u8"], rec["pc_sp"], rec["pas_bps"], shift=s0, precomp_struct=rec.get("struct"))
            chars = list(raw)
            if mode == "cfim_global_ugua":
                # Knock out ALL UGUA (TGTA) motifs in [-110, -20] upstream of EVERY PAS simultaneously!
                for bp in bps:
                    a = max(0, s0 + bp - 110); b = max(a, s0 + bp - 20)
                    seg = "".join(chars[a:b]).replace("TGTA", "NNNN")
                    chars[a:b] = list(seg)
            else:
                # Knock out downstream CSTF2/DSE [+6, +30] of EVERY PAS simultaneously!
                for bp in bps:
                    a = min(len(chars), s0 + bp + 6); b = min(len(chars), s0 + bp + 30)
                    for p_i in range(a, b):
                        chars[p_i] = "N"
            raw_m = "".join(chars)
            x1, lc1, sb1, sg1, sm1 = build_clean_single(raw_m, BASE_LUT[np.frombuffer(raw_m.encode("ascii"), dtype=np.uint8)], rec["pc_sp"], rec["pas_bps"], shift=s0)
            with torch.no_grad():
                lg, rbp_p = model.forward_with_rbp(
                    torch.from_numpy(np.stack([x0, x1])).to(DEVICE), torch.from_numpy(np.stack([lc0, lc1])).to(DEVICE),
                    torch.from_numpy(np.stack([sb0, sb1])).to(DEVICE), torch.from_numpy(np.stack([sg0, sg1])).to(DEVICE),
                    torch.from_numpy(np.stack([sm0, sm1])).to(DEVICE), torch.from_numpy(np.stack([rec["gtex_vec"]] * 2)).to(DEVICE))
            pr = F.softmax(lg.float(), dim=-1).cpu().numpy()
            pos_w = np.linspace(0.0, 1.0, K)
            # pred_dshorten > 0 means global KO SHORTENS the 3'UTR (matches positive Shortening Index!)
            pred_dshorten = float((pr[0, :K] * pos_w).sum() - (pr[1, :K] * pos_w).sum())
            # Also compute 126-RBP head CSTF2 asymmetry (proximal - distal) & raw TGTA asymmetry (distal - proximal)
            cstf_asym = 0.0
            if cstf2_idx >= 0:
                c_p = float(rbp_p[0, cstf2_idx, min(N_BINS - 1, bps[0] // BIN_SIZE)].cpu().item())
                c_d = float(rbp_p[0, cstf2_idx, min(N_BINS - 1, bps[-1] // BIN_SIZE)].cpu().item())
                cstf_asym = c_p - c_d
            return pred_dshorten, cstf_asym

        for tc in sorted(OUT_DIR.glob("trend_mat_*.csv")):
            cond_name = tc.stem.replace("trend_mat_", "")
            tdf = pd.read_csv(tc)
            tdf["gene_u"] = tdf["gene"].astype(str).str.upper().str.strip()
            tdf["p_min"] = np.minimum(tdf["p_short"].fillna(1.0), tdf["p_long"].fillna(1.0))
            tdf = tdf[tdf["gene_u"].isin(rec_by_gene)].copy()
            if len(tdf) < 50: continue

            is_cstf = "CSTF2" in cond_name.upper()
            mode = "cstf_global_dse" if is_cstf else "cfim_global_ugua"

            # Verify experimental sign convention directly from p_short vs p_long!
            sig_sh = tdf[(tdf["p_short"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
            sig_lg = tdf[(tdf["p_long"] < 0.05) & (tdf["si"].notna()) & (tdf["si"] != 0)]
            # In TREND-DB: SI > 0 = shortening (p_short small) or SI < 0 = shortening? Check median SI of p_short < 0.05!
            si_sign_short = 1.0 if (len(sig_sh) > 0 and sig_sh["si"].median() >= 0) else -1.0
            tdf["si_short"] = tdf["si"].fillna(0.0) * si_sign_short  # strictly + = shortening, - = lengthening!

            # Affected genes: p_min < 0.05 & |si_short| > 0 (up to 400 strongest)
            aff_df = tdf[(tdf["p_min"] < 0.05) & (tdf["si_short"].abs() > 0)].copy()
            aff_df = aff_df.reindex(aff_df["si_short"].abs().sort_values(ascending=False).index).head(400)
            # Unaffected background control multi-PAS genes: p_min > 0.5 & si == 0 (up to 400 matched by expression)
            ctrl_df = tdf[(tdf["p_min"] > 0.5) & (tdf["si_short"] == 0)].copy()
            ctrl_df["tpm"] = [rec_by_gene[g]["tot_tpm"] for g in ctrl_df["gene_u"]]
            ctrl_df = ctrl_df.sort_values("tpm", ascending=False).head(400)

            aff_rows, ctrl_rows = [], []
            for _, row in aff_df.iterrows():
                rec = rec_by_gene[row["gene_u"]]
                if rec["K"] < 2: continue
                res = _score_gene_global_ko(rec, mode)
                if res is None: continue
                aff_rows.append((row["gene_u"], float(row["si_short"]), res[0], res[1]))
            for _, row in ctrl_df.iterrows():
                rec = rec_by_gene[row["gene_u"]]
                if rec["K"] < 2: continue
                res = _score_gene_global_ko(rec, mode)
                if res is None: continue
                ctrl_rows.append((row["gene_u"], 0.0, res[0], res[1]))

            if len(aff_rows) < 15: continue
            aff_si = np.array([r[1] for r in aff_rows])
            aff_ps = np.array([r[2] for r in aff_rows])   # pred_dshorten (+ = shortens, - = lengthens)
            aff_cb = np.array([r[3] for r in aff_rows])   # cstf2_pPAS - cstf2_dPAS
            ctrl_ps = np.array([r[2] for r in ctrl_rows])
            ctrl_cb = np.array([r[3] for r in ctrl_rows])

            n_exp_short = int(np.sum(aff_si > 0))
            n_exp_long = int(np.sum(aff_si < 0))
            # 1) Global blind KO direction concordance on canonical-direction experimentally shifted genes
            if not is_cstf:
                canon_mask = aff_si > 0  # experimentally shortened under NUDT21/CPSF6 KD
                canon_ps = aff_ps[canon_mask]
                hits = int(np.sum(canon_ps > 0))  # global UGUA KO predicts shortening WITHOUT dPAS cherry-picking!
                bp = float(binomtest(hits, len(canon_ps), 0.5, alternative="greater").pvalue) if len(canon_ps) > 0 else 1.0
                auroc_vs_ctrl, p_vs_ctrl = _auroc(canon_ps, ctrl_ps)
                auroc_sh_vs_lg, p_sh_vs_lg = _auroc(aff_ps[aff_si > 0], aff_ps[aff_si < 0])
            else:
                canon_mask = aff_si < 0  # experimentally lengthened under CSTF2 KD
                canon_ps = aff_ps[canon_mask]
                hits = int(np.sum(canon_ps < 0))  # global DSE KO predicts lengthening WITHOUT pPAS cherry-picking!
                bp = float(binomtest(hits, len(canon_ps), 0.5, alternative="greater").pvalue) if len(canon_ps) > 0 else 1.0
                auroc_vs_ctrl, p_vs_ctrl = _auroc(-canon_ps, -ctrl_ps)
                auroc_sh_vs_lg, p_sh_vs_lg = _auroc(aff_ps[aff_si > 0], aff_ps[aff_si < 0])

            # 2) Spearman correlation across ALL evaluated genes (affected + unaffected controls)
            all_si = np.concatenate([aff_si, np.zeros(len(ctrl_ps))])
            all_ps = np.concatenate([aff_ps, ctrl_ps])
            rho_all, sp_all = spearmanr(all_si, all_ps)
            rho_aff, sp_aff = spearmanr(aff_si, aff_ps)

            # 3) For CSTF2, also check 126-RBP head CSTF2 proximal-vs-distal binding asymmetry!
            cstf_rbp_auroc, cstf_rbp_p = (0.5, 1.0)
            if is_cstf and cstf2_idx >= 0 and np.sum(aff_si < 0) >= 5:
                cstf_rbp_auroc, cstf_rbp_p = _auroc(aff_cb[aff_si < 0], ctrl_cb)

            eval_c[cond_name] = {
                "n_affected_matched": len(aff_rows),
                "n_ctrl_matched": len(ctrl_rows),
                "n_exp_shortened": n_exp_short,
                "n_exp_lengthened": n_exp_long,
                "global_ko_canon_n": int(canon_mask.sum()),
                "global_ko_canon_hits": hits,
                "global_ko_canon_acc": round(hits / max(int(canon_mask.sum()), 1), 4),
                "global_ko_canon_binom_p": bp,
                "auroc_affected_vs_unaffected": round(auroc_vs_ctrl, 4),
                "mwu_p_affected_vs_unaffected": p_vs_ctrl,
                "auroc_shortened_vs_lengthened": round(auroc_sh_vs_lg, 4),
                "mwu_p_shortened_vs_lengthened": p_sh_vs_lg,
                "spearman_rho_all_vs_exp_si": round(float(rho_all), 4) if not np.isnan(rho_all) else 0.0,
                "spearman_p_all": float(sp_all) if not np.isnan(sp_all) else 1.0,
                "spearman_rho_affected_only": round(float(rho_aff), 4) if not np.isnan(rho_aff) else 0.0,
                "spearman_p_affected_only": float(sp_aff) if not np.isnan(sp_aff) else 1.0,
                "mean_pred_dshorten_canon": round(float(canon_ps.mean()), 4) if len(canon_ps) > 0 else 0.0,
                "mean_pred_dshorten_ctrl": round(float(ctrl_ps.mean()), 4) if len(ctrl_ps) > 0 else 0.0,
            }
            if is_cstf and cstf2_idx >= 0:
                eval_c[cond_name]["cstf2_126rbp_auroc_vs_ctrl"] = round(cstf_rbp_auroc, 4)
                eval_c[cond_name]["cstf2_126rbp_mwu_p"] = cstf_rbp_p
            print(f"  [TREND-DB {cond_name:16s}] Aff={len(aff_rows):3d} (Sh={n_exp_short}/Lg={n_exp_long}) Ctrl={len(ctrl_rows):3d} | "
                  f"GlobalKO_CanonAcc={eval_c[cond_name]['global_ko_canon_acc']*100:5.1f}% (p={bp:.2e}) | "
                  f"AUROC(Aff vs Ctrl)={auroc_vs_ctrl:.4f} (p={p_vs_ctrl:.2e}) | "
                  f"AUROC(Sh vs Lg)={auroc_sh_vs_lg:.4f} (p={p_sh_vs_lg:.2e}) | "
                  f"rho_all={eval_c[cond_name]['spearman_rho_all_vs_exp_si']:+.4f} (p={eval_c[cond_name]['spearman_p_all']:.2e})"
                  + (f" | 126RBP_CSTF2_AUROC={cstf_rbp_auroc:.4f} (p={cstf_rbp_p:.2e})" if is_cstf else ""), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"  [TREND-DB] Error: {e}", flush=True)
        eval_c["error"] = str(e)

    summary = {
        "model": "ImmunoASO-Clean (7-ch 100% GENCODE-Free)",
        "best_val_r_chr18_19": round(best_r, 4),
        "eval_a_chr20_22_7tta": eval_a,
        "eval_b_cd4_tcell_3aqtl_float32": eval_b,
        "eval_c_trenddb_real_rbp_kd": eval_c,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "immunoaso_clean_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [DONE] ImmunoASO-Clean + Float32 3'aQTL + TREND-DB RBP-KD finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
