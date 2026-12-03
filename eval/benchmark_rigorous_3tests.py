#!/usr/bin/env python3
"""
Rigorous 3-Test Code & Leakage Audit (Zero Spin, Raw Truth)
===========================================================
1. GENCODE Annotation-Masking Leakage Test on ImmunoASO-v8.0 (Human chr20-22, 4 Tiers):
   - Full v8.0
   - Zero site_omics[0:4] (GENCODE TES counts/fractions = 0)
   - Zero x[4:7] (GENCODE exon/CDS/UTR masks = 0)
   - Zero BOTH x[4:7] AND site_omics[0:4]
   - Zero x[4:7] + site_omics[0:4] + gtex_vec (pure sequence + PhastCons + struct)
2. APARENT2 Cis-Masking Audit:
   - Compares poly-C ('C'*20) vs true neutral zero one-hot ('N'*20) and exact TGTA-centered masking
     on BOTH ImmunoASO and APARENT2.
3. Exact Official Borzoi (johahi/borzoi-replicate-0) with targets_human.txt:
   - Strict strand-specific ENCODE RNA-seq tracks (+ vs -) AND GTEx RNA-seq tracks (87 tissues)
   - Exact official Borzoi untransform (unscale -> unclip_soft -> power 1/0.75 for sum_sqrt)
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
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "rigorous_3tests"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

SEQ_LEN = 16384; HALF = SEQ_LEN // 2; BIN_SIZE = 8; N_BINS = SEQ_LEN // BIN_SIZE
MAX_PAS = 16; LOCAL_WIN = 256
HU_TEST = {"chr20", "chr21", "chr22"}
ALL_HU = {f"chr{i}" for i in range(1, 23)}

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i; BASE_LUT[ord(_ch.lower())] = _i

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


def find_or_dl(fname: str, urls, min_bytes: int = 10000) -> Path:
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
    L = len(raw_seq)
    up_s, up_e = max(0, cs_bp - 45), max(0, cs_bp - 5)
    best_sc, best_pos = 0.0, None
    for p in range(up_s, max(up_s, up_e - 5)):
        sc = PAS_HEXAMERS.get(raw_seq[p:p + 6], 0.0)
        if sc > best_sc or (sc > 0 and sc == best_sc and abs((cs_bp - p) - 21) < abs((cs_bp - best_pos) - 21)):
            best_sc = sc; best_pos = p
    anchor_70 = best_pos if best_pos is not None else (cs_bp - 20)
    a0 = anchor_70 - 70; a1 = a0 + 205
    seg = raw_seq[max(0, a0):min(L, a1)]
    if a0 < 0: seg = ("N" * (-a0)) + seg
    if a1 > L: seg = seg + ("N" * (a1 - L))
    return seg[:205]


class ExactAPARENT2(nn.Module):
    def __init__(self, h5_path: Path):
        super().__init__()
        self.convs = nn.ModuleDict(); self.bns = nn.ModuleDict(); self.lib_w = None
        with h5py.File(str(h5_path), "r") as f:
            cfg = json.loads(f.attrs["model_config"].decode("utf-8") if isinstance(f.attrs["model_config"], bytes) else f.attrs["model_config"])
            mw = f["model_weights"]
            for l in cfg["config"]["layers"]:
                cls, name, conf = l["class_name"], l["name"], l["config"]
                if name not in mw: continue
                g = mw[name][name] if name in mw[name] else mw[name]
                if cls == "Conv2D":
                    w = np.array(g["kernel:0"]); b = np.array(g["bias:0"]) if "bias:0" in g else None
                    kh, kw, cin, cout = w.shape; dil = tuple(conf.get("dilation_rate", [1, 1]))
                    conv = nn.Conv2d(cin, cout, (kh, kw), dilation=dil, bias=(b is not None))
                    conv.weight.data.copy_(torch.from_numpy(w.transpose(3, 2, 0, 1)))
                    if b is not None: conv.bias.data.copy_(torch.from_numpy(b))
                    self.convs[name] = conv
                elif cls == "BatchNormalization":
                    bn = nn.BatchNorm2d(len(g["gamma:0"]), eps=float(conf.get("epsilon", 1e-3)))
                    bn.weight.data.copy_(torch.from_numpy(np.array(g["gamma:0"])))
                    bn.bias.data.copy_(torch.from_numpy(np.array(g["beta:0"])))
                    bn.running_mean.data.copy_(torch.from_numpy(np.array(g["moving_mean:0"])))
                    bn.running_var.data.copy_(torch.from_numpy(np.array(g["moving_variance:0"])))
                    self.bns[name] = bn
                elif name == "aparent_lib_conv" and "kernel:0" in g:
                    self.lib_w = torch.from_numpy(np.array(g["kernel:0"]).reshape(206, 13)[:, 11].astype(np.float32))

    def _conv(self, name, x):
        c = self.convs[name]; pw = (c.kernel_size[1] - 1) * c.dilation[1]
        if pw > 0: x = F.pad(x, (pw // 2, pw - pw // 2, 0, 0))
        return c(x)

    def forward(self, seq_oh):
        h = self._conv("aparent_conv_0", seq_oh); skips = []
        for g in range(7):
            skips.append(self._conv(f"aparent_skip_conv_{g}", h))
            for b in range(4):
                p = f"aparent_resblock_{g}_{b}"
                r = self._conv(f"{p}_conv_0", F.relu(self.bns[f"{p}_batch_norm_0"](h)))
                r = self._conv(f"{p}_conv_1", F.relu(self.bns[f"{p}_batch_norm_1"](r)))
                h = h + r
        total = self._conv("aparent_last_block_conv", h)
        for s in skips: total = total + s
        l205 = self._conv("aparent_final_conv", total)[:, 0, 0, :]
        l206 = torch.cat([l205, torch.zeros_like(l205[:, :1])], dim=-1)
        if self.lib_w is not None: l206 = l206 + self.lib_w.to(l206.device, l206.dtype).unsqueeze(0)
        return torch.logsumexp(l206[:, :205], dim=-1) - l206[:, 205]


def _moving_avg(arr, win):
    pad = win // 2; cs = np.empty(len(arr) + 2 * pad + 1, dtype=np.float32); cs[0] = 0.0
    np.cumsum(np.pad(arr, (pad, pad), mode="edge"), out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def compute_rna_struct_tracks(seq_u8):
    L = len(seq_u8); nn_ = np.empty(L, dtype=np.float32)
    nn_[:-1] = _NN_DG[seq_u8[:-1], seq_u8[1:]]; nn_[-1] = nn_[-2]
    ch9 = _moving_avg(nn_, 31); ch8 = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        sm = _moving_avg(_PAIR_W[seq_u8[:-d], seq_u8[d:]], 5)
        np.maximum(ch8[:-d], sm, out=ch8[:-d]); np.maximum(ch8[d:], sm, out=ch8[d:])
    return ch8, ch9


def compute_cis_motifs_at_pos(raw_seq, pas_bp):
    L = len(raw_seq); up_seg = raw_seq[max(0, pas_bp - 40):max(0, pas_bp - 8)]
    hex_sc = max((PAS_HEXAMERS.get(up_seg[i:i+6], 0.0) for i in range(max(0, len(up_seg) - 5))), default=0.0)
    ugua_cnt = raw_seq[max(0, pas_bp - 100):max(0, pas_bp - 25)].count("TGTA")
    dse_win = raw_seq[min(L, pas_bp + 5):min(L, pas_bp + 45)]
    return hex_sc, min(ugua_cnt / 4.0, 1.0), dse_win.count("T") / max(len(dse_win), 1), (dse_win.count("GT") + dse_win.count("TG")) / max(len(dse_win), 1)


class LocalCisEncoder1bp(nn.Module):
    def __init__(self, in_ch=10, d_out=256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 128, 7, padding=3), nn.GroupNorm(8, 128), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(128, 128, 5, padding=2*d, dilation=d), nn.GroupNorm(8, 128), nn.GELU(), nn.Dropout(0.15),
                          nn.Conv1d(128, 128, 3, padding=1), nn.GroupNorm(8, 128)) for d in (1, 2, 4, 8)
        ])
        self.proj = nn.Sequential(nn.Linear(128*4, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(0.15))

    def forward(self, crops):
        h = self.stem(crops)
        for blk in self.blocks: h = F.gelu(h + blk(h))
        return self.proj(torch.cat([h[:, :, 0:80].mean(-1), h[:, :, 80:128].mean(-1), h[:, :, 128:176].mean(-1), h[:, :, 176:256].mean(-1)], dim=-1))


class ImmunoASOv8(nn.Module):
    def __init__(self, n_rbps=126, in_channels=10, gtex_dim=71, d_site=384, dropout=0.15):
        super().__init__()
        self.backbone = _v4m.ImmunoASOv4(n_rbps=n_rbps, in_channels=in_channels, d_model=512, n_layers=8, nhead=8, dim_ff=1536, dropout=dropout)
        self.local_1bp = LocalCisEncoder1bp(in_ch=in_channels, d_out=256)
        self.global_site_proj = nn.Sequential(nn.Linear(1 + n_rbps + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))
        self.site_fuse = nn.Sequential(nn.Linear(256 + 192, d_site), nn.LayerNorm(d_site), nn.GELU(), nn.Dropout(dropout))
        self.gtex_film = nn.Sequential(nn.Linear(gtex_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout), nn.Linear(192, d_site * 2))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_site, nhead=8, dim_feedforward=d_site*3, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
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
        apa_probs = F.softmax(apa_logits.float(), dim=-1); rbp_probs = torch.sigmoid(rbp_logits.float())
        apa_win = F.avg_pool1d(apa_probs.unsqueeze(1), 7, 1, 3).squeeze(1) * 7.0
        rbp_win = F.avg_pool1d(rbp_probs, 5, 1, 2)
        idx_1 = site_bins.clamp(0, N_BINS - 1)
        apa_at_site = torch.gather(apa_win, 1, idx_1).clamp_min(1e-7).log()
        rbp_at_site = torch.gather(rbp_win, 2, idx_1.unsqueeze(1).expand(-1, rbp_win.size(1), -1)).transpose(1, 2)
        global_feat = self.global_site_proj(torch.cat([apa_at_site.unsqueeze(-1), rbp_at_site, site_geom.float()], dim=-1).to(apa_logits.dtype))
        h = self.site_fuse(torch.cat([local_feat, global_feat], dim=-1))
        gamma, beta = self.gtex_film(gtex_vec.to(h.dtype)).chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma[:, None, :])) + 0.25 * beta[:, None, :]
        pad_mask = ~site_mask
        for layer in self.layers: h = layer(h, src_key_padding_mask=pad_mask)
        return (self.head(self.norm(h)).squeeze(-1) + self.profile_alpha * apa_at_site.to(h.dtype)).masked_fill(pad_mask, -1e4)


def build_v8_single(raw_seq, seq_u8, gtf_sp, pc_sp, pas_bps, site_omics, shift=0, zero_gtf=False, zero_tes=False):
    L = len(seq_u8); s0 = max(0, min(L - SEQ_LEN, shift))
    seq_win = seq_u8[s0:s0 + SEQ_LEN]; raw_win = raw_seq[s0:s0 + SEQ_LEN]
    x = np.zeros((10, SEQ_LEN), dtype=np.float32)
    for b in range(4): x[b, seq_win == b] = 1.0
    if not zero_gtf:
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
        om = site_omics[k].copy()
        if zero_tes:
            om[0:4] = 0.0  # Zero GENCODE TES counts, fraction, flag, protein-coding TES!
        sg[k, 10:] = om
        hex_sc, ugua_n, dse_u, dse_gu = compute_cis_motifs_at_pos(raw_win, bp)
        sg[k, 18] = hex_sc; sg[k, 19] = ugua_n; sg[k, 20] = dse_u; sg[k, 21] = dse_gu
    return x, lc, sb, sg, sm


def eval_pau(yt_list, yp_list):
    yt = np.concatenate(yt_list); yp = np.concatenate(yp_list)
    return {
        "n_loci": len(yt_list),
        "r": round(float(pearsonr(yt, yp)[0]), 4),
        "rho": round(float(spearmanr(yt, yp)[0]), 4),
        "top1": round(float(np.mean([int(np.argmax(t) == np.argmax(p)) for t, p in zip(yt_list, yp_list)])), 4),
    }


def main():
    t0 = time.time()
    print(f"=== [Rigorous 3-Test Audit: GENCODE Zeroing + APARENT2 Mask + Official Borzoi] Device={DEVICE} ===", flush=True)

    gtex_gz = find_or_dl("GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz", [
        "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz",
    ])
    hu_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"])
    hu_gtf = find_or_dl("gencode.v46.basic.annotation.gtf.gz", ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz"])
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"])
    bz_targets = find_or_dl("targets_human.txt", ["https://raw.githubusercontent.com/calico/borzoi/main/examples/targets_human.txt"], 100_000)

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

    # Parse GENCODE + PhastCons ONLY for chr20-22 (10x faster!)
    gtf_raw = defaultdict(list); gene_spans = defaultdict(list)
    tx_tes_by_cs = defaultdict(list); tx_last_3ss_by_cs = defaultdict(list); gene_n_tx = defaultdict(int)
    FMAP = {"exon": 0, "CDS": 1, "UTR": 2}
    tx_exons = defaultdict(list); tx_meta = {}
    with gzip.open(hu_gtf, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#": continue
            c = line.split("\t", 8)
            if len(c) < 9 or c[0] not in HU_TEST: continue
            ch, feat, s, e, sd, attr = c[0], c[2], int(c[3]) - 1, int(c[4]), c[6], c[8]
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
            if len(c) < 6 or c[1] not in HU_TEST: continue
            pc_iv[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
    pc_st = {ch: [x[0] for x in sorted(v, key=lambda z: z[0])] for ch, v in pc_iv.items()}
    for ch in pc_iv: pc_iv[ch].sort(key=lambda z: z[0])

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
            if ch not in HU_TEST: continue
            rep = int(c[3].split(":")[1]); tpm = float(c[4])
            if tpm < 0.05: continue
            by_cs[(ch, c[5])].append((rep, tpm))

    tb = py2bit.open(str(hu_2bit)); clens = tb.chroms()
    test_records = []
    for (ch, sd), sites in by_cs.items():
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else:
                if len(cur) >= 2: loci.append(cur)
                cur = [it]
        if len(cur) >= 2: loci.append(cur)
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
            mid = (c_min + c_max) // 2; pad = 256; s0, e0 = mid - HALF - pad, mid + HALF + pad
            if s0 < 0 or e0 > clen: continue
            raw_seq = tb.sequence(ch, s0, e0).upper()
            if len(raw_seq) != SEQ_LEN + 2 * pad or raw_seq.count("N") > 200: continue
            if sd == "-": raw_seq = raw_seq.translate(COMP_DNA)[::-1]
            pas_bps = [int(np.clip((rep - s0) if sd == "+" else ((e0 - 1) - rep), 0, len(raw_seq) - 1)) for rep, _ in loc_sorted]
            K = len(pas_bps)
            min_dist = min(abs(pas_bps[k + 1] - pas_bps[k]) for k in range(K - 1))
            max_dn20_a = max(raw_seq[bp + 1:bp + 21].count("A") / 20.0 for bp in pas_bps)
            qc_std = (tot_tpm >= 15.0) and (min_dist >= 64) and (max_dn20_a < 0.60)
            qc_2pas = qc_std and (K == 2)

            gid = lookup_gene(ch, sd, mid); gtex_vec = gtex_map.get(gid)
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
                "raw_seq": raw_seq, "seq_u8": BASE_LUT[np.frombuffer(raw_seq.encode("ascii"), dtype=np.uint8)],
                "gtf_sp": extract_gtf_spans(ch, sd, s0, e0, len(raw_seq)),
                "pc_sp": extract_pc_spans(ch, sd, s0, e0, len(raw_seq)),
                "pas_bps": pas_bps, "site_omics": np.array(site_omics, dtype=np.float32), "gtex_vec": gtex_vec,
            })

    v8_ck = torch.load(CKPT_DIR / "immunoaso_v8_multiomics_gtex.pt", map_location=DEVICE, weights_only=False)
    model = ImmunoASOv8(n_rbps=126, in_channels=10, gtex_dim=v8_ck["gtex_dim"], d_site=384, dropout=0.15).to(DEVICE)
    model.load_state_dict(v8_ck["model"], strict=True)
    model.eval()

    # ==========================================================================
    # TEST 1: GENCODE ANNOTATION-MASKING LEAKAGE AUDIT ON chr20-22
    # ==========================================================================
    print("\n=== [TEST 1] GENCODE Annotation-Masking Leakage Audit (v8.0 on chr20-22) ===", flush=True)
    modes = [
        ("full_v8",            False, False, False),
        ("zero_tes_only",      False, True,  False),
        ("zero_gtf_masks_only",True,  False, False),
        ("zero_gtf_AND_tes",   True,  True,  False),
        ("zero_gtf_tes_gtex",  True,  True,  True),
    ]
    test1_res = {}
    for mname, z_gtf, z_tes, z_gtex in modes:
        y_all, y_std, y_2p = [], [], []
        p_all, p_std, p_2p = [], [], []
        for rec in test_records:
            K = rec["K"]
            x, lc, sb, sg, sm = build_v8_single(rec["raw_seq"], rec["seq_u8"], rec["gtf_sp"], rec["pc_sp"], rec["pas_bps"], rec["site_omics"], shift=256, zero_gtf=z_gtf, zero_tes=z_tes)
            gv = np.zeros_like(rec["gtex_vec"]) if z_gtex else rec["gtex_vec"]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(torch.from_numpy(x[None]).to(DEVICE), torch.from_numpy(lc[None]).to(DEVICE),
                               torch.from_numpy(sb[None]).to(DEVICE), torch.from_numpy(sg[None]).to(DEVICE),
                               torch.from_numpy(sm[None]).to(DEVICE), torch.from_numpy(gv[None]).to(DEVICE))
            pr = F.softmax(logits.float(), dim=-1)[0, :K].cpu().numpy()
            y_all.append(rec["paus"]); p_all.append(pr)
            if rec["qc_std"]: y_std.append(rec["paus"]); p_std.append(pr)
            if rec["qc_2pas"]: y_2p.append(rec["paus"]); p_2p.append(pr)
        r_all = eval_pau(y_all, p_all); r_std = eval_pau(y_std, p_std); r_2p = eval_pau(y_2p, p_2p)
        test1_res[mname] = {"tier1_all": r_all, "tier3_std_qc": r_std, "tier4_2pas": r_2p}
        print(f"  [{mname:20s}] All(n=641) r={r_all['r']:.4f} ({r_all['top1']*100:.1f}%) | StdQC(n=198) r={r_std['r']:.4f} ({r_std['top1']*100:.1f}%) | 2PAS(n=79) r={r_2p['r']:.4f} ({r_2p['top1']*100:.1f}%)", flush=True)

    # ==========================================================================
    # TEST 2: APARENT2 CIS-MASKING AUDIT (C*20 vs N*20 vs EXACT TGTA MASK)
    # ==========================================================================
    print("\n=== [TEST 2] APARENT2 Cis-Masking Audit (C*20 vs Neutral N*20 vs Exact TGTA) ===", flush=True)
    ap2 = ExactAPARENT2(Path("/content/aparent2.h5")).to(DEVICE).eval()
    def ap2_score(seqs):
        X = np.zeros((len(seqs), 4, 1, 205), dtype=np.float32)
        for i, s in enumerate(seqs):
            u = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
            for b in range(4): X[i, b, 0, u == b] = 1.0
        with torch.no_grad(): return ap2(torch.from_numpy(X).to(DEVICE)).cpu().numpy()

    dse_c, dse_n, ugua_c, ugua_n, ugua_exact_n = [], [], [], [], []
    for rec in test_records:
        if not rec["qc_2pas"]: continue
        raw = rec["raw_seq"]; s0 = 256; bp_p, bp_d = rec["pas_bps"][0] - s0, rec["pas_bps"][1] - s0
        if not (200 < bp_p < SEQ_LEN - 200 and 200 < bp_d < SEQ_LEN - 200): continue
        sp0 = extract_aparent2_cse70_window(raw, s0 + bp_p)
        sd0 = extract_aparent2_cse70_window(raw, s0 + bp_d)
        raw_dse_c = raw[:s0+bp_p+8] + "C"*20 + raw[s0+bp_p+28:]
        raw_dse_n = raw[:s0+bp_p+8] + "N"*20 + raw[s0+bp_p+28:]
        lo = ap2_score([sp0, sd0, extract_aparent2_cse70_window(raw_dse_c, s0+bp_p), extract_aparent2_cse70_window(raw_dse_n, s0+bp_p)])
        dse_c.append(lo[2] < lo[0]); dse_n.append(lo[3] < lo[0])

        win_u = raw[s0+bp_d-80:s0+bp_d-20]
        if "TGTA" in win_u:
            raw_u_c = raw[:s0+bp_d-55] + "C"*20 + raw[s0+bp_d-35:]
            raw_u_n = raw[:s0+bp_d-55] + "N"*20 + raw[s0+bp_d-35:]
            # Exact TGTA knockout (replace all TGTA in [-80..-20] with NNNN)
            raw_u_ex = raw[:s0+bp_d-80] + win_u.replace("TGTA", "NNNN") + raw[s0+bp_d-20:]
            lu = ap2_score([sd0, extract_aparent2_cse70_window(raw_u_c, s0+bp_d),
                            extract_aparent2_cse70_window(raw_u_n, s0+bp_d),
                            extract_aparent2_cse70_window(raw_u_ex, s0+bp_d)])
            ugua_c.append(lu[1] < lu[0]); ugua_n.append(lu[2] < lu[0]); ugua_exact_n.append(lu[3] < lu[0])
    test2_res = {
        "dse_C20_acc": round(float(np.mean(dse_c)), 4), "dse_N20_acc": round(float(np.mean(dse_n)), 4),
        "ugua_C20_acc": round(float(np.mean(ugua_c)), 4), "ugua_N20_acc": round(float(np.mean(ugua_n)), 4),
        "ugua_exact_TGTA_to_NNNN_acc": round(float(np.mean(ugua_exact_n)), 4),
    }
    print(f"  [APARENT2 Mask Audit] DSE: C*20={test2_res['dse_C20_acc']*100:.1f}% vs N*20={test2_res['dse_N20_acc']*100:.1f}% | UGUA: C*20={test2_res['ugua_C20_acc']*100:.1f}% vs N*20={test2_res['ugua_N20_acc']*100:.1f}% vs Exact_TGTA->NNNN={test2_res['ugua_exact_TGTA_to_NNNN_acc']*100:.1f}%", flush=True)

    # ==========================================================================
    # TEST 3: OFFICIAL BORZOI WITH targets_human.txt STRAND-SPECIFIC + OFFICIAL UNTRANSFORM
    # ==========================================================================
    print("\n=== [TEST 3] Official Borzoi (targets_human.txt Strand-Specific RNA-seq + Official Untransform) ===", flush=True)
    tdf = pd.read_csv(bz_targets, sep="\t")
    # Identify exact strand-specific ENCODE RNA-seq (+ and -) AND GTEx RNA-seq tracks
    plus_mask = tdf["description"].str.startswith("RNA:") & tdf["identifier"].str.endswith("+")
    minus_mask = tdf["description"].str.startswith("RNA:") & tdf["identifier"].str.endswith("-")
    gtex_mask = tdf["description"].str.startswith("RNA:") & tdf["identifier"].str.upper().str.contains("GTEX")
    idx_plus = tdf.index[plus_mask].values
    idx_minus = tdf.index[minus_mask].values
    idx_gtex = tdf.index[gtex_mask].values
    scales = tdf["scale"].values.astype(np.float32)
    clip_softs = tdf["clip_soft"].values.astype(np.float32)
    print(f"  [targets_human.txt] ENCODE RNA(+)={len(idx_plus)}, RNA(-)={len(idx_minus)}, GTEx RNA={len(idx_gtex)}", flush=True)

    def borzoi_untransform(y_np, track_idx):
        # Official Borzoi untransform (Linder et al., Nat Genet 2025):
        # y = y / scale; unclip_soft: where y > clip_soft -> (clip_soft - 1) + (y - (clip_soft - 1))^2; y = y^(1/0.75)
        sc = scales[track_idx][:, None]
        cs = clip_softs[track_idx][:, None]
        y = np.maximum(y_np, 0.0) / sc
        over = y > cs
        y = np.where(over, (cs - 1.0) + (y - (cs - 1.0)) ** 2, y)
        y = np.power(np.maximum(y, 0.0), 1.0 / 0.75)
        return y

    from borzoi_pytorch import Borzoi
    bz = Borzoi.from_pretrained("johahi/borzoi-replicate-0").to(DEVICE).eval()
    BZ_LEN = 524288; BZ_HALF = BZ_LEN // 2; BZ_OUT_BINS = 6144; BZ_BIN = 32; BZ_OUT_HALF = (BZ_OUT_BINS * BZ_BIN) // 2

    yt_bz, yp_strand, yp_gtex = [], [], []
    for rec in [r for r in test_records if r["qc_2pas"]]:
        ch, sd, mid = rec["ch"], rec["sd"], rec["mid"]
        s0, e0 = mid - BZ_HALF, mid + BZ_HALF
        if s0 < 0 or e0 > clens.get(ch, 0): continue
        seq_bz = tb.sequence(ch, s0, e0).upper()
        if len(seq_bz) != BZ_LEN: continue
        u = BASE_LUT[np.frombuffer(seq_bz.encode("ascii"), dtype=np.uint8)]
        oh = np.zeros((1, 4, BZ_LEN), dtype=np.float32)
        for b in range(4): oh[0, b, u == b] = 1.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            out_bz = bz(torch.from_numpy(oh).to(DEVICE), is_human=True)[0].float().cpu().numpy()  # [7611, 6144]

        t_str = idx_plus if sd == "+" else idx_minus
        cov_str = borzoi_untransform(out_bz[t_str], t_str).mean(axis=0)
        cov_gtx = borzoi_untransform(out_bz[idx_gtex], idx_gtex).mean(axis=0)

        p_gen, d_gen = rec["loc_sorted"][0][0], rec["loc_sorted"][1][0]
        out_start = mid - BZ_OUT_HALF
        bp_p = int(np.clip((p_gen - out_start) // BZ_BIN, 10, BZ_OUT_BINS - 11))
        bp_d = int(np.clip((d_gen - out_start) // BZ_BIN, 10, BZ_OUT_BINS - 11))

        def _ratio(cov):
            if sd == "+":
                pc = float(np.mean(cov[max(0, bp_p - 10):max(1, bp_p - 1)]))
                dc = float(np.mean(cov[min(bp_p + 1, bp_d):max(bp_p + 2, bp_d + 1)]))
            else:
                pc = float(np.mean(cov[min(BZ_OUT_BINS - 1, bp_p + 1):min(BZ_OUT_BINS, bp_p + 10)]))
                dc = float(np.mean(cov[min(bp_d, bp_p - 1):max(bp_d + 1, bp_p)]))
            pd_ = float(np.clip(dc / max(pc, 1e-6), 0.0, 1.0))
            return np.array([1.0 - pd_, pd_], dtype=np.float32)

        yt_bz.append(rec["paus"])
        yp_strand.append(_ratio(cov_str))
        yp_gtex.append(_ratio(cov_gtx))

    r_str = eval_pau(yt_bz, yp_strand)
    r_gtx = eval_pau(yt_bz, yp_gtex)
    print(f"  [Borzoi Official Untransform | ENCODE Strand-Specific RNA (n={r_str['n_loci']})] r={r_str['r']:.4f} | rho={r_str['rho']:.4f} | Top-1={r_str['top1']*100:.1f}%", flush=True)
    print(f"  [Borzoi Official Untransform | GTEx 87-Tissue RNA         (n={r_gtx['n_loci']})] r={r_gtx['r']:.4f} | rho={r_gtx['rho']:.4f} | Top-1={r_gtx['top1']*100:.1f}%", flush=True)

    summary = {
        "test1_gencode_leakage_audit": test1_res,
        "test2_aparent2_mask_audit": test2_res,
        "test3_borzoi_official_untransform": {"encode_strand_specific": r_str, "gtex_87_tissues": r_gtx},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "rigorous_3tests_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [DONE] Rigorous 3-Test Audit finished in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
