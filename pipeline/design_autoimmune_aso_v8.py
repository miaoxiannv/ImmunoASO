#!/usr/bin/env python3
"""
ImmunoASO-v8.0 End-to-End Multi-Omics Autoimmune Steric-Blocking ASO Discovery Suite
====================================================================================
Upgrades v6.5 -> v8.0 Multi-Omics Engine:
  1. Upstream Oracle: `ImmunoASO-v8.0` (10-Ch 16-kb Global + 1-bp Local Cis-Encoder +
     GTEx v10 68-Tissue FiLM Conditioning + GENCODE v46 TES/3'SS + 3'UTR ARE Decay +
     126-RBP eCLIP Spatial Head + 3-Layer Competitive PAS Site Transformer).
  2. Named Autoimmune Target Panel (SLE / RA / Type-I IFN / B-cell / T-cell / NF-kB),
     explicitly tagging 100% Zero-Leakage Held-Out (`chr20-22`) genes (`CD40`, `MAVS`,
     `ITCH`, `IFNAR1`, `IFNAR2`, `RUNX1`, `IL10RB`, `IFNGR2`, `XBP1`, `NFATC2`, etc.)
     alongside canonical SLE/RA hubs (`IRF5`, `STAT1`, `STAT6`, `TNFAIP3`, `BANK1`,
     `BTK`, `TLR7/9`, `CD274`, `FOXP1`, `IKZF1`, `IKZF3`, `STING1`, `GATA3`, `TRAF6`).
  3. True Dual-Resolution Steric-Blocking Tiling (20-nt ASO, step 6 nt across [-180, +120] nt):
     - Occludes 16-kb global sequence + 1-bp local crop + core PAS cis-motifs (AAUAAA/UGUA/DSE)
     - Evaluates under BOTH Native GTEx v10 context AND Immune-Tissue FiLM context
       (Whole Blood + Spleen + EBV-Transformed Lymphocytes).
  4. Real-Patent Downstream Chemistry Scorer (`ImmunoASO-ChemGT`, trained on 97,236 patent
     ASOs from ASO Atlas 2.0) scoring `2'-MOE / 5mC / PS` and `2'-MOE / 5mC / PS-PO Mixmer`
     HELM formulas, paired with TLR7/8 Immuno-Stealth & 126-RBP Displacement Attribution.
"""
import bisect
import csv
import gzip
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import py2bit

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import immunoaso.models.v4_unet_transformer as _v4m
importlib.reload(_v4m)

DATA_DIR = ROOT / "data_raw"
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "autoimmune_aso_v8"
for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

SEQ_LEN = 16384
HALF = SEQ_LEN // 2
BIN_SIZE = 8
N_BINS = SEQ_LEN // BIN_SIZE
MAX_SHIFT_BINS = 64
MAX_PAS = 16
LOCAL_WIN = 256
CHEM_MAX_LEN = 26

COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
IDX_TO_BASE = np.array(list("ACGTN"))
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3

HU_TEST = {"chr20", "chr21", "chr22"}
ALL_HU = {f"chr{i}" for i in range(1, 23)}

# Curated Autoimmune Disease Gene Panel -> (Disease/Pathway Axis, Clinical Rationale)
AUTOIMMUNE_PANEL = {
    # Zero-Leakage chr20-22 Held-Out Autoimmune Targets
    "IFNAR1": ("Type-I IFN / SLE", "Type-I IFN receptor subunit 1 (chr21 held-out); SLE anifrolumab target axis"),
    "IFNAR2": ("Type-I IFN / SLE", "Type-I IFN receptor subunit 2 (chr21 held-out); IFN-alpha/beta signaling"),
    "CD40":   ("B-Cell / SLE-RA",  "CD40 co-stimulatory receptor (chr20 held-out); germinal center autoantibodies"),
    "MAVS":   ("Innate RNA / SLE", "Mitochondrial antiviral signaling (chr20 held-out); RIG-I/MDA5 IFN trigger"),
    "ITCH":   ("T-Cell / Autoimm", "E3 ubiquitin ligase (chr20 held-out); Th2/Treg tolerance checkpoint"),
    "RUNX1":  ("Treg / RA-SLE",    "Master Treg/Th17 TF (chr21 held-out); FOXP3 transcriptional partner"),
    "IL10RB": ("Cytokine / IBD",   "IL-10/IFN-lambda receptor beta (chr21 held-out); mucosal immune tolerance"),
    "IFNGR2": ("Type-II IFN / RA", "IFN-gamma receptor 2 (chr21 held-out); Th1 macrophage activation"),
    "XBP1":   ("Plasma Cell / SLE","ER-stress plasma cell TF (chr22 held-out); autoantibody secretion"),
    "NFATC2": ("T-Cell / Autoimm", "Calcineurin-NFAT TF (chr20 held-out); effector cytokine transcription"),
    "CEBPB":  ("Myeloid / RA",     "Inflammatory myeloid TF (chr20 held-out); IL-6/TNF transcriptional hub"),
    "RAC2":   ("Neutrophil / SLE", "Immune Rho GTPase (chr22 held-out); NETosis & leukocyte trafficking"),
    "MAPK1":  ("Inflam / RA-SLE",  "ERK2 kinase (chr22 held-out); TCR/BCR inflammatory signaling"),
    # Canonical Genome-Wide SLE / RA / IFN / B-cell / T-cell Hubs
    "IRF5":   ("Type-I IFN / SLE", "Top SLE GWAS risk gene; APA-regulated 3'UTR drives IFN-alpha overproduction"),
    "STAT1":  ("Type-I IFN / SLE", "Core JAK-STAT IFN-response hub in SLE & systemic sclerosis"),
    "STAT4":  ("Th1 / SLE-RA",     "Major SLE & RA GWAS susceptibility locus; IL-12/IFN-gamma axis"),
    "STAT6":  ("Th2 / Allergy",    "IL-4/IL-13 signaling TF; atopic & eosinophilic inflammation"),
    "TNFAIP3":("NF-kB / SLE-RA",   "A20 deubiquitinase; master negative regulator of NF-kB in SLE/RA/IBD"),
    "BANK1":  ("B-Cell / SLE",     "B-cell scaffold protein; SLE GWAS risk locus amplifying BCR Ca2+ flux"),
    "BTK":    ("B-Cell / SLE-RA",  "Bruton tyrosine kinase; B-cell/myeloid autoimmune clinical target"),
    "LYN":    ("B-Cell / SLE",     "Src-family kinase; B-cell tolerance threshold in lupus"),
    "CD274":  ("Checkpoint / AI",  "PD-L1; 3'UTR disruption/shortening drives immune checkpoint dysregulation"),
    "TLR9":   ("Nucleic Acid/SLE", "Endosomal DNA sensor driving anti-dsDNA B-cell activation in SLE"),
    "STING1": ("cGAS-STING / SLE", "DNA-sensing IFN hub in SAVI/SLE interferonopathies"),
    "FOXP1":  ("T-Cell / Autoimm", "Forkhead TF controlling naive T-cell quiescence & follicular helper fate"),
    "IKZF1":  ("Lymphocyte / SLE", "Ikaros TF; top SLE GWAS locus governing B/pDC differentiation"),
    "IKZF3":  ("Lymphocyte / SLE", "Aiolos TF; SLE/RA risk gene & lenalidomide/iberdomide target"),
    "GATA3":  ("Th2 / Autoimm",    "Master Th2 TF; Treg stability & mucosal autoimmunity"),
    "CBLB":   ("T-Cell / Autoimm", "E3 ligase enforcing T-cell anergy; autoimmunity brake"),
    "TRAF6":  ("NF-kB / SLE-RA",   "TLR/IL-1R/CD40 signaling adaptor driving NF-kB & IRF7"),
    "IL7R":   ("T-Cell / MS-RA",   "CD127 receptor; MS & T1D GWAS hub for pathogenic memory T cells"),
    "OAS1":   ("Type-I IFN / SLE", "Interferon-stimulated RNase L activator; SLE/Sjogren signature"),
    "IRAK4":  ("TLR-MyD88 / RA",   "Innate TLR/IL-1R kinase; clinical target in RA/HS/SLE"),
    "IRF7":   ("Type-I IFN / SLE", "Master pDC Type-I IFN transcription factor in SLE"),
    "DHX9":   ("Innate RNA / SLE", "RNA helicase; dsRNA sensing & lupus autoantigen"),
    "BACH2":  ("Treg-B / Autoimm", "Super-enhancer autoimmune hub across T1D, RA, SLE, MS, IBD"),
    "MYD88":  ("TLR / SLE-RA",     "Canonical TLR7/8/9 adaptor driving autoimmune B-cell activation"),
    "JAK1":   ("JAK-STAT / RA",    "Core cytokine kinase targeted in RA/IBD/SLE"),
}

# Turner 2004 NN stacking & hairpin self-pairing (exact match to v8.0)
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


def find_or_dl(fname: str, urls, min_bytes: int = 100000) -> Path:
    for d in (Path("/content/v5_pack_tmp"), DATA_DIR):
        p = d / fname
        if p.exists() and p.stat().st_size >= min_bytes:
            return p
    dst = DATA_DIR / fname
    for u in urls:
        print(f"  [Download] {fname} <- {u}", flush=True)
        r = subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", "--max-time", "300", "-o", str(dst), u])
        if r.returncode == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            return dst
    raise RuntimeError(f"Failed to fetch {fname}")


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
    ch9 = _moving_avg(nn, 31)
    ch8 = np.zeros(L, dtype=np.float32)
    for d in _HAIRPIN_SPANS:
        pw = _PAIR_W[seq_u8[:-d], seq_u8[d:]]
        sm = _moving_avg(pw, 5)
        np.maximum(ch8[:-d], sm, out=ch8[:-d])
        np.maximum(ch8[d:], sm, out=ch8[d:])
    return ch8, ch9


# =============================================================================
# [1] Exact ImmunoASO-v8.0 & ImmunoASO-ChemGT Model Definitions
# =============================================================================
class LocalCisEncoder1bp(nn.Module):
    def __init__(self, in_ch: int = 10, d_out: int = 256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 128, kernel_size=7, padding=3), nn.GroupNorm(8, 128), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(128, 128, kernel_size=5, padding=2 * dil, dilation=dil),
                nn.GroupNorm(8, 128), nn.GELU(), nn.Dropout(0.15),
                nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128),
            )
            for dil in (1, 2, 4, 8)
        ])
        self.proj = nn.Sequential(nn.Linear(128 * 4, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(0.15))

    def forward(self, crops):
        h = self.stem(crops)
        for blk in self.blocks:
            h = F.gelu(h + blk(h))
        return self.proj(torch.cat([h[:, :, 0:80].mean(-1), h[:, :, 80:128].mean(-1), h[:, :, 128:176].mean(-1), h[:, :, 176:256].mean(-1)], dim=-1))


class ImmunoASOv8(nn.Module):
    def __init__(self, n_rbps: int = 126, in_channels: int = 10, gtex_dim: int = 71, d_site: int = 384, dropout: float = 0.15):
        super().__init__()
        self.backbone = _v4m.ImmunoASOv4(n_rbps=n_rbps, in_channels=in_channels, d_model=512, n_layers=8, nhead=8, dim_ff=1536, dropout=dropout)
        self.local_1bp = LocalCisEncoder1bp(in_ch=in_channels, d_out=256)
        self.global_site_proj = nn.Sequential(
            nn.Linear(1 + n_rbps + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout),
        )
        self.site_fuse = nn.Sequential(
            nn.Linear(256 + 192, d_site), nn.LayerNorm(d_site), nn.GELU(), nn.Dropout(dropout),
        )
        self.gtex_film = nn.Sequential(
            nn.Linear(gtex_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(192, d_site * 2),
        )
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
        apa_logits = out["apa_logits"]
        rbp_logits = out["rbp_logits"]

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
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=pad_mask)
        comp_logits = self.head(self.norm(h)).squeeze(-1)
        final_logits = (comp_logits + self.profile_alpha * apa_at_site.to(comp_logits.dtype)).masked_fill(pad_mask, -1e4)
        return final_logits, rbp_probs


# Exact ImmunoASO-ChemGT (ASO Atlas 2.0)
_HELM_CORE_RE = re.compile(r"\{([^}]+)\}")


def parse_helm_aso(helm_str: str, log_dose: float = 2.0):
    s = str(helm_str or "")
    m = _HELM_CORE_RE.search(s)
    core = m.group(1) if m else s
    tokens = [t.strip() for t in core.split(".") if t.strip()]
    bases = np.full(CHEM_MAX_LEN, 5, dtype=np.int64)
    sugars = np.full(CHEM_MAX_LEN, 6, dtype=np.int64)
    links = np.full(CHEM_MAX_LEN, 2, dtype=np.int64)
    mask = np.zeros(CHEM_MAX_LEN, dtype=np.bool_)
    seq_chars = []
    idx = 0
    for tok in tokens:
        if idx >= CHEM_MAX_LEN: break
        bm = re.search(r"\(([^)]+)\)", tok)
        if not bm: continue
        b_raw = bm.group(1).strip("[] ").lower()
        if "m5c" in b_raw or "5mc" in b_raw or b_raw == "mc": b_id, ch = 4, "C"
        elif b_raw in ("a", "da") or b_raw.endswith("a"): b_id, ch = 0, "A"
        elif b_raw in ("c", "dc") or b_raw.endswith("c"): b_id, ch = 1, "C"
        elif b_raw in ("g", "dg") or b_raw.endswith("g"): b_id, ch = 2, "G"
        elif b_raw in ("t", "u", "dt") or b_raw.endswith("t") or b_raw.endswith("u"): b_id, ch = 3, "T"
        else: b_id, ch = 5, "N"
        pre = tok[:bm.start()].strip("[] ").lower()
        if "moe" in pre or pre in ("e", "2moe"): sg_id = 1
        elif "cet" in pre or pre == "k": sg_id = 2
        elif "lna" in pre or pre in ("l", "ln"): sg_id = 3
        elif "ome" in pre or pre in ("m", "o", "2ome"): sg_id = 4
        elif pre in ("f", "r", "fl", "2f") or "flu" in pre: sg_id = 5
        elif pre in ("d", "dna", ""): sg_id = 0
        else: sg_id = 6
        post = tok[bm.end():].strip("[] ").lower()
        if "sp" in post or "ps" in post or post == "s": lk_id = 0
        elif post in ("p", "po"): lk_id = 1
        else: lk_id = 2
        bases[idx] = b_id; sugars[idx] = sg_id; links[idx] = lk_id; mask[idx] = True
        seq_chars.append(ch); idx += 1
    L = idx
    s_clean = "".join(seq_chars)
    gc = (s_clean.count("G") + s_clean.count("C")) / max(L, 1)
    cpg = s_clean.count("CG") / max(L, 1)
    u_frac = s_clean.count("T") / max(L, 1)
    g4 = 1.0 if ("GGGG" in s_clean or "GGG" in s_clean) else 0.0
    wing_frac = float((sugars[:L] > 0).mean()) if L > 0 else 0.0
    ps_frac = float((links[:max(L - 1, 1)] == 0).mean()) if L > 1 else 1.0
    m5c_frac = float((bases[:L] == 4).mean()) if L > 0 else 0.0
    scalars = np.array([L / 26.0, gc, cpg, u_frac, g4, wing_frac, ps_frac, m5c_frac, float(log_dose)], dtype=np.float32)
    return bases, sugars, links, mask, scalars


class EdgeAugmentedGraphLayer(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model; self.nhead = nhead; self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Linear(d_model, nhead)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 3, d_model))

    def forward(self, x, edge_emb, pad_mask):
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn + self.edge_bias(edge_emb).permute(0, 3, 1, 2)
        attn = attn.masked_fill(~pad_mask[:, None, None, :], -1e4)
        w = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class ImmunoASOChemGT(nn.Module):
    def __init__(self, d_model: int = 128, n_layers: int = 4, nhead: int = 4, n_scalars: int = 9, out_dim: int = 1):
        super().__init__()
        self.base_emb = nn.Embedding(6, d_model)
        self.sugar_emb = nn.Embedding(7, d_model)
        self.pos_emb = nn.Embedding(CHEM_MAX_LEN, d_model)
        self.dist_emb = nn.Embedding(2 * CHEM_MAX_LEN + 1, d_model)
        self.link_emb = nn.Embedding(4, d_model)
        self.layers = nn.ModuleList([EdgeAugmentedGraphLayer(d_model, nhead, 0.12) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.Linear(d_model * 2 + n_scalars, d_model), nn.GELU(), nn.Dropout(0.15), nn.Linear(d_model, out_dim))

    def forward(self, bases, sugars, links, mask, scalars):
        B, L = bases.shape
        pos = torch.arange(L, device=bases.device)
        x = self.base_emb(bases) + self.sugar_emb(sugars) + self.pos_emb(pos)[None, :, :]
        rel = (pos[:, None] - pos[None, :]).clamp(-CHEM_MAX_LEN, CHEM_MAX_LEN) + CHEM_MAX_LEN
        edge = self.dist_emb(rel)[None, :, :, :].expand(B, -1, -1, -1).clone()
        adj_l = self.link_emb(links[:, :-1])
        idx = torch.arange(L - 1, device=bases.device)
        edge[:, idx, idx + 1, :] = edge[:, idx, idx + 1, :] + adj_l
        edge[:, idx + 1, idx, :] = edge[:, idx + 1, idx, :] + adj_l
        for layer in self.layers:
            x = layer(x, edge, mask)
        x = self.norm(x)
        att_logits = self.pool_attn(x).squeeze(-1).masked_fill(~mask, -1e4)
        att_w = F.softmax(att_logits, dim=-1).unsqueeze(-1)
        pooled_att = (x * att_w).sum(dim=1)
        pooled_mean = (x * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self.head(torch.cat([pooled_att, pooled_mean, scalars], dim=-1)).squeeze(-1)


# =============================================================================
# [2] HELM Chemistry Builder & Autoimmune TLR7/8 Immuno-Stealth Gate
# =============================================================================
def build_helm_steric(aso_dna: str, mode: str = "MOE_PS_5mC"):
    parts = []
    L = len(aso_dna)
    for i, b in enumerate(aso_dna):
        base_tok = "[m5C]" if b == "C" else b
        if mode == "MOE_PS_5mC":
            sugar = "[MOE]"
            link = "[sp]" if i < L - 1 else ""
        elif mode == "MOE_PO_MIXMER":
            sugar = "[MOE]"
            link = ("[p]" if (2 <= i <= L - 4 and i % 3 == 0) else "[sp]") if i < L - 1 else ""
        else:
            sugar = "[LNA]" if (i % 3 == 0) else "[m]"
            link = "[sp]" if i < L - 1 else ""
        parts.append(f"{sugar}({base_tok}){link}")
    return "RNA1{" + ".".join(parts) + "}$$$$"


def score_immuno_stealth(aso_dna: str):
    L = len(aso_dna)
    aso_rna = aso_dna.replace("T", "U")
    gc = (aso_dna.count("G") + aso_dna.count("C")) / max(L, 1)
    tlr78_hits = (
        aso_rna.count("UGUGU") * 3.0 + aso_rna.count("GUGU") * 2.0 +
        aso_rna.count("UGU") * 1.0 + aso_rna.count("UUUU") * 2.0 +
        aso_rna.count("GU") * 0.25
    )
    tlr78_risk = min(1.0, tlr78_hits / 6.0)
    cpg_count = aso_dna.count("CG")
    g4_flag = 1 if ("GGGG" in aso_dna) else 0
    poly_run = 1 if any(b * 5 in aso_dna for b in "ACGT") else 0
    gc_pen = max(0.0, 0.38 - gc) * 2.5 + max(0.0, gc - 0.64) * 2.5
    tm_approx = 2.0 * (aso_dna.count("A") + aso_dna.count("T")) + 4.0 * (aso_dna.count("G") + aso_dna.count("C")) + 12.0
    stealth = max(0.0, 1.0 - 0.55 * tlr78_risk - 0.25 * g4_flag - 0.15 * poly_run - 0.20 * gc_pen)
    return {
        "stealth_score": round(float(stealth), 4),
        "tlr78_risk": round(float(tlr78_risk), 4),
        "gc_pct": round(float(gc * 100), 1),
        "cpg_count": int(cpg_count),
        "g4_risk": int(g4_flag),
        "tm_moe_c": round(float(tm_approx), 1),
    }


def compute_cis_motifs_at_pos(seq_str: str, pos: int):
    up40 = seq_str[max(0, pos - 42):max(0, pos - 8)]
    hex_sc = 0.0
    for hx, w in PAS_HEXAMERS.items():
        if hx in up40:
            hex_sc = max(hex_sc, w)
    ugua_cnt = seq_str[max(0, pos - 110):max(0, pos - 25)].count("TGTA")
    dse_win = seq_str[pos + 4:pos + 48]
    dse_u = dse_win.count("T") / max(len(dse_win), 1)
    dse_gu = (dse_win.count("GT") + dse_win.count("TG")) / max(len(dse_win), 1)
    return hex_sc, min(ugua_cnt / 4.0, 1.0), dse_u, dse_gu


# =============================================================================
# [3] Main End-to-End Multi-Omics Autoimmune ASO Design Pipeline
# =============================================================================
def main():
    t0 = time.time()
    print(f"=== [ImmunoASO-v8.0 Multi-Omics Autoimmune ASO Discovery Suite] Device={DEVICE} ===", flush=True)

    # 1. Fetch GTEx v10 + GENCODE v46 + PolyASite 2.0 + PhastCons + hg38.2bit
    gtex_gz = find_or_dl("GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz", [
        "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz",
    ], 2_000_000)
    hg_2bit = find_or_dl("hg38.2bit", ["https://hgdownload.gi.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"], 500_000_000)
    hu_bed = find_or_dl("atlas.clusters.2.0.GRCh38.96.bed.gz", ["https://polyasite.unibas.ch/download/atlas/2.0/GRCh38.96/atlas.clusters.2.0.GRCh38.96.bed.gz"], 1_000_000)
    hu_gtf = find_or_dl("gencode.v46.basic.annotation.gtf.gz", ["https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz"], 10_000_000)
    hu_pc = find_or_dl("phastConsElements100way_hg38.txt.gz", ["https://hgdownload.gi.ucsc.edu/goldenPath/hg38/database/phastConsElements100way.txt.gz"], 10_000_000)

    # Parse GTEx v10
    gtex_map = {}
    gtex_raw_imm = {}  # gid -> (Whole_Blood_TPM, Spleen_TPM, EBV_Lymph_TPM)
    with gzip.open(gtex_gz, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline(); _ = f.readline()
        tissues = f.readline().rstrip("\n").split("\t")[2:]
        N_TISSUES = len(tissues)
        brain_idx = [i for i, t in enumerate(tissues) if "Brain" in t or "Nerve" in t or "Pituitary" in t]
        imm_idx = [i for i, t in enumerate(tissues) if any(k in t for k in ("Blood", "Spleen", "Testis", "Lymphocyte"))]
        wb_idx = next((i for i, t in enumerate(tissues) if "blood" in t.lower()), -1)
        sp_idx = next((i for i, t in enumerate(tissues) if "spleen" in t.lower()), -1)
        ebv_idx = next((i for i, t in enumerate(tissues) if "ebv" in t.lower() or "lymphocyte" in t.lower()), -1)
        imm_boost_idx = [i for i, t in enumerate(tissues) if any(k in t.lower() for k in ("blood", "spleen", "ebv", "lymphocyte"))]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 + N_TISSUES: continue
            gid = parts[0].split(".")[0]
            vals = np.array([float(x) for x in parts[2:2 + N_TISSUES]], dtype=np.float32)
            lv = np.log1p(vals)
            mx = float(lv.max())
            tau = float(np.sum(1.0 - lv / (mx + 1e-6)) / max(N_TISSUES - 1, 1)) if mx > 0.1 else 0.0
            b_mean = float(lv[brain_idx].mean()) if brain_idx else 0.0
            i_mean = float(lv[imm_idx].mean()) if imm_idx else 0.0
            summary_3 = np.array([mx / 10.0, tau, (b_mean - i_mean) / 5.0], dtype=np.float32)
            gtex_map[gid] = np.concatenate([lv / 10.0, summary_3], axis=0)
            gtex_raw_imm[gid] = (
                float(vals[wb_idx]) if wb_idx >= 0 else 0.0,
                float(vals[sp_idx]) if sp_idx >= 0 else 0.0,
                float(vals[ebv_idx]) if ebv_idx >= 0 else 0.0,
            )
    GTEX_DIM = N_TISSUES + 3
    print(f"  [GTEx v10] {len(gtex_map):,} genes x {N_TISSUES} tissues (immune cols: WB={wb_idx}, Spleen={sp_idx}, EBV={ebv_idx})", flush=True)

    # Parse GENCODE v46 (only chromosomes needed + map gene_id <-> gene_name)
    gtf_raw = defaultdict(list)
    gene_spans = defaultdict(list)
    gid_to_name = {}
    tx_tes_by_cs = defaultdict(list)
    tx_last_3ss_by_cs = defaultdict(list)
    gene_n_tx = defaultdict(int)
    FMAP = {"exon": 0, "CDS": 1, "UTR": 2}
    tx_exons = defaultdict(list)
    tx_meta = {}
    with gzip.open(hu_gtf, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#": continue
            c = line.split("\t", 8)
            if len(c) < 9: continue
            ch, feat, s, e, sd, attr = c[0], c[2], int(c[3]) - 1, int(c[4]), c[6], c[8]
            if ch not in ALL_HU: continue
            if feat in FMAP:
                gtf_raw[(ch, sd, FMAP[feat])].append((s, e))
            if feat == "gene":
                gi = attr.find('gene_id "')
                gn = attr.find('gene_name "')
                if gi >= 0:
                    gid = attr[gi + 9:attr.find('"', gi + 9)].split(".")[0]
                    gname = attr[gn + 11:attr.find('"', gn + 11)] if gn >= 0 else gid
                    gid_to_name[gid] = gname
                    gene_spans[(ch, sd)].append((s, e, gid, gname))
            elif feat == "transcript":
                ti = attr.find('transcript_id "'); gi = attr.find('gene_id "')
                if ti >= 0 and gi >= 0:
                    tid = attr[ti + 15:attr.find('"', ti + 15)]
                    gid = attr[gi + 9:attr.find('"', gi + 9)].split(".")[0]
                    is_pc = 1.0 if 'protein_coding' in attr else 0.0
                    tes = e if sd == "+" else s
                    tx_tes_by_cs[(ch, sd)].append((tes, is_pc, gid))
                    gene_n_tx[gid] += 1
                    tx_meta[tid] = (ch, sd, gid)
            elif feat == "exon":
                ti = attr.find('transcript_id "')
                if ti >= 0:
                    tid = attr[ti + 15:attr.find('"', ti + 15)]
                    tx_exons[tid].append((s, e))

    for tid, exs in tx_exons.items():
        if tid not in tx_meta: continue
        ch, sd, gid = tx_meta[tid]
        exs.sort()
        term_ex = exs[-1] if sd == "+" else exs[0]
        ss3 = term_ex[0] if sd == "+" else term_ex[1]
        tx_last_3ss_by_cs[(ch, sd)].append((ss3, term_ex[1] - term_ex[0], gid))
    del tx_exons, tx_meta

    gtf_iv, gtf_st = {}, {}
    for key, ivs in gtf_raw.items():
        ivs.sort(); out = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= out[-1][1]:
                if e > out[-1][1]: out[-1] = (out[-1][0], e)
            else: out.append((s, e))
        gtf_iv[key] = out; gtf_st[key] = [x[0] for x in out]

    gene_st = {k: [x[0] for x in v] for k, v in [(k, sorted(v, key=lambda x: x[0])) for k, v in gene_spans.items()]}
    for k in gene_spans: gene_spans[k].sort(key=lambda x: x[0])
    tes_st = {}
    for k in tx_tes_by_cs: tx_tes_by_cs[k].sort(key=lambda x: x[0]); tes_st[k] = [x[0] for x in tx_tes_by_cs[k]]
    ss3_st = {}
    for k in tx_last_3ss_by_cs: tx_last_3ss_by_cs[k].sort(key=lambda x: x[0]); ss3_st[k] = [x[0] for x in tx_last_3ss_by_cs[k]]

    # Parse PhastCons
    pc_iv = defaultdict(list)
    with gzip.open(hu_pc, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            c = line.split("\t")
            if len(c) < 6 or c[1] not in ALL_HU: continue
            pc_iv[c[1]].append((int(c[2]), int(c[3]), min(float(c[5]) / 1000.0, 1.0)))
    pc_st = {}
    for ch in list(pc_iv.keys()):
        pc_iv[ch].sort(key=lambda x: x[0]); pc_st[ch] = [x[0] for x in pc_iv[ch]]

    def lookup_gene(ch, sd, mid):
        gs = gene_spans.get((ch, sd))
        if not gs: return None, None
        sts = gene_st[(ch, sd)]
        lo = max(0, bisect.bisect_right(sts, mid) - 40)
        hi = min(len(gs), bisect.bisect_right(sts, mid) + 2)
        best_gid, best_gn, best_span = None, None, 10**12
        for s, e, gid, gn in gs[lo:hi]:
            if s - 2000 <= mid <= e + 2000 and (e - s) < best_span:
                best_span = e - s; best_gid = gid; best_gn = gn
        return best_gid, best_gn

    def extract_gtf_spans(ch, sd, s0, e0, full_len):
        spans = []
        for fid in (0, 1, 2):
            ivs = gtf_iv.get((ch, sd, fid))
            if not ivs: continue
            sts = gtf_st[(ch, sd, fid)]
            lo = max(0, bisect.bisect_left(sts, s0) - 1); hi = bisect.bisect_right(sts, e0)
            for a, b in ivs[lo:hi]:
                if b <= s0 or a >= e0: continue
                rs, re = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
                if re > rs: spans.append((fid, rs, re))
        return spans

    def extract_pc_spans(ch, sd, s0, e0, full_len):
        ivs = pc_iv.get(ch)
        if not ivs: return []
        sts = pc_st[ch]
        lo = max(0, bisect.bisect_left(sts, s0 - 5000)); hi = bisect.bisect_right(sts, e0)
        spans = []
        for a, b, sc in ivs[lo:hi]:
            if b <= s0 or a >= e0: continue
            rs, re = (max(0, a - s0), min(full_len, b - s0)) if sd == "+" else (max(0, e0 - b), min(full_len, e0 - a))
            if re > rs: spans.append((rs, re, sc))
        return spans

    # 2. Extract Named Autoimmune Multi-PAS Loci from PolyASite 2.0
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

    tb = py2bit.open(str(hg_2bit))
    clens = tb.chroms()
    matched_loci = {}  # gene_name -> best rec

    for (ch, sd), sites in sorted(by_cs.items()):
        sites.sort(key=lambda x: x[0])
        loci, cur = [], [sites[0]]
        for it in sites[1:]:
            if it[0] - cur[-1][0] <= 5000: cur.append(it)
            else: loci.append(cur); cur = [it]
        loci.append(cur)

        tes_list = tx_tes_by_cs.get((ch, sd), [])
        tes_s = tes_st.get((ch, sd), [])
        ss3_list = tx_last_3ss_by_cs.get((ch, sd), [])
        ss3_s = ss3_st.get((ch, sd), [])

        for loc in loci:
            if len(loc) < 2: continue
            if len(loc) > MAX_PAS:
                top_i = sorted(np.argsort([x[1] for x in loc])[-MAX_PAS:])
                loc = [loc[i] for i in top_i]
            tot_tpm = sum(x[1] for x in loc)
            if tot_tpm < 3.0: continue
            c_min, c_max = min(x[0] for x in loc), max(x[0] for x in loc)
            if c_max - c_min > SEQ_LEN - 2048: continue
            mid = (c_min + c_max) // 2
            gid, gname = lookup_gene(ch, sd, mid)
            if gname not in AUTOIMMUNE_PANEL:
                continue

            s0, e0 = mid - HALF, mid + HALF
            if s0 < 0 or e0 > clens.get(ch, 0): continue
            raw = tb.sequence(ch, s0, e0).upper()
            if len(raw) != SEQ_LEN or raw.count("N") > 200: continue
            if sd == "-": raw = raw.translate(COMP_DNA)[::-1]
            seq_u8 = BASE_LUT[np.frombuffer(raw.encode("ascii"), dtype=np.uint8)]

            loc_sorted = sorted(loc, key=lambda x: x[0], reverse=(sd == "-"))
            rel_bins, rel_bps, paus, tpms = [], [], [], []
            for rep, tpm in loc_sorted:
                rel_pos = (rep - (mid - HALF)) if sd == "+" else ((mid + HALF - 1) - rep)
                rel_bps.append(int(np.clip(rel_pos, 0, SEQ_LEN - 1)))
                rel_bins.append(int(np.clip(rel_pos // BIN_SIZE, 0, N_BINS - 1)))
                paus.append(tpm / tot_tpm); tpms.append(tpm)

            # Find best proximal PAS with downstream distal PAS (>= 120 bp away)
            paus_arr = np.array(paus, dtype=np.float32)
            # Candidate proximal sites: not the last site, has PAU >= 0.12, and a distal site >= 120bp downstream
            best_pair = None
            for pi in range(len(paus) - 1):
                if paus[pi] < 0.12: continue
                dist_cands = [k for k in range(pi + 1, len(paus)) if rel_bps[k] - rel_bps[pi] >= 120]
                if not dist_cands: continue
                di = max(dist_cands, key=lambda k: paus[k])
                # Skip severe oligo-dT internal priming at proximal PAS (dn20 A >= 75%)
                dn20 = raw[rel_bps[pi] + 1:rel_bps[pi] + 21]
                if len(dn20) >= 15 and (dn20.count("A") / len(dn20)) >= 0.75:
                    continue
                if best_pair is None or paus[pi] > paus[best_pair[0]]:
                    best_pair = (pi, di)
            if best_pair is None:
                continue
            prox_i, dist_i = best_pair

            # Build multi-omics features (exact match to v8.0)
            gtex_vec = gtex_map.get(gid)
            has_gtex = 1.0 if gtex_vec is not None else 0.0
            if gtex_vec is None:
                gtex_vec = np.zeros(GTEX_DIM, dtype=np.float32)
            wb_tpm, sp_tpm, ebv_tpm = gtex_raw_imm.get(gid, (0.0, 0.0, 0.0))
            n_gene_tx = max(gene_n_tx.get(gid, 1), 1)

            site_tes_counts = []
            for rep, _ in loc_sorted:
                lo_t = bisect.bisect_left(tes_s, rep - 60); hi_t = bisect.bisect_right(tes_s, rep + 60)
                cnt = hi_t - lo_t
                pc_cnt = sum(1 for _, is_pc, _ in tes_list[lo_t:hi_t] if is_pc > 0.5)
                site_tes_counts.append((cnt, pc_cnt))
            tot_tes_l = max(sum(x[0] for x in site_tes_counts), 1)

            first_rep = loc_sorted[0][0]
            best_ss3_dist, best_ex_len = 1000.0, 1000.0
            if ss3_s:
                if sd == "+":
                    idx_s = bisect.bisect_right(ss3_s, first_rep) - 1
                    if idx_s >= 0:
                        best_ss3_dist = max(0.0, float(first_rep - ss3_list[idx_s][0])); best_ex_len = float(ss3_list[idx_s][1])
                else:
                    idx_s = bisect.bisect_left(ss3_s, first_rep)
                    if idx_s < len(ss3_list):
                        best_ss3_dist = max(0.0, float(ss3_list[idx_s][0] - first_rep)); best_ex_len = float(ss3_list[idx_s][1])

            site_omics = []
            first_bp = rel_bps[0]
            for k, (rep, _) in enumerate(loc_sorted):
                bp = rel_bps[k]
                cnt_t, pc_t = site_tes_counts[k]
                dist_from_3ss = best_ss3_dist + abs(rep - first_rep)
                hex_sc, ugua_n, dse_u, dse_gu = compute_cis_motifs_at_pos(raw, bp)
                ext_seq = raw[first_bp:bp] if bp > first_bp else ""
                ext_len = len(ext_seq)
                are_dens = (ext_seq.count("ATTTA") / max(ext_len / 100.0, 1.0)) if ext_len > 0 else 0.0
                ext_gc = (ext_seq.count("G") + ext_seq.count("C")) / max(ext_len, 1) if ext_len > 0 else 0.45
                ext_u = ext_seq.count("T") / max(ext_len, 1) if ext_len > 0 else 0.25
                site_omics.append([
                    math.log1p(cnt_t) / 3.0, cnt_t / float(tot_tes_l), 1.0 if cnt_t > 0 else 0.0,
                    math.log1p(pc_t) / 3.0, math.log1p(n_gene_tx) / 4.0, math.log1p(dist_from_3ss) / 9.0,
                    math.log1p(best_ex_len) / 9.0, has_gtex, hex_sc, ugua_n, dse_u, dse_gu,
                    math.log1p(ext_len) / 9.0, min(are_dens, 2.0) / 2.0, ext_gc, ext_u,
                ])

            rec = {
                "gene": gname, "ensg": gid, "chrom": ch, "strand": sd,
                "zero_leakage": ch in HU_TEST,
                "pathway": AUTOIMMUNE_PANEL[gname][0],
                "rationale": AUTOIMMUNE_PANEL[gname][1],
                "raw_seq": raw, "seq_u8": seq_u8,
                "gtf_spans": extract_gtf_spans(ch, sd, s0, e0, SEQ_LEN),
                "pc_spans": extract_pc_spans(ch, sd, s0, e0, SEQ_LEN),
                "pas_bins": np.array(rel_bins, dtype=np.int64),
                "pas_bps": np.array(rel_bps, dtype=np.int64),
                "paus": paus_arr, "tot_tpm": float(tot_tpm),
                "prox_i": prox_i, "dist_i": dist_i,
                "gtex_vec": gtex_vec,
                "wb_tpm": wb_tpm, "sp_tpm": sp_tpm, "ebv_tpm": ebv_tpm,
                "site_omics": np.array(site_omics, dtype=np.float32),
            }
            if gname not in matched_loci or tot_tpm > matched_loci[gname]["tot_tpm"]:
                matched_loci[gname] = rec
    tb.close()

    # Sort: Zero-Leakage chr20-22 first, then by proximal PAU * log1p(immune TPM)
    targets = sorted(
        matched_loci.values(),
        key=lambda r: (0 if r["zero_leakage"] else 1, -float(r["paus"][r["prox_i"]]) * math.log1p(r["wb_tpm"] + r["sp_tpm"] + r["ebv_tpm"] + 1.0)),
    )[:18]
    n_zl = sum(1 for r in targets if r["zero_leakage"])
    print(f"  [Autoimmune Panel] Matched {len(matched_loci)} named genes -> Selected Top {len(targets)} ({n_zl} Zero-Leakage chr20-22 Held-Out!)", flush=True)
    for r in targets:
        tag = "ZERO-LEAK" if r["zero_leakage"] else "GENOME   "
        print(f"    [{tag}] {r['gene']:<8s} ({r['chrom']}{r['strand']}, {r['pathway']:<16s}) | K={len(r['paus'])} | Obs_Prox={r['paus'][r['prox_i']]:.2f} | GTEx WB={r['wb_tpm']:.1f} Sp={r['sp_tpm']:.1f} EBV={r['ebv_tpm']:.1f}", flush=True)

    # 3. Load ImmunoASO-v8.0 & ImmunoASO-ChemGT Checkpoints
    v8_ck = torch.load(CKPT_DIR / "immunoaso_v8_multiomics_gtex.pt", map_location=DEVICE, weights_only=False)
    rbp_json = CKPT_DIR / "rbp_names_126.json"
    if "rbps" in v8_ck:
        rbp_names = v8_ck["rbps"]
    elif rbp_json.exists():
        rbp_names = json.loads(rbp_json.read_text(encoding="utf-8"))
    else:
        rbp_names = [f"RBP_{i:03d}" for i in range(126)]
    v8_model = ImmunoASOv8(n_rbps=len(rbp_names), in_channels=10, gtex_dim=v8_ck["gtex_dim"], d_site=384, dropout=0.15).to(DEVICE)
    v8_model.load_state_dict(v8_ck["model"])
    v8_model.eval()
    print(f"  [Loaded] ImmunoASO-v8.0 (gtex_dim={v8_ck['gtex_dim']}, {len(rbp_names)} RBPs)", flush=True)

    chem_path = CKPT_DIR / "immunoaso_chemgt_dose_response.pt"
    chem_model = None
    if chem_path.exists():
        c_ck = torch.load(chem_path, map_location=DEVICE, weights_only=False)
        chem_model = ImmunoASOChemGT(d_model=128, n_layers=4, nhead=4, n_scalars=9, out_dim=1).to(DEVICE)
        chem_model.load_state_dict(c_ck["model"])
        chem_model.eval()
        print(f"  [Loaded] ImmunoASO-ChemGT (ASO Atlas 2.0 real-patent scorer)", flush=True)

    @torch.no_grad()
    def score_chemgt_batch(helm_list, log_dose=2.0):
        if chem_model is None or not helm_list:
            return [0.5] * len(helm_list)
        B_l, S_l, L_l, M_l, SC_l = [], [], [], [], []
        for hs in helm_list:
            b, s, l, m, sc = parse_helm_aso(hs, log_dose=log_dose)
            B_l.append(b); S_l.append(s); L_l.append(l); M_l.append(m); SC_l.append(sc)
        bt = torch.from_numpy(np.stack(B_l)).to(DEVICE)
        st = torch.from_numpy(np.stack(S_l)).to(DEVICE)
        lt = torch.from_numpy(np.stack(L_l)).to(DEVICE)
        mt = torch.from_numpy(np.stack(M_l)).to(DEVICE)
        sct = torch.from_numpy(np.stack(SC_l)).to(DEVICE)
        preds = chem_model(bt, st, lt, mt, sct).float().cpu().numpy()
        # Normalize dose_response inhibition prediction to [0, 1] potency scale
        return [round(float(np.clip(p, 0.0, 100.0) / 100.0 if p > 1.5 else np.clip(p, 0.0, 1.0)), 4) for p in preds]

    # Helper to construct v8 tensors for a locus given x (10, 16384) and seq_str
    def build_v8_inputs(rec, x_arr, seq_str):
        K = min(len(rec["pas_bins"]), MAX_PAS)
        site_bins = np.zeros(MAX_PAS, dtype=np.int64)
        site_mask = np.zeros(MAX_PAS, dtype=np.bool_)
        site_geom = np.zeros((MAX_PAS, 26), dtype=np.float32)
        local_crops = np.zeros((MAX_PAS, 10, LOCAL_WIN), dtype=np.float32)
        bps = [int(rec["pas_bins"][k]) * BIN_SIZE + BIN_SIZE // 2 for k in range(K)]
        span = max(float(bps[-1] - bps[0]), 1.0) if K >= 2 else 1.0
        for k in range(K):
            site_bins[k] = int(rec["pas_bins"][k])
            site_mask[k] = True
            bp = bps[k]
            s_c = bp - LOCAL_WIN // 2; e_c = s_c + LOCAL_WIN
            src_s, src_e = max(0, s_c), min(SEQ_LEN, e_c)
            dst_s = src_s - s_c
            local_crops[k, :, dst_s:dst_s + (src_e - src_s)] = x_arr[:, src_s:src_e]

            d_prev = float(bp - bps[k - 1]) if k > 0 else 0.0
            d_next = float(bps[k + 1] - bp) if k < K - 1 else 0.0
            w0, w1 = max(0, bp - 40), min(SEQ_LEN, bp + 40)
            site_geom[k, :10] = [
                k / max(K - 1, 1), 1.0 if k == 0 else 0.0, 1.0 if k == K - 1 else 0.0,
                math.log1p(d_prev) / 9.0, math.log1p(d_next) / 9.0,
                float(bp - bps[0]) / span, math.log1p(float(bps[-1] - bp)) / 9.0,
                float(x_arr[7, w0:w1].mean()), float(1.0 - x_arr[8, w0:w1].mean()), float(x_arr[9, w0:w1].mean()),
            ]
            site_geom[k, 10:] = rec["site_omics"][k].copy()
            # Recompute core PAS cis-motifs on (possibly ASO-occluded) sequence!
            hex_sc, ugua_n, dse_u, dse_gu = compute_cis_motifs_at_pos(seq_str, int(rec["pas_bps"][k]))
            site_geom[k, 18] = hex_sc
            site_geom[k, 19] = ugua_n
            site_geom[k, 20] = dse_u
            site_geom[k, 21] = dse_gu
        return local_crops, site_bins, site_geom, site_mask

    # 4. Run End-to-End Multi-Omics Steric-Blocking ASO Tiling on Every Named Autoimmune Gene
    all_candidates = []
    gene_summaries = []
    offsets = list(range(-180, 121, 6))  # 51 tiles per gene (6-nt resolution!)

    for rank_g, rec in enumerate(targets, 1):
        seq_u8 = rec["seq_u8"]
        x_wt = np.zeros((10, SEQ_LEN), dtype=np.float32)
        for b in range(4): x_wt[b] = (seq_u8 == b)
        for fid, rs, re in rec["gtf_spans"]: x_wt[4 + fid, rs:re] = 1.0
        for rs, re, sc in rec["pc_spans"]: x_wt[7, rs:re] = sc
        ch8, ch9 = compute_rna_struct_tracks(seq_u8)
        x_wt[8] = ch8; x_wt[9] = ch9

        lc_wt, sb_wt, sg_wt, sm_wt = build_v8_inputs(rec, x_wt, rec["raw_seq"])
        gv_nat = rec["gtex_vec"].copy()
        # Immune-Activated FiLM Counterfactual: boost Whole Blood / Spleen / EBV-Lymphocytes
        gv_imm = gv_nat.copy()
        for ii in imm_boost_idx:
            gv_imm[ii] = max(float(gv_imm[ii]), 0.65)
        gv_imm[-1] = min(float(gv_imm[-1]), -0.40)  # immune-dominant (brain - immune < 0)

        prox_i, dist_i = rec["prox_i"], rec["dist_i"]
        prox_bp = int(rec["pas_bps"][prox_i])

        with torch.no_grad(), torch.amp.autocast("cuda" if DEVICE.type == "cuda" else "cpu", dtype=AMP_DTYPE):
            wt_logits_nat, wt_rbp = v8_model.forward_with_rbp(
                torch.from_numpy(x_wt[None]).to(DEVICE),
                torch.from_numpy(lc_wt[None]).to(DEVICE),
                torch.from_numpy(sb_wt[None]).to(DEVICE),
                torch.from_numpy(sg_wt[None]).to(DEVICE),
                torch.from_numpy(sm_wt[None]).to(DEVICE),
                torch.from_numpy(gv_nat[None]).to(DEVICE),
            )
            wt_logits_imm, _ = v8_model.forward_with_rbp(
                torch.from_numpy(x_wt[None]).to(DEVICE),
                torch.from_numpy(lc_wt[None]).to(DEVICE),
                torch.from_numpy(sb_wt[None]).to(DEVICE),
                torch.from_numpy(sg_wt[None]).to(DEVICE),
                torch.from_numpy(sm_wt[None]).to(DEVICE),
                torch.from_numpy(gv_imm[None]).to(DEVICE),
            )
        wt_p_nat = F.softmax(wt_logits_nat[0].float(), dim=-1).cpu().numpy()
        wt_p_imm = F.softmax(wt_logits_imm[0].float(), dim=-1).cpu().numpy()
        wt_rbp_np = wt_rbp[0].cpu().numpy()  # [126, 2048]

        # Build 51 steric-blocking ASO tiles
        bx_l, blc_l, bsb_l, bsg_l, bsm_l, meta_l = [], [], [], [], [], []
        raw_seq = rec["raw_seq"]
        for off in offsets:
            s_bp = prox_bp + off
            e_bp = s_bp + 20
            if s_bp < 25 or e_bp > SEQ_LEN - 25: continue
            target_dna = raw_seq[s_bp:e_bp]
            if "N" in target_dna: continue
            xm = x_wt.copy()
            xm[0:4, s_bp:e_bp] = 0.0
            xm[8, s_bp:e_bp] = 1.0  # duplexed with ASO
            masked_seq = raw_seq[:s_bp] + ("N" * 20) + raw_seq[e_bp:]
            lc_m, sb_m, sg_m, sm_m = build_v8_inputs(rec, xm, masked_seq)
            bx_l.append(xm); blc_l.append(lc_m); bsb_l.append(sb_m); bsg_l.append(sg_m); bsm_l.append(sm_m)
            meta_l.append((off, s_bp, e_bp, target_dna))

        # Batched v8.0 inference (Native + Immune FiLM)
        M = len(bx_l)
        bx_t = torch.from_numpy(np.stack(bx_l))
        blc_t = torch.from_numpy(np.stack(blc_l))
        bsb_t = torch.from_numpy(np.stack(bsb_l))
        bsg_t = torch.from_numpy(np.stack(bsg_l))
        bsm_t = torch.from_numpy(np.stack(bsm_l))
        gv_nat_t = torch.from_numpy(np.repeat(gv_nat[None], M, axis=0))
        gv_imm_t = torch.from_numpy(np.repeat(gv_imm[None], M, axis=0))

        p_nat_m, p_imm_m, rbp_m = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda" if DEVICE.type == "cuda" else "cpu", dtype=AMP_DTYPE):
            for st in range(0, M, 16):
                ed = min(M, st + 16)
                ln, rp = v8_model.forward_with_rbp(
                    bx_t[st:ed].to(DEVICE), blc_t[st:ed].to(DEVICE), bsb_t[st:ed].to(DEVICE),
                    bsg_t[st:ed].to(DEVICE), bsm_t[st:ed].to(DEVICE), gv_nat_t[st:ed].to(DEVICE),
                )
                li, _ = v8_model.forward_with_rbp(
                    bx_t[st:ed].to(DEVICE), blc_t[st:ed].to(DEVICE), bsb_t[st:ed].to(DEVICE),
                    bsg_t[st:ed].to(DEVICE), bsm_t[st:ed].to(DEVICE), gv_imm_t[st:ed].to(DEVICE),
                )
                p_nat_m.append(F.softmax(ln.float(), dim=-1).cpu().numpy())
                p_imm_m.append(F.softmax(li.float(), dim=-1).cpu().numpy())
                rbp_m.append(rp.cpu().numpy())
        p_nat_m = np.concatenate(p_nat_m, 0)
        p_imm_m = np.concatenate(p_imm_m, 0)
        rbp_m = np.concatenate(rbp_m, 0)

        # Build HELM formulas and batch-score with real-patent ChemGT
        aso_seqs = [td.translate(COMP_DNA)[::-1] for _, _, _, td in meta_l]
        helms_ps = [build_helm_steric(a, "MOE_PS_5mC") for a in aso_seqs]
        helms_po = [build_helm_steric(a, "MOE_PO_MIXMER") for a in aso_seqs]
        chem_ps = score_chemgt_batch(helms_ps, log_dose=2.0)
        chem_po = score_chemgt_batch(helms_po, log_dose=2.0)

        tile_rows = []
        for ti, (off, s_bp, e_bp, _) in enumerate(meta_l):
            d_prox_nat = float(p_nat_m[ti, prox_i] - wt_p_nat[prox_i])
            d_dist_nat = float(p_nat_m[ti, dist_i] - wt_p_nat[dist_i])
            d_prox_imm = float(p_imm_m[ti, prox_i] - wt_p_imm[prox_i])
            d_dist_imm = float(p_imm_m[ti, dist_i] - wt_p_imm[dist_i])
            rna_access = float(1.0 - x_wt[8, s_bp:e_bp].mean())
            turner_dg = float(x_wt[9, s_bp:e_bp].mean())

            b0, b1 = max(0, s_bp // BIN_SIZE - 1), min(N_BINS, e_bp // BIN_SIZE + 2)
            rbp_delta = (wt_rbp_np[:, b0:b1] - rbp_m[ti, :, b0:b1]).mean(axis=1)
            top_ri = np.argsort(rbp_delta)[-3:][::-1]
            top_rbps = [(rbp_names[ri], round(float(rbp_delta[ri]), 3)) for ri in top_ri if rbp_delta[ri] > 0.025]
            rbp_str = "; ".join(f"{n}(-{v:.2f})" for n, v in top_rbps) if top_rbps else "Core_CPA_Steric"

            aso_dna = aso_seqs[ti]
            safety = score_immuno_stealth(aso_dna)
            eff = max(0.0, -0.5 * (d_prox_nat + d_prox_imm))
            # Composite Clinical Design Score: APA shift + TLR7/8 stealth + RNA accessibility + ChemGT potency
            composite = (
                0.45 * min(eff / 0.35, 1.0)
                + 0.25 * safety["stealth_score"]
                + 0.15 * rna_access
                + 0.15 * chem_po[ti]
            )
            tile_rows.append({
                "gene": rec["gene"], "ensg": rec["ensg"],
                "chrom": rec["chrom"], "strand": rec["strand"],
                "zero_leakage_chr20_22": rec["zero_leakage"],
                "pathway": rec["pathway"],
                "gtex_whole_blood_tpm": round(rec["wb_tpm"], 1),
                "gtex_spleen_tpm": round(rec["sp_tpm"], 1),
                "gtex_ebv_lymph_tpm": round(rec["ebv_tpm"], 1),
                "obs_prox_pau": round(float(rec["paus"][prox_i]), 4),
                "v8_wt_prox_pau": round(float(wt_p_nat[prox_i]), 4),
                "v8_wt_dist_pau": round(float(wt_p_nat[dist_i]), 4),
                "offset_from_prox_pas_nt": int(off),
                "aso_seq_5to3": aso_dna,
                "delta_prox_native": round(d_prox_nat, 4),
                "delta_dist_native": round(d_dist_nat, 4),
                "delta_prox_immune_film": round(d_prox_imm, 4),
                "delta_dist_immune_film": round(d_dist_imm, 4),
                "rna_accessibility": round(rna_access, 4),
                "turner_stack_norm": round(turner_dg, 4),
                "displaced_rbps": rbp_str,
                "chemgt_potency_moe_ps": chem_ps[ti],
                "chemgt_potency_moe_po": chem_po[ti],
                **safety,
                "helm_moe_ps_5mc": helms_ps[ti],
                "helm_moe_po_mixmer": helms_po[ti],
                "composite_score": round(float(composite), 4),
            })

        tile_rows.sort(key=lambda r: -r["composite_score"])
        best_r = tile_rows[0]
        all_candidates.extend(tile_rows[:5])
        gene_summaries.append({
            "gene": rec["gene"], "zero_leakage": rec["zero_leakage"], "pathway": rec["pathway"],
            "wb_tpm": rec["wb_tpm"], "sp_tpm": rec["sp_tpm"], "ebv_tpm": rec["ebv_tpm"],
            "wt_prox": float(wt_p_nat[prox_i]),
            "best_d_prox_nat": best_r["delta_prox_native"],
            "best_d_prox_imm": best_r["delta_prox_immune_film"],
            "best_d_dist_nat": best_r["delta_dist_native"],
            "best_stealth": best_r["stealth_score"],
            "best_chemgt": best_r["chemgt_potency_moe_po"],
            "best_access": best_r["rna_accessibility"],
            "best_aso": best_r["aso_seq_5to3"],
            "best_off": best_r["offset_from_prox_pas_nt"],
            "displaced_rbps": best_r["displaced_rbps"],
            "tiles": tile_rows,
        })
        zl_tag = "[ZL]" if rec["zero_leakage"] else "    "
        print(f"  [{rank_g:2d}/{len(targets)}] {zl_tag} {rec['gene']:<8s} | WT={wt_p_nat[prox_i]:.2f} | "
              f"ΔProx(Nat/Imm)={best_r['delta_prox_native']:+.3f}/{best_r['delta_prox_immune_film']:+.3f} (ΔDist={best_r['delta_dist_native']:+.3f}) | "
              f"Stealth={best_r['stealth_score']:.2f} | ChemGT={best_r['chemgt_potency_moe_po']:.2f} | "
              f"off={best_r['offset_from_prox_pas_nt']:+4d}nt | {best_r['aso_seq_5to3']} | {best_r['displaced_rbps']}", flush=True)

    # 5. Export Synthesis-Ready CSV & JSON Summary
    all_candidates.sort(key=lambda r: -r["composite_score"])
    csv_path = OUT_DIR / "autoimmune_aso_v8_candidates.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_candidates[0].keys()))
        w.writeheader()
        w.writerows(all_candidates)

    json_path = OUT_DIR / "autoimmune_aso_v8_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "engine": "ImmunoASO-v8.0 Multi-Omics (GTEx v10 FiLM + GENCODE TES/3'SS + 1-bp/16-kb Dual-Res) + ImmunoASO-ChemGT",
            "n_genes_screened": len(gene_summaries),
            "n_zero_leakage_genes": sum(1 for g in gene_summaries if g["zero_leakage"]),
            "n_candidates_exported": len(all_candidates),
            "gene_leads": [{k: v for k, v in g.items() if k != "tiles"} for g in gene_summaries],
            "top15_candidates": all_candidates[:15],
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)

    # 6. 4-Panel Publication-Style Summary Figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=180)

    # Panel A: Best Zero-Leakage Autoimmune Gene Tiling Profile (Native vs Immune FiLM)
    zl_genes = [g for g in gene_summaries if g["zero_leakage"]]
    hero = max(zl_genes if zl_genes else gene_summaries, key=lambda x: -x["best_d_prox_nat"])
    ts = sorted(hero["tiles"], key=lambda r: r["offset_from_prox_pas_nt"])
    offs = [r["offset_from_prox_pas_nt"] for r in ts]
    ax = axes[0, 0]
    ax.plot(offs, [-r["delta_prox_native"] for r in ts], "-o", color="#2563eb", lw=2, ms=3, label="Native GTEx FiLM (-ΔProx PAU)")
    ax.plot(offs, [-r["delta_prox_immune_film"] for r in ts], "--s", color="#dc2626", lw=1.6, ms=2.5, alpha=0.85, label="Immune-Tissue FiLM (-ΔProx PAU)")
    ax.axvline(0, color="#475569", ls=":", lw=1.2, label="Proximal PAS Cleavage Site")
    ax.set_xlabel("20-nt ASO Offset from Proximal PAS (nt)"); ax.set_ylabel("Proximal Suppression (-ΔPAU)")
    ax2 = ax.twinx()
    ax2.fill_between(offs, 0, [r["rna_accessibility"] for r in ts], color="#10b981", alpha=0.15)
    ax2.set_ylabel("RNA Accessibility (1 - Stem)", color="#059669"); ax2.set_ylim(0, 1.05)
    ax.set_title(f"A. Zero-Leakage Tiling Map: {hero['gene']} ({hero['pathway']})", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)

    # Panel B: Multi-Gene APA Rescue across Named Autoimmune Targets
    ax = axes[0, 1]
    gs_plot = sorted(gene_summaries, key=lambda g: g["best_d_prox_nat"])[:14]
    y_p = np.arange(len(gs_plot))
    labels = [f"{g['gene']}{'*' if g['zero_leakage'] else ''} ({g['pathway'].split('/')[0].strip()})" for g in gs_plot]
    ax.barh(y_p - 0.18, [-g["best_d_prox_nat"] for g in gs_plot], height=0.35, color="#4f46e5", label="Native GTEx (-ΔProx)")
    ax.barh(y_p + 0.18, [-g["best_d_prox_imm"] for g in gs_plot], height=0.35, color="#e11d48", alpha=0.85, label="Immune FiLM (-ΔProx)")
    ax.set_yticks(y_p); ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Predicted Proximal PAS Suppression (-ΔPAU)")
    ax.set_title("B. Named Autoimmune Gene APA Rescue (* = chr20-22 Zero-Leakage)", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.25)

    # Panel C: Multi-Objective Pareto (Efficacy vs TLR7/8 Stealth, colored by ChemGT Potency)
    ax = axes[1, 0]
    ex = [-r["delta_prox_immune_film"] for r in all_candidates]
    sy = [r["stealth_score"] for r in all_candidates]
    cc = [r["chemgt_potency_moe_po"] for r in all_candidates]
    sc = ax.scatter(ex, sy, c=cc, cmap="viridis", s=55, edgecolors="#0f172a", lw=0.6, alpha=0.9)
    plt.colorbar(sc, ax=ax, label="ImmunoASO-ChemGT Potency (2'-MOE/PO Mixmer)")
    ax.axhline(0.80, color="#dc2626", ls=":", lw=1.2, label="TLR7/8 Immuno-Stealth Gate (0.80)")
    ax.set_xlabel("Immune-FiLM Proximal Suppression (-ΔPAU)"); ax.set_ylabel("TLR7/8 Immuno-Stealth Score")
    ax.set_title("C. Efficacy × TLR7/8 Safety × Real-Patent ChemGT Pareto", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # Panel D: Top-10 Synthesis-Ready Lead ASOs (1 per unique gene)
    ax = axes[1, 1]
    seen_g, top10 = set(), []
    for r in all_candidates:
        if r["gene"] not in seen_g:
            seen_g.add(r["gene"]); top10.append(r)
        if len(top10) >= 10: break
    y10 = np.arange(len(top10))
    ax.barh(y10, [r["composite_score"] for r in top10], color="#0284c7", edgecolor="#0f172a")
    ax.set_yticks(y10)
    ax.set_yticklabels([f"{r['gene']}{'*' if r['zero_leakage_chr20_22'] else ''} ({r['offset_from_prox_pas_nt']:+d}nt) {r['aso_seq_5to3']}" for r in top10], fontsize=7.8, family="monospace")
    ax.invert_yaxis(); ax.set_xlim(0, 1.15); ax.set_xlabel("Composite Clinical Design Score")
    ax.set_title("D. Top-10 Synthesis-Ready Autoimmune Lead ASOs (2'-MOE / 5mC)", fontweight="bold")
    for i, r in enumerate(top10):
        ax.text(r["composite_score"] + 0.015, i, f"Δ={r['delta_prox_immune_film']:+.2f} S={r['stealth_score']:.2f}", va="center", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)

    plt.suptitle("ImmunoASO-v8.0 Multi-Omics + ChemGT: Named Autoimmune Target Steric-Blocking ASO Suite", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig_path = OUT_DIR / "autoimmune_aso_v8_report.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"=== [DONE] Exported {len(all_candidates)} synthesis-ready ASOs across {len(gene_summaries)} named autoimmune genes ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
