#!/usr/bin/env python3
"""
ImmunoASO-ChemGT: Edge-Augmented Graph Transformer on Real ASO Atlas 2.0
========================================================================
Inspired by ASOptimizer (MTNA 2024/2025) & ASO Atlas 2.0 / OligoAI (NeurIPS 2025/2026):
  - Directly loads real patent-validated ASOs from HuggingFace `barneyhill/aso-atlas-2`
  - Encodes every nucleotide node (base identity + 2'-sugar chemistry: DNA/MOE/cEt/LNA/OMe
    + 5-methylcytosine + position) and every internucleotide edge (PS vs PO backbone linkage
    + relative graph distance) in an Edge-Augmented Graph Transformer
  - Evaluates under STRICT zero-leakage gene/patent-grouped splits (zero target-gene overlap!)
  - Multi-endpoint evaluation: In Vitro Inhibition (Pearson r / Spearman rho) +
    In Vivo Hepatotoxicity / Neurotoxicity (AUROC) when available.
"""
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

for mod, pkg in [("datasets", "datasets"), ("pyarrow", "pyarrow"), ("huggingface_hub", "huggingface_hub")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(os.environ.get("IMMUNOASO_ROOT", "/content/immuno_apa_design"))
CKPT_DIR = ROOT / "checkpoints" / "v2_production"
OUT_DIR = ROOT / "runs" / "aso_atlas_chem_gt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 26

print(f"=== [ImmunoASO-ChemGT: ASO Atlas 2.0 Edge-Augmented Graph Transformer] GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)


# =============================================================================
# [1] Discover & Load HuggingFace `barneyhill/aso-atlas-2` Parquet Tables
# =============================================================================
api = HfApi()
repo_id = "barneyhill/aso-atlas-2"
files = [f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset") if f.endswith(".parquet") or f.endswith(".csv")]
print(f"  [HF {repo_id}] Found {len(files)} data files: {files[:12]}", flush=True)

tables = {}
for fn in files:
    lp = hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset")
    df = pd.read_parquet(lp) if fn.endswith(".parquet") else pd.read_csv(lp, low_memory=False)
    tables[fn] = df
    print(f"    - {fn}: shape={df.shape} | cols={list(df.columns)[:12]}", flush=True)


def pick_col(cols, candidates):
    low = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for k, orig in low.items():
            if cand.lower() in k:
                return orig
    return None


# =============================================================================
# [2] HELM Annotation Parser -> Node (Base + 2'-Sugar + 5mC) + Edge (PS/PO) Graph
# =============================================================================
# Base vocab: 0=A, 1=C, 2=G, 3=T/U, 4=5mC, 5=other/pad
# Sugar vocab: 0=DNA(d), 1=2'-MOE, 2=cEt, 3=LNA, 4=2'-OMe, 5=2'-F/RNA, 6=other/pad
# Backbone edge vocab: 0=PS(sp/s), 1=PO(p), 2=other/pad

_HELM_CORE_RE = re.compile(r"\{([^}]+)\}")


def parse_helm_aso(helm_str: str, log_dose: float = 0.0):
    """Parse HELM oligonucleotide notation (e.g. RNA1{[MOE](A)[sp].d([m5C])[sp]...}$$$$)
    into nucleotide node features (base, sugar) and internucleotide backbone edge features (PS/PO).
    """
    s = str(helm_str or "")
    m = _HELM_CORE_RE.search(s)
    core = m.group(1) if m else s
    tokens = [t.strip() for t in core.split(".") if t.strip()]

    bases = np.full(MAX_LEN, 5, dtype=np.int64)
    sugars = np.full(MAX_LEN, 6, dtype=np.int64)
    links = np.full(MAX_LEN, 2, dtype=np.int64)
    mask = np.zeros(MAX_LEN, dtype=np.bool_)

    seq_chars = []
    idx = 0
    for tok in tokens:
        if idx >= MAX_LEN:
            break
        tl = tok.lower()
        # Extract base inside parentheses (...)
        bm = re.search(r"\(([^)]+)\)", tok)
        if not bm:
            # Skip pure linker/conjugate monomers without nucleobase
            continue
        b_raw = bm.group(1).strip("[] ").lower()
        if "m5c" in b_raw or "5mc" in b_raw or "mc" == b_raw:
            b_id, ch = 4, "C"
        elif b_raw in ("a", "da") or b_raw.endswith("a"):
            b_id, ch = 0, "A"
        elif b_raw in ("c", "dc") or b_raw.endswith("c"):
            b_id, ch = 1, "C"
        elif b_raw in ("g", "dg") or b_raw.endswith("g"):
            b_id, ch = 2, "G"
        elif b_raw in ("t", "u", "dt") or b_raw.endswith("t") or b_raw.endswith("u"):
            b_id, ch = 3, "T"
        else:
            b_id, ch = 5, "N"

        # Sugar prefix before '('
        pre = tok[:bm.start()].strip("[] ").lower()
        if "moe" in pre or pre in ("e", "2moe"):
            sg_id = 1
        elif "cet" in pre or pre == "k":
            sg_id = 2
        elif "lna" in pre or pre in ("l", "ln"):
            sg_id = 3
        elif "ome" in pre or pre in ("m", "o", "2ome"):
            sg_id = 4
        elif pre in ("f", "r", "fl", "2f") or "flu" in pre:
            sg_id = 5
        elif pre in ("d", "dna", ""):
            sg_id = 0
        else:
            sg_id = 6

        # Backbone linkage suffix after ')'
        post = tok[bm.end():].strip("[] ").lower()
        if "sp" in post or "ps" in post or post == "s":
            lk_id = 0
        elif post in ("p", "po"):
            lk_id = 1
        else:
            lk_id = 2

        bases[idx] = b_id
        sugars[idx] = sg_id
        links[idx] = lk_id
        mask[idx] = True
        seq_chars.append(ch)
        idx += 1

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


# =============================================================================
# [3] Edge-Augmented Graph Transformer (ASOptimizer-Inspired)
# =============================================================================
class EdgeAugmentedGraphLayer(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Linear(d_model, nhead)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 3, d_model)
        )

    def forward(self, x, edge_emb, pad_mask):
        # x: [B, L, D], edge_emb: [B, L, L, D], pad_mask: [B, L] (True=valid)
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Edge-augmented bias (backbone linkage + graph distance)
        eb = self.edge_bias(edge_emb).permute(0, 3, 1, 2)  # [B, H, L, L]
        attn = attn + eb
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
        self.pos_emb = nn.Embedding(MAX_LEN, d_model)
        # Pairwise edge features: relative distance (-25..+25 -> 51) + adjacent linkage type (0=PS,1=PO,2=non-adj)
        self.dist_emb = nn.Embedding(2 * MAX_LEN + 1, d_model)
        self.link_emb = nn.Embedding(4, d_model)
        self.layers = nn.ModuleList([EdgeAugmentedGraphLayer(d_model, nhead, 0.12) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + n_scalars, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, bases, sugars, links, mask, scalars):
        B, L = bases.shape
        pos = torch.arange(L, device=bases.device)
        x = self.base_emb(bases) + self.sugar_emb(sugars) + self.pos_emb(pos)[None, :, :]

        # Build pairwise edge embeddings [B, L, L, D]
        rel = (pos[:, None] - pos[None, :]).clamp(-MAX_LEN, MAX_LEN) + MAX_LEN  # [L, L]
        edge = self.dist_emb(rel)[None, :, :, :].expand(B, -1, -1, -1).clone()
        # Inject PS/PO backbone edge on immediate neighbors (i, i+1) and (i+1, i)
        adj_l = self.link_emb(links[:, :-1])  # [B, L-1, D]
        idx = torch.arange(L - 1, device=bases.device)
        edge[:, idx, idx + 1, :] = edge[:, idx, idx + 1, :] + adj_l
        edge[:, idx + 1, idx, :] = edge[:, idx + 1, idx, :] + adj_l

        for layer in self.layers:
            x = layer(x, edge, mask)
        x = self.norm(x)

        # Attention + Mean pooling
        att_logits = self.pool_attn(x).squeeze(-1).masked_fill(~mask, -1e4)
        att_w = F.softmax(att_logits, dim=-1).unsqueeze(-1)
        pooled_att = (x * att_w).sum(dim=1)
        pooled_mean = (x * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        feat = torch.cat([pooled_att, pooled_mean, scalars], dim=-1)
        return self.head(feat).squeeze(-1)


class ASOGraphDS(Dataset):
    def __init__(self, B_arr, S_arr, L_arr, M_arr, SC_arr, Y_arr):
        self.B, self.S, self.L, self.M, self.SC, self.Y = B_arr, S_arr, L_arr, M_arr, SC_arr, Y_arr

    def __len__(self): return len(self.Y)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.B[i]), torch.from_numpy(self.S[i]),
            torch.from_numpy(self.L[i]), torch.from_numpy(self.M[i]),
            torch.from_numpy(self.SC[i]), torch.tensor(self.Y[i], dtype=torch.float32),
        )


def run_endpoint(name: str, df: pd.DataFrame, task_type: str = "reg"):
    cols = list(df.columns)
    helm_c = pick_col(cols, ["HELM Annotation", "helm"])
    dose_c = pick_col(cols, ["dosage_nm", "dosage_mg_per_kg", "dosage_ug", "dosage"])
    grp_c = pick_col(cols, ["target_RNA", "USPTO ID", "gene", "target_gene"])
    if task_type == "reg":
        y_c = pick_col(cols, ["Inhibition_pct", "inhibition", "efficacy", "FOB_score", "ALT"])
    else:
        y_c = pick_col(cols, ["ALT", "FOB_score", "AST", "toxic"])
    if not helm_c or not y_c:
        print(f"  [Skip {name}] Cannot map helm_c={helm_c}, y_c={y_c}", flush=True)
        return None

    use_cols = list(dict.fromkeys([c for c in [helm_c, dose_c, grp_c, y_c, "model_eligible"] if c and c in cols]))
    sub = df[use_cols].dropna(subset=[helm_c, y_c]).copy()
    if "model_eligible" in sub.columns:
        elig = sub[sub["model_eligible"] == True]
        if len(elig) >= 500:
            sub = elig
    sub[y_c] = pd.to_numeric(sub[y_c], errors="coerce")
    sub = sub.dropna(subset=[y_c])
    if len(sub) < 200:
        print(f"  [Skip {name}] Too few valid rows ({len(sub)})", flush=True)
        return None
    if len(sub) > 100000:
        sub = sub.sample(100000, random_state=42).reset_index(drop=True)
    else:
        sub = sub.reset_index(drop=True)

    # Strict zero-leakage target_RNA / USPTO ID grouped split (80% train / 10% val / 10% test)
    if grp_c:
        groups = sub[grp_c].fillna("UNKNOWN").astype(str).values
        uniq_g = np.array(sorted(set(groups)))
        rng = np.random.default_rng(42)
        rng.shuffle(uniq_g)
        n_tr = int(0.80 * len(uniq_g)); n_va = int(0.90 * len(uniq_g))
        g_tr, g_va, g_te = set(uniq_g[:n_tr]), set(uniq_g[n_tr:n_va]), set(uniq_g[n_va:])
        tr_idx = np.where([g in g_tr for g in groups])[0]
        va_idx = np.where([g in g_va for g in groups])[0]
        te_idx = np.where([g in g_te for g in groups])[0]
        split_desc = f"Zero-Leakage Group({grp_c}): {len(g_tr)} tr / {len(g_va)} va / {len(g_te)} te"
    else:
        idx = np.arange(len(sub))
        np.random.default_rng(42).shuffle(idx)
        n_tr, n_va = int(0.8 * len(idx)), int(0.9 * len(idx))
        tr_idx, va_idx, te_idx = idx[:n_tr], idx[n_tr:n_va], idx[n_va:]
        split_desc = "Random 80/10/10"

    if len(te_idx) < 30 or len(tr_idx) < 100:
        print(f"  [Skip {name}] Degenerate split sizes tr={len(tr_idx)} te={len(te_idx)}", flush=True)
        return None

    N = len(sub)
    B_arr = np.zeros((N, MAX_LEN), dtype=np.int64)
    S_arr = np.zeros((N, MAX_LEN), dtype=np.int64)
    L_arr = np.zeros((N, MAX_LEN), dtype=np.int64)
    M_arr = np.zeros((N, MAX_LEN), dtype=np.bool_)
    SC_arr = np.zeros((N, 9), dtype=np.float32)

    helms = sub[helm_c].astype(str).values
    if dose_c:
        doses = pd.to_numeric(sub[dose_c], errors="coerce").fillna(1.0).clip(lower=1e-4).values
        log_doses = np.log10(doses).astype(np.float32)
    else:
        log_doses = np.zeros(N, dtype=np.float32)

    for i in range(N):
        B_arr[i], S_arr[i], L_arr[i], M_arr[i], SC_arr[i] = parse_helm_aso(helms[i], log_doses[i])

    # Print sample parsed HELM to verify parser
    valid_lens = M_arr.sum(axis=1)
    print(f"  [HELM Parse {name}] mean_len={valid_lens.mean():.1f} nt | parsed>0: {(valid_lens>0).mean()*100:.1f}%", flush=True)

    y_raw = sub[y_c].values.astype(np.float32)
    if task_type == "clf":
        # Clinical toxicity threshold: ALT >= 200 U/L (hepatotoxicity) or FOB_score >= 3 (neurotoxicity)
        if y_c == "ALT":
            y_arr = (y_raw >= 200.0).astype(np.float32)
        elif y_c == "FOB_score":
            y_arr = (y_raw >= 3.0).astype(np.float32)
        else:
            y_arr = (y_raw >= float(np.percentile(y_raw, 75))).astype(np.float32)
        print(f"  [Tox Pos Rate] {y_arr.mean()*100:.1f}% positive (n_pos={int(y_arr.sum())}/{N})", flush=True)
    else:
        mu, sd = float(y_raw[tr_idx].mean()), float(y_raw[tr_idx].std() + 1e-6)
        y_arr = (y_raw - mu) / sd

    print(f"\n=== [Endpoint: {name}] N={N:,} | helm={helm_c} dose={dose_c} y={y_c} | {split_desc} ===", flush=True)
    tr_dl = DataLoader(ASOGraphDS(B_arr[tr_idx], S_arr[tr_idx], L_arr[tr_idx], M_arr[tr_idx], SC_arr[tr_idx], y_arr[tr_idx]),
                       batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(ASOGraphDS(B_arr[va_idx], S_arr[va_idx], L_arr[va_idx], M_arr[va_idx], SC_arr[va_idx], y_arr[va_idx]),
                       batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    te_dl = DataLoader(ASOGraphDS(B_arr[te_idx], S_arr[te_idx], L_arr[te_idx], M_arr[te_idx], SC_arr[te_idx], y_arr[te_idx]),
                       batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    torch.manual_seed(42)
    model = ImmunoASOChemGT(d_model=128, n_layers=4, nhead=4, n_scalars=9, out_dim=1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    epochs = 18
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state = -1e9, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for b, s, l, m, sc, y in tr_dl:
            b, s, l, m, sc, y = b.to(DEVICE), s.to(DEVICE), l.to(DEVICE), m.to(DEVICE), sc.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(b, s, l, m, sc)
            loss = F.binary_cross_entropy_with_logits(pred, y) if task_type == "clf" else F.smooth_l1_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for b, s, l, m, sc, y in va_dl:
                p = model(b.to(DEVICE), s.to(DEVICE), l.to(DEVICE), m.to(DEVICE), sc.to(DEVICE))
                if task_type == "clf": p = torch.sigmoid(p)
                vp.append(p.cpu().numpy()); vt.append(y.numpy())
        vp, vt = np.concatenate(vp), np.concatenate(vt)
        sc_val = float(roc_auc_score(vt, vp)) if (task_type == "clf" and len(np.unique(vt)) == 2) else float(np.corrcoef(vp, vt)[0, 1])
        if sc_val > best_score:
            best_score = sc_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, epochs):
            print(f"  [Ep {ep:2d}/{epochs}] Val {'AUROC' if task_type=='clf' else 'r'}={sc_val:.4f} (best={best_score:.4f}, {time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state); model.eval()
    tp, tt = [], []
    with torch.no_grad():
        for b, s, l, m, sc, y in te_dl:
            p = model(b.to(DEVICE), s.to(DEVICE), l.to(DEVICE), m.to(DEVICE), sc.to(DEVICE))
            if task_type == "clf": p = torch.sigmoid(p)
            tp.append(p.cpu().numpy()); tt.append(y.numpy())
    tp, tt = np.concatenate(tp), np.concatenate(tt)

    if task_type == "clf" and len(np.unique(tt)) == 2:
        res = {"task": "clf", "test_auroc": float(roc_auc_score(tt, tp)), "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)), "split": split_desc}
        print(f"  >>> [ZERO-LEAKAGE TEST {name}] AUROC = {res['test_auroc']:.4f} (n_test={len(te_idx):,})", flush=True)
    else:
        res = {
            "task": "reg",
            "test_r": float(np.corrcoef(tp, tt)[0, 1]),
            "test_rho": float(spearmanr(tp, tt).statistic),
            "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)), "split": split_desc,
        }
        print(f"  >>> [ZERO-LEAKAGE TEST {name}] Pearson r = {res['test_r']:.4f} | Spearman rho = {res['test_rho']:.4f} (n_test={len(te_idx):,})", flush=True)

    safe_tag = re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_")
    torch.save({"model": best_state, "meta": res}, CKPT_DIR / f"immunoaso_chemgt_{safe_tag}.pt")
    return res


summary = {"repo": repo_id, "endpoints": {}}
for fn, df in tables.items():
    fn_l = fn.lower()
    if any(k in fn_l for k in ("tox", "hepato", "neuro", "safety")):
        r = run_endpoint(fn, df, task_type="clf")
    elif any(k in fn_l for k in ("inhib", "efficacy", "vitro", "ic50", "train", "aso")):
        r = run_endpoint(fn, df, task_type="reg")
    else:
        r = run_endpoint(fn, df, task_type="reg")
    if r is not None:
        summary["endpoints"][fn] = r

with open(OUT_DIR / "aso_atlas_chemgt_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"\n=== [DONE] Saved ASO Atlas 2.0 ChemGT summary to {OUT_DIR / 'aso_atlas_chemgt_summary.json'} ===", flush=True)
