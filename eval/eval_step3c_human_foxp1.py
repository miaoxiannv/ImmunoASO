#!/usr/bin/env python3
"""
Step 3C (真实模型打真靶标):
用真实人类全基因组训练的 Step 3B Gene-Level Competitive Softmax 模型 (r=0.855) + 8-RBP 专家编码器 (AUROC=0.913)，
对真实人类 FOXP1 (chr3, 负链) 3'UTR 的全部内源竞争 PAS 位点进行：
  1. 零样本真实 PAS 相对使用率 (PAU) 预测 vs PolyASite 2.0 实测对比 + 8-RBP 结合预测
  2. 锁定最强近端 PAS 位点，滑窗模拟 18-mer 位阻型 ASO 遮蔽，通过基因级竞争 Softmax 实时观测：
     “近端 PAS 暴跌 -> 远端长 3'UTR 自动回升”的完整调控翻转！
  3. 结合 RNAplfold 热力学与自身免疫 TLR7/8/CpG/G4 安全红线，输出人类 FOXP1 Top 5 位阻 ASO 候选单！
"""
import csv
import gzip
import json
import math
import os
import sys
import urllib.request

import numpy as np
import py2bit
import RNA
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/content/immuno_apa_design")
from models.dual_branch_oracle import DualBranchStructRBPOracle

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/content/immuno_apa_design/data_raw"
OUT_DIR = "/content/immuno_apa_design/runs/step3c_human_foxp1"
RBP_CKPT = "/content/immuno_apa_design/runs/step2_upgrade/rbp_pretrained_backbone.pt"
STEP3A_CKPT = "/content/immuno_apa_design/runs/step3a_dual_branch/best_step3a_pure.pt"
STEP3B_CKPT = "/content/immuno_apa_design/runs/step3b_gene_softmax/best_step3b_gene_softmax.pt"
os.makedirs(OUT_DIR, exist_ok=True)

RBPS = ["PTBP1", "CSTF2", "CSTF2T", "CPSF6", "PABPC4", "HNRNPK", "HNRNPC", "U2AF2"]
SEQ_LEN = 256
HALF = SEQ_LEN // 2
ASO_LEN = 18
RT = 0.61632
COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
COMP_RNA = {"A": "U", "U": "A", "C": "G", "G": "C"}
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3


class GeneCompetitiveAPA(nn.Module):
    def __init__(self, rbp_ckpt: str, step3a_ckpt: str, d_comp: int = 128):
        super().__init__()
        self.site_enc = DualBranchStructRBPOracle(rbp_ckpt, n_rbps=8, d_model=160, seq_len=256, use_distal=False)
        self.site_proj = nn.Sequential(nn.LayerNorm(648 + 6 + 1), nn.Linear(648 + 6 + 1, d_comp), nn.GELU(), nn.Dropout(0.15))
        enc_layer = nn.TransformerEncoderLayer(d_comp, 4, d_comp * 2, 0.15, activation="gelu", batch_first=True)
        self.comp_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.logit_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    def encode_sites(self, x_oh, x_st):
        rbp_seq_feat, rbp_probs = self.site_enc._extract_rbp_features(x_oh)
        x_in = torch.cat([x_oh, x_st], dim=-1).transpose(1, 2)
        h = self.site_enc.conv_tower(self.site_enc.stem(x_in) + self.site_enc.pos_emb)
        r_feat = self.site_enc.rbp_proj(rbp_seq_feat)
        gate = self.site_enc.rbp_gate(torch.cat([h, r_feat], dim=1))
        h = self.site_enc.transformer((h + gate * r_feat).transpose(1, 2))
        L = h.size(1)
        feat = torch.cat([
            h[:, L//2 - 24: L//2 + 24, :].mean(1),
            h[:, L//2 - 64: L//2 + 64, :].mean(1),
            h.mean(1), h.max(1).values, rbp_probs
        ], dim=-1)
        return feat, self.site_enc.head(feat), rbp_probs

    def forward_single_gene(self, x_oh, x_st, geom):
        # x_oh: (M, 256, 4), x_st: (M, 256, 2), geom: (M, 6)
        feat, raw_logit, rbp_probs = self.encode_sites(x_oh, x_st)
        tokens = self.site_proj(torch.cat([feat, geom, raw_logit], dim=-1)).unsqueeze(0)  # (1, M, d_comp)
        h_comp = self.comp_transformer(tokens)
        logits = self.logit_head(h_comp).squeeze(0).squeeze(-1) + raw_logit.squeeze(-1)   # (M,)
        return F.softmax(logits, dim=0), rbp_probs


print("=== [1] 从 Ensembl 查询人类 FOXP1 (GRCh38) 基因座并提取 PolyASite 2.0 全部真实竞争 PAS ===")
req = urllib.request.Request("https://rest.ensembl.org/lookup/symbol/homo_sapiens/FOXP1?expand=0",
                             headers={"Accept": "application/json", "User-Agent": "immuno-apa/1.0"})
with urllib.request.urlopen(req, timeout=30) as r:
    ginfo = json.loads(r.read().decode("utf-8"))

g_chr = "chr" + str(ginfo["seq_region_name"]).replace("chr", "")
g_start, g_end = int(ginfo["start"]), int(ginfo["end"])
g_strand = "+" if int(ginfo["strand"]) == 1 else "-"
print(f"Human FOXP1 ({ginfo['id']}): {g_chr}:{g_start:,}-{g_end:,} ({g_strand})")

# 提取 FOXP1 基因范围内所有 PolyASite 2.0 真实 TE (3'UTR) poly(A) 位点
foxp1_sites = []
with gzip.open(os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz"), "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"):
            continue
        cols = line.strip().split("\t")
        if len(cols) < 10 or cols[9] != "TE":
            continue
        ch = cols[0] if cols[0].startswith("chr") else ("chr" + cols[0])
        if ch != g_chr or cols[5] != g_strand:
            continue
        rep = int(cols[3].split(":")[1])
        if g_start <= rep <= g_end:
            tpm = float(cols[4])
            if tpm >= 0.2:
                foxp1_sites.append((rep, tpm, cols[10] if len(cols) > 10 else ""))

# 聚焦最主要的串联 3'UTR 基因座（间距 <= 8000 bp 最大总表达集群）
foxp1_sites.sort(key=lambda x: x[0])
loci, cur = [], [foxp1_sites[0]]
for item in foxp1_sites[1:]:
    if item[0] - cur[-1][0] <= 8000:
        cur.append(item)
    else:
        loci.append(cur); cur = [item]
loci.append(cur)
main_locus = max(loci, key=lambda loc: sum(x[1] for x in loc))
# 按转录方向排序 (5' -> 3': 近端在前，远端在后)
main_locus.sort(key=lambda x: x[0], reverse=(g_strand == "-"))
tot_tpm = sum(x[1] for x in main_locus)
M = len(main_locus)
print(f"定位到 FOXP1 主 3'UTR 串联 APA 基因座: 共 {M} 个真实内源竞争 PAS (总 TPM = {tot_tpm:.1f})")

# 提取每个 PAS 位点的 256nt 真实 RNA 序列与 RNAplfold 二级结构
tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
seqs_rna, X_list, S_list, obs_pau, coords = [], [], [], [], []
for rep, tpm, sig in main_locus:
    s = tb.sequence(g_chr, rep - HALF, rep + HALF).upper()
    if g_strand == "-":
        s = s.translate(COMP_DNA)[::-1]
    rna_s = s.replace("T", "U")
    seqs_rna.append(rna_s)
    arr = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
    X_list.append(F.one_hot(torch.from_numpy(arr.astype(np.int64)), 4).float())
    up = RNA.pfl_fold_up(rna_s, 4, 80, 60)
    st_arr = np.zeros((SEQ_LEN, 2), dtype=np.float32)
    for j in range(1, SEQ_LEN + 1):
        st_arr[j - 1, 0] = up[j][1]
        st_arr[j - 1, 1] = up[j][4] if j >= 4 else up[j][1]
    S_list.append(torch.from_numpy(st_arr))
    obs_pau.append(tpm / tot_tpm)
    coords.append(rep)
tb.close()

X_gene = torch.stack(X_list).to(DEVICE)   # (M, 256, 4)
S_gene = torch.stack(S_list).to(DEVICE)   # (M, 256, 2)
obs_pau = np.array(obs_pau, dtype=np.float32)

# 构造 6 维基因内竞争几何特征
c0 = coords[0]
rel_coords = [abs(c - c0) for c in coords]
span = max(rel_coords[-1] - rel_coords[0], 1)
geom = np.zeros((M, 6), dtype=np.float32)
for k in range(M):
    d_prev = (rel_coords[k] - rel_coords[k - 1]) if k > 0 else 0
    d_next = (rel_coords[k + 1] - rel_coords[k]) if k < M - 1 else 0
    geom[k] = [(rel_coords[k] - rel_coords[0]) / span, 1.0 if k == 0 else 0.0,
               1.0 if k == M - 1 else 0.0, math.log1p(d_prev) / 10.0,
               math.log1p(d_next) / 10.0, math.log(M) / 3.0]
G_gene = torch.from_numpy(geom).to(DEVICE)

# 加载 Step 3B (r=0.855) 真实权重进行推理
model = GeneCompetitiveAPA(RBP_CKPT, STEP3A_CKPT, d_comp=128).to(DEVICE)
model.load_state_dict(torch.load(STEP3B_CKPT, map_location=DEVICE, weights_only=True))
model.eval()

with torch.no_grad():
    wt_pred_pau, wt_rbp_probs = model.forward_single_gene(X_gene, S_gene, G_gene)
wt_pred_np = wt_pred_pau.cpu().numpy()
wt_rbp_np = wt_rbp_probs.cpu().numpy()

print("\n=== [2] 真实人类 FOXP1 竞争 PAS 实测 vs 模型预测 PAU 与 Top RBP 结合 ===")
print(f"{'Site':<6}{'5->3偏移':<10}{'实测PAU':<10}{'预测PAU':<10}{'Top 预测结合 RBP (AUROC=0.913)'}")
for k in range(M):
    top_r = sorted(zip(RBPS, wt_rbp_np[k]), key=lambda x: -x[1])[:3]
    r_str = ", ".join(f"{n}:{p:.2f}" for n, p in top_r)
    tag = " [Distal]" if k == M - 1 else (" [Proximal]" if k == 0 else "")
    print(f"PAS#{k+1:<2}{rel_coords[k]:>5} nt  {obs_pau[k]:<10.3f}{wt_pred_np[k]:<10.3f}{r_str}{tag}")

# 锁定一个高活跃的非远端近端/中间 PAS 作为位阻 ASO 靶点（目标：压低它，把表达推回远端长 3'UTR！）
prox_idx = int(np.argmax(wt_pred_np[:-1]))
dist_idx = M - 1
print(f"\n>>> 锁定 FOXP1 活跃近端靶位点: PAS#{prox_idx+1} (野生型预测 PAU={wt_pred_np[prox_idx]:.3f}, "
      f"远端 PAS#{dist_idx+1} PAU={wt_pred_np[dist_idx]:.3f})")

# =============================================================================
# 3. 真实模型驱动的 18-mer 位阻 ASO 全长扫描 + 基因级远端回升模拟
# =============================================================================
print("\n=== [3] 用 r=0.855 基因级竞争模型扫描 239 条 18-mer 位阻 ASO ===")
target_rna = seqs_rna[prox_idx]
up18 = RNA.pfl_fold_up(target_rna, ASO_LEN, 80, 60)
n_wins = SEQ_LEN - ASO_LEN + 1

cands = []
with torch.no_grad():
    for i in range(n_wins):
        X_mod = X_gene.clone()
        S_mod = S_gene.clone()
        # 物理位阻遮蔽：ASO 贴合 [i, i+18) 后，该区间对 RBP/CPSF 不可见且呈双链态
        X_mod[prox_idx, i:i + ASO_LEN, :] = 0.0
        S_mod[prox_idx, i:i + ASO_LEN, :] = 0.0
        p_mod, _ = model.forward_single_gene(X_mod, S_mod, G_gene)
        p_mod_np = p_mod.cpu().numpy()

        d_prox = float(wt_pred_np[prox_idx] - p_mod_np[prox_idx])   # 近端下降幅度 (越大越好)
        d_dist = float(p_mod_np[dist_idx] - wt_pred_np[dist_idx])   # 远端回升幅度 (越大越好)

        w_rna = target_rna[i:i + ASO_LEN]
        aso_rna = "".join(COMP_RNA[b] for b in reversed(w_rna))
        aso_dna = aso_rna.replace("U", "T")
        gc = (aso_rna.count("G") + aso_rna.count("C")) / ASO_LEN
        p_u18 = max(up18[i + ASO_LEN][ASO_LEN], 1e-12)
        dg_open = -RT * math.log(p_u18)
        dg_dup_moe = float(RNA.duplexfold(w_rna, aso_rna).energy) - 0.25 * ASO_LEN
        _, dg_self = RNA.fold(aso_rna)
        dg_tot = dg_dup_moe + dg_open - float(dg_self)

        # 自免安全红线
        flags, tox = [], 0.0
        gu = (aso_rna.count("G") + aso_rna.count("U")) / ASO_LEN
        if "UUUU" in aso_rna or "UGUGU" in aso_rna or "GUUG" in aso_rna:
            tox += 2.5; flags.append("TLR7/8")
        elif gu > 0.65:
            tox += 1.0; flags.append("High_GU")
        cpg = aso_dna.count("CG")
        if cpg > 0:
            tox += 1.5 * cpg; flags.append(f"CpG(x{cpg})")
        if "GGGG" in aso_rna:
            tox += 3.0; flags.append("GGGG")
        elif "GGG" in aso_rna:
            tox += 1.0; flags.append("GGG")
        if gc < 0.35 or gc > 0.68:
            tox += 1.2; flags.append(f"GC={gc:.0%}")

        thermo_s = np.clip((-dg_tot - 5.0) / 12.0, -1.5, 2.0)
        comp = d_prox * 12.0 + thermo_s - tox * 0.8
        cands.append({
            "pos_rel": i - HALF, "win_i": i, "aso_dna": aso_dna, "gc": gc,
            "d_prox": d_prox, "d_dist": d_dist, "dg_open": dg_open, "dg_tot": dg_tot,
            "tox": tox, "flags": flags, "composite": comp,
            "p_prox_new": float(p_mod_np[prox_idx]), "p_dist_new": float(p_mod_np[dist_idx]),
        })

sorted_c = sorted(cands, key=lambda x: -x["composite"])
top5 = []
for c in sorted_c:
    if all(abs(c["win_i"] - p["win_i"]) >= 8 for p in top5):
        top5.append(c)
    if len(top5) == 5:
        break

print(f"\n>>> 真实人类 FOXP1 PAS#{prox_idx+1} Top 5 位阻型 ASO (由 r=0.855 基因级竞争模型预测):")
print(f"{'Rank':<5}{'相对切割点':<12}{'ASO (5->3 DNA)':<20}{'近端ΔPAU':<10}{'远端回升':<10}{'ΔG_tot':<9}{'毒分':<6}{'标记'}")
for idx, c in enumerate(top5, 1):
    fl = ",".join(c["flags"]) if c["flags"] else "CLEAN"
    print(f"#{idx:<4}{c['pos_rel']:+4d}..{c['pos_rel']+ASO_LEN:+4d}  {c['aso_dna']:<20}"
          f"{-c['d_prox']:<+10.3f}{c['d_dist']:<+10.3f}{c['dg_tot']:<9.1f}{c['tox']:<6.1f}{fl}")

csv_p = os.path.join(OUT_DIR, "human_foxp1_top_asos.csv")
with open(csv_p, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["pos_rel", "aso_dna", "gc", "d_prox", "d_dist", "dg_open", "dg_tot", "tox", "composite", "flags"])
    w.writeheader()
    for c in top5:
        row = {k: c[k] for k in w.fieldnames}
        row["flags"] = ";".join(c["flags"]) if c["flags"] else "CLEAN"
        w.writerow(row)

# 绘图
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# Panel A: FOXP1 全部竞争 PAS 的实测 vs 预测 PAU
ax = axes[0]
x_s = np.arange(M)
w_b = 0.36
ax.bar(x_s - w_b/2, obs_pau, w_b, color="#7f7f7f", label="Observed (PolyASite 2.0)")
ax.bar(x_s + w_b/2, wt_pred_np, w_b, color="#2b8cbe", label="Predicted (Step 3B r=0.855)")
ax.set_xticks(x_s)
ax.set_xticklabels([f"P{k+1}\n({rel_coords[k]//1000:.1f}k)" for k in range(M)], fontsize=8)
ax.set_ylabel("Intra-Gene Relative PAU")
ax.set_title("A. Human FOXP1 Competing PAS (Obs vs Pred)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

# Panel B: 滑窗位阻效应图（近端下降 vs 远端自动回升）
ax = axes[1]
xs = [c["pos_rel"] + ASO_LEN / 2 for c in cands]
ax.plot(xs, [c["d_prox"] for c in cands], color="#d62728", lw=2.0, label="Proximal PAS Suppression (-ΔPAU)")
ax.plot(xs, [c["d_dist"] for c in cands], color="#2ca02c", lw=1.8, ls="--", label="Distal Long-3'UTR Rescue (+ΔPAU)")
ax.axvline(0, color="black", ls=":", lw=1.2, label="Cleavage Site (0 nt)")
for idx, c in enumerate(top5[:3], 1):
    cx = c["pos_rel"] + ASO_LEN / 2
    ax.scatter([cx], [c["d_prox"]], color="#b22222", marker="*", s=110, zorder=6)
    ax.annotate(f"#{idx}", (cx, c["d_prox"]), xytext=(4, 5), textcoords="offset points", fontsize=8.5, fontweight="bold")
ax.set_xlabel("ASO Window Center Relative to Cleavage Site (nt)")
ax.set_ylabel("Predicted PAU Shift (Gene-Level Softmax)")
ax.set_title(f"B. In Silico Steric ASO Scan on FOXP1 PAS#{prox_idx+1}", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.8, loc="upper right")
ax.grid(alpha=0.25)

# Panel C: Top #1 ASO 处理前后的基因内 APA 切换柱状图
ax = axes[2]
best_c = top5[0]
cats = [f"Proximal Target\n(PAS#{prox_idx+1})", f"Distal Long 3'UTR\n(PAS#{dist_idx+1})"]
wt_v = [wt_pred_np[prox_idx], wt_pred_np[dist_idx]]
aso_v = [best_c["p_prox_new"], best_c["p_dist_new"]]
xc = np.arange(2)
b1 = ax.bar(xc - 0.18, wt_v, 0.34, color="#9ecae1", label="Wild-Type (No ASO)")
b2 = ax.bar(xc + 0.18, aso_v, 0.34, color="#e6550d", label=f"+ Top#1 ASO ({best_c['pos_rel']:+d} nt)")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=9)
ax.set_ylim(0, max(wt_v + aso_v) + 0.18)
ax.set_ylabel("Predicted Relative PAU")
ax.set_title("C. Predicted APA Isoform Switch (+Top#1 ASO)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "step3c_human_foxp1_aso.png")
plt.savefig(fig_p, dpi=180)
print(f"\n>>> 结果图: {fig_p}\n>>> 候选表: {csv_p}")
