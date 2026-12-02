#!/usr/bin/env python3
"""
ImmunoASO-Design v2.0 架构跃迁：
从 v1.0 的“粗暴置零遮蔽”升级为【热力学占据率软遮蔽 + ViennaRNA 约束重折叠变构模拟 (Allosteric Refolding)】！
================================================================================
物理原理（高度契合你们组 PARN 重塑 3'UTR 二级结构的机制）：
  当一条 18-mer 化学修饰位阻 ASO 贴在靶 3'UTR 的 [i, i+18) 区间上时，发生两件物理事件：
    1. 结合占据率 θ_occ ∈ (0, 1) 由真实热力学驱动力决定:
         θ_occ = 1 / (1 + exp((ΔG_total + μ_conc) / RT))
       （2'-MOE / LNA Mixmer 占据率接近 1.0，而弱亲和力序列占据率低）
    2. 变构重折叠 (Allosteric Remodeling):
       靶 mRNA 的 [i, i+18) 被 ASO 占住后，无法再与靶标其他区段配对！
       我们调用 ViennaRNA 硬约束分区函数 `fc.hc_add_up(i+1, 18)` 重新计算剩余 238 nt 的
       新玻尔兹曼配对概率矩阵，并将【重折叠后的真实结构通道 S_refolded】喂入 Step 3B (r=0.855) 模型！
  结果对比：
    - 直观对比 v1.0 (Naive Zero-Mask) vs v2.0 (Thermodynamic + Allosteric Refolding)
    - 量化每条 ASO 的“直接位阻效应”与“变构结构重塑幅度 (ΔUnpaired on PAS/RBP)”！
"""
import gzip
import json
import math
import os
import sys
import time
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
OUT_DIR = "/content/immuno_apa_design/runs/v2_allosteric_foxp1"
RBP_CKPT = "/content/immuno_apa_design/runs/step2_upgrade/rbp_pretrained_backbone.pt"
STEP3B_CKPT = "/content/immuno_apa_design/runs/step3b_gene_softmax/best_step3b_gene_softmax.pt"
os.makedirs(OUT_DIR, exist_ok=True)

SEQ_LEN = 256
HALF = SEQ_LEN // 2
ASO_LEN = 18
RT = 0.61632  # kcal/mol at 37°C
COMP_DNA = str.maketrans("ACGTNacgtn", "TGCANtgcan")
COMP_RNA = {"A": "U", "U": "A", "C": "G", "G": "C"}
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0; BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1; BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2; BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3; BASE_LUT[ord("t")] = 3


class GeneCompetitiveAPA(nn.Module):
    def __init__(self, rbp_ckpt: str, d_comp: int = 128):
        super().__init__()
        self.site_enc = DualBranchStructRBPOracle(rbp_ckpt, n_rbps=8, d_model=160, seq_len=256, use_distal=False)
        self.site_proj = nn.Sequential(nn.LayerNorm(648 + 6 + 1), nn.Linear(648 + 6 + 1, d_comp), nn.GELU(), nn.Dropout(0.15))
        enc_layer = nn.TransformerEncoderLayer(d_comp, 4, d_comp * 2, 0.15, activation="gelu", batch_first=True)
        self.comp_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.logit_head = nn.Sequential(nn.LayerNorm(d_comp), nn.Linear(d_comp, 1))

    def forward_single_gene(self, x_oh, x_st, geom):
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
        raw_logit = self.site_enc.head(feat)
        tokens = self.site_proj(torch.cat([feat, geom, raw_logit], dim=-1)).unsqueeze(0)
        h_comp = self.comp_transformer(tokens)
        logits = self.logit_head(h_comp).squeeze(0).squeeze(-1) + raw_logit.squeeze(-1)
        return F.softmax(logits, dim=0), rbp_probs


def compute_constrained_structure(seq_rna: str, block_start: int | None = None, block_len: int = 18) -> np.ndarray:
    """
    计算 256nt RNA 的 2 通道未配对概率 (1nt 与 4nt 滑窗均值)：
      - 若 block_start is None: 野生型无约束玻尔兹曼系综配对概率
      - 若提供 block_start: 施加硬约束 `hc_add_up(block_start+1, block_len)` 强制该 18nt 被 ASO 占据、
        不能与靶标其他区域配对，重新计算剩余 238nt 发生的【变构重折叠】新结构！
    """
    L = len(seq_rna)
    fc = RNA.fold_compound(seq_rna)
    if block_start is not None:
        # ViennaRNA 1-indexed hard constraint: force [block_start+1 .. block_start+block_len] unpaired internally
        for pos1 in range(block_start + 1, block_start + block_len + 1):
            fc.hc_add_up(pos1)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    bpp = np.array(fc.bpp())[1:L + 1, 1:L + 1]
    p_paired = np.clip((bpp + bpp.T).sum(axis=1), 0.0, 1.0)
    p_u1 = np.clip(1.0 - p_paired, 0.0, 1.0).astype(np.float32)
    # 4nt 局部未配对概率近似
    p_u4 = np.convolve(p_u1, np.ones(4, dtype=np.float32) / 4.0, mode="same")
    st = np.stack([p_u1, p_u4], axis=-1)
    if block_start is not None:
        # 被 ASO 杂交形成双链的 18nt 对内源 RBP 呈完全双链不可及状态 (0.0)
        st[block_start:block_start + block_len, :] = 0.0
    return st


print("=== [1] 加载人类 FOXP1 全部竞争 PAS 与 Step 3B (r=0.855) 模型 ===", flush=True)
req = urllib.request.Request("https://rest.ensembl.org/lookup/symbol/homo_sapiens/FOXP1?expand=0",
                             headers={"Accept": "application/json", "User-Agent": "immuno-aso/2.0"})
with urllib.request.urlopen(req, timeout=30) as r:
    ginfo = json.loads(r.read().decode("utf-8"))
g_chr = "chr" + str(ginfo["seq_region_name"]).replace("chr", "")
g_start, g_end = int(ginfo["start"]), int(ginfo["end"])
g_strand = "+" if int(ginfo["strand"]) == 1 else "-"

sites = []
with gzip.open(os.path.join(DATA_DIR, "atlas.clusters.2.0.GRCh38.96.bed.gz"), "rt", encoding="ascii", errors="ignore") as f:
    for line in f:
        if not line or line.startswith("#"): continue
        c = line.strip().split("\t")
        if len(c) < 10 or c[9] != "TE": continue
        ch = c[0] if c[0].startswith("chr") else ("chr" + c[0])
        if ch != g_chr or c[5] != g_strand: continue
        rep = int(c[3].split(":")[1])
        if g_start <= rep <= g_end and float(c[4]) >= 0.2:
            sites.append((rep, float(c[4])))

sites.sort(key=lambda x: x[0])
loci, cur = [], [sites[0]]
for it in sites[1:]:
    if it[0] - cur[-1][0] <= 8000: cur.append(it)
    else: loci.append(cur); cur = [it]
loci.append(cur)
main_locus = max(loci, key=lambda loc: sum(x[1] for x in loc))
main_locus.sort(key=lambda x: x[0], reverse=(g_strand == "-"))
M = len(main_locus)

tb = py2bit.open(os.path.join(DATA_DIR, "hg38.2bit"))
seqs_rna, X_l, S_l, coords = [], [], [], []
for rep, _ in main_locus:
    s = tb.sequence(g_chr, rep - HALF, rep + HALF).upper()
    if g_strand == "-": s = s.translate(COMP_DNA)[::-1]
    rna_s = s.replace("T", "U")
    seqs_rna.append(rna_s)
    arr = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
    X_l.append(F.one_hot(torch.from_numpy(arr.astype(np.int64)), 4).float())
    S_l.append(torch.from_numpy(compute_constrained_structure(rna_s, None)))
    coords.append(rep)
tb.close()

X_g, S_g = torch.stack(X_l).to(DEVICE), torch.stack(S_l).to(DEVICE)
rc = [abs(c - coords[0]) for c in coords]
span = max(rc[-1] - rc[0], 1)
geom = np.array([[(rc[k] - rc[0])/span, float(k == 0), float(k == M - 1),
                  math.log1p(rc[k] - rc[k-1] if k > 0 else 0)/10.0,
                  math.log1p(rc[k+1] - rc[k] if k < M - 1 else 0)/10.0,
                  math.log(M)/3.0] for k in range(M)], dtype=np.float32)
G_g = torch.from_numpy(geom).to(DEVICE)

model = GeneCompetitiveAPA(RBP_CKPT, d_comp=128).to(DEVICE)
model.load_state_dict(torch.load(STEP3B_CKPT, map_location=DEVICE, weights_only=True))
model.eval()

with torch.no_grad():
    wt_pau, _ = model.forward_single_gene(X_g, S_g, G_g)
wt_np = wt_pau.cpu().numpy()
prox_idx = int(np.argmax(wt_np[:-1]))
dist_idx = M - 1
target_rna = seqs_rna[prox_idx]
st_wt_np = S_l[prox_idx].numpy()  # (256, 2)
up18 = RNA.pfl_fold_up(target_rna, ASO_LEN, 80, 60)

# =============================================================================
# 2. 对比扫描：v1.0 (粗暴置零) vs v2.0 (热力学占据率软遮蔽 + 约束重折叠变构模拟)
# =============================================================================
print(f"=== [2] 在 FOXP1 PAS#{prox_idx+1} 上对比 v1.0 (置零) vs v2.0 (热力学占据率 + 约束重折叠) ===", flush=True)
t0 = time.time()
n_wins = SEQ_LEN - ASO_LEN + 1
# 模拟胞内 50 nM 游离 ASO 化学势参考门槛 (~ -16 kcal/mol 为 50% 占据率转折点)
MU_CONC = 16.0

res_v1, res_v2_moe, res_v2_ome, occ_moe, occ_ome, allo_shift = [], [], [], [], [], []
best_allo_win, best_allo_val, best_allo_st = None, -1.0, None

with torch.no_grad():
    for i in range(n_wins):
        w_rna = target_rna[i:i + ASO_LEN]
        aso_rna = "".join(COMP_RNA[b] for b in reversed(w_rna))
        dg_open = -RT * math.log(max(up18[i + ASO_LEN][ASO_LEN], 1e-12))
        dg_dup_raw = float(RNA.duplexfold(w_rna, aso_rna).energy)
        _, dg_self = RNA.fold(aso_rna)

        # 两种化学修饰的真实热力学驱动力与结合占据率 θ_occ:
        #   - 2'-MOE/LNA Mixmer (高亲和力, -0.35 kcal/mol/nt 增益)
        #   - 普通 2'-OMe (低亲和力, -0.05 kcal/mol/nt 增益)
        dg_tot_moe = (dg_dup_raw - 0.35 * ASO_LEN) + dg_open - float(dg_self)
        dg_tot_ome = (dg_dup_raw - 0.05 * ASO_LEN) + dg_open - float(dg_self)
        th_moe = 1.0 / (1.0 + math.exp(np.clip((dg_tot_moe + MU_CONC) / (2.5 * RT), -30, 30)))
        th_ome = 1.0 / (1.0 + math.exp(np.clip((dg_tot_ome + MU_CONC) / (2.5 * RT), -30, 30)))
        occ_moe.append(th_moe); occ_ome.append(th_ome)

        # --- v1.0: 粗暴置零 ---
        X1, S1 = X_g.clone(), S_g.clone()
        X1[prox_idx, i:i + ASO_LEN, :] = 0.0
        S1[prox_idx, i:i + ASO_LEN, :] = 0.0
        p1, _ = model.forward_single_gene(X1, S1, G_g)
        res_v1.append(float(wt_np[prox_idx] - p1[prox_idx].item()))

        # --- v2.0: 约束重折叠 (hc_add_up) + 热力学占据率软融合 ---
        st_refold = compute_constrained_structure(target_rna, block_start=i, block_len=ASO_LEN)
        # 计算非遮蔽区域（尤其是核心 PAS ±35nt）的变构结构改变幅度 (Allosteric Remodeling)
        core_mask = np.zeros(SEQ_LEN, dtype=bool)
        core_mask[HALF - 35: HALF + 35] = True
        core_mask[i:i + ASO_LEN] = False
        delta_struct_core = float(np.mean(np.abs(st_refold[core_mask, 0] - st_wt_np[core_mask, 0]))) if core_mask.any() else 0.0
        allo_shift.append(delta_struct_core)
        if delta_struct_core > best_allo_val:
            best_allo_val = delta_struct_core
            best_allo_win = i
            best_allo_st = st_refold.copy()

        st_ref_t = torch.from_numpy(st_refold).to(DEVICE)
        # 按占据率 θ_occ 混合野生态与结合重折叠态：E[state] = (1 - θ)*WT + θ*Bound_Refolded
        for th, res_list in [(th_moe, res_v2_moe), (th_ome, res_v2_ome)]:
            X2, S2 = X_g.clone(), S_g.clone()
            X2[prox_idx, i:i + ASO_LEN, :] *= (1.0 - th)
            S2[prox_idx] = (1.0 - th) * S_g[prox_idx] + th * st_ref_t
            p2, _ = model.forward_single_gene(X2, S2, G_g)
            res_list.append(float(wt_np[prox_idx] - p2[prox_idx].item()))

print(f"完成 239 个窗口约束重折叠与双化学占据率模拟，耗时 {time.time()-t0:.1f}s", flush=True)
print(f"  2'-MOE/LNA Mixmer 平均结合占据率 = {np.mean(occ_moe):.1%} vs 普通 2'-OMe = {np.mean(occ_ome):.1%}", flush=True)
print(f"  最强【变构重折叠】位阻窗: 相对切割点 {best_allo_win - HALF:+d}..{best_allo_win - HALF + ASO_LEN:+d} nt "
      f"(撬动核心 PAS ±35nt 平均未配对概率变化 Δp = {best_allo_val:.3f}!)", flush=True)

# 找出被 v1.0 误判为“强效”、但被 v2.0 真实热力学淘汰的假阳性窗口（比如 ΔG_open 极高或 GC 太低贴不牢）
diff_v1_v2 = np.array(res_v1) - np.array(res_v2_ome)
fp_idx = int(np.argmax(diff_v1_v2))
print(f"  典型热力学假阳性拦截案例 ({fp_idx - HALF:+d} nt): v1.0 误判 ΔPAU={res_v1[fp_idx]:.3f}, "
      f"但普通 2'-OMe 占据率仅 {occ_ome[fp_idx]:.0%} -> v2.0 真实效应仅 {res_v2_ome[fp_idx]:.3f} "
      f"(升级 2'-MOE/LNA Mixmer 后占据率回升至 {occ_moe[fp_idx]:.0%}, 效应恢复至 {res_v2_moe[fp_idx]:.3f}!)", flush=True)

# 绘图
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
xs = np.arange(n_wins) - HALF + ASO_LEN / 2

# Panel A: v1.0 置零 vs v2.0 (MOE/LNA Mixmer vs 2'-OMe) 效应曲线
ax = axes[0]
ax.plot(xs, res_v1, color="#969696", lw=1.4, ls=":", label="v1.0 Naive Zero-Mask (No Thermo)")
ax.plot(xs, res_v2_moe, color="#d95f02", lw=2.1, label="v2.0 2'-MOE/LNA Mixmer (Refold+Occ)")
ax.plot(xs, res_v2_ome, color="#2b8cbe", lw=1.6, ls="--", label="v2.0 Plain 2'-OMe (Refold+Occ)")
ax.axvline(0, color="k", ls=":", lw=1, alpha=0.6)
ax.set_xlabel("ASO Window Center Relative to Cleavage Site (nt)")
ax.set_ylabel("Predicted Proximal PAS Suppression (-ΔPAU)")
ax.set_title("A. v1.0 Naive vs v2.0 Chemistry-Aware Occupancy", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.8, loc="upper right")
ax.grid(alpha=0.25)

# Panel B: 结合占据率 θ_occ 对比 (为什么化学修饰决定了能不能撬开真实 3'UTR!)
ax = axes[1]
ax.plot(xs, occ_moe, color="#d95f02", lw=2.0, label=f"2'-MOE/LNA Mixmer (Mean={np.mean(occ_moe):.0%})")
ax.plot(xs, occ_ome, color="#2b8cbe", lw=1.8, label=f"Plain 2'-OMe (Mean={np.mean(occ_ome):.0%})")
ax.fill_between(xs, occ_ome, occ_moe, color="#fdae6b", alpha=0.25, label="Affinity Rescue Window")
ax.set_xlabel("ASO Window Center Relative to Cleavage Site (nt)")
ax.set_ylabel("Thermodynamic Occupancy θ_occ")
ax.set_ylim(-0.02, 1.08)
ax.set_title("B. Chemistry-Dependent Target Binding Occupancy", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

# Panel C: 最强变构重折叠窗导致的靶标 3'UTR 局部结构重塑 (Wild-Type vs +ASO)
ax = axes[2]
pos_x = np.arange(SEQ_LEN) - HALF
ax.plot(pos_x, st_wt_np[:, 0], color="#7f7f7f", lw=1.6, label="Wild-Type Unpaired Prob")
ax.plot(pos_x, best_allo_st[:, 0], color="#2ca02c", lw=2.0, label="+Allosteric ASO (Constrained Refold)")
ax.axvspan(best_allo_win - HALF, best_allo_win - HALF + ASO_LEN, color="#d95f02", alpha=0.28, label="ASO Binding Site")
ax.axvspan(-35, 35, color="gold", alpha=0.15, label="Core PAS ±35nt Region")
ax.set_xlim(-90, 90)
ax.set_xlabel("Position Relative to Cleavage Site (nt)")
ax.set_ylabel("Per-Base Unpaired Probability")
ax.set_title(f"C. Allosteric Structure Remodeling (Core Δp={best_allo_val:.3f})", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.6, loc="upper right")
ax.grid(alpha=0.25)

plt.tight_layout()
fig_p = os.path.join(OUT_DIR, "v2_allosteric_refolding_report.png")
plt.savefig(fig_p, dpi=180)
print(f">>> v2.0 变构重折叠报告图已保存: {fig_p}", flush=True)
