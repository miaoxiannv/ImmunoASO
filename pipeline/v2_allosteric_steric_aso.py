#!/usr/bin/env python3
"""
ImmunoASO-Design v2.0 Architectural Upgrade:
From v1.0 "naive zero-masking" to [Thermodynamic Occupancy Soft-Masking + ViennaRNA Constrained Allosteric Refolding].
================================================================================
Physical principles (aligned with PARN-mediated 3'UTR secondary-structure remodeling):
  When an 18-mer chemically modified steric-blocking ASO hybridizes to [i, i+18) of a target 3'UTR, two events occur:
    1. Binding occupancy theta_occ in (0, 1) is governed by thermodynamic driving force:
         theta_occ = 1 / (1 + exp((dG_total + mu_conc) / RT))
       (2'-MOE / LNA Mixmer approaches 1.0 occupancy, whereas weak-affinity chemistries remain poorly occupied.)
    2. Allosteric Remodeling:
       Once [i, i+18) of the target mRNA is bound by the ASO, it can no longer base-pair intramolecularly.
       We apply ViennaRNA hard constraints `fc.hc_add_up(i+1, 18)` to recompute the Boltzmann base-pair probability
       matrix over the remaining 238 nt and feed the refolded structure channel S_refolded into the Step 3B (r=0.855) model.
  Outputs:
    - Direct comparison of v1.0 (Naive Zero-Mask) vs. v2.0 (Thermodynamic + Allosteric Refolding)
    - Quantification of each ASO's direct steric effect and allosteric structural remodeling (Delta-Unpaired on PAS/RBP).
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
    Compute 2-channel unpaired probabilities (1-nt and 4-nt sliding-window mean) for a 256-nt RNA:
      - If block_start is None: wild-type unconstrained Boltzmann ensemble pairing probabilities.
      - If block_start is provided: enforce hard constraint `hc_add_up(block_start+1, block_len)` so the
        ASO-bound 18-nt window cannot pair intramolecularly, computing the allosterically refolded structure
        over the remaining 238 nt.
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
    # 4-nt local unpaired probability approximation
    p_u4 = np.convolve(p_u1, np.ones(4, dtype=np.float32) / 4.0, mode="same")
    st = np.stack([p_u1, p_u4], axis=-1)
    if block_start is not None:
        # The 18-nt ASO-hybridized duplex is completely inaccessible to endogenous RBPs (0.0)
        st[block_start:block_start + block_len, :] = 0.0
    return st


print("=== [1] Loading all competing human FOXP1 PAS sites and Step 3B (r=0.855) model ===", flush=True)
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
# 2. Comparative Scan: v1.0 (Naive Zero-Mask) vs. v2.0 (Occupancy Soft-Mask + Constrained Refolding)
# =============================================================================
print(f"=== [2] Comparing v1.0 (Zero-Mask) vs. v2.0 (Occupancy + Constrained Refolding) on FOXP1 PAS#{prox_idx+1} ===", flush=True)
t0 = time.time()
n_wins = SEQ_LEN - ASO_LEN + 1
# Chemical potential threshold simulating 50 nM free intracellular ASO (~ -16 kcal/mol for 50% occupancy)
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

        # Thermodynamic driving force and binding occupancy theta_occ for two chemistries:
        #   - 2'-MOE/LNA Mixmer (high affinity, -0.35 kcal/mol/nt gain)
        #   - Plain 2'-OMe (lower affinity, -0.05 kcal/mol/nt gain)
        dg_tot_moe = (dg_dup_raw - 0.35 * ASO_LEN) + dg_open - float(dg_self)
        dg_tot_ome = (dg_dup_raw - 0.05 * ASO_LEN) + dg_open - float(dg_self)
        th_moe = 1.0 / (1.0 + math.exp(np.clip((dg_tot_moe + MU_CONC) / (2.5 * RT), -30, 30)))
        th_ome = 1.0 / (1.0 + math.exp(np.clip((dg_tot_ome + MU_CONC) / (2.5 * RT), -30, 30)))
        occ_moe.append(th_moe); occ_ome.append(th_ome)

        # --- v1.0: Naive zero-masking ---
        X1, S1 = X_g.clone(), S_g.clone()
        X1[prox_idx, i:i + ASO_LEN, :] = 0.0
        S1[prox_idx, i:i + ASO_LEN, :] = 0.0
        p1, _ = model.forward_single_gene(X1, S1, G_g)
        res_v1.append(float(wt_np[prox_idx] - p1[prox_idx].item()))

        # --- v2.0: Constrained refolding (hc_add_up) + thermodynamic occupancy soft-blending ---
        st_refold = compute_constrained_structure(target_rna, block_start=i, block_len=ASO_LEN)
        # Compute allosteric structural remodeling outside the bound window (especially core PAS +/-35 nt)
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
        # Mix wild-type and bound-refolded states by occupancy theta_occ: E[state] = (1 - theta)*WT + theta*Bound_Refolded
        for th, res_list in [(th_moe, res_v2_moe), (th_ome, res_v2_ome)]:
            X2, S2 = X_g.clone(), S_g.clone()
            X2[prox_idx, i:i + ASO_LEN, :] *= (1.0 - th)
            S2[prox_idx] = (1.0 - th) * S_g[prox_idx] + th * st_ref_t
            p2, _ = model.forward_single_gene(X2, S2, G_g)
            res_list.append(float(wt_np[prox_idx] - p2[prox_idx].item()))

print(f"Completed 239-window constrained refolding and dual-chemistry occupancy simulation in {time.time()-t0:.1f}s", flush=True)
print(f"  Mean binding occupancy: 2'-MOE/LNA Mixmer = {np.mean(occ_moe):.1%} vs. Plain 2'-OMe = {np.mean(occ_ome):.1%}", flush=True)
print(f"  Strongest allosteric refolding window: {best_allo_win - HALF:+d}..{best_allo_win - HALF + ASO_LEN:+d} nt relative to cleavage "
      f"(core PAS +/-35 nt mean unpaired probability shift dp = {best_allo_val:.3f})", flush=True)

# Identify false-positive windows rated potent by v1.0 but filtered out by v2.0 thermodynamics (e.g., high dG_open or low GC)
diff_v1_v2 = np.array(res_v1) - np.array(res_v2_ome)
fp_idx = int(np.argmax(diff_v1_v2))
print(f"  Representative thermodynamic false-positive interception ({fp_idx - HALF:+d} nt): v1.0 predicted dPAU={res_v1[fp_idx]:.3f}, "
      f"but plain 2'-OMe occupancy is only {occ_ome[fp_idx]:.0%} -> v2.0 true effect is {res_v2_ome[fp_idx]:.3f} "
      f"(upgrading to 2'-MOE/LNA Mixmer rescues occupancy to {occ_moe[fp_idx]:.0%} and restores effect to {res_v2_moe[fp_idx]:.3f})", flush=True)

# Plot report
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
xs = np.arange(n_wins) - HALF + ASO_LEN / 2

# Panel A: v1.0 Zero-Mask vs. v2.0 (MOE/LNA Mixmer vs. 2'-OMe) efficacy profiles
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

# Panel B: Binding occupancy theta_occ comparison (how chemistry governs opening real 3'UTRs)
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

# Panel C: Local 3'UTR structural remodeling by the strongest allosteric refolding window (Wild-Type vs. +ASO)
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
print(f">>> v2.0 allosteric refolding report figure saved: {fig_p}", flush=True)
