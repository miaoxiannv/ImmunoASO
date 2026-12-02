#!/usr/bin/env python3
"""
Generate an ICLR / NeurIPS publication-grade System Architecture Diagram for ImmunoASO-v8.0
(Dual-Resolution Multi-Omics APA Oracle + GTEx v10 FiLM + ChemGT + Autoimmune ASO Suite).
Outputs both vector PDF and 300-dpi PNG, ready for LaTeX two-column Figure 1.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = Path(r"e:\Projects\04_项目管理\计算相关内容\immuno_apa_design")
OUT_DIR = ROOT / "runs" / "v2_production"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Typography & clean STIX math rendering (zero missing glyph warnings)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
plt.rcParams["mathtext.fontset"] = "stixsans"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# ICLR / NeurIPS restrained pastel + crisp border palette
PAL = {
    "bg": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "arrow": "#334155",
    "stage1_bg": "#F8FAFC", "stage1_bd": "#94A3B8", "stage1_hd": "#334155",
    "stage2_bg": "#F4F8FF", "stage2_bd": "#3B82F6", "stage2_hd": "#1D4ED8",
    "stage3_bg": "#F3FCF8", "stage3_bd": "#10B981", "stage3_hd": "#047857",
    "blue_bg":   "#EFF6FF", "blue_bd":   "#2563EB",
    "indigo_bg": "#EEF2FF", "indigo_bd": "#4F46E5",
    "violet_bg": "#F5F3FF", "violet_bd": "#7C3AED",
    "teal_bg":   "#F0FDFA", "teal_bd":   "#0D9488",
    "amber_bg":  "#FFFBEB", "amber_bd":  "#D97706",
    "rose_bg":   "#FFF1F2", "rose_bd":   "#E11D48",
    "green_bg":  "#ECFDF5", "green_bd":  "#059669",
}


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec="#334155",
             lw=1.35, radius=0.14, title_size=8.6, sub_size=7.1, title_color="#0F172A",
             sub_color="#475569", shadow=True, zorder=3, badge=None, badge_color="#2563EB",
             title_y=0.69, sub_y=0.31):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.04, y - 0.045), w, h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor="#0F172A", edgecolor="none", alpha=0.06, zorder=zorder - 1
        )
        ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)

    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, linespacing=1.28, zorder=zorder + 1)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)

    if badge:
        bw = max(0.76, len(badge) * 0.082 + 0.24)
        bh = 0.25
        bx = x + w - bw - 0.08
        by = y + h - bh * 0.55
        bpatch = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor=badge_color, edgecolor="white", linewidth=0.8, zorder=zorder + 2
        )
        ax.add_patch(bpatch)
        ax.text(bx + bw / 2, by + bh / 2, badge, ha="center", va="center",
                fontsize=6.3, fontweight="bold", color="white", zorder=zorder + 3)


def draw_stage(ax, x, y, w, h, label, fc, ec, hc, pill_w=None):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=1.4, linestyle="--", zorder=1
    )
    ax.add_patch(patch)
    pw = pill_w if pill_w is not None else min(w - 0.36, len(label) * 0.10 + 0.36)
    ph = 0.36
    hdr = FancyBboxPatch(
        (x + 0.18, y + h - ph / 2), pw, ph,
        boxstyle="round,pad=0.01,rounding_size=0.12",
        facecolor=hc, edgecolor="white", linewidth=1.0, zorder=5
    )
    ax.add_patch(hdr)
    ax.text(x + 0.18 + pw / 2, y + h, label, ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="white", zorder=6)


def arrow(ax, p1, p2, color="#334155", lw=1.35, rad=0.0, ls="-", label="", lpos=(0, 0), lsize=6.8, zorder=4):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + lpos[0]
        my = 0.5 * (p1[1] + p2[1]) + lpos[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                color=color, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=zorder + 2)


def elbow_arrow(ax, pts, color="#334155", lw=1.35, ls="-", label="", lxy=None, lsize=6.8, zorder=4):
    """Draw clean orthogonal/polyline path ending with an arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls,
                solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arr = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)
    if label and lxy is not None:
        ax.text(lxy[0], lxy[1], label, ha="center", va="center", fontsize=lsize,
                color=color, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=zorder + 2)


def op_circle(ax, cx, cy, sym, fc="#FFFFFF", ec="#4F46E5", r=0.20, size=12.0):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.45, zorder=6)
    ax.add_patch(c)
    ax.text(cx, cy - 0.005, sym, ha="center", va="center", fontsize=size, color=ec, zorder=7)


def main():
    fig, ax = plt.subplots(figsize=(16.8, 8.3), dpi=300)
    fig.patch.set_facecolor(PAL["bg"])
    ax.set_facecolor(PAL["bg"])
    ax.set_xlim(0, 16.8)
    ax.set_ylim(0, 8.3)
    ax.axis("off")

    # =========================================================================
    # Title Banner (clean spacing)
    # =========================================================================
    ax.text(0.28, 7.96, "ImmunoASO-v8.0", fontsize=15.5, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(2.85, 7.96, "|", fontsize=14.0, color="#CBD5E1", va="center")
    ax.text(3.12, 7.96, "Dual-Resolution Multi-Omics APA Oracle & End-to-End Autoimmune Steric-Blocking ASO Design Framework",
            fontsize=10.8, fontweight="semibold", color=PAL["muted"], va="center")
    ax.plot([0.28, 16.52], [7.68, 7.68], color="#CBD5E1", lw=1.0)

    # =========================================================================
    # Three Stage Containers (zero pill overlap)
    # =========================================================================
    draw_stage(ax, 0.25, 0.92, 3.35, 6.48, "I. Genomic & Multi-Omics Inputs",
               PAL["stage1_bg"], PAL["stage1_bd"], PAL["stage1_hd"], pill_w=2.92)
    draw_stage(ax, 3.85, 0.92, 7.95, 6.48, "II. ImmunoASO-v8.0 Dual-Resolution Multi-Omics Oracle",
               PAL["stage2_bg"], PAL["stage2_bd"], PAL["stage2_hd"], pill_w=5.15)
    draw_stage(ax, 12.05, 0.92, 4.50, 6.48, "III. Autoimmune Steric-ASO Design & ChemGT",
               PAL["stage3_bg"], PAL["stage3_bd"], PAL["stage3_hd"], pill_w=4.10)

    # =========================================================================
    # STAGE I: Inputs
    # =========================================================================
    draw_box(
        ax, 0.48, 4.78, 2.88, 2.18,
        "10-Ch 16-kb Locus Tensor",
        "4-ch DNA (A/C/G/T, 16,384 bp)\n"
        "3-ch GENCODE v46 (Exon/CDS/UTR)\n"
        "1-ch PhastCons 100-way\n"
        "2-ch RNA Biophysics (Hairpin + Turner $\\Delta G$)",
        fc=PAL["blue_bg"], ec=PAL["blue_bd"], title_size=8.7, sub_size=7.0,
        badge="[B, 10, 16384]", badge_color=PAL["blue_bd"], title_y=0.74, sub_y=0.33
    )

    draw_box(
        ax, 0.48, 2.85, 2.88, 1.58,
        "Per-PAS Multi-Omics Priors",
        "GENCODE v46 TES & 3'SS Splice-Coupling\n"
        "3'UTR Extension ARE (AUUUA) Decay\n"
        "Core PAS Cis-Motifs (AAUAAA/UGUA/DSE)",
        fc=PAL["teal_bg"], ec=PAL["teal_bd"], title_size=8.6, sub_size=7.0,
        badge="[B, K, 26]", badge_color=PAL["teal_bd"], title_y=0.72, sub_y=0.32
    )

    draw_box(
        ax, 0.48, 1.15, 2.88, 1.35,
        "GTEx v10 68-Tissue Atlas",
        "58,988 Genes $\\times$ 68 Tissues ($\\log(1+\\mathrm{TPM})$)\n"
        "$\\tau$ Index + Brain vs. Immune Tissue Ratio\n"
        "(Whole Blood / Spleen / EBV-Lymphocytes)",
        fc=PAL["amber_bg"], ec=PAL["amber_bd"], title_size=8.6, sub_size=6.9,
        badge="[B, 71]", badge_color=PAL["amber_bd"], title_y=0.72, sub_y=0.31
    )

    # =========================================================================
    # STAGE II: ImmunoASO-v8.0 Architecture (clean non-overlapping corridors!)
    # =========================================================================
    # Column 1: Global Backbone, Local 1-bp Encoder, GTEx FiLM MLP
    draw_box(
        ax, 4.10, 5.58, 2.52, 1.38,
        "16-kb Global Backbone",
        "Multi-Scale U-Net Stem (8$\\times$)\n"
        "8-Layer Transformer ($d=512$, 8h)\n"
        "44M Params · Dual-Species Pretrain",
        fc=PAL["blue_bg"], ec=PAL["blue_bd"], title_size=8.6, sub_size=7.0,
        badge="8-bp res", badge_color=PAL["blue_bd"]
    )

    draw_box(
        ax, 4.10, 3.85, 2.52, 1.30,
        "1-bp Local Cis-Encoder",
        "256-bp PAS Crop $[B\\cdot K, 10, 256]$\n"
        "Dilated Conv1D ($d=1,2,4,8$) + GroupNorm\n"
        "4-Zone Asymmetric Pooling $\\rightarrow 256$d",
        fc=PAL["violet_bg"], ec=PAL["violet_bd"], title_size=8.5, sub_size=6.9,
        badge="1-bp res", badge_color=PAL["violet_bd"]
    )

    draw_box(
        ax, 4.10, 1.18, 2.52, 1.24,
        "GTEx v10 FiLM MLP",
        "Linear(71$\\rightarrow$192) $\\rightarrow$ LN $\\rightarrow$ GELU\n"
        "$\\rightarrow$ Linear(192$\\rightarrow$768) $\\rightarrow (\\gamma, \\beta)$\n"
        "Tissue-Specific APA Modulation",
        fc=PAL["amber_bg"], ec=PAL["amber_bd"], title_size=8.5, sub_size=6.9,
        badge="FiLM", badge_color=PAL["amber_bd"]
    )

    # Column 2: APA Profile Head, 126-RBP Head, Site Fusion, FiLM Circle
    draw_box(
        ax, 7.00, 6.24, 2.08, 0.78,
        "APA Profile Head",
        "Softmax Logits [2,048 bins]\nWindowed $\\log P_{\\mathrm{global}}(k)$",
        fc=PAL["indigo_bg"], ec=PAL["indigo_bd"], title_size=8.1, sub_size=6.8
    )
    draw_box(
        ax, 7.00, 5.20, 2.08, 0.80,
        "126-RBP eCLIP Head",
        "ENCODE Spatial Binding\n$[126 \\times 2048]$ · AUROC 0.867",
        fc=PAL["indigo_bg"], ec=PAL["indigo_bd"], title_size=8.1, sub_size=6.8
    )

    draw_box(
        ax, 7.00, 3.68, 2.08, 1.18,
        "Site Multimodal Fusion",
        "Concat [Local 256d, Global 192d]\n"
        "LayerNorm + GELU Projection\n"
        "Site Tokens $h \\in \\mathbb{R}^{K \\times 384}$",
        fc=PAL["teal_bg"], ec=PAL["teal_bd"], title_size=8.2, sub_size=6.8,
        badge="[B, K, 384]", badge_color=PAL["teal_bd"]
    )

    op_circle(ax, 8.04, 2.86, r"$\otimes$", fc="#FFFBEB", ec=PAL["amber_bd"], r=0.20, size=13.5)
    ax.text(8.04, 2.40, r"$h' = h \odot (1 + 0.25\tanh\gamma) + 0.25\beta$",
            ha="center", va="center", fontsize=6.9, color="#92400E",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFBEB", ec="#F59E0B", lw=0.75), zorder=6)

    # Column 3 (clean top-to-bottom flow!): Competitive PAS Transformer -> Residual (+) -> Predicted PAU
    draw_box(
        ax, 9.52, 3.55, 1.82, 1.65,
        "Competitive PAS\nSite Transformer",
        "3-Layer Self-Attention\n"
        "($d=384$, 8h, Pre-LN)\n"
        "Inter-PAS Kinetic\n"
        "Competition Logits $s_k$",
        fc=PAL["violet_bg"], ec=PAL["violet_bd"], title_size=8.2, sub_size=6.8,
        badge="3x SA", badge_color=PAL["violet_bd"], title_y=0.74, sub_y=0.31
    )

    op_circle(ax, 10.43, 2.88, r"$\oplus$", fc="#EEF2FF", ec=PAL["indigo_bd"], r=0.20, size=13.5)
    ax.text(9.58, 2.48, r"$s_k + \alpha \log P_{\mathrm{global}}$",
            ha="center", va="center", fontsize=6.8, color=PAL["indigo_bd"],
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#C7D2FE", lw=0.7), zorder=6)

    draw_box(
        ax, 9.52, 1.15, 1.82, 1.05,
        "Predicted PAU ($\\hat{p}$)",
        "7-Shift TTA · Zero-Leakage\n"
        "Std-QC $r=0.9224$ · 2-PAS $0.9414$",
        fc=PAL["blue_bg"], ec=PAL["blue_bd"], title_size=8.1, sub_size=6.6,
        title_y=0.69, sub_y=0.28
    )

    # =========================================================================
    # STAGE III: End-to-End Autoimmune Steric-Blocking ASO Suite
    # =========================================================================
    draw_box(
        ax, 12.30, 5.42, 4.02, 1.54,
        "Dual-Res In Silico Steric-Blocking Tiling",
        "20-nt ASO Scan $[-180, +120]$ nt (step 6 nt, 51 tiles/gene)\n"
        "Occludes 16-kb Global + 1-bp Crop + PAS Cis-Motifs\n"
        "Native GTEx & Immune-Activated FiLM Counterfactuals",
        fc=PAL["green_bg"], ec=PAL["green_bd"], title_size=8.5, sub_size=6.9,
        badge="dPAU + dRBP", badge_color=PAL["green_bd"]
    )

    draw_box(
        ax, 12.30, 3.68, 1.92, 1.36,
        "ImmunoASO-ChemGT",
        "Edge-Aug Graph Trans.\n"
        "97k Patent ASOs (HELM)\n"
        "2'-MOE / 5mC / PS-PO",
        fc=PAL["indigo_bg"], ec=PAL["indigo_bd"], title_size=8.1, sub_size=6.8,
        badge="ASO Atlas", badge_color=PAL["indigo_bd"]
    )

    draw_box(
        ax, 14.40, 3.68, 1.92, 1.36,
        "Autoimmune Safety Gate",
        "TLR7/8 (GU/UGU) Stealth\n"
        "CpG/TLR9 · G4 · $T_m$\n"
        "RNA Stem Accessibility",
        fc=PAL["rose_bg"], ec=PAL["rose_bd"], title_size=8.1, sub_size=6.8,
        badge="Stealth >=0.8", badge_color=PAL["rose_bd"]
    )

    draw_box(
        ax, 12.30, 1.15, 4.02, 2.08,
        "Synthesis-Ready Autoimmune ASO Library",
        "90 HELM Leads across 18 Named SLE / RA / IFN Targets\n"
        "Zero-Leakage (chr20-22): IFNAR1, IFNAR2, CD40, ITCH, MAPK1\n"
        "SLE/RA Hubs: IKZF1, DHX9, TRAF6, GATA3, STAT1, LYN\n"
        "Dual Formulas: 2'-MOE/5mC/PS  &  PS-PO Mixmer",
        fc="#ECFDF5", ec="#047857", lw=1.6, title_size=8.6, sub_size=6.95,
        badge="Clinical Leads", badge_color="#047857", title_y=0.76, sub_y=0.35
    )

    # =========================================================================
    # Arrows & Orthogonal Dataflow Connections (ZERO text crossings!)
    # =========================================================================
    # Stage I -> Stage II
    arrow(ax, (3.38, 6.26), (4.08, 6.26), color=PAL["blue_bd"])
    arrow(ax, (3.38, 5.20), (4.08, 4.62), color=PAL["violet_bd"], rad=0.12)
    # site_omics routed cleanly underneath 1-bp Local Cis-Encoder!
    elbow_arrow(ax, [(3.38, 3.40), (6.78, 3.40), (6.78, 3.95), (6.98, 3.95)],
                color=PAL["teal_bd"], label="site_omics [K, 26]", lxy=(5.25, 3.40))
    arrow(ax, (3.38, 1.80), (4.08, 1.80), color=PAL["amber_bd"])

    # Stage II Internal (Global -> Heads -> Site Fusion)
    arrow(ax, (6.64, 6.52), (6.98, 6.62), color=PAL["blue_bd"])
    arrow(ax, (6.64, 5.95), (6.98, 5.65), color=PAL["blue_bd"])
    arrow(ax, (8.04, 5.18), (8.04, 4.88), color=PAL["indigo_bd"])
    arrow(ax, (6.64, 4.46), (6.98, 4.46), color=PAL["violet_bd"])

    # Site Fusion + GTEx FiLM -> Competitive PAS Transformer
    arrow(ax, (8.04, 3.66), (8.04, 3.08), color=PAL["teal_bd"])
    arrow(ax, (6.64, 1.82), (7.84, 2.80), color=PAL["amber_bd"], rad=-0.16, label=r"$(\gamma, \beta)$", lpos=(0.05, -0.18))
    elbow_arrow(ax, [(8.24, 2.86), (9.28, 2.86), (9.28, 4.30), (9.50, 4.30)], color=PAL["violet_bd"])

    # Competitive Transformer -> Residual (+) -> Softmax -> Predicted PAU
    arrow(ax, (10.43, 3.53), (10.43, 3.10), color=PAL["violet_bd"])
    # Clean residual skip from APA Profile Head around the RIGHT side of Competitive Transformer into (+)
    elbow_arrow(ax, [(9.10, 6.62), (11.56, 6.62), (11.56, 2.88), (10.65, 2.88)],
                color=PAL["indigo_bd"], lw=1.25, ls="--",
                label=r"$\alpha \log P_{\mathrm{global}}$", lxy=(10.32, 6.62))
    # Short vertical Softmax label arrow from (+) down to Predicted PAU
    arrow(ax, (10.43, 2.66), (10.43, 2.22), color=PAL["blue_bd"], label="Softmax", lpos=(0.48, 0.02))

    # Stage II -> Stage III (clean parallel horizontal connectors!)
    arrow(ax, (11.56, 6.40), (12.28, 6.40), color=PAL["stage3_hd"], lw=1.6, label="Oracle", lpos=(0.0, 0.20))
    # 126-RBP displacement routed cleanly ABOVE Competitive Transformer into Stage III
    elbow_arrow(ax, [(9.10, 5.65), (12.28, 5.65)],
                color=PAL["indigo_bd"], lw=1.2, ls="--",
                label="126-RBP Displacement", lxy=(10.50, 5.65))

    # Stage III Internal
    arrow(ax, (13.26, 5.40), (13.26, 5.06), color=PAL["indigo_bd"])
    arrow(ax, (15.36, 5.40), (15.36, 5.06), color=PAL["rose_bd"])
    arrow(ax, (13.26, 3.66), (13.75, 3.25), color=PAL["indigo_bd"])
    arrow(ax, (15.36, 3.66), (14.85, 3.25), color=PAL["rose_bd"])

    # =========================================================================
    # Bottom Verified Benchmark & Evaluation Strip
    # =========================================================================
    strip = FancyBboxPatch(
        (0.25, 0.14), 16.30, 0.56,
        boxstyle="round,pad=0.01,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=2
    )
    ax.add_patch(strip)

    badges = [
        ("Zero-Leakage Split", "Hu chr1-17 Tr / chr18-19 Va / chr20-22 Te", "#1E293B"),
        ("Unfiltered chr20-22", r"$r = 0.8803\ |\ \rho = 0.8256$", "#1D4ED8"),
        ("Standard APA QC", r"$r = 0.9224\ |\ \mathrm{Top\text{-}1} = 87.7\%$", "#7C3AED"),
        ("Clean 2-PAS Binary", r"$r = 0.9414\ |\ \mathrm{Top\text{-}1} = 96.0\%$", "#0D9488"),
        ("Autoimmune Leads", "18 Named Genes · 90 HELM ASOs", "#047857"),
    ]
    xs = [0.48, 4.30, 7.45, 10.45, 13.45]
    for (k, v, col), bx in zip(badges, xs):
        ax.text(bx, 0.50, k, fontsize=7.5, fontweight="bold", color=col, va="center", zorder=3)
        ax.text(bx, 0.28, v, fontsize=7.1, color=PAL["muted"], va="center", zorder=3)

    pdf_path = OUT_DIR / "immunoaso_v8_iclr_architecture.pdf"
    png_path = OUT_DIR / "immunoaso_v8_iclr_architecture.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor=PAL["bg"])
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close(fig)
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
