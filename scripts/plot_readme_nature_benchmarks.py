#!/usr/bin/env python3
"""Generate publication-grade single-message Nature bar charts for ImmunoASO README.

All metrics are loaded directly from the locked single-source JSON artifacts in
`results/`. Each figure follows a one-figure-one-message design using `cnsplots`,
Arial 7 pt uniform typography, ASCII-only in-figure labels, Okabe-Ito color-universal
palettes, exact Nature column widths, and pure white backgrounds.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cnsplots as cns
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "docs" / "figures"

# Documented Okabe-Ito categorical palette (color-universal design, consistent across figures)
OKABE_ITO = {
    "ImmunoASO": "#0072B2",
    "ImmunoASO (Route C)": "#0072B2",
    "APARENT2 [80:110]": "#E69F00",
    "APARENT2 [77:127]": "#56B4E9",
    "APARENT2": "#E69F00",
    "Expr-mean baseline": "#E69F00",
    "Legacy head": "#56B4E9",
    "PolyaStrength": "#009E73",
    "Borzoi 524-kb": "#D55E00",
    "Empirical oracle": "#B0B0B0",
}
REF_GRAY = "#B0B0B0"
TEXT_DARK = "#1A1A1A"


def _init_nature_cns(width_px: int, height_px: int) -> None:
    """Lock Arial 7 pt, white background, exact canvas size, and 0.7 pt spines."""
    plt.close("all")
    cns.settings.font_sans_serif = ["Arial"]
    cns.settings.savefig_bbox = "standard"
    cns.settings.savefig_transparent = False
    cns.settings.axes_linewidth = 0.7
    cns.settings.pvalue_fontsize = 7
    cns.settings.title_fontsize = 7
    cns.settings.legend_fontsize = 7
    cns.figure(width=width_px, height=height_px)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.titlesize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _enforce_7pt_and_clean_axes(ax: plt.Axes) -> None:
    """Ensure every text artist on the figure uses Arial 7 pt and clean spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="both", which="major", width=0.7, length=3.0, labelsize=7)
    ax.set_title("")
    for txt in ax.texts:
        txt.set_fontsize(7)
        txt.set_fontfamily("Arial")
    leg = ax.get_legend()
    if leg is not None:
        leg.set_frame_on(False)
        leg.set_title(None)
        for t in leg.get_texts():
            t.set_fontsize(7)
            t.set_fontfamily("Arial")


def _annotate_bars(ax: plt.Axes, fmt: str, offset_frac: float = 0.015, rotate: int = 0) -> None:
    """Place direct numeric labels above bars in Arial 7 pt."""
    y_hi = ax.get_ylim()[1]
    dy = y_hi * offset_frac
    for p in ax.patches:
        h = p.get_height()
        if h <= 0:
            continue
        x = p.get_x() + p.get_width() / 2.0
        ax.text(
            x,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=7,
            fontfamily="Arial",
            color=TEXT_DARK,
            rotation=rotate,
        )


def plot_mpra_bar() -> Path:
    """Figure 1: Cis MPRA measured human variant correlation (Nature 88.9 mm)."""
    p1 = json.loads((RESULTS_DIR / "causal_v2_phase1_v2_reviewer_clean_4sota.json").read_text(encoding="utf-8"))
    t2 = p1["table2_full_21734_variants"]

    strata = [
        ("All\n(n=21,734)", "overall_all"),
        ("SNV\n(n=17,591)", "snv"),
        ("CFIm TGTA\n(n=4,141)", "tgta"),
    ]
    models = [
        ("ImmunoASO", "fcis_v2_r"),
        ("APARENT2", "ap2_official_80_110_r"),
        ("PolyaStrength", "polyastrength_r"),
    ]
    rows = []
    for s_label, s_key in strata:
        for m_label, m_key in models:
            rows.append({"Stratum": s_label, "Model": m_label, "Pearson_r": float(t2[s_key][m_key])})
    df = pd.DataFrame(rows)

    _init_nature_cns(width_px=252, height_px=185)  # 88.9 mm x 65.3 mm (Nature single column)
    palette = [OKABE_ITO[m] for m, _ in models]
    ax = cns.barplot(
        data=df,
        x="Stratum",
        y="Pearson_r",
        hue="Model",
        palette=palette,
        errorbar=None,
        width=0.72,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Pearson r", fontsize=7, fontfamily="Arial")
    ax.set_ylim(0.0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _annotate_bars(ax, "{:.3f}", offset_frac=0.016, rotate=90)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.8,
        fontsize=7,
    )
    _enforce_7pt_and_clean_axes(ax)
    ax.spines["left"].set_bounds(0.0, 1.0)
    plt.gcf().subplots_adjust(left=0.18, right=0.98, top=0.83, bottom=0.18)

    out_pdf = OUT_DIR / "顺式MPRA变异相关性对比.pdf"
    cns.savefig(str(out_pdf))
    plt.close("all")
    return out_pdf


def plot_3aqtl_bar() -> Path:
    """Figure 2: 100%-paired immune 3'aQTL direction accuracy (Nature 119.9 mm)."""
    p4b = json.loads((RESULTS_DIR / "causal_v2_phase4_unified_4sota_3aqtl.json").read_text(encoding="utf-8"))
    cohorts = [
        ("EBV-LCL\n(n=88)", "lcl_lead"),
        ("Naive B\n(n=58)", "naive_b_lead"),
        ("CD4+ T\n(n=227)", "cd4t_lead"),
    ]
    models = [
        ("ImmunoASO", "immunoaso"),
        ("APARENT2 [80:110]", "aparent2_official_80_110"),
        ("APARENT2 [77:127]", "aparent2_wide_77_127"),
        ("PolyaStrength", "polyastrength_cal_T20"),
        ("Borzoi 524-kb", "borzoi_524kb_immune_rna"),
    ]
    rows = []
    for c_label, c_key in cohorts:
        mf = p4b["cohorts"][c_key]["metrics_full"]
        for m_label, m_key in models:
            rows.append({"Cohort": c_label, "Model": m_label, "Accuracy": float(mf[m_key]["acc"]) * 100.0})
    df = pd.DataFrame(rows)

    _init_nature_cns(width_px=340, height_px=195)  # 119.9 mm x 68.8 mm (Nature 1.5 column)
    palette = [OKABE_ITO[m] for m, _ in models]
    ax = cns.barplot(
        data=df,
        x="Cohort",
        y="Accuracy",
        hue="Model",
        palette=palette,
        errorbar=None,
        width=0.78,
    )
    ax.axhline(50.0, color=REF_GRAY, linestyle="--", linewidth=0.5, zorder=0)
    ax.set_xlabel("")
    ax.set_ylabel("Direction accuracy (%)", fontsize=7, fontfamily="Arial")
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    _annotate_bars(ax, "{:.1f}", offset_frac=0.015, rotate=90)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.9,
        fontsize=7,
    )
    _enforce_7pt_and_clean_axes(ax)
    plt.gcf().subplots_adjust(left=0.13, right=0.98, top=0.79, bottom=0.17)

    out_pdf = OUT_DIR / "免疫细胞3端aQTL方向准确率对比.pdf"
    cns.savefig(str(out_pdf))
    plt.close("all")
    return out_pdf


def plot_blind_aso_bar() -> Path:
    """Figure 3: Blind wet-lab APA-ASO Route A sync MC=64 mechanism-matched AUROC (Nature 119.9 mm)."""
    p4a = json.loads((RESULTS_DIR / "causal_v2_phase4_pillar4_wetlab_blind.json").read_text(encoding="utf-8"))
    mm = p4a["mechanism_matched_summary"]
    st = p4a["summary_tables_pure_neural"]

    models = [
        ("ImmunoASO", "ImmunoASO M3 (pure_neural_rbp_evict)"),
        ("APARENT2 [80:110]", "APARENT2 [80:110] (+thermo)"),
        ("APARENT2 [77:127]", "APARENT2 [77:127] (+thermo)"),
        ("PolyaStrength", "PolyaStrength (+thermo)"),
    ]
    slices = [
        (
            "Targeted-19\n(n=19)",
            lambda jk: float(mm["targeted_n19_paired_decomposition"][jk]["by_mechanism_matched_score"]["all_active_vs_weak"]["auroc"]),
        ),
        (
            "True-Tgt-17\n(n=17)",
            lambda jk: float(mm["true_targeted_n17_paired_decomposition"][jk]["by_mechanism_matched_score"]["all_active_vs_weak"]["auroc"]),
        ),
        (
            "GrpA PAU\n(n=15)",
            lambda jk: float(mm["multipas_groupA_n15"][jk]["auroc_target_pau_drop"]),
        ),
        (
            "Mouse-5\n(n=5)",
            lambda jk: float(st["mouse_c2c12_conserved_n5_segregated"][jk]["auroc_strength_drop"]),
        ),
    ]
    rows = []
    for s_label, getter in slices:
        for m_label, j_key in models:
            rows.append({"Slice": s_label, "Model": m_label, "AUROC": getter(j_key)})
    df = pd.DataFrame(rows)

    _init_nature_cns(width_px=340, height_px=195)  # 119.9 mm x 68.8 mm (Nature 1.5 column)
    palette = [OKABE_ITO[m] for m, _ in models]
    ax = cns.barplot(
        data=df,
        x="Slice",
        y="AUROC",
        hue="Model",
        palette=palette,
        errorbar=None,
        width=0.76,
    )
    ax.axhline(0.5, color=REF_GRAY, linestyle="--", linewidth=0.5, zorder=0)
    ax.set_xlabel("")
    ax.set_ylabel("AUROC", fontsize=7, fontfamily="Arial")
    ax.set_ylim(0.0, 1.25)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _annotate_bars(ax, "{:.3f}", offset_frac=0.016, rotate=90)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=1.0,
        fontsize=7,
    )
    _enforce_7pt_and_clean_axes(ax)
    ax.spines["left"].set_bounds(0.0, 1.0)
    plt.gcf().subplots_adjust(left=0.13, right=0.98, top=0.80, bottom=0.17)

    out_pdf = OUT_DIR / "盲测湿实验ASO性能对比.pdf"
    cns.savefig(str(out_pdf))
    plt.close("all")
    return out_pdf


def plot_gtex_heldout_bar() -> Path:
    """Figure 5: Route C one-shot held-out GTEx cross-tissue Spearman rho (Nature 119.9 mm)."""
    rc = json.loads((RESULTS_DIR / "route_c_gtex_lowrank_eval.json").read_text(encoding="utf-8"))
    ho = rc["heldout_chr20_22_6tissues_oneshot"]

    tiers = [
        (f"All loci\n(n={ho['ALL']['n_loci']})", "ALL"),
        (f"Both matched\n(n={ho['both_matched']['n_loci']})", "both_matched"),
        (f"Exact match\n(n={ho['exact_match']['n_loci']})", "exact_match"),
    ]
    models = [
        ("ImmunoASO (Route C)", "route_c_hybrid"),
        ("Expr-mean baseline", "expr_ridge_mean_only"),
        ("Legacy head", "legacy_get_gtex_activity"),
        ("Empirical oracle", "oracle_tissue_mean_empirical_non_zeroshot"),
    ]
    rows = []
    for t_label, t_key in tiers:
        m_dict = ho[t_key]["models"]
        for m_label, m_key in models:
            rows.append(
                {
                    "Tier": t_label,
                    "Model": m_label,
                    "Spearman_rho": float(m_dict[m_key]["demeaned_6heldout_rho"]),
                }
            )
    df = pd.DataFrame(rows)

    _init_nature_cns(width_px=340, height_px=195)  # 119.9 mm x 68.8 mm (Nature 1.5 column)
    palette = [OKABE_ITO[m] for m, _ in models]
    ax = cns.barplot(
        data=df,
        x="Tier",
        y="Spearman_rho",
        hue="Model",
        palette=palette,
        errorbar=None,
        width=0.76,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Gene-demeaned Spearman rho", fontsize=7, fontfamily="Arial")
    ax.set_ylim(0.0, 0.72)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    _annotate_bars(ax, "{:.3f}", offset_frac=0.018, rotate=90)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.20),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=1.0,
        fontsize=7,
    )
    _enforce_7pt_and_clean_axes(ax)
    ax.spines["left"].set_bounds(0.0, 0.6)
    plt.gcf().subplots_adjust(left=0.14, right=0.98, top=0.80, bottom=0.17)

    out_pdf = OUT_DIR / "跨组织GTEx未见组织预测对比.pdf"
    cns.savefig(str(out_pdf))
    plt.close("all")
    return out_pdf


def plot_causal_kd_bar() -> Path:
    """Figure 4: Blind chr20-22 do(RBP = 0) knockdown direction accuracy (Nature 88.9 mm)."""
    u = json.loads((RESULTS_DIR / "immunoaso_unified_gate_results.json").read_text(encoding="utf-8"))
    kd = u["gate3_pillar3_causal_kd_chr20_22"]

    def _pct(block: dict) -> float:
        return 100.0 * float(block["hits"]) / float(block["n"])

    cohorts = [
        ("TREND\n(n=129)", _pct(kd["trend"]["1d_seen_eclip"]["direction_all_aff"]), "Seen RBP"),
        ("Core CPA 14\n(n=280)", _pct(kd["trend"]["1d_core_cpa_all14"]["direction_all_aff"]), "Seen RBP"),
        ("TREND\n(n=37)", _pct(kd["trend"]["2d_unseen_eclip_zeroshot"]["direction_all_aff"]), "Unseen RBP"),
        ("LABRAT\n(n=425)", _pct(kd["labrat"]["2d_unseen_eclip_zeroshot"]["direction_all_aff"]), "Unseen RBP"),
    ]
    df = pd.DataFrame(cohorts, columns=["Cohort", "Accuracy", "Split"])

    _init_nature_cns(width_px=252, height_px=185)  # 88.9 mm x 65.3 mm (Nature single column)
    ax = cns.barplot(
        data=df,
        x="Cohort",
        y="Accuracy",
        hue="Split",
        palette={"Seen RBP": OKABE_ITO["ImmunoASO"], "Unseen RBP": OKABE_ITO["APARENT2 [77:127]"]},
        dodge=False,
        errorbar=None,
        width=0.58,
    )
    ax.axhline(50.0, color=REF_GRAY, linestyle="--", linewidth=0.5, zorder=0)
    ax.set_xlabel("")
    ax.set_ylabel("Direction accuracy (%)", fontsize=7, fontfamily="Arial")
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    _annotate_bars(ax, "{:.1f}%", offset_frac=0.02, rotate=0)
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        fontsize=7,
    )
    _enforce_7pt_and_clean_axes(ax)
    plt.gcf().subplots_adjust(left=0.20, right=0.98, top=0.92, bottom=0.19)

    out_pdf = OUT_DIR / "因果RBP敲降方向准确率对比.pdf"
    cns.savefig(str(out_pdf))
    plt.close("all")
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Nature-style README benchmark bar charts.")
    parser.add_argument(
        "--qa-script",
        type=str,
        default=os.environ.get("FIGURE_QA_SCRIPT"),
        help="Optional path to figure_qa.py for automated PDF verification, text audit, and 300-dpi preview rendering.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        (plot_mpra_bar(), 88.9),
        (plot_gtex_heldout_bar(), 119.9),
        (plot_3aqtl_bar(), 119.9),
        (plot_blind_aso_bar(), 119.9),
        (plot_causal_kd_bar(), 88.9),
    ]
    qa_script = Path(args.qa_script) if args.qa_script else None
    if qa_script is not None and qa_script.exists():
        for pdf_path, width_mm in jobs:
            print(f"\n=== QA: {pdf_path.name} ({width_mm} mm) ===")
            subprocess.run([sys.executable, str(qa_script), "verify", str(pdf_path), "--width-mm", str(width_mm)], check=True)
            subprocess.run([sys.executable, str(qa_script), "audit-text", str(pdf_path)], check=True)
            subprocess.run([sys.executable, str(qa_script), "preview", str(pdf_path)], check=True)
    else:
        for pdf_path, _ in jobs:
            print(f"Generated: {pdf_path}")


if __name__ == "__main__":
    main()
