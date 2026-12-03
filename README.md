<div align="center">

# ImmunoASO

**Dual-Resolution Multi-Omics APA Oracle & Rational Steric-Blocking ASO Candidate Prioritization Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_Std--QC_r-0.9160_(vs_APARENT2_0.6188)-1B7A6E.svg)](#1-head-to-head-external-sota-comparison-zero-leakage-human-chr2022)
[![ROSMAP sc-3'aQTL](https://img.shields.io/badge/ROSMAP_sc--3'aQTL_TopQ_Acc-80.0%25_(vs_APARENT2_75.0%25)-6B4C9A.svg)](#3-zero-shot-human-single-cell-3aqtl-benchmark-rosmap-brain-cohort)
[![Pro-Inflam Candidates](https://img.shields.io/badge/Thermo--Filtered_Candidates-65_ASOs_(15_Targets)-C25638.svg)](#rational-steric-blocking-aso-candidate-prioritization--thermodynamics)

</div>

---

<p align="center">
  <img src="docs/figures/fig1_overview.png" width="94%" alt="ImmunoASO Overview">
</p>

<details>
<summary><b>View horizontal dual-resolution model architecture schematic (Vector PDF / SVG in <code>docs/figures/</code>)</b></summary>
<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="96%" alt="ImmunoASO Dual-Resolution Architecture">
</p>
</details>

---

## Overview

**ImmunoASO** is an interpretable computational framework for context-aware alternative polyadenylation (APA) prediction and *in silico* prioritization of nuclear steric-blocking antisense oligonucleotide (2'-MOE / 5mC / PS ASO) candidates targeting pro-inflammatory autoimmune 3'UTR regulatory axes. Rather than irreversibly ablating essential immune genes via cytoplasmic siRNA or RNase H1-recruiting Gapmers, steric-blocking ASOs aim to mask proximal polyadenylation signals (pPAS) or RNA-binding protein (RBP) motifs co-transcriptionally, shifting isoform usage toward distal 3'UTR regulatory elements for experimental hypothesis generation.

### Core Architecture & Mechanistic Scope

- **Dual-Resolution Multi-Omics APA Oracle (`ImmunoASO-v8.0`)**: Fuses a 16-kb global `U-Net + 8-Layer Transformer` (8-bp resolution, 44M parameters, co-trained on 126 ENCODE eCLIP RBPs, `AUROC = 0.8670`) with a 1-bp dilated convolutional cis-encoder (256-bp PAS crop, `GroupNorm`), **GTEx v10 FiLM conditioning** (`gene_median_tpm.gct.gz`: 68 tissue/sub-tissue columns + 3 summary statistics = 71 dims, 58,988 genes), GENCODE v46 TES/3'SS splice-coupling, 3'UTR AU-rich element (ARE) features, and a **3-layer Competitive PAS Site Transformer**.
- **Head-to-Head External SOTA Advantage (`Human chr20–22`, Zero-Leakage)**: Evaluated blindly on unseen `Human chr20–22` against official **APARENT2** (Linder et al., *Genome Biology* 2022) and a **PAS Motif + Ridge** baseline trained on `chr1–17`, `ImmunoASO-v8.0` outperforms APARENT2 by **`+0.220` to `+0.314` Pearson r** across all four QC tiers (`r = 0.9160` vs. `0.6188` on Standard APA QC; `Top-1 = 86.4%` vs. `59.6%`).
- **Zero-Shot Single-Cell 3'aQTL Concordance (ROSMAP Human Brain Cohort)**: Never trained on any genetic variant or QTL data, `ImmunoASO-v8.0` achieves **80.0%** Top-Quartile directional concordance (`16/20`, exact Binomial `p = 5.91e-3`, `ρ = 0.5038`) versus **75.0%** (`15/20`, `p = 2.07e-2`) for official APARENT2 on matched single-cell 3'aQTLs (`Ast / Exc / Mic / Oli`).
- **Mechanistically Decoupled Steric-Blocking Prioritization**: Ranks 20-nt 2'-MOE / 5mC steric-blocking candidates exclusively using `ImmunoASO-v8.0` pPAS suppression (`ΔProx`), native **`ViennaRNA` thermodynamics** (`ΔG_duplex`, `ΔG_open`, `ΔG_self`, `ΔG_dimer`) plus an explicit **empirical 2'-MOE affinity correction** (`ΔG_MOE`), and `TLR7/8/9` sequence motif risk filtering—deliberately decoupling Gapmer-trained models (`ChemGT` on `ASO Atlas 2.0`) to prevent RNase H1 vs. steric-blocking OOD mismatch, and excluding anti-inflammatory negative regulators (`ITCH`, `CBLB`, `FOXP1`).

---

## Zero-Leakage Benchmarks

All `ImmunoASO` models are trained strictly on `Human chr1–17` (validated on `chr18–19`) and evaluated blindly on held-out **`Human chr20–22`** (`n = 641` multi-PAS loci).

### 1. Head-to-Head External SOTA Comparison (Zero-Leakage `Human chr20–22`)

Evaluated identically across all 4 QC tiers using [`eval/benchmark_head2head_aparent2_and_3aqtl.py`](eval/benchmark_head2head_aparent2_and_3aqtl.py) with official `johli/aparent-resnet` weights (verified sanity check: canonical `AATAAA` vs. mutated `GGGGGG` `Δlog-odds = +2.344`):

| Evaluation Tier (`Human chr20–22`) | Loci n | `ImmunoASO-v8.0` r (Top-1) | `APARENT2` r (Top-1) | `PAS Motif + Ridge` r (Top-1) | Δr vs. `APARENT2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8730 (78.8%)** | 0.5593 (56.0%) | 0.7357 (66.3%) | **`+0.3137`** |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9134 (83.6%)** | 0.5677 (54.4%) | 0.7637 (68.1%) | **`+0.3457`** |
| **Tier 3: Standard APA QC** | 198 | **0.9160 (86.4%)** | 0.6188 (59.6%) | 0.7211 (69.7%) | **`+0.2972`** |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.9188 (91.1%)** | 0.6985 (78.5%) | 0.7832 (84.8%) | **`+0.2203`** |

*(With 7-Shift TTA on the full `v8.0` evaluation suite, `ImmunoASO-v8.0` reaches `r = 0.8803` unfiltered, `0.9224` Standard QC, and `0.9414` (`Top-1 = 96.0%`) on clean 2-PAS loci; see [`results/v81_metrics_summary.json`](results/v81_metrics_summary.json).)*

<p align="center">
  <img src="docs/figures/benchmark_head2head_aparent2.png" width="92%" alt="Head-to-Head APARENT2 Comparison on chr20-22">
</p>

### 2. Iterative Architecture Ablation (`Human chr20–22`, Unfiltered `n = 641`)

| Generation | Architectural & Modality Upgrade | Pearson r | Spearman ρ | Top-1 Acc | 126-RBP AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v5.0`** | 8-ch (`DNA + GENCODE + PhastCons`), 16-kb U-Net + Transformer (5-TTA) | 0.8598 | 0.7860 | 79.3% | 0.8665 |
| **`v6.0`** | 10-ch (+ RNA Hairpin Stem + Turner 2004 NN Stacking ΔG) | 0.8647 | 0.7878 | 80.8% | 0.8670 |
| **`v6.5-Large`** | Scaled `d = 640, 10L` + 3-Gen Multi-View Ensemble (7-TTA) | 0.8670 | 0.7947 | 79.7% | 0.8670 |
| **`v7.1`** | Dual-Res 1-bp Local Cis-Encoder (`GroupNorm`) + Competitive PAS Transformer | 0.8715 | 0.8095 | 80.7% | 0.8670 |
| **`v8.0` (SOTA)** | **+ GTEx v10 FiLM (71 dims) + GENCODE TES/3'SS + 3'UTR ARE Decay (7-TTA)** | **0.8803** | **0.8256** | **80.5%** | **0.8670** |

### 3. Zero-Shot Human Single-Cell 3'aQTL Benchmark (ROSMAP Brain Cohort)

Evaluated **strictly zero-shot** (no variant or QTL supervision during training) head-to-head against official **APARENT2** on matched human single-cell 3'aQTLs (`±120 bp` of PolyASite 2.0 PAS) from the ROSMAP human brain single-nucleus APA atlas (`Table 11`, covering `Ast`, `Exc`, `Mic`, `Oli`):

| Model (Zero-Shot `REF → ALT`) | All Matched (`n = 77`) Spearman ρ (p) | All Matched Sign Acc | Top-Quartile (`n = 20`) Sign Acc (Binomial p) | Top-Quartile Spearman ρ |
| :--- | :---: | :---: | :---: | :---: |
| **`ImmunoASO-v8.0` (Ours)** | **`0.2873`** (`1.13e-02`) | 55.8% (43/77) | **`80.0%`** (`16/20`, `p = 5.91e-03`) | `0.5038` |
| **`APARENT2` (Official)** | `0.2808` (`1.34e-02`) | **57.1%** (44/77) | `75.0%` (`15/20`, `p = 2.07e-02`) | **`0.5624`** |

*(Note: While both models perform comparably on isolated local cis-variants, `ImmunoASO-v8.0` yields `+0.22` to `+0.31` higher Pearson `r` on full endogenous multi-PAS human loci where 16-kb context, 126-RBP binding, and competitive PAS interaction dominate.)*

---

## Rational Steric-Blocking ASO Candidate Prioritization & Thermodynamics

We performed 6-nt resolution *in silico* 20-nt steric-masking scans across proximal PAS windows of **15 verified pro-inflammatory autoimmune targets**—including **6 strictly held-out `chr20–22` zero-leakage genes** (`CD40`, `IFNAR1`, `IFNAR2`, `MAPK1`, `MAVS`, `RUNX1`)—while explicitly excluding anti-inflammatory / immune-checkpoint negative regulators (`ITCH`, `CBLB`, `FOXP1`) whose downregulation would exacerbate autoimmunity.

Candidates are scored purely by `ImmunoASO-v8.0` pPAS suppression (`ΔProx`), `TLR7/8/9` sequence motif avoidance, and net binding free energy ([`pipeline/optimize_aso_thermodynamics_v8.py`](pipeline/optimize_aso_thermodynamics_v8.py)):

$$
\Delta G_{\mathrm{net}} = \underbrace{\Delta G_{\mathrm{duplex}} + \Delta G_{\mathrm{open}} + \max\!\left(0,\; -\Delta G_{\mathrm{self}}\right)}_{\text{Native ViennaRNA (Turner 2004)}} \;+\; \underbrace{\Delta G_{\mathrm{MOE}}}_{\text{Empirical 2'-MOE correction}}
$$

Applying thermodynamic gates (`ΔG_self ≥ -3.5`, `ΔG_dimer ≥ -14.0`, `ΔG_net ≤ -22.0 kcal/mol`) retains **65/75 (86.7%)** candidates across the 15 pro-inflammatory targets and exports a prioritized experimental candidate panel ([`results/wetlab_top_order_sheet.csv`](results/wetlab_top_order_sheet.csv)).

<p align="center">
  <img src="docs/figures/aso_v8_thermodynamics_report.png" width="90%" alt="ViennaRNA Net Binding Thermodynamics Report">
</p>

### Prioritized Experimental Hypothesis Panel (`results/wetlab_top_order_sheet.csv`)

| Candidate ID | Target Gene | Split / Role | Pathway Axis | ΔProx (Imm) | ΔG_net (kcal/mol) | Motif Risk Score | Sequence (`5' → 3'`, 20-nt 2'-MOE/5mC) | Displaced RBPs |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`IASO-CD40-01`** | **`CD40`** | `chr20` Zero-Leakage | B-Cell / SLE-RA | `-0.311` | **`-34.16`** | **0.98** | `ATTTAGCCAGTCTCCTGCTG` | `PABPC4`, `PUM2` |
| **`IASO-IFNAR2-01`** | **`IFNAR2`** | `chr21` Zero-Leakage | Type-I IFN / SLE | `-0.281` | **`-38.20`** | **0.95** | `AAGAGAGAGAGAGTCCGTAT` | `CSTF2` |
| **`IASO-IFNAR1-01`** | **`IFNAR1`** | `chr21` Zero-Leakage | Type-I IFN / SLE | `-0.356` | **`-31.28`** | **0.85** | `AAACGTTTGTCTCAACTCTT` | `CSTF2` |
| **`IASO-MAPK1-01`** | **`MAPK1`** | `chr22` Zero-Leakage | Inflam / RA-SLE | `-0.308` | **`-35.91`** | **1.00** | `CCAGAGGAAAGCAACACTGA` | `CSTF2` |
| **`IASO-IKZF1-01`** | **`IKZF1`** | SLE GWAS Hub | Lymphocyte / SLE | **`-0.469`** | **`-31.85`** | **0.94** | `CAGAGTATTCGTTGCATTTA` | `PABPC4`, `PUM2`, `CSTF2` |
| `IASO-CTRL-TLR78POS` | `MAVS` | TLR7/8 Positive Control | IFN-α Safety Ctrl | `-0.299` | `-23.30` | `0.18` | `GGGTTTTTATTTTTATTTTT` | High GU/U immunostimulatory |
| `IASO-CTRL-SCRAMBLE` | Non-Target | Negative Control | Scrambled 2'-MOE | `0.000` | `-41.52` | **1.00** | `CACCATCAACCACCAACTCA` | None (`GC = 50%`, 0 GU/CpG) |

---

## Scientific Scope & Limitations

To ensure transparent interpretation for computational and nucleic acid therapeutics researchers, we explicitly note the following boundaries:

1. **Computational Prioritization vs. Wet-Lab Validation**: This repository provides a pure-computational APA oracle and *in silico* ASO candidate ranking pipeline. Experimental validation (e.g., 3'RACE / RT-qPCR for PAU shift, Western blot for protein-level change, and IFN-α safety assays) is required before therapeutic translation. Furthermore, 3'UTR lengthening reduces steady-state protein abundance primarily in genes with functional distal ARE or miRNA destabilizing elements rather than universally.
2. **Decoupling of Gapmer Chemistry Models (`ChemGT`)**: An auxiliary Edge-Augmented Graph Transformer trained on `ASO Atlas 2.0` (`results/aso_atlas_chemgt_summary.json`, `r = 0.5162` on unseen Gapmer targets) is **intentionally decoupled** from steric-blocking ASO ranking because `ASO Atlas 2.0` predominantly comprises RNase H1-recruiting Gapmers, making full-2'-MOE steric-blocking ASOs out-of-distribution (OOD).
3. **Thermodynamic & Kinetic Approximations**: `ViennaRNA` computes native RNA–RNA parameters (Turner 2004); the 2'-MOE/5mC affinity bonus (`ΔG_MOE = -0.30 kcal/mol/nt`) is an empirical literature correction added separately. Similarly, *in silico* sequence masking approximates cis-element importance but does not explicitly simulate ASO duplex-induced local RNA secondary-structure remodeling or co-transcriptional CPSF/CstF competition kinetics.
4. **Delivery & Backbone Pharmacology**: Filtering `GU/UGU` and `CpG` motifs lowers sequence-dependent `TLR7/8/9` risk, but full-phosphorothioate (PS) backbones retain non-specific protein-binding and complement risks. Moreover, naked PS-ASOs exhibit low free-uptake (gymnosis) efficiency in primary B/T lymphocytes and modest nuclear enrichment, necessitating targeted conjugation or lipid/polymer delivery in future wet-lab studies.
5. **Tissue Conditioning Context**: GTEx v10 `gene_median_tpm.gct.gz` provides 68 tissue/sub-tissue columns (including `Whole Blood`, `Spleen`, and `Cells - EBV-transformed lymphocytes`), representing baseline immune-enriched expression rather than patient-activated SLE/RA lymphocyte states; replacing these with primary immune single-cell atlases (e.g., DICE, ImmuNexUT, or SLE PBMC scRNA-seq) is a direct extension.

---

## Repository Structure

```text
ImmunoASO/
├── README.md                                  # Project overview, benchmarks & limitations
├── LICENSE                                    # MIT License
├── pyproject.toml                             # Package metadata (v8.0.0)
├── requirements.txt                           # Python dependencies
├── MODEL_REGISTRY.md                          # Model lineage & ablation log
├── docs/
│   └── figures/
│       ├── fig1_overview.{png,pdf,svg}        # 3-tier overview schematic (pure vector)
│       ├── fig1_architecture.{png,pdf,svg}    # Dual-resolution architecture (pure vector)
│       ├── benchmark_head2head_aparent2.png   # Head-to-head APARENT2 vs v8.0 on chr20-22
│       ├── benchmark_4tier_zero_leakage.png   # 4-tier chr20-22 zero-leakage benchmark
│       └── aso_v8_thermodynamics_report.png   # ViennaRNA + empirical 2'-MOE thermodynamics
├── eval/
│   ├── benchmark_head2head_aparent2_and_3aqtl.py  # Head-to-head APARENT2 + ROSMAP 3'aQTL
│   └── benchmark_v8_2026_sc_apaqtl.py             # Standalone ROSMAP sc-3'aQTL script
├── pipeline/
│   ├── design_autoimmune_aso_v8.py            # v8.0 End-to-end autoimmune ASO scanning
│   └── optimize_aso_thermodynamics_v8.py      # Clean ViennaRNA filter (15 pro-inflam targets)
├── results/
│   ├── head2head_aparent2_summary.json        # chr20-22 & ROSMAP head-to-head metrics
│   ├── rosmap_brain_sc3aqtl_head2head.csv     # Matched ROSMAP sc-3'aQTL predictions
│   ├── v81_metrics_summary.json               # 4-tier zero-leakage 7-TTA metrics
│   ├── autoimmune_aso_v8_thermo_leads.csv     # 75 pro-inflammatory ASO candidates
│   └── wetlab_top_order_sheet.csv             # Prioritized candidate panel + controls
├── immunoaso/                                 # Core PyTorch library & model backbones
├── train/v2_production/                       # Reproducible v5.0 -> v8.1 trainers
└── scripts/                                   # Pure-vector publication figure builders
```

---

## Installation & Reproducibility

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO
pip install -r requirements.txt
pip install -e .
```

```bash
# 1. Train ImmunoASO-v8.0 (strict zero-leakage chr1-17 train / chr20-22 test)
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v8_multiomics_gtex.py

# 2. Run Head-to-Head APARENT2 + ROSMAP sc-3'aQTL Zero-Shot Benchmark
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_head2head_aparent2_and_3aqtl.py

# 3. Run Autoimmune Steric-Blocking ASO Scan & ViennaRNA Thermodynamic Filtering
IMMUNOASO_ROOT=$(pwd) python pipeline/design_autoimmune_aso_v8.py
python pipeline/optimize_aso_thermodynamics_v8.py
```

---

## Key References & Prior Art

- Leung M.K.K., Delong A. & Frey B.J. Inference of the human polyadenylation code. *Bioinformatics* (2018).
- Linder J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* (2022).
- Herrmann C.J. et al. PolyASite 2.0: a consolidated atlas of polyadenylation sites from 3' end sequencing. *Nucleic Acids Research* (2020).
- Vickers T.A. et al. Redirecting polyadenylation site selection with 2'-MOE antisense oligonucleotides. *Nucleic Acids Research* (2001).
- Tian B. Modulating the cleavage and polyadenylation site. *RNA* (2026).

---

## Citation

```bibtex
@software{immunoaso2026,
  title   = {ImmunoASO: Dual-Resolution Multi-Omics APA Oracle and Rational Steric-Blocking ASO Candidate Prioritization Framework},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
