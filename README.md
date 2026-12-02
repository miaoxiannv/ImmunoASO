<div align="center">

# ImmunoASO

**Dual-Resolution Multi-Omics APA Oracle & End-to-End Autoimmune Steric-Blocking ASO Design Platform**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_Std--QC_r-0.9224-1B7A6E.svg)](#zero-leakage-benchmarks)
[![Clean 2-PAS](https://img.shields.io/badge/chr20--22_2--PAS_r-0.9414-2B5B8C.svg)](#zero-leakage-benchmarks)
[![sc-3'aQTL Zero-Shot](https://img.shields.io/badge/2026_NatGenet_3'aQTL_Acc-84.6%25-6B4C9A.svg)](#4-zero-shot-human-immune-single-cell-3aqtl-benchmark)
[![Wet-Lab Leads](https://img.shields.io/badge/Thermo--Verified_Leads-78_HELM_ASOs-C25638.svg)](#autoimmune-steric-blocking-aso-discovery--thermodynamics)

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

**ImmunoASO** is an end-to-end computational framework for predicting context-specific alternative polyadenylation (APA) and designing nuclear steric-blocking antisense oligonucleotides (2'-MOE / 5mC / PS ASOs) targeting autoimmune 3'UTR regulatory axes. Unlike cytoplasmic siRNAs that irreversibly degrade transcripts and risk dsRNA-triggered interferonopathy, steric-blocking ASOs operate co-transcriptionally in the nucleus to mask proximal polyadenylation signals (pPAS) or RNA-binding protein (RBP) motifs, restoring distal 3'UTR regulatory brakes without ablating physiological gene expression.

### Core Capabilities

- **Dual-Resolution Multi-Omics APA Oracle (`ImmunoASO-v8.0`)**: Combines a 16-kb global `U-Net + 8-Layer Transformer` (8-bp resolution, 44M parameters, co-trained on 126 ENCODE eCLIP RBPs, `AUROC = 0.8670`) with a 1-bp dilated convolutional cis-encoder (256-bp PAS window, `GroupNorm`), **GTEx v10 68-tissue FiLM conditioning** (58,988 genes across 68 tissues, 97.1% locus coverage), GENCODE v46 TES/3'SS splice-coupling, 3'UTR AU-rich element (ARE) decay features, and a **3-layer Competitive PAS Site Transformer**.
- **Strict Zero-Leakage Genomic Generalization**: Trained exclusively on `Human chr1–17` (validated on `chr18–19`) and evaluated blindly on unseen **`Human chr20–22`**, achieving **`r = 0.8803`** unfiltered (`n = 641`), **`r = 0.9224`** (`Top-1 = 87.7%`) under standard APA QC (`n = 204`), and **`r = 0.9414`** (`Top-1 = 96.0%`) on clean 2-PAS loci (`n = 101`).
- **Zero-Shot Causal Variant Validation**: Evaluated strictly zero-shot (zero QTL or variant data seen during training) on 2026 *Nature Genetics* human single-cell immune 3'aQTLs (`PMC13754597`), achieving **63.6%** directional concordance overall (`p = 1.10e-2`) and **84.6%** (`Spearman ρ = 0.7637`, `p = 2.38e-3`) on high-confidence calls.
- **Patent Chemistry + Exact `ViennaRNA` Thermodynamics + TLR7/8/9 Stealth Gate**: Integrates **ImmunoASO-ChemGT** (Edge-Augmented Graph Transformer trained on 97,236 patent ASOs from `ASO Atlas 2.0`), full four-term **`ViennaRNA` net binding free energy**, and innate-immune `TLR7/8/9` filtering (`GU/UGU`, `CpG`, `G4`, `Tm`) to export synthesis-ready IDT/GenScript 2'-MOE ASOs.

---

## Zero-Leakage Benchmarks

All APA models are trained strictly on `Human chr1–17` (validated on `chr18–19`) and evaluated blindly on held-out **`Human chr20–22`** (`n = 641` multi-PAS loci).

### 1. Architecture Progression (`Human chr20–22`, Unfiltered `n = 641`)

| Generation | Architectural & Modality Upgrade | Pearson r | Spearman ρ | Top-1 Acc | 126-RBP AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v5.0`** | 8-ch (`DNA + GENCODE + PhastCons`), 16-kb U-Net + Transformer (5-TTA) | 0.8598 | 0.7860 | 79.3% | 0.8665 |
| **`v6.0`** | 10-ch (+ RNA Hairpin Stem + Turner 2004 NN Stacking ΔG) | 0.8647 | 0.7878 | 80.8% | 0.8670 |
| **`v6.5-Large`** | Scaled `d = 640, 10L` + 3-Gen Multi-View Ensemble (7-TTA) | 0.8670 | 0.7947 | 79.7% | 0.8670 |
| **`v7.1`** | Dual-Res 1-bp Local Cis-Encoder (`GroupNorm`) + Competitive PAS Transformer | 0.8715 | 0.8095 | 80.7% | 0.8670 |
| **`v8.0` (SOTA)** | **+ GTEx v10 68-Tissue FiLM + GENCODE TES/3'SS + 3'UTR ARE Decay (7-TTA)** | **0.8803** | **0.8256** | **80.5%** | **0.8670** |

### 2. Four-Tier Evaluation (`ImmunoASO-v8.0`, Zero-Leakage `chr20–22`)

| Evaluation Tier | Loci n | Pearson r | Spearman ρ | MAE | Top-1 Main PAS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8803** | **0.8256** | 0.0943 | 80.5% |
| **Tier 2: High-Expression** (`TPM ≥ 15`) | 414 | **0.9179** | 0.7989 | **0.0747** | 85.5% |
| **Tier 3: Standard APA QC** (`dn20 A < 60%`, `dist ≥ 64 bp`, `TPM ≥ 15`) | 204 | **0.9224** | **0.8530** | 0.0886 | **87.7%** |
| **Tier 4: Clean 2-PAS Binary Loci** (`K = 2`, Standard QC) | 101 | **0.9414** | **0.8883** | 0.0836 | **96.0%** |

> **Ablation (`v8.1`)**: Removing 836 internal-priming loci during training (`8,866 → 8,030`) slightly decreased validation generalization (`Val r: 0.8828 → 0.8820`), indicating that `v8.0` is inherently noise-robust during training and that QC filtering is best applied at evaluation and therapeutic candidate selection.

### 3. Patent ASO Chemistry Model (`ImmunoASO-ChemGT` on `ASO Atlas 2.0`)

| Dataset (`barneyhill/aso-atlas-2`) | Zero-Leakage Split (`target_RNA`-grouped) | Test Samples | Pearson r | Spearman ρ |
| :--- | :--- | :---: | :---: | :---: |
| `dose_response.parquet` | 104 train / 13 val / 14 unseen test genes | 14,386 | **0.5162** | **0.5570** |
| `in_vitro_inhibition.parquet` | 39 unseen test genes | 7,549 | 0.3396 | 0.3162 |

### 4. Zero-Shot Human Immune Single-Cell 3'aQTL Benchmark

Evaluated **strictly zero-shot** on real human immune single-cell 3'aQTLs from 2026 *Nature Genetics* (`PMC13754597`, Table 11; [`eval/benchmark_v8_2026_sc_apaqtl.py`](eval/benchmark_v8_2026_sc_apaqtl.py)). Both the 16-kb global sequence and 256-bp 1-bp local window are mutated (`REF → ALT`) with exact PAS cis-motif recalculation:

| Evaluation Subset (`2026 NatGenet` sc-3'aQTL) | Matched SNPs n | Sign Accuracy | Exact Binomial p | Spearman ρ (p-value) |
| :--- | :---: | :---: | :---: | :---: |
| **All Matched Immune 3'aQTLs** (`±120 bp` of PAS) | 77 | **63.6%** (49/77) | **`1.10e-02`** | **`0.2977`** (`8.56e-03`) |
| **High-Confidence Model Calls** (`abs(ΔPAU) ≥ 0.02`) | 13 | **84.6%** (11/13) | **`1.12e-02`** | **`0.7637`** (`2.38e-03`) |

<p align="center">
  <img src="docs/figures/benchmark_v8_sc_apaqtl_2026.png" width="90%" alt="Zero-Shot 2026 NatGenet sc-3'aQTL Benchmark">
</p>

---

## Autoimmune Steric-Blocking ASO Discovery & Thermodynamics

We performed 6-nt resolution *in silico* steric-blocking scans (51 tiles/gene) across **18 autoimmune disease hubs**—including **7 strictly held-out `chr20–22` zero-leakage genes** (`IFNAR1`, `IFNAR2`, `CD40`, `ITCH`, `MAPK1`, `MAVS`, `RUNX1`)—under both Native GTEx and Immune-Activated FiLM (`Whole Blood / Spleen / EBV-Lymphocytes`) states, generating **90 synthesis-ready `2'-MOE / 5mC` HELM ASOs** ([`results/autoimmune_aso_v8_candidates.csv`](results/autoimmune_aso_v8_candidates.csv)).

Candidates are then filtered via exact **`ViennaRNA` net binding thermodynamics** ([`pipeline/optimize_aso_thermodynamics_v8.py`](pipeline/optimize_aso_thermodynamics_v8.py)):

$$
\Delta G_{\mathrm{net}} = \Delta G_{\mathrm{duplex}} + \Delta G_{\mathrm{MOE}} + \Delta G_{\mathrm{open}} + \max\!\left(0,\; -\Delta G_{\mathrm{self}}\right)
$$

where $\Delta G_{\mathrm{duplex}}$ is the RNA–ASO duplex stability, $\Delta G_{\mathrm{MOE}}$ is the 2'-MOE/5mC affinity enhancement, $\Delta G_{\mathrm{open}}$ is the target RNA local unfolding penalty (`±40 nt` window), and $\Delta G_{\mathrm{self}}$ penalizes ASO self-folding. Applying strict gates ($\Delta G_{\mathrm{self}} \ge -3.5$, $\Delta G_{\mathrm{dimer}} \ge -14.0$, $\Delta G_{\mathrm{net}} \le -22.0\ \mathrm{kcal/mol}$) retains **78/90 (86.7%)** candidates and exports a wet-lab ready IDT/GenScript synthesis sheet ([`results/wetlab_top_order_sheet.csv`](results/wetlab_top_order_sheet.csv)).

<p align="center">
  <img src="docs/figures/aso_v8_thermodynamics_report.png" width="90%" alt="ViennaRNA Net Binding Thermodynamics Report">
</p>

### Priority Wet-Lab Synthesis Panel (`results/wetlab_top_order_sheet.csv`)

| Order ID | Target Gene | Split / Role | Pathway Axis | ΔProx (Imm) | ΔG_net (kcal/mol) | Stealth | Sequence (`5' → 3'`, 20-nt 2'-MOE/5mC) | Displaced RBPs |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`IASO-CD40-01`** | **`CD40`** | `chr20` Zero-Leakage | B-Cell / SLE-RA | `-0.311` | **`-34.16`** | **0.98** | `ATTTAGCCAGTCTCCTGCTG` | `PABPC4`, `PUM2` |
| **`IASO-IFNAR2-01`** | **`IFNAR2`** | `chr21` Zero-Leakage | Type-I IFN / SLE | `-0.281` | **`-38.20`** | **0.95** | `AAGAGAGAGAGAGTCCGTAT` | `CSTF2` |
| **`IASO-ITCH-01`** | **`ITCH`** | `chr20` Zero-Leakage | T-Cell / Autoimm | `-0.369` | **`-34.68`** | **1.00** | `GAGCAGAACAATAAGGCAAT` | `CSTF2` |
| **`IASO-IFNAR1-01`** | **`IFNAR1`** | `chr21` Zero-Leakage | Type-I IFN / SLE | `-0.356` | **`-31.28`** | **0.85** | `AAACGTTTGTCTCAACTCTT` | `CSTF2` |
| **`IASO-IKZF1-01`** | **`IKZF1`** | SLE GWAS Hub | Lymphocyte / SLE | **`-0.469`** | **`-31.85`** | **0.94** | `CAGAGTATTCGTTGCATTTA` | `PABPC4`, `PUM2`, `CSTF2` |
| `IASO-CTRL-TLR78POS` | `MAVS` | TLR7/8 Positive Control | IFN-α Safety Ctrl | `-0.299` | `-23.30` | `0.18` | `GGGTTTTTATTTTTATTTTT` | High GU/U immunostimulatory |
| `IASO-CTRL-SCRAMBLE` | Non-Target | Negative Control | Scrambled 2'-MOE | `0.000` | `-41.52` | **1.00** | `CACCATCAACCACCAACTCA` | None (`GC = 50%`, 0 GU/CpG) |

---

## Repository Structure

```text
ImmunoASO/
├── README.md                                  # Project overview, benchmarks & quickstart
├── LICENSE                                    # MIT License
├── pyproject.toml                             # Package metadata (v8.0.0)
├── requirements.txt                           # Python dependencies
├── MODEL_REGISTRY.md                          # Complete model lineage & ablation log
├── docs/
│   └── figures/
│       ├── fig1_overview.{png,pdf,svg}        # 3-tier overview schematic (pure vector)
│       ├── fig1_architecture.{png,pdf,svg}    # Dual-resolution architecture (pure vector)
│       ├── benchmark_4tier_zero_leakage.png   # 4-tier chr20-22 zero-leakage benchmark
│       ├── benchmark_v8_sc_apaqtl_2026.png    # 2026 NatGenet sc-3'aQTL zero-shot report
│       ├── autoimmune_aso_leads_report.png    # 18-gene autoimmune ASO discovery report
│       └── aso_v8_thermodynamics_report.png   # ViennaRNA dG_net thermodynamics report
├── eval/
│   └── benchmark_v8_2026_sc_apaqtl.py         # Zero-shot 2026 NatGenet sc-3'aQTL benchmark
├── pipeline/
│   ├── design_autoimmune_aso_v8.py            # v8.0 End-to-end autoimmune ASO discovery
│   ├── optimize_aso_thermodynamics_v8.py      # ViennaRNA dG_net filter & IDT order sheet
│   ├── design_autoimmune_aso_v6.py            # v6.5 Multi-locus steric ASO suite
│   └── design_steric_aso_v2.py                # v2.0 Allosteric + NSGA-II design CLI
├── results/
│   ├── v81_metrics_summary.json               # 4-tier chr20-22 zero-leakage metrics
│   ├── v8_sc_apaqtl_2026_benchmark.csv        # 77 matched sc-3'aQTL zero-shot predictions
│   ├── v8_sc_apaqtl_2026_summary.json         # sc-3'aQTL summary statistics
│   ├── aso_atlas_chemgt_summary.json          # ASO Atlas 2.0 ChemGT benchmark metrics
│   ├── autoimmune_aso_v8_candidates.csv       # 90 synthesis-ready HELM ASO leads (18 genes)
│   ├── autoimmune_aso_v8_thermo_leads.csv     # ViennaRNA thermodynamics-filtered leads
│   └── wetlab_top_order_sheet.csv             # IDT/GenScript synthesis order sheet + controls
├── immunoaso/                                 # Core PyTorch library & model backbones
├── train/v2_production/                       # Reproducible v5.0 -> v8.1 & ChemGT trainers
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

### 1. Train `ImmunoASO-v8.0` (Multi-Omics GTEx v10 FiLM, Zero-Leakage)
Reference genomic data (`hg38.2bit`, `PolyASite 2.0`, `GENCODE v46`, `PhastCons 100-way`, `GTEx v10` 68-tissue median TPM) are automatically downloaded into `data_raw/`:

```bash
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v8_multiomics_gtex.py
```

### 2. Train `ImmunoASO-ChemGT` on Patent `ASO Atlas 2.0`

```bash
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_aso_atlas_chem_gt.py
```

### 3. Run Zero-Shot 2026 *Nature Genetics* Immune 3'aQTL Benchmark

```bash
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_v8_2026_sc_apaqtl.py
```

### 4. End-to-End Autoimmune ASO Discovery & `ViennaRNA` Thermodynamic Optimization

```bash
IMMUNOASO_ROOT=$(pwd) python pipeline/design_autoimmune_aso_v8.py
python pipeline/optimize_aso_thermodynamics_v8.py
```

---

## Model Weights & Data Availability

Binary model checkpoints (`*.pt`, 160–280 MB) and pre-packed genomic caches (`v5_loci_pack.pkl.gz`, 134.6 MB) are excluded from Git tracking. Place downloaded weights in `checkpoints/v2_production/`:

| Checkpoint File | Description | Size |
| :--- | :--- | :---: |
| `immunoaso_v8_multiomics_gtex.pt` | **SOTA** Dual-Res Multi-Omics APA Oracle (`GTEx v10` FiLM + `GENCODE` + `126-RBP`) | 186.7 MB |
| `immunoaso_v7_dualres_comp.pt` | Pure-Sequence Dual-Res 1-bp + Competitive PAS Transformer | 179.9 MB |
| `immunoaso_v65_large_s777.pt` | 10-ch Scaled Large Backbone (`d = 640, 10L`) | 277.7 MB |
| `immunoaso_chemgt_dose_response.pt` | Edge-Augmented Graph Transformer trained on `ASO Atlas 2.0` (`N = 97,236`) | 2.9 MB |

---

## Citation

If you use **ImmunoASO** in your research, please cite:

```bibtex
@software{immunoaso2026,
  title   = {ImmunoASO: Dual-Resolution Multi-Omics APA Oracle and End-to-End Autoimmune Steric-Blocking ASO Design Platform},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
