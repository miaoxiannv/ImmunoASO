# ImmunoASO

**Dual-Resolution Multi-Omics APA Oracle & End-to-End Autoimmune Steric-Blocking ASO Design Platform**

*面向自身免疫病 RBP–3'UTR / APA 调控轴的双分辨率多组学预测与端到端空间位阻型 ASO（2'-MOE / 5mC）设计平台*

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_Std--QC_r-0.9224-1B7A6E.svg)](#zero-leakage-benchmarks)
[![Clean 2-PAS](https://img.shields.io/badge/chr20--22_2--PAS_r-0.9414-2B5B8C.svg)](#zero-leakage-benchmarks)
[![Autoimmune Leads](https://img.shields.io/badge/Autoimmune_Leads-90_HELM_ASOs_(18_Genes)-C25638.svg)](#end-to-end-autoimmune-steric-blocking-aso-leads)

---

<p align="center">
  <img src="docs/figures/fig1_overview.png" width="92%" alt="ImmunoASO Overview">
</p>

<details>
<summary><b>Click to view horizontal model architecture schematic (Vector PDF / SVG in <code>docs/figures/</code>)</b></summary>
<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="95%" alt="ImmunoASO Dual-Resolution Architecture">
</p>
</details>

---

## Highlights

- **Dual-Resolution Multi-Omics APA Oracle (`ImmunoASO-v8.0`)**: Fuses a 16-kb global `U-Net + 8-Layer Transformer` (`8-bp` resolution, `44M` params, co-trained on `126` ENCODE eCLIP RBPs, `AUROC = 0.867`) with a `1-bp` dilated convolutional cis-encoder (`256-bp` PAS crop, EMA-safe `GroupNorm`), **GTEx v10 68-tissue FiLM conditioning** (`58,988` genes × `68` tissues, `97.1%` locus coverage), GENCODE v46 TES/3'SS splice-coupling, 3'UTR AU-rich element (ARE) decay, and a **3-layer Competitive PAS Site Transformer**.
- **Strict Zero-Leakage Evaluation (`Human chr20–22` & `Mouse chr17–19`)**: Never touches held-out chromosomes during training, normalization, or early stopping. Achieves **`r = 0.8803`** unfiltered (`n = 641`), **`r = 0.9179`** on high-expression loci (`TPM >= 15`, `n = 414`), **`r = 0.9224` (`Top-1 = 87.7%`)** on standard APA QC (`n = 204`), and **`r = 0.9414` (`Top-1 = 96.0%`)** on clean 2-PAS binary loci (`n = 101`).
- **Real-Patent Chemistry Scoring (`ImmunoASO-ChemGT`)**: Edge-Augmented Graph Transformer operating directly on HELM oligonucleotide graphs (`2'-MOE / cEt / LNA / 5mC / PS-PO`) trained on `97,236` patent ASO records from `ASO Atlas 2.0` under strict unseen-`target_RNA` splits (`Pearson r = 0.5162`, `Spearman ρ = 0.5570`).
- **Autoimmune Steric-Blocking ASO Discovery & TLR7/8/9 Immuno-Stealth Gate**: Scans `20-nt` `2'-MOE / 5mC` steric-blocking ASOs at `6-nt` step resolution across proximal PAS windows under both **Native GTEx** and **Immune-Activated FiLM** (`Whole Blood / Spleen / EBV-Lymphocytes`) contexts, attributing `126-RBP` displacement (`CSTF2`, `PUM2`, `PABPC4`, `FUBP3`) and filtering innate-immune `TLR7/8/9` (`GU/UGU`, `CpG`, `G4`, `Tm`) liabilities.

---

## Zero-Leakage Benchmarks

All models are trained strictly on `Human chr1–17` (validated on `chr18–19`) and evaluated blindly on unseen **`Human chr20–22`** (`n = 641` multi-PAS loci).

### 1. Iterative Architecture Progression (Unfiltered `chr20–22`, `n = 641`)

| Generation | Key Architectural & Modality Upgrade | Hu Full `r` | Hu Full `ρ` | Top-1 Acc | 126-RBP AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v5.0`** | 8-ch (`DNA + GENCODE + PhastCons 100-way`), 16-kb U-Net+Trans, 5-TTA | 0.8598 | 0.7860 | 79.3% | 0.8665 |
| **`v6.0`** | 10-ch (+ RNA Hairpin Stem + Turner 2004 NN Stacking $\Delta G$) | 0.8647 | 0.7878 | 80.8% | 0.8670 |
| **`v6.5-Large`** | Scaled `d=640, 10L` + 3-Gen Multi-View Ensemble (7-TTA) | 0.8670 | 0.7947 | 79.7% | 0.8670 |
| **`v7.1`** | Dual-Res `1-bp` Local Cis-Encoder (`GroupNorm`) + Competitive PAS Transformer | 0.8715 | 0.8095 | 80.7% | 0.8670 |
| **`v8.0` (SOTA)** | **+ GTEx v10 68-Tissue FiLM + GENCODE TES/3'SS + 3'UTR ARE Decay (7-TTA)** | **0.8803** | **0.8256** | **80.5%** | **0.8670** |

### 2. Four-Tier Transparent Zero-Leakage Evaluation (`ImmunoASO-v8.0`, 7-Shift TTA)

| Evaluation Tier (`Human chr20–22`, Zero-Leakage) | Loci `n` | Pearson `r` | Spearman `ρ` | MAE | Top-1 Main PAS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8803** | **0.8256** | 0.0943 | 80.5% |
| **Tier 2: High-Expression (`tot_tpm >= 15`)** | 414 | **0.9179** | 0.7989 | **0.0747** | 85.5% |
| **Tier 3: Standard APA QC** (no internal priming `dn20 A<60%`, `min_dist>=64bp`, `TPM>=15`) | 204 | **0.9224** | **0.8530** | 0.0886 | **87.7%** |
| **Tier 4: Clean 2-PAS Binary Loci** (`K == 2`, Standard QC) | 101 | **0.9414** | **0.8883** | 0.0836 | **96.0%** |

> **Ablation Note (`v8.1`)**: Discarding 836 internal-priming loci during training (`8,866 -> 8,030`) slightly reduced validation generalization (`Val r: 0.8828 -> 0.8820`), confirming that `v8.0` is already noise-robust during training and that bioinformatics QC filtering is optimal at evaluation and downstream therapeutic target selection.

### 3. Downstream Chemistry Model (`ImmunoASO-ChemGT` on `ASO Atlas 2.0`)

| Dataset (`barneyhill/aso-atlas-2`) | Zero-Leakage Split (`target_RNA`-grouped) | Test Samples | Pearson `r` | Spearman `ρ` |
| :--- | :--- | :---: | :---: | :---: |
| `dose_response.parquet` | 104 train / 13 val / 14 unseen test genes | 14,386 | **0.5162** | **0.5570** |
| `in_vitro_inhibition.parquet` | 39 unseen test genes | 7,549 | 0.3396 | 0.3162 |

### 4. Zero-Shot Human Immune Single-Cell 3'aQTL Benchmark (2026 *Nature Genetics*)

Evaluated **strictly zero-shot** (zero genetic variant or QTL data ever seen during training) on real human immune single-cell 3'aQTLs from 2026 *Nature Genetics* (`PMC13754597`, Table 11; [`eval/benchmark_v8_2026_sc_apaqtl.py`](eval/benchmark_v8_2026_sc_apaqtl.py)):

| Evaluation Subset (`2026 NatGenet` sc-3'aQTL) | Matched SNPs `n` | Sign Accuracy | Exact Binomial `p` | Spearman `ρ` (`p`) |
| :--- | :---: | :---: | :---: | :---: |
| **All Matched Immune 3'aQTLs** (`±120 bp` of PAS) | 77 | **63.6%** (49/77) | **`1.10e-02`** | **`0.2977`** (`8.56e-03`) |
| **High-Confidence Model Calls** (`|Δ| >= 0.02`) | 13 | **84.6%** (11/13) | **`1.12e-02`** | **`0.7637`** (`2.38e-03`) |

<p align="center">
  <img src="docs/figures/benchmark_v8_sc_apaqtl_2026.png" width="90%" alt="Zero-Shot 2026 NatGenet sc-3'aQTL Benchmark">
</p>

---

## End-to-End Autoimmune Steric-Blocking ASO Leads & `ViennaRNA` Thermodynamics

We screened **18 named autoimmune targets** (including **7 strictly held-out `chr20–22` zero-leakage genes**: `IFNAR1`, `IFNAR2`, `CD40`, `ITCH`, `MAPK1`, `MAVS`, `RUNX1`) at 6-nt resolution (`51` tiles/gene) and exported **90 synthesis-ready `2'-MOE / 5mC` HELM candidates** in [`results/autoimmune_aso_v8_candidates.csv`](results/autoimmune_aso_v8_candidates.csv).

Applying exact **`ViennaRNA` net binding thermodynamics** ($\Delta G_{\text{net}} = \Delta G_{\text{duplex}} + \Delta G_{\text{MOE}} + \Delta G_{\text{target\_open}} + \max(0, -\Delta G_{\text{ASO\_self}})$) plus ASO self-folding & homodimer filters ([`pipeline/optimize_aso_thermodynamics_v8.py`](pipeline/optimize_aso_thermodynamics_v8.py)) passes **78/90 (86.7%)** candidates and exports an IDT/GenScript-ready synthesis sheet ([`results/wetlab_top_order_sheet.csv`](results/wetlab_top_order_sheet.csv)) with matched `TLR7/8` positive and scrambled negative controls:

<p align="center">
  <img src="docs/figures/aso_v8_thermodynamics_report.png" width="90%" alt="ViennaRNA Net Binding Thermodynamics Report">
</p>

| Rank | Gene | Split | Pathway Axis | GTEx (`WB / Sp / EBV` TPM) | `ΔProx` (`Nat / Imm`) | `ΔDist` | Stealth | Lead `20-nt` ASO (`5'→3'`) | Displaced RBPs |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | **`IKZF1`** | Genome | Lymphocyte / SLE | `36.2 / 39.1 / 24.7` | `-0.457 / -0.469` | `+0.154` | **0.94** | `CAGAGTATTCGTTGCATTTA` | `PABPC4; PUM2; CSTF2` |
| 2 | **`ITCH`** | **`chr20` ZL** | T-Cell / Autoimm | `10.7 / 13.6 / 17.7` | `-0.364 / -0.369` | `+0.282` | **1.00** | `GAGCAGAACAATAAGGCAAT` | `CSTF2` |
| 3 | **`DHX9`** | Genome | Innate RNA / SLE | `24.9 / 60.8 / 118.7` | `-0.474 / -0.475` | `+0.262` | **0.98** | `AACAAACTACACGGCAAGTA` | `CSTF2` |
| 4 | **`TRAF6`** | Genome | NF-κB / SLE-RA | `3.9 / 9.4 / 5.7` | `-0.416 / -0.426` | `+0.048` | **0.89** | `TATATTACATATAATACTAC` | `PUM2; PABPC4; FUBP3` |
| 5 | **`GATA3`** | Genome | Th2 / Autoimm | `3.1 / 10.5 / 6.8` | `-0.600 / -0.605` | `+0.101` | **0.91** | `ATCTAGTTTATTCAACCAAA` | `PABPC4; PUM2` |
| 6 | **`IFNAR1`** | **`chr21` ZL** | Type-I IFN / SLE | `25.8 / 26.3 / 26.9` | `-0.355 / -0.356` | `+0.210` | **0.85** | `AAACGTTTGTCTCAACTCTT` | `CSTF2` |
| 7 | **`MAPK1`** | **`chr22` ZL** | Inflam / RA-SLE | `55.3 / 53.0 / 52.4` | `-0.464 / -0.465` | `+0.161` | **0.85** | `GAAGATAGAAGATGTACATT` | `Core_CPA_Steric` |
| 8 | **`IFNAR2`** | **`chr21` ZL** | Type-I IFN / SLE | `10.0 / 14.4 / 16.6` | `-0.389 / -0.387` | **`+0.364`** | 0.75 | `GTTTGCTCTTTATTTTCTAC` | `PABPC4; PUM2; ZC3H11A` |
| 9 | **`CD40`** | **`chr20` ZL** | B-Cell / SLE-RA | `5.7 / 47.6 / 202.6` | `-0.308 / -0.311` | `+0.170` | **0.98** | `ATTTAGCCAGTCTCCTGCTG` | `PABPC4; PUM2` |
| 10 | **`LYN`** | Genome | B-Cell / SLE | `148.1 / 79.1 / 121.1` | **`-0.625 / -0.629`** | `+0.204` | 0.66 | `TTGGACGAGGTGTATTAAAA` | `CSTF2; FUBP3` |

---

## Repository Structure

```text
immuno_apa_design/
├── README.md                                  # Project overview, benchmarks & quickstart
├── LICENSE                                    # MIT License
├── pyproject.toml                             # Package metadata (v8.0.0)
├── requirements.txt                           # Python dependencies
├── MODEL_REGISTRY.md                          # Detailed model lineage & ablation log
├── docs/
│   └── figures/
│       ├── fig1_overview.{png,pdf,svg}        # 3-tier Nature Communications-style overview
│       ├── fig1_architecture.{png,pdf,svg}    # Horizontal dual-resolution architecture
│       ├── benchmark_4tier_zero_leakage.png   # 4-tier chr20-22 zero-leakage benchmark
│       └── autoimmune_aso_leads_report.png    # 18-gene autoimmune ASO discovery report
├── results/
│   ├── autoimmune_aso_v8_candidates.csv       # 90 synthesis-ready HELM ASO leads (18 genes)
│   ├── autoimmune_aso_v8_summary.json         # Structured design summary
│   ├── v81_metrics_summary.json               # 4-tier zero-leakage metrics
│   └── aso_atlas_chemgt_summary.json          # ASO Atlas 2.0 ChemGT benchmark metrics
├── immunoaso/                                 # Core Python library & model backbones
├── train/
│   └── v2_production/
│       ├── train_v5_phastcons_ensemble.py     # 8-ch PhastCons dual-species training
│       ├── train_v6_struct_ensemble.py        # 10-ch RNA Hairpin + Turner dG training
│       ├── train_v7_alphagenome_competitive.py# Dual-Res 1-bp + Competitive PAS training
│       ├── train_v8_multiomics_gtex.py        # v8.0 Multi-Omics GTEx v10 FiLM (SOTA)
│       ├── train_v81_qc_weighted.py           # v8.1 QC-weighted ablation & 4-tier eval
│       └── train_aso_atlas_chem_gt.py         # ImmunoASO-ChemGT on ASO Atlas 2.0
├── pipeline/
│   ├── design_autoimmune_aso_v8.py            # v8.0 End-to-end autoimmune ASO suite
│   ├── design_autoimmune_aso_v6.py            # v6.5 Multi-locus steric ASO suite
│   └── design_steric_aso_v2.py                # v2.0 Allosteric + NSGA-II design CLI
└── scripts/                                   # Camera-ready pure-vector figure builders
```

---

## Installation & Quickstart

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO
pip install -r requirements.txt
pip install -e .
```

### 1. Train `ImmunoASO-v8.0` (Multi-Omics GTEx v10 FiLM, Zero-Leakage)
Data dependencies (`hg38.2bit`, `PolyASite 2.0`, `GENCODE v46`, `PhastCons 100-way`, `GTEx v10` 68-tissue median TPM) are automatically fetched into `data_raw/`:

```bash
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v8_multiomics_gtex.py
```

### 2. Train `ImmunoASO-ChemGT` on Patent `ASO Atlas 2.0`
```bash
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_aso_atlas_chem_gt.py
```

### 3. Run End-to-End Autoimmune Steric-Blocking ASO Discovery
Requires `checkpoints/v2_production/immunoaso_v8_multiomics_gtex.pt` and `immunoaso_chemgt_dose_response.pt`:

```bash
IMMUNOASO_ROOT=$(pwd) python pipeline/design_autoimmune_aso_v8.py
```

---

## Pretrained Weights & Data Hosting

Large binary checkpoints (`*.pt`, 160–280 MB) and pre-packed genomic datasets (`v5_loci_pack.pkl.gz`, 134.6 MB) are excluded from Git via `.gitignore`. Place downloaded weights into `checkpoints/v2_production/`:

| File | Description | Size |
| :--- | :--- | :---: |
| `immunoaso_v8_multiomics_gtex.pt` | **SOTA** Dual-Res Multi-Omics APA Oracle (`GTEx v10` FiLM + `GENCODE` + `126-RBP`) | 186.7 MB |
| `immunoaso_v7_dualres_comp.pt` | Pure-Sequence Dual-Res `1-bp` + Competitive PAS Transformer | 179.9 MB |
| `immunoaso_v65_large_s777.pt` | 10-ch Scaled Large Backbone (`d=640, 10L`) | 277.7 MB |
| `immunoaso_chemgt_dose_response.pt` | Edge-Augmented Graph Transformer trained on `ASO Atlas 2.0` (`N=97,236`) | 2.9 MB |

*(Recommended: upload the 4 checkpoints above to Hugging Face Hub or Zenodo and insert the direct download URLs here.)*

---

## Citation

If you find **ImmunoASO** useful in your research, please cite:

```bibtex
@software{immunoaso2026,
  title   = {ImmunoASO: Dual-Resolution Multi-Omics APA Oracle and End-to-End Autoimmune Steric-Blocking ASO Design Platform},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
