<div align="center">

# ImmunoASO

**Dual-Resolution Multi-Omics APA Oracle & Rational Steric-Blocking ASO Candidate Prioritization Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_Std--QC_r-0.9161_(vs_AP2--Cal_0.6636)-1B7A6E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![CD4+ T-Cell 3'aQTL](https://img.shields.io/badge/NatCommun_2023_CD4_T--Cell_3'aQTL_n-400_(TopQ_ρ=0.3578)-6B4C9A.svg)](#2-primary-human-cd4-t-cell-3aqtl-zero-shot-benchmark-nature-communications-2023)
[![Bimodal RBP Perturbation](https://img.shields.io/badge/Bimodal_RBP_Perturbation-CSTF2_89.9%25_%7C_CFIm25_85.7%25-C25638.svg)](#3-bimodal-rbp-steric-perturbation-validation-zero-leakage-chr2022)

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

### Core Capabilities

- **Dual-Resolution Multi-Omics APA Oracle**: Fuses a 16-kb global `U-Net + 8-Layer Transformer` (8-bp resolution, 44M parameters, co-trained on 126 ENCODE eCLIP RBPs, `AUROC = 0.8670`) with a 1-bp dilated convolutional cis-encoder (256-bp PAS crop, `GroupNorm`), **GTEx v10 FiLM conditioning** (`gene_median_tpm.gct.gz`: 68 tissue/sub-tissue columns + 3 summary statistics = 71 dims, 58,988 genes), GENCODE v46 TES/3'SS splice-coupling, 3'UTR AU-rich element (ARE) features, and a **3-layer Competitive PAS Site Transformer**.
- **Fair Head-to-Head Gain Over Calibrated External SOTA (`Human chr20–22`)**: Evaluated identically under a frozen 7-shift TTA protocol against official **APARENT2 (Calibrated)** (Linder et al., *Genome Biology* 2022, equipped with an identical `chr1–17` Softmax-KL competitive head), **APARENT2 (Raw)**, and **PAS Motif + Softmax-KL**, **ImmunoASO** outperforms **APARENT2 (Calibrated)** by **`+0.2029` to `+0.2525` Pearson r** across all four QC tiers (`r = 0.9161` vs. `0.6636` on Standard APA QC; `Top-1 = 86.4%` vs. `64.6%`).
- **Primary Human CD4+ T-Cell 3'aQTL Zero-Shot Validation (*Nature Communications* 2023)**: Evaluated strictly zero-shot on **400 matched primary human CD4+ T-cell 3'aQTLs** (Li et al., *Nat. Commun.* 2023, `DOI: 10.1038/s41467-023-44191-1`), **ImmunoASO** outperforms official **APARENT2** across both all matched variants (`Sign Acc = 54.0%` vs. `47.5%`; `ρ = 0.1511`, `p = 2.44e-3`) and Top-Quartile calls (`n = 100`, `ρ = 0.3578`, `p = 2.58e-4` vs. `0.3457`).
- **Canonical Bimodal RBP Perturbation Fidelity**: On unseen `chr20–22` 2-PAS loci, *in silico* 20-nt masking of proximal **CSTF2/DSE** sites induces 3'UTR lengthening in **89.9%** (`71/79`, `p = 4.85e-14`), whereas masking distal **CFIm25 (UGUA)** enhancers induces opposite 3'UTR shortening in **85.7%** (`18/21`, `p = 7.45e-4`).

---

## Frozen Benchmarks Against SOTA

All benchmark numbers below are frozen from a single reproducible evaluation script ([`eval/benchmark_frozen_sota_and_perturbation.py`](eval/benchmark_frozen_sota_and_perturbation.py) → [`results/frozen_sota_summary.json`](results/frozen_sota_summary.json)). Every model is evaluated on the exact same held-out **`Human chr20–22`** loci (`chr1–17` train, `chr18–19` val, `chr20–22` blind test).

### 1. Frozen Head-to-Head Comparison Against SOTA (Zero-Leakage `Human chr20–22`)

Official `johli/aparent-resnet` weights are verified on canonical `AATAAA` (pos 70, CS pos 90) vs. mutated `GGGGGG` (`Δlog-odds = +2.3445`). **APARENT2 (Calibrated)** fits a locus-level Softmax-KL competitive head on `chr1–17` combining `APARENT2` log-odds with the exact same positional/distance features used by **PAS Motif + Softmax-KL**:

| Evaluation Tier (`Human chr20–22`) | Loci n | **ImmunoASO (Ours, 7-TTA)** r (Top-1) | **APARENT2 (Calibrated)** r (Top-1) | **PAS Motif + Softmax-KL** r (Top-1) | **APARENT2 (Raw)** r (Top-1) | Δr vs. **AP2-Cal** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8730 (78.8%)** | 0.6701 (61.5%) | 0.7482 (66.6%) | 0.5594 (56.0%) | **`+0.2029`** |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9135 (83.6%)** | 0.6946 (62.3%) | 0.7753 (69.3%) | 0.5677 (54.4%) | **`+0.2189`** |
| **Tier 3: Standard APA QC** | 198 | **0.9161 (86.4%)** | 0.6636 (64.6%) | 0.7367 (71.2%) | 0.6188 (59.6%) | **`+0.2525`** |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.9186 (91.1%)** | 0.6746 (74.7%) | 0.7983 (84.8%) | 0.6985 (78.5%) | **`+0.2440`** |

<p align="center">
  <img src="docs/figures/benchmark_frozen_sota_and_perturbation.png" width="94%" alt="Frozen SOTA Comparison, CD4+ T-Cell 3'aQTL, and Bimodal RBP Perturbation">
</p>

### 2. Primary Human CD4+ T-Cell 3'aQTL Zero-Shot Benchmark (*Nature Communications* 2023)

Evaluated **strictly zero-shot** (no variant or QTL supervision during training) on **400 matched primary human CD4+ T-cell 3'aQTLs** (`CD4T-cells.cis_3aQTL_FDR0.05.txt.gz`, Li et al., *Nature Communications* 2023, `DOI: 10.1038/s41467-023-44191-1`; lifted `hg19 → hg38` with strict `hg38.2bit` reference allele verification; [`results/cd4_tcell_natcomm2023_3aqtl_head2head.csv`](results/cd4_tcell_natcomm2023_3aqtl_head2head.csv)), alongside cross-tissue validation on ROSMAP human brain single-nucleus 3'aQTLs (`n = 77`):

| Human 3'aQTL Benchmark (Zero-Shot) | Model | All Matched Sign Acc | All Matched Spearman ρ (p) | Top-Quartile Sign Acc (Binomial p) | Top-Quartile Spearman ρ (p) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Primary CD4+ T-Cells** (*Nat. Commun.* 2023, `n = 400`, TopQ `n = 100`) | **ImmunoASO (Ours)** | **54.0%** (216/400) | **`0.1511`** (`2.44e-03`) | **61.0%** (`61/100`, `1.76e-02`) | **`0.3578`** (`2.58e-04`) |
| **Primary CD4+ T-Cells** (*Nat. Commun.* 2023, `n = 400`, TopQ `n = 100`) | **APARENT2** (Official) | 47.5% (190/400) | `0.1392` (`5.28e-03`) | **61.0%** (`61/100`, `1.76e-02`) | `0.3457` (`4.27e-04`) |
| **ROSMAP Brain sc-3'aQTL** (`n = 77`, TopQ `n = 20`) | **ImmunoASO (Ours)** | 55.8% (43/77) | **`0.2873`** (`1.13e-02`) | **`80.0%`** (`16/20`, `5.91e-03`) | `0.5038` (`2.35e-02`) |
| **ROSMAP Brain sc-3'aQTL** (`n = 77`, TopQ `n = 20`) | **APARENT2** (Official) | **57.1%** (44/77) | `0.2808` (`1.34e-02`) | `75.0%` (`15/20`, `2.07e-02`) | **`0.5624`** (`9.86e-03`) |

### 3. Bimodal RBP Steric-Perturbation Validation (Zero-Leakage `chr20–22`)

Unlike pure 205-bp local PAS models, **ImmunoASO** captures opposing trans-factor APA polarity on unseen `chr20–22` 2-PAS loci:

| 20-nt Steric Masking Perturbation (`chr20–22` Zero-Leakage) | Canonical Biological Direction | Loci n | Directional Concordance | Mean ΔProx | Exact Binomial p |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Proximal `CSTF2` / DSE (`+8..+28 bp` downstream of pPAS)** | 3'UTR Lengthening (`ΔProx < 0`) | 79 | **89.9%** (`71/79`) | **`-0.1149`** | **`4.85e-14`** |
| **Distal `CFIm25` / `UGUA` (`-55..-35 bp` upstream of dPAS)** | 3'UTR Shortening (`ΔProx > 0`) | 21 | **85.7%** (`18/21`) | **`+0.0861`** | **`7.45e-04`** |

### 4. Architectural Component Ablation (`Human chr20–22`, Unfiltered `n = 641`)

| Model Variant | Pearson r | Spearman ρ | Top-1 Acc | 126-RBP AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **ImmunoASO (Full Multi-Omics Dual-Res)** | **0.8803** | **0.8256** | **80.5%** | **0.8670** |
| w/o GTEx v10 FiLM & GENCODE Splice/ARE Features | 0.8715 | 0.8095 | 80.7% | 0.8670 |
| w/o 1-bp Local Cis-Encoder & Competitive PAS Transformer | 0.8647 | 0.7878 | 80.8% | 0.8670 |
| w/o RNA Secondary-Structure Tracks (Hairpin + Turner ΔG) | 0.8598 | 0.7860 | 79.3% | 0.8665 |

---

## Rational Steric-Blocking ASO Candidate Prioritization & Thermodynamics

We performed 6-nt resolution *in silico* 20-nt steric-masking scans across proximal PAS windows of **15 verified pro-inflammatory autoimmune targets**—including **6 strictly held-out `chr20–22` zero-leakage genes** (`CD40`, `IFNAR1`, `IFNAR2`, `MAPK1`, `MAVS`, `RUNX1`)—while explicitly excluding anti-inflammatory / immune-checkpoint negative regulators (`ITCH`, `CBLB`, `FOXP1`) whose downregulation would exacerbate autoimmunity.

Candidates are ranked by **ImmunoASO** pPAS suppression (`ΔProx`), `TLR7/8/9` sequence motif avoidance, and net binding free energy ([`pipeline/optimize_aso_thermodynamics_v8.py`](pipeline/optimize_aso_thermodynamics_v8.py)):

$$
\Delta G_{\mathrm{net}} = \underbrace{\Delta G_{\mathrm{duplex}} + \Delta G_{\mathrm{open}} + \max\!\left(0,\; -\Delta G_{\mathrm{self}}\right)}_{\text{Native ViennaRNA (Turner 2004)}} \;+\; \underbrace{\Delta G_{\mathrm{MOE}}}_{\text{Empirical 2'-MOE correction}}
$$

Applying thermodynamic gates (`ΔG_self ≥ -3.5`, `ΔG_dimer ≥ -14.0`, `ΔG_net ≤ -22.0 kcal/mol`) retains **65/75 (86.7%)** candidates across the 15 pro-inflammatory targets and exports a prioritized experimental candidate panel ([`results/wetlab_top_order_sheet.csv`](results/wetlab_top_order_sheet.csv)).

<p align="center">
  <img src="docs/figures/aso_v8_thermodynamics_report.png" width="90%" alt="ViennaRNA Net Binding Thermodynamics Report">
</p>

### Prioritized Experimental Hypothesis Panel & Distal 3'UTR Regulatory Element Audit (`hg38`)

We directly audited the extended distal 3'UTR segment (`pPAS → dPAS`) on `hg38` for canonical destabilizing `AUUUA` (ARE) motifs and autoimmune-relevant miRNA 7-mer seeds (`miR-146a-5p`, `miR-155-5p`, `miR-21-5p`, `miR-181a-5p`, `miR-150-5p`):

| Candidate ID | Target (Split) | Disease Context & Caveat | Distal 3'UTR (`pPAS→dPAS`) | ΔProx (Imm) | ΔG_net (kcal/mol) | Motif Risk | Sequence (`5' → 3'`, 20-nt 2'-MOE/5mC) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`IASO-IFNAR1-01`** | **`IFNAR1`** (`chr21` ZL) | SLE Type-I IFN (anifrolumab axis; Tier-1) | `3,985 bp` (`5` ARE, `miR-150`) | `-0.356` | **`-31.28`** | **0.85** | `AAACGTTTGTCTCAACTCTT` |
| **`IASO-IFNAR2-01`** | **`IFNAR2`** (`chr21` ZL) | SLE Type-I IFN receptor (Tier-1) | `2,964 bp` (`4` ARE, `miR-150`) | `-0.281` | **`-38.20`** | **0.95** | `AAGAGAGAGAGAGTCCGTAT` |
| **`IASO-CD40-01`** | **`CD40`** (`chr20` ZL) | SLE/RA B-cell co-stimulation (Tier-1) | `891 bp` (`1` ARE) | `-0.311` | **`-34.16`** | **0.98** | `ATTTAGCCAGTCTCCTGCTG` |
| **`IASO-MAPK1-01`** | **`MAPK1`** (`chr22` ZL) | **RA** synovial/macrophage only (SLE T-cell ERK is hypoactive) | `3,890 bp` (`10` ARE, `miR-21/181a`) | `-0.308` | **`-35.91`** | **1.00** | `CCAGAGGAAAGCAACACTGA` |
| **`IASO-IKZF1-01`** | **`IKZF1`** (GWAS Hub) | SLE plasmablast/IFN (iberdomide precedent; germline LoF is pathogenic) | `3,538 bp` (`8` ARE, `miR-146a`) | **`-0.469`** | **`-31.85`** | **0.94** | `CAGAGTATTCGTTGCATTTA` |
| `IASO-CTRL-TLR78POS` | `MAVS` | High-risk `TLR7/8` positive safety control | — | `-0.299` | `-23.30` | `0.18` | `GGGTTTTTATTTTTATTTTT` |
| `IASO-CTRL-SCRAMBLE` | Non-Target | Non-targeting scrambled 2'-MOE control | — | `0.000` | `-41.52` | **1.00** | `CACCATCAACCACCAACTCA` |

---

## Scientific Scope & Limitations

1. **Computational Prioritization vs. Wet-Lab Validation**: This repository provides a computational APA oracle and *in silico* ASO candidate ranking pipeline. Experimental validation (e.g., 3'RACE / RT-qPCR for PAU shift, Western blot for protein-level modulation, and IFN-α safety assays) is required prior to therapeutic translation. Moreover, 3'UTR lengthening lowers steady-state protein abundance primarily in genes harboring functional distal ARE or miRNA destabilizing elements (e.g., `IFNAR1`, `IFNAR2`, `MAPK1`, `IKZF1`) rather than universally.
2. **Decoupling of Gapmer Chemistry Models**: An auxiliary Graph Transformer benchmarked on `ASO Atlas 2.0` (`results/aso_atlas_chemgt_summary.json`, `r = 0.5162` on unseen Gapmer targets) is **intentionally decoupled** from steric-blocking ASO ranking because `ASO Atlas 2.0` predominantly contains RNase H1-recruiting Gapmers, making full-2'-MOE steric-blocking ASOs out-of-distribution (OOD).
3. **Thermodynamic & Kinetic Approximations**: `ViennaRNA` computes native RNA–RNA energies (Turner 2004); the 2'-MOE/5mC affinity term (`ΔG_MOE = -0.30 kcal/mol/nt`) is an empirical literature correction added separately. *In silico* sequence masking approximates cis-element importance and does not explicitly simulate ASO duplex-induced secondary-structure remodeling or co-transcriptional CPSF/CstF competition kinetics.
4. **Delivery & Backbone Pharmacology**: Filtering `GU/UGU` and `CpG` motifs lowers sequence-dependent `TLR7/8/9` risk, whereas full-phosphorothioate (PS) backbones retain non-specific protein-binding and complement risks. Naked PS-ASOs also exhibit low free-uptake (gymnosis) efficiency in primary B/T lymphocytes and modest nuclear enrichment, necessitating targeted delivery strategies in downstream wet-lab studies.
5. **Tissue Conditioning Context**: GTEx v10 `gene_median_tpm.gct.gz` provides 68 tissue/sub-tissue columns (including `Whole Blood`, `Spleen`, and `Cells - EBV-transformed lymphocytes`), representing baseline immune-enriched expression rather than patient-activated SLE/RA lymphocyte states; conditioning on primary immune single-cell atlases (e.g., DICE, ImmuNexUT, or SLE PBMC scRNA-seq) is a direct future extension.

---

## Installation & Reproducibility

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO
pip install -r requirements.txt
pip install -e .
```

```bash
# 1. Train ImmunoASO (strict zero-leakage chr1-17 train / chr20-22 test)
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v8_multiomics_gtex.py

# 2. Run Frozen SOTA (APARENT2 Calibrated) + CD4+ T-Cell 3'aQTL + RBP Perturbation Benchmark
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_frozen_sota_and_perturbation.py

# 3. Run Autoimmune Steric-Blocking ASO Scan & ViennaRNA Thermodynamic Filtering
IMMUNOASO_ROOT=$(pwd) python pipeline/design_autoimmune_aso_v8.py
python pipeline/optimize_aso_thermodynamics_v8.py
```

---

## Key References

- Leung M.K.K., Delong A. & Frey B.J. Inference of the human polyadenylation code. *Bioinformatics* (2018).
- Linder J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* (2022).
- Li L. et al. Immune-response 3'UTR alternative polyadenylation quantitative trait loci contribute to variation in human complex traits and diseases. *Nature Communications* 14, 8347 (2023).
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
