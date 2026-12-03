<div align="center">

# ImmunoASO

**Dual-Resolution Multi-Omics APA Oracle & Rational Steric-Blocking ASO Candidate Prioritization Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_2--PAS_r-0.9186_(vs_AP2+Mot_0.8273_%7C_Borzoi_0.6286)-1B7A6E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![CD4+ T-Cell 3'aQTL](https://img.shields.io/badge/NatCommun_2023_CD4_3'aQTL_Prox_ρ-0.3779_(TopQ)-6B4C9A.svg)](#2-primary-human-cd4-t-cell-3aqtl-zero-shot-benchmark-nature-communications-2023)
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

**ImmunoASO** is an interpretable computational framework for context-aware alternative polyadenylation (APA) prediction and *in silico* prioritization of nuclear steric-blocking antisense oligonucleotide (2'-MOE / 5mC / PS ASO) candidates targeting pro-inflammatory autoimmune 3'UTR regulatory axes.

- **Dual-Resolution Multi-Omics APA Oracle**: Combines a 16-kb global `U-Net + 8-Layer Transformer` (8-bp resolution, 44M parameters, co-trained on 126 ENCODE eCLIP RBPs, `AUROC = 0.8670`) with a 1-bp dilated convolutional cis-encoder (256-bp PAS crop, `GroupNorm`), **GTEx v10 FiLM conditioning** (`gene_median_tpm.gct.gz`: 68 tissue/sub-tissue columns + 3 summary statistics = 71 dims, 58,988 genes), GENCODE v46 TES/3'SS splice-coupling, 3'UTR AU-rich element (ARE) features, and a **3-layer Competitive PAS Site Transformer**.
- **Head-to-Head Gain Over Calibrated `APARENT2` & Strand-Specific Untransformed `Borzoi` (`Human chr20–22`)**: On strictly held-out `Human chr20–22` loci, **ImmunoASO** (`r = 0.9186`, `Top-1 = 91.1%` on clean 2-PAS loci; `r = 0.9312` even with all GENCODE/GTEx inputs zeroed at inference) outperforms feature-matched **`APARENT2 + Motif (CSE-70 Calibrated)`** (`r = 0.8273`, `Top-1 = 84.8%`), **`PAS Motif + Softmax-KL`** (`r = 0.7990`), **`APARENT2 (CSE-70 Raw)`** (`r = 0.6901`), and official 524-kb **`Borzoi`** (`targets_human.txt` strand-matched ENCODE RNA-seq with official untransform: `r = 0.6286`, `Top-1 = 72.2%`).
- **Transparent Zero-Shot 3'aQTL Evaluation**: Stratified by distance to PAS on primary human CD4+ T-cell 3'aQTLs (Li et al., *Nature Communications* 2023) with paired McNemar testing—showing parity with `APARENT2` inside the shared 205-bp window (`≤90 bp`, McNemar `p = 0.349`) and openly reporting LD-diluted distal 3'aQTL limitations (`150–2,000 bp`).

---

## Frozen Benchmarks Against SOTA

All numbers below are frozen from [`eval/benchmark_complete_audit_5items.py`](eval/benchmark_complete_audit_5items.py) → [`results/audit_5items_summary.json`](results/audit_5items_summary.json) on strictly held-out **`Human chr20–22`** (`chr1–17` train, `chr18–19` val, `chr20–22` blind test).

### 1. Frozen Head-to-Head Comparison Against SOTA (Zero-Leakage `Human chr20–22`)

For **APARENT2** (`johli/aparent-resnet`), every PAS window is aligned with its strongest canonical hexamer (`AATAAA` / 11 variants) at index 70 (hexamer detected in 71.1% of PASs; cleavage site median index `90.0`, IQR `90.0–94.0`). **`APARENT2 + Motif (Calibrated)`** fits a Softmax-KL competitive head on `chr1–17` using `APARENT2` log-odds plus the exact same positional/motif features as **`PAS Motif + Softmax-KL`**. **Borzoi** (`johahi/borzoi-replicate-0`, 524-kb) is evaluated zero-shot on Tier-4 clean 2-PAS loci via standard distal/proximal 3'UTR RNA-seq coverage ratio:

| Evaluation Tier (`Human chr20–22`) | Loci n | **ImmunoASO (Ours, 7-TTA)** r (Top-1) | **APARENT2 + Motif (CSE-70 Cal.)** r (Top-1) | **PAS Motif + Softmax-KL** r (Top-1) | **APARENT2 (CSE-70 Raw)** r (Top-1) | **Borzoi (524-kb Zero-Shot)** r (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8730 (78.8%)** | 0.7701 (68.5%) | 0.7485 (66.6%) | 0.5584 (56.0%) | — |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9135 (83.6%)** | 0.7970 (69.6%) | 0.7756 (69.3%) | 0.5639 (53.9%) | — |
| **Tier 3: Standard APA QC** | 198 | **0.9161 (86.4%)** | 0.7719 (71.2%) | 0.7366 (71.2%) | 0.6105 (58.6%) | — |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.9186 (91.1%)** | 0.8273 (84.8%) | 0.7990 (84.8%) | 0.6901 (77.2%) | 0.6286 (72.2%) |

*(Under exact CSE-70 alignment and matched features, `APARENT2 + Motif (Calibrated)` strictly outperforms `PAS Motif + Softmax-KL` across all 4 tiers, while **ImmunoASO** leads `APARENT2 + Motif (Calibrated)` by `+0.0913` to `+0.1442` Pearson `r` and strand-matched untransformed `Borzoi` by `+0.2900` Pearson `r`. Unstranded GTEx 87-tissue `Borzoi` tracks yield `r = 0.4141`, `Top-1 = 64.6%`; full details in [`results/rigorous_3tests_summary.json`](results/rigorous_3tests_summary.json).)*

### 2. Primary Human CD4+ T-Cell 3'aQTL Zero-Shot Benchmark (*Nature Communications* 2023)

Evaluated **strictly zero-shot** on primary human CD4+ T-cell 3'aQTLs (`CD4T-cells.cis_3aQTL_FDR0.05.txt.gz`, Li et al., *Nature Communications* 2023, `DOI: 10.1038/s41467-023-44191-1`; `hg19 → hg38` liftover + `hg38.2bit` allele check), stratified explicitly into the **shared proximal 205-bp window (`≤ 90 bp`)** versus **distal un-fine-mapped variants (`150–2,000 bp`)**:

| Distance Stratum (CD4+ T-Cell 3'aQTL) | Model | Non-Zero n / Total | All Sign Acc (Binom p) | All Spearman ρ (p) | Top-Quartile (`n = 88`) Sign Acc (p) | Top-Quartile Spearman ρ (p) | Paired McNemar p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared Proximal (`≤ 90 bp`)** | **ImmunoASO (Ours)** | 350 / 350 | **54.9%** (`3.88e-02`) | `0.1639` (`2.10e-03`) | `59.1%` (`5.46e-02`) | `0.3779` (`2.84e-04`) | `0.349` (tied) |
| **Shared Proximal (`≤ 90 bp`)** | **APARENT2 (CSE-70)** | 316 / 350 | 51.4% (`3.15e-01`) | **`0.1700`** (`1.41e-03`) | **`67.0%`** (`9.12e-04`) | **`0.3851`** (`2.12e-04`) | `0.349` (tied) |
| **Distal (`150–2,000 bp`, LD-diluted)** | **ImmunoASO (Ours)** | 305 / 350 | 43.1% (`0.996`) | `0.0715` (`0.182`, n.s.) | `46.6%` (`0.772`) | `0.0732` (`0.498`, n.s.) | — |
| **Distal (`150–2,000 bp`, LD-diluted)** | **APARENT2 (CSE-70)** | 0 / 350 | N/A (out of window) | N/A | N/A | N/A | — |

*(Honest interpretation: inside the shared 205-bp local cis-window, **ImmunoASO** and **APARENT2** are statistically tied overall (`McNemar p = 0.349`), with **APARENT2** slightly higher on Top-Quartile proximal variants (`67.0%` vs. `59.1%`). On un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`), **APARENT2** outputs zero due to its 205-bp receptive field, while **ImmunoASO** produces non-zero predictions that do not reach statistical significance (`ρ = 0.0715`, `p = 0.182`), reflecting heavy LD-proxy dilution in non-fine-mapped QTL summary statistics.)*

### 3. Annotation-Zeroing Leakage Audit & Cis-Element Interpretability Check (`chr20–22`)

To verify that **ImmunoASO** does not rely on GENCODE annotation shortcuts (`x[4:7]` exon/CDS/UTR masks or `site_omics[0:4]` GENCODE TES counts), we zeroed out these features directly at inference time on `Human chr20–22` ([`eval/benchmark_rigorous_3tests.py`](eval/benchmark_rigorous_3tests.py) → [`results/rigorous_3tests_summary.json`](results/rigorous_3tests_summary.json)):

| Inference-Time Feature Zeroing (`Human chr20–22`, Single-Shift) | Tier 1 All (`n = 641`) r (Top-1) | Tier 3 Std QC (`n = 198`) r (Top-1) | Tier 4 Clean 2-PAS (`n = 79`) r (Top-1) |
| :--- | :---: | :---: | :---: |
| **Full `ImmunoASO`** | **0.8801 (80.8%)** | **0.9201 (88.4%)** | 0.9283 (94.9%) |
| **Zero GENCODE TES Counts Only** (`site_omics[0:4] = 0`) | 0.8775 (80.5%) | 0.9158 (86.4%) | 0.9312 (93.7%) |
| **Zero GENCODE Masks Only** (`x[4:7] = 0`) | 0.8426 (77.4%) | 0.8802 (84.3%) | **0.9349 (96.2%)** |
| **Zero BOTH GENCODE Masks & TES** (`x[4:7] = 0`, `TES = 0`) | 0.8379 (78.0%) | 0.8763 (82.8%) | 0.9345 (**97.5%**) |
| **Zero ALL GENCODE + GTEx** (Pure Sequence + PhastCons + RNA Struct) | 0.8358 (77.5%) | 0.8739 (84.3%) | 0.9312 (**97.5%**) |

*(Zeroing GENCODE TES counts causes only a `-0.0026` change on All-641; zeroing ALL GENCODE masks, TES counts, and GTEx simultaneously still preserves `r = 0.8358` unfiltered, `0.8739` Std-QC, and `0.9312` (`97.5%` Top-1) on clean 2-PAS loci—confirming performance is driven by sequence, RNA structure, and 126-RBP representations rather than annotation leakage. On cis-element interpretability sanity checks, **ImmunoASO** achieves `89.9%` on proximal DSE masking and `85.7%` on distal `UGUA` masking, while **APARENT2** reaches `95.2%` (`20/21`) when exact `TGTA` motifs are knocked out to neutral `NNNN`—demonstrating that both models learn canonical PAS cis-grammar, whereas `ImmunoASO`'s primary advantage lies in multi-PAS locus-level context.)*

### 4. Architectural Component Ablation (`Human chr20–22`, Unfiltered `n = 641`)

| Model Variant | Pearson r | Spearman ρ | Top-1 Acc | 126-RBP AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **ImmunoASO (Full Multi-Omics Dual-Res)** | **0.8803** | **0.8256** | **80.5%** | **0.8670** |
| w/o GTEx v10 FiLM & GENCODE Splice/ARE Features | 0.8715 | 0.8095 | 80.7% | 0.8670 |
| w/o 1-bp Local Cis-Encoder & Competitive PAS Transformer | 0.8647 | 0.7878 | 80.8% | 0.8670 |
| w/o RNA Secondary-Structure Tracks (Hairpin + Turner ΔG) | 0.8598 | 0.7860 | 79.3% | 0.8665 |

---

## Rational Steric-Blocking ASO Candidate Prioritization & Thermodynamics

We performed 6-nt resolution *in silico* 20-nt steric-masking scans across proximal PAS windows of **15 verified pro-inflammatory autoimmune targets**—including **6 strictly held-out `chr20–22` zero-leakage genes** (`CD40`, `IFNAR1`, `IFNAR2`, `MAPK1`, `MAVS`, `RUNX1`)—while explicitly excluding anti-inflammatory / immune-checkpoint negative regulators (`ITCH`, `CBLB`, `FOXP1`). Candidates are ranked by **ImmunoASO** pPAS suppression (`ΔProx`), `TLR7/8/9` sequence motif avoidance, and net binding free energy ([`pipeline/optimize_aso_thermodynamics_v8.py`](pipeline/optimize_aso_thermodynamics_v8.py)):

$$
\Delta G_{\mathrm{net}} = \underbrace{\Delta G_{\mathrm{duplex}} + \Delta G_{\mathrm{open}} + \max\!\left(0,\; -\Delta G_{\mathrm{self}}\right)}_{\text{Native ViennaRNA (Turner 2004)}} \;+\; \underbrace{\Delta G_{\mathrm{MOE}}}_{\text{Empirical 2'-MOE correction}}
$$

Applying thermodynamic gates (`ΔG_self ≥ -3.5`, `ΔG_dimer ≥ -14.0`, `ΔG_net ≤ -22.0 kcal/mol`) retains **65/75 (86.7%)** candidates and exports a prioritized experimental candidate panel ([`results/wetlab_top_order_sheet.csv`](results/wetlab_top_order_sheet.csv)).

### Prioritized Experimental Hypothesis Panel, Distal 3'UTR Audit & Primary Human Immune PDUI

Measured primary donor PDUI values are extracted directly from Li et al. (*Nat. Commun.* 2023) primary human naive B cells (`n = 88`), naive CD4+ T cells (`n = 88`), and anti-CD3/CD28-stimulated CD4+ T cells (`n = 89`):

| Candidate ID | Target (Split) | Disease Context & Primary Immune PDUI Audit | Distal 3'UTR (`pPAS→dPAS`) | ΔProx (Imm) | ΔG_net (kcal/mol) | Motif Risk | Sequence (`5' → 3'`, 20-nt 2'-MOE/5mC) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`IASO-IFNAR1-01`** | **`IFNAR1`** (`chr21` ZL) | SLE Type-I IFN (anifrolumab axis). Constitutively proximal-dominant in B cells (`PDUI = 0.282`); T-cell stim `0.289 → 0.348` | `3,985 bp` (`5` ARE, `miR-150`) | `-0.356` | **`-31.28`** | **0.85** | `AAACGTTTGTCTCAACTCTT` |
| **`IASO-IFNAR2-01`** | **`IFNAR2`** (`chr21` ZL) | SLE Type-I IFN receptor. Constitutively proximal-dominant in B cells (`PDUI = 0.303`); T-cell stim `0.333 → 0.427` | `2,964 bp` (`4` ARE, `miR-150`) | `-0.281` | **`-38.20`** | **0.95** | `AAGAGAGAGAGAGTCCGTAT` |
| **`IASO-IKZF1-01`** | **`IKZF1`** (GWAS Hub) | SLE plasmablast/IFN (iberdomide precedent; germline LoF pathogenic). Strong T-cell stim shortening (`0.528 → 0.201`, `Δ = -0.327`) | `3,538 bp` (`8` ARE, `miR-146a`) | **`-0.469`** | **`-31.85`** | **0.94** | `CAGAGTATTCGTTGCATTTA` |
| **`IASO-CD40-01`** | **`CD40`** (`chr20` ZL) | SLE/RA B-cell co-stimulation (`CD4+ T PDUI = 0.526 ± 0.148`). Note: shorter distal UTR (`1` ARE) — weaker destabilization evidence | `891 bp` (`1` ARE) | `-0.311` | **`-34.16`** | **0.98** | `ATTTAGCCAGTCTCCTGCTG` |
| **`IASO-MAPK1-01`** | **`MAPK1`** (`chr22` ZL) | **RA** synovial/macrophage only (SLE T-cell ERK is hypoactive; T-cell stim `0.370 → 0.378`) | `3,890 bp` (`10` ARE, `miR-21/181a`) | `-0.308` | **`-35.91`** | **1.00** | `CCAGAGGAAAGCAACACTGA` |
| `IASO-CTRL-TLR78POS` | `MAVS` | High-risk `TLR7/8` positive safety control | — | `-0.299` | `-23.30` | `0.18` | `GGGTTTTTATTTTTATTTTT` |
| `IASO-CTRL-SCRAMBLE` | Non-Target | Non-targeting scrambled 2'-MOE control | — | `0.000` | `-41.52` | **1.00** | `CACCATCAACCACCAACTCA` |

---

## Scientific Scope & Limitations

1. **Computational Prioritization vs. External Experimental Validation**: This repository provides a computational APA oracle and *in silico* ASO candidate ranking pipeline. External experimental validation—both wet-lab ASO testing (3'RACE/RT-qPCR, Western blot, IFN-α safety) and benchmarking against experimental ENCODE RBP-knockdown (`CSTF2`, `NUDT21`, `CPSF6`) APA datasets—remains necessary prior to therapeutic claims.
2. **Variant-Level vs. Locus-Level Performance**: While **ImmunoASO** substantially outperforms `APARENT2 + Motif (Calibrated)` (`+0.09` to `+0.14` r) and zero-shot `Borzoi` (`+0.29` r) on multi-PAS endogenous human gene loci (`chr20–22`), on isolated proximal single-SNP 3'aQTLs (`≤90 bp`) it is statistically tied with `APARENT2` (`McNemar p = 0.349`), and on un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`) LD dilution prevents significant directional prediction (`ρ = 0.0715`, `p = 0.182`).
3. **Decoupling of Gapmer Chemistry Models**: An auxiliary Graph Transformer benchmarked on `ASO Atlas 2.0` (`results/aso_atlas_chemgt_summary.json`, `r = 0.5162` on unseen Gapmer targets) is **intentionally decoupled** from steric-blocking ASO ranking because `ASO Atlas 2.0` predominantly contains RNase H1-recruiting Gapmers, making full-2'-MOE steric-blocking ASOs out-of-distribution (OOD).
4. **Thermodynamic, Kinetic & Delivery Approximations**: `ViennaRNA` computes native RNA–RNA energies (Turner 2004); `ΔG_MOE = -0.30 kcal/mol/nt` is an empirical literature correction. *In silico* sequence masking does not explicitly model ASO duplex-induced secondary-structure remodeling or co-transcriptional CPSF/CstF competition kinetics. Full-PS backbones retain non-specific protein-binding/complement risks, and naked PS-ASOs exhibit low free-uptake (gymnosis) efficiency in primary B/T lymphocytes.
5. **Tissue Conditioning Context**: GTEx v10 `gene_median_tpm.gct.gz` provides 68 tissue/sub-tissue columns (including `Whole Blood`, `Spleen`, and `Cells - EBV-transformed lymphocytes`), representing baseline immune-enriched expression rather than patient-activated SLE/RA lymphocyte states.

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

# 2. Run Complete 5-Item Audit (CSE-70 APARENT2 Calibrated, Stratified CD4+ 3'aQTL, Borzoi 524-kb)
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_complete_audit_5items.py

# 3. Run Autoimmune Steric-Blocking ASO Scan & ViennaRNA Thermodynamic Filtering
IMMUNOASO_ROOT=$(pwd) python pipeline/design_autoimmune_aso_v8.py
python pipeline/optimize_aso_thermodynamics_v8.py
```

---

## Key References

- Leung M.K.K., Delong A. & Frey B.J. Inference of the human polyadenylation code. *Bioinformatics* (2018).
- Linder J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* (2022).
- Linder J. et al. Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics* (2025).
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
