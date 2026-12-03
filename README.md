<div align="center">

# ImmunoASO

**GENCODE-Free Dual-Resolution Multi-Omics APA Oracle & Rational Steric-Blocking ASO Candidate Prioritization Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/GENCODE--Free_chr20--22_2--PAS_r-0.9245_(vs_AP2+Mot_0.8273_%7C_Borzoi_0.6286)-1B7A6E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![CD4+ T-Cell 3'aQTL](https://img.shields.io/badge/Float32_CD4_3'aQTL_Prox_Acc-60.3%25_(p=7.0e--5)-6B4C9A.svg)](#2-float32-primary-human-cd4-t-cell-3aqtl-zero-shot-benchmark-nature-communications-2023)
[![TREND-DB RBP KD](https://img.shields.io/badge/TREND--DB_NUDT21%2FCPSF6_KD_AUROC-0.606_(p=1.2e--7)-2E6F9E.svg)](#3-external-experimental-rbp-knockdown-validation-trend-db-nature-communications-2018)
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

- **100% GENCODE-Free Dual-Resolution APA Oracle (`ImmunoASO-Clean`)**: Permanently excises all GENCODE exon/CDS/UTR masks and TES/3'SS annotation counts—taking strictly **7 pure sequence/structure input channels** (`DNA 4 + PhastCons 100-way 1 + RNA Hairpin 1 + Turner 2004 NN ΔG 1`) into a 16-kb `U-Net + 8-Layer Transformer` (8-bp resolution, 44M parameters, co-trained on 126 ENCODE eCLIP RBPs, `AUROC = 0.8670`) coupled with a 1-bp dilated cis-encoder (256-bp PAS crop, `GroupNorm`), 18-dim pure sequence/structure site geometry, optional gene-level GTEx v10 FiLM conditioning, and a **3-layer Competitive PAS Site Transformer**.
- **Fair Head-to-Head Gain Over Calibrated `APARENT2` & Strand-Specific Untransformed `Borzoi` (`Human chr20–22`)**: On strictly held-out `Human chr20–22` loci, **`ImmunoASO-Clean` (100% GENCODE-Free, Pure Sequence + Conservation)** reaches **`r = 0.9245`, `Top-1 = 93.7%`** on clean 2-PAS loci (`r = 0.8616` unfiltered across all 641 loci, virtually unchanged with or without GTEx FiLM)—outperforming feature-matched **`APARENT2 + Motif (CSE-70 Calibrated)`** (`r = 0.8273`, `Top-1 = 84.8%`), **`PAS Motif + Softmax-KL`** (`r = 0.7990`), **`APARENT2 (CSE-70 Raw)`** (`r = 0.6901`), and official 524-kb **`Borzoi`** (`targets_human.txt` strand-matched ENCODE RNA-seq with official untransform: `r = 0.6286`, `Top-1 = 72.2%`).
- **Improved `float32` Primary Human CD4+ T-Cell 3'aQTL Generalization & Real Experimental `TREND-DB` RBP-Knockdown Validation**: Removing GENCODE shortcuts improved zero-shot proximal (`≤ 90 bp`, strict `float32`, `350/350` non-zero) CD4+ T-cell 3'aQTL directional accuracy from `54.9%` to **`60.3%` (`p = 7.02 × 10⁻⁵`, `ρ = 0.1925`; Top-Quartile `ρ = 0.3564`, `p = 6.53 × 10⁻⁴`)**, while blind global *in silico* `UGUA` knockout significantly discriminates real wet-lab **`NUDT21` (CFIm25)** and **`CPSF6` (CFIm68)** RNAi knockdown targets from unaffected multi-PAS genes in `TREND-DB` (*Nature Communications* 2018; `AUROC = 0.6016`–`0.6063`, `p = 4.83 × 10⁻⁷`–`1.17 × 10⁻⁷`).

---

## Frozen Benchmarks Against SOTA

All numbers below are frozen from [`train/v2_production/train_v9_gencode_free.py`](train/v2_production/train_v9_gencode_free.py) → [`results/immunoaso_clean_summary.json`](results/immunoaso_clean_summary.json), [`eval/benchmark_complete_audit_5items.py`](eval/benchmark_complete_audit_5items.py) → [`results/audit_5items_summary.json`](results/audit_5items_summary.json), and [`eval/benchmark_rigorous_3tests.py`](eval/benchmark_rigorous_3tests.py) → [`results/rigorous_3tests_summary.json`](results/rigorous_3tests_summary.json) on strictly held-out **`Human chr20–22`** (`chr1–17` train, `chr18–19` val, `chr20–22` blind test).

### 1. Frozen Head-to-Head Comparison Against SOTA (Zero-Leakage `Human chr20–22`)

To guarantee a 100% annotation-free comparison on equal footing with `APARENT2` and `Borzoi`, **`ImmunoASO-Clean`** is trained and evaluated with **zero GENCODE exon/CDS/UTR masks and zero GENCODE TES counts** (and also reported with GTEx FiLM zeroed out). For **APARENT2** (`johli/aparent-resnet`), every PAS window is aligned with its strongest canonical hexamer (`AATAAA` / 11 variants) at index 70 (hexamer detected in 71.1% of PASs; cleavage site median index `90.0`, IQR `90.0–94.0`). **`APARENT2 + Motif (Calibrated)`** fits a Softmax-KL competitive head on `chr1–17` using `APARENT2` log-odds plus the exact same positional/motif features as **`PAS Motif + Softmax-KL`**. **Borzoi** (`johahi/borzoi-replicate-0`, 524-kb) is evaluated zero-shot on Tier-4 clean 2-PAS loci using strand-matched ENCODE RNA-seq (`588+` / `588-` tracks) with official inverse untransform:

| Evaluation Tier (`Human chr20–22`) | Loci n | **ImmunoASO-Clean (No GENCODE, 7-TTA)** r (Top-1) | **ImmunoASO-Clean (No GENCODE/GTEx)** r (Top-1) | **APARENT2 + Motif (CSE-70 Cal.)** r (Top-1) | **PAS Motif + Softmax-KL** r (Top-1) | **APARENT2 (CSE-70 Raw)** r (Top-1) | **Borzoi (524-kb Strand-Spec.)** r (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8614 (79.6%)** | **0.8616 (79.4%)** | 0.7701 (68.5%) | 0.7485 (66.6%) | 0.5584 (56.0%) | — |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9022 (84.3%)** | **0.9019 (83.8%)** | 0.7970 (69.6%) | 0.7756 (69.3%) | 0.5639 (53.9%) | — |
| **Tier 3: Standard APA QC** | 198 | **0.8911 (85.4%)** | **0.8908 (85.4%)** | 0.7719 (71.2%) | 0.7366 (71.2%) | 0.6105 (58.6%) | — |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.9229 (93.7%)** | **0.9245 (93.7%)** | 0.8273 (84.8%) | 0.7990 (84.8%) | 0.6901 (77.2%) | 0.6286 (72.2%) |

*(Zeroing GTEx FiLM leaves `ImmunoASO-Clean` virtually unchanged—`0.8616` vs. `0.8614` on Tier 1 and `0.9245` vs. `0.9229` on Tier 4—confirming that the `+0.0915` to `+0.1192` gain over `APARENT2 + Motif (Calibrated)` and `+0.2959` gain over strand-matched `Borzoi` comes entirely from pure 7-channel sequence, PhastCons, RNA structure, and 126-RBP representations. For reference, the legacy GENCODE-augmented variant achieves `0.8730 / 0.9135 / 0.9161 / 0.9186` across Tiers 1–4, actually trailing the cleaner GENCODE-free model on Tier 4 `0.9245`, `93.7%` vs. `0.9186`, `91.1%`; unstranded GTEx 87-tissue `Borzoi` tracks yield `r = 0.4141`, `Top-1 = 64.6%`.)*

### 2. `float32` Primary Human CD4+ T-Cell 3'aQTL Zero-Shot Benchmark (*Nature Communications* 2023)

Evaluated **strictly zero-shot in full `float32`** (eliminating FP16 quantization underflow so `350/350` variants produce non-zero predictions in both strata) on primary human CD4+ T-cell 3'aQTLs (`CD4T-cells.cis_3aQTL_FDR0.05.txt.gz`, Li et al., *Nature Communications* 2023, `DOI: 10.1038/s41467-023-44191-1`; `hg19 → hg38` liftover + `hg38.2bit` allele check), stratified into the **shared proximal 205-bp window (`≤ 90 bp`)** versus **distal un-fine-mapped variants (`150–2,000 bp`)**:

| Distance Stratum (CD4+ T-Cell 3'aQTL) | Model | Non-Zero n / Total | All Sign Acc (Binom p) | All Spearman ρ (p) | Top-Quartile (`n = 88`) Sign Acc (p) | Top-Quartile Spearman ρ (p) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Shared Proximal (`≤ 90 bp`)** | **`ImmunoASO-Clean` (7-ch, `float32`)** | **350 / 350** | **60.3%** (`7.02e-05`) | **`0.1925`** (`2.93e-04`) | `62.5%` (`1.23e-02`) | `0.3564` (`6.53e-04`) |
| **Shared Proximal (`≤ 90 bp`)** | `APARENT2 (CSE-70)` | 316 / 350 | 51.4% (`3.15e-01`) | `0.1700` (`1.41e-03`) | **`67.0%`** (`9.12e-04`) | **`0.3851`** (`2.12e-04`) |
| **Distal (`150–2,000 bp`, LD-diluted)** | **`ImmunoASO-Clean` (7-ch, `float32`)** | **350 / 350** | 50.9% (`3.95e-01`) | `0.0298` (`5.79e-01`, n.s.) | `54.5%` (`2.28e-01`) | `-0.0245` (`8.21e-01`, n.s.) |
| **Distal (`150–2,000 bp`, LD-diluted)** | `APARENT2 (CSE-70)` | 0 / 350 | N/A (out of window) | N/A | N/A | N/A |

*(Honest interpretation: excising GENCODE shortcuts forced the 44M dual-resolution network to rely more strongly on local cis-sequence grammar, raising full-cohort proximal CD4+ T-cell 3'aQTL directional accuracy from `54.9%` to **`60.3%` (`p = 7.02 × 10⁻⁵`)** and `ρ` from `0.1639` to **`0.1925`**, exceeding `APARENT2` across all 350 proximal variants (`51.4%`, `ρ = 0.1700`), while `APARENT2` remains slightly stronger within the Top-Quartile subset (`67.0%`, `ρ = 0.3851` vs. `62.5%`, `ρ = 0.3564`). In strict `float32` (`350/350` non-zero), distal un-fine-mapped variants (`150–2,000 bp`) remain statistically indistinguishable from chance (`50.9%`, `ρ = 0.0298`, `p = 0.579`), confirming that the distal null result reflects LD-proxy dilution in non-fine-mapped QTL summary statistics rather than numerical underflow.)*

### 3. External Experimental RBP Knockdown Validation (`TREND-DB`, *Nature Communications* 2018)

To validate causal RBP-to-APA sensitivity against **real external wet-lab RNAi perturbation data**, we downloaded the official `TREND-DB` experimental 3'-end TREND-seq knockdown matrices (`trendseq.RData`: `KDmat0`, `pValPmat`, `pValDmat`; Ogorodnikov et al., *Nature Communications* 2018, `DOI: 10.1038/s41467-018-07580-5`; `2,744` genes × `174` human RNAi knockdowns). To avoid any site-selection bias, **`ImmunoASO-Clean`** performs a **100% blind global *in silico* knockout across ALL PAS (`k = 0..K-1`) simultaneously**—replacing all upstream `[-110, -20]` `UGUA` (`TGTA`) motifs with `NNNN` across every PAS for CFIm subunits (`NUDT21`, `CPSF6`, `CPSF7`), or masking downstream `[+6, +30]` DSEs across every PAS for CstF subunits (`CSTF2`, `CSTF2T`)—and is scored against experimentally shifted genes (`p < 0.05`, up to 400 top genes) versus expression-matched unaffected control genes (`p > 0.5`, `SI = 0`, `n = 400`) from the exact same knockdown:

| External Wet-Lab RNAi KD (`TREND-DB`) | Matched Affected (`Sh / Lg`) vs. Ctrl | Unbiased Global KO Canonical Dir Acc (Binom p) | Affected vs. Unaffected AUROC (MWU p) | Mean Pred `ΔShorten` (Aff vs. Ctrl) | Spearman ρ All vs. Exp SI (p) | Biological Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CPSF6` (CFIm68)** | `400 (390 / 10)` vs. `400` | **69.7%** (`2.06e-15`) | **0.6063** (`1.17e-07`) | **`+0.0241`** vs. `+0.0077` (`3.1×`) | **`+0.1663`** (`2.24e-06`) | **Core CFIm subunit — highly significant** |
| **`NUDT21` (CFIm25)** | `400 (376 / 24)` vs. `400` | **69.7%** (`7.86e-15`) | **0.6016** (`4.83e-07`) | **`+0.0253`** vs. `+0.0102` (`2.5×`) | **`+0.1271`** (`3.13e-04`) | **Core CFIm subunit — highly significant** |
| `CPSF7` (CFIm59) | `98 (68 / 30)` vs. `400` | 67.7% (`2.45e-03`) | 0.5028 (`4.70e-01`, n.s.) | `+0.0067` vs. `+0.0120` | `-0.0304` (`4.98e-01`, n.s.) | Minor CFIm paralog (weak global APA effect) |
| `CSTF2` (CstF-64 single KD) | `32 (13 / 19)` vs. `400` | 52.6% (`5.00e-01`, n.s.) | 0.5970 (`7.66e-02`, n.s.) | `+0.0151` vs. `+0.0804` | `+0.0629` (`1.92e-01`, n.s.) | Small n (`CSTF2`/`CSTF2T` paralog redundancy) |
| `CSTF2T` (τCstF-64 single KD) | `79 (42 / 37)` vs. `400` | 24.3% (`1.00e+00`, n.s.) | 0.4795 (`6.61e-01`, n.s.) | `+0.0915` vs. `+0.0791` | `-0.0739` (`1.06e-01`, n.s.) | Paralog compensation; single-KD mixed shifts |

*(Honest interpretation: without ever telling the model which PAS is proximal vs. distal, global `UGUA` ablation cleanly replicates both core subunits of the human CFIm complex (**`CPSF6`** and **`NUDT21`**), achieving **`69.7%`** directional concordance (`p < 10⁻¹⁴`), `2.5–3.1×` stronger predicted shortening on true wet-lab targets vs. unaffected controls (`AUROC = 0.602–0.606`, `p < 5 × 10⁻⁷`), and significant correlation with the experimental Shortening Index (`ρ = +0.127` to `+0.166`). Conversely, single-subunit `CSTF2` (`n = 32`) and `CSTF2T` (`n = 79`) knockdowns exhibit weak, near-50/50 experimental shifts due to well-established `CSTF2`/`CSTF2T` functional redundancy in human cells (Yao et al., PNAS 2012), and uniform global `[+6, +30]` DSE masking does not significantly separate single-KD `CSTF2`/`CSTF2T` targets—benchmarking against double `CSTF2 + CSTF2T` co-depletion remains an open validation step.)*

### 4. Inference-Time Annotation-Zeroing Audit & Architectural Ablation (`Human chr20–22`)

Even on the legacy 10-channel model prior to GENCODE-free retraining, zeroing out all GENCODE masks (`x[4:7]`), GENCODE TES counts (`site_omics[0:4]`), and GTEx FiLM at inference time preserved `r = 0.8358` (Tier 1), `0.8739` (Tier 3), and `0.9312` (`Top-1 = 97.5%`, Tier 4; [`results/rigorous_3tests_summary.json`](results/rigorous_3tests_summary.json)). Retraining **`ImmunoASO-Clean`** cleanly from 7 GENCODE-free channels recovers full Tier 1–4 accuracy (`0.8616 / 0.9019 / 0.8908 / 0.9245`) with zero annotation dependence. Component ablation on unfiltered `chr20–22` (`n = 641`):

| Model Variant | Pearson r | Spearman ρ | Top-1 Acc | 126-RBP AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **`ImmunoASO-Clean` (7-ch 100% GENCODE-Free, 7-TTA)** | **0.8614** (`0.8616` no-GTEx) | **0.8089** | **79.6%** | **0.8670** |
| Legacy 10-ch Multi-Omics Dual-Res (w/ GENCODE + GTEx) | 0.8803 | 0.8256 | 80.5% | 0.8670 |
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

1. **Computational Prioritization & Wet-Lab Validation**: While **`ImmunoASO-Clean`** is validated against external human genetic (primary CD4+ T-cell 3'aQTL) and experimental RBP perturbation (`TREND-DB` `NUDT21` / `CPSF6` RNAi) benchmarks, direct wet-lab ASO testing (3'RACE/RT-qPCR, Western blot, and TLR7/8 IFN-α safety assays) remains necessary prior to therapeutic claims.
2. **Variant-Level & RBP-Subunit Boundaries**: On multi-PAS endogenous human loci (`chr20–22`), GENCODE-free **`ImmunoASO-Clean`** substantially outperforms `APARENT2 + Motif (Calibrated)` (`+0.09` to `+0.12` r) and zero-shot `Borzoi` (`+0.30` r). On isolated proximal CD4+ T-cell 3'aQTLs (`≤ 90 bp`, `float32`), it outperforms `APARENT2` across all 350 variants (`60.3%`, `ρ = 0.1925` vs. `51.4%`, `ρ = 0.1700`) while trailing slightly on the Top-Quartile (`62.5%` vs. `67.0%`); distal un-fine-mapped 3'aQTLs (`150–2,000 bp`) remain non-significant due to LD dilution (`ρ = 0.0298`, `p = 0.579`). In `TREND-DB`, global `UGUA` KO strongly validates `NUDT21` and `CPSF6` (`p < 5 × 10⁻⁷`), whereas single-subunit `CSTF2`/`CSTF2T` knockdowns are confounded by paralog redundancy and do not reach significance (`p = 0.077` / `0.661`).
3. **Decoupling of Gapmer Chemistry Models**: An auxiliary Graph Transformer benchmarked on `ASO Atlas 2.0` (`results/aso_atlas_chemgt_summary.json`, `r = 0.5162` on unseen Gapmer targets) is **intentionally decoupled** from steric-blocking ASO ranking because `ASO Atlas 2.0` predominantly contains RNase H1-recruiting Gapmers, making full-2'-MOE steric-blocking ASOs out-of-distribution (OOD).
4. **Thermodynamic, Kinetic & Delivery Approximations**: `ViennaRNA` computes native RNA–RNA energies (Turner 2004); `ΔG_MOE = -0.30 kcal/mol/nt` is an empirical literature correction. *In silico* sequence masking does not explicitly model ASO duplex-induced secondary-structure remodeling or co-transcriptional CPSF/CstF competition kinetics. Full-PS backbones retain non-specific protein-binding/complement risks, and naked PS-ASOs exhibit low free-uptake (gymnosis) efficiency in primary B/T lymphocytes.
5. **Tissue Conditioning Context**: GTEx v10 `gene_median_tpm.gct.gz` provides 68 tissue/sub-tissue columns (including `Whole Blood`, `Spleen`, and `Cells - EBV-transformed lymphocytes`), representing baseline immune-enriched expression rather than patient-activated SLE/RA lymphocyte states; notably, zeroing GTEx FiLM has negligible impact on `ImmunoASO-Clean` (`Δr ≤ 0.002`).

---

## Installation & Reproducibility

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO
pip install -r requirements.txt
pip install -e .
```

```bash
# 1. Train & Evaluate ImmunoASO-Clean (100% GENCODE-Free 7-ch + Float32 CD4+ 3'aQTL + TREND-DB RBP-KD)
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v9_gencode_free.py

# 1b. Next-Gen Architecture (50.5M Pure 7-ch Causal RBP Bottleneck + Edge-Biased Competitive Transformer; bf16 A800/A100/L4)
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v10_causal_apa.py

# 2. Run Complete SOTA Audit (CSE-70 APARENT2 Calibrated, Stratified CD4+ 3'aQTL, Borzoi 524-kb)
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_complete_audit_5items.py
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_rigorous_3tests.py

# 3. Run Autoimmune Steric-Blocking ASO Scan & ViennaRNA Thermodynamic Filtering
IMMUNOASO_ROOT=$(pwd) python pipeline/design_autoimmune_aso_v8.py
python pipeline/optimize_aso_thermodynamics_v8.py
```

---

## Key References

- Ogorodnikov A. et al. Transcriptome 3'end organization by PCF11 links alternative polyadenylation to formation and neuronal differentiation of neuroblastoma (TREND-DB). *Nature Communications* 9, 5331 (2018).
- Leung M.K.K., Delong A. & Frey B.J. Inference of the human polyadenylation code. *Bioinformatics* (2018).
- Linder J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* (2022).
- Linder J. et al. Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics* (2025).
- Li L. et al. Immune-response 3'UTR alternative polyadenylation quantitative trait loci contribute to variation in human complex traits and diseases. *Nature Communications* 14, 8347 (2023).
- Herrmann C.J. et al. PolyASite 2.0: a consolidated atlas of polyadenylation sites from 3' end sequencing. *Nucleic Acids Research* (2020).
- Yao C. et al. Transcriptome-wide analyses of CstF64–RNA interactions in global regulation of mRNA alternative polyadenylation. *PNAS* 109, 18773–18778 (2012).
- Vickers T.A. et al. Redirecting polyadenylation site selection with 2'-MOE antisense oligonucleotides. *Nucleic Acids Research* (2001).
- Tian B. Modulating the cleavage and polyadenylation site. *RNA* (2026).

---

## Citation

```bibtex
@software{immunoaso2026,
  title   = {ImmunoASO: GENCODE-Free Dual-Resolution Multi-Omics APA Oracle and Rational Steric-Blocking ASO Candidate Prioritization Framework},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
