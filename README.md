<div align="center">

# ImmunoASO

**GENCODE-Free Causal Multi-Scale APA Oracle & Rational Steric-Blocking ASO Candidate Prioritization Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_All_r-0.8713_(Top--1_80.7%25)-1B7A6E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![126-RBP eCLIP](https://img.shields.io/badge/chr20--22_126--RBP_AUROC-0.9254-2E6F9E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![CD4+ T-Cell 3'aQTL](https://img.shields.io/badge/Float32_CD4_3'aQTL_TopQ-68.2%25_(Tied_AP2,_p=0.61)-6B4C9A.svg)](#2-float32-primary-human-cd4-t-cell-3aqtl-zero-shot-benchmark-nature-communications-2023)
[![TREND-DB Confounder-Controlled](https://img.shields.io/badge/TREND--DB_Full_Pool-18%2F18_RBP_Bind_(chr20--22_p=9.7e--3)-C25638.svg)](#3-external-experimental-rbp-knockdown-validation-trend-db-nature-communications-2018)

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

**ImmunoASO** is an annotation-free (`0` GENCODE masks, `0` GTEx expression features), causally intervenable deep learning framework for multi-PAS alternative polyadenylation (APA) prediction and *in silico* prioritization of nuclear steric-blocking antisense oligonucleotide (2'-MOE / 5mC / PS ASO) candidates targeting pro-inflammatory autoimmune 3'UTR axes.

- **Pure 7-Channel Causal Multi-Scale Architecture (`50.49M` Parameters, [`immunoaso/models/v10_causal_apa.py`](immunoaso/models/v10_causal_apa.py))**:
  1. **16-kb Global ResU-Net + 8-Layer RoPE-SwiGLU Transformer**: Takes strictly 7 sequence-derived channels (`A/C/G/T + PhastCons 100-way + RNA Hairpin + Turner 2004 NN ΔG`, zero GENCODE/GTEx) through EMA-safe `GroupNorm(8)` ResConv stages into an 8-layer `L = 2,048` `Pre-RMSNorm + RoPE + SwiGLU + DropPath` bottleneck, decoding both 8-bp (`u3`) and 1-bp (`u0`) global context.
  2. **Explicit 126-RBP Causal Bottleneck**: Predicts 8-bp ENCODE eCLIP binding probabilities (`chr20–22` held-out **`mean AUROC = 0.9254`**), pools three directional PAS zones (`[-120,-24]`, `[-24,+24]`, `[+24,+120]`, Mean + Max) through a learnable channel gate back into the APA decoder, and exposes a native latent intervention hook (`rbp_knockout_idx`) for direct single-RBP knockout attribution.
  3. **512-bp Single-Base Local Cis Encoder**: Zero-downsampling 6-layer dilated `ResNet + SE` (`d = [1, 2, 4, 8, 16, 32]`) over `[-256, +256)` with 4-zone biologically anchored `AttentionPool1D` (`USE`, `CSE`, `CS`, `DSE`).
  4. **Inter-PAS Interval Pooling + 4-Layer Edge-Biased Competitive Transformer**: Computes exact vectorized prefix-sum pooling of `u3` and `rbp_prob` strictly between every PAS pair `(i, j)` to inject pairwise distance, upstream/downstream polarity, and intervening 3'UTR context as multi-head attention biases, supervised jointly by a Global Competitive Head (`KL + 0.3·PairwiseRank`), an Auxiliary Local Cis Head (`0.25·LocalKL`), and Pos-Weighted 126-RBP Focal BCE.

---

## Frozen Benchmarks Against SOTA

All benchmarks below are evaluated strictly on held-out **`Human chr20–22`** (`chr1–17` train, `chr18–19` val, `chr20–22` blind test; zero cross-stage leakage across both PolyASite 2.0 and ENCODE 126-RBP eCLIP) in full **`float32`**. The **single locked source of truth** for all manuscript figures and tables is [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json) (archival ablation audits live in [`results/audit_5items_summary.json`](results/audit_5items_summary.json) and [`results/rigorous_3tests_summary.json`](results/rigorous_3tests_summary.json)).

### 1. Frozen Head-to-Head Comparison Against SOTA (Zero-Leakage `Human chr20–22`)

**ImmunoASO** uses **zero GENCODE exon/CDS/UTR/TES annotations and zero GTEx expression tracks**, standing on a 100% equal sequence-based footing with `APARENT2` and `Borzoi`. For **APARENT2** (`johli/aparent-resnet`), every PAS window is aligned with its strongest canonical hexamer (`AATAAA` / 11 variants) at index 70 (detected in 71.1% of PASs; cleavage site median index `90.0`, IQR `90.0–94.0`). **`APARENT2 + Motif (Calibrated)`** fits a Softmax-KL competitive head on `chr1–17` using `APARENT2` log-odds plus the exact same positional/motif features as **`PAS Motif + Softmax-KL`**. **Borzoi** (`johahi/borzoi-replicate-0`, 524-kb) is evaluated zero-shot on Tier-4 clean 2-PAS loci using strand-matched ENCODE RNA-seq (`588+` / `588-` tracks) with official inverse untransform:

| Evaluation Tier (`Human chr20–22`) | Loci n | **ImmunoASO (Pure 7-ch, 7-TTA)** r (Top-1) | **APARENT2 + Motif (CSE-70 Cal.)** r (Top-1) | **PAS Motif + Softmax-KL** r (Top-1) | **APARENT2 (CSE-70 Raw)** r (Top-1) | **Borzoi (524-kb Strand-Spec.)** r (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8713 (80.7%)** | 0.7701 (68.5%) | 0.7485 (66.6%) | 0.5584 (56.0%) | — |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9024 (84.1%)** | 0.7970 (69.6%) | 0.7756 (69.3%) | 0.5639 (53.9%) | — |
| **Tier 3: Standard APA QC** | 198 | **0.8924 (85.4%)** | 0.7719 (71.2%) | 0.7366 (71.2%) | 0.6105 (58.6%) | — |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.8944 (91.1%)** | 0.8273 (84.8%) | 0.7990 (84.8%) | 0.6901 (77.2%) | 0.6286 (72.2%) |

*(Audited technical controls: (i) **FP16 → Float32 Lossless Weight Check** — reloading the archived `fp16` checkpoint [`immunoaso_v10_1_causal_apa_fp16.pt`](checkpoints/v2_production/immunoaso_v10_1_causal_apa_fp16.pt) cast to `float32` reproduces all four `chr20–22` tiers and `CPSF6 LatentKO` (`0.6105`) with `|Δ| = 0.000000`; (ii) **Borzoi Strand-Separated Audit** — evaluating `+` and `-` strands separately confirms zero minus-strand indexing inversion (`+Strand n = 43: r = 0.6662, Top-1 = 79.1%`; `-Strand n = 36: r = 0.5805, Top-1 = 63.9%`; unstranded GTEx 87-tissue tracks yield `r = 0.4141, Top-1 = 64.6%`); (iii) on held-out `chr20–22`, **ImmunoASO** simultaneously achieves **`126-RBP ENCODE eCLIP mean AUROC = 0.9254`** while its auxiliary local cis head `s_local` alone reaches `r = 0.8598` on Tier 1 and `r = 0.8946` (`Top-1 = 92.4%`) on Tier 4.)*

### 2. `float32` Primary Human CD4+ T-Cell 3'aQTL Zero-Shot Benchmark (*Nature Communications* 2023)

Evaluated **strictly zero-shot in full `float32`** (`350/350` non-zero predictions for **both** models with zero window-fallout and zero FP16 underflow) on primary human CD4+ T-cell 3'aQTLs (`CD4T-cells.cis_3aQTL_FDR0.05.txt.gz`, Li et al., *Nature Communications* 2023, `DOI: 10.1038/s41467-023-44191-1`; `hg19 → hg38` liftover + `hg38.2bit` allele check), stratified into the **shared proximal 205-bp window (`≤ 90 bp`)** versus **distal un-fine-mapped variants (`150–2,000 bp`)**:

| Distance Stratum (CD4+ T-Cell 3'aQTL) | Model | Valid n / Total | All Sign Acc (Binom p) | All Spearman ρ (p) | Top-Quartile (`n = 88`) Sign Acc (p) | Top-Quartile Spearman ρ (p) | Paired McNemar p vs. AP2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared Proximal (`≤ 90 bp`)** | **ImmunoASO (MainHead, `float32`)** | **350 / 350** | **54.6%** (`4.87e-02`) | `0.1740` (`1.08e-03`) | **`68.2%`** (`4.23e-04`) | `0.3673` (`4.32e-04`) | `0.6084` (tied) |
| **Shared Proximal (`≤ 90 bp`)** | **ImmunoASO (AuxLocal / Main+Aux)** | **350 / 350** | 53.7% / 53.4% | `0.1408` / `0.1528` | `64.8%` / `67.0%` | `0.3586` / `0.3530` | `0.4370` / `0.3895` |
| **Shared Proximal (`≤ 90 bp`)** | `APARENT2 (CSE-70, exact PAS-aligned)` | **350 / 350** | **56.6%** (`8.02e-03`) | **`0.1797`** (`7.34e-04`) | **`68.2%`** (`4.23e-04`) | **`0.4379`** (`1.98e-05`) | — |
| **Distal (`150–2,000 bp`, LD-diluted)** | **ImmunoASO (Pure 7-ch, `float32`)** | **350 / 350** | 48.3% (`7.56e-01`) | `0.0187` (`7.27e-01`, n.s.) | `52.3%` (`3.75e-01`) | `-0.0402` (`7.10e-01`, n.s.) | — |
| **Distal (`150–2,000 bp`, LD-diluted)** | `APARENT2 (CSE-70)` | 0 / 350 | N/A (out of window) | N/A | N/A | N/A | — |

*(Honest interpretation: when `APARENT2` is aligned cleanly to every candidate PAS so all `n = 350` proximal variants fall inside its 205-bp window, **ImmunoASO** (`54.6%`, `p = 0.0487`; `ρ = 0.1740`) and `APARENT2` (`56.6%`, `p = 0.0080`; `ρ = 0.1797`) are **statistically indistinguishable** on exact paired McNemar testing (`p = 0.6084`, discordant `65` vs `72`) and tie identically at **`68.2%`** (`p = 4.23 × 10⁻⁴`) on Top-Quartile strong-effect SNPs (`n = 88`), while `APARENT2` achieves higher Top-Quartile Spearman `ρ` (`0.4379` vs `0.3673`). On un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`), strict `float32` inference confirms no statistically significant signal (`ρ = 0.0187`, `p = 0.727`), reflecting LD-proxy dilution in non-fine-mapped QTL summary statistics.)*

### 3. External Experimental RBP Knockdown Validation & Confounder Control (`TREND-DB`, *Nature Communications* 2018)

To validate **RBP-to-APA attribution** against real external wet-lab RNAi perturbation experiments (`trendseq.RData`, Ogorodnikov et al., *Nature Communications* 2018, `DOI: 10.1038/s41467-018-07580-5`; `2,744` genes × `174` human RNAi knockdowns), we scored all `2,055` mapped multi-PAS TREND-DB genes across **all 18 overlapping ENCODE eCLIP ∩ TREND-DB RBPs** (`36,386` total gene–RBP evaluations; full per-gene table saved in [`results/trenddb_18rbp_per_gene_scores.csv.gz`](results/trenddb_18rbp_per_gene_scores.csv.gz) and [`results/trenddb_confounder_audit.json`](results/trenddb_confounder_audit.json)) and subjected both **Module-2 Predicted PAS Binding (`max(rbp_prob)`)** and **Module 4–5 Latent RBP Knockout (`rbp_knockout_idx=[idx]`)** to strict confounder control (`log1p(TPM)`, `log1p(UTR_span)`, `n_PAS`, and mismatched-channel `Other17_LKO`):

- **1. Unbiased Full-Pool Validation — Module-2 Sequence-to-RBP Binding (`max(rbp_prob)`, `n = 36,386`, ZERO control subsampling)**:
  - **18 / 18 RBPs (`100.0%`, binomial `p = 3.81 × 10⁻⁶`)** achieve `AUROC > 0.50` (**Pooled AUROC = `0.5542`, `p = 5.34 × 10⁻¹⁴`**; Mean = `0.5539`).
  - **Survives Full Multivariate Logistic Regression** (`is_affected ~ z(Stage1_MaxRBP) + z(LatentKO) + z(Other17_LKO) + log1p(TPM) + log1p(UTR_span) + n_PAS` + RBP fixed effects, `n = 36,386`): **`β_Stage1 = +0.1011` (`p = 1.46 × 10⁻⁴`)**.
  - **Survives Unseen Chromosomes (0% Stage-1 `chr1–17` eCLIP training overlap)**: **Non-training chromosomes (`chr18–19` val + `chr20–22` test, `n_aff = 184, n_ctrl = 4,214`)** reach **`AUROC = 0.5789` (`p = 1.43 × 10⁻⁴`)**, and **strictly held-out test chromosomes (`chr20–22` only, `n_aff = 98, n_ctrl = 2,307`)** reach **`AUROC = 0.5696` (`p = 9.74 × 10⁻³`)**.
- **2. Confounder-Free *Signed* Shortening/Lengthening Direction (`lko_dshort` vs. experimental `SI`, `ρ(TPM) = -0.017`, `ρ(UTR) = +0.025`)**:
  - **13 / 18 RBPs (`72.2%`, one-sided binomial `p = 0.0481`)** predict the correct experimental shortening-versus-lengthening direction on the full unfiltered pool (`n = 36,386`), reaching individual two-sided significance on **`CPSF6`** (`Full ρ = +0.0742, p = 4.66 × 10⁻³`; `Aff-Only ρ = +0.1208`), **`U2AF1`** (`Full ρ = +0.0627, p = 4.44 × 10⁻³`; **`Aff-Only ρ = +0.1970, p = 3.27 × 10⁻³`**), and **`XRN2`** (`Full ρ = +0.0460, p = 3.71 × 10⁻²`), plus borderline **`KHSRP`** (`ρ = +0.0427, p = 0.0527`).
- **3. Critical Negative-Control Transparency — Why Unsigned `LatentKO |ΔPAU|` Is Confounded Under Top-250 Control Subsampling**:
  - Selecting top-250 high-TPM unaffected controls creates a **`4.04×` expression imbalance** (`226.0` vs. `56.0 TPM`, `p < 10⁻³⁰⁰`) and a `22%` 3'UTR-span imbalance (`1,968` vs. `2,526 bp`, `p = 4.21 × 10⁻¹⁹`). Because `|ΔPAU|` correlates negatively with TPM (`ρ = -0.076`; `Other17_LKO ρ = -0.182`) while `max(rbp_prob)` correlates positively (`ρ = +0.116`), top-250 subsampling artificially inflated unsigned `LatentKO |ΔPAU|` (`0.5520`) and depressed `Stage-1 MaxRBP` (`0.4404`).
  - **Once strictly controlled via exact 1:1 covariate matching** (`n = 1,638` pairs; balanced `TPM 56.0 vs. 54.9, p = 0.859`; `UTR 2,526 vs. 2,547 bp, p = 0.943`; `n_PAS 7.11 vs. 7.08, p = 0.925`) or **full-pool multivariate logistic regression (`n = 36,386`)**, **pan-18-RBP unsigned `LatentKO |ΔPAU|` drops to null** (`1:1 Matched Mean = 0.4953, 10/18 > 0.50, p = 0.407`; `Full-Pool Logit β = +0.0019, p = 0.943`; `Other17_LKO = 0.5159`). Only **`CPSF6`** (`1:1 Matched LKO = 0.5775, p = 1.36 × 10⁻³`; `Logit β = +0.170, p = 0.0156`), **`EXOSC10`** (`Logit β = +0.246, p = 0.041`), and `1:1 Matched chr18–22` (`0.5972, p = 7.36 × 10⁻⁴`) remain significant on unsigned `|ΔPAU|`—and even on `CPSF6`, adding `Other17_LKO` absorbs `z_lko` (`p = 0.537`) while **`Stage-1 max(rbp_prob)` remains strongly significant (`β = +0.300, p = 1.22 × 10⁻⁴`)**. We therefore report **full-pool Module-2 binding (`18/18` RBPs) + signed directional `LatentKO` (`13/18` RBPs)** as the primary confounder-proof TREND-DB evidence rather than top-250 unsigned `|ΔPAU|`.

| Wet-Lab RNAi KD (`TREND-DB`) | Aff vs. Full Ctrl | **Full-Pool `Stage-1 max(rbp_prob)`** (MWU p) | **Full-Pool Signed `LatentKO` ρ** (p) | **1:1 Matched `LKO \|ΔPAU\|`** (p) | Full-Pool Logit `β_LKO` (p) | Biological Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CPSF6`** | `250` vs. `1,203` | **0.5959** (`9.00e-07`) | **`+0.0742`** (`4.66e-03`) | **0.5775** (`1.36e-03`) | **`+0.170`** (`1.56e-02`) | Core CFIm68 APA activator |
| **`KHSRP`** | `140` vs. `1,910` | **0.6069** (`1.18e-05`) | `+0.0427` (`5.27e-02`) | `0.5078` (`4.12e-01`) | `+0.121` (`1.60e-01`) | 3'UTR ARE decay / immune cytokine RBP |
| **`EXOSC10`** | `65` vs. `1,984` | **0.6056** (`1.86e-03`) | `+0.0167` (`4.50e-01`) | `0.5314` (`2.69e-01`) | **`+0.246`** (`4.10e-02`) | Nuclear RNA exosome catalytic subunit |
| **`SFPQ`** | `48` vs. `2,007` | **0.6088** (`4.93e-03`) | `+0.0010` (`9.65e-01`) | `0.5113` (`4.26e-01`) | `+0.081` (`5.70e-01`) | Nuclear paraspeckle / 3'-end processing |
| **`CSTF2`** | `32` vs. `2,021` | **0.6015** (`2.43e-02`) | `-0.0229` (`2.99e-01`) | `0.5146` (`4.23e-01`) | `+0.086` (`6.10e-01`) | Core CstF-64 DSE recognition factor |
| **`PTBP1`** | `82` vs. `1,973` | **0.5622** (`2.81e-02`) | `+0.0248` (`2.62e-01`) | `0.4704` (`7.44e-01`) | `-0.135` (`3.00e-01`) | Polypyrimidine-tract splicing/APA factor |
| **`TIAL1`** | `100` vs. `1,955` | **0.5561** (`2.90e-02`) | `+0.0059` (`7.89e-01`) | `0.5411` (`1.58e-01`) | `-0.073` (`5.30e-01`) | U-rich 3'UTR APA / splicing regulator |
| **`U2AF1`** | `221` vs. `1,826` | `0.5120` (`2.79e-01`) | **`+0.0627`** (`4.44e-03`; Aff **`+0.197`**) | `0.5108` (`3.47e-01`) | `-0.073` (`3.40e-01`) | 3' splice-site / last-exon APA coupler |
| **`XRN2`** | `120` vs. `1,924` | `0.5123` (`3.26e-01`) | **`+0.0460`** (`3.71e-02`) | `0.4338` (`9.62e-01`) | `-0.006` (`9.50e-01`) | Torpedo termination exonuclease |
| Remaining 9 RBPs | `34–116` vs. `~1,950` | `0.5059–0.5709` (`9/9 > 0.50`) | `-0.007` to `+0.023` | `0.4288–0.5242` | `-0.303` to `+0.082` | `SND1, CSTF2T, SRSF1, NONO, EIF4E, RBM5, U2AF2, IGF2BP1, PABPN1` |
| **Summary Across All 18 RBPs** | `1,638` vs. `34,748` | **0.5539 (`18/18 > 0.50`, `p = 3.8e-6`)** | **`13/18 > 0` (`p = 0.0481`)** | `0.4953` (`10/18`, n.s.) | `+0.0019` (`p = 0.943`) | Binding & signed direction survive confounders; unsigned `\|ΔPAU\|` does not |

*(Complementary sequence-level motif-KO baselines on `CPSF6` / `NUDT21`: on **`CPSF6`**, **ImmunoASO** outperforms both **`APARENT2` Global `UGUA` KO** (`AUROC = 0.5419`, `p = 0.0208`, `CanonAcc = 58.7%`) and **Raw `UGUA` Count Asymmetry (`dPAS − pPAS`)** (`AUROC = 0.5238`, `p = 0.114`, n.s.). On **`NUDT21`** (absent from ENCODE eCLIP 126), **ImmunoASO** unbiased sequence-level `UGUA` KO (`AUROC = 0.5470`, `p = 0.0118`, `CanonAcc = 55.9%`) likewise beats **`APARENT2` Global `UGUA` KO** (`AUROC = 0.5086`, `p = 0.340`, n.s.) and **Raw `UGUA` Asymmetry** (`AUROC = 0.5272`, `p = 0.086`, n.s.); complete per-RBP tables in [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json) and [`results/trenddb_confounder_audit.json`](results/trenddb_confounder_audit.json).)*

---

## Rational Steric-Blocking ASO Candidate Prioritization & Thermodynamics

Using the **frozen GENCODE-free `ImmunoASO` checkpoint** strictly in `float32`, we performed 6-nt resolution *in silico* 20-nt steric-masking scans (`[-180, +120]`) across proximal PAS windows of **15 verified pro-inflammatory autoimmune targets**—including **6 strictly held-out `chr20–22` zero-leakage genes** (`CD40`, `IFNAR1`, `IFNAR2`, `MAPK1`, `MAVS`, `RUNX1`)—while explicitly excluding anti-inflammatory / immune-checkpoint negative regulators (`ITCH`, `CBLB`, `FOXP1`). Candidates are ranked by **ImmunoASO** pPAS suppression (`ΔProx`), `TLR7/8/9` sequence motif avoidance, and native `ViennaRNA` net binding free energy ([`eval/benchmark_v10_1_final_closure.py`](eval/benchmark_v10_1_final_closure.py)):

$$
\Delta G_{\mathrm{net}} = \underbrace{\Delta G_{\mathrm{duplex}} + \Delta G_{\mathrm{open}} + \max\!\left(0,\; -\Delta G_{\mathrm{self}}\right)}_{\text{Native ViennaRNA (Turner 2004)}} \;+\; \underbrace{\Delta G_{\mathrm{MOE}}}_{\text{Empirical 2'-MOE correction}}
$$

Applying native `ViennaRNA` thermodynamic gates (`ΔG_self ≥ -3.5`, `ΔG_dimer ≥ -14.0`, `ΔG_net ≤ -22.0 kcal/mol`) retains **72/75 (96.0%)** candidates; applying additional **sequence-complexity & human RefSeq transcriptome off-target uniqueness gates** (`Shannon H₁ ≥ 1.50 bits`, `< 4` consecutive dinucleotide repeats, `< 5` homopolymer runs, purine `< 85%`, and **`0` exact 20-mer / `0` ≤1-mismatch / `0` exact 17-mer off-target genes across all `28,375` human RefSeq genes**) retains **46/75** ultra-specific candidates ([`results/autoimmune_aso_v10_1_thermo_leads.csv`](results/autoimmune_aso_v10_1_thermo_leads.csv)) and exports the frozen experimental order sheet ([`results/wetlab_top_order_sheet_v10_1.csv`](results/wetlab_top_order_sheet_v10_1.csv)).

### Prioritized Experimental Hypothesis Panel, Cis-Element Mechanism & RefSeq Specificity Audit

Measured primary donor PDUI values are extracted directly from Li et al. (*Nat. Commun.* 2023) primary human naive B cells (`n = 88`), naive CD4+ T cells (`n = 88`), and anti-CD3/CD28-stimulated CD4+ T cells (`n = 89`). Every priority lead and negative control below has **`0 / 0 / 0` human RefSeq off-target genes** (exact 20-mer / ≤1-mismatch / exact 17-mer across `28,375` genes):

| Candidate ID | Target (Split) | Disease Context & Primary Immune PDUI Audit | Distal 3'UTR (`pPAS→dPAS`) | ΔProx (`v10.1`) | Primary Cis Mechanism / Evicted RBP | ΔG_net (ΔG_self) | Stealth | Sequence (`5' → 3'`, 20-nt 2'-MOE/5mC) |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **`IASO-IFNAR1-01`** | **`IFNAR1`** (`chr21` ZL) | SLE Type-I IFN (anifrolumab axis). Proximal-dominant in B cells (`PDUI = 0.282`); T-cell stim `0.289 → 0.348` | `3,985 bp` (`5` ARE, `miR-150`) | `-0.1272` | Core `pPAS` flank (`-12 nt`); evicts `CSTF2/CSTF2T` | **`-31.28`** (`0.0`) | **0.85** | `AAACGTTTGTCTCAACTCTT` |
| **`IASO-IFNAR2-01`** | **`IFNAR2`** (`chr21` ZL) | SLE Type-I IFN receptor. Proximal-dominant in B cells (`PDUI = 0.303`); T-cell stim `0.333 → 0.427` | `2,964 bp` (`4` ARE, `miR-150`) | `-0.2519` | **Direct `AAUAAA` hexamer blockade** (`-24 nt`) | **`-30.69`** (`0.0`) | **0.73** | `TGTACTGTTTGCTCTTTATT` |
| **`IASO-IKZF1-01`** | **`IKZF1`** (GWAS Hub) | SLE plasmablast/IFN (iberdomide precedent; germline LoF pathogenic). T-cell stim shortening (`0.528 → 0.201`) | `3,538 bp` (`8` ARE, `miR-146a`) | **`-0.3571`** | Core `pPAS` (`-18 nt`); evicts `CSTF2T` (`LKO -0.0062` ✓) | **`-31.85`** (`-0.5`) | **0.94** | `CAGAGTATTCGTTGCATTTA` |
| **`IASO-CD40-01`** | **`CD40`** (`chr20` ZL) | SLE/RA B-cell co-stimulation (`CD4+ T PDUI = 0.526 ± 0.148`). Shorter distal UTR (`1` ARE) — weaker destabilization evidence | `891 bp` (`1` ARE) | `-0.3084` | **Direct `AAUAAA` hexamer blockade** (`-54 nt`; `ELAC2` minor) | **`-30.44`** (`0.0`) | **0.75** | `AATTTTATTTAGCCAGTCTC` |
| **`IASO-MAPK1-01`** | **`MAPK1`** (`chr22` ZL) | **RA** synovial/macrophage only (SLE T-cell ERK is hypoactive; T-cell stim `0.370 → 0.378`) | `3,890 bp` (`10` ARE, `miR-21/181a`) | `-0.2539` | **Direct U/GU-rich DSE blockade** (`+18 nt`, `U=45%`) | **`-35.91`** (`-1.8`) | **1.00** | `CCAGAGGAAAGCAACACTGA` |
| `IASO-CTRL-TLR78POS` | `STAT6` | High-risk `TLR7/8` positive safety control (`UGUGU`/GU-rich) | — | `-0.2952` | High GU/U-rich immunostimulatory control | `-27.92` (`-1.8`) | `0.43` | `CAAATTTGTGTTGTCACGTA` |
| `IASO-CTRL-SCRAMBLE` | Non-Target | Non-targeting scrambled 2'-MOE control (`GC=50%, 0 GU, 0 CpG`, `0/0/0` RefSeq hits) | — | `0.0000` | None (non-targeting control) | **N/A** (`0.0`) | **1.00** | `CACCATCAACCACCAACTCA` |

*(Table 2 chemistry & mechanistic footnotes: (i) **Full 5-methylcytosine (5mC) CpG neutralization** — all oligonucleotides are specified with uniform **2'-O-MOE + 5mC + phosphorothioate (PS)** chemistry; the single `CpG` dinucleotides present in `IASO-IFNAR1-01` (`...ACGTTT...`) and `IASO-IKZF1-01` (`...TTCGTT...`) are fully 5-methylated (`5mC`) to abolish `TLR9`-mediated innate immune activation; (ii) **Direct canonical `AAUAAA` hexamer & DSE steric blockade** — the reverse complements of `IASO-CD40-01` (`GAGACTGGCTAAATAAAATT`) and `IASO-IFNAR2-01` (`AATAAAGAGCAAACAGTACA`) directly span the canonical `AAUAAA` core CPSF hexamer (primary driver of their `-0.3084` / `-0.2519` shifts, whereas `ELAC2` represents a minor nearby co-localized peak), while `IASO-MAPK1-01` (`TCAGTGTTGCTTTCCTCTGG`) directly masks the downstream U/GU-rich CstF DSE; (iii) **Non-targeting negative control** — `IASO-CTRL-SCRAMBLE` has no complementary human transcript (`0/0/0` RefSeq hits), so target-duplex `ΔG_net` is reported as `N/A` alongside its self-folding energy `ΔG_self = 0.0 kcal/mol`; (iv) **Local cis-steric blockade vs. global trans-RBP KO** — across all 75 candidates, global single-channel `LatentKO` of the top evicted RBP lowers `pPAS` in `38/75 (50.7%)` of cases because global channel zeroing depletes that factor at both proximal and distal PAS simultaneously (`|ΔProx| ~ 10⁻⁴–10⁻³`), unlike local 20-nt cis-steric masking at `pPAS` (`ΔProx = -0.13` to `-0.36`).)*

---

## Scientific Scope & Limitations

1. **Computational Prioritization & Wet-Lab Validation**: While **ImmunoASO** is validated against held-out human multi-PAS loci (`chr20–22`), primary human CD4+ T-cell genetic perturbations (3'aQTL), and external wet-lab RNAi perturbations (`TREND-DB`, `18/18` RBPs on full-pool Module-2 binding including test-only `chr20–22` `AUROC = 0.5696, p = 9.74 × 10⁻³`, plus `13/18` signed directional `LatentKO` `p = 0.0481`), direct wet-lab ASO testing (3'RACE/RT-qPCR, Western blot, and TLR7/8 IFN-α safety assays) remains necessary prior to therapeutic claims.
2. **Variant-Level & Latent Intervention Boundaries**: Inside the proximal cis-window (`≤ 90 bp`, `float32`, exact `n = 350` paired overlap), **ImmunoASO** (`54.6%`, `Top-Q 68.2%`) and `APARENT2` (`56.6%`, `Top-Q 68.2%`) are statistically indistinguishable (`McNemar p = 0.6084`), whereas un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`) remain non-significant due to LD dilution (`ρ = 0.0187`, `p = 0.727`). In Module-2 single-channel latent RBP knockout, unsigned `|ΔPAU|` magnitude does **not** survive full covariate adjustment for expression (`TPM`), 3'UTR span, and cross-channel sensitivity (`1:1 Matched Mean = 0.4953`; `Full-Pool Logit β = +0.0019, p = 0.943`; `Other17_LKO = 0.5159`), reflecting strong buffering by global sequence features `u3` (single-channel shifts `~10⁻⁴–10⁻³`); confounder-proof TREND-DB signal instead resides in **Module-2 sequence-to-RBP binding (`18/18` RBPs, `Logit β = +0.1011, p = 1.46 × 10⁻⁴`, `chr20–22 p = 9.74 × 10⁻³`)** and **confounder-free signed shortening/lengthening direction (`13/18` RBPs, `p = 0.0481`; `CPSF6`, `U2AF1`, `XRN2`)**.
3. **Decoupling of Gapmer Chemistry Models**: An auxiliary Graph Transformer benchmarked on `ASO Atlas 2.0` (`results/aso_atlas_chemgt_summary.json`, `r = 0.5162` on unseen Gapmer targets) is **intentionally decoupled** from steric-blocking ASO ranking because `ASO Atlas 2.0` predominantly contains RNase H1-recruiting Gapmers, making full-2'-MOE steric-blocking ASOs out-of-distribution (OOD).
4. **Thermodynamic, Kinetic & Delivery Approximations**: `ViennaRNA` computes native RNA–RNA energies (Turner 2004); `ΔG_MOE = -0.30 kcal/mol/nt` is an empirical literature correction. *In silico* sequence masking does not explicitly model ASO duplex-induced secondary-structure remodeling or co-transcriptional CPSF/CstF competition kinetics. Full-PS backbones retain non-specific protein-binding/complement risks, and naked PS-ASOs exhibit low free-uptake (gymnosis) efficiency in primary B/T lymphocytes.

---

## Installation & Reproducibility

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO
pip install -r requirements.txt
pip install -e .
```

```bash
# 1. Train & Evaluate ImmunoASO (Pure 7-ch Causal Oracle, bf16 on L4/A100/A800, float32 Evals)
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v10_causal_apa.py

# 2. Reproduce All 5 Frozen Closure Audits, TREND-DB Confounder Audit & Priority ASO Order Sheet (Pure float32)
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_v10_1_final_closure.py
IMMUNOASO_ROOT=$(pwd) python eval/audit_trenddb_confounders.py

# 3. Additional Baseline & Ablation Audits (CSE-70 APARENT2 Calibrated, GENCODE-Ablation Diagnostics)
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_complete_audit_5items.py
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_rigorous_3tests.py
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
  title   = {ImmunoASO: GENCODE-Free Causal Multi-Scale APA Oracle and Rational Steric-Blocking ASO Candidate Prioritization Framework},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
