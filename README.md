<div align="center">

# ImmunoASO

**GENCODE-Free Causal Multi-Scale APA Oracle & Rational Steric-Blocking ASO Candidate Prioritization Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero-Leakage chr20-22](https://img.shields.io/badge/chr20--22_All_r-0.8713_(Top--1_80.7%25)-1B7A6E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![126-RBP eCLIP](https://img.shields.io/badge/chr20--22_126--RBP_AUROC-0.9254-2E6F9E.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)
[![CD4+ T-Cell 3'aQTL](https://img.shields.io/badge/Float32_CD4_3'aQTL_TopQ-68.2%25_(vs_AP2_67.0%25)-6B4C9A.svg)](#2-float32-primary-human-cd4-t-cell-3aqtl-zero-shot-benchmark-nature-communications-2023)
[![TREND-DB Latent RBP KO](https://img.shields.io/badge/TREND--DB_Latent_RBP_KO-16%2F18_RBPs_(p=6.6e--4)-C25638.svg)](#3-external-experimental-rbp-knockdown-validation-trend-db-nature-communications-2018)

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

All benchmarks below are evaluated strictly on held-out **`Human chr20–22`** (`chr1–17` train, `chr18–19` val, `chr20–22` blind test; zero cross-stage leakage across both PolyASite 2.0 and ENCODE 126-RBP eCLIP) in full **`float32`**. Frozen JSON summaries live in [`results/immunoaso_v10_1_summary.json`](results/immunoaso_v10_1_summary.json), [`results/audit_5items_summary.json`](results/audit_5items_summary.json), and [`results/rigorous_3tests_summary.json`](results/rigorous_3tests_summary.json).

### 1. Frozen Head-to-Head Comparison Against SOTA (Zero-Leakage `Human chr20–22`)

**ImmunoASO** uses **zero GENCODE exon/CDS/UTR/TES annotations and zero GTEx expression tracks**, standing on a 100% equal sequence-based footing with `APARENT2` and `Borzoi`. For **APARENT2** (`johli/aparent-resnet`), every PAS window is aligned with its strongest canonical hexamer (`AATAAA` / 11 variants) at index 70 (detected in 71.1% of PASs; cleavage site median index `90.0`, IQR `90.0–94.0`). **`APARENT2 + Motif (Calibrated)`** fits a Softmax-KL competitive head on `chr1–17` using `APARENT2` log-odds plus the exact same positional/motif features as **`PAS Motif + Softmax-KL`**. **Borzoi** (`johahi/borzoi-replicate-0`, 524-kb) is evaluated zero-shot on Tier-4 clean 2-PAS loci using strand-matched ENCODE RNA-seq (`588+` / `588-` tracks) with official inverse untransform:

| Evaluation Tier (`Human chr20–22`) | Loci n | **ImmunoASO (Pure 7-ch, 7-TTA)** r (Top-1) | **APARENT2 + Motif (CSE-70 Cal.)** r (Top-1) | **PAS Motif + Softmax-KL** r (Top-1) | **APARENT2 (CSE-70 Raw)** r (Top-1) | **Borzoi (524-kb Strand-Spec.)** r (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8713 (80.7%)** | 0.7701 (68.5%) | 0.7485 (66.6%) | 0.5584 (56.0%) | — |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9024 (84.1%)** | 0.7970 (69.6%) | 0.7756 (69.3%) | 0.5639 (53.9%) | — |
| **Tier 3: Standard APA QC** | 198 | **0.8924 (85.4%)** | 0.7719 (71.2%) | 0.7366 (71.2%) | 0.6105 (58.6%) | — |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.8944 (91.1%)** | 0.8273 (84.8%) | 0.7990 (84.8%) | 0.6901 (77.2%) | 0.6286 (72.2%) |

*(On strictly held-out `Human chr20–22`, **ImmunoASO** simultaneously achieves **`126-RBP ENCODE eCLIP mean AUROC = 0.9254`** while leading feature-matched `APARENT2 + Motif (Calibrated)` by `+0.0671` to `+0.1205` Pearson `r` (`+6.3%` to `+14.5%` Top-1) and strand-matched untransformed `Borzoi` by `+0.2658` Pearson `r` (`+18.9%` Top-1). Its auxiliary local cis head `s_local` alone reaches `r = 0.8598` on Tier 1 and `r = 0.8946` (`Top-1 = 92.4%`) on Tier 4; unstranded GTEx 87-tissue `Borzoi` tracks yield `r = 0.4141`, `Top-1 = 64.6%`.)*

### 2. `float32` Primary Human CD4+ T-Cell 3'aQTL Zero-Shot Benchmark (*Nature Communications* 2023)

Evaluated **strictly zero-shot in full `float32`** (`350/350` non-zero predictions in both strata, zero FP16 underflow) on primary human CD4+ T-cell 3'aQTLs (`CD4T-cells.cis_3aQTL_FDR0.05.txt.gz`, Li et al., *Nature Communications* 2023, `DOI: 10.1038/s41467-023-44191-1`; `hg19 → hg38` liftover + `hg38.2bit` allele check), stratified into the **shared proximal 205-bp window (`≤ 90 bp`)** versus **distal un-fine-mapped variants (`150–2,000 bp`)**:

| Distance Stratum (CD4+ T-Cell 3'aQTL) | Model | Non-Zero n / Total | All Sign Acc (Binom p) | All Spearman ρ (p) | Top-Quartile (`n = 88`) Sign Acc (p) | Top-Quartile Spearman ρ (p) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Shared Proximal (`≤ 90 bp`)** | **ImmunoASO (Pure 7-ch, `float32`)** | **350 / 350** | **53.7%** (`9.07e-02`) | **`0.1749`** (`1.02e-03`) | **`68.2%`** (`4.23e-04`) | `0.3680` (`4.20e-04`) |
| **Shared Proximal (`≤ 90 bp`)** | `APARENT2 (CSE-70)` | 316 / 350 | 51.4% (`3.15e-01`) | `0.1700` (`1.41e-03`) | `67.0%` (`9.12e-04`) | **`0.3851`** (`2.12e-04`) |
| **Distal (`150–2,000 bp`, LD-diluted)** | **ImmunoASO (Pure 7-ch, `float32`)** | **350 / 350** | 48.3% (`7.56e-01`) | `0.0187` (`7.27e-01`, n.s.) | `52.3%` (`3.75e-01`) | `-0.0402` (`7.10e-01`, n.s.) |
| **Distal (`150–2,000 bp`, LD-diluted)** | `APARENT2 (CSE-70)` | 0 / 350 | N/A (out of window) | N/A | N/A | N/A |

*(Honest interpretation: inside the shared proximal window (`≤ 90 bp`), **ImmunoASO** surpasses `APARENT2` on both full-cohort Spearman correlation (`ρ = 0.1749` vs. `0.1700`) and Top-Quartile directional accuracy (**`68.2%`**, `p = 4.23 × 10⁻⁴` vs. `67.0%`, `p = 9.12 × 10⁻⁴`), while `APARENT2` retains a slight edge on Top-Quartile Spearman `ρ` (`0.3851` vs. `0.3680`). On un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`), strict `float32` inference confirms no statistically significant signal (`ρ = 0.0187`, `p = 0.727`; AuxLocal `ρ = 0.0643`, `p = 0.230`), reflecting heavy LD-proxy dilution in non-fine-mapped QTL summary statistics.)*

### 3. External Experimental RBP Knockdown Validation (`TREND-DB`, *Nature Communications* 2018)

To validate **causal RBP-to-APA attribution** against real external wet-lab RNAi perturbation experiments (`trendseq.RData`, Ogorodnikov et al., *Nature Communications* 2018, `DOI: 10.1038/s41467-018-07580-5`; `2,744` genes × `174` human RNAi knockdowns), we exploit **ImmunoASO**'s Module-2 causal bottleneck directly via **zero-heuristic single-channel latent RBP knockout** (`rbp_knockout_idx=[idx]`, zeroing out only that single RBP channel while keeping DNA sequence unchanged) across **all 18 overlapping ENCODE eCLIP ∩ TREND-DB RBPs** (`n = 32–250` experimentally shifted genes `p < 0.05` vs. `n = 250` expression-matched unaffected control genes `p > 0.5, SI = 0`):

- **Pan-RBP Sign Test Across All 18 Overlapping RBPs**: **16 / 18 RBPs (`88.9%`, one-sided binomial `p = 6.56 × 10⁻⁴`)** exhibit `AUROC(|ΔPAU| Affected vs. Unaffected) > 0.50` upon single-channel latent knockout—confirming genuine gene-specific causal RBP sensitivity learned end-to-end without any manual motif heuristics.

| Wet-Lab RNAi KD (`TREND-DB`) | Latent Channel (`idx`) | Matched Aff vs. Ctrl | Latent KO `AUROC` (`\|ΔPAU\|` Aff vs. Ctrl) | MWU p-value | Signed Spearman ρ vs. Exp SI (p) | Biological Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`KHSRP`** | `61` | `140` vs. `250` | **0.6442** | **`1.15e-06`** | **`+0.1318`** (`9.16e-03`) | 3'UTR ARE decay / immune cytokine RBP |
| **`EXOSC10`** | `33` | `65` vs. `250` | **0.6292** | **`6.68e-04`** | `+0.0342` (`5.45e-01`) | Nuclear RNA exosome catalytic subunit |
| **`CPSF6`** | `11` | `250` vs. `250` | **0.6105** | **`9.56e-06`** | **`+0.0968`** (`3.04e-02`) | Core CFIm68 APA activator |
| **`TIAL1`** | `112` | `100` vs. `250` | **0.5942** | **`2.94e-03`** | `+0.0422` (`4.31e-01`) | U-rich 3'UTR APA / splicing regulator |
| **`CSTF2T`** | `13` | `79` vs. `250` | **0.5778** | **`1.86e-02`** | `+0.0110` (`8.42e-01`) | τCstF-64 DSE recognition factor |
| **`U2AF1`** | `115` | `221` vs. `250` | **0.5447** | **`4.69e-02`** | **`+0.1407`** (`2.21e-03`) | 3' splice-site / last-exon APA coupler |
| `EIF4E` / `SFPQ` / `SRSF1` / `NONO` | `28 / 99 / 103 / 73` | `34–99` vs. `250` | `0.5461–0.5859` | `0.052–0.090` | `-0.031` to `+0.066` | Borderline positive enrichment (`p < 0.10`) |
| `XRN2` | `120` | `120` vs. `250` | `0.5082` | `4.00e-01` | **`+0.1034`** (`4.68e-02`) | Torpedo termination exonuclease (signed) |
| `CSTF2` / `IGF2BP1` / `SND1` / `PTBP1` / `U2AF2` | `12 / 56 / 102 / 84 / 116` | `32–116` vs. `250` | `0.5102–0.5574` | `0.146–0.377` | `-0.069` to `+0.076` | Positive trend, underpowered / paralog-buffered |
| `RBM5` / `PABPN1` | `91 / 76` | `38–66` vs. `250` | `0.4911` / `0.4357` | `0.571` / `0.946` | `+0.029` / `+0.008` | Negative / null cases (honestly reported) |

*(Complementary unbiased global sequence-level motif knockouts across ALL PAS simultaneously—zero dPAS/pPAS selection bias—also reach significance on **`CSTF2`** (`AUROC = 0.6232`, `p = 0.0348`, `ρ = +0.1053`, `p = 0.0286`), **`NUDT21`** (`CanonAcc = 55.9%`, `p = 0.0132`, `AUROC = 0.5470`, `p = 0.0118`), and **`CPSF6`** (`CanonAcc = 55.1%`, `p = 0.0241`, `AUROC = 0.5386`, `p = 0.0303`, `ρ = +0.0903`, `p = 0.0106`); full per-RBP tables in [`results/immunoaso_v10_1_summary.json`](results/immunoaso_v10_1_summary.json).)*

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

1. **Computational Prioritization & Wet-Lab Validation**: While **ImmunoASO** is validated against held-out human multi-PAS loci (`chr20–22`), primary human CD4+ T-cell genetic perturbations (3'aQTL), and external wet-lab RNAi perturbations (`TREND-DB`, 16/18 RBPs), direct wet-lab ASO testing (3'RACE/RT-qPCR, Western blot, and TLR7/8 IFN-α safety assays) remains necessary prior to therapeutic claims.
2. **Variant-Level & Latent Intervention Boundaries**: Inside the proximal cis-window (`≤ 90 bp`, `float32`), **ImmunoASO** slightly exceeds `APARENT2` on full-cohort `ρ` (`0.1749` vs. `0.1700`) and Top-Quartile directional accuracy (`68.2%` vs. `67.0%`), whereas un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`) remain non-significant due to LD dilution (`ρ = 0.0187`, `p = 0.727`). In latent RBP knockout, single-channel perturbations yield modest absolute `|ΔPAU|` shifts (`~10⁻⁴–10⁻³`) because global sequence features `u3` partially buffer single-RBP zeroing, and two factors (`PABPN1`, `RBM5`) do not replicate.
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
  title   = {ImmunoASO: GENCODE-Free Causal Multi-Scale APA Oracle and Rational Steric-Blocking ASO Candidate Prioritization Framework},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
