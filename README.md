<div align="center">

# ImmunoASO / CausalAPA-v2

**Causal Multi-Scale APA Modeling, Pearl `do(RBP=0)` Perturbation & Pharma-Grade Steric-Blocking ASO Design Framework**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![C++17 OpenMP](https://img.shields.io/badge/C%2B%2B17_OpenMP-2.1x--95.2x_Accel-00599C.svg)](build_cpp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CausalAPA-v2 LCL 3'aQTL](https://img.shields.io/badge/LCL_3'aQTL-80.7%25_(Paired_81.7%25_%231)-1B7A6E.svg)](#causalapa-v2-latest--post-audit-verified-release)
[![CausalAPA-v2 Blind ASO](https://img.shields.io/badge/Blind_Wet--Lab_ASO-AUROC_0.9441_|_NEAT1_ρ=+0.90-2E6F9E.svg)](#causalapa-v2-latest--post-audit-verified-release)
[![Pearl do(RBP=0)](https://img.shields.io/badge/TREND--DB_do(RBP=0)-78.3%25_(NUDT21_89.6%25)-6B4C9A.svg)](#causalapa-v2-latest--post-audit-verified-release)
[![v10.1 Zero-Leakage](https://img.shields.io/badge/v10.1_chr20--22_r-0.8713_(126--RBP_0.9230)-0E7490.svg)](#1-frozen-head-to-head-comparison-against-sota-zero-leakage-human-chr2022)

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

## CausalAPA-v2 (Latest — Post-Audit Verified Release)

**CausalAPA-v2** (`immunoaso/models/causal_apa_v2.py`, `immunoaso/models/aso_operator.py`, `immunoaso/csrc/immunoaso_core.cpp`) upgrades the repository into a modular four-pillar causal APA and ASO intervention platform, audited end-to-end against official external SOTA source code (`APARENT2`, `PolyaStrength`, `Borzoi`) and verified strictly in `float32` (TF32 disabled) with zero wet-lab ASO parameter fitting:

- **Phase 1 — `CisEncoderV2` (`1.029M` params, `train/causal_v2/train_phase1_fcis_mpra.py`)**: High-precision 205-nt dilated ResNet cis-APA encoder trained cleanly on MPRA libraries with zero test-variant leakage.
- **Phase 2 — `CausalAPAv2Endogenous` (`train/causal_v2/train_phase2_endogenous.py`)**: Multi-PAS competitive locus model fusing `f_cis`, 9-column locus geometry, 1-kb 126-RBP foundation representations, and tissue/immune cell-state conditioning across PolyASite 2.0, GTEx, and primary immune subsets.
- **Phase 3 — `CausalAPAv2Interventional` (`train/causal_v2/train_phase3_causal_kd.py`)**: Explicit Pearl `do(RBP_r = 0)` interventional residual head trained on TREND-DB + LABRAT knockdowns with `20` held-out unseen eCLIP RBPs (`max_res = 0.0`) and `6` held-out GTEx tissues strictly isolated (`include_heldout_tissues=False`).
- **Phase 4 — Biophysical `do(ASO_j)` Steric Operator + C++17/OpenMP Kernels (`immunoaso/models/aso_operator.py`, `immunoaso/accel.py`, `immunoaso/csrc/immunoaso_core.cpp`)**: Combines duplex occupancy (`M1`), true 20-nt per-base `ViennaRNA hc_add_up` co-transcriptional refolding (`M2`, `min p_unp = 1.0`), and 126-RBP steric eviction (`M3`) under fair on-manifold `MC16` random-nucleotide marginalization (matching APARENT2 Scrambler), accelerated `2.1×–95.2×` (`max_abs_diff = 0`) by 6 C++17+OpenMP kernels.

### Verified Four-Pillar Performance Summary (Single-Source JSONs in `results/`)

| Pillar & Benchmark (Strict `float32`, Zero Leakage) | CausalAPA-v2 Verified Performance | Fair External SOTA Reference | Single-Source Artifact |
| :--- | :--- | :--- | :--- |
| **Pillar 1 — Cis MPRA** (`n = 21,734` measured variants) | Overall `r = 0.8633` (`ρ = 0.5729`); SNV `r = 0.7154`; CFIm `TGTA r = 0.9566` | `APARENT2`: `0.8834` (`SNV 0.7401`); `PolyaStrength`: `0.8135` (`SNV 0.6431`) | [`causal_v2_phase1_v2_reviewer_clean_4sota.json`](results/causal_v2_phase1_v2_reviewer_clean_4sota.json) |
| **Pillar 2 — Endogenous & Cross-Tissue** (`chr20–22` blind) | Static `WUI r = 0.7191` / `PAU r = 0.8077` (`+0.228` vs `f_cis`); **6 held-out GTEx tissues `ρ = 0.4204`**; `CD4 Stim/Naive 71.0%`, `CD4/B 78.0%` | Borzoi 186M paper reports `R = 0.23–0.41` across 5 GTEx tissues | [`causal_v2_phase2_gate2_results.json`](results/causal_v2_phase2_gate2_results.json) |
| **Pillar 3 — Pearl `do(RBP_r = 0)`** (`chr20–22` blind) | TREND-DB seen RBPs **`78.3%`** (`101/129`, `p = 3.5e-11`, strong `81.7%`, `\|ΔWUI\|` AUROC `0.7438`); Core CPA 14 **`69.6%`** (`NUDT21 89.6%`) | *Honest limits*: 1:1 covariate-matched affected AUROC `0.5427`; 20 unseen RBPs weak (`LABRAT 55.5%, p = 0.013`) | [`causal_v2_phase3_gate3_results.json`](results/causal_v2_phase3_gate3_results.json) |
| **Pillar 4A — 100% Blind Wet-Lab APA-ASO** (fair `MC16`, 10 genes excluded, `0` ASO params) | Monotonic ladder: `M0 0.8531 → M1 0.9231 → M2 0.9371 →` **`M3 0.9441`** (`Targeted-19: 0.7308 → 0.8974`); **`NEAT1 5-walk ρ = +0.900 (#1)`**; **`DUX4 6-AUC = 1.000 / 5-ρ = +0.600 (#1)`**; `Mouse-5 1.00/1.00/0.75` | `APARENT2 [80:110]`: `0.9441` (`NEAT1 +0.70`, `DUX4 0.75 / -0.10`); `APARENT2 [77:127]`: `0.9580` (`DUX4 0.875 / +0.30`); `PolyaStrength`: `0.9510` (`DUX4 0.50 / -0.50`) | [`causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json) |
| **Pillar 4B — Unified 4-SOTA Zero-Shot 3′aQTL** (`v2_clean`, 1-Lead-SNP/Gene) | **`GEUVADIS LCL`: `80.7%` (Paired `81.7%`, #1)**; `CD4+ T`: `59.9%` (Paired `61.2%`); `Naive B`: `69.0%` (Paired `71.1%`; `Phase 1 75.6%`) | `Borzoi 524-kb` (official `unclip=False + --rc`): `LCL 71.8%`, **`CD4+ T 71.3% (#1)`**, **`Naive B 75.6%`**; `APARENT2 [80:110]`: `72.7% / 59.9% / 69.0%`; `PolyaStrength (T=2.0)`: `76.1% / 57.7% / 65.5%` | [`causal_v2_phase4_unified_4sota_3aqtl.json`](results/causal_v2_phase4_unified_4sota_3aqtl.json) |
| **Pillar 4C — 5-Target Autoimmune B-Cell Panel** (`true20 hc_add_up + MC16`) | All 5 Top-1 leads (`IFNAR1`, `IFNAR2`, `IKZF1`, `MAPK1`, `CD40`) verified inside Roche sweet spot `[-38, -24] kcal/mol`; true 20-nt `dG_open` caught `IASO-MAPK1-MW1` (`-22.9`) out of sweet spot | Full `GGGenome` pre-mRNA/bulge + `gnomAD` SNP + `macFas5` Cyno + `MASON` controls preserved | [`wetlab_microwalk_panel_causal_v2_phase4.csv`](results/wetlab_microwalk_panel_causal_v2_phase4.csv) |

**Full Audit & Verification Documentation:**
- Final post-fix four-pillar report: [`docs/PHASE4_FINAL_FIXED_REPORT_20261205.md`](docs/PHASE4_FINAL_FIXED_REPORT_20261205.md)
- Forensic audit of external SOTA papers & official upstream source code: [`docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md`](docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md)
- Independent Codex CLI bug & leakage audit report: [`docs/CODEX_AUDIT_REPORT_20261205.md`](docs/CODEX_AUDIT_REPORT_20261205.md)
- Complete model & ablation registry: [`MODEL_REGISTRY.md`](MODEL_REGISTRY.md)

---

## Legacy Architecture Archive: ImmunoASO-v10.1 (`50.49M`, Pure 7-Channel)

**ImmunoASO** is an annotation-free (`0` GENCODE masks, `0` GTEx expression features), causally intervenable deep learning framework for multi-PAS alternative polyadenylation (APA) prediction coupled with a **pharma-grade steric-blocking antisense oligonucleotide (2'-MOE / 5mC / PS ASO) design & translational audit pipeline** targeting pro-inflammatory autoimmune 3'UTR axes (zero retraining; locked `immunoaso_v10_1_causal_apa_fp16.pt` weights evaluated strictly in `float32`).

- **Layer 1 — Pure 7-Channel Causal Multi-Scale Oracle (`50.49M` Parameters, [`immunoaso/models/v10_causal_apa.py`](immunoaso/models/v10_causal_apa.py))**:
  1. **16-kb Global ResU-Net + 8-Layer RoPE-SwiGLU Transformer**: Takes strictly 7 sequence-derived channels (`A/C/G/T + PhastCons 100-way + RNA Hairpin + Turner 2004 NN ΔG`, zero GENCODE/GTEx) through EMA-safe `GroupNorm(8)` ResConv stages into an 8-layer `L = 2,048` `Pre-RMSNorm + RoPE + SwiGLU + DropPath` bottleneck, decoding both 8-bp (`u3`) and 1-bp (`u0`) global context.
  2. **Explicit 126-RBP Causal Bottleneck**: Predicts 8-bp ENCODE eCLIP binding probabilities (`chr20–22` full dense 8-bp evaluation across `n = 123` RBPs: **`mean AUROC = 0.9230`**, **`mean AUPRC = 0.0271`** vs. `0.000735` prevalence baseline = **`49.0×` enrichment**; `n_pos ≥ 50` subset `n = 118`: `AUROC = 0.9253, AUPRC = 0.0281`, reconciling the 64-bp strided training eval `AUROC = 0.9254`), pools three directional PAS zones (`[-120,-24]`, `[-24,+24]`, `[+24,+120]`, Mean + Max) through a learnable channel gate back into the APA decoder, and exposes a native latent intervention hook (`rbp_knockout_idx`).
  3. **512-bp Single-Base Local Cis Encoder**: Zero-downsampling 6-layer dilated `ResNet + SE` (`d = [1, 2, 4, 8, 16, 32]`) over `[-256, +256)` with 4-zone biologically anchored `AttentionPool1D` (`USE`, `CSE`, `CS`, `DSE`).
  4. **Inter-PAS Interval Pooling + 4-Layer Edge-Biased Competitive Transformer**: Computes vectorized prefix-sum pooling of `u3` and `rbp_prob` strictly between every PAS pair `(i, j)` to inject pairwise distance, polarity, and intervening 3'UTR context as multi-head attention biases.
- **Layer 2 — Pharma-Grade Co-Transcriptional Refolding, Microwalk & Translational Audit ([`eval/upgrade_aso_pharma_grade_v10_1.py`](eval/upgrade_aso_pharma_grade_v10_1.py))**:
  - **n-Lorem / N=1 Sequence Hard Filtering** (poly-pyrimidine, G-run ≥ 3, homopolymer ≥ 5, dinucleotide repeat, Shannon entropy) + **Roche Decomposed Thermodynamics** (`ΔG_duplex`, `ΔG_open`, `ΔG_self`, `ΔG_dimer`, explicit `ΔG_MOE` / `ΔG_5mC` / destabilizing `ΔG_PS` penalty, 6-nt seed accessibility, and `[-38, -24] kcal/mol` affinity sweet spot).
  - **Dense 2-nt 15-bp Moving-Average Hotspot Mapping + True `ViennaRNA` `hc_add_up` (`max_bp_span = 150`) Co-Transcriptional Refolding** coupled back into `v10.1` `float32` inference to quantify `ΔProx_refold` and secondary/cryptic PAS slip-escape (`Cryptic_PAS_maxΔ`).
  - **Live Double-Strand `GGGenome` (`hg38`, `d ≤ 2` + 1-nt Bulge) × GENCODE v46 `pre-mRNA` (+ Introns + ncRNA + 5-kb Termination Window)** off-target screening with exact strand-corrected Roche **`ΔΔG_margin`**, **Ensembl/`gnomAD` common SNP (`MAF ≥ 1%`) hard disqualification**, **UCSC LiftOver `macFas5` / `mm39` cross-species alignment**, and **`MASON`-style dinucleotide-preserving GC-stratified negative controls**.

---

## Frozen Benchmarks Against SOTA

All benchmarks below are evaluated strictly on held-out **`Human chr20–22`** (`chr1–17` train, `chr18–19` val, `chr20–22` blind test; zero cross-stage leakage across both PolyASite 2.0 and ENCODE 126-RBP eCLIP) in full **`float32`**. The **single locked source of truth** for all manuscript figures and tables is [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json) (paired with standalone artifacts [`results/trenddb_confounder_control_1_1.json`](results/trenddb_confounder_control_1_1.json), [`results/chr20_22_rbp_auprc.json`](results/chr20_22_rbp_auprc.json), [`results/pharma_grade_upgrade_v10_1.json`](results/pharma_grade_upgrade_v10_1.json), and [`results/wetlab_microwalk_panel_v10_1.csv`](results/wetlab_microwalk_panel_v10_1.csv)).

### 1. Frozen Head-to-Head Comparison Against SOTA (Zero-Leakage `Human chr20–22`)

**ImmunoASO** uses **zero GENCODE exon/CDS/UTR/TES annotations and zero GTEx expression tracks**, standing on a 100% equal sequence-based footing with `APARENT2` and `Borzoi`. For **APARENT2** (`johli/aparent-resnet`), every PAS window is aligned with its strongest canonical hexamer (`AATAAA` / 11 variants) at index 70 (detected in 71.1% of PASs; cleavage site median index `90.0`, IQR `90.0–94.0`). **`APARENT2 + Motif (Calibrated)`** fits a Softmax-KL competitive head on `chr1–17` using `APARENT2` log-odds plus the exact same positional/motif features as **`PAS Motif + Softmax-KL`**. **Borzoi** (`johahi/borzoi-replicate-0`, 524-kb) is evaluated zero-shot on Tier-4 clean 2-PAS loci using strand-matched ENCODE RNA-seq (`588+` / `588-` tracks) with official inverse untransform:

| Evaluation Tier (`Human chr20–22`) | Loci n | **ImmunoASO (Pure 7-ch, 7-TTA)** r (Top-1) | **APARENT2 + Motif (CSE-70 Cal.)** r (Top-1) | **PAS Motif + Softmax-KL** r (Top-1) | **APARENT2 (CSE-70 Raw)** r (Top-1) | **Borzoi (524-kb Strand-Spec.)** r (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Unfiltered All** | 641 | **0.8713 (80.7%)** | 0.7701 (68.5%) | 0.7485 (66.6%) | 0.5584 (56.0%) | — |
| **Tier 2: High-Expression (`TPM ≥ 15`)** | 414 | **0.9024 (84.1%)** | 0.7970 (69.6%) | 0.7756 (69.3%) | 0.5639 (53.9%) | — |
| **Tier 3: Standard APA QC** | 198 | **0.8924 (85.4%)** | 0.7719 (71.2%) | 0.7366 (71.2%) | 0.6105 (58.6%) | — |
| **Tier 4: Clean 2-PAS Binary** | 79 | **0.8944 (91.1%)** | 0.8273 (84.8%) | 0.7990 (84.8%) | 0.6901 (77.2%) | 0.6286 (72.2%) |

#### Zero-Leakage `Human chr20–22` 126-RBP ENCODE eCLIP Precision–Recall Audit (`float32`, Full Dense 8-bp Resolution)

To counter optimism from AUROC alone on highly sparse eCLIP peak tracks (`1,312,768` total 8-bp bins = `641` loci × `2,048` bins, zero bin subsampling), we report exact **Average Precision (AUPRC)** alongside background positive prevalence ([`eval/audit_trenddb_confounders_and_auprc.py`](eval/audit_trenddb_confounders_and_auprc.py), [`results/chr20_22_rbp_auprc.json`](results/chr20_22_rbp_auprc.json)):

| `chr20–22` ENCODE eCLIP Cohort | Evaluated RBPs | Mean AUROC (Median) | **Mean AUPRC (Median)** | Mean Prevalence Baseline (Median) | **Mean Fold Over Random (Median)** | Notes / Representative Factors |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full Dense 8-bp (`n_pos ≥ 10`)** | `123` | `0.9230` (`0.9425`) | **`0.0271`** (`0.0162`) | `0.000735` (`0.000513`) | **`49.0×`** (`26.0×`) | Top AUPRC: `TARDBP` `0.2020` (`128.5×`), `FUBP3` `0.1952` (`175.4×`), `UPF1` `0.1814` (`26.4×`); Low-end: `TROVE2` `0.0001` (`1.8×`), `SAFB2` `0.0003` (`2.5×`) |
| **Dense `n_pos ≥ 50` (Stride-Matched)** | `118` | `0.9253` | **`0.0281`** | `0.000764` | **`42.9×`** | Reconciles 64-bp strided training eval `AUROC = 0.9254`; excludes 5 ultra-sparse RBPs (`10–49` pos bins) |
| **Core APA Factors (`CPSF6` / `CSTF2` / `CSTF2T` / `XRN2`)** | `4` | `0.8616–0.9777` | `0.0179–0.0312` | `0.000213–0.002185` | **`14.3×–84.3×`** | `CPSF6`: `AUROC=0.9777, AUPRC=0.0179 (84.3×)`; `XRN2`: `0.9708, 0.0193 (66.5×)`; `CSTF2T`: `0.9411, 0.0312 (14.3×)`; `CSTF2`: `0.8616, 0.0214 (26.1×)` |

*(Audited technical controls: (i) **FP16 → Float32 Lossless Weight Check** — reloading [`immunoaso_v10_1_causal_apa_fp16.pt`](checkpoints/v2_production/immunoaso_v10_1_causal_apa_fp16.pt) cast to `float32` reproduces all four `chr20–22` tiers and `CPSF6 LatentKO` (`0.6105`) with `|Δ| = 0.000000`; (ii) **Borzoi Strand-Separated Audit** — `+Strand n = 43: r = 0.6662, Top-1 = 79.1%`; `-Strand n = 36: r = 0.5805, Top-1 = 63.9%`; unstranded GTEx 87-tissue tracks yield `r = 0.4141, Top-1 = 64.6%`; (iii) **Honest AUPRC Bound** — because genome-wide 8-bp eCLIP peaks occupy `<0.08%` of bins (`1 in 1,360`), absolute AUPRC remains modest (`0.0271` mean; `0.0001–0.0004` on the 5 weakest factors `TROVE2`, `GARS`, `PHF6`, `SAFB2`, `HNRNPUL1`) despite `49.0×` mean enrichment over random.)*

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

To validate **RBP-to-APA attribution** against real external wet-lab RNAi perturbation experiments (`trendseq.RData`, Ogorodnikov et al., *Nature Communications* 2018, `DOI: 10.1038/s41467-018-07580-5`; `2,744` genes × `174` human RNAi knockdowns), we scored all `2,055` mapped multi-PAS TREND-DB genes across **all 18 overlapping ENCODE eCLIP ∩ TREND-DB RBPs** (`n = 36,386` total gene–RBP evaluations; [`results/trenddb_18rbp_per_gene_scores.csv.gz`](results/trenddb_18rbp_per_gene_scores.csv.gz)) and performed two formal Reviewer #2 confounder-control defenses ([`eval/audit_trenddb_confounders_and_auprc.py`](eval/audit_trenddb_confounders_and_auprc.py), locked in [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json) → `trenddb_confounder_control`):

1. **Multivariate Logistic Regression (Wald & LRT)** controlling simultaneously for expression, 3'UTR span, and PAS multiplicity (`is_affected ~ z(Score) + log1p(TPM) + log1p(UTR_span) + n_PAS` + RBP fixed effects on pooled models):

| TREND-DB Cohort (`is_affected ~ z(Score) + log1p(TPM) + log1p(UTR_span) + n_PAS`) | n (`Aff / Ctrl`) | **`LatentKO \|ΔPAU\|` β (OR)** | `LatentKO` Wald p / LRT p | **`Stage-1 MaxRBP` β (OR)** | `Stage-1 MaxRBP` Wald p / LRT p | Confounder-Controlled Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **18-RBP Full Pool (Zero Subsampling)** | `36,386` (`1,638 / 34,748`) | `+0.0019` (`1.0019`) | `0.9428` / `0.9428` (n.s.) | **`+0.0960` (`1.1007`)** | **`2.47e-04`** / **`2.70e-04`** | **Stage-1 Binding survives; pan-18 unsigned LKO is null** |
| **Non-Training `chr18–22` Full Pool** | `4,398` (`184 / 4,214`) | `+0.1197` (`1.1271`) | `0.0715` / `0.0819` (trend) | **`+0.1463` (`1.1575`)** | **`0.0369`** / **`0.0378`** | **Stage-1 survives unseen chromosomes; LKO borderline** |
| **Original Top-250 Control Pool (18-RBP)** | `6,138` (`1,638 / 4,500`) | `+0.0353` (`1.0359`) | `0.4136` / `0.4160` (n.s.) | **`+0.1015` (`1.1068`)** | **`0.0196`** / **`0.0199`** | Confirms top-250 `0.5520` LKO was TPM/UTR-confounded |
| **Original Top-250 `chr18–22` Subset** | `814` (`184 / 630`) | **`+0.1945` (`1.2147`)** | **`0.0314`** / **`0.0347`** | **`+0.3457` (`1.4130`)** | **`6.11e-04`** / **`5.27e-04`** | Both survive covariate control on unseen `chr18–22` |
| **Key Factor: `CPSF6` (Full Pool)** | `1,451` (`250 / 1,201`) | **`+0.1699` (`1.1852`)** | **`0.0156`** / **`0.0201`** | **`+0.2850` (`1.3298`)** | **`2.17e-04`** / **`2.14e-04`** | **Both survive** (strongest core CFIm68 factor) |
| **Key Factor: `KHSRP` (Full Pool)** | `2,055` (`140 / 1,915`) | `+0.1215` (`1.1292`) | `0.1608` / `0.1756` (n.s.) | **`+0.2529` (`1.2878`)** | **`0.0177`** / **`0.0162`** | **Stage-1 survives; unsigned LKO n.s.** |
| **Key Factor: `EXOSC10` (Full Pool)** | `2,055` (`65 / 1,990`) | **`+0.2456` (`1.2784`)** | **`0.0409`** / `0.0512` | `+0.0432` (`1.0442`) | `0.7326` / `0.7341` (n.s.) | **LKO Wald significant** (LRT borderline `0.0512`) |
| **Key Factor: `CSTF2T` (Full Pool)** | `2,055` (`79 / 1,976`) | `-0.0203` (`0.9799`) | `0.8736` / `0.8730` (n.s.) | `+0.1123` (`1.1189`) | `0.4107` / `0.4067` (n.s.) | **Null on both** after covariate control |

2. **Exact 1:1 Covariate-Matched Controls (`log1p(TPM)` + `log1p(UTR_span)` Nearest-Neighbor Matching, `n = 1,638` pairs)**:
   - **Balance Verification**: Affected vs. matched controls show zero residual bias on expression (`56.0` vs. `55.8 TPM`, MWU `p = 0.9456`) and 3'UTR span (`2,526` vs. `2,529 bp`, MWU `p = 0.8884`), with every individual RBP also balanced (`all balance_p > 0.86`).
   - **Honest Matched AUROC Result**: Across all 18 RBPs, **pooled `Stage-1 MaxRBP` survives (`AUROC = 0.5257, p = 5.47 × 10⁻³`; Mean `0.5186`)**, whereas **pan-18 unsigned `LatentKO |ΔPAU|` collapses to null (`Pooled = 0.5106, p = 0.1458`; Mean `0.5023`, `9/18 > 0.50`, `p = 0.593`; `Other17_LKO = 0.5057`)**. On strictly **non-training `chr18–22` matched pairs**, **both** remain strongly significant (**`LatentKO = 0.6245, p = 2.52 × 10⁻⁵`** vs. **`Stage-1 = 0.6124, p = 1.27 × 10⁻⁴`**), and individual factor matching retains significance on **`CPSF6`** (`LKO = 0.5580, p = 0.0124`; `Stage-1 = 0.5854, p = 4.77 × 10⁻⁴`), **`KHSRP`** (`LKO = 0.5714, p = 0.0195`; `Stage-1 = 0.6142, p = 4.79 × 10⁻⁴`), **`EIF4E`** (`LKO = 0.6332, p = 0.0299`), and **`NONO`** (`LKO = 0.5757, p = 0.0330`), while **`CSTF2T`** (`0.5028`), **`EXOSC10`** (`0.5453, p = 0.187`), **`PABPN1`** (`0.4197`), and 11 other RBPs are non-significant on matched unsigned `|ΔPAU|`.
   - **Primary Confounder-Proof TREND-DB Pillars**: (a) **Full-Pool Module-2 Binding (`max(rbp_prob)`)**: **`18/18` RBPs `> 0.50` (`p = 3.81 × 10⁻⁶`)**, Pooled `AUROC = 0.5542` (`p = 5.34 × 10⁻¹⁴`), test-only `chr20–22` `AUROC = 0.5696` (`p = 9.74 × 10⁻³`), surviving Wald/LRT logit (`p = 2.47 × 10⁻⁴`) and 1:1 matching (`p = 5.47 × 10⁻³`); (b) **Confounder-Free *Signed* Shortening/Lengthening Direction (`ρ(TPM) = -0.017`, `ρ(UTR) = +0.025`)**: **`13/18` RBPs (`p = 0.0481`)** predict experimental direction (`CPSF6 p = 4.66 × 10⁻³`, `U2AF1 p = 4.44 × 10⁻³` / Aff-only `ρ = +0.197, p = 3.27 × 10⁻³`, `XRN2 p = 3.71 × 10⁻²`).

---

## Pharma-Grade Steric-Blocking ASO Microwalk & Translational Panel

Using the **frozen GENCODE-free `ImmunoASO-v10.1` checkpoint** strictly in `float32` (zero retraining), we upgraded Layer 2 ([`eval/upgrade_aso_pharma_grade_v10_1.py`](eval/upgrade_aso_pharma_grade_v10_1.py)) from 6-nt sequence masking to an industrial **eSkip-Finder / n-Lorem / Roche / PFRED / MASON** steric-blocking pipeline across **15 verified pro-inflammatory autoimmune targets** (`2-nt` dense scans = `151` tiles/gene on the 5 priority targets; `6-nt` scans = `51` tiles/gene on 10 secondary autoimmune targets; `144` total candidates subjected to full `ViennaRNA` co-transcriptional refolding):

1. **n-Lorem / N=1 Sequence Hard Gates**: Rejects poly-pyrimidine tracts (`≥ 8` consecutive `C/T` or `≥ 85%` pyrimidine), G-runs (`≥ 3` consecutive `G`, preventing G4/aggregation), homopolymers (`≥ 5`), dinucleotide repeats (`≥ 4`), purine `≥ 85%`, and low Shannon entropy (`H₁ < 1.50 bits`).
2. **Explicit Roche Thermodynamic Ledger & Affinity Sweet Spot (`[-38, -24] kcal/mol`)**: Separates native `ViennaRNA` terms (`ΔG_duplex`, `ΔG_open` via `hc_add_up`, `ΔG_self`, `ΔG_dimer`) from explicit literature modification constants—never merging them into a single black-box offset—including the **phosphorothioate (PS) destabilization penalty** (`+0.15 kcal/mol/linkage` × 19 linkages = `+2.85 kcal/mol`), `2'-MOE` stabilization (`-0.35 kcal/mol/nt` = `-7.00 kcal/mol`), and `5mC` stabilization (`-0.50 kcal/mol` per `C`):

$$
\Delta G_{\mathrm{net}} = \underbrace{\Delta G_{\mathrm{duplex}} + \Delta G_{\mathrm{open}} + \max\!\left(0,\; -\Delta G_{\mathrm{self}}\right)}_{\text{Native ViennaRNA (max\_bp\_span = 150)}} \;+\; \underbrace{\Delta G_{\mathrm{MOE}}}_{-7.00} \;+\; \underbrace{\Delta G_{\mathrm{5mC}}}_{-0.50 \cdot n_{\mathrm{C}}} \;+\; \underbrace{\Delta G_{\mathrm{PS}}}_{+2.85}
$$

3. **True `ViennaRNA` `hc_add_up` Co-Transcriptional Refolding Coupling**: Forces the 20-nt ASO binding site strictly unpaired (`max_bp_span = 150`), recomputes the 800-nt flanking base-pairing probability matrix `Δbpp`, replaces Channels 5–6 in `ImmunoASO-v10.1`, and re-evaluates both **`ΔProx_refold`** and **`Cryptic_PAS_maxΔ`** (flagging any non-distal/intermediate PAS gain `≥ +0.05`).
4. **Live Double-Strand `GGGenome` (`hg38/2`, Mismatches + 1-nt Bulges) × GENCODE v46 `pre-mRNA` (+ All Introns + ncRNA + 5-kb Termination Window)**: Computes exact strand-corrected Roche specificity margin **`ΔΔG_margin = ΔG_offtarget_min − ΔG_duplex`**, **Ensembl/`gnomAD` common SNP (`MAF ≥ 1%`) hard demotion**, and **UCSC LiftOver `macFas5` (Cynomolgus) / `mm39` (Mouse)** homology (`API errors = 0` across all live queries).

### Table 2. Frozen Pharma-Grade Top-3 Microwalk & Translational Annotation Panel (`results/wetlab_microwalk_panel_v10_1.csv`)

Every active lead below (`15 / 15`) passes **all n-Lorem hard sequence gates**, sits strictly inside the **Roche affinity sweet spot (`-36.25` to `-28.55 kcal/mol`)**, forms a contiguous **`2–4 nt` stepped microwalk trio**, carries **`0` common human SNPs (`MAF < 1%`)**, **`0` RefSeq `20-mer / 1mm` off-targets**, **`0` `pre-mRNA d=0` off-targets**, and **`≤ 1` mismatch in Cynomolgus monkey (`9/15` exact `Cyno = 0`)**:

| Order ID | Target & Context (`Split`) | Offset (Step) | Sequence (`5' → 3'`, 20-nt `2'-MOE/5mC/PS`) | GC% (`CpG`) | ΔProx `raw → refold` (`ΔDist`) | `Cryptic_maxΔ` (Flag) | `ΔG_net` (`dup / open / self`) | `Seed` Unp | `RefSeq` `20/1m/17` | `pre-mRNA` `d0/d1/d2` (`Bulge`) | Roche `ΔΔG_margin` (Worst Off-Target) | Max SNP `MAF` (`≥1%`) | `Cyno` / `Mouse` mm |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IASO-IFNAR1-MW1`** | **`IFNAR1`** Tier-1 SLE (`chr21` ZL) | `-12` | `AAACGTTTGTCTCAACTCTT` | 35% (`1`) | `-0.1272 → -0.1345` (`+0.0045`) | `0.0454` (Clean) | **`-34.35`** (`-29.2/+1.5/0.0`) | `0.67` | `0/0/0` | **`0/0/29`** (`23`) | **`+2.0`** (`LAPTM4A d=2`) | `0.00060` (No) | **`0`** / Unmap |
| **`IASO-IFNAR1-MW2`** | **`IFNAR1`** Tier-1 SLE (`chr21` ZL) | `-10` (`+2`) | `GGAAACGTTTGTCTCAACTC` | 45% (`1`) | `-0.0877 → -0.0970` (`+0.0034`) | `0.0332` (Clean) | **`-36.25`** (`-32.9/+3.3/0.0`) | `0.67` | `0/0/0` | **`0/0/20`** (`14`) | **`+3.8`** (`ENSG00000280604 d=2`) | `0.00060` (No) | **`0`** / Unmap |
| **`IASO-IFNAR1-MW3`** | **`IFNAR1`** Tier-1 SLE (`chr21` ZL) | `-8` (`+2`) | `TAGGAAACGTTTGTCTCAAC` | 40% (`1`) | `-0.0614 → -0.0955` (`+0.0034`) | `0.0331` (Clean) | **`-33.45`** (`-31.3/+4.0/0.0`) | `0.67` | `0/0/0` | **`0/0/13`** (`9`) | **`+3.5`** (`METAZOA_SRP d=2`) | `0.00060` (No) | **`0`** / Unmap |
| **`IASO-IFNAR2-MW1`** | **`IFNAR2`** Tier-1 SLE (`chr21` ZL) | `-34` | `GCTCTTTATTTTCTACATAA` | 25% (`0`) | `-0.2448 → -0.2536` (`+0.1530`) | `0.0622` (Flag) | **`-31.25`** (`-25.8/+0.7/0.0`) | `0.71` | `0/0/1` | `0/21/95` (`68`) | `+0.1` (`Y_RNA d=2`) | `0.00019` (No) | `1` / Unmap |
| **`IASO-IFNAR2-MW2`** | **`IFNAR2`** Tier-1 SLE (`chr21` ZL) | `-32` (`+2`) | `TTGCTCTTTATTTTCTACAT` | 25% (`0`) | `-0.2455 → -0.2562` (`+0.1552`) | `0.0623` (Flag) | **`-31.45`** (`-26.1/+0.8/0.0`) | `0.56` | `0/0/1` | `0/10/208` (`144`) | **`-0.1`** ⚠ (`U3 d=2`) | `0.00020` (No) | `1` / Unmap |
| **`IASO-IFNAR2-MW3`** | **`IFNAR2`** Tier-1 SLE (`chr21` ZL) | `-30` (`+2`) | `GTTTGCTCTTTATTTTCTAC` | 30% (`0`) | `-0.2511 → -0.2560` (`+0.1560`) | `0.0611` (Flag) | **`-33.05`** (`-26.9/0.0/0.0`) | `0.72` | `0/0/0` | `0/8/136` (`81`) | **`-0.1`** ⚠ (`TNFRSF10A d=1`) | `0.00020` (No) | `1` / Unmap |
| **`IASO-IKZF1-MW1`** | **`IKZF1`** Tier-1 SLE GWAS Hub | `-22` | `GTATTCGTTGCATTTATTTG` | 30% (`1`) | `-0.3378 → -0.4751` (`+0.1480`) | `0.1221` (Flag) | **`-29.25`** (`-26.1/+1.3/-0.7`) | `0.66` | `0/0/0` | `0/5/44` (`37`) | **`+1.8`** (`Y_RNA d=2`) | `0.00047` (No) | `1` / `4` |
| **`IASO-IKZF1-MW2`** | **`IKZF1`** Tier-1 SLE GWAS Hub | `-20` (`+2`) | `GAGTATTCGTTGCATTTATT` | 30% (`1`) | `-0.3690 → -0.4993` (`+0.1479`) | `0.1245` (Flag) | **`-31.65`** (`-27.1/+0.1/-0.5`) | `0.66` | `0/0/0` | **`0/0/18`** (`16`) | **`+3.8`** (`Y_RNA d=2`) | `0.00047` (No) | `1` / `4` |
| **`IASO-IKZF1-MW3`** | **`IKZF1`** Tier-1 SLE GWAS Hub | `-18` (`+2`) | `CAGAGTATTCGTTGCATTTA` | 35% (`1`) | `-0.3570 → -0.4868` (`+0.1423`) | `0.1250` (Flag) | **`-34.45`** (`-29.3/0.0/-0.5`) | `0.53` | `0/0/0` | **`0/0/19`** (`16`) | **`+4.6`** (`METAZOA_SRP d=2,b`) | `0.00047` (No) | `1` / `4` |
| **`IASO-MAPK1-MW1`** | **`MAPK1`** RA-Only (`chr22` ZL) | `+6` | `AACACTGAATCTTAACATGA` | 30% (`0`) | `-0.2796 → -0.2486` (`+0.0108`) | `0.1645` (Flag) | **`-32.55`** (`-28.4/+2.0/0.0`) | `0.50` | `0/0/0` | `0/2/68` (`56`) | **`+2.4`** (`ANKS1B d=2`) | `0.00985` ⚠ | **`0`** / **`2`** |
| **`IASO-MAPK1-MW2`** | **`MAPK1`** RA-Only (`chr22` ZL) | `+10` (`+4`) | `AAGCAACACTGAATCTTAAC` | 35% (`0`) | `-0.2749 → -0.2320` (`+0.0102`) | `0.1530` (Flag) | **`-35.55`** (`-29.7/+0.8/0.0`) | `0.62` | `0/0/0` | **`0/0/43`** (`28`) | **`+2.0`** (`Y_RNA d=2`) | `0.00019` (No) | **`0`** / **`2`** |
| **`IASO-MAPK1-MW3`** | **`MAPK1`** RA-Only (`chr22` ZL) | `+12` (`+2`) | `GAAAGCAACACTGAATCTTA` | 35% (`0`) | `-0.2311 → -0.1855` (`+0.0083`) | `0.1221` (Flag) | **`-34.95`** (`-29.9/+1.1/0.0`) | `0.71` | `0/0/0` | `0/3/55` (`44`) | **`+1.6`** (`U3 d=1`) | `0.00019` (No) | **`0`** / **`2`** |
| **`IASO-CD40-MW1`** | **`CD40`** Secondary (`chr20` ZL) | `-52` | `CTAATTTTATTTAGCCAGTC` | 30% (`0`) | `-0.2503 → -0.3690` (`+0.1021`) | `0.1555` (Flag) | **`-31.35`** (`-27.1/+1.4/-0.5`) | `0.88` | `0/0/0` | `0/4/49` (`33`) | **`+2.8`** (`MTREX d=2,b`) | `0.00090` (No) | **`0`** / `5` |
| **`IASO-CD40-MW2`** | **`CD40`** Secondary (`chr20` ZL) | `-50` (`+2`) | `TTCTAATTTTATTTAGCCAG` | 25% (`0`) | `-0.4758 → -0.4889` (`+0.1115`) | `0.2624` (Flag) | **`-30.25`** (`-25.4/+0.2/-0.6`) | `0.88` | `0/0/0` | `0/1/64` (`50`) | **`-0.2`** ⚠ (`SNORA75 d=2`) | `0.00090` (No) | **`0`** / `4` |
| **`IASO-CD40-MW3`** | **`CD40`** Secondary (`chr20` ZL) | `-48` (`+2`) | `TATTCTAATTTTATTTAGCC` | 20% (`0`) | `-0.4834 → -0.4874` (`+0.0993`) | `0.2753` (Flag) | **`-28.55`** (`-23.5/0.0/-0.6`) | `0.90` | `0/0/0` | `0/5/74` (`61`) | **`+2.5`** (`U8 d=1`) | `0.00090` (No) | **`0`** / Unmap |
| `IASO-CTRL-NT-LOWGC` | **MASON Neg Ctrl** (`30–40%` GC) | `N/A` | `CAATCAAGACTAACAGACAA` | **35%** (`0`) | `0.0000` | `0.0000` | **`N/A`** (`self=0.0, dim=-0.3`) | `N/A` | `0/0/0` | **`0/0/44`** (`37`) | `N/A` (`Stealth=1.00`) | `N/A` | `N/A` |
| `IASO-CTRL-NT-MIDGC` | **MASON Neg Ctrl** (`45–55%` GC) | `N/A` | `CAAGAGCTGACAAAGGACCA` | **50%** (`0`) | `0.0000` | `0.0000` | **`N/A`** (`self=0.0, dim=-4.9`) | `N/A` | `0/0/0` | **`0/0/36`** (`29`) | `N/A` (`Stealth=1.00`) | `N/A` | `N/A` |
| *`REF-CTRL-MALAT1`* | *Separate Nuclear Delivery Pos Ref* | *`N/A`* | *Standard N=1 `MALAT1` 5-10-5 Gapmer* | *Ref* | *`N/A` (RNase H1 delivery well only)* | *`N/A`* | *`N/A`* | *`N/A`* | *`N/A`* | *Separate from APA panel* | *Verifies nuclear gymnotic/lipid uptake* | *`N/A`* | *`N/A`* |

*(Table 2 Medicinal-Chemistry, Translational & Negative-Finding Footnotes: (i) **Full `5mC` Neutralization of `CpG`** — every sequence is specified with uniform **2'-O-MOE + 5-methylcytosine (5mC) + phosphorothioate (PS)** chemistry; the single `CpG` dinucleotide present in `IASO-IFNAR1-MW1..3` and `IASO-IKZF1-MW1..3` is fully 5-methylated (`5mC`) to abolish `TLR9`-mediated innate immune sensing; (ii) **2'-MOE Compensation for AU-Rich PAS Core Low GC** — canonical polyadenylation signals (`AAUAAA` / flanking USE/DSE) are inherently AU-rich (`20–35%` GC), yielding modest native RNA/RNA duplexes (`ΔG_duplex = -23.5` to `-29.9 kcal/mol`), which uniform 2'-MOE (`-7.00 kcal/mol`) + 5mC (`-1.0` to `-2.5 kcal/mol`) elevates into the Roche `[-38, -24] kcal/mol` sweet spot even after paying the `+2.85 kcal/mol` PS destabilization penalty—whereas higher-GC flanking tiles (`≥ 50%` GC, e.g. `IFNAR2 -6..-12` or `MAPK1 +18..+20`) drop below `-40 kcal/mol` and trigger Roche over-binding warnings; (iii) **Critical Real-World Clinical Disqualifications Caught by PFRED & pre-mRNA Audits** — (a) **9/12 audited `IFNAR2` tiles spanning `-24..-6 nt` and `+30 nt`** (including the prior v1.0 lead `off=-24` `TGTACTGTTTGCTCTTTATT` and `-20..-14`) overlap high-frequency human polymorphisms **`rs3216172` (`MAF = 49.06%`)** and **`rs9984273` (`MAF = 40.84%`)** and were **automatically disqualified**, shifting the microwalk to SNP-free `-34/-32/-30 nt` (`MAF ≤ 0.0002`, `Cyno = 1 mm`) at the honest trade-off of tighter AU-rich off-target margins (`ΔΔG = +0.1 / -0.1 / -0.1 kcal/mol`, `pre-mRNA d1 = 8–21`, `MW1/MW2 RefSeq 17-mer = 1`); (b) **`MAPK1 off=+16`** (`AGAGGAAAGCAACACTGAAT`) was **disqualified** after live `GGGenome` caught **`2` exact `d=0` pre-mRNA/intronic off-target hits (`METAZOA_SRP`, `ΔΔG_margin = 0.0 kcal/mol`)** invisible to mature RefSeq mRNA screening (`0/0/0`); (c) **`IASO-MAPK1-MW1` (`+6`)** carries a borderline `max_maf = 0.00985` (`0.985%`, just below `1.0%`), whereas `+10/+12` are strictly rare (`0.00019`); (d) **`IASO-CD40-MW2` (`-50`)** shows `ΔΔG_margin = -0.2 kcal/mol` against `SNORA75(d=2)` while flanking `-52/-48` maintain `+2.8 / +2.5 kcal/mol`; (iv) **Co-Transcriptional Refolding & Intermediate/Cryptic PAS Slip-Escape Boundary** — only **`IFNAR1` (`-12/-10/-8`)** is 100% cryptic-escape free (`max +0.033–0.045 < 0.05`) alongside `0/0` `pre-mRNA d≤1` and `Cyno = 0`; **`IFNAR2` (`-34/-32/-30`)** shows mild intermediate PAS gain (`+0.061–0.062`) dominated `2.5×` by distal `dPAS` (`+0.153–0.156`); **`IKZF1` (`-22/-20/-18`)** splits shifted mass between `dPAS` (`+0.142–0.148`) and an intermediate PAS (`+0.122–0.125`); **`MAPK1`** (`ΔDist +0.008–0.011` vs. intermediate `+0.122–0.165`) and **`CD40`** (`ΔDist +0.099–0.112` vs. intermediate `+0.156–0.275`) exhibit substantial intermediate-PAS slip-escape requiring wet-lab 3'RACE verification; (v) **Cross-Species & Control Partitioning** — `IFNAR1` and `IFNAR2` 3'UTR PAS windows are `Unmapped` in mouse `mm39` (primate-divergent), requiring human primary PBMC/B/T *ex vivo* assays and Cynomolgus NHP toxicology (`Cyno = 0` on `IFNAR1/MAPK1/CD40`, `Cyno = 1` on `IFNAR2/IKZF1`); `MASON` controls `IASO-CTRL-NT-LOWGC` (`35%` GC, `G=2`) and `IASO-CTRL-NT-MIDGC` (`50%` GC, `G=5`) preserve dinucleotide statistics with `ΔG_self = 0.0`, `Stealth = 1.00`, `pre-mRNA d≤1 = 0`, and `ΔG_net = N/A`, while `REF-CTRL-MALAT1` is strictly partitioned as a parallel-well nuclear transfection reference.)*

---

## Scientific Scope & Limitations

1. **Computational Prioritization & Wet-Lab Validation**: While **ImmunoASO** is validated against held-out human multi-PAS loci (`chr20–22` PAU + full dense 8-bp 126-RBP AUROC/AUPRC), primary human CD4+ T-cell 3'aQTLs, external wet-lab RNAi knockdowns (`TREND-DB`), and live industrial off-target/SNP/NHP audits, direct wet-lab ASO testing (3'RACE/RT-qPCR to confirm distal vs. intermediate PAS usage, Western blot, and TLR7/8 IFN-α safety assays) remains mandatory prior to therapeutic claims.
2. **Variant-Level, AUPRC & Latent Intervention Boundaries**: Inside the proximal cis-window (`≤ 90 bp`, `float32`, exact `n = 350` paired overlap), **ImmunoASO** (`54.6%`, `Top-Q 68.2%`) and `APARENT2` (`56.6%`, `Top-Q 68.2%`) are statistically indistinguishable (`McNemar p = 0.6084`), whereas un-fine-mapped distal CD4+ T-cell 3'aQTLs (`150–2,000 bp`) remain non-significant due to LD dilution (`ρ = 0.0187`, `p = 0.727`). On sparse 8-bp ENCODE eCLIP peaks (`0.0735%` prevalence), mean AUPRC is `0.0271` (`49.0×` over random), with ultra-sparse tracks (`TROVE2`, `SAFB2`) remaining near baseline (`0.0001–0.0003`). In Module-2 single-channel `LatentKO`, unsigned `|ΔPAU|` magnitude does **not** survive full-pool Wald/LRT covariate adjustment (`β = +0.0019, p = 0.9428`) or 1:1 `(TPM, UTR_span)` matching across all 18 RBPs (`Mean AUROC = 0.5023`, `Pooled = 0.5106, p = 0.1458`), persisting primarily on non-training `chr18–22` (`Matched AUROC = 0.6245, p = 2.52 × 10⁻⁵`) and `CPSF6` / `KHSRP` / `EXOSC10`; confounder-proof pan-18-RBP signal resides in **Module-2 Stage-1 binding (`18/18` RBPs, Wald `p = 2.47 × 10⁻⁴`, 1:1 matched `p = 5.47 × 10⁻³`)** and **signed shortening/lengthening direction (`13/18` RBPs, `p = 0.0481`)**.
3. **Decoupling of Gapmer Chemistry Models**: An auxiliary Graph Transformer benchmarked on `ASO Atlas 2.0` (`results/aso_atlas_chemgt_summary.json`, `r = 0.5162` on unseen Gapmer targets) is **intentionally decoupled** from steric-blocking ASO ranking because `ASO Atlas 2.0` predominantly contains RNase H1-recruiting Gapmers, making full-2'-MOE steric-blocking ASOs out-of-distribution (OOD).
4. **Co-Transcriptional, Off-Target & Delivery Boundaries**: While `ViennaRNA` `hc_add_up` (`max_bp_span = 150`) explicitly couples ASO-induced local RNA refolding into `v10.1` inference and `GGGenome` covers human `pre-mRNA` introns + 5-kb termination windows + 1-nt bulges, *in silico* thermodynamic terms (`ΔG_MOE = -0.35`, `ΔG_5mC = -0.50`, `ΔG_PS = +0.15 kcal/mol`) remain literature-calibrated approximations and do not replace empirical melting-temperature (`T_m`) or RNA-seq transcriptome-wide off-target profiling. Full-PS backbones retain non-specific protein-binding/complement risks, and naked PS-ASOs exhibit low gymnotic uptake in primary B/T lymphocytes.

---

## Installation & Reproducibility

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO
pip install -r requirements.txt
pip install -e .

# Build C++17 + OpenMP acceleration kernels (immunoaso/csrc/immunoaso_core.cpp)
python build_cpp.py
pytest tests/
```

```bash
# === CausalAPA-v2 (Latest — Phase 1 to Phase 4, Strict float32) ===
# 1. Pillar 4A: 100% Blind Wet-Lab APA-ASO Benchmark (fair MC16 marginalization)
IMMUNOASO_ROOT=$(pwd) python eval/eval_phase4_pillar4_wetlab_blind.py --mask-mode mc16

# 2. Pillar 4B: Borzoi 524-kb Fixed (--rc + official old_transform=True) + Unified 4-SOTA 3'aQTL
IMMUNOASO_ROOT=$(pwd) python eval/eval_phase4_borzoi_fixed_hpc.py --device cuda --out results/borzoi_524kb_qtl_scores.json
IMMUNOASO_ROOT=$(pwd) python eval/eval_phase4_unified_4sota_3aqtl.py

# 3. Pillar 4C: Autoimmune B-Cell 5-Target Pharma Panel Refresh (true 20-nt hc_add_up + MC16)
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --device auto --mask-mode mc16

# === Legacy ImmunoASO-v10.1 Reproduction ===
IMMUNOASO_ROOT=$(pwd) python train/v2_production/train_v10_causal_apa.py
IMMUNOASO_ROOT=$(pwd) python eval/benchmark_v10_1_final_closure.py
IMMUNOASO_ROOT=$(pwd) python eval/audit_trenddb_confounders_and_auprc.py --phase local
IMMUNOASO_ROOT=$(pwd) python eval/audit_trenddb_confounders_and_auprc.py --phase gpu
IMMUNOASO_ROOT=$(pwd) python eval/upgrade_aso_pharma_grade_v10_1.py --phase gpu
IMMUNOASO_ROOT=$(pwd) python eval/upgrade_aso_pharma_grade_v10_1.py --phase local
```

---

## Key References

- Ogorodnikov A. et al. Transcriptome 3'end organization by PCF11 links alternative polyadenylation to formation and neuronal differentiation of neuroblastoma (TREND-DB). *Nature Communications* 9, 5331 (2018).
- Leung M.K.K., Delong A. & Frey B.J. Inference of the human polyadenylation code. *Bioinformatics* (2018).
- Linder J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* (2022).
- Linder J. et al. Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics* (2025).
- Li L. et al. Immune-response 3'UTR alternative polyadenylation quantitative trait loci contribute to variation in human complex traits and diseases. *Nature Communications* 14, 8347 (2023).
- Herrmann C.J. et al. PolyASite 2.0: a consolidated atlas of polyadenylation sites from 3' end sequencing. *Nucleic Acids Research* (2020).
- Chiba S. et al. eSkip-Finder: a machine learning-based web application and database to identify the optimal sequences of antisense oligonucleotides for exon skipping. *Nucleic Acids Research* 49, W193–W198 (2021).
- Hagedorn P.H. et al. Managing the sequence-specificity of antisense oligonucleotides in drug discovery. *Nucleic Acids Research* 46, 5366–5380 (2018).
- Sciabola S. et al. PFRED: A computational platform for siRNA and antisense oligonucleotides design. *PLOS ONE* 16, e0238753 (2021).
- Aartsma-Rus A. et al. Consensus guidelines for the design and in vitro preclinical efficacy testing of N-of-1 exon skipping antisense oligonucleotides. *Nucleic Acids Research* 51, 9073–9086 (2023).
- Vickers T.A. et al. Redirecting polyadenylation site selection with 2'-MOE antisense oligonucleotides. *Nucleic Acids Research* (2001).
- Tian B. Modulating the cleavage and polyadenylation site. *RNA* (2026).

---

## Citation

```bibtex
@software{immunoaso2026,
  title   = {ImmunoASO: GENCODE-Free Causal Multi-Scale APA Oracle and Pharma-Grade Steric-Blocking ASO Design Framework},
  author  = {ImmunoASO Contributors},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```
