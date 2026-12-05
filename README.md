# ImmunoASO

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![C++17 OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)](build_cpp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**ImmunoASO** is a single unified end-to-end causal model (`1.33M` trainable parameters in one checkpoint, paired with a frozen 126-RBP foundation encoder) for modeling human alternative polyadenylation (APA) across cis-regulatory sequences, endogenous multi-PAS loci, RNA-binding protein (RBP) knockdown interventions (`do(RBP = 0)`), and biophysical steric-blocking antisense oligonucleotide perturbations (`do(ASO)`), together with an autoimmune steric-blocking ASO safety and off-target screening pipeline.

<p align="center">
  <img src="docs/figures/placeholder_main_figure.svg" width="96%" alt="Placeholder for ImmunoASO four-pillar overview schematic">
</p>

*Figure 1 (placeholder). Overview of the unified ImmunoASO architecture, jointly coupling cis-regulatory encoding, endogenous multi-PAS competition, interventional RBP knockdowns, and zero-shot biophysical ASO steric perturbation.*

---

## Architecture Overview

**ImmunoASO** is trained end-to-end as **one unified neural model** ([`ImmunoASOUnified`](immunoaso/models/causal_apa_v2.py), `1,333,651` trainable parameters saved in a single checkpoint `checkpoints/causal_v2/immunoaso_unified_best_ema.pt`, trained via [`train/causal_v2/train_immunoaso_unified.py`](train/causal_v2/train_immunoaso_unified.py)) and evaluated in strict IEEE `float32` (TF32 disabled; `float64` softmax for multi-PAS variant and ASO aggregation):

1. **Bundled Cis-Regulatory Encoder (`1.03M` parameters)**: A pure-local 205-nt dilated residual CNN aligned at the canonical cleavage signal element (index 70) and jointly trained with massively parallel reporter assay (MPRA) replay alongside endogenous and interventional supervision. Library-specific distal bias terms are discarded at inference, and pointwise cis logits (`term1_cis = alpha_cis * f_cis + alpha_band * f_cis_band`, `alpha_cis, alpha_band > 0`) are added strictly outside cross-PAS attention (`∂term2_geo / ∂f_cis = 0`), guaranteeing monotonicity when perturbing an individual PAS.
2. **Opaque-Branch-Free Endogenous Multi-PAS Geometry (`use_h1kb = False`)**: Replaces any opaque 1,280-dim black-box embedding with exact `int64` genomic-distance pairwise attention (`0.0 bp` coordinate error) over 9-column locus geometry, 8 local cis-motif statistics, and gated 126-RBP binding probabilities from the frozen 1,024-nt ENCODE eCLIP encoder ([`immunoaso/models/rbp_encoder.py`](immunoaso/models/rbp_encoder.py), pretrained on `chr1–17`), conditioned on organ-balanced GTEx (Z-scores standardized strictly on the 44 training tissues), PolyASite 2.0, and primary human immune cell states with zero held-out tissue peeking.
3. **Interventional `do(RBP = 0)` Operator**: Implements exact Pearl counterfactual RBP removal (no universal shortening bias; positive `gamma_rbp[CPSF6] = +0.0622`; zero knockdown gradient into `gamma_rbp` or the decoupled observational global-length head) plus biophysical operators for 10 non-eCLIP core cleavage-and-polyadenylation (CPA) subunits and covariate-deconfounded affectedness heads trained on TREND-DB and LABRAT RNAi perturbations. Twenty unseen eCLIP RBPs (`max_residual = 0.0`, `max_delta_kd_cell = 0.0` verified) and six held-out GTEx tissues are strictly excluded from training and checkpoint selection.
4. **Zero-Shot Biophysical `do(ASO)` Operator & Native Kernels**: Zero-parameter steric-blocking operator ([`immunoaso/models/aso_operator.py`](immunoaso/models/aso_operator.py)) combining 37 °C statistical-mechanical duplex occupancy (`M1`, `RT = 0.61632 kcal/mol`, `mu_hyb = -16.0 kcal/mol`), full 20-nt per-base `ViennaRNA` partition-function opening energy (`M2`, `ΔG_open = max(0, PF_con - PF_wt)`, `max_bp_span = 150`), and pure neural `MC16` 126-RBP steric eviction (`M3`, zero blanket cap, zero `h_1kb` branch, and zero asymmetric `ds_refold` injection). Feature extraction, off-target scanning, and thermodynamics post-processing are accelerated `2.1×–95.2×` (`max_abs_diff = 0`) by C++17/OpenMP kernels ([`immunoaso/csrc/immunoaso_core.cpp`](immunoaso/csrc/immunoaso_core.cpp), [`immunoaso/accel.py`](immunoaso/accel.py)).

---

## Benchmark Summary

All figures and metrics below are generated directly from the locked JSON/CSV artifacts in [`results/`](results/) by the **single unified `ImmunoASO` checkpoint** (`checkpoints/causal_v2/immunoaso_unified_best_ema.pt`), evaluated in strict IEEE `float32` (`float64` softmax) without post-hoc sign flipping. Training chromosomes (`chr1–17`) are strictly separated from held-out test chromosomes (`chr20–22`), and all 12 blind wet-lab ASO genes are permanently excluded from APA training supervision. All benchmark bar charts are publication-grade vector figures reproducible via [`scripts/plot_readme_nature_benchmarks.py`](scripts/plot_readme_nature_benchmarks.py).

### 1. Cis-Regulatory MPRA Variant Effects & Endogenous Multi-PAS Accuracy

<p align="center">
  <img src="docs/figures/%E9%A1%BA%E5%BC%8FMPRA%E5%8F%98%E5%BC%82%E7%9B%B8%E5%85%B3%E6%80%A7%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="70%" alt="Cis MPRA human variant Pearson correlation comparison across ImmunoASO, APARENT2, and PolyaStrength">
</p>

*Figure 2. Cis-regulatory variant effect correlation (Pearson `r`) on 21,734 measured human polyadenylation MPRA variants, comparing unified `ImmunoASO` (`All r = 0.8842`, `ρ = 0.6172`; `SNV n = 17,591`, `r = 0.7350`; `CFIm TGTA n = 4,141`, `r = 0.9632`, `ρ = 0.8766`) against official `APARENT2 [80:110]` (`0.8834 / 0.7401 / 0.9606`) and `PolyaStrength` (`0.8135 / 0.6431 / 0.8826`). Vector PDF: [顺式MPRA变异相关性对比.pdf](docs/figures/%E9%A1%BA%E5%BC%8FMPRA%E5%8F%98%E5%BC%82%E7%9B%B8%E5%85%B3%E6%80%A7%E5%AF%B9%E6%AF%94.pdf); source artifacts: [`causal_v2_phase1_v2_reviewer_clean_4sota.json`](results/causal_v2_phase1_v2_reviewer_clean_4sota.json), [`immunoaso_unified_gate_results.json`](results/immunoaso_unified_gate_results.json).*

- **Endogenous & Cross-Tissue APA (`chr20–22`, `721` PolyASite 2.0 loci, zero held-out peeking)**: Unified `ImmunoASO` achieves static `WUI r = 0.7436` (`ρ = 0.7300`), `PAU r = 0.8182`, and `KL = 0.4147`; primary immune direction accuracy reaches `81.4%` on `Naive T vs. Naive B` (`>= 0.10`, `ρ = 0.412`) and `68.3%` (`>= 0.05`) / `69.9%` (`>= 0.10`) on `CD4 Stim vs. Naive`. Across 6 strictly held-out GTEx tissues, gene-demeaned `ρ = 0.4432` (`Brain_BA9 vs. Liver = 77.0%`, `Brain_BA9 vs. Spleen = 81.7%`; empirical tissue-mean constant baseline `ρ = 0.4864`; within-pair gene-specific `mean_pair_rho = +0.0341`, `Colon vs. Spleen = 16.3%`; [`immunoaso_unified_gate_results.json`](results/immunoaso_unified_gate_results.json)).

### 2. Interventional `do(RBP = 0)` Knockdown Perturbations (`chr20–22`)

<p align="center">
  <img src="docs/figures/%E5%9B%A0%E6%9E%9CRBP%E6%95%B2%E9%99%8D%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="70%" alt="Interventional do(RBP = 0) knockdown direction accuracy on held-out chromosomes chr20-22">
</p>

*Figure 3. Interventional `do(RBP = 0)` knockdown direction accuracy on held-out `chr20–22` loci without universal shortening bias (dashed line: 50% chance). Dark blue denotes seen RBPs (`TREND-DB seen eCLIP`: `72.1%`, `93/129`, `p = 2.7e-7`, `ρ = +0.415`; `Core CPA 14`: `71.1%`, `199/280`, `p = 6.3e-13`, `ρ = +0.481`, led by `CPSF6 94.4%` and `NUDT21 89.6%`; pure shared-activity no-residual ablation `55.8%`). Sky blue denotes strictly held-out zero-shot RBPs (`TREND unseen`: `54.1%`, `20/37`; `LABRAT unseen`: `54.1%`, `230/425`, `p = 0.0495`, strong shifts `56.8%`, `p = 0.0355`; `0/12` degenerate unseen RBPs; `MATR3 73.0% / ρ = +0.441`, `XRN2 strong 67.6%`, `HNRNPC 63.6%`). 1:1 covariate-matched affectedness AUROCs remain modest (`0.5016–0.5844`). Vector PDF: [因果RBP敲降方向准确率对比.pdf](docs/figures/%E5%9B%A0%E6%9E%9CRBP%E6%95%B2%E9%99%8D%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94.pdf); source artifact: [`immunoaso_unified_gate_results.json`](results/immunoaso_unified_gate_results.json).*

### 3. Unified 100%-Paired Zero-Shot Immune 3'aQTL Direction Accuracy

<p align="center">
  <img src="docs/figures/%E5%85%8D%E7%96%AB%E7%BB%86%E8%83%9E3%E7%AB%AFaQTL%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="88%" alt="100%-paired zero-shot immune 3'aQTL direction accuracy across five models and three cohorts">
</p>

*Figure 4. Zero-shot 3'aQTL direction accuracy across 100%-paired independent lead loci (`373/373` total; dashed line: 50% chance). Unified `ImmunoASO` ranks #1 on `EBV-LCL` (`78.4%`, `69/88`, `ρ = 0.562`, `strict_tandem 79.2%`, blind `chr20–22 80.0%`) and `Primary Naive B` (`75.9%`, `44/58`, `ρ = 0.575`, `strict_tandem 82.4%`, blind `chr20–22 83.3%`). On `Primary CD4+ T` (`n = 227`), 524-kb `Borzoi` (`unclip=False`, `--rc`) ranks #1 at `69.6%` (`158/227`; unadjusted two-sided McNemar `p = 0.0275`, `BH-FDR = 0.110` vs. `ImmunoASO 60.4%`, blind `chr20–22 70.0%`), driven primarily by `potential_ALE` loci (`72.4%` vs. `58.6%`). Vector PDF: [免疫细胞3端aQTL方向准确率对比.pdf](docs/figures/%E5%85%8D%E7%96%AB%E7%BB%86%E8%83%9E3%E7%AB%AFaQTL%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94.pdf); source artifact: [`causal_v2_phase4_unified_4sota_3aqtl.json`](results/causal_v2_phase4_unified_4sota_3aqtl.json).*

<details>
<summary>Exact 3'aQTL numeric table & internal component ablations (same unified checkpoint)</summary>

| Model | GEUVADIS LCL (`n = 88/88`) | Primary CD4+ T (`n = 227/227`) | Primary Naive B (`n = 58/58`) |
| :--- | :---: | :---: | :---: |
| **ImmunoASO** | **78.4%** (`69/88`, `ρ = 0.562`; `strict_tandem 79.2%`) | 60.4% (`137/227`, `ρ = 0.313`; `chr20–22 70.0%`) | **75.9%** (`44/58`, `ρ = 0.575`; `strict_tandem 82.4%`) |
| APARENT2 `[80:110]` | 72.7% (`64/88`, `ρ = 0.571`) | 59.9% (`136/227`, `ρ = 0.266`) | 69.0% (`40/58`, `ρ = 0.450`) |
| APARENT2 `[77:127]` | 72.7% (`64/88`, `ρ = 0.560`) | 60.4% (`137/227`, `ρ = 0.282`) | 67.2% (`39/58`, `ρ = 0.386`) |
| PolyaStrength (`T = 2.0`) | 76.1% (`67/88`, `ρ = 0.551`) | 57.3% (`130/227`, `ρ = 0.212`) | 65.5% (`38/58`, `ρ = 0.314`) |
| **Borzoi 524-kb Immune** (`uF, --rc`) | 72.7% (`64/88`, `ρ = 0.480`; `strict_tandem 77.4%`) | **69.6%** (`158/227`, `ρ = 0.398`; `ALE 72.4%`) | 72.4% (`42/58`, `ρ = 0.487`) |
| *Ablation: ImmunoASO (`Cis-Only`)* | 73.9% (`65/88`, `ρ = 0.560`) | 62.6% (`142/227`, `ρ = 0.335`) | 72.4% (`42/58`, `ρ = 0.580`) |
| *Ablation: ImmunoASO (`Term1+2`, no cell state)* | 77.3% (`68/88`, `ρ = 0.574`) | 61.2% (`139/227`, `ρ = 0.321`) | 75.9% (`44/58`, `ρ = 0.566`) |

</details>

### 4. Blind Wet-Lab APA-ASO Perturbation (Pure-Neural `MC16` Fair Track)

<p align="center">
  <img src="docs/figures/%E7%9B%B2%E6%B5%8B%E6%B9%BF%E5%AE%9E%E9%AA%8CASO%E6%80%A7%E8%83%BD%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="88%" alt="Blind wet-lab APA-ASO pure-neural MC16 AUROC comparison across ImmunoASO, APARENT2, and PolyaStrength">
</p>

*Figure 5. Zero-shot blind wet-lab APA-ASO AUROC under identical on-manifold `MC16` marginalization with 37 °C partition-function `ΔG_open` and zero external `ds_refold` (dashed line: 0.50 chance). Across pooled binary slices (`Human-24`, `Targeted-19` excluding 5 non-targeting controls, `True-Tgt-17` excluding 2 mismatch controls), `APARENT2 [77:127]` (`0.958 / 0.923 / 0.885`) and `PolyaStrength` (`0.951 / 0.910 / 0.865`) lead, whereas unified `ImmunoASO M3` (`0.916 / 0.846 / 0.769`) ties #1 on multi-PAS redirection `GrpA PAU` (`1.000`, `n = 15`) and `DUX4` (`0.875 / +0.300`; `NEAT1` 5-walk `+0.700`; segregated `Mouse-5` `0.75`, `3/4` WUI hits). Adding 100%-symmetric `ds_refold` raises `ImmunoASO M3` to `0.9301 / 0.8718 / 0.8077` (`NEAT1 +1.000`) and `APARENT2 [77:127]` to `0.9790 / 0.9615 / 0.9423`. Vector PDF: [盲测湿实验ASO性能对比.pdf](docs/figures/%E7%9B%B2%E6%B5%8B%E6%B9%BF%E5%AE%9E%E9%AA%8CASO%E6%80%A7%E8%83%BD%E5%AF%B9%E6%AF%94.pdf); source artifact: [`causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json).*

<details>
<summary>Exact blind wet-lab ASO table & biophysical operator ablation ladder (M0–M3)</summary>

| Model / Operator Step (`MC16`, Pure-Neural Track) | Human-24 | Targeted-19 | True-Targeted-17 | GrpA PAU | `SELE` WUI | `NEAT1` 5-Walk `ρ` | `DUX4` 6-AUC / 5-`ρ` | Mouse-5 (WUI hits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ImmunoASO `M3`** (+pure-neural RBP) | 0.9161 | 0.8462 | 0.7692 | **1.0000** | `2/3` | +0.700 | **0.875 / +0.300** | 0.75 / 0.75 / 0.75 (`3/4`) |
| APARENT2 `[80:110]` (`+thermo`) | 0.9441 | 0.8974 | 0.8462 | 0.9444 | — | +0.700 | 0.750 / -0.100 | **1.00 / 1.00 / 1.00 (`4/4`)** |
| APARENT2 `[77:127]` (`+thermo`) | **0.9580** | **0.9231** | **0.8846** | 0.9444 | — | +0.700 | **0.875 / +0.300** | **1.00 / 1.00 / 1.00 (`4/4`)** |
| PolyaStrength (`+thermo`) | 0.9510 | 0.9103 | 0.8654 | **1.0000** | — | +0.700 | 0.500 / -0.500 | 1.00 / 0.88 / 0.75 (`3/4`) |
| *Ablation: ImmunoASO `M0` (raw mask)* | 0.8671 | 0.7564 | 0.7692 | 0.8148 | `3/3` | +0.700 | 0.875 / +0.300 | 1.00 / 0.75 / 0.75 (`3/4`) |
| *Ablation: ImmunoASO `M1` (+37 °C duplex)* | 0.9161 | 0.8462 | 0.7692 | 1.0000 | `3/3` | +0.700 | 0.875 / +0.300 | 1.00 / 0.75 / 0.75 (`3/4`) |
| *Ablation: ImmunoASO `M2` (+20-nt PF `ΔG_open`)* | 0.9161 | 0.8462 | 0.7692 | 1.0000 | `3/3` | +0.700 | 0.875 / +0.300 | 1.00 / 0.75 / 0.75 (`3/4`) |
| *Ablation: ImmunoASO `Cis-Only` (`+thermo`)* | 0.8951 | 0.8077 | 0.7115 | 0.9630 | `3/3` | +0.700 | 0.875 / +0.300 | 1.00 / 1.00 / 1.00 (`4/4`) |

</details>

### 5. Autoimmune Canonical Tandem-3'UTR Candidate Panel (*In Silico*)

Using the unified model in `B_NAIVE`, `15/15` stepped steric-blocking oligos across five Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune targets (`IFNAR1`, `RUNX1`, `UBE2L3`, `PRDM1`, `MAP3K7`; three zero-leakage loci on `chr21–22`) pass `ΔWUI > 0`, `ΔPAU drop > 0`, 20-nt partition-function Roche duplex window `[-38, -24] kcal/mol`, `0` common SNPs, and `0` pre-mRNA exact matches (`d = 0`), with all five top leads exhibiting `ΔΔG >= +1.6 kcal/mol` off-target selectivity. Explicit biological disqualifications (`IFNAR2` dominant-negative Intron 8 ALE, `CD40` 141-bp short UTR, `IKZF1`, `TNFAIP3`, `BACH2`, `MAVS`, `MAPK1`) and *in silico* caveats are recorded in [`wetlab_microwalk_panel_causal_v2_phase4.csv`](results/wetlab_microwalk_panel_causal_v2_phase4.csv) and [`autoimmune_aso_causal_v2_phase4_pharma_summary.json`](results/autoimmune_aso_causal_v2_phase4_pharma_summary.json).

---

## Scope, Limitations, and Audit Documentation

Independent four-track adversarial code, biophysics, data-leakage, and external-SOTA audits established the following empirical boundaries:

- **Long-range sequence context on immune 3'aQTLs**: On Primary CD4+ T-cell 3'aQTLs (`n = 227/227`), 524-kb `Borzoi` (`69.6%`) outperforms all local models (`57.3%–60.4%`; unadjusted McNemar `p = 0.0275`, `BH-FDR = 0.110` vs. `ImmunoASO`), with the widest margin on `potential_ALE` loci (`72.4%` vs. `58.6%`), reflecting distal splice-coupled regulation outside 205-nt/1-kb windows.
- **Cross-tissue APA and interventional `do(RBP = 0)` limits**: On the 6 strictly held-out GTEx tissues, gene-demeaned cross-tissue correlation (`ρ = 0.4432`) remains below the empirical tissue-mean constant baseline (`ρ = 0.4864`), and within-pair gene-specific ranking is modest (`mean_pair_rho = +0.0341`; strong on `Brain_BA9 vs Liver = 77.0%` and `Brain_BA9 vs Spleen = 81.7%`, weak on `Colon vs Spleen = 16.3%`). On RBP knockdowns, zero-shot unseen direction reaches `54.1%` on both LABRAT (`p = 0.0495`, strong `56.8%`, `p = 0.0355`) and TREND-DB (`0/12` degenerate unseen RBPs, `MATR3 73.0% / ρ = +0.441`), while 1:1 covariate-matched affectedness AUROCs (`0.5016–0.5844`) remain modest.
- **Blind ASO classification vs. locus redirection & upstream eCLIP disclosure**: Under pure-neural `MC16`, `APARENT2 [77:127]` (`0.9580 / TrueT17 0.8846`) and `PolyaStrength` (`0.9510 / 0.8654`) achieve higher pooled binary AUROC than `ImmunoASO` (`0.9161 / 0.7692`), whereas `ImmunoASO` ties #1 on `DUX4` (`0.875 / +0.300`) and `GrpA PAU` (`1.0000`) while uniquely providing cell-state-conditioned endogenous multi-PAS probabilities and position-specific 126-RBP eviction attributions. Note that the frozen upstream 126-RBP foundation encoder (`rbp126_v3_1024nt_backbone.pt`) was pretrained on ENCODE `chr1–17` eCLIP peaks (`11/12` blind wet-lab genes reside on `chr1–17`, `AKT2` on `chr19`), whereas all downstream APA training supervision strictly excludes all 12 blind wet-lab genes (`0` genes / `0` rows).
- **Translational ASO candidates require wet-lab validation**: The Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune panel (`IFNAR1`, `RUNX1`, `UBE2L3`, `PRDM1`, `MAP3K7`) comprises *in silico* leads only; `14/15` active oligos (`5/5` top-1 leads, with `PRDM1-MW3` clean at `stealth = 90.63`) retain predicted `hTLR8` motif flags despite strong `ΔΔG` off-target margins (`+1.6` to `+3.8 kcal/mol` on all 5 top-1 leads), and modification energetics (`2'-MOE`, `5mC`, `PS`) are literature approximations. Empirical `T_m`, 3'RACE/RT-qPCR, RNA-seq off-target profiling, protein assays, and primary-cell TLR7/8 screens remain mandatory before any translational claim.
- **Chemistry-model decoupling**: An auxiliary Graph Transformer evaluated on `ASO Atlas 2.0` (`r = 0.5162` on unseen Gapmer targets) is decoupled from steric-blocking ranking because RNase H1 Gapmers are out-of-distribution for uniform `2'-MOE` steric blockers.

Full audit trails and verification logs are documented in:
- Four-track adversarial audit & remediation ledger: [`docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md`](docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md)
- Four-pillar unified verification report: [`docs/PHASE4_FINAL_FIXED_REPORT_20261205.md`](docs/PHASE4_FINAL_FIXED_REPORT_20261205.md)
- External SOTA paper & upstream source forensic audit: [`docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md`](docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md)
- Independent code & data-leakage audit report: [`docs/CODEX_AUDIT_REPORT_20261205.md`](docs/CODEX_AUDIT_REPORT_20261205.md)

---

## Models, Artifacts, and Archived End-to-End Baseline

Large binary checkpoints (`*.pt`), genome sequences (`data_raw/hg38.2bit`), and third-party weights (`APARENT2`, `PolyaStrength`, `Borzoi`) are excluded from Git and must be trained with the scripts below or staged locally under `checkpoints/` and `data/`.

| Component | Checkpoint Path (Local) | Trainable Params | Training Entry Point |
| :--- | :--- | :---: | :--- |
| **ImmunoASO** (Unified End-to-End Model) | `checkpoints/causal_v2/immunoaso_unified_best_ema.pt` | `1.33M` | [`train/causal_v2/train_immunoaso_unified.py`](train/causal_v2/train_immunoaso_unified.py) |
| 126-RBP Foundation Encoder (Frozen, 1,024-nt) | `checkpoints/v2_production/rbp126_v3_1024nt_backbone.pt` | `8.9M` | [`train/v2_production/train_v3_rbp126_1024nt.py`](train/v2_production/train_v3_rbp126_1024nt.py) |

### Archived End-to-End Baseline (16-kb ResU-Net + Transformer)

An archived 16-kb end-to-end baseline (`50.49M` parameters, annotation-free 7-channel ResU-Net + RoPE-SwiGLU Transformer with an explicit 126-RBP bottleneck; [`immunoaso/models/v10_causal_apa.py`](immunoaso/models/v10_causal_apa.py)) is preserved for provenance and ablation comparisons (`chr20–22` unfiltered `n = 641` PAU `r = 0.8713`, dense 8-bp 126-RBP eCLIP `AUROC = 0.9230` / `AUPRC = 0.0271` across `n = 123` factors). Complete model inventories and archived ablations are maintained in [`MODEL_REGISTRY.md`](MODEL_REGISTRY.md) and [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json).

---

## Installation and Reproducibility

### 1. Environment Setup

Requires **Python ≥ 3.10**, **PyTorch ≥ 2.1**, and a C++17 compiler (`g++` or `clang++`) for native OpenMP kernels. Optional dependencies: `ViennaRNA` (`RNA` Python bindings) for co-transcriptional `hc_add_up` partition-function opening energy, `h5py` for HDF5 packs, and `borzoi-pytorch` for 524-kb Borzoi comparisons.

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO

pip install -r requirements.txt
pip install -e .

# Compile C++17 + OpenMP kernels (immunoaso/csrc/immunoaso_core.cpp)
python build_cpp.py

# Verify unit tests and C++ vs. Python numerical equivalence (max_abs_diff = 0)
python tests/test_core.py
python tests/test_cpp_phase4_accel.py
immunoaso info
immunoaso bench-cpp
```

### 2. Training and Reproducing ImmunoASO Benchmarks

All training and evaluation scripts enforce strict IEEE `float32` (`NVIDIA_TF32_OVERRIDE=0`, `float64` softmax for multi-PAS aggregation) and write strict RFC-8259 JSON/CSV outputs to `results/`.

```bash
# Train the single unified end-to-end ImmunoASO checkpoint (MPRA + Endogenous + do(RBP=0))
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python train/causal_v2/train_immunoaso_unified.py --geo-uses-rbp 1

# Cis MPRA (21,734 measured variants) and external SOTA comparison
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/eval_phase1_v2_reviewer_clean_4sota.py --device cuda

# 100% blind wet-lab APA-ASO benchmark (pure-neural MC16 + symmetric ds_refold track)
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/eval_phase4_pillar4_wetlab_blind.py --device cuda --mask-mode mc16

# 100%-paired official Borzoi 524-kb (unclip=False, --rc) and unified 4-SOTA 3'aQTL table
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/eval_phase4_borzoi_fixed_hpc.py --device cuda --rc
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 IMMUNOASO_DEVICE=cuda python eval/eval_phase4_unified_4sota_3aqtl.py

# Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune panel
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase audit
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/refresh_autoimmune_aso_phase4_pharma.py --phase gpu --device cuda --mask-mode mc16
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase finalize

# Regenerate all Nature-grade benchmark bar charts from results/
python scripts/plot_readme_nature_benchmarks.py
```

Dataset builders (including [`data_prep/refresh_wave1_packs.py`](data_prep/refresh_wave1_packs.py) and [`data_prep/build_borzoi_v2clean_pack.py`](data_prep/build_borzoi_v2clean_pack.py)) reside in [`data_prep/`](data_prep/).

---

## Repository Layout

```text
.
├── immunoaso/              # Core Python package, unified model definition, biophysical ASO operator, CLI
│   ├── models/             # causal_apa_v2.py, aso_operator.py, rbp_encoder.py, external_sota.py, v10_causal_apa.py
│   └── csrc/               # C++17 + OpenMP kernels (immunoaso_core.cpp)
├── data_prep/              # MPRA, PolyASite 2.0, GTEx, TREND-DB/LABRAT, Borzoi, and 3'aQTL pack builders
├── train/                  # Unified end-to-end trainer (train/causal_v2/train_immunoaso_unified.py) & archived trainers
├── eval/                   # Frozen benchmark, external SOTA alignment, and autoimmune panel scripts
├── scripts/                # Publication-grade README benchmark figure generator
├── results/                # Committed single-source JSON and CSV benchmark artifacts
├── docs/                   # Verification reports, adversarial audits, and figures/
├── tests/                  # Unit tests and C++ vs. Python numerical-equivalence tests
├── build_cpp.py            # Cross-platform C++17/OpenMP shared-library build script
└── MODEL_REGISTRY.md       # Full checkpoint registry and ablation log
```

---

## Key References

- Linder, J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* **23**, 232 (2022).
- Stroup, E. K. & Ji, Z. Deep learning of human polyadenylation sites at nucleotide resolution reveals molecular determinants of site usage and relevance in disease (PolyaID / PolyaStrength). *Nature Communications* **14**, 7378 (2023).
- Linder, J., Srivastava, D., Yuan, H., Agarwal, V. & Kelley, D. R. Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics* **57**, 949–961 (2025).
- Herrmann, C. J. et al. PolyASite 2.0: a consolidated atlas of polyadenylation sites from 3' end sequencing. *Nucleic Acids Research* **48**, D174–D179 (2020).
- Ogorodnikov, A. et al. Transcriptome 3'end organization by PCF11 links alternative polyadenylation to formation and neuronal differentiation of neuroblastoma (TREND-DB). *Nature Communications* **9**, 5331 (2018).
- Li, L. et al. Immune-response 3'UTR alternative polyadenylation quantitative trait loci contribute to variation in human complex traits and diseases. *Nature Communications* **14**, 8347 (2023).
- Vickers, T. A. et al. Redirecting polyadenylation site selection with 2'-MOE antisense oligonucleotides. *Nucleic Acids Research* **29**, 1293–1299 (2001).
- Hagedorn, P. H. et al. Managing the sequence-specificity of antisense oligonucleotides in drug discovery. *Nucleic Acids Research* **46**, 5366–5380 (2018).

---

## Citation

```bibtex
@software{immunoaso2026,
  title  = {ImmunoASO: Unified End-to-End Causal APA Modeling and Biophysical Steric-Blocking ASO Perturbation},
  author = {ImmunoASO Contributors},
  year   = {2026},
  url    = {https://github.com/miaoxiannv/ImmunoASO}
}
```

## License

Source code in this repository is released under the [MIT License](LICENSE). Third-party datasets, reference genomes, and external baseline weights (`APARENT2`, `PolyaStrength`, `Borzoi`) remain subject to their respective upstream licenses and terms of use.
