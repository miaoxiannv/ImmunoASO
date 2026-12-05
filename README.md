# CausalAPA-v2 / ImmunoASO

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![C++17 OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)](build_cpp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**CausalAPA-v2** is a structurally decomposed framework for modeling human alternative polyadenylation (APA) across cis-regulatory sequences, endogenous multi-PAS loci, RNA-binding protein (RBP) knockdown interventions (`do(RBP = 0)`), and biophysical steric-blocking antisense oligonucleotide perturbations (`do(ASO)`). The repository also archives the earlier **ImmunoASO-v10.1** 16-kb end-to-end model and companion safety/off-target screening utilities.

<p align="center">
  <img src="docs/figures/placeholder_main_figure.svg" width="96%" alt="Placeholder for CausalAPA-v2 four-pillar overview schematic">
</p>

*Figure 1 (placeholder). Overview of the four-pillar CausalAPA-v2 architecture, linking cis-regulatory encoding, endogenous multi-PAS competition, interventional RBP knockdowns, and zero-shot biophysical ASO steric perturbation.*

---

## Architecture Overview

CausalAPA-v2 factorizes endogenous polyadenylation site (PAS) selection into four modular components evaluated in strict `float32` (TF32 disabled; `float64` softmax for multi-PAS variant aggregation):

1. **Phase 1 — Cis-Regulatory Encoder (`CisEncoderV2`, `1.03M` parameters)**: A 205-nt dilated residual CNN ([`immunoaso/models/causal_apa_v2.py`](immunoaso/models/causal_apa_v2.py), [`train/causal_v2/train_phase1_v2_and_sota.py`](train/causal_v2/train_phase1_v2_and_sota.py)) trained on 4-channel DNA sequences aligned at the canonical cleavage signal element (index 70) from massively parallel reporter assays (MPRA), with library-specific distal bias terms discarded during variant and endogenous inference.
2. **Phase 2 — Endogenous Multi-PAS Competition (`CausalAPAv2Endogenous`, `383K` parameters)**: Combines `f_cis`, exact 9-column locus geometry, 1,024-nt 126-RBP foundation representations ([`immunoaso/models/rbp_encoder.py`](immunoaso/models/rbp_encoder.py), pretrained on ENCODE GRCh38 eCLIP `chr1–17`), and organ-balanced tissue/immune cell-state conditioning across PolyASite 2.0, GTEx (Z-scores standardized strictly on the 44 training tissues), and primary human immune subsets ([`train/causal_v2/train_phase2_endogenous.py`](train/causal_v2/train_phase2_endogenous.py)), with zero held-out tissue peeking during checkpoint selection.
3. **Phase 3 — Interventional `do(RBP = 0)` Module (`CausalAPAv2Interventional`, `385K` parameters)**: Implements a true Pearl `do(RBP_r = 0)` knockdown operator (universal positive slope `psi_u` deleted; `gamma_rbp[CPSF6] = +0.1064`) with anti-Simpson anchoring and a covariate-deconfounded affectedness head trained on TREND-DB and LABRAT RNAi perturbations ([`train/causal_v2/train_phase3_causal_kd.py`](train/causal_v2/train_phase3_causal_kd.py)). Twenty held-out unseen eCLIP RBPs (`max_res = 0.0`, `max_delta_kd_cell = 0.0` asserted) and six held-out GTEx tissues are strictly excluded from training and model selection.
4. **Phase 4 — Biophysical `do(ASO)` Operator & Native Kernels**: Zero-shot steric-blocking operator with zero fitted ASO parameters ([`immunoaso/models/aso_operator.py`](immunoaso/models/aso_operator.py)) combining 37 °C statistical-mechanical duplex occupancy (`M1`, `RT = 0.61632 kcal/mol`, `mu_hyb = -16.0 kcal/mol`), full 20-nt per-base `ViennaRNA` partition-function opening energy (`M2`, `ΔG_open = max(0, PF_con - PF_wt)`, `max_bp_span = 150`), and pure neural `MC16` 126-RBP steric eviction (`M3`, zero legacy 120-nt blanket cap and zero asymmetric `ds_refold` injection). Feature extraction, off-target scanning, and thermodynamics post-processing are accelerated `2.1×–95.2×` (`max_abs_diff = 0`) by C++17/OpenMP kernels ([`immunoaso/csrc/immunoaso_core.cpp`](immunoaso/csrc/immunoaso_core.cpp), [`immunoaso/accel.py`](immunoaso/accel.py)).

---

## Benchmark Summary

All metrics below are extracted directly from the post-remediation JSON/CSV artifacts in [`results/`](results/), computed in strict `float32` without post-hoc sign flipping, with training chromosomes (`chr1–17`) strictly separated from held-out test chromosomes (`chr20–22`) and all 12 blind Pillar 4 wet-lab genes permanently excluded from Phases 1–3 APA supervision.

### Four-Pillar Summary

| Pillar & Evaluation Split | Primary CausalAPA-v2 Result | External Reference / Context | Source Artifact |
| :--- | :--- | :--- | :--- |
| **Pillar 1 — Cis MPRA** (`n = 21,734` measured variants) | Overall `r = 0.8633` (`ρ = 0.5729`); SNV (`n = 17,591`) `r = 0.7154`; CFIm `TGTA` (`n = 4,141`) `r = 0.9566` | `APARENT2 [80:110]`: `r = 0.8834` (`SNV 0.7401`, `TGTA 0.9606`); `PolyaStrength`: `r = 0.8135` (`SNV 0.6431`) | [`causal_v2_phase1_v2_reviewer_clean_4sota.json`](results/causal_v2_phase1_v2_reviewer_clean_4sota.json) |
| **Pillar 2 — Endogenous & Cross-Tissue APA** (`chr20–22`, `721` loci, zero held-out peeking) | Static PolyASite 2.0: `WUI r = 0.7312` (P2) / **`0.7334`** (P3), `PAU r = 0.8134`, `KL = 0.4303` (P2) / `0.4376` (P3); Immune `CD4 Stim/Naive` `73.1%` (P2) / `70.3%` (P3, `>=0.05`), `Naive T/B` **`81.4%`** (P2) / `78.0%` (P3, `>=0.10`); 6 held-out GTEx `demeaned_rho = 0.449` (P2) / `0.448` (P3) | Empirical tissue-mean constant baseline on 6 held-out GTEx tissues: `ρ = 0.4864`; within-pair gene-specific `mean_pair_rho = +0.0500` (P3), `Brain_BA9/Liver = 62.2%`, `Colon/Spleen = 32.7%` | [`causal_v2_phase2_gate2_results.json`](results/causal_v2_phase2_gate2_results.json)<br>[`causal_v2_phase3_gate3_results.json`](results/causal_v2_phase3_gate3_results.json) |
| **Pillar 3 — True Pearl `do(RBP = 0)`** (`chr20–22`, `psi_u` deleted) | TREND-DB seen eCLIP: `72.9%` (`94/129`, `p = 1.0e-7`, `ρ = +0.414`); Core CPA 14: **`70.7%`** (`198/280`, `p = 1.5e-12`, `ρ = +0.472`; `CPSF6 94.4%`, `NUDT21 89.6%`); `0/12` degenerate unseen RBPs (`MATR3 ρ = +0.421`, `KHSRP +0.496`, `U2AF1 +0.363`, `MBNL1 69.2%`) | Phase 2 zero-KD baseline: `55.8%` (`ρ = +0.084`). *Limits*: aggregate 2D unseen direction modest (`TREND 45.9%`, `LABRAT 51.5%`); 1:1 covariate-matched AUROC `0.5052–0.6173` | [`causal_v2_phase3_gate3_results.json`](results/causal_v2_phase3_gate3_results.json) |
| **Pillar 4A — Blind Wet-Lab APA-ASO** (pure neural `MC16`, `0` ASO params, `0` `ds_refold`) | Monotonic Human-24 (`T19` / `TrueT17`): `M0 0.8392 (0.7051 / 0.7115)` → `M1 0.8951 (0.8077 / 0.7115)` → `M2 0.8951 (0.8077 / 0.7115)` → `M3 0.9021 (0.8205 / 0.7308)`; `GrpA PAU = 1.0000`, `NEAT1 5-walk ρ = +0.900` (`M3b +1.000`), `Mouse-5 = 4/4` | `APARENT2 [77:127]`: `0.9580 (0.9231 / 0.8846)`, `NEAT1 +0.700`; `APARENT2 [80:110]`: `0.9441 (0.8974 / 0.8462)`; `PolyaStrength`: `0.9510 (0.9103 / 0.8654)`. Symmetric `+ds_refold`: `AP2 [77:127] 0.9790 / 0.9423`, `P3 M3 0.9161 / 0.7692` (`NEAT1 +1.00`, `DUX4 +0.50`) | [`causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json) |
| **Pillar 4B — 100%-Paired Zero-Shot 3'aQTL** (`v2_clean`, `373/373` lead loci) | GEUVADIS LCL (`n = 88`): `P2/P3 Term1+2 75.0%`, `P3 Full 73.9%` (**`strict_tandem 77.4%`**, tied #1); CD4+ T (`n = 227`): `P3 ref_h1kb 63.9%`, `P3 Full 59.5%` (blind `chr20–22 70.0%`); Naive B (`n = 58`): **`P1 f_cis 72.4%`** (tied #1), `P3 Full 63.8%` (blind `83.3%`) | `Borzoi 524-kb` (official `unclip=False, --rc`, 100% paired): LCL `72.7%` (`strict_tandem 77.4%`), **CD4+ T `69.6%` (#1; `potential_ALE 72.4%`)**, **Naive B `72.4%` (tied #1)**; `PolyaStrength T=2.0`: **LCL `76.1%`** | [`causal_v2_phase4_unified_4sota_3aqtl.json`](results/causal_v2_phase4_unified_4sota_3aqtl.json) |
| **Pillar 4C — Ensembl GRCh38 Canonical Tandem-3'UTR Autoimmune Panel** (`B_NAIVE`) | 5 verified canonical terminal-exon tandem-3'UTR targets (`IFNAR1`, `MAPK1`, `UBE2L3`, `PRDM1`, `MAP3K7`; 3 zero-leakage on `chr21–22`): `15/15` stepped oligos pass `ΔWUI > 0`, `ΔPAU drop > 0`, true 20-nt PF Roche `[-38, -24] kcal/mol`, `0` common SNPs, `0` pre-mRNA `d = 0` | Explicit disqualifications documented (`IFNAR2` dominant-negative `IFNAR2b` Intron 8 ALE, `CD40` 141-bp short UTR, `IKZF1` sub-distal, `TNFAIP3`/`BACH2`, `MAVS` common SNPs); *in silico* candidates only | [`wetlab_microwalk_panel_causal_v2_phase4.csv`](results/wetlab_microwalk_panel_causal_v2_phase4.csv)<br>[`autoimmune_aso_causal_v2_phase4_pharma_summary.json`](results/autoimmune_aso_causal_v2_phase4_pharma_summary.json) |

### Unified 100%-Paired Zero-Shot 3'aQTL Direction Accuracy (`v2_clean`)

Each cohort retains one independent lead SNP per gene, evaluated zero-shot in strict `float32` (`float64` softmax) without fine-mapping filters or post-hoc sign flipping ([`results/causal_v2_phase4_unified_4sota_3aqtl.json`](results/causal_v2_phase4_unified_4sota_3aqtl.json)). Official `Borzoi 524-kb` (`unclip=False`, `--rc` strand-pair averaging, short-UTR bin clamping) is paired across all `373/373` loci (`100%` coverage).

| Model | GEUVADIS LCL (`n = 88/88`) | Primary CD4+ T (`n = 227/227`) | Primary Naive B (`n = 58/58`) |
| :--- | :---: | :---: | :---: |
| CausalAPA-v2 Phase 3 Full | 73.9% (`65/88`, `ρ = 0.500`; `strict_tandem 77.4%`) | 59.5% (`135/227`, `ρ = 0.307`) | 63.8% (`37/58`, `ρ = 0.498`) |
| CausalAPA-v2 Phase 3 `Term1+2` | 75.0% (`66/88`, `ρ = 0.530`) | 60.8% (`138/227`, `ρ = 0.279`) | 65.5% (`38/58`, `ρ = 0.516`) |
| CausalAPA-v2 Phase 3 `ref_h1kb` | 69.3% (`61/88`, `ρ = 0.521`) | 63.9% (`145/227`, `ρ = 0.330`) | 67.2% (`39/58`, `ρ = 0.528`) |
| CausalAPA-v2 Phase 2 Full | 75.0% (`66/88`, `ρ = 0.494`) | 58.1% (`132/227`, `ρ = 0.273`) | 62.1% (`36/58`, `ρ = 0.396`) |
| CausalAPA-v2 Phase 1 (`f_cis`) | 69.3% (`61/88`, `ρ = 0.495`) | 58.6% (`133/227`, `ρ = 0.320`) | **72.4%** (`42/58`, `ρ = 0.531`) |
| APARENT2 `[80:110]` | 72.7% (`64/88`, `ρ = 0.571`) | 59.9% (`136/227`, `ρ = 0.266`) | 69.0% (`40/58`, `ρ = 0.450`) |
| APARENT2 `[77:127]` | 72.7% (`64/88`, `ρ = 0.560`) | 60.4% (`137/227`, `ρ = 0.282`) | 67.2% (`39/58`, `ρ = 0.386`) |
| PolyaStrength (`T = 2.0`) | **76.1%** (`67/88`, `ρ = 0.551`) | 57.3% (`130/227`, `ρ = 0.212`) | 65.5% (`38/58`, `ρ = 0.314`) |
| **Borzoi 524-kb Immune** (`uF, --rc`) | 72.7% (`64/88`, `ρ = 0.480`; `strict_tandem 77.4%`) | **69.6%** (`158/227`, `ρ = 0.398`) | **72.4%** (`42/58`, `ρ = 0.487`) |

*Stratification notes*: On CD4+ T, `Borzoi` vs. `Phase 3 Full` has unadjusted two-sided McNemar `p = 0.0165` (`BH-FDR = 0.0959`), driven primarily by `potential_ALE` loci (`72.4%`, `63/87`). `Phase 3 Full` exhibits zero train-vs-unseen chromosome degradation (`chr1–17 = 59.5%` vs. unseen `chr18–22 = 59.3%` and blind `chr20–22 = 70.0%` on CD4+ T; `81.8%` / `83.3%` on Naive B).

### Blind Wet-Lab APA-ASO Perturbation (Pure-Neural `MC16` Fair Track)

All models are evaluated identically under on-manifold `MC16` marginalization with 37 °C partition-function `ΔG_open` and zero external `ds_refold` across 24 human records (`Targeted-19` excludes 5 non-targeting controls; `True-Targeted-17` additionally excludes 2 non-binding 5-bp mismatch controls) and 5 segregated mouse C2C12 human-conserved records ([`results/causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json)).

| Model (`MC16`, Pure-Neural Track) | Human-24 | Targeted-19 | True-Targeted-17 | GrpA PAU | `NEAT1` 5-Walk `ρ` | `DUX4` 6-AUC / 5-`ρ` | Mouse-5 (`4/4` WUI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CausalAPA-v2 Phase 3 `M0` (raw mask) | 0.8392 | 0.7051 | 0.7115 | 0.7963 | +0.700 | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| CausalAPA-v2 Phase 3 `M1` (+37 °C duplex) | 0.8951 | 0.8077 | 0.7115 | 0.9815 | +0.700 | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| CausalAPA-v2 Phase 3 `M2` (+20-nt PF `ΔG_open`) | 0.8951 | 0.8077 | 0.7115 | 0.9815 | +0.700 | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| **CausalAPA-v2 Phase 3 `M3`** (+pure-neural RBP) | 0.9021 | 0.8205 | 0.7308 | **1.0000** | +0.900 | 0.750 / +0.200 | **1.00 / 1.00 / 1.00 (`4/4`)** |
| CausalAPA-v2 Phase 3 `M3b` (+masked `h1kb`) | 0.8951 | 0.8077 | 0.7115 | 0.9630 | **+1.000** | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| APARENT2 `[80:110]` (`+thermo`) | 0.9441 | 0.8974 | 0.8462 | 0.9444 | +0.700 | 0.750 / -0.100 | 1.00 / 1.00 / 1.00 (`4/4`) |
| APARENT2 `[77:127]` (`+thermo`) | **0.9580** | **0.9231** | **0.8846** | 0.9444 | +0.700 | **0.875 / +0.300** | 1.00 / 1.00 / 1.00 (`4/4`) |
| PolyaStrength (`+thermo`) | 0.9510 | 0.9103 | 0.8654 | **1.0000** | +0.700 | 0.500 / -0.500 | 1.00 / 0.88 / 0.75 (`3/4`) |

*Parallel 100%-symmetric `+ds_refold` track*: Adding identical per-PAS secondary-structure refolding scores to every model raises `APARENT2 [77:127]` to `0.9790 / TrueT17 0.9423` (`NEAT1 +0.900`) and `CausalAPA-v2 Phase 3 M3` to `0.9161 / TrueT17 0.7692` (`NEAT1 +1.000`, `DUX4 1.000 / +0.500`).

---

## Scope, Limitations, and Audit Documentation

Independent four-track adversarial code, biophysics, data-leakage, and external-SOTA audits established the following empirical boundaries:

- **Long-range sequence context on immune 3'aQTLs**: On Primary CD4+ T-cell 3'aQTLs (`n = 227/227`), 524-kb `Borzoi` (`69.6%`) outperforms all local models (`57.3%–63.9%`; unadjusted McNemar `p = 0.0165`, `BH-FDR = 0.0959` vs. `Phase 3 Full`), with the widest margin on `potential_ALE` loci (`72.4%` vs. `57.5%`), reflecting distal splice-coupled regulation outside 205-nt/1-kb windows.
- **Cross-tissue APA and interventional `do(RBP = 0)` limits**: On the 6 strictly held-out GTEx tissues, gene-demeaned cross-tissue correlation (`ρ = 0.449` P2 / `0.448` P3) remains below the empirical tissue-mean constant baseline (`ρ = 0.4864`), and within-pair gene-specific ranking is modest (`mean_pair_rho = +0.0500` in P3; `Brain_BA9 vs Liver = 62.2%`, `Colon vs Spleen = 32.7%`). In Pillar 3, removing the universal slope `psi_u` eliminated all degenerate unseen-RBP predictions (`0/12`, unlocking `MATR3 ρ = +0.421`, `KHSRP +0.496`, `U2AF1 +0.363`, `MBNL1 69.2%`), while aggregate zero-shot unseen direction (`45.9%` TREND / `51.5%` LABRAT) and 1:1 covariate-matched affectedness AUROCs (`TREND 2D 0.6173`, `LABRAT 2D 0.5342`, `CPA 14 0.5425`, `LABRAT 1D 0.5160`, `TREND 1D 0.5052`) remain modest.
- **Blind ASO classification vs. quantitative microwalks & upstream eCLIP disclosure**: Under pure-neural `MC16`, `APARENT2 [77:127]` (`0.9580 / TrueT17 0.8846`) and `PolyaStrength` (`0.9510 / 0.8654`) achieve higher pooled binary AUROC than `Phase 3 M3` (`0.9021 / 0.7308`), whereas `CausalAPA-v2 M3/M3b` leads on `NEAT1` intra-locus ranking (`+0.90 / +1.00`), `GrpA PAU (1.0000)`, `Mouse-5 (4/4)`, and cell-state/RBP eviction readouts. Note that the frozen upstream `rbp126_v3_1024nt_backbone.pt` was pretrained on ENCODE `chr1–17` eCLIP peaks (`11/12` Pillar 4 genes reside on `chr1–17`, `AKT2` on `chr19`), whereas all downstream Phase 1–3 APA supervision strictly excludes all 12 Pillar 4 genes (`0` genes / `0` rows).
- **Translational ASO candidates require wet-lab validation**: The Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune panel (`IFNAR1`, `MAPK1`, `UBE2L3`, `PRDM1`, `MAP3K7`) comprises *in silico* leads only; `4/5` top leads (`IFNAR1`, `MAPK1`, `UBE2L3`, `MAP3K7`) retain predicted `hTLR8` motif flags (`PRDM1-MW3` is clean, `stealth = 90.63`), `MAP3K7-MW1/MW2` carry narrow `ΔΔG` off-target margins (`+0.2/+0.1 kcal/mol`), and modification energetics (`2'-MOE`, `5mC`, `PS`) are literature approximations. Empirical `T_m`, 3'RACE/RT-qPCR, RNA-seq off-target profiling, protein assays, and primary-cell TLR7/8 screens remain mandatory before any translational claim.
- **Chemistry-model decoupling**: An auxiliary Graph Transformer evaluated on `ASO Atlas 2.0` (`r = 0.5162` on unseen Gapmer targets) is decoupled from steric-blocking ranking because RNase H1 Gapmers are out-of-distribution for uniform `2'-MOE` steric blockers.

Full audit trails and remediation verification logs are documented in:
- Four-track adversarial audit & Waves 1–4 remediation ledger: [`docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md`](docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md)
- Post-remediation four-pillar verification report: [`docs/PHASE4_FINAL_FIXED_REPORT_20261205.md`](docs/PHASE4_FINAL_FIXED_REPORT_20261205.md)
- External SOTA paper & upstream source forensic audit: [`docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md`](docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md)
- Independent code & data-leakage audit report: [`docs/CODEX_AUDIT_REPORT_20261205.md`](docs/CODEX_AUDIT_REPORT_20261205.md)

---

## Models, Artifacts, and Legacy Release

Large binary checkpoints (`*.pt`), genome sequences (`data_raw/hg38.2bit`), and third-party weights (`APARENT2`, `PolyaStrength`, `Borzoi`) are excluded from Git and must be trained with the scripts below or staged locally under `checkpoints/` and `data/`.

| Component | Checkpoint Path (Local) | Trainable Params | Training / Evaluation Entry Point |
| :--- | :--- | :---: | :--- |
| `CisEncoderV2` (`f_cis`) | `checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt` | `1.03M` | [`train/causal_v2/train_phase1_v2_and_sota.py`](train/causal_v2/train_phase1_v2_and_sota.py) |
| `RBPFoundationEncoder1024` | `checkpoints/v2_production/rbp126_v3_1024nt_backbone.pt` | `8.9M` | [`train/v2_production/train_v3_rbp126_1024nt.py`](train/v2_production/train_v3_rbp126_1024nt.py) |
| `CausalAPAv2Endogenous` | `checkpoints/causal_v2/causal_apa_v2_phase2_best_ema.pt` | `383K` | [`train/causal_v2/train_phase2_endogenous.py`](train/causal_v2/train_phase2_endogenous.py) |
| `CausalAPAv2Interventional` | `checkpoints/causal_v2/causal_apa_v2_phase3_best_ema.pt` | `385K` | [`train/causal_v2/train_phase3_causal_kd.py`](train/causal_v2/train_phase3_causal_kd.py) |

### Legacy Companion Architecture (`ImmunoASO-v10.1`)

The earlier **ImmunoASO-v10.1** architecture (`50.49M` parameters, annotation-free 7-channel 16-kb ResU-Net + RoPE-SwiGLU Transformer with an explicit 126-RBP bottleneck; [`immunoaso/models/v10_causal_apa.py`](immunoaso/models/v10_causal_apa.py)) is preserved for provenance and ablation comparisons (`chr20–22` unfiltered `n = 641` PAU `r = 0.8713`, dense 8-bp 126-RBP eCLIP `AUROC = 0.9230` / `AUPRC = 0.0271` across `n = 123` factors). Complete model inventories and archived ablations are maintained in [`MODEL_REGISTRY.md`](MODEL_REGISTRY.md) and [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json).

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

### 2. Reproducing CausalAPA-v2 Benchmarks

All evaluation scripts enforce strict `float32` inference (`float64` softmax for 3'aQTL aggregation) and write RFC-8259 JSON/CSV outputs to `results/`.

```bash
# Pillar 1: Clean cis-MPRA and 4-SOTA comparison
IMMUNOASO_ROOT=$(pwd) python eval/eval_phase1_v2_reviewer_clean_4sota.py

# Pillar 4A: 100% blind wet-lab APA-ASO benchmark (pure-neural MC16 + symmetric ds_refold track)
IMMUNOASO_ROOT=$(pwd) python eval/eval_phase4_pillar4_wetlab_blind.py --device cuda --mask-mode mc16

# Pillar 4B: 100%-paired official Borzoi 524-kb (unclip=False, --rc) and unified 4-SOTA 3'aQTL table
IMMUNOASO_ROOT=$(pwd) python eval/eval_phase4_borzoi_fixed_hpc.py --device cuda --rc
IMMUNOASO_ROOT=$(pwd) IMMUNOASO_DEVICE=cuda python eval/eval_phase4_unified_4sota_3aqtl.py

# Pillar 4C: Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune panel
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase audit
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase gpu --device cuda --mask-mode mc16
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase finalize
```

Training scripts for Phases 1–3 reside in [`train/causal_v2/`](train/causal_v2/), and dataset builders (including [`data_prep/refresh_wave1_packs.py`](data_prep/refresh_wave1_packs.py) and [`data_prep/build_borzoi_v2clean_pack.py`](data_prep/build_borzoi_v2clean_pack.py)) reside in [`data_prep/`](data_prep/).

---

## Repository Layout

```text
.
├── immunoaso/              # Core Python package, model definitions, biophysical ASO operator, CLI
│   ├── models/             # causal_apa_v2.py, aso_operator.py, rbp_encoder.py, external_sota.py, v10_causal_apa.py
│   └── csrc/               # C++17 + OpenMP kernels (immunoaso_core.cpp)
├── data_prep/              # MPRA, PolyASite 2.0, GTEx, TREND-DB/LABRAT, Borzoi, and 3'aQTL pack builders
├── train/                  # Phase 1-3 training scripts (train/causal_v2/) and legacy trainers
├── eval/                   # Frozen benchmark, external SOTA alignment, and autoimmune panel scripts
├── results/                # Committed single-source JSON and CSV benchmark artifacts
├── docs/                   # Verification reports, adversarial audits, and figures/
├── tests/                  # Unit tests and C++ vs. Python numerical-equivalence tests
├── build_cpp.py            # Cross-platform C++17/OpenMP shared-library build script
└── MODEL_REGISTRY.md       # Full checkpoint registry and historical ablation log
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
  title  = {CausalAPA-v2 / ImmunoASO: Structurally Decomposed Causal APA Modeling and Biophysical Steric-Blocking ASO Perturbation},
  author = {ImmunoASO Contributors},
  year   = {2026},
  url    = {https://github.com/miaoxiannv/ImmunoASO}
}
```

## License

Source code in this repository is released under the [MIT License](LICENSE). Third-party datasets, reference genomes, and external baseline weights (`APARENT2`, `PolyaStrength`, `Borzoi`) remain subject to their respective upstream licenses and terms of use.
