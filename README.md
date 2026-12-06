# ImmunoASO

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![C++17 OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)](build_cpp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**ImmunoASO** is a single unified end-to-end causal model (`1.34M` trainable parameters in one checkpoint, paired with a frozen 126-RBP foundation encoder) for modeling human alternative polyadenylation (APA) across cis-regulatory sequences, cross-tissue endogenous multi-PAS competition, RNA-binding protein (RBP) knockdown interventions (`do(RBP = 0)`), and zero-shot biophysical steric-blocking antisense oligonucleotide perturbations (`do(ASO)`), together with a B-cell-focused autoimmune steric-blocking ASO safety and off-target screening pipeline.

<p align="center">
  <img src="docs/figures/placeholder_main_figure.svg" width="96%" alt="Placeholder for ImmunoASO four-pillar overview schematic">
</p>

*Figure 1 (placeholder). Overview of the unified ImmunoASO architecture, jointly coupling cis-regulatory encoding, endogenous multi-PAS competition, zero-shot cross-tissue GTEx generalization, interventional RBP knockdowns, and biophysical ASO steric perturbation.*

---

## Architecture Overview

**ImmunoASO** is packaged as **one unified neural model** ([`ImmunoASOUnified`](immunoaso/models/causal_apa_v2.py), `1,336,780` total parameters saved in a single checkpoint `checkpoints/causal_v2/immunoaso_unified_best_ema.pt` — comprising `1,333,651` unified core parameters trained via [`train/causal_v2/train_immunoaso_unified.py`](train/causal_v2/train_immunoaso_unified.py) plus a decoupled `3,129`-parameter frozen-base `GTExLowRankHead` fitted via [`train/causal_v2/train_gtex_lowrank_head.py`](train/causal_v2/train_gtex_lowrank_head.py) with `0.0` numerical drift across all `245` core backbone tensors: `223` identical in dtype and raw bytes plus `22` BatchNorm `num_batches_tracked` counters migrated `float32 → int64` at identical integer count) and evaluated in strict IEEE `float32` (TF32 disabled; `float64` softmax and probability-space mixing for multi-PAS variant and ASO aggregation):

1. **Bundled Cis-Regulatory Encoder (`1.03M` parameters)**: A pure-local 205-nt dilated residual CNN aligned at the canonical cleavage signal element (index 70) and jointly trained with massively parallel reporter assay (MPRA) replay alongside endogenous and interventional supervision. Library-specific distal bias terms are discarded at inference, and pointwise cis logits (`term1_cis = alpha_cis * f_cis + alpha_band * f_cis_band`, `alpha_cis, alpha_band > 0`) are added strictly outside cross-PAS attention (`∂term2_geo / ∂f_cis = 0`), guaranteeing strict single-PAS monotonicity. A standalone calibrated cleavage-band readout (`score_cis_band_calibrated`, distal anchor `d0 = +2.72389` on `[80:110]`, fitted strictly on dev libraries; standalone callers should pass `d0=2.72389` or populate the non-persistent `cis_cal_d0` buffer, which defaults to `0.0` on fresh instantiation while the ASO evaluator supplies `2.72389` explicitly) removes distal-flank over-amplification (`2.201× → 1.166×`) while leaving `encode_cis_205` and all endogenous outputs bit-for-bit untouched.
2. **Opaque-Branch-Free Endogenous Multi-PAS Geometry & Decoupled Cross-Tissue GTEx Head (`use_h1kb = False`)**: Replaces any opaque 1,280-dim black-box embedding with exact `int64` genomic-distance pairwise attention (`0.0 bp` coordinate error at 249 Mb) over 9-column locus geometry, 8 local cis-motif statistics, and gated 126-RBP binding probabilities from the frozen 1,024-nt ENCODE eCLIP encoder ([`immunoaso/models/rbp_encoder.py`](immunoaso/models/rbp_encoder.py), pretrained on `chr1–17`), conditioned on PolyASite 2.0 and primary human immune cell states. Zero-shot unseen-tissue GTEx prediction is served by the decoupled `GTExLowRankHead` (`predict_gtex_pdui`, `Mean(z) + Low-Rank`, `rank_all = 4`, `rank_pair = 2`, hybrid routing over exact `hg19→hg38` matched-2PAS pairs, zero tissue-ID delta embeddings, and RBP expression standardized strictly on the 44 seen training tissues).
3. **Interventional `do(RBP = 0)` Operator**: Implements exact Pearl counterfactual RBP removal (no universal shortening bias; positive `gamma_rbp[CPSF6] = +0.0622`; zero knockdown gradient into `gamma_rbp`, the decoupled observational global-length head, or `GTExLowRankHead`) plus biophysical operators for 10 non-eCLIP core cleavage-and-polyadenylation (CPA) subunits trained on TREND-DB and LABRAT RNAi perturbations. Twenty unseen eCLIP RBPs (`max_residual = 0.0`, `max_delta_kd_cell = 0.0` verified) and six held-out GTEx tissues are strictly excluded from training and checkpoint selection.
4. **Zero-Shot Biophysical `do(ASO)` Operator & Native C++17/OpenMP Kernels**: Zero-parameter steric-blocking operator ([`immunoaso/models/aso_operator.py`](immunoaso/models/aso_operator.py)) combining 37 °C statistical-mechanical duplex occupancy (`M1`, `RT = 0.61632 kcal/mol`, `mu_hyb = -16.0 kcal/mol`), full 20-nt per-base `ViennaRNA` partition-function opening energy (`M2`, `ΔG_open = max(0, PF_con - PF_wt)`, `max_bp_span = 150`), and synchronized genomic-coordinate probability-space `MC=64` marginalization (SplitMix64) with monotonic RBP steric eviction (`M3_monotonic_evict_phi_only`: `min(rbp_wt, rbp_draw)` applied strictly to `phi_rbp` while freezing `term2_geo` at WT RBP, eliminating spurious motif creation and pre-nonlinear Jensen bias, with shift-invariant multi-PAS competitive log-odds `Δd_t` and exact `K = 1` sigmoid probability mixing). Hot kernels are accelerated up to `260×` (C++17/OpenMP [`immunoaso/csrc/immunoaso_core.cpp`](immunoaso/csrc/immunoaso_core.cpp), [`immunoaso/accel.py`](immunoaso/accel.py)) and `137×` (batched competition reuse), with end-to-end output parity `max_abs_diff <= 5.19e-7` (intermediate RBP Conv activation parity `4.77e-6`).

---

## Benchmark Summary

All figures and metrics below are generated directly from the locked JSON/CSV artifacts in [`results/`](results/) by the **single unified `ImmunoASO` checkpoint** (`checkpoints/causal_v2/immunoaso_unified_best_ema.pt`), evaluated in strict IEEE `float32` (`float64` softmax/mixing) without post-hoc sign flipping. Training chromosomes (`chr1–17`) are strictly separated from validation (`chr18–19`) and held-out test chromosomes (`chr20–22`), and all 12 blind wet-lab ASO genes are permanently excluded from APA training supervision. All benchmark bar charts are publication-grade vector figures reproducible via [`scripts/plot_readme_nature_benchmarks.py`](scripts/plot_readme_nature_benchmarks.py).

### 1. Cis-Regulatory MPRA Variant Effects

<p align="center">
  <img src="docs/figures/%E9%A1%BA%E5%BC%8FMPRA%E5%8F%98%E5%BC%82%E7%9B%B8%E5%85%B3%E6%80%A7%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="70%" alt="Cis MPRA human variant Pearson correlation comparison across ImmunoASO, APARENT2, and PolyaStrength">
</p>

*Figure 2. Cis-regulatory variant effect correlation (Pearson `r`) on 21,734 measured human polyadenylation MPRA variants, comparing unified `ImmunoASO` (`All r = 0.8842`, `ρ = 0.6172`; `SNV n = 17,591`, `r = 0.7350`; `CFIm TGTA n = 4,141`, `r = 0.9632`, `ρ = 0.8766`) against official `APARENT2 [80:110]` (`0.8834 / 0.7401 / 0.9606`) and `PolyaStrength` (`0.8135 / 0.6431 / 0.8826`). Standalone distal-anchor band calibration (`score_cis_band_calibrated`, `[80:110]`, `d0 = +2.72389`, leaving `encode_cis_205` unchanged) additionally lifts `sensitive_genes` from `r = 0.7466` to `0.7993` (`ρ = 0.5921` vs. `APARENT2 0.5556`). Vector PDF: [顺式MPRA变异相关性对比.pdf](docs/figures/%E9%A1%BA%E5%BC%8FMPRA%E5%8F%98%E5%BC%82%E7%9B%B8%E5%85%B3%E6%80%A7%E5%AF%B9%E6%AF%94.pdf); source artifacts: [`causal_v2_phase1_v2_reviewer_clean_4sota.json`](results/causal_v2_phase1_v2_reviewer_clean_4sota.json), [`route_a_cis_d0_calibration.json`](results/route_a_cis_d0_calibration.json).*

### 2. Zero-Shot Cross-Tissue GTEx Generalization & Endogenous Multi-PAS Accuracy (`chr20–22`)

<p align="center">
  <img src="docs/figures/%E8%B7%A8%E7%BB%84%E7%BB%87GTEx%E6%9C%AA%E8%A7%81%E7%BB%84%E7%BB%87%E9%A2%84%E6%B5%8B%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="88%" alt="Zero-shot cross-tissue GTEx Spearman correlation across three locus alignment tiers on six strictly held-out tissues">
</p>

*Figure 3. One-shot zero-shot generalization on 6 strictly held-out GTEx tissues (`Brain_Frontal_Cortex_BA9`, `Cells_EBV-transformed_lymphocytes`, `Colon_Transverse`, `Liver`, `Lung`, `Spleen`) across held-out `chr20–22` loci stratified by APAatlas-to-PolyASite event alignment (`All loci n = 583`, `Both matched n = 286`, `Exact match n = 158`). Unified `ImmunoASO` (`GTExLowRankHead` hybrid route, strictly GTEx-blind frozen features, zero tissue-ID deltas) outperforms both the legacy head (`+0.443 / +0.425 / +0.398`) and the fair expression-only mean baseline (`+0.484 / +0.444 / +0.388`) on every tier (`+0.526 / +0.519 / +0.467`), surpassing even the non-zero-shot empirical tissue-mean oracle (`+0.486 / +0.503`) on `All` and `Both matched`. Vector PDF: [跨组织GTEx未见组织预测对比.pdf](docs/figures/%E8%B7%A8%E7%BB%84%E7%BB%87GTEx%E6%9C%AA%E8%A7%81%E7%BB%84%E7%BB%87%E9%A2%84%E6%B5%8B%E5%AF%B9%E6%AF%94.pdf); source artifact: [`route_c_gtex_lowrank_eval.json`](results/route_c_gtex_lowrank_eval.json).*

<details>
<summary>Exact held-out GTEx pairwise gene-residual ranking (all 15 tissue pairs & 6 non-sibling pairs) and endogenous PolyASite/immune metrics</summary>

| Held-Out `chr20–22 × 6` GTEx Tier | Model | Gene-Demeaned `ρ` | All-15 Pairs Mean Residual `ρ` (95% CI) | Non-Sibling 6 Pairs Residual `ρ` (95% CI) | Mean Dir Acc (`15` pairs) | Offset MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **All Loci (`n = 583`)** | **ImmunoASO (`route_c_hybrid`)** | **+0.5263** | **+0.2011** (`[+0.157, +0.247]`, `15/15 > 0`) | **+0.2081** (`[+0.145, +0.274]`, `6/6 > 0`) | **93.3%** (`14/15`) | **0.0248** |
| | `expr_ridge_mean_only` (fair baseline) | +0.4837 | 0.0000 | 0.0000 | 86.7% (`13/15`) | 0.0252 |
| | Legacy `get_gtex_activity` (`delta = 0`) | +0.4432 | +0.0016 | -0.0787 | 86.7% (`13/15`) | 0.0372 |
| | *Empirical tissue-mean oracle (non-zero-shot)* | *+0.4864* | *0.0000* | *0.0000* | *86.7%* | *0.0082* |
| **Both Matched (`n = 286`)** | **ImmunoASO (`route_c_hybrid`)** | **+0.5193** | **+0.2470** (`[+0.179, +0.308]`) | **+0.2812** (`[+0.190, +0.367]`) | **80.0%** (`12/15`) | **0.0298** |
| | `expr_ridge_mean_only` (fair baseline) | +0.4444 | 0.0000 | 0.0000 | 73.3% (`11/15`) | 0.0343 |
| | Legacy `get_gtex_activity` (`delta = 0`) | +0.4254 | -0.0215 | -0.1454 | 73.3% (`11/15`) | 0.0466 |
| **Exact Match (`n = 158`)** | **ImmunoASO (`route_c_hybrid`)** | **+0.4671** | **+0.2529** (`[+0.167, +0.328]`) | **+0.2452** (`[+0.114, +0.352]`) | **80.0%** (`12/15`) | **0.0345** |
| | `expr_ridge_mean_only` (fair baseline) | +0.3884 | 0.0000 | 0.0000 | 73.3% (`11/15`) | 0.0424 |
| | Legacy `get_gtex_activity` (`delta = 0`) | +0.3975 | +0.0121 | -0.1576 | 73.3% (`11/15`) | 0.0518 |

- **Static Endogenous & Primary Immune APA (`chr20–22`, `721` PolyASite 2.0 loci, `0.0` regression verified)**: Static `WUI r = 0.7436` (`ρ = 0.7300`), `PAU r = 0.8182`, and `KL = 0.4147`; primary immune direction accuracy reaches `81.4%` on `Naive T vs. Naive B` (`>= 0.10`, `ρ = 0.412`) and `68.3%` (`>= 0.05`) / `69.9%` (`>= 0.10`) on `CD4 Stim vs. Naive` ([`immunoaso_unified_gate_results.json`](results/immunoaso_unified_gate_results.json)).

</details>

### 3. Interventional `do(RBP = 0)` Knockdown Perturbations (`chr20–22`)

<p align="center">
  <img src="docs/figures/%E5%9B%A0%E6%9E%9CRBP%E6%95%B2%E9%99%8D%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="70%" alt="Interventional do(RBP = 0) knockdown direction accuracy on held-out chromosomes chr20-22">
</p>

*Figure 4. Interventional `do(RBP = 0)` knockdown direction accuracy on held-out `chr20–22` loci without universal shortening bias (dashed line: 50% chance). Dark blue denotes seen RBPs (`TREND-DB seen eCLIP`: `72.1%`, `93/129`, `p = 2.7e-7`, `ρ = +0.415`; `Core CPA 14`: `71.1%`, `199/280`, `p = 6.3e-13`, `ρ = +0.481`, led by `CPSF6 94.4%` and `NUDT21 89.6%`; pure shared-activity no-residual ablation `55.8%`). Sky blue denotes strictly held-out zero-shot RBPs (`TREND unseen`: `54.1%`, `20/37`; `LABRAT unseen`: `54.1%`, `230/425`, `p = 0.0495`, strong shifts `56.8%`, `p = 0.0355`; `0/12` degenerate unseen RBPs; `MATR3 73.0% / ρ = +0.441`, `XRN2 strong 67.6%`, `HNRNPC 63.6%`), which remain exploratory due to the structural rank-1 sign-identifiability ceiling audited in `P0-D`. Vector PDF: [因果RBP敲降方向准确率对比.pdf](docs/figures/%E5%9B%A0%E6%9E%9CRBP%E6%95%B2%E9%99%8D%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94.pdf); source artifacts: [`immunoaso_unified_gate_results.json`](results/immunoaso_unified_gate_results.json), [`p0d_rbp_family_holdout.json`](results/p0_diagnostics/p0d_rbp_family_holdout.json).*

### 4. Unified 100%-Paired Zero-Shot Immune 3'aQTL Direction Accuracy

<p align="center">
  <img src="docs/figures/%E5%85%8D%E7%96%AB%E7%BB%86%E8%83%9E3%E7%AB%AFaQTL%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="88%" alt="100%-paired zero-shot immune 3'aQTL direction accuracy across five models and three cohorts">
</p>

*Figure 5. Zero-shot 3'aQTL direction accuracy across 100%-paired independent lead loci (`373/373` total; dashed line: 50% chance). On B-cell lineage cohorts, unified `ImmunoASO` achieves the highest point accuracy on `EBV-LCL` (`78.4%`, `69/88`, `ρ = 0.562`, `strict_tandem 79.2%`; vs. `Borzoi 72.7%`, `64/88`, two-sided McNemar `p = 0.458`, `BH-FDR = 0.642`; unseen `chr18–22`: `16/22` vs. `13/22`; small blind `chr20–22` subset tied `8/10`) and `Primary Naive B` (`75.9%`, `44/58`, `ρ = 0.575`, `strict_tandem 82.4%`; vs. `Borzoi 72.4%`, `42/58`, McNemar `p = 0.804`, `BH-FDR = 0.804`; unseen `chr18–22` tied `8/11`; small blind `chr20–22` subset tied `5/6`). On `Primary CD4+ T` (`n = 227`), 524-kb `Borzoi` (`unclip=False`, `--rc`) leads at `69.6%` (`158/227`; McNemar `p = 0.0275`, `BH-FDR = 0.110` vs. `ImmunoASO 60.4%`, `137/227`; small blind `chr20–22` subset: `ImmunoASO 7/10` vs. `Borzoi 6/10`), driven primarily by `potential_ALE` loci (`72.4%` vs. `58.6%`). Vector PDF: [免疫细胞3端aQTL方向准确率对比.pdf](docs/figures/%E5%85%8D%E7%96%AB%E7%BB%86%E8%83%9E3%E7%AB%AFaQTL%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94.pdf); source artifact: [`causal_v2_phase4_unified_4sota_3aqtl.json`](results/causal_v2_phase4_unified_4sota_3aqtl.json).*

<details>
<summary>Exact 3'aQTL numeric table, blind chr20–22 denominators & internal component ablations</summary>

| Model | GEUVADIS EBV-LCL (`n = 88/88`) | Primary Naive B (`n = 58/58`) | Primary CD4+ T (`n = 227/227`) |
| :--- | :---: | :---: | :---: |
| **ImmunoASO** | **78.4%** (`69/88`, `ρ = 0.562`; `chr20–22 8/10`) | **75.9%** (`44/58`, `ρ = 0.575`; `chr20–22 5/6`) | 60.4% (`137/227`, `ρ = 0.313`; `chr20–22 7/10`) |
| APARENT2 `[80:110]` | 72.7% (`64/88`, `ρ = 0.571`) | 69.0% (`40/58`, `ρ = 0.450`) | 59.9% (`136/227`, `ρ = 0.266`) |
| APARENT2 `[77:127]` | 72.7% (`64/88`, `ρ = 0.560`) | 67.2% (`39/58`, `ρ = 0.386`) | 60.4% (`137/227`, `ρ = 0.282`) |
| PolyaStrength (`T = 2.0`) | 76.1% (`67/88`, `ρ = 0.551`) | 65.5% (`38/58`, `ρ = 0.314`) | 57.3% (`130/227`, `ρ = 0.212`) |
| **Borzoi 524-kb Immune** (`uF, --rc`) | 72.7% (`64/88`, `ρ = 0.480`; `chr20–22 8/10`) | 72.4% (`42/58`, `ρ = 0.487`; `chr20–22 5/6`) | **69.6%** (`158/227`, `ρ = 0.398`; `ALE 72.4%`) |
| *Ablation: ImmunoASO (`Cis-Only`)* | 73.9% (`65/88`, `ρ = 0.560`) | 72.4% (`42/58`, `ρ = 0.580`) | 62.6% (`142/227`, `ρ = 0.335`) |
| *Ablation: ImmunoASO (`Term1+2`, no cell state)* | 77.3% (`68/88`, `ρ = 0.574`) | 75.9% (`44/58`, `ρ = 0.566`) | 61.2% (`139/227`, `ρ = 0.321`) |

</details>

### 5. Blind Wet-Lab APA-ASO Perturbation (Control-Free `True-Targeted-17`, Synchronized `MC=64`)

<p align="center">
  <img src="docs/figures/%E7%9B%B2%E6%B5%8B%E6%B9%BF%E5%AE%9E%E9%AA%8CASO%E6%80%A7%E8%83%BD%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="88%" alt="Control-free blind wet-lab APA-ASO pairwise concordance (AUROC) with 95% stratified bootstrap CIs across ImmunoASO, APARENT2, PolyaStrength, and Thermo-only baseline">
</p>

*Figure 6. Control-free zero-shot blind wet-lab APA-ASO pairwise concordance (`AUROC`) under identical synchronized genomic-coordinate probability-space `MC=64` marginalization with 37 °C partition-function `ΔG_open` and zero external `ds_refold` (error bars: 95% stratified percentile bootstrap CIs, `10,000` resamples; dashed line: 0.50 chance). Non-targeting (`NT`) and mismatch (`MM`) controls—as well as the single-negative `Mouse-5` (`4` actives vs. `1` `θ = 0` control) and `GrpA-15` (`5/6` negatives are NT/MM) slices—are intentionally excluded because pure hybridization `θ_thermo` alone saturates `Mouse-5` (`1.000`) and `GrpA-15` (`0.926`). On strictly control-free `True-Targeted-17` (`13` active vs. `4` real on-target weak oligos; `52` pooled pairs), `Thermo-only` drops to chance (`0.510 [0.183, 0.846]`), confirming genuine neural APA signal across all four models. Under mechanism-matched scoring (`Pooled Mech`: shift-invariant competitive log-odds `Δd_t` for multi-PAS loci, single-PAS sigmoid probability drop for `K = 1` loci), `ImmunoASO M3` scores `0.942 [0.808, 1.000]` (`AUPRC = 0.984`; `Within-gene Mech`: `9/10 = 0.900`) vs. `APARENT2 [80:110]` (`0.904 [0.731, 1.000]`, `8/10`), `APARENT2 [77:127]` (`0.904 [0.731, 1.000]`, `8/10`), and `PolyaStrength` (`0.885 [0.692, 1.000]`, `6/10`). Under unified raw `target_logit/strength_drop` (`Pooled Raw`), `APARENT2 [77:127]` (`0.904 [0.692, 1.000]`, `Within-gene Raw 9/10`) and `PolyaStrength` (`0.865 [0.654, 1.000]`, `6/10`) score higher than `ImmunoASO M3` (`0.769 [0.481, 1.000]`, `9/10`). Because `n_neg = 4`, all paired two-sided bootstrap `ΔAUROC` differences among the four neural models are statistically non-significant (`stratified p >= 0.595` mech, `p >= 0.148` raw; unstratified `p >= 0.669` / `p >= 0.204`). Vector PDF: [盲测湿实验ASO性能对比.pdf](docs/figures/%E7%9B%B2%E6%B5%8B%E6%B9%BF%E5%AE%9E%E9%AA%8CASO%E6%80%A7%E8%83%BD%E5%AF%B9%E6%AF%94.pdf); source artifact: [`causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json).*

<details>
<summary>Exact control-free True-Targeted-17 blind ASO table (95% bootstrap CIs, AUPRC, within-gene concordance, continuous Spearman ρ, and M0–M3 ablations)</summary>

| Model / Operator Step (`True-Targeted-17`, `0` NT/MM controls; AUPRC base = `0.765`) | Mech AUROC (95% CI) | Mech AUPRC | Raw AUROC (95% CI) | Raw AUPRC | Within-Gene `10` Pairs (Mech / Raw) | `NEAT1` 5-Walk `ρ` | `DUX4` 5-Tgt `ρ` (Mech / Raw) | `SELE` WUI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ImmunoASO `M3`** (monotonic `phi`-only) | **0.942** `[0.808, 1.000]` | **0.984** | 0.769 `[0.481, 1.000]` | 0.927 | **9/10** / **9/10** | **+1.000** | **+0.300 / +0.300** | **3/3** |
| APARENT2 `[77:127]` (`+thermo`) | 0.904 `[0.731, 1.000]` | 0.973 | **0.904** `[0.692, 1.000]` | **0.970** | 8/10 / **9/10** | +0.900 | -0.100 / **+0.300** | 3/3 |
| APARENT2 `[80:110]` (`+thermo`) | 0.904 `[0.731, 1.000]` | 0.973 | 0.846 `[0.596, 1.000]` | 0.954 | 8/10 / 8/10 | +0.900 | -0.100 / -0.100 | 3/3 |
| PolyaStrength (`+thermo`) | 0.885 `[0.692, 1.000]` | 0.970 | 0.865 `[0.654, 1.000]` | 0.963 | 6/10 / 6/10 | +0.700 | -0.700 / -0.500 | 3/3 |
| *Baseline: `Thermo-only` (`θ_thermo`, no neural model)* | 0.510 `[0.183, 0.846]` | 0.764 | 0.510 `[0.183, 0.846]` | 0.764 | 6.5/10 / 6.5/10 | — | — | — |
| *Ablation: ImmunoASO `M2` (+20-nt PF `ΔG_open`)* | 0.923 `[0.769, 1.000]` | 0.980 | 0.769 `[0.481, 1.000]` | 0.927 | 9/10 / 9/10 | +0.700 | +0.300 / +0.300 | 3/3 |
| *Ablation: ImmunoASO `M1` (+37 °C duplex)* | 0.923 `[0.769, 1.000]` | 0.980 | 0.769 `[0.481, 1.000]` | 0.927 | 9/10 / 9/10 | +0.700 | +0.300 / +0.300 | 3/3 |
| *Ablation: ImmunoASO `M0` (raw mask)* | 0.923 `[0.769, 1.000]` | 0.980 | 0.769 `[0.481, 1.000]` | 0.927 | 9/10 / 9/10 | +0.700 | +0.300 / +0.300 | 3/3 |
| *Ablation: ImmunoASO `Cis-Cal[80:110]` (`+thermo`)* | 0.885 `[0.692, 1.000]` | 0.968 | 0.712 `[0.385, 1.000]` | 0.903 | 8/10 / 8/10 | +1.000 | -0.100 / -0.100 | 3/3 |
| *Ablation: ImmunoASO `Cis-Only` (`+thermo`)* | 0.885 `[0.692, 1.000]` | 0.968 | 0.692 `[0.384, 0.962]` | 0.896 | 9/10 / 9/10 | +0.700 | +0.300 / +0.300 | 3/3 |

Paired two-sided stratified bootstrap (`10,000` resamples) on `True-Targeted-17` (`ImmunoASO M3` minus baseline): Mech `ΔAUROC` vs. `APARENT2 [80:110]` / `[77:127]` = `+0.038 [-0.115, +0.231]` (`p = 0.736`), vs. `PolyaStrength` = `+0.058 [-0.115, +0.250]` (`p = 0.595`); Raw `ΔAUROC` vs. `APARENT2 [77:127]` = `-0.135 [-0.365, +0.000]` (`p = 0.148`), vs. `APARENT2 [80:110]` = `-0.077 [-0.288, +0.096]` (`p = 0.446`), vs. `PolyaStrength` = `-0.096 [-0.346, +0.077]` (`p = 0.446`). Control-bearing slices retained only in [`causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json) for provenance (`Human-24` includes `7` NT/MM controls → pure-thermo AUROC `0.822`; `Targeted-19` includes `2` MM controls → pure-thermo `0.673`; `GrpA-15` includes `5/6` NT/MM controls → pure-thermo `0.926`; `Mouse-5` has `4` actives vs. `1` `θ = 0` control → pure-thermo `1.000`, while `ImmunoASO M3` scores `3/4` WUI direction hits vs. `4/4` for `APARENT2`). Adding 100%-symmetric `ds_refold` raises raw `True-Targeted-17` AUROC for `ImmunoASO M3` to `0.8269` and `APARENT2 [77:127]` to `0.9231`.

</details>

### 6. Autoimmune Canonical Tandem-3'UTR Candidate Panel (*In Silico*, 1-nt `MC=64`)

Using the unified model in `B_NAIVE` with 1-nt high-resolution tiling and synchronized `MC=64` + `M3_monotonic_evict_phi_only`, `15/15` stepped steric-blocking oligos across five Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune targets (`IFNAR1`, `RUNX1`, `UBE2L3`, `PRDM1`, `MAP3K7`; three zero-leakage loci on `chr21–22`) pass `ΔWUI > 0`, `ΔPAU drop > 0`, 20-nt partition-function Roche duplex window `[-38, -24] kcal/mol`, `0` common SNPs, and `0` pre-mRNA exact matches (`d = 0`), with `0` API errors across all 41 Ensembl-audited candidate genes. Best per-gene off-target `ΔΔG` selectivity reaches `+3.9 kcal/mol` (`RUNX1-MW1`), `+3.5 kcal/mol` (`IFNAR1-MW3`), `+2.1 kcal/mol` (`UBE2L3-MW2`), and `+1.9 kcal/mol` (`PRDM1-MW3`), whereas `MAP3K7` exhibits tight snoRNA/snRNA off-target margins (`-0.2` to `+0.2 kcal/mol`; `MAP3K7-MW1` is clean of `hTLR8` motif hazard at `tlr78_stealth_v2 = 89.19` [`stealth_score = 0.6033`], while `14/15` active oligos retain predicted `hTLR8` motif flags). Explicit biological disqualifications (`IFNAR2` dominant-negative Intron 8 ALE, `CD40` 141-bp short UTR, `IKZF1`, `TNFAIP3`, `BACH2`, `MAVS`, `MAPK1`) and *in silico* caveats are recorded in [`wetlab_microwalk_panel_causal_v2_phase4.csv`](results/wetlab_microwalk_panel_causal_v2_phase4.csv) and [`autoimmune_aso_causal_v2_phase4_pharma_summary.json`](results/autoimmune_aso_causal_v2_phase4_pharma_summary.json).

---

## Verification, Formal Invariants, Performance & Codebase Hygiene

Beyond scientific benchmarks, the repository ships with four automated engineering and formal-verification artifacts that lock correctness, numerical parity, and maintainability:

| Pillar | Verification Script / Artifact | Verified Outcome |
| :--- | :--- | :--- |
| **Formal Invariants & Counterexamples** | [`eval/verify_formal_invariants.py`](eval/verify_formal_invariants.py) · [`docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md`](docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md) · [`formal_invariants_proof_report.json`](results/formal_invariants_proof_report.json) | `20` machine-checked invariants (`z3-solver 5.5.0` + `sympy 1.13.1` + live autograd, `< 12 s`, `0` timeouts). Initial audit uncovered `11` concrete code-bug witnesses (`7` root causes: `-1e9` masking leaks, all-False / `+inf` edge cases, asymmetric `+/-` strand bounds, empty ViennaRNA SWIG crash, unsorted/zero-span PAS coordinates, `NaN base_pdui`, non-contiguous span indexing); all `7` were patched, recompiled, and re-verified to **`0` remaining `REAL_CODE_BUG`s across all 20 audited invariants and tested witnesses** (`14 PROVED`, `6 MIXED` strictly covering biological truths and explicit design boundaries), with nonzero exit enforced on any failed check or real bug. |
| **Property-Based Bug Regression** | [`tests/test_bug_regression_properties.py`](tests/test_bug_regression_properties.py) · [`bug_regression_property_report.json`](results/bug_regression_property_report.json) | **`22` historical bug families** encoded as `22` deterministic `Hypothesis` property tests (`1,730` randomized examples, including padded production training-loss KL backward and native input-validation guards) plus `1` exhaustive RFC-8259 JSON audit across `results/` (`23/23` test methods PASS). |
| **Native C++17+OpenMP & Batched Speedups** | [`eval/bench_100x_speedup.py`](eval/bench_100x_speedup.py) · [`benchmark_100x_speedup.json`](results/benchmark_100x_speedup.json) | Measured end-to-end output parity `max_abs_diff <= 5.19e-7` (intermediate RBP Conv activation parity `4.77e-6`): `bpp_tri_to_unpaired` **`260.0×`** (`30.3 → 0.12 ms`), `ImmunoASOUnified` M0–M3 `MC=64` competition **`137.4×`** vs. serial (`4.55×` vs. padded batch), fused C++ `sync_mc_project_and_bio` **`27.9×`** (`0.0` diff), RBP Conv local-patch **`8.66×`**, `CisEncoderV2` **`2.56×`**, and full CPU `MC=64` end-to-end **`1.78×–1.86×`** on the synthetic benchmark locus (CPU Amdahl ceiling dominated by the frozen 4-layer Transformer's dense attention). |
| **Codebase Distillation** | [`codebase_distillation_audit.json`](results/codebase_distillation_audit.json) | AST-verified removal of `78` dead legacy scripts (`36,245` LOC) plus `1,158` trimmed dead LOC (`37,403` legacy LOC removed, **`50.45%`** of the `74,141`-LOC pre-distillation surface) while retaining all required checkpoint producers; net repository stands at `54` first-party files / `44,088` LOC (`-54.6%` files / `-24.3%` LOC vs. `HEAD` after adding Route A/C, P0 diagnostics, Z3 prover, 23-test property suite, and speedup harness), with `0` broken imports or links. |

---

## Scope, Limitations, and Audit Documentation

Independent adversarial code, biophysics, data-leakage, external-SOTA, and formal-invariant audits established the following empirical boundaries:

- **Long-range sequence context on immune 3'aQTLs**: On Primary CD4+ T-cell 3'aQTLs (`n = 227/227`), 524-kb `Borzoi` (`69.6%`) outperforms all local models (`57.3%–60.4%`; unadjusted McNemar `p = 0.0275`, `BH-FDR = 0.110` vs. `ImmunoASO`), with the widest margin on `potential_ALE` loci (`72.4%` vs. `58.6%`), reflecting distal splice-coupled regulation outside 205-nt/1-kb windows. On B-cell lineage cohorts (`EBV-LCL` and `Primary Naive B`), `ImmunoASO` holds the highest full-cohort accuracy (`78.4%` and `75.9%`), though paired differences vs. `Borzoi` are not statistically significant (`McNemar p = 0.458` and `p = 0.804`) and the small blind `chr20–22` subsets are tied (`8/10` and `5/6`).
- **Unseen-RBP `do(RBP = 0)` remains exploratory**: While seen-RBP knockdown direction accuracy reaches `72.1%` (TREND-DB) and `71.1%` (Core CPA 14), zero-shot unseen-RBP direction remains modest (`54.1%` on both TREND-DB `20/37` and LABRAT `230/425`). Diagnostic `P0-D` ([`p0d_rbp_family_holdout.json`](results/p0_diagnostics/p0d_rbp_family_holdout.json)) audited protein-domain/binding descriptors as a family-holdout proxy for rank-1 transfer (not direct ESM-2 embeddings), observing `52.8%` held-out accuracy under the specified `chr1–17`-calibrated per-RBP sign procedure and revealing `80%–100%` missing-value contamination (`0` strict non-significant finite negatives in TREND-DB) in upstream affectedness negatives; rank-1 zero-shot KD transfer and NA-label retraining were therefore deliberately not pursued.
- **Blind ASO sample size, scoring-rule sensitivity & upstream eCLIP disclosure**: After stripping non-binding NT/MM controls (which inflate `GrpA-15` to `0.926` and `Mouse-5` to `1.000` under pure thermodynamics `θ_thermo` alone), the control-free human blind set (`True-Targeted-17`) contains only `13` active vs. `4` real on-target weak oligos (`52` pooled pairs; `10` within-gene pairs). Point estimates depend on the readout convention—under mechanism-matched scoring (`Δd_t` for multi-PAS, `single_pas_prob_drop` for `K = 1`), `ImmunoASO M3` scores `0.942 [0.808, 1.000]` (`Within-gene 9/10`, `NEAT1 +1.000`) vs. `APARENT2 0.904 [0.731, 1.000]` (`8/10`) and `PolyaStrength 0.885 [0.692, 1.000]` (`6/10`), whereas under unified raw `target_logit/strength_drop` (proved gauge-shift sensitive in `INV-03`), `APARENT2 [77:127]` (`0.904 [0.692, 1.000]`) and `PolyaStrength` (`0.865 [0.654, 1.000]`) exceed `ImmunoASO M3` (`0.769 [0.481, 1.000]`)—and **no paired neural-model difference reaches statistical significance (`two-sided stratified bootstrap p >= 0.148` raw, `p >= 0.595` mech)**. Note also that the frozen upstream 126-RBP foundation encoder (`rbp126_v3_1024nt_backbone.pt`) was pretrained on ENCODE `chr1–17` eCLIP peaks (`11/12` blind wet-lab genes reside on `chr1–17`, `AKT2` on `chr19`), whereas all downstream APA training supervision strictly excludes all 12 blind wet-lab genes (`0` genes / `0` rows).
- **Translational ASO candidates require wet-lab validation**: The Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune panel (`IFNAR1`, `RUNX1`, `UBE2L3`, `PRDM1`, `MAP3K7`) comprises *in silico* leads only; `14/15` active oligos retain predicted `hTLR8` motif flags (`MAP3K7-MW1` clean at `tlr78_stealth_v2 = 89.19`, `stealth_score = 0.6033`), `MAP3K7` carries tight snoRNA/snRNA off-target margins (`-0.2` to `+0.2 kcal/mol`), and modification energetics (`2'-MOE`, `5mC`, `PS`) are literature approximations. Empirical `T_m`, 3'RACE/RT-qPCR, RNA-seq off-target profiling, protein assays, and primary-cell TLR7/8 screens remain mandatory before any translational claim.
- **Chemistry-model decoupling**: An auxiliary Graph Transformer evaluated on `ASO Atlas 2.0` (`r = 0.5162` on unseen Gapmer targets) is decoupled from steric-blocking ranking because RNase H1 Gapmers are out-of-distribution for uniform `2'-MOE` steric blockers.

Full audit trails and verification ledgers are documented in:
- Formal invariants & counterexamples specification: [`docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md`](docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md)
- Four-track adversarial audit & remediation ledger: [`docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md`](docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md)
- Four-pillar unified verification report: [`docs/PHASE4_FINAL_FIXED_REPORT_20261205.md`](docs/PHASE4_FINAL_FIXED_REPORT_20261205.md)
- External SOTA paper & upstream source forensic audit: [`docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md`](docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md)
- Independent code & data-leakage audit report: [`docs/CODEX_AUDIT_REPORT_20261205.md`](docs/CODEX_AUDIT_REPORT_20261205.md)

---

## Models, Artifacts, and Archived End-to-End Baseline

Large binary checkpoints (`*.pt`), genome sequences (`data_raw/hg38.2bit`), and third-party weights (`APARENT2`, `PolyaStrength`, `Borzoi`) are excluded from Git and must be trained with the scripts below or staged locally under `checkpoints/` and `data/`.

| Component | Checkpoint Path (Local) | Trainable Params | Training Entry Point |
| :--- | :--- | :---: | :--- |
| **ImmunoASO** (Unified Core + Embedded `GTExLowRankHead`) | `checkpoints/causal_v2/immunoaso_unified_best_ema.pt` | `1.34M` (`1,336,780`) | [`train/causal_v2/train_immunoaso_unified.py`](train/causal_v2/train_immunoaso_unified.py) + [`train/causal_v2/train_gtex_lowrank_head.py`](train/causal_v2/train_gtex_lowrank_head.py) |
| 126-RBP Foundation Encoder (Frozen, 1,024-nt) | `checkpoints/v2_production/rbp126_v3_1024nt_backbone.pt` | `8.9M` | [`train/v2_production/train_v3_rbp126_1024nt.py`](train/v2_production/train_v3_rbp126_1024nt.py) |

### Archived End-to-End Baseline (16-kb ResU-Net + Transformer)

An archived 16-kb end-to-end baseline (`50.49M` parameters, annotation-free 7-channel ResU-Net + RoPE-SwiGLU Transformer with an explicit 126-RBP bottleneck; [`immunoaso/models/v10_causal_apa.py`](immunoaso/models/v10_causal_apa.py)) is preserved for provenance and ablation comparisons (`chr20–22` unfiltered `n = 641` PAU `r = 0.8713`, dense 8-bp 126-RBP eCLIP `AUROC = 0.9230` / `AUPRC = 0.0271` across `n = 123` factors). Complete model inventories and archived ablations are maintained in [`MODEL_REGISTRY.md`](MODEL_REGISTRY.md), [`results/immunoaso_v10_1_summary.json`](results/immunoaso_v10_1_summary.json), and [`results/v10_1_final_closure_summary.json`](results/v10_1_final_closure_summary.json).

---

## Installation and Reproducibility

### 1. Environment Setup

Requires **Python ≥ 3.10**, **PyTorch ≥ 2.1**, and a C++17 compiler (`g++` or `clang++`) for native OpenMP kernels. Optional dependencies: `ViennaRNA` (`RNA` Python bindings) for co-transcriptional `hc_add_up` partition-function opening energy, `h5py` for HDF5 packs, `pyliftover` for building the `hg19→hg38` matched-2PAS GTEx sidecar (`data_prep/build_phase2_matched2pas_gtex.py`), `borzoi-pytorch` for 524-kb Borzoi comparisons, `hypothesis` for property tests, and `z3-solver` + `sympy` for formal invariant proofs.

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO

pip install -r requirements.txt
pip install -e .

# Compile C++17 + OpenMP kernels (immunoaso/csrc/immunoaso_core.cpp)
python build_cpp.py

# Verify unit, Route A/C invariant, C++ equivalence, and 22-bug Hypothesis property suites
python tests/test_cpp_phase4_accel.py
python -m unittest -v tests/test_core.py tests/test_route_a_invariants.py tests/test_route_c_sidecar.py tests/test_route_c_gtex_head.py tests/test_bug_regression_properties.py

# Verify all 20 Z3/SymPy formal invariants and microbenchmarks
python eval/verify_formal_invariants.py
python eval/bench_100x_speedup.py
immunoaso info
immunoaso bench-cpp
```

### 2. Training and Reproducing ImmunoASO Benchmarks

All training and evaluation scripts enforce strict IEEE `float32` (`NVIDIA_TF32_OVERRIDE=0`, `float64` softmax/mixing for multi-PAS aggregation) and write strict RFC-8259 JSON/CSV outputs to `results/`.

```bash
# Train Phase 1 MPRA-only CisEncoderV2 prerequisite, unified ImmunoASO core, matched-2PAS sidecar, and GTExLowRankHead
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python train/causal_v2/train_phase1_v2_and_sota.py
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python train/causal_v2/train_immunoaso_unified.py --geo-uses-rbp 1
IMMUNOASO_ROOT=$(pwd) python data_prep/build_phase2_matched2pas_gtex.py
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python train/causal_v2/train_gtex_lowrank_head.py --device cuda

# Cis MPRA (21,734 measured variants) and external SOTA comparison
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/eval_phase1_v2_reviewer_clean_4sota.py --device cuda

# 100% blind wet-lab APA-ASO benchmark (synchronized MC=64 pure-neural + symmetric ds_refold track)
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/eval_phase4_pillar4_wetlab_blind.py --device cuda --mask-mode mc64

# 100%-paired official Borzoi 524-kb (unclip=False, --rc) and unified 4-SOTA 3'aQTL table
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/eval_phase4_borzoi_fixed_hpc.py --device cuda --rc
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 IMMUNOASO_DEVICE=cuda python eval/eval_phase4_unified_4sota_3aqtl.py

# Ensembl GRCh38 canonical terminal-exon tandem-3'UTR autoimmune panel (1-nt MC=64)
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase audit
IMMUNOASO_ROOT=$(pwd) NVIDIA_TF32_OVERRIDE=0 python eval/refresh_autoimmune_aso_phase4_pharma.py --phase gpu --device cuda --mask-mode mc64
IMMUNOASO_ROOT=$(pwd) python eval/refresh_autoimmune_aso_phase4_pharma.py --phase finalize

# Regenerate all five Nature-grade benchmark bar charts from results/
python scripts/plot_readme_nature_benchmarks.py
```

Dataset builders (including [`data_prep/build_phase2_matched2pas_gtex.py`](data_prep/build_phase2_matched2pas_gtex.py), [`data_prep/refresh_wave1_packs.py`](data_prep/refresh_wave1_packs.py), and [`data_prep/build_borzoi_v2clean_pack.py`](data_prep/build_borzoi_v2clean_pack.py)) reside in [`data_prep/`](data_prep/).

---

## Repository Layout

```text
.
├── immunoaso/              # Core Python package, unified model definition, biophysical ASO operator, CLI
│   ├── models/             # causal_apa_v2.py, aso_operator.py, rbp_encoder.py, external_sota.py, v10_causal_apa.py
│   └── csrc/               # C++17 + OpenMP kernels (immunoaso_core.cpp)
├── data_prep/              # MPRA, PolyASite 2.0, GTEx matched-2PAS sidecar, TREND-DB/LABRAT, Borzoi, and 3'aQTL builders
├── train/                  # Unified end-to-end trainer, decoupled GTEx low-rank head trainer, and frozen RBP encoder trainer
├── eval/                   # Frozen benchmarks, P0 diagnostics, formal-invariant prover, microbenchmarks, and autoimmune panel
├── scripts/                # Publication-grade README benchmark figure generator
├── results/                # Committed single-source JSON and CSV benchmark, proof, and audit artifacts
├── docs/                   # Verification reports, formal-invariant specs, adversarial audits, and figures/
├── tests/                  # Unit, Route A/C invariant, C++ equivalence, and 22-bug Hypothesis property tests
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
