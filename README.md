# ImmunoASO v4.2

[![Version 4.2.0](https://img.shields.io/badge/Version-4.2.0-0A66C2.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![C++17 OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)](build_cpp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**ImmunoASO v4.2** is a zero-leakage, four-module causal modeling and therapeutic design platform for human alternative polyadenylation (APA) and autoimmune steric-blocking antisense oligonucleotides (ASOs). It couples **1-bp cis-regulatory cleavage physics** (`CisEncoderV2`), **16-nt ASO-footprint 263-RBP spatial binding** (`RBPFoundationEncoder263`), **multi-cohort thermodynamic counterfactual APA inference across 146 human RBPs and all 14 core CPA subunits** (`CausalAPA v4.2` with `ESM-2 650M` + GEARS-style GNN), and **chemistry-resolved innate-immune safety & nuclear pre-mRNA off-target screening** (`TLR78SafetyScorer`, *Nature Immunology* 2026 PMC13043311 + Kim *Nature* 2023), accelerated by native C++17/OpenMP kernels.

---

## Architecture Overview: Four-Module Frozen-Modular Fusion

Because cis-MPRA (`~10^6` sequences), RBP-CLIP (`~10^6` peaks), human RBP-knockdown causal APA (`6,432` tandem 3'UTR loci / `140,213` finite pairs), and chemistry-resolved TLR7/8 immunogenicity (`176` cryo-EM/HEK trimers) span four orders of magnitude in sample size, **ImmunoASO v4.2** trains each specialist foundation module on its largest clean dataset and fuses Modules 1–3 via **frozen modular composition** (empirically verified to outperform end-to-end last-layer unfreezing across every held-out `chr20–22` cohort in [EXP C](#2-phase-1b-causalapa-v42-146-rbps--14-core-cpa--fusion-ablation)).

```text
DNA Sequence (Proximal pPAS / Distal dPAS, strict N -> [0,0,0,0])
   ├──▶ [Module 1: CisEncoderV2]              ──▶ 1-bp intrinsic cleavage potential f_cis (lib_ids = None)
   ├──▶ [Module 2: RBPFoundationEncoder263]   ──▶ 263-RBP binding + 64x 16-nt spatial footprints (assay_bias = 0)
   │                                                  │
   │                                                  ▼ (frozen spatial/local context + 16-nt ASO target bins)
   └──▶ [Module 3: CausalAPA v4.2 Ensemble]   ◀── Frozen Centered ESM-2 (650M) + 287x287 RBP Similarity GNN
            │   (Thermodynamic logit-space: ΔWUI = σ(ℓ_WT + Δℓ) - σ(ℓ_WT), cohort_id = None, detached σ)
            ▼ Counterfactual ΔWUI(gene, RBP) ± σ  ──▶ Zero-shot Primary B-cell / SLE DN2 target triage
        [Module 4: TLR78SafetyScorer + v4_designer + C++17 Off-Target]
            └──▶ 20-nt steric ASOs on 16-nt RBP hotspots + 2'-MOE/LNA/5mC TLR8 shield + matched NT controls
```

| Module | Class & Implementation | Core Architecture & Physics | Anti-Leakage & Debiasing Guarantees |
| :--- | :--- | :--- | :--- |
| **Module 1** | [`CisEncoderV2`](immunoaso/models/causal_apa_v2.py) | Zero-downsampling 10-layer dilated ResNet (`~3.68M` params, RF `275 nt`, CSE aligned at idx `70`, calibrated `[80:110]` band `d0 = +2.72389`) | `12`-library MPRA distal bias discarded (`lib_ids = None`); strict float32 + float64 softmax |
| **Module 2** | [`RBPFoundationEncoder263`](immunoaso/models/rbp_encoder_263.py) | 1,024-nt dilated Conv + 4-layer Pre-LN Transformer (`263` human RBPs across Tier 0–3 incl. primary CD4/CD8 T cells, macrophages & core CPA; `64` 16-nt spatial bins) | `head_assay_bias` strictly zeroed at inference (`extract_intrinsic`); `181k` sticky peaks, all `10` Pillar-4 blind genes (`±10 kb`) & `chr20–22` paralogs (`≥30%` ID) purged; `N → [0,0,0,0]` |
| **Module 3** | [`CausalAPAv4`](immunoaso/models/causal_apa_v4.py) (`v4.2` 3-seed ensemble) | Compact (`~40K` params) thermodynamic logit-space bilinear oracle + proteome-centered `ESM-2 (650M)` (`287` RBPs) + 2-layer `ResidualSGConv` GNN + detached heteroscedastic uncertainty `σ` | Trained on `140,213` strictly finite non-NA KD rows (`146` RBPs / `14/14` Core CPA, zero `NA→0` fill); blind genes & `chr20–22` paralogs purged across all 3 cohorts; `cohort_log_scale` pinned to `1.0` (`cohort_id = None`) at inference |
| **Module 4** | [`TLR78SafetyScorer`](immunoaso/models/safety_chem.py) · [`v4_designer.py`](immunoaso/pipeline/v4_designer.py) · [`aso_operator.py`](immunoaso/models/aso_operator.py) | PMC13043311 sugar-resolved (`O/M/L/d/r` + `5mC`) hTLR7/8/mTLR7 scorer & sugar-shield optimizer + ViennaRNA 37 °C `ΔG_open` & duplex accessibility guard + Kim-2023 nuclear pre-mRNA off-target scan | Zero fitted parameters on Pillar-4 wet-lab ASOs; hard gates (`hTLR8 < 1.30×`, no `GGGG`, `dT < 8`, `LNA ≤ 35%`, 5'-3mer matched NT controls); C++17+OpenMP up to `260×` |

> **Provenance Note on Unified Route A+C**: The single-checkpoint [`ImmunoASOUnified`](immunoaso/models/causal_apa_v2.py) (`1.34M` params with embedded `GTExLowRankHead`, paired with the frozen `126`-RBP encoder) remains fully preserved in this repository and serves the zero-shot 6-tissue GTEx and 100%-paired immune 3'aQTL benchmarks summarized in [Section 5](#5-cis-mpra-zero-shot-gtex-cross-tissue--immune-3aqtl-benchmarks).

---

## End-to-End Benchmark Summary

All metrics below are computed directly from committed RFC-8259 JSON artifacts in [`results/v4/`](results/v4/) and [`results/`](results/) under strict chromosome holdout (`chr1–17` train, `chr18–19` val, `chr20–22` test), Ensembl `chr20–22` paralog purging (`perc_id ≥ 30%`), and permanent `±10 kb` blind-gene exclusion.

### 1. Phase 1A: `RBPFoundationEncoder263` Spatial Atlas (`chr20–22` Zero-Leakage Audit)

Source artifact: [`results/v4/rbp263_chr20_22_audit.json`](results/v4/rbp263_chr20_22_audit.json) (`assay_bias = 0.0`, `0` blind-gene overlaps, `0` `chr20–22` paralog overlaps).

| Tier / Evaluation Slice (`chr20–22` Held-Out) | Tracks Audited | Mean Local AUROC | Median Local AUROC | Key Representative Tracks |
| :--- | :---: | :---: | :---: | :--- |
| **All Audited RBPs (Local `±128 nt` / Wide `±450 nt`)** | `246` / `252` | **0.8520** (`0.8338` wide) | **0.8764** | `CSTF2 0.9525`, `ELAVL1 0.9498`, `EIF4B 0.9484`, `ZFP36L2 0.9470`, `CSTF2T 0.9412` |
| **Tier 0** (Canonical High-Depth eCLIP/Skipper) | `54` | **0.8867** | — | `PTBP1`, `HNRNPC`, `TARDBP`, `MBNL1`, `U2AF2`, `RBFOX2` |
| **Tier 2** (Primary Immune & Inflammatory RBPs) | `38` | **0.8687** | — | `THP1_Macrophage 0.9600`, `Primary_Human_CD4_T 0.8355`, `Primary_Human_CD8_T 0.8241` |
| **Tier 1** (Core CPA & Cleavage Machinery) | `42` | **0.8523** | — | `CSTF2 0.9525`, `CSTF2T 0.9412`, `CPSF6 0.8766`, `PABPN1 0.8565`, `NUDT21 0.8522` |
| **16-nt Spatial Footprint** (`52,762` bound pairs, `64` bins) | `246` | **0.8078** (64-bin AUROC) | — | **Top-3 bin hit rate = `62.79%`** vs. `4.69%` random (**13.4× enrichment**) |

### 2. Phase 1B: `CausalAPA v4.2` (146 RBPs / 14 Core CPA) & Fusion Ablation

Source artifacts: [`results/v4/causal_apa_v4_2_zero_leakage_report.json`](results/v4/causal_apa_v4_2_zero_leakage_report.json) · [`results/v4/causal_apa_v4_zero_leakage_report.json`](results/v4/causal_apa_v4_zero_leakage_report.json).

`CausalAPA v4.2` unifies **three strictly finite non-NA human KD cohorts** (`140,213` rows across `4` cell lines: `GSE290282` HEK293T canonical anchor `70,723` rows, `ENCODE LABRAT v2` HepG2/K562 `56,901` strictly finite `raw_dpsi` rows with zero `NA→0` fabrication, and balanced `TREND-DB v2` BE(2)-C `12,589` rows covering **14/14 Core CPA subunits**: `CPSF1/2/3/3L/4/6/7, CSTF1/2/2T/3, FIP1L1, NUDT21, PABPN1`). Cross-cohort purging removes `135` Pillar-4 blind-gene rows (`train/val`) and `10,686` `chr20–22` paralog rows (`train`).

| Held-Out `chr20–22` Benchmark (Sequence-Only, `cohort_id = None`) | `CausalAPA v4.0` (`33` RBPs) | **`CausalAPA v4.2` (`146` RBPs / `14` Core CPA)** | Key Gain / Finding |
| :--- | :---: | :---: | :--- |
| **GSE290282 Cov-8** (`n = 826`, vs. locked v2 `MSE 0.01958, sign 64.1%`) | `r=0.2797`, `ρ=0.2454`, `MSE=0.01543`, `sign=69.90%`, `top50=86.54%` | `r=0.2736`, **`ρ=0.2642`**, **`MSE=0.01536`** (`-21.6%` vs. v2), **`sign=73.79%`**, **`top50=90.38%`** | **`+9.7%` sign vs. v2**, **`90.4%`** top-50% confident sign accuracy |
| **GSE290282 Direct-CLIP 16** (`n = 1,608`) | `r=0.2232`, `sign=66.46%`, `top50=82.93%` | `r=0.2213`, **`sign=70.12%`**, **`top50=85.37%`** | **`+3.7%`** active sign, **`+2.4%`** top-50% confident sign |
| **GSE290282 All-33** (`n = 3,177`) | `r=0.2008`, `MSE=0.01393`, `sign=59.84%` | `r=0.1903`, `MSE=0.01407`, **`sign=60.89%`** | Preserves GSE calibration while expanding `33 → 146` RBPs |
| **LABRAT ENCODE 107 RBPs** (`n = 3,380`, HepG2+K562) | *Not trained* | **`r=0.1230`**, **`ρ=0.1597`**, `within_r=+0.0268`, `top50=62.53%`, `unc_ρ=+0.177` | Broad cross-cell-line generalization & calibrated uncertainty |
| **TREND-DB Core-CPA 14** (`n = 706`, all 14 subunits) | *Not trained* | **`r=0.3135`**, **`ρ=0.2945`**, **`sign=68.57%`**, **`top50=86.43%`** | `CPSF6 94.4%`, `NUDT21 89.6%`, `CPSF7 100%`, `FIP1L1 r=0.246` |
| **Double Zero-Shot: 5-Fold LRO** *(purged across all 3 cohorts)* | `r=0.0683`, `sign=58.27%` | **`r=0.0817`**, **`ρ=0.0835`**, `within_r=+0.0432`, `sign=57.74%` | **`+19.6%`** relative Pearson `r` lift on unseen RBPs × `chr20–22` |
| **Double Zero-Shot: Strict Leave-Family-Out** *(paralog-purged)* | `r=0.0013`, `within_r=+0.0224` | **`r=0.0625`**, **`ρ=0.0562`**, **`within_r=+0.0491`**, `sign=55.64%` | **48× Pearson `r` jump** across entirely unseen RBP protein families |

<details>
<summary>EXP C Head-to-Head Fusion Ablation: Frozen Modular Fusion vs. Unfrozen Last-Layer E2E Fine-Tuning (Seed 42)</summary>

Unfreezing the final Transformer layer + prediction heads of `RBPFoundationEncoder263` (`lr = 1e-5`, 3 epochs; `chr20–22` CLIP preservation `r = 0.9986, MAE = 0.0039`) degrades global unseen-chromosome accuracy and calibration across all three held-out cohorts compared to **Frozen Modular Fusion**:

| Held-Out `chr20–22` Cohort (Seed 42) | **Frozen Modular Fusion (Locked)** | **Unfrozen Last-Layer E2E (`lr = 1e-5`)** | Verdict |
| :--- | :---: | :---: | :--- |
| **GSE290282 All-33** | **`r=0.1846`, `ρ=0.1635`, `MSE=0.01413`, `top50=69.63%`** | `r=0.1688`, `ρ=0.1360`, `MSE=0.01430`, `top50=64.40%` | **Frozen wins** (`+0.0158 r`, `+5.2%` top-50% sign) |
| **LABRAT ENCODE 107** | **`ρ=0.1499`, `MSE=0.01596`, `sign=57.83%`, `top50=63.27%`** | `r=0.1157`, `ρ=0.1396`, `within_r=+0.0518`, `sign=56.61%` | **Frozen wins** on global `ρ / MSE / sign` |
| **TREND-DB Core-CPA 14** | **`r=0.3160`, `ρ=0.3038`, `MSE=0.01264`** | `r=0.2900`, `ρ=0.2824`, `within_r=+0.0530`, `sign=70.00%` | **Frozen wins** (`+0.0260 r`, lower MSE) |

</details>

### 3. Phase 2: 100% Zero-Shot Primary Human B-Cell IFN Transfer & SLE DN2 Regulon

Source artifacts: [`results/v4/phase2_v4_2_primary_bcell_sle_report.json`](results/v4/phase2_v4_2_primary_bcell_sle_report.json) · [`results/v4/isoisg_primary_bcell_ifn_tandem_apa.tsv`](results/v4/isoisg_primary_bcell_ifn_tandem_apa.tsv) · [`results/v4/isoisg_lcl_ifn_tandem_apa.tsv`](results/v4/isoisg_lcl_ifn_tandem_apa.tsv) · [`results/v4/sle_dn2_dual_axis_rbp_regulon.tsv`](results/v4/sle_dn2_dual_axis_rbp_regulon.tsv).

Evaluated strictly zero-shot (`0` primary human B-cell, LCL, or SLE patient training samples ever seen; `assay_bias = 0.0`, `cohort_scale = 1.0`) on PacBio Iso-Seq `isoISG` (Zenodo 13282235) and `GSE135779` SLE DN2 B cells (21 SLE vs. 3 HC; bulk 38 SLE vs. 16 HC):

- **EBV-LCL B-Lineage IFN-α2 (`n = 220`, `97.3%` global 3'UTR shortening) — Root-Cause Resolution**: `CausalAPA v4.0` (33 GSE290282 RBPs, lacking `CSTF1/2/2T/3, CPSF1–4, FIP1L1, PABPN1`) failed (`r = -0.047, sign = 35.9%`). Unlocking all `14` Core CPA subunits in **`CausalAPA v4.2`** reverses this stress-test to **`Pearson r = +0.2771`, `Spearman ρ = +0.2281` (`p = 6.52 × 10⁻⁴`), `97.27%` directional accuracy (`214 / 220`)**!
- **Primary Human B-Cell ± IFN (`n = 29`, PolyASite 2.0 `86.2% / 79.3%`)**: Zero-shot mechanistic transfer improves from `v4.0` `r = +0.2625` to **`v4.2` `r = +0.3054`, `ρ = +0.2278`** (`trained-146: r = +0.3021`). Independently, `RBPFoundationEncoder263` makes an **unsupervised #1 / 263 rediscovery of the classic B-cell `CSTF2` (CstF-64) shortening axis** (`AUROC = 0.8632, p = 0.00167`, IFN `+1.193 log2FC`), with paralog `CSTF2T` ranking #4 (`AUROC = 0.8316, p = 0.00413`).
- **SLE Patient DN2 Dual-Axis Regulon & Lead Synthesis**: Separates nuclear CPA dysregulation (**`PABPN1` `+1.318`, `q = 0.0397`**; **`SAFB2` `+2.932`, `q = 0.0397`**; bulk `SRSF1 q = 0.0405`) from cytoplasmic stability dysregulation (**`PUM2` `+3.868`, `q = 0.0013`**; **`SSB` La autoantigen `+1.133`, `q = 0.0143`**; bulk `EIF4B q = 0.0096`). **`20 / 20` (100%)** top autoimmune/IFN lead ASOs pass all PMC13043311 hard safety gates with 5'-3mer matched NT controls.

### 4. Pillar-4 Blind Wet-Lab APA-ASO Benchmark (`ImmunoASO v4.2`, 29 Published ASOs)

Source artifacts: [`results/v4/pillar4_v4_2_wetlab_blind_report.json`](results/v4/pillar4_v4_2_wetlab_blind_report.json) (full end-to-end zero-leakage v4.2) · [`results/causal_v2_phase4_pillar4_wetlab_blind.json`](results/causal_v2_phase4_pillar4_wetlab_blind.json) (legacy Route A unified comparison).

All **`10 / 10`** Pillar-4 target genes (`SELE`, `NEAT1`, `AKT2`, `DUX4` FSHD 4qA161 haplotype, `TOP2A`, `IGHG1`, `MATR3`, `RALA`, `SEC63`, `NEO1`) were permanently purged (`±10 kb`) from **both** upstream `RBPFoundationEncoder263` pretraining and `CausalAPA v4.2` training/validation (`0` upstream CLIP leakage genes, `0` fitted ASO parameters, ViennaRNA 37 °C partition-function `ΔG_open`, synchronized `MC = 64`).

| `ImmunoASO v4.2` Zero-Leakage Ablation Track (`0` Fitted ASO Params) | Human All-24 AUROC | Targeted-19 AUROC | True-Targeted-17 AUROC | Human Multi-PAS GrpA (`n=15`) | `SELE` (`3/3`, `106344 > 106345`) | `NEAT1` 5-Walk `ρ` | Human GrpB (`n=9`) | Mouse C2C12 (`n=5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v4.2 M1`**: Module 1 `Cis-Cal[80:110]` (`+thermo`) | 0.8741 | 0.7692 | 0.6538 | **1.000** | 3/3, False | 0.90 | 0.700 | **1.000** (`4/4`) |
| **`v4.2 M2`**: Module 2 Core-CPA12 Evict Only *(no Cis!)* | 0.8951 | 0.8077 | 0.7115 | 0.889 | **3/3, True** | 0.80 | 0.750 | **1.000** (`4/4`) |
| **`v4.2 M3s`**: Module 1 + Module 2 16-nt Spatial Core-CPA12 | **0.9021** | **0.8205** | **0.7308** | **1.000** | **3/3, True** | 0.70 | **0.800** | **1.000** (`4/4`) |
| **`v4.2 M4`**: Module 1 + 2 + 3 (`CausalAPA-146` Potency) | **0.9021** | **0.8205** | **0.7308** | **1.000** | 3/3, False | **1.000** | **0.800** | **1.000** (`4/4`) |
| *External Cis SOTA: `APARENT2 [80:110]` (`+thermo`)* | *0.9301* | *0.8974* | *0.8462* | *1.000* | *3/3, True* | *0.90* | *0.850* | *1.000 (`4/4`)* |
| *External Cis SOTA: `PolyaStrength` (`+thermo`)* | *0.9231* | *0.9103* | *0.8654* | *1.000* | *3/3, True* | *0.70* | *0.800* | *1.000 (`4/4`)* |

- **16-nt Position-Specific RBP Eviction**: On `SELE`, `ISIS 106344` (`y = 0.85`) evicts `CSTF2 (0.732) / CSTF2T (0.719)` vs. `ISIS 106345` (`y = 0.65`, `0.590 / 0.637`), correcting the inverted Cis-only ranking (`1.55 < 1.80 → 3.45 > 3.22`). On `NEAT1`, lead `BoostPS1/2` directly evict `WDR33 (0.616 / 0.602)` (the direct `AAUAAA`-binding CPSF subunit) + `CSTF2`, achieving **perfect `NEAT1` 5-walk `ρ = 1.000`**.
- **Retrospective PMC13043311 Innate-Immune Audit on Published Wet-Lab ASOs**: **`6 / 6` (100%)** published `2'-OMe-PS` ASOs (`NEAT1`, Naveed *CMLS* 2021) carry hidden `hTLR8` Site-2 hazards (`1.44×–2.60×`). Module 4 flags `NEAT1_BoostPS1` for an intrinsic **`GGGG` G-quadruplex** + `2.60× hTLR8`, whereas the shorter wet-lab superior lead `NEAT1_BoostPS2` (`0.19` vs. `0.14`, dropping the 4th `G`) rescues cleanly to **`1.19×` PASS** (`28 / 29` = **`96.55%`** rescued overall), and flags *EMBO J* 2026 `NEO1_pPAS_2MOE` for a 5'-terminal human/mouse-divergent TLR7 confounder (`5'-GGC`).

### 5. Cis MPRA, Zero-Shot GTEx Cross-Tissue & Immune 3'aQTL Benchmarks

Evaluated with `CisEncoderV2` and the locked single-checkpoint `ImmunoASOUnified` (`GTExLowRankHead`, Route A+C) — full vector figures reproducible via [`scripts/plot_readme_nature_benchmarks.py`](scripts/plot_readme_nature_benchmarks.py):

<details>
<summary>View Cis MPRA (21,734 variants), Zero-Shot 6-Tissue GTEx, and 100%-Paired Immune 3'aQTL Figures & Exact Tables</summary>

- **Cis-Regulatory MPRA (`21,734` human variants)** ([`causal_v2_phase1_v2_reviewer_clean_4sota.json`](results/causal_v2_phase1_v2_reviewer_clean_4sota.json), [`route_a_cis_d0_calibration.json`](results/route_a_cis_d0_calibration.json)): `All r = 0.8842` (`ρ = 0.6172`), `SNV n = 17,591: r = 0.7350`, `CFIm TGTA n = 4,141: r = 0.9632` (`ρ = 0.8766`) vs. `APARENT2 [80:110]` (`0.8834 / 0.7401 / 0.9606`) and `PolyaStrength` (`0.8135 / 0.6431 / 0.8826`). Band calibration lifts `sensitive_genes` `r = 0.7466 → 0.7993`.
  <p align="center"><img src="docs/figures/%E9%A1%BA%E5%BC%8FMPRA%E5%8F%98%E5%BC%82%E7%9B%B8%E5%85%B3%E6%80%A7%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="68%" alt="Cis MPRA human variant Pearson correlation comparison"></p>
- **Zero-Shot Cross-Tissue GTEx (`6` strictly held-out tissues × `chr20–22`)** ([`route_c_gtex_lowrank_eval.json`](results/route_c_gtex_lowrank_eval.json)): `ImmunoASO (route_c_hybrid)` achieves gene-demeaned `ρ = +0.5263` (`All n = 583`, pairwise residual `ρ = +0.2011`, `15/15 > 0`, `93.3%` dir acc), `+0.5193` (`Both matched n = 286`), and `+0.4671` (`Exact match n = 158`), outperforming both the expression-only mean baseline (`+0.4837 / +0.4444 / +0.3884`) and legacy head (`+0.4432 / +0.4254 / +0.3975`). Static endogenous `chr20–22` (`721` loci): `WUI r = 0.7436`, `PAU r = 0.8182`.
  <p align="center"><img src="docs/figures/%E8%B7%A8%E7%BB%84%E7%BB%87GTEx%E6%9C%AA%E8%A7%81%E7%BB%84%E7%BB%87%E9%A2%84%E6%B5%8B%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="80%" alt="Zero-shot cross-tissue GTEx Spearman correlation comparison"></p>
- **100%-Paired Zero-Shot Immune 3'aQTL (`373 / 373` lead loci)** ([`causal_v2_phase4_unified_4sota_3aqtl.json`](results/causal_v2_phase4_unified_4sota_3aqtl.json)): `ImmunoASO` achieves the highest point accuracy on B-cell cohorts (`EBV-LCL: 78.4%`, `69/88`, `ρ = 0.562`; `Primary Naive B: 75.9%`, `44/58`, `ρ = 0.575`) vs. `Borzoi 524-kb` (`72.7%` and `72.4%`, McNemar `p = 0.458 / 0.804`), `APARENT2` (`72.7% / 69.0%`), and `PolyaStrength` (`76.1% / 65.5%`). On `Primary CD4+ T` (`n = 227`), 524-kb `Borzoi` leads at `69.6%` vs. `ImmunoASO 60.4%` (`McNemar p = 0.0275, BH-FDR = 0.110`), driven by distal `potential_ALE` loci (`72.4%` vs. `58.6%`).
  <p align="center"><img src="docs/figures/%E5%85%8D%E7%96%AB%E7%BB%86%E8%83%9E3%E7%AB%AFaQTL%E6%96%B9%E5%90%91%E5%87%86%E7%A1%AE%E7%8E%87%E5%AF%B9%E6%AF%94_%E9%A2%84%E8%A7%88.png" width="80%" alt="100%-paired zero-shot immune 3'aQTL direction accuracy"></p>

</details>

---

## Zero-Friction `immunoaso` CLI Quickstart

```bash
# 1. Inspect environment, C++17+OpenMP acceleration, and checkpoint status
immunoaso info
immunoaso bench-cpp

# 2. Score an ASO under exact PMC13043311 sugar chemistry (O=2'-OMe, M=2'-MOE, L=LNA, d=DNA)
immunoaso score-aso --seq GTCTGTGTTCTTCTGGTCCA --chem OOOOOOOOOOOOOOOOOOOO

# 3. Auto-shield TLR8 Site-2 hotspots (2'-MOE / LNA + 5mC) and synthesize a 5'-3mer matched NT control
immunoaso optimize-chem --seq TTTATTTGTGCTGTAAAGGG --prefer M

# 4. Batch-audit a wet-lab synthesis order CSV/TSV
immunoaso audit-order --input my_aso_orders.tsv --out my_aso_orders_shielded.tsv --prefer M

# 5. Design top-k steric-blocking ASO leads across a 1,024-nt PAS window (uses RBP263 16-nt hotspots when staged)
immunoaso design --seq <1024nt_PAS_SENSE_SEQUENCE> --aso-len 20 --top-k 10 --out leads.json

# 6. Score a 3'UTR genetic variant (WT vs ALT 1,024-nt sense sequence) with CisEncoderV2 + RBP263
immunoaso score-variant --wt-seq <WT_1024nt> --alt-seq <ALT_1024nt> --top-k 10

# 7. Kim-2023 clinical nuclear pre-mRNA off-target scan (with nusinersen / milasen references)
immunoaso scan-offtarget --seqs TTTATTTGTGCTGTAAAGGG --fasta pre_mrna.fa.gz --clinical --with-clinical-refs
```

---

## Verification, Formal Invariants, Performance & Transparent Limitations

| Pillar | Verification Script / Artifact | Verified Outcome |
| :--- | :--- | :--- |
| **Phase 1 v4 / v4.2 Unit & Invariance Suite** | [`tests/test_phase1_v4_models.py`](tests/test_phase1_v4_models.py) | `5/5` PASS: strict `N → [0,0,0,0]`, bitwise `assay_bias = 0` invariance, zero-shot `seen_residual = 0` invariance, thermodynamic `(0, 1)` boundary physics, `cohort_log_scale` inference invariance (`cohort_id = None` / `0`), and `v4_designer` end-to-end order audit / design / variant scoring |
| **Formal Invariants & Counterexamples** | [`eval/verify_formal_invariants.py`](eval/verify_formal_invariants.py) · [`docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md`](docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md) | `20` machine-checked invariants (`z3-solver` + `sympy` + autograd, `< 12 s`): all `7` discovered root-cause bug classes patched and re-verified to **`0` remaining `REAL_CODE_BUG`s** (`14 PROVED`, `6 MIXED` design/biological boundaries) |
| **Property-Based Regression & Hygiene** | [`tests/test_bug_regression_properties.py`](tests/test_bug_regression_properties.py) · [`tests/test_route_c_sidecar.py`](tests/test_route_c_sidecar.py) | `22` historical bug families encoded as deterministic `Hypothesis` tests (`1,730` examples) + exhaustive RFC-8259 JSON check (`0` `NaN`/`Infinity` tokens across `results/`) + strict pure-ASCII Python code hygiene (`PASS`) |
| **C++17 + OpenMP Acceleration** | [`eval/bench_100x_speedup.py`](eval/bench_100x_speedup.py) · [`benchmark_100x_speedup.json`](results/benchmark_100x_speedup.json) | `bpp_tri_to_unpaired` **`260.0×`**, batched `MC = 64` competition **`137.4×`**, fused `sync_mc_project_and_bio` **`27.9×`** (`max_abs_diff ≤ 5.19e-7` end-to-end parity) |

### Honest Scope & Empirical Boundaries
- **`DUX4` single-PAS thermodynamic saturation**: On FSHD `DUX4` (`n = 6`), `ImmunoASO v4.2 M4` ranks the lead `PMO_PAS_FM10` `#1 / 6` (`+4.88`) and weak `PMO_DSE` low (`+1.64`), but thermodynamic saturation (`θ ≈ 1.0`) over-scores weak cleavage-site-adjacent oligos (`PMO_CS1/CS2`, `DUX4 AUROC = 0.75`), causing `True-Targeted-17` raw logit AUROC (`0.7308`, `+0.077` over `M1` Cis-only) to trail external cis-only `APARENT2` / `PolyaStrength` (`0.846–0.865`), with `n_neg = 4` leaving pairwise differences statistically underpowered.
- **Long-range distal splicing on CD4+ T 3'aQTLs**: On Primary CD4+ T cells (`n = 227`), 524-kb `Borzoi` (`69.6%`) exceeds 1-kb local models (`60.4%`, `BH-FDR = 0.110`), primarily on distal `potential_ALE` events outside a 1,024-nt window.
- **Wet-lab validation required**: All *in silico* autoimmune / SLE DN2 ASO leads require empirical `T_m`, 3'RACE/RT-qPCR, RNA-seq off-target profiling, protein quantification, and primary-human PBMC TLR7/8 screens before translational claims.

Full audit documentation: [`docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md`](docs/FORMAL_INVARIANTS_AND_COUNTEREXAMPLES.md) · [`docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md`](docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md) · [`docs/CODEX_AUDIT_REPORT_20261205.md`](docs/CODEX_AUDIT_REPORT_20261205.md) · [`MODEL_REGISTRY.md`](MODEL_REGISTRY.md).

---

## Installation, Checkpoints & Reproducibility

### 1. Environment Setup

Requires **Python ≥ 3.10**, **PyTorch ≥ 2.1**, and a C++17 compiler (`g++` / `clang++`). Optional packages: `ViennaRNA` (`RNA` bindings), `py2bit`, `transformers` (for offline `ESM-2 650M`), `h5py`, `hypothesis`, and `z3-solver` + `sympy`.

```bash
git clone https://github.com/miaoxiannv/ImmunoASO.git
cd ImmunoASO

pip install -r requirements.txt
pip install -e .
python build_cpp.py

# Run v4.2 invariant, RFC-8259 JSON, ASCII hygiene, C++ parity, and 22-bug Hypothesis test suites
python -m unittest -v tests/test_phase1_v4_models.py tests/test_core.py tests/test_route_a_invariants.py tests/test_route_c_sidecar.py tests/test_route_c_gtex_head.py tests/test_bug_regression_properties.py
python tests/test_cpp_phase4_accel.py
python eval/verify_formal_invariants.py
```

### 2. Production Checkpoints & Single-GPU Reproducibility

Large binary checkpoints (`*.pt`), `data_raw/hg38.2bit`, and pretrained `ESM-2 650M` weights are excluded from Git and staged locally under `checkpoints/` and `data/`.

| Module / Component | Local Checkpoint Path | Training / Evaluation Entry Point |
| :--- | :--- | :--- |
| **Module 1 (`CisEncoderV2`)** | `checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt` | [`train/causal_v2/train_phase1_v2_and_sota.py`](train/causal_v2/train_phase1_v2_and_sota.py) |
| **Module 2 (`RBPFoundationEncoder263`)** | `checkpoints/v4/rbp263_v4_spatial_best_ema.pt` | [`train/v4/train_rbp263_spatial_hpc.py`](train/v4/train_rbp263_spatial_hpc.py) |
| **Module 3 (`CausalAPA v4.2` 146-RBP / 14 Core CPA)** | `checkpoints/v4/causal_apa_v4_2_ensemble.pt` | [`train/v4/train_causal_apa_v4_2_hpc.py`](train/v4/train_causal_apa_v4_2_hpc.py) |
| **Module 4 (`TLR78SafetyScorer`, PMC13043311)** | `checkpoints/v2_production/tlr78_real_model.pkl` | [`immunoaso/models/safety_chem.py`](immunoaso/models/safety_chem.py) |
| **Phase 2 Primary B-Cell / LCL `n=220` / SLE DN2** | Uses Modules 1–4 (100% zero-shot) | [`train/v4/phase2_primary_bcell_sle_eval_4090.py`](train/v4/phase2_primary_bcell_sle_eval_4090.py) |
| **Pillar-4 Blind Wet-Lab 29-ASO Benchmark (`v4.2`)** | Uses Modules 1–4 (100% zero-leakage, `MC = 64`) | [`eval/eval_phase4_v4_2_pillar4_wetlab_blind.py`](eval/eval_phase4_v4_2_pillar4_wetlab_blind.py) |
| **Unified Route A+C (`ImmunoASOUnified` + `GTExLowRankHead`)** | `checkpoints/causal_v2/immunoaso_unified_best_ema.pt` | [`train/causal_v2/train_immunoaso_unified.py`](train/causal_v2/train_immunoaso_unified.py) + [`train/causal_v2/train_gtex_lowrank_head.py`](train/causal_v2/train_gtex_lowrank_head.py) |

```bash
# Reproduce Module 3 CausalAPA v4.2 (+ EXP C Frozen-vs-Unfrozen Ablation), Phase 2, and Pillar-4 Blind ASO on a single RTX 4090
python -u train/v4/train_causal_apa_v4_2_hpc.py --epochs 60
python -u train/v4/phase2_primary_bcell_sle_eval_4090.py \
  --causal-ckpt checkpoints/v4/causal_apa_v4_2_ensemble.pt \
  --out-dir runs/v4_2_phase2_primary_bcell_sle
python -u eval/eval_phase4_v4_2_pillar4_wetlab_blind.py --mc-samples 64
```

---

## Repository Layout

```text
.
├── immunoaso/
│   ├── models/             # causal_apa_v2.py (M1), rbp_encoder_263.py (M2), causal_apa_v4.py (M3),
│   │                       # safety_chem.py (M4), aso_operator.py, external_sota.py
│   ├── pipeline/           # v4_designer.py (audit-order/design/score-variant), offtarget.py (Kim-2023)
│   ├── csrc/               # C++17 + OpenMP kernels (immunoaso_core.cpp)
│   ├── accel.py            # Zero-copy ctypes bridge with bit-for-bit NumPy fallback
│   ├── config.py           # Unified checkpoint and path resolution (v4.2 + legacy)
│   └── cli.py              # `immunoaso` CLI entry point
├── train/
│   ├── v4/                 # Phase 1A RBP263, ESM-2 extraction, CausalAPA v4.0/v4.2, Phase 2 B-cell/SLE
│   └── causal_v2/          # CisEncoderV2, ImmunoASOUnified, and GTExLowRankHead trainers
├── eval/                   # Pillar-4 v4.2 & Route A blind ASO, 3'aQTL, MPRA, Z3 formal prover, speedups
├── data_prep/              # PolyASite 2.0, GTEx matched-2PAS sidecar, CLIP & multi-cohort KD builders
├── results/
│   ├── v4/                 # Committed v4.0 / v4.2 RFC-8259 JSON reports & primary B-cell/SLE TSVs
│   └── *.json / *.csv      # MPRA, GTEx, 3'aQTL, formal proof, and speedup artifacts
├── docs/                   # Audit trails, formal-invariant specs, and publication figures/
├── tests/                  # Phase 1 v4/v4.2 unit tests, Route A/C invariants, 22-bug Hypothesis suite
└── build_cpp.py            # Cross-platform C++17 + OpenMP build script
```

---

## Key References

- Alharbi, A. S. & Gantier, M. P. Chemistry-resolved TLR7/8 sensing of 2'-modified antisense oligonucleotides (*Nature Immunology*, 2026; PMC13043311).
- Kim, J. et al. A framework for individualized splice-switching oligonucleotide therapy (*Nature* **619**, 828–836, 2023).
- Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2). *Science* **379**, 1123–1130 (2023).
- Roohani, Y., Huang, K. & Leskovec, J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nature Biotechnology* **42**, 927–935 (2024).
- Linder, J. et al. Interpreting the human polyadenylation code with APARENT2. *Genome Biology* **23**, 232 (2022).
- Stroup, E. K. & Ji, Z. Deep learning of human polyadenylation sites at nucleotide resolution (PolyaID / PolyaStrength). *Nature Communications* **14**, 7378 (2023).
- Linder, J. et al. Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics* **57**, 949–961 (2025).
- Herrmann, C. J. et al. PolyASite 2.0: a consolidated atlas of polyadenylation sites from 3' end sequencing. *Nucleic Acids Research* **48**, D174–D179 (2020).
- Ogorodnikov, A. et al. Transcriptome 3'end organization by PCF11 (TREND-DB). *Nature Communications* **9**, 5331 (2018).
- Vickers, T. A. et al. Redirecting polyadenylation site selection with 2'-MOE antisense oligonucleotides. *Nucleic Acids Research* **29**, 1293–1299 (2001).
- Naveed, A. et al. NEAT1 polyA-modulating antisense oligonucleotides (BoostPS1/2). *Cell. Mol. Life Sci.* **78**, 2213–2230 (2021).

---

## Citation

```bibtex
@software{immunoaso2026,
  title   = {ImmunoASO v4.2: Four-Module Zero-Leakage Causal APA Modeling and Chemistry-Resolved Steric-Blocking ASO Design},
  author  = {ImmunoASO Contributors},
  version = {4.2.0},
  year    = {2026},
  url     = {https://github.com/miaoxiannv/ImmunoASO}
}
```

## License

Source code in this repository is released under the [MIT License](LICENSE). Third-party datasets, reference genomes, and external baseline weights (`ESM-2`, `APARENT2`, `PolyaStrength`, `Borzoi`) remain subject to their respective upstream licenses and terms of use.
