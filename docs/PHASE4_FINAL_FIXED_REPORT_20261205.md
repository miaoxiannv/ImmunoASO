# ImmunoASO 统一端到端融合模型与四支柱最终核验全景报告（2026-12-05 终版）

所有数据重建、C++17/OpenMP 编译、统一端到端模型联合训练（`ImmunoASOUnified`, `1,333,651` 参数, `use_h1kb=False`, `geo_uses_rbp=True`, `∂term2_geo/∂f_cis = 0`）、100% 全量 Borzoi 524-kb 推理、四支柱全量评测与 Ensembl GRCh38 规范末外显子 3′UTR 自身免疫面板重算均在远程 Slurm HPC 计算节点（`Cnode_all` + `Gnode4090`）完成，严格采用 IEEE `float32` 前向（`NVIDIA_TF32_OVERRIDE=0`）与 `float64` Softmax 聚合，登录节点零重计算，全仓敏感凭证与个人路径扫描为 `0`。

---

## 1. HPC 计算节点作业账本（Wave 1–4 整改链 + 统一融合终验链）

| 批次 | JobID | 分区 | 状态 | 核心任务与产出 |
|---|---|---|---|---|
| **Wave 1** | `5743063` / `5743064` | `Cnode_all` | `COMPLETED` | 数据与特征 P0 修复（12 个 Pillar 4 基因零泄露排除；44 训练集 GTEx Z-score；C++17 精确几何/BPP 内核）+ 100% 完备 `borzoi_524kb_qtl_packed_v2clean.npz`（373/373 lead 3′aQTL） |
| **Wave 2** | `5743279` / `5743334` | `Gnode4090` | `COMPLETED` | 历史分阶段对照基线重训（旧版独立 Phase 2/3）→ `causal_v2_phase2_gate2_results.json` / `causal_v2_phase3_gate3_results.json` |
| **Wave 3** | `5743465` | `Gnode4090` | `COMPLETED` | 100% 全量 373/373 `v2_clean` 3′aQTL 官方 `Borzoi 524-kb`（`unclip=False`, `--rc`, 短 UTR 钳位，329 唯一位点耗时 `725.0s`）→ `results/borzoi_524kb_qtl_scores.json` |
| **Fusion Stage 1** | Unified Joint Train | `Gnode4090` | `COMPLETED` | 端到端联合训练单一统一模型 `ImmunoASOUnified`（`1.334M` 参数，EMA Epoch 13，`use_h1kb=False`, `geo_uses_rbp=True`, `∂term2_geo/∂f_cis = 0`，移除全部黑盒 `h_1kb` 与通用斜率）→ `checkpoints/causal_v2/immunoaso_unified_best_ema.pt` & `results/immunoaso_unified_gate_results.json` |
| **Fusion Stage 2** | **`5746069`** | `Gnode4090` | `COMPLETED (0:0)` | 单一统一权重 `immunoaso_unified_best_ema.pt` 全量刷新 MPRA 4-SOTA、Pillar 4A 纯神经 `MC16` + 100% 对称 `+ds_refold` 湿实验盲测、100% 全配对 373/373 4-SOTA 3′aQTL、与 14 基因规范末外显子 3′UTR 自身免疫 B 细胞 GPU 打分 → `causal_v2_phase1_v2_reviewer_clean_4sota.json` / `causal_v2_phase4_pillar4_wetlab_blind.json` / `causal_v2_phase4_unified_4sota_3aqtl.json` / `autoimmune_aso_causal_v2_phase4_pharma_summary.json` / `wetlab_microwalk_panel_causal_v2_phase4.csv` |

---

## 2. 单一统一模型 `ImmunoASO` 核心结构验证断言

- `use_h1kb = False`（彻底清除 1,280 维不透明 `h_1kb` 噪声分支）
- `fcis_perturbation_and_h1kb_term2_geo_max_diff = 0.0`（精确满足 `∂term2_geo / ∂f_cis = 0`，单点顺式扰动严格保持单调性）
- `has_kd_univ_pos_slope = False`（彻底删除通用缩短斜率）
- `heldout_20_max_residual = 0.0`、`heldout_20_max_delta_kd_cell = 0.0`（20 个零样本未见 RBP 零泄露）
- `kd_grad_to_obs_global_len_w_max = 0.0`、`kd_grad_to_gamma_rbp_max = 0.0`（抗辛普森悖论梯度隔离，`gamma_rbp[CPSF6] = +0.062192 > 0`）
- `build_pair_features_max_bp_err = 0.0`（`int64` 坐标减法在 249 Mb 处误差为 `0.0 bp`）

---

## 3. `ImmunoASO`（单权重 `1.334M`）四大支柱最终核验全景表

### Pillar 1：顺式 MPRA 基准（21,734 实测人类变异，严格 `float32`）
- **整体（$n = 21,734$）**：**`r = 0.8842`**（$\rho = 0.6172$，**总榜 #1**），较预训练基线提升 `+0.0209`，超越官方 `APARENT2 [80:110]`（`r = 0.8834`, $\rho = 0.6339$）与 `PolyaStrength`（`r = 0.8135`, $\rho = 0.5155$）。
- **单碱基 SNV（$n = 17,591$）**：`r = 0.7350`（$\rho = 0.4583$，提升 `+0.0196`）vs `APARENT2 [80:110]` `0.7401` vs `PolyaStrength` `0.6431`。
- **CFIm `TGTA` 变异（$n = 4,141$）**：**`r = 0.9632`**（$\rho = 0.8766$，**总榜 #1**）vs `APARENT2 [80:110]` `0.9606` vs `PolyaStrength` `0.8826`。

### Pillar 2：内源多组织与原代免疫动态 APA（盲测 `chr20–22`，721 位点 / 27,740 观测，零留出组织窥视）
- **静态 PolyASite 2.0**：
  - 内部消融 `Term1 (Cis-Only)`：`WUI r = 0.5245` ($\rho = 0.4935$), `PAU r = 0.6727`, `KL = 0.6519`
  - 内部消融 `Term1+2 (Geo)`：`WUI r = 0.7366` ($\rho = 0.7232$), `PAU r = 0.8154`, `KL = 0.4197`
  - **统一 `ImmunoASO` 完整模型**：**`WUI r = 0.7436`** ($\rho = 0.7300$), **`PAU r = 0.8182`**, **`KL = 0.4147`**
- **原代免疫动态对比（`chr20–22`）**：
  - `CD4_N_STIM vs CD4_NAIVE`：$|\Delta\text{WUI}| \ge 0.05$ (`n = 145`) `68.3%` ($p = 6.4\times 10^{-6}$)；$\ge 0.10$ (`n = 73`) `69.9%` ($p = 4.6\times 10^{-4}$, $\rho = +0.285$)。
  - `Naive_CD4T vs Naive_B`：$|\Delta\text{WUI}| \ge 0.10$ (`n = 59`) **`81.4%`**（`48/59`, $p = 6.2\times 10^{-7}$, $\rho = +0.412$）。
- **6 个留出 GTEx 组织零样本泛化（严格透明披露）**：
  - 基因去均值跨组织相关性：`demeaned_rho = 0.4432`（`r = 0.4451`）vs 经验组织均值常数基线（`ρ = 0.4864`）；
  - 关键抗辛普森跨器官配对（$|\Delta\text{WUI}| \ge 0.10$）：**`Brain_BA9 vs Liver = 77.0%`**（`57/74`, $p = 1.7\times 10^{-6}$, `r = 0.315`, $\rho = +0.237$）、**`Brain_BA9 vs Spleen = 81.7%`**（`58/71`, $p = 3.1\times 10^{-8}$）；同时诚实披露配对内均值 `mean_pair_rho = +0.0341` 与弱对比 `Colon vs Spleen = 16.3%`（`8/49`）。

### Pillar 3：真 Pearl `do(RBP_r = 0)` 因果敲降（`chr20–22`，`gamma_rbp[CPSF6] = +0.0622`）
- **TREND-DB 已见 eCLIP RBPs（$n = 129$ 受累）**：**`72.1%`**（`93/129`, $p = 2.7\times 10^{-7}$, $\rho = +0.4153$, 强效应 `76.1%`）vs 无残差纯共享基线 `55.8%` ($\rho = +0.1515$)。
- **Core CPA 14 亚基（$n = 280$ 受累）**：**`71.1%`**（`199/280`, $p = 6.3\times 10^{-13}$, $\rho = +0.4808$, 强效应 `74.5%`），其中 `CPSF6 = 94.4%`（`51/54`）、`NUDT21 = 89.6%`（`60/67`）。
- **20 个零样本未见 RBP（`max_res = 0.0`, `max_delta_kd_cell = 0.0`）**：
  - **LABRAT 聚合零样本方向显著优于随机**：**`54.1%`**（`230/425`, **`p = 0.0495`**, $\rho = +0.088$；强效应 **`56.8%`**, `109/192`, **`p = 0.0355`**）；TREND-DB 零样本方向 `54.1%`（`20/37`）；
  - **`0/12` 高亮未见 RBP 退化**：`MATR3 = 73.0%`（`27/37`, $p = 0.0038$, $\rho = +0.441$；强效应 `83.3%`）、`XRN2` 强效应 `67.6%`（$p = 0.0235$）、`HNRNPC = 63.6%`、`MBNL1 = 61.5%`、`U2AF1 = 58.3%`（$\rho = +0.340$）；
  - 诚实边界：去混杂 1:1 协变量匹配受累判别 AUROC 仍较温和（`TREND 2D = 0.5844`, `LABRAT 2D = 0.5341`, `Core CPA 14 = 0.5155`, `TREND 1D = 0.5085`, `LABRAT 1D = 0.5016`）。

### Pillar 4A：100% 盲测湿实验 APA-ASO（纯神经 `MC16` 主表，零 `ds_refold` 注入）

| 模型（纯神经 `MC16` 主表，零 `ds_refold`） | Human-24 | Targeted-19 | True-Targeted-17 | GrpA Str / PAU | `NEAT1` 5-Walk $\rho$ | `DUX4` 6-AUC / 5-$\rho$ | Mouse-5 (WUI 命中) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ImmunoASO` (`M3`)** | **0.9161** | **0.8462** | **0.7692** | **1.0000 / 1.0000** | +0.700 | **0.875 / +0.300** | 0.75 / 0.75 / 0.75 (`3/4`) |
| `APARENT2 [80:110] (+thermo)` | 0.9441 | 0.8974 | 0.8462 | 1.0000 / 0.9444 | +0.700 | 0.750 / -0.100 | **1.00 / 1.00 / 1.00 (`4/4`)** |
| `APARENT2 [77:127] (+thermo)` | **0.9580** | **0.9231** | **0.8846** | 1.0000 / 0.9444 | +0.700 | **0.875 / +0.300** | **1.00 / 1.00 / 1.00 (`4/4`)** |
| `PolyaStrength (+thermo)` | 0.9510 | 0.9103 | 0.8654 | 1.0000 / 1.0000 | +0.700 | 0.500 / -0.500 | 1.00 / 0.88 / 0.75 (`3/4`) |

- **算子阶梯消融（同单权重）**：`M0 (0.8671 / T19 0.7564 / GrpA PAU 0.8148 / SELE WUI 3/3)` → `M1/M2 (0.9161 / T19 0.8462 / TrueT17 0.7692 / GrpA PAU 1.0000 / SELE WUI 3/3 / M5 1.00/0.75/0.75)` → `M3 (0.9161 / T19 0.8462 / TrueT17 0.7692 / GrpA PAU 1.0000 / SELE WUI 2/3)`；`Cis-Only (+thermo)` 为 `0.8951 / 0.8077 / 0.7115`（`SELE WUI 3/3`, `Mouse-5 4/4`）。
- **100% 对称 `+ds_refold` 附表**：所有模型同步叠加相同逐 PAS `ds_refold` 后，`ImmunoASO M3` 提升至 **`0.9301 / T19 0.8718 / TrueT17 0.8077`**（`GrpA PAU 1.0000`, `NEAT1 +1.000`, `DUX4 0.875 / +0.100`），`APARENT2 [77:127]` 为 `0.9790 / T19 0.9615 / TrueT17 0.9423`（`NEAT1 +0.900`）。

### Pillar 4B：100% 全配对 373/373 统一 4-SOTA 零样本 3′aQTL 基准（`v2_clean`，单一行 `ImmunoASO` 主表）

| 模型 | GEUVADIS LCL (`n = 88/88`) | Primary CD4+ T (`n = 227/227`) | Primary Naive B (`n = 58/58`) |
|---|---:|---:|---:|
| **`ImmunoASO`** | **`78.4%`** (`69/88`, $\rho = +0.562$; **`strict_tandem 79.2%`**) | `60.4%` (`137/227`, $\rho = +0.313$; 盲测 `chr20–22 70.0%`) | **`75.9%`** (`44/58`, $\rho = +0.575$; **`strict_tandem 82.4%`**) |
| `APARENT2 [80:110]` | `72.7%` (`64/88`, $\rho = +0.571`) | `59.9%` (`136/227`, $\rho = +0.266`) | `69.0%` (`40/58`, $\rho = +0.450`) |
| `APARENT2 [77:127]` | `72.7%` (`64/88`, $\rho = +0.560`) | `60.4%` (`137/227`, $\rho = +0.282`) | `67.2%` (`39/58`, $\rho = +0.386`) |
| `PolyaStrength (T=2.0)` | `76.1%` (`67/88`, $\rho = +0.551`) | `57.3%` (`130/227`, $\rho = +0.212`) | `65.5%` (`38/58`, $\rho = +0.314`) |
| **`Borzoi 524-kb Immune (uF, --rc)`** | `72.7%` (`64/88`, $\rho = +0.480$; `strict_tandem 77.4%`) | **`69.6%`** (`158/227`, $\rho = +0.398$; **`ALE 72.4%`**) | `72.4%` (`42/58`, $\rho = +0.487`) |

- **内部消融（同单权重）**：`Cis-Only`（LCL `73.9%`, CD4+ T `62.6%`, Naive B `72.4%`）；`Term1+2`（LCL `77.3%`, CD4+ T `61.2%`, Naive B `75.9%`）。
- **显著性与分层**：单一 `ImmunoASO` 在 LCL（`78.4%`）与 Naive B（`75.9%`）两项主队列均排名第一（盲测 `chr20–22` 达 `80.0%` 与 `83.3%`）；CD4+ T 上 524-kb `Borzoi` vs `ImmunoASO` 双侧精确 McNemar 未校正 $p = 0.0275$（`BH-FDR = 0.110`），主要源于长程 `potential_ALE` 剪接偶联位点（`72.4%` vs `58.6%`）。

### Pillar 4C：Ensembl GRCh38 规范末外显子串联 3′UTR 自身免疫候选面板（`B_NAIVE`，`15/15` 全项通过）
- **`IFNAR1`**（`chr21`, `ENST00000270139`, `+3,794 bp`, ZL）：Top-1 `AACGTTTGTCTCAACTCTTT`（`off = -12`），`ΔPAU = -0.0241`, `ΔWUI = +0.0127`, `dG_open = 8.46`, `Roche = -27.39 kcal/mol`, **`ΔΔG = +3.5`**, `d0/d1/bulge = 0/0/19`, `TLRst = 83.43`, `Cyno = 1`
- **`RUNX1`**（`chr21`, `ENST00000675419`, `+3,943 bp`, ZL）：Top-1 `TATTCACAGCATTGCTAAAT`（`off = -42`），**`ΔPAU = -0.1746`, `ΔWUI = +0.1280`**, `dG_open = 2.90`, `Roche = -31.25 kcal/mol`, **`ΔΔG = +1.9`**, `d0/d1/bulge = 0/3/50`, `TLRst = 82.13`, `Cyno = 1`（`MW1/MW2` 同为 **`Mouse = 0 mm`**）
- **`UBE2L3`**（`chr22`, `ENST00000342192`, `+1,075 bp`, ZL）：Top-1 `TTACAAGTTTATCTGACGAT`（`off = -26`），`ΔPAU = -0.0374`, `ΔWUI = +0.0520`, `dG_open = 7.93`, `Roche = -25.62 kcal/mol`, **`ΔΔG = +1.8`**, `d0/d1/bulge = 0/1/18`, `TLRst = 81.04`, `Cyno = 1`
- **`PRDM1`**（`chr6`, `ENST00000369096`, `+2,031 bp`）：Top-1 `ATACTCAAATTACAAGGAAT`（`off = +10`），**`ΔPAU = -0.1027`, `ΔWUI = +0.1021`**, `dG_open = 4.00`, `Roche = -27.85 kcal/mol`, **`ΔΔG = +3.0`**, `d0/d1/bulge = 0/2/36`, `Cyno = 0`, `Ms = 1`（同步 `MW3` `TLR7/8 = 90.63 Clean`, `ΔΔG = +1.6`）
- **`MAP3K7`**（`chr6`, `ENST00000369329`, `+2,145 bp`）：Top-1 `GAAGAAATGATCATTTAAGC`（`off = +6`），**`ΔPAU = -0.2863`, `ΔWUI = +0.0670`**, `dG_open = 7.26`, `Roche = -25.19 kcal/mol`, **`ΔΔG = +3.8`**（全 trio `>= +2.7 kcal/mol`）, `d0/d1/bulge = 0/5/72`, `TLRst = 82.09`, `Cyno = 0`
- **明确淘汰记录**：`IFNAR2`（内含子 8 显性负性 `IFNAR2b` ALE）、`CD40`（规范 3′UTR 间距仅 141 bp）、`IKZF1`（次远端 `wui_w = 0.813` 致负 `ΔWUI`）、`TNFAIP3`/`BACH2`（抗炎负调控因子）、`MAVS`（常见 SNP）、`MAPK1`（在无 `h_1kb` 单调统一模型下其 `idx = 3, wui_w = 0.247` 位点阻断后主要向更近端上游 PAS 转移，仅 2/41 候选 `ΔWUI > 0`，由零泄露 `chr21` `idx = 0` 的 `RUNX1` 替代）。所有候选均为 *in silico* 优先级排序，湿实验 3′RACE/RT-qPCR、蛋白表达、RNA-seq 脱靶与原代细胞 TLR7/8 实测必不可少。
