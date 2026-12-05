# CausalAPA-v2 全量 P0 审计整改与四支柱最终核验全景报告（Wave 1–5 终版，2026-12-05）

所有数据重建、C++17/OpenMP 编译、Phase 2/3 重训、100% 全量 Borzoi 524-kb 推理与 Ensembl GRCh38 规范末外显子 3′UTR 自身免疫面板重算均在远程 Slurm HPC 计算节点（`Cnode_all` + `Gnode4090`）完成，严格采用 `float32` 前向（禁 TF32）与 `float64` Softmax 聚合，登录节点零重计算，全仓敏感凭证与个人路径扫描为 `0`。

---

## 1. HPC 计算节点作业账本（Wave 1–4 终验链 + 早期初修基线）

| Wave / 批次 | JobID | 分区 | 状态 | 核心任务与产出 |
|---|---|---|---|---|
| 初修基线 | `5742462` / `5742637` | `Cnode_all` | `COMPLETED` | GCC 16.1.0 编译 C++17+OpenMP `libimmunoaso_core.so`（`max_abs_diff = 0`）+ 离线安装 `borzoi_pytorch` / `transformers` / `intervaltree` |
| 初修基线 | `5742638` / `5742639` / `5742647` | `Gnode4090` | `COMPLETED` | 初版 `MC16` 湿实验盲测、Borzoi 局部配对修复与旧 5 靶点初轮审计 |
| **Wave 1** | **`5743063`** | `Cnode_all` | `COMPLETED` | 数据与特征 P0 修复：`zero_leakage_exclusions.json` 覆盖全部 12 个 Pillar 4 基因主/备 ENSG；GTEx 126-RBP Z-score 严格仅在 44 训练组织标准化；刷新全部 `qtl_v2clean` `bio_ref/bio_alt` 特征；C++17 内核增补 `compute_pas_geo_exact` / `bpp_tri_to_unpaired_f64` |
| **Wave 1** | **`5743064`** | `Cnode_all` | `COMPLETED` | 重建 100% 完备 `borzoi_524kb_qtl_packed_v2clean.npz`（覆盖 373/373 lead 3′aQTL，0 REF 错配，0 越界 bin） |
| **Wave 2** | **`5743279`** | `Gnode4090` | `COMPLETED` | 重训洁净 Phase 2（`383,353` 参数，最佳 Epoch 10，零留出组织窥视早停 + 器官平衡加权 + 解耦 `obs_global_len_w` + 基因去均值跨组织损失）→ `results/causal_v2_phase2_gate2_results.json` |
| **Wave 2** | **`5743334`** | `Gnode4090` | `COMPLETED` | 重训洁净 Phase 3（`385,146` 参数，最佳 Epoch 3，删除通用斜率 `psi_u` 实现真 Pearl `do(RBP_r = 0)` + 抗辛普森锚定 + 协变量去混杂 `aff_head`）→ `results/causal_v2_phase3_gate3_results.json` |
| **Wave 3** | **`5743465`** | `Gnode4090` | `COMPLETED` | 100% 全量 373/373 `v2_clean` 3′aQTL 官方 `Borzoi 524-kb`（`unclip=False`, `--rc`, 短 UTR 钳位，329 唯一位点耗时 `725.0s`）→ `results/borzoi_524kb_qtl_scores.json` |
| **Wave 3** | **`5743466`** | `Gnode4090` | `COMPLETED` | 全量公平 Pillar 4A 盲测（37 °C PF `ΔG_open`、移除 120-nt 硬帽、纯神经 `MC16` 主表 + 100% 对称 `+ds_refold` 附表、缺口 `DUX4_PMO_CS1`、规范 `NEO1/MATR3`）+ 统一 4-SOTA 3′aQTL 与 Phase 1 审稿洁净表 → `causal_v2_phase4_pillar4_wetlab_blind.json` / `causal_v2_phase4_unified_4sota_3aqtl.json` / `causal_v2_phase1_v2_reviewer_clean_4sota.json` |
| **Wave 4** | **`5743608`** | `Gnode4090` | `COMPLETED` | Ensembl GRCh38 41 基因规范末外显子 3′UTR 审计（0 API 错误）+ 5 基因 18 行自身免疫 B 细胞微步湿实验面板重算（`IFNAR1`, `MAPK1`, `UBE2L3`, `PRDM1`, `MAP3K7`）→ `results/autoimmune_aso_causal_v2_phase4_pharma_summary.json` / `results/wetlab_microwalk_panel_causal_v2_phase4.csv` |

---

## 2. 整改前后核心变化摘要（详见 [`docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md`](ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md)）

| 领域 | 修复前遗留问题 | Wave 1–4 修复后实测结果 |
|---|---|---|
| **Pillar 2 跨组织与泄露** | GTEx Z-score 含 6 留出组织统计量；Phase 2 早停窥视留出组织；未报告组织均值常数基线与配对内相关性 | 严格 44 训练组织标准化 + 零留出组织早停；`chr20–22` 静态 **`WUI r = 0.7312 (P2) / 0.7334 (P3)`**、`PAU r = 0.8134`；`Naive T/B = 81.4% (P2)`；透明披露 6 留出 GTEx `demeaned_rho = 0.449 / 0.448` 对比经验组织均值基线 `0.4864` 与配对内 `mean_pair_rho = +0.0500` |
| **Pillar 3 因果敲降** | 通用正斜率 `psi_u` 导致未见 RBP 全部塌缩到单一方向；`CPSF6` 因果权重受辛普森悖论干扰 | 彻底删除 `psi_u`（`has_kd_univ_pos_slope = False`），`gamma_rbp[CPSF6] = +0.1064`；**Core CPA 14 升至 `70.7%`**（`p = 1.5e-12`, `ρ = +0.472`, `CPSF6 94.4%`, `NUDT21 89.6%`）；**0/12 未见高亮 RBP 退化**（解锁 `MATR3 ρ = +0.421`, `KHSRP +0.496`, `U2AF1 +0.363`, `MBNL1 69.2%`），同时如实报告聚合未见方向（`TREND 45.9%` / `LABRAT 51.5%`）与去混杂 1:1 AUROC（`0.5052–0.6173`） |
| **Pillar 4A 湿实验 ASO** | 非对称注入 `ds_refold`、120-nt 盲区硬帽、`scale=2.0` 非生理温度、`MFE` 开链能、缺口 `DUX4_PMO_CS1` 跨缺口约束、`MATR3`/`NEO1` 坐标偏差 | 37 °C 生理 `RT = 0.61632 kcal/mol` + 真 20-nt 分区函数 `fc.pf()` 开链能 + 纯神经 `MC16` 逐出 + 零非对称 `ds_refold`；纯神经主表 `M0(0.8392)→M3(0.9021)`（`T19 0.8205 / TrueT17 0.7308`, `GrpA PAU 1.0000`, `NEAT1 +0.90 / M3b +1.00`, `Mouse-5 4/4`）；对称 `+ds_refold` 附表 `AP2 [77:127] 0.9790 / 0.9423`、`P3 M3 0.9161 / 0.7692`（`DUX4 1.000 / +0.500`） |
| **Pillar 4B 3′aQTL** | Borzoi 仅覆盖 ~81%（304/373）；`float32` 极值下溢；`training_overlap` 将 `chr1–17` 缺包基因误判为未见 | **100% 全 373/373 配对** + `float64` Softmax + 严格染色体与 ENSG 双分层 + `strict_tandem` vs `potential_ALE` 分层 + McNemar BH-FDR；`Borzoi` CD4+ T **`69.6% (#1)`**（`potential_ALE 72.4%`）；`Phase 3 Full` LCL `strict_tandem` **`77.4%` 并列 #1**、CD4+ T `chr18–22 59.3% / chr20–22 70.0%` 零泛化落差；`Phase 1 f_cis` Naive B **`72.4%` 并列 #1** |
| **Pillar 4C 自免候选面板** | 旧靶点 `IFNAR2` 命中内含子 8 显性负性 `IFNAR2b` ALE、`CD40` 3′UTR 仅 141 bp、`IKZF1` 命中次远端位点导致负 `ΔWUI` | Ensembl GRCh38 规范末外显子严格筛查 41 基因，显式淘汰 `IFNAR2` / `CD40` / `IKZF1` / `TNFAIP3` / `BACH2` / `MAVS`，定稿 **`IFNAR1`, `MAPK1`, `UBE2L3`, `PRDM1`, `MAP3K7`** 5 基因 15 条微步 ASO（`15/15 ΔWUI > 0`、`15/15 ΔPAU drop > 0`、`15/15` Roche 甜点区、`0` 常见 SNP、`0` `d=0` pre-mRNA 脱靶） |

---

## 3. CausalAPA-v2 四大支柱最终核验全景表

### Pillar 1：顺式 MPRA 基准（`CisEncoderV2 f_cis`，`1.029M` 参数，21,734 实测变异）
- 整体 Pearson $r = \mathbf{0.8633}$（Spearman $\rho = 0.5729$） vs `APARENT2 [80:110]` $r = 0.8834$（$\rho = 0.6339$） vs `PolyaStrength` $r = 0.8135$（$\rho = 0.5155$）。
- 单碱基 SNV（$n = 17,591$）：$r = \mathbf{0.7154}$ vs `APARENT2` `0.7401` vs `PolyaStrength` `0.6431`（领先 `+0.072`）。
- CFIm `TGTA` 变异（$n = 4,141$）：$r = \mathbf{0.9566}$ vs `APARENT2` `0.9606` vs `PolyaStrength` `0.8826`。

### Pillar 2：内源多组织与原代免疫动态 APA（盲测 `chr20–22`，721 位点 / 27,740 观测，零留出组织窥视）
- **静态 PolyASite 2.0**：
  - `Phase 1 纯 f_cis`：`WUI r = 0.4913`（$\rho = 0.4693$）, `PAU r = 0.6441`, `KL = 0.6984`
  - `Phase 2 Full`（Epoch 10）：`WUI r = 0.7312`（$\rho = 0.7304$）, `PAU r = 0.8134`, `KL = 0.4303`
  - **`Phase 3 Full`**（Epoch 3）：**`WUI r = 0.7334`**（$\rho = 0.7172$）, `PAU r = 0.8134`, `KL = 0.4376`
- **原代免疫动态对比（`chr20–22`）**：
  - `CD4_N_STIM vs CD4_NAIVE`（$|\Delta\text{WUI}| \ge 0.05$, $n=145$）：Phase 2 **`73.1%`**（`106/145`, $p=1.2\times 10^{-8}$） / Phase 3 **`70.3%`**（`102/145`, $p=5.3\times 10^{-7}$）；$\ge 0.10$（$n=73$）两者均为 `71.2%`。
  - `Naive_CD4T vs Naive_B`（$|\Delta\text{WUI}| \ge 0.10$, $n=59$）：Phase 2 **`81.4%`**（`48/59`, $p=6.2\times 10^{-7}$, $\rho=+0.377$） / Phase 3 `78.0%`（`46/59`, $p=9.6\times 10^{-6}$, $\rho=+0.434$）。
- **6 个留出 GTEx 组织零样本泛化（严格透明披露）**：
  - 基因去均值跨组织折变相关性：`demeaned_rho = 0.4490`（`r = 0.4433`，P2） / `0.4477`（`r = 0.4377`，P3），对照经验组织均值常数基线（`ρ = 0.4864`, `r = 0.5431`）；
  - 组织对内基因特异性 `mean_pair_rho`：`+0.0389`（P2） / `+0.0500`（P3）；典型配对（P3，$|\Delta\text{WUI}| \ge 0.10$）：`Brain_BA9 vs Liver = 62.2%`（`46/74`；`>=0.05` 为 `62.3%`）、`Brain_BA9 vs Spleen = 80.3%`、`Colon vs Spleen = 32.7%`（`16/49`）。

### Pillar 3：真 Pearl `do(RBP_r = 0)` 因果敲降（`chr20–22`，删除 `psi_u`，`gamma_rbp[CPSF6] = +0.1064`）
- **TREND-DB 已见 eCLIP RBPs（$n=129$ 受累）**：**`72.9%`**（`94/129`, $p=1.0\times 10^{-7}$, $\rho=+0.414$, 强效应 `76.1%`, 未匹配 `|ΔWUI|` AUROC `0.6940`）vs Phase 2 零敲降基线 `55.8%`（$\rho=+0.084$）。
- **Core CPA 14 亚基（$n=280$ 受累）**：**`70.7%`**（`198/280`, $p=1.5\times 10^{-12}$, $\rho=+0.472$, 强效应 `73.2%`），其中 `CPSF6 = 94.4%`（`51/54`）、`NUDT21 = 89.6%`（`60/67`）。
- **20 个零样本未见 RBP（`max_res = 0.0`, `max_delta_kd_cell = 0.0`）**：
  - **0/12 高亮未见 RBP 退化**，恢复多因子特异性正信号：`MATR3` `73.0%`（`27/37`, $\rho=+0.421, p=0.0094$）、`KHSRP` $\rho=+0.496$、`U2AF1` $\rho=+0.363$、`MBNL1` `69.2%`（`9/13`）；
  - 诚实边界：聚合零样本方向仍较温和（`TREND-DB 45.9%`, `17/37`；`LABRAT 51.5%`, `219/425`, $\rho=+0.068$）；1:1 协变量匹配受累判别 AUROC（`aff_head`）：`TREND 2D = 0.6173`（`n=27`）、`LABRAT 2D = 0.5342`（`n=240`）、`Core CPA 14 = 0.5425`（`n=165`）、`LABRAT 1D = 0.5160`（`n=809`）、`TREND 1D = 0.5052`（`n=83`）。

### Pillar 4A：100% 盲测湿实验 APA-ASO（纯神经 `MC16` 主表，零 `ds_refold` 注入；12 个基因排除 Phase 1–3 APA 监督）

| 模型（纯神经 `MC16` 主表，零 `ds_refold`） | Human-24 | Targeted-19 | True-Targeted-17 | GrpA Str / PAU | `NEAT1` 5-Walk $\rho$ | `DUX4` 6-AUC / 5-$\rho$ | Mouse-5 (`WUI 4/4`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Phase 3 M0 (raw_seq_mask)` | 0.8392 | 0.7051 | 0.7115 | 0.8889 / 0.7963 | +0.700 | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| `Phase 3 M1 (+37C duplex)` | 0.8951 | 0.8077 | 0.7115 | 1.0000 / 0.9815 | +0.700 | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| `Phase 3 M2 (+20nt PF dG_open)` | 0.8951 | 0.8077 | 0.7115 | 1.0000 / 0.9815 | +0.700 | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| **`Phase 3 M3 (+pure_neural_rbp)`** | **0.9021** | **0.8205** | **0.7308** | **1.0000 / 1.0000** | **+0.900** | 0.750 / +0.200 | **1.00 / 1.00 / 1.00 (`4/4`)** |
| `Phase 3 M3b (+masked_h1kb)` | 0.8951 | 0.8077 | 0.7115 | 1.0000 / 0.9630 | **+1.000** | 0.750 / +0.200 | 1.00 / 1.00 / 1.00 (`4/4`) |
| `APARENT2 [80:110] (+thermo)` | 0.9441 | 0.8974 | 0.8462 | 1.0000 / 0.9444 | +0.700 | 0.750 / -0.100 | 1.00 / 1.00 / 1.00 (`4/4`) |
| `APARENT2 [77:127] (+thermo)` | **0.9580** | **0.9231** | **0.8846** | 1.0000 / 0.9444 | +0.700 | **0.875 / +0.300** | 1.00 / 1.00 / 1.00 (`4/4`) |
| `PolyaStrength (+thermo)` | 0.9510 | 0.9103 | 0.8654 | 1.0000 / 1.0000 | +0.700 | 0.500 / -0.500 | 1.00 / 0.88 / 0.75 (`3/4`) |

- **100% 对称 `+ds_refold` 附表**：所有模型同步叠加相同逐 PAS `ds_refold` 后，`APARENT2 [77:127]` 为 `0.9790 / T19 0.9615 / TrueT17 0.9423`（`NEAT1 +0.900`），`Phase 3 M3` 为 `0.9161 / T19 0.8462 / TrueT17 0.7692`（`NEAT1 +1.000`, `DUX4 1.000 / +0.500`）。
- **上游 eCLIP 底座透明披露**：冻结的上游 `rbp126_v3_1024nt_backbone.pt` 预训练于 ENCODE `chr1–17` eCLIP 峰（12 个 Pillar 4 基因中 11 个位于 `chr1–17`，`AKT2` 位于 `chr19`），而全部下游 Phase 1–3 APA 监督严格排除全部 12 个 Pillar 4 基因（`0` 基因 / `0` 行）。

### Pillar 4B：100% 全配对 373/373 统一 4-SOTA 零样本 3′aQTL 基准（`v2_clean`，官方 `Borzoi unclip=False, --rc`）

| 模型 | GEUVADIS LCL (`n = 88/88`) | Primary CD4+ T (`n = 227/227`) | Primary Naive B (`n = 58/58`) |
|---|---:|---:|---:|
| `CausalAPA-v2 Phase 3 Full` | `73.9%` (`65/88`, $\rho=+0.500$; **`strict_tandem 77.4%`**) | `59.5%` (`135/227`, $\rho=+0.307$; 盲测 `chr20–22 70.0%`) | `63.8%` (`37/58`, $\rho=+0.498$; 盲测 `chr20–22 83.3%`) |
| `CausalAPA-v2 Phase 3 Term1+2` | `75.0%` (`66/88`, $\rho=+0.530$) | `60.8%` (`138/227`, $\rho=+0.279$) | `65.5%` (`38/58`, $\rho=+0.516$) |
| `CausalAPA-v2 Phase 3 ref_h1kb` | `69.3%` (`61/88`, $\rho=+0.521$) | `63.9%` (`145/227`, $\rho=+0.330$; `ALE 67.8%`) | `67.2%` (`39/58`, $\rho=+0.528$) |
| `CausalAPA-v2 Phase 2 Full` | `75.0%` (`66/88`, $\rho=+0.494$) | `58.1%` (`132/227`, $\rho=+0.273$) | `62.1%` (`36/58`, $\rho=+0.396$) |
| `CausalAPA-v2 Phase 1 f_cis` | `69.3%` (`61/88`, $\rho=+0.495$) | `58.6%` (`133/227`, $\rho=+0.320$) | **`72.4%`** (`42/58`, $\rho=+0.531$) |
| `APARENT2 [80:110]` | `72.7%` (`64/88`, $\rho=+0.571$) | `59.9%` (`136/227`, $\rho=+0.266$) | `69.0%` (`40/58`, $\rho=+0.450$) |
| `APARENT2 [77:127]` | `72.7%` (`64/88`, $\rho=+0.560$) | `60.4%` (`137/227`, $\rho=+0.282$) | `67.2%` (`39/58`, $\rho=+0.386$) |
| `PolyaStrength (T=2.0)` | **`76.1%`** (`67/88`, $\rho=+0.551$) | `57.3%` (`130/227`, $\rho=+0.212$) | `65.5%` (`38/58`, $\rho=+0.314$) |
| **`Borzoi 524-kb Immune (uF, --rc)`** | `72.7%` (`64/88`, $\rho=+0.480$; **`strict_tandem 77.4%`**) | **`69.6%`** (`158/227`, $\rho=+0.398$; **`ALE 72.4%`**) | **`72.4%`** (`42/58`, $\rho=+0.487$) |
| `Borzoi 524-kb unclip=True` (消融) | `68.2%` (`60/88`) | `63.9%` (`145/227`) | `60.3%` (`35/58`) |

- **显著性与分层**：CD4+ T 上 `Borzoi` vs `Phase 3 Full` 双侧精确 McNemar 未校正 $p = 0.0165$（`BH-FDR = 0.0959`）；`Phase 3 Full` 在 `chr1–17`（`59.5%`）与未见 `chr18–22`（`59.3%`）/ 盲测 `chr20–22`（`70.0%`）上实现 **0% 训练-未见泛化落差**。

### Pillar 4C：Ensembl GRCh38 规范末外显子串联 3′UTR 自身免疫候选面板（`B_NAIVE`，`15/15` 全项通过）
- **`IFNAR1`**（`chr21`, `ENST00000270139`, `+3,794 bp`, ZL）：Top-1 `AACGTTTGTCTCAACTCTTT`（`off=-12`），`ΔPAU=-0.0985`, `ΔWUI=+0.0379`, `dG_open=8.46`, `Roche=-27.39 kcal/mol`, `ΔΔG=+3.5`, `d0/d1/bulge=0/0/19`, `Cyno=1`
- **`MAPK1`**（`chr22`, `ENST00000215832`, `+2,269 bp`, ZL）：Top-1 `TGAAGATAGAAGATGTACAT`（`off=-18`），`ΔPAU=-0.2259`, `ΔWUI=+0.0454`, `dG_open=4.19`, `Roche=-29.66 kcal/mol`, `ΔΔG=+3.0`, `d0/d1/bulge=0/3/45`, `Cyno=0`
- **`UBE2L3`**（`chr22`, `ENST00000342192`, `+1,075 bp`, ZL）：Top-1 `TTACAAGTTTATCTGACGAT`（`off=-26`），`ΔPAU=-0.0230`, `ΔWUI=+0.0671`, `dG_open=7.93`, `Roche=-25.62 kcal/mol`, `ΔΔG=+1.8`, `d0/d1/bulge=0/1/18`, `Cyno=1`
- **`PRDM1`**（`chr6`, `ENST00000369096`, `+2,031 bp`）：Top-1 `ATTTATACTCAAATTACAAG`（`off=+14`），`ΔPAU=-0.1692`, `ΔWUI=+0.1686`, `dG_open=3.46`, `Roche=-25.39 kcal/mol`, **`TLR7/8=90.63 (Clean)`**, `ΔΔG=+1.6`, `d0/d1/bulge=0/4/53`, `Cyno=0`
- **`MAP3K7`**（`chr6`, `ENST00000369329`, `+2,145 bp`）：Top-1 `ATGTTCTTTTGCCTTTTAAT`（`off=-20`），`ΔPAU=-0.4123`, `ΔWUI=+0.1554`, `dG_open=5.40`, `Roche=-25.55 kcal/mol`, `ΔΔG=+0.2`, `d0/d1/bulge=0/10/100`, `Cyno=0`
- **明确淘汰记录**：`IFNAR2`（原靶点位于内含子 8，对应显性负性 `IFNAR2b` ALE，阻断反促炎）、`CD40`（规范 3′UTR 仅 818 bp，pPAS/dPAS 间距仅 141 bp）、`IKZF1`（原位点处于次远端 `wui_w=0.813` 致负 `ΔWUI`）、`TNFAIP3`/`BACH2`（抗炎负调控因子，靶向延长禁忌）、`MAVS`（近端窗内存在常见 SNP）。所有候选均为 *in silico* 优先级排序，湿实验 3′RACE/RT-qPCR、蛋白表达、RNA-seq 脱靶与原代细胞 TLR7/8 实测必不可少。
