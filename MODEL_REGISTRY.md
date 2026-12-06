# ImmunoASO-Design 模型注册表（Model Registry）

本文档记录 `ImmunoASO-Design` 项目中最新 **`CausalAPA-v2` 因果干预模型族**、**`v10.1` / `v2.0` 旗舰模型**与**历史 `v1.0` 消融对照模型**的架构、数据来源、核心验证指标及文件路径，便于端到端部署复现与论文方法学（Methods / Ablation Table）撰写。

---

## 零、最新 ImmunoASO 统一端到端模型与模块消融历史（`checkpoints/causal_v2/`，2026-12-05 统一融合终稿）

| ID | 模型名称 | 文件路径 | 架构 / 算法 | 核心核验指标（Strict `float32` + `float64` Softmax，零泄露） | 对应训练/评测脚本 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **ImmunoASO (唯一旗舰主模型)** | **`ImmunoASOUnified`** | `checkpoints/causal_v2/immunoaso_unified_best_ema.pt` | **`1.334M` 参数单权重统一端到端模型**（内嵌 `1.029M` `CisEncoderV2` + `use_h1kb=False` 单调安全几何注意力 `∂term2_geo/∂f_cis=0` + `geo_uses_rbp=True` + 126-RBP 反式活性 + 真 Pearl `do(RBP_r=0)` 敲降与 10 Core-CPA 算子，EMA Epoch 13，配冻结 `8.9M` 126-RBP 编码器） | **MPRA 21,734 实测变异**: **`r = 0.8842`** (`ρ = 0.6172`, #1), SNV `0.7350`, CFIm `TGTA 0.9632` (#1)<br>**`chr20–22` 静态 PolyASite 2.0**: **`WUI r = 0.7436`** (`ρ = 0.7300`), **`PAU r = 0.8182`**, **`KL = 0.4147`**；**6 留出 GTEx**: `Brain_BA9/Liver = 77.0%`, `Brain_BA9/Spleen = 81.7%`, `demeaned_rho = 0.4432`；**原代免疫**: `Naive T/B = 81.4%`<br>**`chr20–22` `do(RBP=0)`**: TREND 已见 `72.1%` (`ρ=+0.415`), **Core CPA 14 `71.1%`** (`p=6.3e-13`, `ρ=+0.481`, `CPSF6 94.4%`, `NUDT21 89.6%`), **未见 20 RBP 零样本 LABRAT `54.1%` (`p=0.0495`; 强效应 `56.8%`, `p=0.0355`)**, `0/12` 退化 (`MATR3 73.0% / ρ=+0.441`)<br>**全 373/373 配对 3′aQTL**: **LCL `78.4%` (`69/88`, #1, `strict_tandem 79.2%`)**, **Naive B `75.9%` (`44/58`, #1, `strict_tandem 82.4%`, `ρ=+0.575`)**, CD4+ T `60.4%` (`137/227`, 盲测 `chr20–22 70.0%`)<br>**纯神经 `MC16` 湿实验盲测**: `M3` Human-24 **`0.9161`** (`T19 0.8462 / TrueT17 0.7692`), **`GrpA PAU 1.0000`**, **`DUX4 0.875 / +0.300`** (并列 #1), `SELE WUI 3/3` (`M0–M2`)；对称 `+ds_refold` `0.9301 / TrueT17 0.8077` (`NEAT1 +1.000`) | `train/causal_v2/train_immunoaso_unified.py`<br>`eval/eval_phase1_v2_reviewer_clean_4sota.py`<br>`eval/eval_phase4_pillar4_wetlab_blind.py`<br>`eval/eval_phase4_unified_4sota_3aqtl.py`<br>`eval/refresh_autoimmune_aso_phase4_pharma.py` |
| **C-P1 (历史模块归档)** | `CisEncoderV2 (f_cis)` | `checkpoints/causal_v2/causal_apa_v2_fcis_v2_best_ema.pt` | `1.029M` 参数独立顺式预训练基线（用于统一模型热启） | MPRA 21,734 `r = 0.8633` (`ρ = 0.5729`)；Naive B 3′aQTL `72.4%` (`42/58`) | `train/causal_v2/train_phase1_v2_and_sota.py` (archived in git history) |
| **C-P2 (历史模块归档)** | `CausalAPAv2Endogenous` | `checkpoints/causal_v2/causal_apa_v2_phase2_best_ema.pt` | `383K` 参数旧版分阶段内源模型（含 `h_1kb`） | `chr20–22` 静态 `WUI r = 0.7312`, `PAU r = 0.8134`, `KL = 0.4303` | `train/causal_v2/train_phase2_endogenous.py` (archived in git history) |
| **C-P3 (历史模块归档)** | `CausalAPAv2Interventional` | `checkpoints/causal_v2/causal_apa_v2_phase3_best_ema.pt` | `385K` 参数旧版分阶段敲降模型（含 `h_1kb`） | `chr20–22` 静态 `WUI r = 0.7334`；Core CPA 14 `70.7%`；盲测 `M3 0.9021`；LCL `73.9%` | `train/causal_v2/train_phase3_causal_kd.py` (archived in git history) |

*(详细四轨对抗审计与 Wave 1–4 修复前后完整对照见 [`docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md`](docs/ADVERSARIAL_AUDIT_AND_REMEDIATION_20261205.md)、[`docs/PHASE4_FINAL_FIXED_REPORT_20261205.md`](docs/PHASE4_FINAL_FIXED_REPORT_20261205.md)、[`docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md`](docs/EXTERNAL_SOTA_FORENSIC_AUDIT_20261205.md) 与 [`docs/CODEX_AUDIT_REPORT_20261205.md`](docs/CODEX_AUDIT_REPORT_20261205.md)。)*

---

## 一、现役 v2.0 旗舰生产模型（`checkpoints/v2_production/`）

| ID | 模型名称 | 文件路径 | 架构 / 算法 | 训练与评测数据 | 核心指标 | 对应训练脚本 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **M-v4.5 (最强旗舰)** | **ImmunoASO-v4.5 双物种 7 通道 16 kb 大模型** | `checkpoints/v2_production/immunoaso_v45_scaleup_16kb.pt` (`164.4 MB`) | **41.09M 参数** 7 通道（4-ch DNA + 3-ch `GENCODE` Exon/CDS/UTR）U-Net + 8 层 RoPE SwiGLU Transformer + 双目标校准损失（Borzoi 16kb 轨道 + 直接 PAU KL/L1 + Parnet 126-RBP 轨道）+ EMA (`0.995`) + 5-Shift TTA | 双物种联合 `17,843` 个 16 kb 基因座（Human `chr1–17` `8,866` + 去直系同源 Mouse `chr1–16` `8,977`）+ 严格留出 `Human chr20–22` 与 `Mouse chr17–19`（零泄露、零 PAS 坐标输入） | **Human `chr20–22` Full (`TPM>=0.05`, `n=641`)**: **`r = 0.8422`**, **`ρ = 0.7836`**, **Top-1 = `77.5%`**, **126-RBP `AUROC = 0.8619` (`56/118 >= 0.90`)**<br>**Human `chr20–22` Active (`TPM>=0.50`, `n=400`)**: **`r = 0.7691` (`+0.0673` vs v4.0)**, **`ρ = 0.7717`**, **Top-1 = `73.2%`**<br>**Mouse `chr17–19` Held-Out**: Full **`r = 0.8334` / Top-1 = `76.6%`**, Active **`r = 0.7658` / Top-1 = `73.2%`** | `train/v2_production/train_v45_scaleup_16kb.py` (archived in git history) |
| **M-v4** | **ImmunoASO-v4 统一端到端 16 kb 序列→轨道大模型** | `checkpoints/v2_production/immunoaso_v4_16kb.pt` (`164.4 MB`) | **41.08M 参数** 5 级 ConvNeXt-ResNet U-Net + **8 层 RoPE SwiGLU Transformer** (`FlashAttention/SDPA`) + U-Net 跳跃连接上采样至 `8-bp` (`2,048` bins)，端到端联合预测 PolyASite 切割密度（`Borzoi` Multinomial-Poisson 损失）+ 126-RBP eCLIP 空间轨道（`Parnet` 范式），**零 PAS 坐标输入、零手工几何特征、零跨阶段泄露** | PolyASite 2.0 连续 `16,384-nt` 全基因座 + ENCODE 126-RBP eCLIP（同套铁血切分：`chr1–17` 训练 / `chr18–19` 验证 / **`chr20–22` 双任务 100% 不可见** + `15-mer` 旁系同源去重 `0/397` 泄露）+ 全小鼠 `mm10 chr1–19` (`6,296` 基因) 零样本 + Vickers 2001 `SELE` 原位碱基屏蔽盲测 | **Val `chr18–19`**: PAU `r=0.7527 / Top1=74.2%`, 16kb 轨道 `r=0.7277`, 126-RBP `AUROC=0.8922`<br>**Strict Test `chr20–22` (零同源)**: PAU `r=0.7018 / ρ=0.7255 / Top1=69.3%`, 16kb 轨道 `r=0.7005`, 126-RBP `AUROC=0.8652` (`41/113 >=0.90`)<br>**Mouse `chr1–19` ZS**: PAU `r=0.7180 / Top1=71.4%`, 轨道 `r=0.6857`<br>**Vickers 2001 `SELE`**: WT Type III `96.9%`, 20-nt 原位屏蔽 `ΔIII=-96.6% -> ΔII=+61.2%, ΔI=+35.4%` (4/4 方向吻合) | `train/v2_production/train_v4_unified_16kb.py` (archived in git history) |
| **M1** | **126-RBP 基础编码器 (v2.0, 256-nt)** | `checkpoints/v2_production/rbp100_foundation_backbone.pt` | 6.7M 参数 Pre-LN Multi-Scale CNN + 3-Layer Transformer (`BF16`) | ENCODE GRCh38 eCLIP（126 RBPs，555,635 峰，115,971 训练窗，`chr1–17` 训练 / `chr20–22` 测试） | `chr20–22` (124 RBPs): **Mean AUROC = `0.8672`**, Median = `0.8744`, **43/124 RBPs $\ge 0.90$** | `train/v2_production/train_v2_rbp100_foundation.py` (archived in git history) |
| **M1-v3** | **126-RBP 长上下文编码器 (v3.0, 1,024-nt)** | `checkpoints/v2_production/rbp126_v3_1024nt_backbone.pt` (`35.8 MB`) | 8.9M 参数层次化下采样卷积 (`1024 -> 256` tokens) + 4-Layer Pre-LN Transformer + 5 区域空间池化 + 双视野输出头 | ENCODE GRCh38 eCLIP 1,024-nt 双视野数据集（126 RBPs，110,000 训练窗，`chr1–17` 训练 / `chr20–22` 测试） | `chr20–22` (126 RBPs): **Local (±128 nt) Mean AUROC = `0.8886` (+2.14%)**, **55/126 RBPs $\ge 0.90$**；**Wide (±450 nt) Mean AUROC = `0.8555`** (`32/126 >= 0.90`, `TARDBP = 0.9801 / 0.9514`) | `train/v2_production/train_v3_rbp126_1024nt.py` |
| **M2** | **v2.0 基因级竞争 APA 预测器 (256-nt)** | `checkpoints/v2_production/best_v2_rbp126_gene_apa.pt` | 双分支（Seq + `RNAplfold` CNN + 126-RBP 894 维表征门控融合）+ 跨位点竞争 Transformer + Gene-Level Softmax | PolyASite 2.0 人类串联 3'UTR（10,335 位点，79,724 训练 PAS）+ 小鼠 `mm10 chr1–3` 零样本（2,044 位点，14,474 PAS） | **Human `chr20–22`**: `r = 0.8652`, `ρ = 0.6631`, Top-1 = `78.5%`<br>**Mouse Zero-Shot**: **`r = 0.8578`**, `ρ = 0.6975`, **Top-1 = `76.4%`** | `train/v2_production/train_v2_rbp126_gene_apa.py` (archived in git history) |
| **M2-v3** | **v3.0 基因级竞争 APA 预测器 (1,024-nt)** | `checkpoints/v2_production/best_v3_rbp126_1024nt_gene_apa.pt` (`15.3 MB`) | 1,024-nt 层次化序列 CNN (`1024 -> 256` tokens) + `v3.0` 1,532 维五区域双视野 126-RBP 特征 + 跨位点竞争 Transformer | PolyASite 2.0 严格活跃位点集（`TPM >= 0.5`, Human 6,362 位点 / 20,147 PAS; Mouse ZS 1,337 位点 / 4,206 PAS）+ 2026 *Nat Genet* 单细胞 `3'aQTL`（`±480 nt`, `n=216`） | **Human `chr20–22`**: **`ρ = 0.7342` (+0.071)**, `r = 0.7242`, Top-1 = `68.5%`<br>**Mouse ZS**: **`ρ = 0.7162` (+0.019)**, `r = 0.7353`, Top-1 = `69.4%`<br>**2026 `3'aQTL`**: **`|ρ| = 0.6169` (`p=2.89e-3`), 方向一致率 `76.2%` (`16/21, p=0.0266`)** | `train/v2_production/train_v3_rbp126_1024nt_gene_apa.py` (archived in git history) |
| **M3** | **湿实验化学效价打分器 (v3)** | `checkpoints/v2_production/milestone1_v3_lgbm.pkl` (`4.63 MB`) | Pairwise `LightGBM`（105 维化学修饰 + 碱基×修饰交互 + 5'/3' 双向对齐 + `ViennaRNA` $\Delta G_{\text{self}}$，反对称 TTA） | `Spidercores/ASOptimizer`（36,890 条真实湿实验 ASO，34,055 训练对 / 4,027 官方测试对） | 全特征含 RDKit 指纹 **`AUROC = 0.8428`** (`Acc 73.6%`)；无 RDKit 秒级部署版 (`.pkl`) **`AUROC = 0.7978`** (`Acc 69.26%`) | `train/v2_production/export_milestone1_v3_lgbm.py` (archived in git history)<br>`train/v2_production/train_milestone1_v3_gbdt_push90.py` (archived in git history) |
| **M3-GNN** | **2D 原子分子图 GNN 消融对照** | `checkpoints/v2_production/m3_molgraph_gnn.pt` (`4.71 MB`) | 3-Layer GINE（60 种真实化学修饰单体 2D 原子图，`1,402` 原子 / `3,012` 键）+ 3-Layer Pre-LN 序列 Transformer | `ASOptimizer` 官方 4,027 测试对 + Leave-LNA-Out 跨修饰零样本（`9,311` 非 LNA 训练 → `1,847` LNA 测试） | 官方集 `AUROC = 0.7444` (`Acc 64.44%`)；Leave-LNA-Out 零样本 `0.5299` —— **实证证明在仅 6 种糖环的小化学空间下，生物物理+RDKit 树模型 (`0.8428`) 显著优于从零训练的 2D GNN** | `train/v2_production/train_v3_molgraph_gnn.py` (archived in git history) |
| **M4** | **真实 TLR7/8 & PBMC 免疫安全模型** | `checkpoints/v2_production/tlr78_real_model.pkl` | 多任务集成回归/分类模型（化学修饰 3-mer 滑窗特征） | 2026 *Nature Immunology*（Alharbi & Gantier，`PMC13043311`，176 条 4 类修饰 3-mer + 30 条原代人 PBMC 实测） | 严格 5 折 CV：**hTLR7 `r = 0.9046`**（拮抗 `AUROC = 0.9827`）、**hTLR8 高危激活预警 `AUROC = 0.9215`**、**PBMC IFN-α `r = 0.8449`** | `train/v2_production/train_milestone2_tlr78_real.py` (archived in git history) |

### 配套 v2.0 产出报告与候选表（`runs/v2_production/`）
- `v2_rbp100_foundation_report.png` — 126-RBP 基础编码器各蛋白 AUROC 分布报告
- `v2_rbp126_apa_report.png` — v2.0 (126-RBP) vs v1.0 (8-RBP) vs Official `APARENT2` 人鼠双基准对比
- `v2_allosteric_refolding_report.png` — `ViennaRNA` 变构重折叠与热力学占据率 $\theta_{\text{occ}}$ 拦截假阳性验证
- `milestone1_v3_push90.png` — `LightGBM` / GPU `XGBoost` / `HistGBDT` 化学效价基准报告
- `milestone2_tlr78_real_report.png` — 2026 *Nature Immunology* TLR7/TLR8/PBMC 5 折交叉验证报告
- `v2_e2e_foxp1_report.png` & `v2_foxp1_ready_to_order_asos.csv` — Human *FOXP1* 端到端四联旗舰图与 Top 10 可下单候选清单

---

## 二、历史演进与消融对照模型（`checkpoints/archive_v1/`）

保留用于论文消融表（Ablation Study）与历史复现：

| 阶段 | 权重文件 (`checkpoints/archive_v1/`) | 核心说明与验证指标 | 对应脚本 (`train/archive_v1/`, archived in git history) |
| :--- | :--- | :--- | :--- |
| **Step 2A** | `rbp_pretrained_backbone.pt` (`5.2 MB`) | 8-RBP 均衡 ENCODE eCLIP 预训练底座（Mean `AUROC = 0.9126`） | `train_step2_multitask.py` (archived in git history) |
| **Step 3A** | `best_step3a_pure.pt` (`14.8 MB`) | 双分支 Seq + `RNAplfold` + 冻结 8-RBP 门控融合（`chr20–22` `r = 0.7358 / 0.7578`） | `train_step3a_dual_branch.py` (archived in git history) |
| **Step 3B (v1.0)** | `best_step3b_gene_softmax.pt` (`16.2 MB`) | 8-RBP 基因级竞争 Softmax Transformer（Human `r = 0.8553`, Mouse ZS `r = 0.8345`, Top-1 `72.1%`） | `train_step3b_gene_softmax.py` (archived in git history) |
| **Step 5** | `real_chem_ranker.pt` (`1.0 MB`) | 神经 Pairwise 化学排序网络初版（`ASOptimizer` `AUROC = 0.7557`） | `train_step5_real_asoptimizer.py` (archived in git history) |
| **Milestone 1 v1** | `milestone1_rdkit_asopt.pt` (`3.0 MB`) | + 23,047 条 RDKit Count-Morgan 指纹（`AUROC = 0.7610`, Roche `HIF1A` 零样本 `ρ = +0.5929`） | `train_milestone1_rdkit_asopt.py` (archived in git history) |
| **Milestone 1 v2** | `best_cross_pairwise_net.pt` (`3.6 MB`) | Cross-Pairwise 神经网 + 22 维领域差值 `HistGBDT`（`HistGBDT AUROC = 0.8234`） | `train_milestone1_v2_push90.py` (archived in git history) |

---

## 三、关联原型仓库（`../aso_utr_lab/`）

- `lab01_aso_utr_a100.py`：Forward Oracle 与 Fast SeqProp（实证暴露 Reward Hacking）
- `lab02_foxp1_real_aso.py`：小鼠 *Foxp1* 3'UTR 扫描与 319,897 条转录本 GPU `Conv1d` 脱靶原型
- `lab03_flow_matching_utr.py`：**Dirichlet Flow Matching (`CFG=2.5`)** 合成 3'UTR 生成器（消除 Reward Hacking，真值 `0.786` vs 预测 `0.803`）
- `lab04_chem_botorch_aso.py`：`ChemicalGraphEncoder` + `BoTorch qLogEHVI` 连续贝叶斯优化对照实验

---

## 四、2025–2026 公开外部基准与机理对齐审计（Zero-Shot）

| 基准 / 审计模块 | 公开数据源 | 关键实测结果 | 科学意义与暴露的边界 | 脚本与产出 (`runs/v2_production/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Benchmark 1<br>Trans-RBP 扰动** | 2025 *Nature Neuroscience* (`PMC12586192`) TDP-43 核缺失（`3,196` 基因配对 PAS） | `CSTF2` 差分富集 `t = +14.84`（因 86% 为远端 PAS 激活）；但 256-nt 窗口内 `TARDBP` 信号弱（`t = -0.44`） | **诚实暴露架构边界**：256-nt 局部窗擅长捕捉核心切割因子（`CSTF2` DSE），但长程 *trans*-RBP 抑制（如 TDP-43 在 >150 nt 远端/内含子结合）需升级至 512–1024 nt 长上下文 | `eval/benchmark_2025_tdp43_trans_kd.py` (archived in git history)<br>`benchmark_2025_tdp43_trans_kd.png` |
| **Benchmark 2<br>单细胞 `3'aQTL`** | 2026 *Nature Genetics* (`PMC13754597`) 人类单细胞 `3'aQTL`（`7,142` Lead SNP，锚定 `112` 条顺式 PAS 变异） | 有效预测变异集（`|ΔPAU|>=0.01`, `n=17`）：**Spearman `|ρ| = 0.6324` (`p = 6.45e-3`)**，方向一致率 `64.7%`；归因出 Top 受破坏 RBP：`CSTF2`, `PUM2`, `PABPC4`, `U2AF2` | 证明 v2.0 在从未见过人群遗传变异的情况下，具备真实的顺式变异效应零样本预测与 RBP 归因能力 | `eval/benchmark_2026_sc_apaqtl.py` (archived in git history)<br>`benchmark_2026_sc_apaqtl.png` / `.csv` |
| **Pillar B<br>位阻机理对齐** | 2020 *Nature Communications* (`PMC7347940`) `156` 条真实 `2'-MOE` 位阻 ASO（含 `45` 条 `CD274/PD-L1`） | ① **Gapmer 域偏移量化**：同一批序列 M3 给 Gapmer `0.855` vs 全 `2'-MOE` `0.800`（偏置 `+0.055`）vs Mixmer `0.735`；② **隐藏免疫雷区**：**`150/156 (96.2%)`**（`CD274` **`45/45 = 100%`**）含高危 `maxTLR8 >= 1.3x` 3-mer | 量化证明：纯 Gapmer 效价模型不能单独主导位阻设计（需物理占据率 $\theta_{\text{occ}}$ 约束），且未做 TLR8 筛选的已发表 `2'-MOE` ASO 普遍存在严重免疫激活隐患 | `eval/audit_steric_vs_gapmer_alignment.py` (archived in git history)<br>`audit_lim2020_steric_2moe_alignment.png` / `.csv` |
| **Pillar C<br>自免可成药图谱** | 75 个 SLE / RA / B-T 细胞核心自免基因 × `PolyASite 2.0` × 2026 *Nat Immunol* 真实 TLR7/8 模型 | 筛出 **`28` 个可成药串联 APA 自免靶点**（`BANK1`, `BTK`, `LYN`, `FOXP1`, `GATA3`, `DHX9`, `CD274`, `TLR9`, `STAT1` 等）；常规全 `2'-OMe` 最高效设计 **`64.3% (18/28)`** 踩中 TLR8 雷区；v2.0 保留 **`97.4%` 效价**同时将平均静默分从 **`71.8 -> 86.3 (+14.5)`**，成功挽救 `BTK`、`LYN`、`FOXP1`、`GATA3`、`DHX9`、`CPSF6` 等核心靶点 | 将项目从“单一 *FOXP1* 案例”升级为**系统性自身免疫病 RBP–APA 可成药调控图谱**，直接立住临床转化动机 | `eval/run_autoimmune_atlas_tlr_audit.py` (archived in git history)<br>`autoimmune_apa_atlas_audit.png`<br>`autoimmune_apa_druggable_atlas.csv` |

---

## 五、Phase 2 全基因组级正式评测与公开资源库（100% 公开数据，统一 `TPM>=0.5` 口径）

- 执行脚本：`eval/run_whole_genome_phase2.py` (archived in git history)（启用 Linux 编译版 C++17 + OpenMP 内核 `libimmunoaso_core.so`）
- 报告图与资源表（`runs/v2_production/`）：
  - `phase2_whole_genome_report.png` — 全基因组四联旗舰汇总图
  - `table1_unified_ablation.csv` — 论文 Table 1 统一口径消融表
  - `whole_mouse_chr1_19_zeroshot.csv` — 全小鼠 19 条常染色体分染色体零样本评测表
  - `human_genome_wide_apa_tlr78_atlas.csv.gz`（`285.7 KB`）— 全人类基因组 **`5,171`** 个可成药串联 APA 位点 RBP 归因与真实 TLR7/8 安全图谱数据库

| 模型版本（统一口径 `TPM>=0.5`） | Human Fold 0 / 全基因组 OOF (`r` / `ρ` / Top-1) | **Whole-Mouse `mm10 chr1–19` 零样本 (`6,304` 基因, `18,909` PAS)** |
| :--- | :---: | :---: |
| `Seq-Only (256-nt, No RBP)` | `0.7255` / `0.7090` / `66.1%` | `0.7224` / `0.7140` / `68.6%` |
| `v2.0 (256-nt + 126-RBP)` | `0.7246` / `0.7124` / `66.4%` | `0.7257` / `0.7174` / `68.9%` |
| `v3.0 (1,024-nt + 126-RBP, Single Fold 0)` | `0.7227` / `0.7152` / `66.2%` | `0.7422` / `0.7277` / `70.0%` |
| **`v3.0 (1,024-nt + 126-RBP, Whole-Genome 4-Fold OOF/Ens)`** | **`0.7315` / `0.7191` / `67.7%`** (`6,362` 基因) | **`0.7693` / `0.7582` / `72.1%`** (`6,304` 基因) |
| `RNA-FM (100M, 1,024-nt) Only (Fold 0 消融)` | `0.5959` / `0.5671` / `59.3%` | `0.6138` / `0.5873` / `62.7%` |
| `v3.5 (Frozen RNA-FM 100M + CNN + 126-RBP, 4-Fold OOF/Ens)` | `0.6924` / `0.6754` / `64.9%` | `0.7471` / `0.7319` / `70.5%` |

- **两大顶刊范式头对头消融结论（实证护城河）**：
  1. **通用 RNA 语言模型 vs 126-RBP 机制编码器**：1 亿参数通用 `RNA-FM`（在 RNAcentral 非编码 RNA 上预训练）在哺乳动物 3'UTR APA 上仅达 `r = 0.5959`（小鼠 `0.6138`），拼接 3,200 维冻结表征反而引入非编码 RNA 噪声导致轻微过拟合（`0.6924`）；而我们仅 `8.9M` 参数的 **ENCODE 126-RBP 机制底座 + 1,024-nt CNN (`v3.0`)** 以 **11× 更小体积**实现 **Human `+0.1356`、Mouse `+0.1555`** 的压倒性领先（报告图见 `runs/v2_production/v35_rnafm_whole_genome_report.png`）。
  2. **从零训练 2D 原子图 GNN vs 生物物理+RDKit 树模型**：在仅有 6 种糖环的 `ASOptimizer` 化学空间上，生物物理先验 + RDKit `LightGBM` (`AUROC = 0.8428`) 完胜 `M3-GNN` (`0.7444`)。

- **全人类基因组 TLR8 免疫风险普查（`5,171` 个活跃可成药位点，C++17 仅耗时 `4.68s`）**：
  - 常规核心位阻设计（`-26 nt`）：**`4,210 / 5,171 (81.4%)`** 踩中 Human TLR8 高危激活（`>=1.3×`）雷区；
  - `ImmunoASO-Design v3.0` 安全寻优后：高危率骤降至 **`31.2% (1,614 / 5,171)`**，高危靶点挽救率 **`62.4% (2,625 / 4,210)`**，全基因组平均免疫静默分从 **`69.5 -> 89.9 (+20.4 分)`**。
