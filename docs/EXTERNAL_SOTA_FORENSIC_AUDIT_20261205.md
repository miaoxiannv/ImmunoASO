# 外部 SOTA 论文原文指标与官方代码深度取证审计报告（2026-12-05）

本报告直接核验了三大外部 SOTA 的 **PMC 开放获取论文全文 XML**（`PMC9636789`、`PMC10651852`、`PMC11985352`）与**官方 GitHub 仓库源码**（`johli/aparent-resnet`、`zhejilab/PolyaModelsHuman`、`calico/borzoi`、`calico/borzoi-paper`、`johahi/borzoi-pytorch`），并对本项目代码进行了逐行对照与定量复现实验，严格区分**我方包装/评估代码 Bug** 与**真实任务/数据集口径差异**。

---

## 1. 一览表：论文官方报道值 vs. 本项目实测值 vs. 核心归因

| 模型（出处） | 论文官方报道的核心指标与筛选条件 | 本项目当前实测值（修复前 / 初步） | 同口径 / 去 Bug 后实测值 | 根本原因归类 |
|---|---|---|---|---|
| **APARENT2**<br>Linder et al., *Genome Biol.* 2022 (`PMC9636789`) | • **MPRA 1,085 天然 PAS**：$R^2 = 0.84$<br>• **MPRA 12,350 变异**：$R^2 = 0.69$, AP $= 0.67$；CSE 突变 $r = 0.71$；单 TGTA 插入 $r = 0.86$<br>• **多 PAS 内源（+距离+Saluki 回归）**：Spearman $r = 0.63\text{–}0.76$<br>• **GTEx v7 3′aQTL**（限定 **距核心六聚体 $\le 50\text{ nt}$** 的 lead SNP，$n=366$）：44 组织中位 Spearman $r = 0.61$<br>• **GTEx v8 3′aQTL**（官方 notebook 限定 **$p < 10^{-12}$** 且 `<150 bp`）：组织中位 $r = 0.66\text{–}0.68$；合并唯一 SNP ($n=501$) **Spearman $r = 0.428$**, Dir AP $= 0.711$<br>• **Mittleman LCL 3′aQTL**（限定 `snp_pos ∈ [20, 126)` 且有经典 PAS，$n=58$）：$r = 0.696$ | • **MPRA 21,734 变异**：整体 Pearson $r = 0.8834$（SNV $0.7401$，TGTA $0.9606$）<br>• **3′aQTL（全集未筛 $p$）**：LCL `72.7%` ($\rho=+0.571$)，Naive B `69.0%` ($\rho=+0.450$)，CD4+ T `59.9%` ($\rho=+0.266$)<br>• **Pillar 4 湿实验 ASO**：Human-24 **AUROC = `0.5944`**，Targeted-19 `0.5769`，`SELE` 错、`NEAT1` $\rho = -0.50$ | • **Golden 单元测试 (`PTEN/TP53/F2`)**：与官方 Keras 差 **`0.00e+00 ~ 7.15e-07`**（位级一致）<br>• **3′aQTL 按官方 $p < 10^{-12}$ 筛选**：LCL **`75.0%` ($\rho=+0.668$)**；Naive B **`87.5%` ($\rho=+0.521$)**；CD4+ T **`64.8%` ($\rho=+0.432$)**（与官方 GTEx v8 合并 $r=0.428$ 完全吻合！）<br>• **Pillar 4 改为流形内掩蔽**：`[0.25]^4` $\rightarrow$ **`0.9231`**（`NEAT1` $\rho=+1.00$）；`MC16`（官方 Scrambler 协议）$\rightarrow$ **`0.9580`**（Targeted-19 `0.9231`，`GrpA 1.00`，`GrpB 0.95`，`SELE True`） | **① Pillar 4 暴跌 100% 是我方 P0 级 Bug**（`[0,0,0,0]` 零向量掩蔽击穿 56 层 BatchNorm）；<br>**② 3′aQTL 无实现 Bug**，完全源于我方未筛 $p < 10^{-12}$ 与免疫队列大量远端/LD 代理 SNP。 |
| **PolyaStrength**<br>Stroup & Ji, *Nat. Commun.* 2023 (`PMC10651852`) | • **PolyaID 识别位点**：Test AUROC $= 0.974$, AUPRC $= 0.980$，切割位点 $r = 0.963$<br>• **PolyaStrength 强 vs 弱内源 PAS 分类**（8,167 对）：**AUROC $= 0.909$**, AUPRC $= 0.908$（同期 APARENT2 `0.834`）<br>• **MPRA 高 vs 低二分类** ($N=49,878$)：AUROC $= 0.817$（低于 APARENT2 `0.845`）<br>• **加入距离/基因组特征 Logistic 回归**（Fig. 6）：AUROC $= 0.937$<br>• **重要事实：原论文从未测过 3′aQTL 方向准确率或连续 $\rho$**（仅用 330 个 GTEx SNP 定 $|\Delta\text{Strength}|\ge 1.0$ 召回 90.6%，再注释 ClinVar/UKBB/GWAS） | • **MPRA 21,734 变异**：Pearson $r = 0.8135$（SNV `0.6431`）<br>• **3′aQTL（修复前误用 `T=0.5` 即 `*2.0`）**：LCL `70.5%`，CD4+ T `52.9%`，Naive B `58.6%`<br>• **Pillar 4 ASO（零掩蔽）**：Human-24 `0.9371`（但 `DUX4` $\rho=-0.60$，`SELE False`） | • **3′aQTL 修复温度 `T=2.0`（`*0.5`，HPC 作业 `5742463` 已修）**：LCL **`76.1%`**（$p<10^{-12}$ **`78.8%`, $\rho=+0.698$**），CD4+ T **`57.7%`**（$p<10^{-12}$ `59.3%, $\rho=+0.408$`），Naive B **`65.5%`**（$p<10^{-12}$ **`75.0%`**）<br>• **Pillar 4 流形内掩蔽**：`[0.25]^4` $\rightarrow$ **`0.9580`**（Targeted-19 `0.9231`）；`MC16` $\rightarrow$ **`0.9510`**（`SELE True`，但 `DUX4` 仍 $\rho=-0.50$） | **① 3′aQTL 此前落后 4.8%–6.9% 是我方 P1 温度符号 Bug（已修）**；<br>**② 结构局限**：轻量单层 CNN+BiLSTM 仅训于 ~10 万内源 3′READS 位点，单碱基精细度不如 330 万 MPRA 模型，且无多 PAS 几何/细胞态建模。 |
| **Borzoi**<br>Linder, Kelley et al., *Nat. Genet.* 2025 (`PMC11985352`) | • **RNA-seq 覆盖预测**：单折 $R=0.74$，4 折集成 $R=0.75$<br>• **内源 GTEx 3′UTR APA COVR**（994 留出基因）：组织汇总 Spearman $R = 0.812$；**跨 5 组织差异 APA 折变 Spearman $R = 0.23\text{–}0.41$**<br>• **SuSiE 精细定位 GTEx paQTL (`PIP >= 0.9`, $n=1,058$) 因果 vs 负例二分类（无符号 `COVR`）**：**AUPRC $= 0.64$（$\le 10\text{ kb}$）至 $0.74$（$\le 50\text{ bp}$）**；内含子 paQTL AUPRC $= 0.725$<br>• **重要事实：原论文使用 4 折集成 (`f0..f3`) + 正反向互补平均 (`--rc`) + `-u` (`untransform_old`)，且未测未精细定位免疫 lead SNP 方向准确率** | • **CD4+ T 配对集 ($n=188$)**：**`71.3%`**（**显著胜过 Phase 3 Full `61.2%`，McNemar $p=0.0295$**）<br>• **Naive B 配对集 ($n=45$)**：`68.9%`<br>• **GEUVADIS LCL 配对集 ($n=71$)**：跌至 **`63.4%`**（远低于 Phase 3 `81.7%`，$p=0.0106$） | • **LCL 按 PAS 位置拆解**：内部/中间 PAS (`MID`, $n=19$) 高达 **`89.5%` (`17/19`)**；末端/远端 PAS (`DIST k=K-1`, $n=45$ 占 63.4%) 暴跌至 **`53.3%` (`24/45`)**！<br>• 仅将 `DIST` 改用与官方 `COVR` 一致的 `+delta_wui`，LCL 即升至 **`69.0%` (`49/71`)**（尚未修复 `undo_squashed_scale` 顺序 Bug、未加 `--rc` 与 4 折集成）<br>• **按 $p<10^{-12}$ 筛选**：CD4+ T **`76.7%`** (`33/43`)，Naive B **`81.8%`** (`9/11`) | **① 我方 `run_openi_borzoi_eval.py` 存在 2 个实质性代码 Bug**（反变换顺序错 + LCL 远端 PAS 读出除以基因外基因间区噪声）；<br>**② 推理配置缩水**：仅跑单折 `replicate-0` 且关闭 `--rc`（官方为 4 折 $\times$ 2 链 = 8 次前向集成）。 |

---

## 2. 逐项源码级取证（精确到文件与行号）

### 2.1 新发现 P0 级 Bug #1：`aso_operator.py` 零向量掩蔽 `[0,0,0,0]` 导致 Pillar 4 OOD 崩塌（重创 APARENT2，也拖累了 CausalAPA-v2 自身！）

- **代码位置**：`immunoaso/models/aso_operator.py:402-408`
  ```python
  arr[k, :, sp[0]:sp[1]] *= (1.0 - theta)  # 将 20 nt 的 one-hot 直接缩放到 [0,0,0,0]
  ```
- **官方源码对照**：
  - `APARENT2` 官方架构（`johli/aparent-resnet/aparent/model/aparent_model_plasmid_resnet_var_batch_size_inference_mode.py`）包含 **28 个残差块 × 2 层 `BatchNormalization` = 56 层 BN**，训练数据（330 万条随机 MPRA）中每一个碱基的 one-hot 向量 L1 范数严格恒为 `1.0`，从无 `[0,0,0,0]`。
  - `APARENT2` 原论文（`PMC9636789` Methods: *Mask-based variant interpretation*）专门指出直接归零特征会导致严重 OOD，官方采用的是**概率单纯形 / 离散随机采样（Scramblers）**。
  - `PolyaStrength` 官方预测脚本（`PolyaID_PolyaStrength_prediction.py:50-51`）甚至在遇到 `'N'` 时**直接抛出 `ValueError("Input sequence contains missing nucleotides.")`**。
- **定量实验证伪（Human-24 / Targeted-19 / GrpA / GrpB / SELE / NEAT1 / DUX4）**：

| 模型与掩蔽策略（统一采用 `theta_seq_only` 即 M1） | Human-24 AUROC | Targeted-19 AUROC | GrpA-15 | TgtA-12 | GrpB-9 | TgtB-7 | SELE `44>45` | NEAT1 $\rho$ | DUX4 $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Phase 1 f_cis` + 零掩蔽 `[0,0,0,0]` | 0.7762 | 0.7179 | 0.8333 | 0.6667 | 0.5500 | 0.5833 | True | -0.100 | +0.500 |
| `Phase 1 f_cis` + 均匀 `[0.25]^4` | 0.8811 | 0.7821 | **1.0000** | **1.0000** | 0.7500 | 0.5833 | True | +0.700 | +0.100 |
| `Phase 1 f_cis` + `MC16` 随机采样 | 0.8811 | 0.7821 | **1.0000** | **1.0000** | 0.8000 | 0.6667 | True | +0.700 | **+0.700** |
| **`Phase 3 M1` + 零掩蔽 `[0,0,0,0]`** | 0.8601 | 0.8077 | 0.8704 | 0.7407 | 0.8000 | 0.8333 | True | +0.600 | +0.500 |
| **`Phase 3 M1` + 均匀 `[0.25]^4`** | **0.9161** | **0.8462** | **1.0000** | **1.0000** | 0.8000 | 0.6667 | True | +0.700 | +0.100 |
| **`Phase 3 M1` + `MC16` 随机采样** | **0.9161** | **0.8462** | **1.0000** | **1.0000** | 0.8500 | 0.7500 | True | +0.700 | **+0.700** |
| `APARENT2 [80:110]` + 零掩蔽 `[0,0,0,0]` | **0.5944** | **0.5769** | 0.7963 | 0.7037 | **0.2500** | **0.4167** | **False** | **-0.500** | +0.200 |
| `APARENT2 [80:110]` + 均匀 `[0.25]^4` | **0.9231** | **0.8590** | **1.0000** | **1.0000** | 0.7500 | 0.5833 | **True** | **+1.000** | -0.100 |
| `APARENT2 [77:127]` + `MC16` 随机采样 | **0.9580** | **0.9231** | **1.0000** | **1.0000** | **0.9500** | **0.9167** | **True** | +0.700 | +0.300 |
| `PolyaStrength` + 零掩蔽 `[0,0,0,0]` | 0.9371 | 0.8846 | **1.0000** | **1.0000** | 0.8000 | 0.6667 | False | +0.700 | -0.600 |
| `PolyaStrength` + 均匀 `[0.25]^4` | **0.9580** | **0.9231** | **1.0000** | **1.0000** | 0.8000 | 0.6667 | False | +0.700 | -0.600 |
| `PolyaStrength` + `MC16` 随机采样 | 0.9510 | 0.9103 | **1.0000** | **1.0000** | 0.8000 | 0.6667 | **True** | +0.700 | -0.500 |

> **关键科学结论**：
> 1. 此前汇报的“`APARENT2` Pillar 4 只有 `0.5944`、在 `SELE`/`NEAT1`/`DUX4` 全面失效”是**严重的评估伪影**；必须将所有模型统一升级到流形内 `MC16` / `[0.25]^4` 掩蔽，绝不可用零向量掩蔽去压低 `APARENT2` 写论文。
> 2. 即使在公平的 `MC16` 协议下，**`CausalAPA-v2 (Phase 3)` 依然保持两大不可替代优势**：(a) `Phase 3` 自身同步跃升至 **`0.9161`** 且 `DUX4` 5-ASO 梯度排序达到 **`+0.700`**（显著优于 `APARENT2 +0.300` 与 `PolyaStrength -0.500`）；(b) 只有 `CausalAPA-v2` 支持 **细胞态特异性 `ΔPAU`/`ΔWUI`（如 `IGHG1` 原代 B 细胞分泌→膜型切换）、真 20-nt `hc_add_up` 热力学开链/重折叠、126-RBP 空间驱逐机制归因**。

---

### 2.2 新发现 P0 级 Bug #2：`run_openi_borzoi_eval.py` 中的两处 Borzoi 实现 Bug

1. **`undo_squashed_scale` 反变换顺序颠倒**（`train/causal_v2/run_openi_borzoi_eval.py:182-183`）：
   - 官方 `borzoi_pytorch/pytorch_borzoi_utils.py:71-75`（`old_transform=True`）及 `calico/borzoi-paper/analysis/paqtl/bench_paqtl.sh`（`-u` 参数）：
     ```python
     # 官方（先除以 scale，再 unclip > 384，最后 **(4/3)）
     x = x / track_scale
     x = torch.where(x > clip_soft, (x - clip_soft) ** 2 + clip_soft, x)
     x = x ** (4.0 / 3.0)
     ```
     （`borzoi_sed_paqtl_cov.py:400` 甚至传 `unclip=False`，但仍先 `/ track_scale` 再 `**(4/3)`。）
   - 我方 `run_openi_borzoi_eval.py:182-183` 误写成：
     ```python
     # 我方（错！先比 y > 384，最后才除以 scale）
     y = torch.where(y > cs_t, (y - cs_t) ** 2 + cs_t, y)
     y = (y.clamp_min(0.0) ** (4.0 / 3.0)) / sc_t.clamp_min(1e-6)
     ```
   - **后果**：对于 GTEx RNA-seq（`scale = 0.01`, `clip_soft = 384`），当原始输出 $y \in (3.84, 384)$ 时官方早已触发去软截断，我方几乎永不触发，严重压扁高表达免疫基因覆盖峰；且 GTEx (`0.01`) 与 ENCODE (`0.05`) 轨道相对权重偏差 $(0.05/0.01)^{1/3} = 1.71\times$。

2. **GEUVADIS LCL 远端 PAS (`k = K - 1`) 读出公式错误**（`train/causal_v2/run_openi_borzoi_eval.py:197-205`）：
   - `per_pas_ratios` 对每个 PAS 统一算 `log(up_512bp / dn_512bp)`。对于内部 PAS（`MID`, $n=19$），下游 `dn_512bp` 是延长 3′UTR 外显子，Borzoi 命中率高达 **`89.5%` (`17/19`)**。
   - 但 LCL 中 **`63.4%` (`45/71`)** 的目标转录本是**最远端 PAS (`DIST k=K-1`)**，其下游 `dn_512bp` 是**基因终止后的基因间区噪声**！用外显子覆盖除以基因间区噪声直接把 Borzoi 压崩至 **`53.3%` (`24/45`)**。
   - 若仅将 `DIST` 改为与官方 `COVR` 一致的远端/近端 3′UTR 覆盖比 `+delta_wui`，LCL 即刻从 `63.4% (45/71)` 升至 **`69.0% (49/71)`**。
   - **另注配置差距**：官方 *Nature Genetics* 2025 使用 **4 折集成 (`f0..f3`) + 正反向互补平均 (`--rc`)**（共 8 次前向），我们此前仅跑了单折 `replicate-0` 且未开 `--rc`（共 1 次前向）。

---

### 2.3 核实清白的组件（确认无 Bug）

1. **`ExactAPARENT2` 权重与前向图完全位级精确**：
   - 官方 `examples/aparent2_score_variants.ipynb` 3 条黄金样本（`PTEN`, `TP53`, `F2`）输出与我方 `ExactAPARENT2` 最大误差仅为 **`7.15e-07`**（float32 机器精度），`215` 层连接、`K.relu(alpha=0.0)`、`lib_idx=11` + `bias:0`、空洞率 `[1,2,4,8,4,2,1]` 全部 0 差异。
   - 唯一细微差异：官方变体打分同时提供 `[77:127]` 与 `[0:205]`（在 `CD4+ T` 上 `[0:205]` 使 APARENT2 从 `59.9%` 小升至 `63.0%`，但在 `LCL`/`Naive B` 上 `[80:110]` 反高 `2.2%–10.4%`）。
2. **`ExactPolyaStrength` 权重、链方向偏移与碱基顺序完全正确**：
   - `isolearn.OneHotEncoder` 确认 `[A,C,G,T]` 顺序，我方 `build_clean_3aqtl_benchmarks_v2.py:123` 负链 `+1` 移位精确匹配官方 `get_window()`；典型 PAS 合成验证 `AATAAA+DSE = -2.873` vs `AAGAAA+DSE = -7.177` ($\Delta = +4.304$)。
   - 此前温度写反（`/0.5` 而非 `*0.5`）已在 HPC 作业 `5742463` 修复。
3. **为什么三个外部 SOTA 在我方 `CD4+ T` ($n=227$) / `Naive B` ($n=58$) 上整体绝对值低于各自论文？**
   - `APARENT2` 论文的 GTEx v8 基准强制过滤 **`p < 1e-12`** 且距 PAS `< 150 bp`（Mittleman LCL 仅保留 `n=58` 个核心 PAS 内 SNP）；`Borzoi` 论文仅评 **SuSiE 精细定位 `PIP >= 0.9`** 的因果变异（且评无符号二分类 AUPRC `0.64–0.74`，而非有符号方向准确率）。
   - 我方 `v2_clean` 队列是**未做 SuSiE 精细定位的真实原代免疫细胞全量 lead SNP**：`CD4+ T` 中仅 **`23.8%` (`54/227`)** 满足 $p < 10^{-12}$（中位 $p = 7.39 \times 10^{-8}$），且 `26.4%` 位于核心六聚体 `>50 bp` 之外，包含相当比例 LD 代理位点。
   - 当把我们的队列同样筛到 **`p < 1e-12`** 时，三大 SOTA 立刻回到原论文水平：`APARENT2` 在 LCL 达 $\rho = +0.668$（论文 `0.66–0.68`）、CD4+ T 达 $\rho = +0.432$（论文合并 GTEx v8 `0.428`）、Naive B 达 `87.5%`；`Borzoi` 在 CD4+ T 达 `76.7%`、Naive B 达 `81.8%`；`PolyaStrength T=2.0` 在 LCL 达 `78.8%` ($\rho = +0.698$)。

---

## 3. 建议下一步修复动作（均可在 HPC `Gnode4090` 几分钟内完成）

1. **升级 Pillar 4 `aso_operator.py` 为流形内 `MC16`（或 `[0.25]^4`）掩蔽协议**，在 `Gnode4090` 重跑 Pillar 4，确保 `CausalAPA-v2` 与 `APARENT2`/`PolyaStrength` 处于 100% 公平、审稿人无可挑剔的对照口径（我方 `Phase 3` 也将同步跃升至 `~0.92` 且保持 `DUX4 ρ=+0.70` 与细胞态/RBP 机理优势）。
2. **修复 `Borzoi` 评估脚本（正确 `old_transform=True` 反变换顺序 + LCL 远端 `COVR/WUI` 读出 + `--rc` 双向平均）**，直接在 HPC `Gnode4090`（无需 OpenI！）用 `borzoi_524kb_qtl_packed.npz` 重算 3′aQTL 基准，彻底消除 Borzoi 的 LCL 读出伪影。
3. **收口药企面板的 2 处确定性 `hc_add_up` Bug 修复与 `Gnode4090` 刷新**（因 `gpt-6.2-astra` 与 `gpt-6.2-sol` 均对 `IFNAR1/IFNAR2` 触发 OpenAI 安全策略拒绝，需用户确认后由本代理直接落盘提交 `slurm/03_refresh_pharma_4090.sh`）。
