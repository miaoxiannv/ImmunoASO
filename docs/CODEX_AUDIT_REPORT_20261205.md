# Codex CLI (`gpt-6.2-astra`, high) + 独立定量复核深度安全审计报告

> **审计范围**：`CausalAPA-v2` Phase 0 → Phase 4 全部 15 个核心源码文件、数据打包产物及终验结果  
> **执行方式**：`codex-cli 0.173.0-alpha.4.1`（`read-only` 只读沙箱，深度推理 25 分钟 / 451,707 tokens）+ 主代理对每条发现的独立源码核验与只读定量复算  
> **总体定性裁决**：**Phase 1–3 核心训练数据与模型权重未发现致命数据泄露（Pillar 4 禁入基因命中 = `0`，Phase 3 20 个未见 RBP 严格零残差，无标签喂入输入特征）**；但在 **Phase 4 评测与物理算子代码中检出 2 处 P0 级实现 Bug + 1 处 P1 级外部 SOTA 对比公平性 Bug + 3 处 P1 级方法学/模型挑选严谨性问题**，其中 `aso_operator.py` 的两处 P0 Bug 直接导致此前 Phase 4 报告中的 `NEAT1` 步移相关性虚高（`+0.60 → -0.10`）以及 `hc_add_up` 物理重折叠失效，**必须修复并重跑 Phase 4 评测后方可投稿**（纯本地 CPU 仅需约 5 分钟，无需重新训练 Phase 1–3 权重）。

---

## 一、P0 致命代码实现 Bug（实测确认，必须立即修复）

### P0-1：Phase 4 ASO 推理传入的 9 列几何特征与 Phase 2/3 训练列序及定义严重不匹配
- **位置**：
  - 训练端真相：`data_prep/build_phase2_locus_pack.py:168-178`
    `[rel, is_first, is_last, log1p(d_p0)/10, log1p(d_pn)/10, log_span/10, log1p(gap_up)/10, log1p(gap_dn)/10, log_k/3]`
  - Phase 4 推理端错误实现：`immunoaso/models/aso_operator.py:69-94`
    `[rel_pos, rank_frac, log1p(d_prev)/10, log1p(d_next)/10, log_span, log_k, is_first, is_last, is_mid]`
- **问题机制**：除第 0 列 `rel_pos` 外，其余 **8 列全部错位，且把训练时的 `d_p0 / d_pn` 错写成了未见特征 `rank_frac / is_mid`**。导致 Phase 4 湿实验终验（`eval_phase4_pillar4_wetlab_blind.py`）与自身免疫 B 细胞药企级刷新（`refresh_autoimmune_aso_phase4_pharma.py`）传入了错乱的几何张量。（注：3'aQTL 评测直接读取 `qtl_v2clean_*_pack.h5` 中的训练同源几何特征，未受此 Bug 影响。）
- **定量影响（独立复算证实）**：
  - `NEAT1` 5-ASO 步移 Spearman `ρ`：**原虚高 `+0.600` → 修复后 `-0.100`**（上游弱效点 `NEAT1_Walk_-44_-20` 从 `+4.14` 变为 `+4.31`，略超 `BoostPS1` 的 `+4.29`）。
  - `IGHG1` (`B_NAIVE`) `M3` 阻断振幅：原 `+1.32 / ΔPAU=-0.103 / ΔWUI=+0.046` → 修复后 `+0.50 / ΔPAU=-0.057 / ΔWUI=+0.015`（方向仍正确，但此前虚高 `2.6×`）。
  - 人源组 A（`n=15`）`Δs` AUROC：原 `0.8704` → 修复后 `0.8333`。
  - 全部 54 个自身免疫 B 细胞候选 ASO 的 `Phase 3` 评分须同步重算。

### P0-2：ViennaRNA `hc_add_up(i, option)` 误将第 2 参数当作区间长度 `L`（仅约束了 1 个碱基！）
- **位置**：
  - `immunoaso/models/aso_operator.py:198` & `:279`：`fc.hc_add_up(int(hc_up[0]), int(hc_up[1]))` 传入 `(t_s + 1, t_e - t_s)`
  - 历史 `v10.1` 药企管线同源 Bug：`eval/upgrade_aso_pharma_grade_v10_1.py:288` & `:340`：`fc_con.hc_add_up(tgt_rel_start + 1, L)`
- **问题机制**：实测验证 ViennaRNA 2.7.2 官方签名 `hc_add_up(i, option=VRNA_CONSTRAINT_CONTEXT_ALL_LOOPS)` 的第 1 参数是单个 1-based 碱基位点 `i`，第 2 参数是环区约束位掩码 `option`（而非长度 `L`！）。传入 `(1, 20)` 仅约束第 1 个碱基，第 19–20 位仍保持 `97–98%` 配对；正确写法必须逐碱基循环 `for pos in range(st1, st1 + L): fc.hc_add_up(pos, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS)`。
- **定量影响（合并 P0-1 + P0-2 独立复算证实）**：
  - 29 条湿实验 ASO 的真实打开自由能 `ΔG_open` 从假性的 `0.0–2.8 kcal/mol` 恢复为真实的 `2.4–10.5 kcal/mol`（如 `DUX4_CS1=10.5`, `IGHG1=9.4`, `SEC63=7.4`）。
  - **双向真实影响**：
    - 在**靶向组 B (`n=7`，去除无坐标对照)** 上，修复 `hc_add_up` 后 **`M1 → M2` 使 AUROC 从 `0.8333` 跃升至 `0.9167`**，`DUX4` 5-靶向 `ρ` 从 `+0.50` 升至 **`+0.60`**（真实物理重折叠在单/内含子 PAS 阻断上产生显著正增益！）。
    - 在人源 24 条总汇上，修复后 `M3` AUROC 为 **`0.8042`**（靶向 19 条 `0.7692`），较原误报的 `0.8601` 下降，但仍稳步领先 `Phase 1 (0.7762 / 0.7179)` 与 `APARENT2 (0.5944 / 0.5769)`，且保留 `SELE 106344 > 106345 = True`（两外部 SOTA 均失败）与小鼠 5 条 `1.0000`（两外部 SOTA 均为 `0.7500`）。
  - **波及历史 `v10.1` 缓存**：`v10.1` 的 `dg_open_kcal`、`dg_net_kcal`、`delta_prox_refold` 同样受该 1-nt Bug 影响，须在刷新自身免疫面板时一并修正。

---

## 二、P1 严重问题（外部 SOTA 公平性与方法学严谨性漏洞）

### P1-1：两份评测脚本对同名 `PolyaStrength (T=0.5)` 分别做乘法与除法，系统性压低 Phase 4 中 `PolyaStrength` 精度 `4.4–6.9%`
- **位置**：
  - `eval/eval_phase1_v2_reviewer_clean_4sota.py:174`：`sr = sc_arr * 0.5`（将高方差原始 logit 缩半，即温度 `T = 2.0` 软化）
  - `eval/eval_phase4_unified_4sota_3aqtl.py:273`：`vr = sr / 0.5`（误写成除以 `0.5`，即乘以 `2.0` 过度锐化！）
- **独立复算实测影响**：
  - `GEUVADIS LCL (n=88)`：`PolyaStrength` 正确 `* 0.5` 为 **`76.1% (67/88, ρ=+0.552, P3 vs PS McNemar p=0.523)`**，而非原报告误压低后的 `70.5% (62/88, p=0.108)`。
  - `Primary CD4+ T (n=227)`：正确 `* 0.5` 为 **`57.3% (130/227, ρ=+0.212, p=0.602)`**，而非原报告的 `52.9% (120/227, p=0.129)`。
  - `Primary Naive B (n=58)`：正确 `* 0.5` 为 **`65.5% (38/58, ρ=+0.314, p=0.832)`**，而非原报告的 `58.6% (34/58, p=0.286)`。
- **结论修正**：`Phase 3` 在三队列准确率与 `ρ` 上仍全部高于 `PolyaStrength`，但领先幅度较原报告明显收窄且配对 McNemar 不具显著性；代码必须统一为显式标注 `scale=0.5 (T=2.0)` 并重出表。

### P1-2：Phase 2 检查点挑选公式对 6 个“未见组织”分配了 35% 权重
- **位置**：`train/causal_v2/train_phase2_endogenous.py:445-449`
  `sel_score = 0.35 * wui_r + 0.35 * max(0.0, unseen6_demeaned_rho) + 0.30 * max(0.0, im_dyn["CD4_N_STIM_vs_CD4_NAIVE"])`
- **评估与边界**：虽然挑选仅在验证集 `chr18–19`（未碰 `chr20–22` 测试集）上进行，但用 6 个“未见测试组织”的验证集相关性参与 Phase 2 挑最优 epoch 违背严格“未见组织零样本选择”原则。**好消息**：`Phase 3`（`train_phase3_causal_kd.py:1234`）已修正为 `include_heldout_tissues=False` 且严格隔离全部 20 个未见 RBP。论文需诚实说明 Phase 2 挑选准则并在必要时以 Phase 3 或纯 seen-tissue 挑选消融作为主指标。

### P1-3：3'aQTL 基因与 Phase 2/3 训练染色体（`chr1–17`）存在重合，须分层披露
- **重合比例**：`LCL 64/88`、`CD4+ T 194/227`、`Naive B 45/58` 基因落于 Phase 2/3 的 `chr1–17` 训练位点（注：模型从未见过任何 3'aQTL 变异或效应标签，仅见过对应基因野生型内源 PAU）。
- **独立分层实测**：
  - `GEUVADIS LCL`：已见位点 `81.3% (52/64)` vs. 严格未见位点 **`79.2% (19/24)`**（无虚高）。
  - `Primary Naive B`：已见位点 `68.9% (31/45)` vs. 严格未见位点 **`69.2% (9/13)`**（无虚高）。
  - `Primary CD4+ T`：已见位点 `61.9% (120/194)` vs. 严格未见位点 **`48.5% (16/33)`**（`chr20–22: 4/10`）——需如实披露该小样本未见分层落差。

### P1-4：Pillar 4 无坐标阴性对照（`6` 条硬返回 `0.0`）与 `M1` 命名透明度
- 6 条非靶向对照无基因组坐标（`hg38_start_0based = -1`），所有模型恒得 `0.0`，会整体抬高全量 AUROC；必须**并列汇报全量与“纯靶向 ASO 子集（剔除 6 条无坐标对照）”指标**（修复 P0-1/2 后：`Phase 3 M3` 人源全 24 条 `0.8042` / 纯靶向 19 条 `0.7692`；组 A 15/12 条 `0.8333/0.6667`；组 B 9/7 条 `0.7500/0.9167`）。
- `M1_seq_mask_only` 实际已乘以 ViennaRNA `duplexfold` 占据率 `theta_seq_only`（从而区分错配对照），建议更名为 `M1_duplex_weighted_mask` 并增设纯无热力学加权的 `M0_raw_seq_mask` 对照。

---

## 三、已核查通过项（确认无泄露 / 排除误报）

1. **Pillar 4 湿实验 10 个禁入基因零泄露**：Phase 2/3 训练/验证/测试位点表（`9,727 / 857 / 721`）中 `0` 命中；`mpra_random_train.h5` / `mpra_v2_extra_train.h5` 中无泄露（仅 `mpra_measured_variants_test.parquet` 测试集含 4 条 `MATR3/SEC63` 人工变异行）。
2. **Phase 3 20 个未见 RBP 严格零泄露**：训练采样、损失、`kd_res_*` 残差置零断言（`max_res == 0.0`）及检查点挑选均严格排除 `heldout20_rbps` 与 6 个未见组织（`include_heldout_tissues=False`）。
3. **LABRAT 1:1 匹配对照 `NaN` 排查（排除误报）**：`MOESM5/6` 仅包含已表达且参与检验的 `4,584` 基因，其中 `80.4%` 的 `NaN` 单元格即代表检验未显著（`FDR ≥ 0.05`）的真阴性对照，不存在“未表达基因充当假对照”的泄露。
4. **3'aQTL 序列/坐标/正负链与 `Borzoi` 对齐**：Codex 与复算确认 `205/1024/240-nt` 窗口提取错误为 `0`、`Borzoi` 位点失配为 `0`、McNemar 精确双侧 `binomtest` 无误、模型输入无任何 `pooled_pau/wui` 标签泄露。
