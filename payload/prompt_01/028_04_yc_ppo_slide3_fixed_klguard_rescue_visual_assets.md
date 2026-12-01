# 任务：为第 3 张 PPT 生成图表与表格数据
**文件名**：`prompts/028_04_yc_ppo_slide3_fixed_klguard_rescue_visual_assets.md`

## 背景
我正在整理 YC PPO 这一条线的组会汇报。  
第 3 张 PPT 的主题是：

> **3. 第一次干预：固定 KL guard 能不能救一条已知会死的轨迹？**

这里要展示的是：
- 已知会 collapse 的轨迹：`seed1 / RNG2 / CONTROL`
- 对应干预：`fixed KL guard`
- 目标不是做新的训练，也不是做新的机制分析；
- 目标是**把已有结果整理成适合直接放进 PPT 的图、表、关键数字**。

本页想表达的核心结论是：

> **能部分救回来。**
> 对已知会 collapse 的 RNG2 轨迹，固定 KL guard 明显降低了 late-window instability，  
> 并把 100K yield 从 full-collapse 水平拉回到 non-collapse，但仍未完全恢复到 8200 kg/ha 左右的正常高产水平。

---

## 1. 总体要求
1. **只整理既有结果，不做新训练，不重跑 DSSAT，不调参，不修改 PPO/DSSAT 逻辑。**
2. 所有图表必须基于现有真实文件生成。
3. 所有输出都保存到 `results/` 与 `docs/`。
4. 本任务**不制作 PPT**，只生成：
   - slide-ready 图
   - 可直接插入 PPT 的表格 CSV
   - 一份说明文档
5. 主体内容用中文；文件名、路径、变量名、字段名保持英文原样。
6. 本任务需要同时做两种记录：
   - `docs/presentation_yc_ppo_slide3_fixed_klguard_assets.md`
   - `docs/presentation_yc_ppo_slide3_fixed_klguard_assets.pptx`  
     注意：这里的 PPT 只需要做**任务记录型备份**即可，不需要正式美化成组会最终版本；如果当前环境不方便生成真正 pptx，则在 md 中明确说明未生成原因，并至少完成 md 记录。
7. 备份关键文件到 GitHub（如果当前仓库工作流允许；若不能 push，则在文档中说明原因）。

---

## 2. 允许使用的已有输入
优先使用以下文件（若某文件缺失，可在文档中说明并使用同口径替代）：

### 核心结果
- `docs/yc_ppo_original_seed1_rng2_kl_guard_rescue.md`
- `results/yc_ppo_s1_rng2_klguard_training_metrics.csv`
- `results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv`
- `results/yc_ppo_s1_rng2_control_vs_klguard.csv`
- `results/yc_ppo_s1_rng2_control_vs_klguard_late_update_summary.csv`
- `results/yc_ppo_s1_rng2_klguard_rescue_decision.csv`

### 如需补充背景，可参考
- `docs/yc_ppo_original_seed1_multirng_control_reproducibility.md`
- `docs/yc_ppo_original_seed1_5rng_klguard_paired_validation.md`

---

## 3. 这一页需要生成哪些东西
请生成 **3 类产物**：

### A. 一张主图（必须）
生成一张适合放在第 3 张 PPT 主体位置的图：

**图名建议**：
`PPO known-collapse trajectory: CONTROL vs fixed KL-GUARD`

**推荐图型**：
- 折线图
- x 轴：checkpoint（至少包含 `75K, 80K, 85K, 90K, 95K, 100K`；如果现有结果只能稳定支持其中一部分，则按真实数据画）
- y 轴：`mean yield (kg ha^-1)`
- 两条线：
  - `CONTROL`
  - `KL-GUARD`

**图的目的**：
清楚展示：
1. 这是同一条已知会 collapse 的轨迹（RNG2）；
2. CONTROL 在 100K 落到 low-yield collapse；
3. KL-GUARD 在同一 continuation 下显著更高；
4. 但 KL-GUARD 仍未完全回到正常高产平台（如果数据支持这一点）。

**输出文件**：
- `results/presentation_yc_ppo_slide3_rng2_control_vs_klguard_yield_trajectory.csv`
- `results/presentation_yc_ppo_slide3_rng2_control_vs_klguard_yield_trajectory.png`

---

### B. 一张辅助图（必须）
生成一张辅助图，用来说明：

> **KL-GUARD 的作用方向，确实和“抑制 late-window instability”一致。**

**推荐图型**（二选一，优先第一种）：

#### 方案 1：late-window approx_kl 对比图（优先）
- x 轴：late windows（如 `80-85K`, `85-90K`, `90-95K`, `95-100K`）
- y 轴：`approx_kl`
- 两组：
  - `CONTROL`
  - `KL-GUARD`

如果同一个文件里同时有 mean/median，请优先用**更能稳定表达趋势**的一种，并在文档里说明口径。

**图的目的**：
让人一眼看见：
- 末期 update instability 在 KL-GUARD 下更低；
- 尤其是最关键的 late windows，guard 的方向与“救火”是一致的。

#### 方案 2：late-window instability summary 图
如果 `approx_kl` 字段口径不够统一，也可以改成：
- `CONTROL vs KL-GUARD` 的 late-window instability summary 图
- 但必须在文档里清楚说明字段定义与口径

**输出文件**：
- `results/presentation_yc_ppo_slide3_rng2_late_update_summary.csv`
- `results/presentation_yc_ppo_slide3_rng2_late_update_summary.png`

---

### C. 一张小表（必须）
生成一张适合直接贴到 PPT 里的小表，内容尽量精炼，只保留最关键的信息。

**表名建议**：
`Endpoint comparison at 100K`

**建议字段**：
- `branch`
- `mean_yield_100k`
- `mean_irrigation_100k`
- `mean_n_100k`
- `pfp_n_100k`
- `wp_et_100k`
- `collapse_status`
- `delta_yield_vs_control`

如果个别字段在现有文件中没有，就删掉，但必须保留：
- `branch`
- `mean_yield_100k`
- `collapse_status`
- `delta_yield_vs_control`

**输出文件**：
- `results/presentation_yc_ppo_slide3_rng2_endpoint_table.csv`

---

## 4. 需要整理的 Slide 3 关键数字（必须）
请额外整理一份 key numbers CSV，供我在 PPT 右侧做数字框/结论框。

输出：
- `results/presentation_yc_ppo_slide3_key_numbers.csv`

至少包含以下条目：
1. `control_100k_yield`
2. `klguard_100k_yield`
3. `delta_yield_100k`
4. `control_collapse_status`
5. `klguard_collapse_status`
6. `effective_kl_threshold`
7. `guard_triggered`
8. `guard_not_frozen`
9. `primary_conclusion`

其中 `primary_conclusion` 建议整理成一句简短可直接上 PPT 的话，例如：
- `Fixed KL guard partially rescued a known collapsing trajectory.`

---

## 5. 需要额外生成一份 slide 说明文档（必须）
请生成：

- `docs/presentation_yc_ppo_slide3_fixed_klguard_assets.md`

文档必须包含：

### 5.1 数据来源
明确每个图/表来自哪些原始文件。

### 5.2 每个图表的含义
用通俗中文解释：
- 主图在说明什么
- 辅助图在说明什么
- 小表在说明什么

### 5.3 给 PPT 可直接粘贴的标题与一句话结论
请给出以下内容：

#### 推荐页标题（给我 2 个版本）
例如：
- `第一次干预：固定 KL guard 能部分救回已知坍缩轨迹`
- `Fixed KL guard can partially rescue a known collapsing trajectory`

#### 推荐一句话 takeaway（给我 3 个版本）
要求简洁、适合放页底：
- 中文 2 版
- 中英混合或英文 1 版

#### 推荐口头汇报说法（1 段）
用 3–5 句中文说明我这一页可以怎么讲。

---

## 6. 作图风格要求
1. 图必须适合学术汇报 PPT，清晰、简洁。
2. 不要花哨，不要堆太多元素。
3. 所有单位写清楚。
4. 图题、坐标轴、图例必须完整。
5. 若某个关键数值特别重要（例如 `+2124.202 kg/ha`），可在图中适度标注。
6. 不要擅自改 scientific meaning。
7. 不要把不同口径的数据混在同一张图里。

---

## 7. 质量控制要求
1. 不允许伪造缺失字段。
2. 如果某张图所需字段不足，必须：
   - 在 md 文档中明确说明；
   - 给出替代方案；
   - 仍尽量产出一个最接近需求的 slide-ready 版本。
3. 所有生成的 CSV 必须能回溯到原始结果。
4. 文档中要明确写出：
   - 本任务是否有任何数据缺失；
   - 是否存在口径限制；
   - 是否影响本页核心结论。

---

## 8. 最终交付清单
完成后请明确列出以下文件是否已生成：

### results/
- `presentation_yc_ppo_slide3_rng2_control_vs_klguard_yield_trajectory.csv`
- `presentation_yc_ppo_slide3_rng2_control_vs_klguard_yield_trajectory.png`
- `presentation_yc_ppo_slide3_rng2_late_update_summary.csv`
- `presentation_yc_ppo_slide3_rng2_late_update_summary.png`
- `presentation_yc_ppo_slide3_rng2_endpoint_table.csv`
- `presentation_yc_ppo_slide3_key_numbers.csv`

### docs/
- `presentation_yc_ppo_slide3_fixed_klguard_assets.md`
- `presentation_yc_ppo_slide3_fixed_klguard_assets.pptx`（若无法生成，请说明原因）

---

## 9. 成功标准
如果以下条件满足，则本任务视为完成：
1. 至少生成 2 张 slide-ready 图；
2. 至少生成 1 张可直接贴 PPT 的小表 CSV；
3. 生成 1 份 key numbers CSV；
4. 生成 1 份解释文档；
5. 所有内容都基于既有真实结果；
6. 不进行任何新训练或新实验。

请开始执行。