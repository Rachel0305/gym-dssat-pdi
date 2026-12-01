# Codex 任务：组会第一页数据整理 —— YC PPO 6-run historical checkpoint trajectories
## 目的：生成“PPO 已经学到高产策略，但继续训练后可能丢失”的展示用数据表
## 只整理已有结果，不训练、不重跑、不修改任何 PPO/DSSAT 代码

# 0. 第一页要表达的唯一核心信息

组会第一页主图计划画：

> Original + Augmented 共 6 条 PPO historical runs
> 横轴：25K / 50K / 75K / 100K
> 纵轴：held-out validation mean yield (kg/ha)

希望一眼看出：

> 很多 run 在中间 checkpoint 已经达到约 8200 kg/ha，
> 但部分 run 在继续训练后又掉到 7000 / 6000 / 5300 左右。

因此本任务只做“展示数据整理”，不做新实验。

# 1. 需要纳入的 6 条历史 PPO run

必须整理：

## Original
- Original seed0
- Original seed1
- Original seed2

## Augmented
- Augmented seed0
- Augmented seed1
- Augmented seed2

优先从项目中已有的正式 deterministic held-out validation / checkpoint metrics 读取，
不要重新训练。

如果同一 run 有多个重复结果文件：

1. 优先使用正式 benchmark / 已在前面诊断中采用的 checkpoint validation；
2. 记录 source file/path；
3. 不要自行平均不同版本；
4. 若发现数值冲突，停止并列出冲突来源，不要擅自选。

# 2. 固定 checkpoints

主展示只保留：

- 25K
- 50K
- 75K
- 100K

每个 run 每个 checkpoint 提取：

- mean_yield_kg_ha
- mean_I_mm
- mean_N_kg_ha

validation domain 必须与此前 YC PPO 正式比较一致：
- held-out deterministic masked validation
- 2014–2023

若某 run 某 checkpoint 缺失，写 `NA` 并说明，不得插值。

# 3. 生成主图用 long-format CSV

输出：

`results/presentation_yc_ppo_6run_checkpoint_trajectories.csv`

列必须至少包含：

- variant
  - `Original`
  - `Augmented`
- seed
  - 0 / 1 / 2
- run_label
  - `Original_s0`
  - `Original_s1`
  - `Original_s2`
  - `Augmented_s0`
  - `Augmented_s1`
  - `Augmented_s2`
- checkpoint_k
  - 25 / 50 / 75 / 100
- checkpoint_step
- mean_yield_kg_ha
- mean_I_mm
- mean_N_kg_ha
- source_file
- validation_years
- validation_status

最终应为：

`6 runs × 4 checkpoints = 24 rows`

如果不是 24 rows，必须解释原因。

# 4. 高产策略 / learned-then-lost 分类

为了避免“≈8200”过于主观，本次展示冻结一个简单描述性阈值：

`HIGH_YIELD_THRESHOLD = 8000 kg/ha`

注意：
- 这是组会展示用描述性阈值；
- 不是新的科学 collapse 判据；
- 不替代前面正式实验中的 collapse / retained 定义。

对每个 run 计算：

- best_checkpoint_k
- best_yield_kg_ha
- final_100k_yield_kg_ha
- ever_high_yield
  - `best_yield >= 8000`
- final_high_yield
  - `100K yield >= 8000`
- learned_then_lost
  - `ever_high_yield=True AND final_high_yield=False`
- never_reached_high
  - `ever_high_yield=False`
- retained_high
  - `ever_high_yield=True AND final_high_yield=True`
- drop_best_to_100k_kg_ha

输出：

`results/presentation_yc_ppo_6run_run_summary.csv`

应为 6 rows。

# 5. 第一页右侧“小数字框”数据

生成：

`results/presentation_yc_ppo_6run_slide1_key_numbers.csv`

至少包含以下项目：

- total_runs
- runs_ever_high_yield
- runs_retained_high_at_100k
- runs_learned_then_lost
- runs_never_reached_high
- min_100k_yield
- max_100k_yield
- mean_100k_yield_original
- mean_100k_yield_augmented

另外提取正式 Expert baseline：

- expert_mean_yield_kg_ha
- expert_mean_I_mm
- expert_mean_N_kg_ha
- expert_source_file

不要手填 expert≈8200。
必须从已有正式 expert validation / baseline 文件中读取真实值。

# 6. 为后续 dumbbell / slope 图准备 best-vs-final 表

虽然第一页暂时只画 checkpoint trajectory，
顺便生成以后可直接画 “Best checkpoint → 100K” 的表：

`results/presentation_yc_ppo_6run_best_vs_final.csv`

每个 run 一行：

- run_label
- variant
- seed
- best_checkpoint_k
- best_yield_kg_ha
- final_100k_yield_kg_ha
- drop_best_to_100k_kg_ha
- retention_class
  - `RETAINED_HIGH`
  - `LEARNED_THEN_LOST`
  - `NEVER_REACHED_HIGH`

# 7. 数值审计

请把最终 6 条 trajectory 以 Markdown 表打印到报告中：

| run | 25K | 50K | 75K | 100K | best | class |
|---|---:|---:|---:|---:|---:|---|

并检查是否与此前项目中已使用的历史结果一致。

已知旧分析中大致应看到以下“形状”，仅用于 sanity check，不得用来覆盖真实文件：

- Augmented s0：后期仍接近 8200
- Augmented s1：从未稳定进入约 8200 高产区
- Augmented s2：曾到约 8200，后期掉到约 7000
- Original s0：曾到约 8200，100K 掉到约 6070
- Original s1：曾到约 8200，100K 掉到约 5350
- Original s2：后期仍维持约 8200

如果正式文件与这个形状不一致：
- 以正式文件为准；
- 明确报告差异；
- 不要静默修正。

# 8. 输出一个展示用简短报告

生成：

`docs/presentation_yc_ppo_slide1_data_audit.md`

报告必须回答：

1. 6 条 run 是否都找到正式 25/50/75/100K held-out validation？
2. 主 trajectory CSV 是否完整 24 rows？
3. 每条 run 的 25K/50K/75K/100K yield 分别是多少？
4. 有多少 run 曾达到 `>=8000 kg/ha`？
5. 有多少 run 到 100K 仍 `>=8000 kg/ha`？
6. 有多少 run 属于 `LEARNED_THEN_LOST`？
7. 100K yield 的 min / max 是多少？
8. Expert baseline 的正式 yield / I / N 是多少？
9. 是否存在来源冲突或缺失？
10. 第一页主图应该使用哪个 CSV？

# 9. 禁止事项

本任务禁止：

- 训练 PPO
- 重新 validation（若已有正式结果足够）
- 重跑 DSSAT
- 改任何 scientific input
- 改 threshold
- 做新的机制分析
- 自动生成 PPT
- 自动画图
- 自动改历史结果

本任务只负责：

> **把组会第一页需要的历史数据整理成干净、可直接画图的表格。**

最终状态：

`YC_PPO_SLIDE1_PRESENTATION_DATA_READY`
