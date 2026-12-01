# 004_07_01：YC 004_05 全部 PPO seed 固定模型逐验证年比较

## 目的

补全 004_07 seed 3 专项评估中遗漏的其他已训练模型。对 004_05 Random-weather PPO 的 8 个已训练 seed（0–7），**每个 seed 单独视为一个固定模型**，用该 seed 在全部 2014–2023 验证年上的既有 evaluation 结果分别与同年四基准比较。

不得逐年选择不同 seed 拼成一个策略。分析问题是：哪个固定 PPO 模型在更多年份、更多指标上兼有较好产量/效率与较低水氮投入？

## 约束

- 只读复用 004_05 正式 episode、管理 summary/事件及 055_03 四基准结果。
- 不训练、不重跑 DSSAT、不运行 WGEN、不改 PPO/reward/action/mask/约束、不修改基准。
- 不覆盖 004_07 的 seed 3 报告、任何已存在的脚本或输出。
- 所有 8 个 seed 必须都保留；不能因为某个结果不好而删除或只报告少数 seed。
- 055_03 common reward 使用基准 season summary 正式 `unified_reward`；PPO common reward 根据 exact episode 值用 `0.158*yield - 1.1*irrigation - 1.58*N` 计算。canonical PPO reward 单列，禁止与 common reward 混排。
- N=0 时 `PFP_N` 记 N/A；PPO 没有精确 ETCP replay 时 `WP_ET` 记 N/A，不得估算。
- 所有结论注明：这些验证结果已用于 seed 筛选，按表现再挑 seed 会产生选择偏差，只能作探索性候选筛查，不能称独立验证。

## 数据源

1. `results/yc_random_weather_ppo/004_05/all_evaluation_episode_level_0_7.csv`，筛 `RANDOM_WEATHER_WGEN` 与 observed 2014–2023，每个 PPO seed 应有十行。
2. `benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/055_03_yca_five_scenario_season_summary.csv`，筛 YC 四基准。
3. 若有完整 seed-specific management summary，读取并用于核对年度灌溉、N、动作天数。

## 输出

新增分析脚本以及以下新文件：

- `results/yc_random_weather_ppo/004_05_review_figures/all_seed_fixed_model_assessment/seed_year_comparison.csv`（8 seed × 10 年）
- `results/yc_random_weather_ppo/004_05_review_figures/all_seed_fixed_model_assessment/five_scenario_long.csv`（每年四基准加八个 PPO 模型，共 120 行；该表是扩展对照，不是单一五情景图）
- `results/yc_random_weather_ppo/004_05_review_figures/all_seed_fixed_model_assessment/seed_profile_summary.csv`（8 个固定模型汇总）
- `docs/yc_random_weather_004_05_all_seed_fixed_model_assessment.md`

对每一个 seed-year 计算：yield、灌溉、N、PFP_N、WP_ET、canonical reward、055_03 common reward；在同年五情景中给可比指标排名；按 yield/max、common reward/max、irrigation/min、N/min 计算部分 Pareto 状态。另列出 yield 与 PFP_N 的逐年排名。明确 WP_ET 缺失影响。

每个固定 seed 汇总：十年 mean yield、资源投入、PFP_N、canonical/common reward、逐年 yield 第一次数、PFP_N 第一次数、common reward 第一次数、部分 Pareto 年数、超过当年最佳基准 yield 年数、相对年度最高基准 yield 的平均/最差差值。不得把 reward 导出为唯一 seed 筛选标准。

报告需指出：

1. 是否已有某个固定 seed 在全年结果上呈现值得继续验证的综合权衡。
2. seed 3 相较其他 seed 的实际位置，为什么只看 seed 3 不够。
3. 哪些 seed 更偏高产、低投入、高效率或高 common reward；明确相应代价。
4. 是否有 seed 在可比维度全面优于其他情景；若没有，说明权衡。
5. 下一步仅建议最低算力的核验步骤；本任务不自动触发 replay/训练。

完成后验证 8×10=80 PPO 观测 episode、每年对照完整、所有输出无 seed 丢失；记录命令、检查结果以及未 commit/push 状态。
