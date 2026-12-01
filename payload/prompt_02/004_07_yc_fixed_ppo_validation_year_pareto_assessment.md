# 004_07：YC 固定 PPO 模型逐验证年五情景指标与 Pareto 审计

## 目标

以此前已选定的 YC Random-weather PPO `seed 3` 为唯一 PPO 候选模型，固定模型参数，将其在 2014–2023 每一个验证年上的正式结果逐年与四个基准情景比较：

- Null
- DSSAT auto + external N
- Official extension expert
- Recorded farmer template

本任务不是逐年更换 PPO seed，也不是将不同 seed 的年度冠军拼接成一个模型。当前 PPO seed 3 已有十年验证结果，本轮优先只读复用，不重训、不重新运行 DSSAT。

## 范围与保护要求

- 只在 YC/YCA lowIC 范围内工作。
- 不修改 PPO、奖励函数、动作空间、约束、DSSAT、天气或基准情景。
- 不启动训练、WGEN、DSSAT replay 或大内存步骤。
- 不覆盖现有结果、图、模型、脚本；所有新增文件使用新文件名。
- 不从 yield、biomass、灌溉量等推算 `WP_ET`。PPO 缺乏精确 ETCP replay 时必须标记缺失，并说明完整 Pareto 判定受限。
- PPO canonical reward 与 055_03 五情景比较公式不是同一口径。跨五情景 common reward 优先使用 055_03 基准正式 `unified_reward`；对 PPO 按 `0.158*yield - 1.1*irrigation - 1.58*nitrogen` 计算，并核对公式与基准正式值的差异（基准字段有舍入）。另列 PPO canonical reward，不混排。
- 明确 seed 3 是此前用 observed 与 heldout WGEN canonical reward 等权平均进行的事后筛选，结果属于描述性评估，有模型选择偏差，不是独立确认性证据。

## 必须读取的数据

1. `results/yc_random_weather_ppo/004_05/all_evaluation_episode_level_0_7.csv`
   - 取 `training_regime=RANDOM_WEATHER_WGEN`、`ppo_seed=3`、`evaluation_weather_type=observed_weather` 的 2014–2023 episode。
2. `benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/055_03_yca_five_scenario_season_summary.csv`
   - 取同站点同年份四个指定基准。
3. `results/yc_random_weather_ppo/004_05_review_figures/055_03_five_scenario/best_seed_seed3/seed3_observed_management_events.csv`
   - 用于管理行为汇总；若 episode 已有一致完整的管理计数，可交叉核对。
4. `results/yc_random_weather_ppo/004_05_review_figures/055_03_five_scenario/best_seed_seed3/seed3_diagnostic_manifest.json`
   - 核对 seed 选择规则、数据来源和 `WP_ET` 可用性。

## 分析与输出

生成新的可复核分析脚本，并输出：

- `results/yc_random_weather_ppo/004_05_review_figures/055_03_five_scenario/best_seed_seed3/seed3_fixed_validation_year_comparison.csv`
- `docs/yc_random_weather_seed3_fixed_validation_year_assessment.md`

CSV 每年包含五个情景的：yield、total irrigation、total N、PFP_N、WP_ET、055_03 common reward、各完整 common metric 的名次及 Pareto 状态；PPO 另列 canonical reward 和动作日数。对 N=0 的情景，PFP_N 记为 N/A。`WP_ET` 缺失必须如实保留空值。

逐年 Pareto 判定采用五情景都具备的完整共享指标：maximize yield、maximize common reward、minimize irrigation、minimize N。列出每年非支配情景，并说明这是不含 WP_ET/PFP_N 的**部分 Pareto 前沿**，不能冒称完整农业效率前沿。

报告必须回答：

1. 同一个 seed 3 是否完成 2014–2023 全部年度评估。
2. seed 3 每年在 yield、灌溉、N、PFP_N、WP_ET、common reward 上相对四基准如何；其中 `WP_ET` 若缺 PPO 值须说明。
3. PPO 有多少年份在每个可比指标上排名第一/进入非支配前沿；总体上是否被某一个基准全面支配。
4. 各年 PPO 相对当年最高 yield 基准的产量差，以及相对专家/农户基准的水氮差。
5. 管理策略是否随年变化，还是呈固定灌溉/少数 N 档位；用动作次数、灌溉总量和施氮总量支撑。
6. 结论必须区分“单一已训练模型在十年验证表现”与“事后选中的 seed”；不得称 seed 3 为已确认胜出。
7. 给出低算力下一步建议；不得自动启动新训练。

完成后记录脚本运行命令、数据质量检查、输出路径；不得 git commit 或 push。
