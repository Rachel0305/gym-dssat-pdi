# 089_00 FQ 2018 修正后的论文口径十年汇总执行 prompt

## 目标

将 FQ 站点 2014--2023 的既有结果整理为一份新的、可用于论文的十年汇总，并用 088 任务修正后的 FQ2018 结果替换旧的 2018 损坏天气记录。

## 固定口径

1. 只保留四个 native-DSSAT 基线：`null`、`recorded_farmer_template`、`dssat_auto`（DSSAT 原生自动灌溉）和 `official_extension_expert`，以及 PPO 100K。
2. 禁止纳入 `dssat_auto_external_n`；不重新训练、不改变奖励函数、不改变动作空间。
3. 2014--2017、2019--2023 沿用既有 051 结果；仅替换 2018 年四个基线和 PPO 100K。
4. 2018 修正版来自 `benchmark_results/088_00_fq2018_input_quality_correction/`，原始天气文件不修改，旧的 051 输出不覆盖。
5. 重新计算十年均值、PPO 相对四个基线的逐年产量/WP_ET/PFP_N 严格胜场数，并同时输出 2018 修正前后差异。
6. `PFP_N` 仅在氮投入非零且指标存在时比较；不得从零氮情景推断 PFP_N。

## 输入

- `benchmark_results/051_02_fqa_originIC_four_baselines_static_level1/evaluation/051_02_baseline_summary.csv`
- `benchmark_results/051_03_fqa_originIC_051_00_fqa_originIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/051_03_fqa_five_scenario_season_summary.csv`
- `benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/evaluation/051_02_baseline_summary.csv`
- `benchmark_results/088_00_fq2018_input_quality_correction/ppo_replay_corrected2018_rerun2/088_00_ppo_corrected2018_summary.csv`
- `benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json`

## 输出与验收

输出根目录：`benchmark_results/089_00_fq2018_corrected_ten_year_paper_summary/`。

必须生成：

- `tables/089_00_fqa_native_auto_corrected_season_summary_10y.csv`：50 行（10 年 × 5 情景），且不含 `dssat_auto_external_n`；
- `tables/089_00_fqa_native_auto_corrected_2018_replacement.csv`：旧/修正后的 2018 指标及差值；
- `tables/089_00_fqa_native_auto_corrected_site_means.csv`：各情景十年均值及有效样本数；
- `tables/089_00_fqa_native_auto_corrected_ppo_yearly_comparison.csv`：PPO 每年相对四个基线最佳值的三项指标比较；
- `tables/089_00_fqa_native_auto_corrected_ppo_metric_comparison.csv`：三项指标的胜场汇总；
- `089_00_result.json` 和 `089_00_manifest.json`：输入哈希、替换记录、行数、验收状态。

若任何输入缺失、2018 替换值不一致、行数不是 50、或出现 external-N 情景，应立即停止并报告，不放宽条件。

