# 045_00 SYA lowIC 042_15 冻结候选全年验证五情景日过程图记录

## 结论先说

- 本任务没有训练、没有改 reward、没有改 DSSAT 输入、没有重新选择 checkpoint。
- 本任务只把当前阶段性冻结候选 `042_11 binary-timing MaskablePPO ckpt25k` 在 2014--2023 全部验证年份上画成五情景日过程图。
- 图形样式复用既有八面板五情景图：天气、土壤水、WSPD、NSTD、灌溉、施肥、grain/biomass、统一累计 reward。
- 累计 reward 使用绘图统一口径，只用于情景间可视化对照，不代表重新训练信号。

## 运行对象

- 输入根目录：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- PPO 评估表：`benchmark_results/042_11_sya_lowIC_binary_timing_training_length_curve/evaluation/042_11_checkpoint_validation_summary.csv`
- checkpoint：`25000`
- 验证年份：`2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023`

## PPO 终值摘要

| year | final_grain_kg_ha | final_biomass_kg_ha | rain_total_mm | irrigation_event_total_mm | nitrogen_event_total_kg_ha | max_water_stress_wspd | max_nitrogen_stress_nstd | WP_ET_kg_m3 | PFP_N_kg_kg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014 | 10322.1619 | 18170.0562 | 320.5 | 225.0 | 240.0 | 0.6943 | 0.0122 |  | 43.009007771809905 |
| 2015 | 10932.5916 | 18101.7822 | 420.1 | 225.0 | 240.0 | 0.0 | 0.0122 |  | 45.552464803059905 |
| 2016 | 7873.6041 | 14903.1384 | 653.6 | 225.0 | 240.0 | 0.0 | 0.0152 |  | 32.80668385823567 |
| 2017 | 8916.944 | 14370.7056 | 267.2 | 225.0 | 240.0 | 0.9234 | 0.0144 |  | 37.15393320719401 |
| 2018 | 8246.4575 | 15066.5967 | 465.2 | 225.0 | 240.0 | 0.0 | 0.017 |  | 34.36023966471354 |
| 2019 | 10417.5671 | 18074.0503 | 587.2 | 225.0 | 240.0 | 0.0 | 0.013 |  | 43.406529744466155 |
| 2020 | 9997.1112 | 18124.7424 | 533.1 | 225.0 | 240.0 | 0.0 | 0.0162 |  | 41.65463002522787 |
| 2021 | 10055.9906 | 16340.3491 | 520.2 | 225.0 | 240.0 | 0.0 | 0.0136 |  | 41.89996083577474 |
| 2022 | 11194.1504 | 16483.1213 | 672.7 | 225.0 | 240.0 | 0.0 | 0.0125 |  | 46.642293294270836 |
| 2023 | 11141.8567 | 18662.2583 | 497.9 | 225.0 | 240.0 | 0.3645 | 0.016 |  | 46.424402872721345 |

## PPO 管理事件

| requested_year | scenario | dap | irrigation_executed_mm | nitrogen_executed_kg_ha |
| --- | --- | --- | --- | --- |
| 2014 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2014 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2014 | rl_candidate | 51.0 | 45.0 | 0.0 |
| 2014 | rl_candidate | 52.0 | 0.0 | 80.0 |
| 2014 | rl_candidate | 58.0 | 45.0 | 0.0 |
| 2014 | rl_candidate | 59.0 | 0.0 | 80.0 |
| 2014 | rl_candidate | 65.0 | 45.0 | 0.0 |
| 2014 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2015 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2015 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2015 | rl_candidate | 49.0 | 45.0 | 0.0 |
| 2015 | rl_candidate | 50.0 | 0.0 | 80.0 |
| 2015 | rl_candidate | 56.0 | 45.0 | 0.0 |
| 2015 | rl_candidate | 57.0 | 0.0 | 80.0 |
| 2015 | rl_candidate | 63.0 | 45.0 | 0.0 |
| 2015 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2016 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2016 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2016 | rl_candidate | 52.0 | 45.0 | 0.0 |
| 2016 | rl_candidate | 53.0 | 0.0 | 80.0 |
| 2016 | rl_candidate | 59.0 | 45.0 | 0.0 |
| 2016 | rl_candidate | 60.0 | 0.0 | 80.0 |
| 2016 | rl_candidate | 66.0 | 45.0 | 0.0 |
| 2016 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2017 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2017 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2017 | rl_candidate | 63.0 | 45.0 | 0.0 |
| 2017 | rl_candidate | 64.0 | 0.0 | 80.0 |
| 2017 | rl_candidate | 70.0 | 45.0 | 0.0 |
| 2017 | rl_candidate | 71.0 | 0.0 | 80.0 |
| 2017 | rl_candidate | 77.0 | 45.0 | 0.0 |
| 2017 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2018 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2018 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2018 | rl_candidate | 48.0 | 45.0 | 0.0 |
| 2018 | rl_candidate | 49.0 | 0.0 | 80.0 |
| 2018 | rl_candidate | 55.0 | 45.0 | 0.0 |
| 2018 | rl_candidate | 56.0 | 0.0 | 80.0 |
| 2018 | rl_candidate | 62.0 | 45.0 | 0.0 |
| 2018 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2019 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2019 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2019 | rl_candidate | 49.0 | 45.0 | 0.0 |
| 2019 | rl_candidate | 50.0 | 0.0 | 80.0 |
| 2019 | rl_candidate | 56.0 | 45.0 | 0.0 |
| 2019 | rl_candidate | 57.0 | 0.0 | 80.0 |
| 2019 | rl_candidate | 63.0 | 45.0 | 0.0 |
| 2019 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2020 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2020 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2020 | rl_candidate | 55.0 | 45.0 | 0.0 |
| 2020 | rl_candidate | 56.0 | 0.0 | 80.0 |
| 2020 | rl_candidate | 62.0 | 45.0 | 0.0 |
| 2020 | rl_candidate | 63.0 | 0.0 | 80.0 |
| 2020 | rl_candidate | 69.0 | 45.0 | 0.0 |
| 2020 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2021 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2021 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2021 | rl_candidate | 55.0 | 45.0 | 0.0 |
| 2021 | rl_candidate | 56.0 | 0.0 | 80.0 |
| 2021 | rl_candidate | 62.0 | 45.0 | 0.0 |
| 2021 | rl_candidate | 63.0 | 0.0 | 80.0 |
| 2021 | rl_candidate | 69.0 | 45.0 | 0.0 |
| 2021 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2022 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2022 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2022 | rl_candidate | 55.0 | 45.0 | 0.0 |
| 2022 | rl_candidate | 56.0 | 0.0 | 80.0 |
| 2022 | rl_candidate | 62.0 | 45.0 | 0.0 |
| 2022 | rl_candidate | 63.0 | 0.0 | 80.0 |
| 2022 | rl_candidate | 69.0 | 45.0 | 0.0 |
| 2022 | rl_candidate | 91.0 | 45.0 | 0.0 |
| 2023 | rl_candidate | 1.0 | 45.0 | 0.0 |
| 2023 | rl_candidate | 2.0 | 0.0 | 80.0 |
| 2023 | rl_candidate | 53.0 | 45.0 | 0.0 |
| 2023 | rl_candidate | 54.0 | 0.0 | 80.0 |
| 2023 | rl_candidate | 60.0 | 45.0 | 0.0 |
| 2023 | rl_candidate | 61.0 | 0.0 | 80.0 |
| 2023 | rl_candidate | 67.0 | 45.0 | 0.0 |
| 2023 | rl_candidate | 91.0 | 45.0 | 0.0 |

## PPO 相对四基线最高值的指标差值

| station_code | site | year | ppo_yield | four_max_yield | four_max_yield_scenario | gap_yield_vs_four_max | win_yield_vs_four_max | ppo_wp_et | four_max_wp_et | four_max_wp_et_scenario | gap_wp_et_vs_four_max | win_wp_et_vs_four_max | ppo_pfp_n | four_max_pfp_n | four_max_pfp_n_scenario | gap_pfp_n_vs_four_max | win_pfp_n_vs_four_max | any_metric_win_four | ppo_irrigation | ppo_nitrogen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 2014 | 10322.1619 | 10840.3467 | official_extension_expert | -518.1848 | False | 2.16 | 2.15 | official_extension_expert | 0.01 | True | 43.0 | 36.5 | official_extension_expert | 6.5 | True | True | 225.0 | 240.0 |
| SYA | SY | 2015 | 10932.5916 | 10857.8674 | official_extension_expert | 74.7241 | True | 2.36 | 2.27 | official_extension_expert | 0.09 | True | 45.6 | 36.6 | official_extension_expert | 9.0 | True | True | 225.0 | 240.0 |
| SYA | SY | 2016 | 7873.6041 | 7871.7786 | official_extension_expert | 1.8256 | True | 1.72 | 1.63 | official_extension_expert | 0.09 | True | 32.8 | 26.5 | official_extension_expert | 6.3 | True | True | 225.0 | 240.0 |
| SYA | SY | 2017 | 8916.944 | 10896.0376 | official_extension_expert | -1979.0936 | False | 2.55 | 2.45 | official_extension_expert | 0.1 | True | 37.2 | 36.7 | official_extension_expert | 0.5 | True | True | 225.0 | 240.0 |
| SYA | SY | 2018 | 8246.4575 | 8094.176 | official_extension_expert | 152.2815 | True | 1.85 | 1.8 | official_extension_expert | 0.05 | True | 34.4 | 27.3 | official_extension_expert | 7.1 | True | True | 225.0 | 240.0 |
| SYA | SY | 2019 | 10417.5671 | 10364.5337 | official_extension_expert | 53.0334 | True | 2.2 | 2.12 | official_extension_expert | 0.08 | True | 43.4 | 34.9 | official_extension_expert | 8.5 | True | True | 225.0 | 240.0 |
| SYA | SY | 2020 | 9997.1112 | 9870.6927 | official_extension_expert | 126.4185 | True | 2.13 | 2.1 | official_extension_expert | 0.03 | True | 41.7 | 33.2 | official_extension_expert | 8.5 | True | True | 225.0 | 240.0 |
| SYA | SY | 2021 | 10055.9906 | 10079.975 | official_extension_expert | -23.9844 | False | 2.19 | 2.14 | official_extension_expert | 0.05 | True | 41.9 | 33.9 | official_extension_expert | 8.0 | True | True | 225.0 | 240.0 |
| SYA | SY | 2022 | 11194.1504 | 10922.4487 | official_extension_expert | 271.7017 | True | 2.5 | 2.53 | recorded_farmer_template | -0.03 | False | 46.6 | 36.8 | official_extension_expert | 9.8 | True | True | 225.0 | 240.0 |
| SYA | SY | 2023 | 11141.8567 | 10936.7651 | official_extension_expert | 205.0916 | True | 2.37 | 2.27 | official_extension_expert | 0.1 | True | 46.4 | 36.8 | official_extension_expert | 9.6 | True | True | 225.0 | 240.0 |

## 失败记录

无记录。

## 输出文件

- 全年日值表：`benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/tables/045_00_sya_2014_2023_lowIC_04215_binary_timing_ckpt25k_five_scenario_daily.csv`
- 五情景总结表：`benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/tables/045_00_sya_2014_2023_lowIC_04215_binary_timing_ckpt25k_five_scenario_summary.csv`
- PPO 管理事件表：`benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/tables/045_00_sya_2014_2023_lowIC_04215_binary_timing_ckpt25k_ppo_management_events.csv`
- 五情景指标总览表：`benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/tables/045_00_sya_lowIC_04215_binary_timing_ckpt25k_five_scenario_metric_summary.csv`
- PPO vs 四基线最高值差值表：`benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/tables/045_00_sya_lowIC_04215_binary_timing_ckpt25k_metric_gaps_vs_four_max.csv`
- 失败记录：`benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/tables/040_30_failures.csv`

## 图件

- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2014_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2015_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2016_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2017_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2018_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2019_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2020_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2021_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2022_five_scenario_daily.png`
- `benchmark_results/045_00_sya_lowIC_04215_frozen_candidate_all_validation_daily_plots/figures/045_00_lowIC_04215_binary_timing_ckpt25k_sy2023_five_scenario_daily.png`

## 汇报边界

这批图可以用于汇报：SY 站点已经得到一个阶段性可用、指标表现良好、措施基本可解释的自由时序 PPO 候选策略。
但仍需说明：它不是最终完美策略，仍有模板成分；后续任务应转向其他站点复用流程，或专门增强天气响应性。
