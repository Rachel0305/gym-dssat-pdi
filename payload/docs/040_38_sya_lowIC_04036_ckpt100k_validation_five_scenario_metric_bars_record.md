# 040_38 SYA lowIC 040_36 checkpoint100k 验证年份五情景指标柱状图记录

## 结论先说

- 验证年份：10 年（2014–2023）。
- PPO 至少一项指标超过四基线最高值：10 / 10 年。
- 产量超过四基线最高值：2 / 10 年。
- WP_ET 超过四基线最高值：2 / 10 年。
- PFP_N 超过四基线最高值：10 / 10 年。
- 本任务不训练；PPO 指标由 040_36 checkpoint100000 动作序列固定重放 DSSAT 后从 Summary.OUT 补齐。

## 指标差距表

| station_code | site | year | ppo_yield | four_max_yield | four_max_yield_scenario | gap_yield_vs_four_max | win_yield_vs_four_max | ppo_wp_et | four_max_wp_et | four_max_wp_et_scenario | gap_wp_et_vs_four_max | win_wp_et_vs_four_max | ppo_pfp_n | four_max_pfp_n | four_max_pfp_n_scenario | gap_pfp_n_vs_four_max | win_pfp_n_vs_four_max | any_metric_win_four | ppo_irrigation | ppo_nitrogen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 2014 | 10355.1257 | 10840.3467 | official_extension_expert | -485.2209 | False | 2.09 | 2.15 | official_extension_expert | -0.06 | False | 43.1 | 36.5 | official_extension_expert | 6.6 | True | True | 240.0 | 240.0 |
| SYA | SY | 2015 | 10176.2659 | 10857.8674 | official_extension_expert | -681.6016 | False | 2.1 | 2.27 | official_extension_expert | -0.17 | False | 50.9 | 36.6 | official_extension_expert | 14.3 | True | True | 225.0 | 200.0 |
| SYA | SY | 2016 | 7822.4304 | 7871.7786 | official_extension_expert | -49.3481 | False | 1.62 | 1.63 | official_extension_expert | -0.01 | False | 39.1 | 26.5 | official_extension_expert | 12.6 | True | True | 225.0 | 200.0 |
| SYA | SY | 2017 | 8710.9723 | 10896.0376 | official_extension_expert | -2185.0653 | False | 2.12 | 2.45 | official_extension_expert | -0.33 | False | 43.6 | 36.7 | official_extension_expert | 6.9 | True | True | 225.0 | 200.0 |
| SYA | SY | 2018 | 8259.0167 | 8094.176 | official_extension_expert | 164.8407 | True | 1.8 | 1.8 | official_extension_expert | 0.0 | False | 41.3 | 27.3 | official_extension_expert | 14.0 | True | True | 225.0 | 200.0 |
| SYA | SY | 2019 | 10222.5055 | 10364.5337 | official_extension_expert | -142.0282 | False | 2.12 | 2.12 | official_extension_expert | 0.0 | False | 51.1 | 34.9 | official_extension_expert | 16.2 | True | True | 225.0 | 200.0 |
| SYA | SY | 2020 | 10101.6315 | 9870.6927 | official_extension_expert | 230.9387 | True | 2.16 | 2.1 | official_extension_expert | 0.06 | True | 42.1 | 33.2 | official_extension_expert | 8.9 | True | True | 240.0 | 240.0 |
| SYA | SY | 2021 | 10054.5258 | 10079.975 | official_extension_expert | -25.4492 | False | 2.16 | 2.14 | official_extension_expert | 0.02 | True | 50.3 | 33.9 | official_extension_expert | 16.4 | True | True | 225.0 | 200.0 |
| SYA | SY | 2022 | 10395.5334 | 10922.4487 | official_extension_expert | -526.9153 | False | 2.3 | 2.53 | recorded_farmer_template | -0.23 | False | 52.0 | 36.8 | official_extension_expert | 15.2 | True | True | 225.0 | 200.0 |
| SYA | SY | 2023 | 10713.8049 | 10936.7651 | official_extension_expert | -222.9602 | False | 2.15 | 2.27 | official_extension_expert | -0.12 | False | 53.6 | 36.8 | official_extension_expert | 16.8 | True | True | 225.0 | 200.0 |

## 五情景终值表

| year | scenario | grain_yield_kg_ha | WP_ET_kg_m3 | PFP_N_kg_kg | actual_irrigation_mm | actual_nitrogen_kg_ha | source_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2014 | null | 1572.7153 | 0.53 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2014 | recorded_farmer_template | 3324.2075 | 1.09 | 5.7 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2014 | dssat_auto | 2820.1126 | 0.63 |  | 230.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2014 | official_extension_expert | 10840.3467 | 2.15 | 36.5 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2014 | rl_candidate | 10355.1257 | 2.09 | 43.1 | 240.0 | 240.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2015 | null | 1432.6886 | 0.48 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2015 | recorded_farmer_template | 4080.3482 | 1.2 | 7.0 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2015 | dssat_auto | 2787.0963 | 0.66 |  | 162.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2015 | official_extension_expert | 10857.8674 | 2.27 | 36.6 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2015 | rl_candidate | 10176.2659 | 2.1 | 50.9 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2016 | null | 1402.7704 | 0.4 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2016 | recorded_farmer_template | 5535.8435 | 1.37 | 9.4 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2016 | dssat_auto | 2602.3975 | 0.61 |  | 126.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2016 | official_extension_expert | 7871.7786 | 1.63 | 26.5 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2016 | rl_candidate | 7822.4304 | 1.62 | 39.1 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2017 | null | 0.0 | 0.0 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2017 | recorded_farmer_template | 0.0 | 0.0 |  | 0.0 | 242.0 | generated_040_21_lowIC_four_baseline |
| 2017 | dssat_auto | 2639.7546 | 0.66 |  | 273.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2017 | official_extension_expert | 10896.0376 | 2.45 | 36.7 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2017 | rl_candidate | 8710.9723 | 2.12 | 43.6 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2018 | null | 1539.5903 | 0.52 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2018 | recorded_farmer_template | 4907.3325 | 1.53 | 8.4 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2018 | dssat_auto | 2407.1362 | 0.62 |  | 128.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2018 | official_extension_expert | 8094.176 | 1.8 | 27.3 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2018 | rl_candidate | 8259.0167 | 1.8 | 41.3 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2019 | null | 0.0 | 0.0 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2019 | recorded_farmer_template | 0.0 | 0.0 |  | 0.0 | 242.0 | generated_040_21_lowIC_four_baseline |
| 2019 | dssat_auto | 2399.4113 | 0.54 |  | 198.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2019 | official_extension_expert | 10364.5337 | 2.12 | 34.9 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2019 | rl_candidate | 10222.5055 | 2.12 | 51.1 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2020 | null | 1286.805 | 0.49 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2020 | recorded_farmer_template | 2567.6343 | 0.95 | 4.4 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2020 | dssat_auto | 3246.402 | 0.72 |  | 232.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2020 | official_extension_expert | 9870.6927 | 2.1 | 33.2 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2020 | rl_candidate | 10101.6315 | 2.16 | 42.1 | 240.0 | 240.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2021 | null | 1849.967 | 0.52 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2021 | recorded_farmer_template | 4966.5359 | 1.27 | 8.5 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2021 | dssat_auto | 3409.7958 | 0.78 |  | 133.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2021 | official_extension_expert | 10079.975 | 2.14 | 33.9 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2021 | rl_candidate | 10054.5258 | 2.16 | 50.3 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2022 | null | 3773.6255 | 1.01 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2022 | recorded_farmer_template | 10528.1946 | 2.53 | 18.0 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2022 | dssat_auto | 4181.409 | 1.0 |  | 62.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2022 | official_extension_expert | 10922.4487 | 2.36 | 36.8 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2022 | rl_candidate | 10395.5334 | 2.3 | 52.0 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |
| 2023 | null | 2292.8418 | 0.82 |  | 0.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2023 | recorded_farmer_template | 5407.3499 | 1.69 | 9.2 | 0.0 | 586.0 | generated_040_21_lowIC_four_baseline |
| 2023 | dssat_auto | 2624.4464 | 0.58 |  | 198.0 | 0.0 | generated_040_21_lowIC_four_baseline |
| 2023 | official_extension_expert | 10936.7651 | 2.27 | 36.8 | 266.0 | 297.0 | generated_040_21_lowIC_four_baseline |
| 2023 | rl_candidate | 10713.8049 | 2.15 | 53.6 | 225.0 | 200.0 | 040_38_fixed_replay_of_040_36_daily_actions |

## 输出图

- `benchmark_results/040_38_sya_lowIC_04036_ckpt100k_validation_five_scenario_metric_bars/figures/040_38_sya_lowIC_04036_ckpt100k_validation_five_scenario_metrics.png`
- `benchmark_results/040_38_sya_lowIC_04036_ckpt100k_validation_five_scenario_metric_bars/figures/040_38_sya_lowIC_04036_ckpt100k_validation_five_scenario_resources.png`
