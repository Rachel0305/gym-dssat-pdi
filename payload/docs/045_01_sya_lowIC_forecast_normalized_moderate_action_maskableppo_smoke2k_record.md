# 045_01_smoke2k SYA lowIC 天气预报归一化 + 温和扩展动作组 MaskablePPO 记录

## 结论边界

- 本任务复用 043_02 的天气/完美预报/归一化 observation。
- 本任务只把动作组温和扩展为灌溉 `[0,30,45]`、施氮 `[0,40,80]`。
- 不改 lowIC 输入、不改训练/验证年份、不使用 teacher warm-start、不做 reward 系数扫描。
- 本任务目标不是必须超过 042_15，而是检查能否在补足动作粒度和天气输入两个缺点后，维持 042_15 的可用水平。
- 训练步数：`2000`；checkpoint：`1000, 2000`。

## 固定配置

- lowIC 输入目录：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 灌溉动作：`[0.0, 30.0, 45.0]`
- 施氮动作：`[0.0, 40.0, 80.0]`
- 组合动作数：`9`
- observation 维度：`30`
- 天气/预报变量：`['rain_today_mm', 'tmin_today_c', 'rain_past7_mm', 'rain_future7_mm', 'tmean_future7_c']`

## Observation smoke 审计

| station_code | year | obs_dim | raw_dim | norm_dim | base_observation_dim | enhanced_observation_dim | mask_dim | valid_action_count_at_reset | rain_today_mm | tmin_today_c | rain_past7_mm | rain_future7_mm | tmean_future7_c |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | 2005 | 30 | 30 | 30 | 25 | 30 | 9 | 9 | 0.0 | 4.4753 | 24.7 | 8.7 | 10.8174 |
| SYA | 2014 | 30 | 30 | 30 | 25 | 30 | 9 | 9 | 0.0 | 3.8 | 0.0 | 0.0 | 17.2357 |
| SYA | 2023 | 30 | 30 | 30 | 25 | 30 | 9 | 9 | 0.0 | 4.4 | 0.0 | 16.0 | 9.5143 |

## 年份划分

| station_code | year | split |
| --- | --- | --- |
| SYA | 2005 | train |
| SYA | 2006 | train |
| SYA | 2007 | train |
| SYA | 2008 | train |
| SYA | 2009 | train |
| SYA | 2010 | train |
| SYA | 2011 | train |
| SYA | 2012 | train |
| SYA | 2013 | train |
| SYA | 2014 | validation |
| SYA | 2015 | validation |
| SYA | 2016 | validation |
| SYA | 2017 | validation |
| SYA | 2018 | validation |
| SYA | 2019 | validation |
| SYA | 2020 | validation |
| SYA | 2021 | validation |
| SYA | 2022 | validation |
| SYA | 2023 | validation |

## 训练 checkpoint 库存

| station_code | site | train_years | seed | checkpoint_step | run_status | model_path | model_sha256 | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 1000 | ok | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | b76b1278083f2cb8462b765017b0b27d740db8acbc72ca6c9672e9c808d6e05f |  |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 2000 | ok | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | bc582a59886adbfd09f4818c035cb711d519e0015bb525db6f1e9c13602be647 |  |

## 验证集按 checkpoint 汇总

| station_code | site | checkpoint_step | validation_years | mean_final_grnwt | mean_total_irrigation | mean_total_n | mean_PFP_N | max_nstres | max_swfac | mean_early_reserve_penalty_unscaled | any_metric_win_four_count | mean_gap_yield_vs_four_max | mean_gap_pfp_n_vs_four_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 1000 | 10 | 7705.9475 | 156.0 | 240.0 | 32.1081 | 0.038 | 1.0 |  | 0 |  |  |
| SYA | SY | 2000 | 10 | 9719.5372 | 225.0 | 240.0 | 40.4981 | 0.132 | 0.9295 |  | 0 |  |  |

## 逐年验证结果

| algorithm | policy_name | run_status | episode_length | final_grnwt | total_irrigation | total_n | profit_simple | PFP_N | reward_stress_aware_sum | stress_relief_bonus_sum_unscaled | early_dap1_10_irrigation | early_dap1_10_n | reached_both_caps_by_dap10 | irrigation_event_count | n_event_count | first_irrigation_dap | first_n_dap | swfac_stress_days_gt_0p05 | nstres_days_gt_0p05 | action_sequence | model_path | daily_csv_path | station_code | year | seed | checkpoint_step | max_swfac | swfac_days_gt_0p001 | swfac_days_gt_0p01 | swfac_days_gt_0p05 | max_nstres | nstres_days_gt_0p001 | nstres_days_gt_0p01 | baseline_rows | any_metric_win_four |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 144 | 4716.38 | 135.0 | 240.0 | 4188.68 | 19.6516 | -0.9493 | 65.7026 | 75.0 | 160.0 | False | 4 | 4 | 1 | 1 | 31 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2014_seed0_ckpt1000_daily.csv | SYA | 2014 | 0 | 1000 | 1.0 | 31 | 31 | 31 | 0.0122 | 10 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 8834.1968 | 165.0 | 240.0 | 8273.4968 | 36.8092 | 0.73 | 65.25 | 75.0 | 160.0 | False | 5 | 4 | 1 | 1 | 7 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2015_seed0_ckpt1000_daily.csv | SYA | 2015 | 0 | 1000 | 0.6498 | 8 | 8 | 7 | 0.038 | 10 | 6 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 7914.4336 | 165.0 | 240.0 | 7353.7336 | 32.9768 | 0.7555 | 65.7528 | 75.0 | 160.0 | False | 5 | 4 | 1 | 1 | 0 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2016_seed0_ckpt1000_daily.csv | SYA | 2016 | 0 | 1000 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 130 | 4180.0064 | 135.0 | 240.0 | 3652.3064 | 17.4167 | -1.0882 | 65.6529 | 75.0 | 160.0 | False | 4 | 4 | 1 | 1 | 35 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2017_seed0_ckpt1000_daily.csv | SYA | 2017 | 0 | 1000 | 0.9993 | 35 | 35 | 35 | 0.0144 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 129 | 8261.1493 | 165.0 | 240.0 | 7700.4493 | 34.4215 | 0.8017 | 65.5035 | 75.0 | 160.0 | False | 5 | 4 | 1 | 1 | 1 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2018_seed0_ckpt1000_daily.csv | SYA | 2018 | 0 | 1000 | 0.217 | 1 | 1 | 1 | 0.017 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 140 | 7403.0292 | 165.0 | 240.0 | 6842.3292 | 30.846 | 0.2844 | 65.6452 | 75.0 | 160.0 | False | 5 | 4 | 1 | 1 | 12 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP120 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2019_seed0_ckpt1000_daily.csv | SYA | 2019 | 0 | 1000 | 0.9275 | 12 | 12 | 12 | 0.013 | 6 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 6190.4913 | 135.0 | 240.0 | 5662.7913 | 25.7937 | -0.145 | 65.8879 | 75.0 | 160.0 | False | 4 | 4 | 1 | 1 | 21 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2020_seed0_ckpt1000_daily.csv | SYA | 2020 | 0 | 1000 | 0.9186 | 21 | 21 | 21 | 0.0162 | 7 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 10228.6322 | 195.0 | 240.0 | 9634.9322 | 42.6193 | 1.0877 | 65.25 | 75.0 | 160.0 | False | 6 | 4 | 1 | 1 | 0 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP70 I30/N0; DAP119 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2021_seed0_ckpt1000_daily.csv | SYA | 2021 | 0 | 1000 | 0.0 | 0 | 0 | 0 | 0.0136 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 142 | 10551.2317 | 165.0 | 240.0 | 9990.5317 | 43.9635 | 1.1723 | 65.8589 | 75.0 | 160.0 | False | 5 | 4 | 1 | 1 | 0 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2022_seed0_ckpt1000_daily.csv | SYA | 2022 | 0 | 1000 | 0.0 | 0 | 0 | 0 | 0.0122 | 6 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 8779.9243 | 135.0 | 240.0 | 8252.2243 | 36.583 | 0.6277 | 65.25 | 75.0 | 160.0 | False | 4 | 4 | 1 | 1 | 11 | 0 | DAP1 I45/N80; DAP8 I30/N80; DAP15 I0/N40; DAP22 I0/N40; DAP31 I30/N0; DAP38 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2023_seed0_ckpt1000_daily.csv | SYA | 2023 | 0 | 1000 | 0.8782 | 11 | 11 | 11 | 0.016 | 6 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 144 | 9219.7192 | 225.0 | 240.0 | 8593.0192 | 38.4155 | 0.4397 | 65.5034 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 13 | 11 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2014_seed0_ckpt2000_daily.csv | SYA | 2014 | 0 | 2000 | 0.8931 | 13 | 13 | 13 | 0.1143 | 22 | 15 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 10868.7671 | 225.0 | 240.0 | 10242.0671 | 45.2865 | 1.136 | 65.378 | 75.0 | 80.0 | False | 7 | 6 | 1 | 1 | 0 | 7 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP37 I0/N40; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2015_seed0_ckpt2000_daily.csv | SYA | 2015 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.132 | 13 | 10 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 7831.3684 | 225.0 | 240.0 | 7204.6684 | 32.6307 | 0.6765 | 65.8424 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2016_seed0_ckpt2000_daily.csv | SYA | 2016 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 130 | 8695.9442 | 225.0 | 240.0 | 8069.2442 | 36.2331 | 0.5168 | 204.5176 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 16 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2017_seed0_ckpt2000_daily.csv | SYA | 2017 | 0 | 2000 | 0.9295 | 16 | 16 | 16 | 0.0144 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 129 | 8293.4747 | 225.0 | 240.0 | 7666.7747 | 34.5561 | 0.7489 | 65.25 | 75.0 | 80.0 | False | 7 | 6 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP37 I0/N40; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2018_seed0_ckpt2000_daily.csv | SYA | 2018 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.017 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 140 | 10193.8171 | 225.0 | 240.0 | 9567.1171 | 42.4742 | 1.0499 | 66.0006 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2019_seed0_ckpt2000_daily.csv | SYA | 2019 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.013 | 6 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 9949.1443 | 225.0 | 240.0 | 9322.4443 | 41.4548 | 1.0113 | 66.077 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2020_seed0_ckpt2000_daily.csv | SYA | 2020 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0162 | 7 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 10171.8097 | 225.0 | 240.0 | 9545.1097 | 42.3825 | 1.0462 | 65.7154 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2021_seed0_ckpt2000_daily.csv | SYA | 2021 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0136 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 142 | 10950.2991 | 225.0 | 240.0 | 10323.5991 | 45.6262 | 1.1691 | 65.7009 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2022_seed0_ckpt2000_daily.csv | SYA | 2022 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0207 | 10 | 6 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 11021.0278 | 225.0 | 240.0 | 10394.3278 | 45.9209 | 1.1804 | 65.8128 | 75.0 | 120.0 | False | 7 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I30/N0; DAP9 I0/N80; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I30/N0; DAP38 I30/N0; DAP61 I30/N0; DAP68 I30/N0; DAP91 I30/N0 | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/045_01_sya_lowIC_forecast_normalized_moderate_action_maskableppo_smoke2k/daily_outputs/SYA/SYA_2023_seed0_ckpt2000_daily.csv | SYA | 2023 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.016 | 6 | 3 | 0 |  |

## 后续判读

- 若指标接近 042_15，且措施没有重新碎片化，则 045_01 可作为更完整但仍简洁的候选配置。
- 若明显不如 042_15，则冻结 042_15，不再把动作组/天气输入强行合并到主线。
