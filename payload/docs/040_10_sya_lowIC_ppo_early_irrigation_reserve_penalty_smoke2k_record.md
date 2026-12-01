# 040_10_smoke2k SYA lowIC PPO 早期灌溉预算保留惩罚训练记录

## 结论先说

- 本任务复用 040_00 自由时序 MaskablePPO 主线，只新增 DAP1-30 早期灌溉超过 90 mm 的软惩罚。
- 不改变动作空间、总季节上限、7天最小间隔、DAP90后禁氮、PPO网络结构或训练/验证年份划分。
- 训练步数：`2000`；checkpoint：`1000, 2000`。

## 新增 reward 项

```text
early_overuse_increment = max(0, cumulative_I_after - 90) - max(0, cumulative_I_before - 90), only if DAP <= 30
early_reserve_penalty = water_cost * early_overuse_increment
reward_04010 = reward_04000 - early_reserve_penalty * reward_scale
```

## SYA lowIC 可用性分类

| station_code | year | lowIC_usability_class | lowIC_usability_reason |
| --- | --- | --- | --- |
| SYA | 2005 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2006 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2007 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2008 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2009 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2010 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2011 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2012 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2013 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2014 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2015 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2016 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2017 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2018 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2019 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2020 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2021 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2022 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |
| SYA | 2023 | A_RL_training_candidate | lowIC creates null stress/yield contrast and official expert remains buffered |

## 年份划分

| station_code | year | split | selected_for_train | selected_for_eval |
| --- | --- | --- | --- | --- |
| SYA | 2005 | train | True | True |
| SYA | 2006 | train | True | True |
| SYA | 2007 | train | True | True |
| SYA | 2008 | train | True | True |
| SYA | 2009 | train | True | True |
| SYA | 2010 | train | True | True |
| SYA | 2011 | train | True | True |
| SYA | 2012 | train | True | True |
| SYA | 2013 | train | True | True |
| SYA | 2014 | validation | False | True |
| SYA | 2015 | validation | False | True |
| SYA | 2016 | validation | False | True |
| SYA | 2017 | validation | False | True |
| SYA | 2018 | validation | False | True |
| SYA | 2019 | validation | False | True |
| SYA | 2020 | validation | False | True |
| SYA | 2021 | validation | False | True |
| SYA | 2022 | validation | False | True |
| SYA | 2023 | validation | False | True |

## 训练 checkpoint 库存

| station_code | site | train_years | seed | checkpoint_step | run_status | model_path | model_sha256 | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 1000 | ok | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | 79d377a069cd880b4ca6a637801e0134d13f46e50faa8716ced73ea0b7c0a1a1 |  |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 2000 | ok | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | 057d1aabf9b51f97c25329de934ad1afb1cdde81d7eccfeabf6853d580b072e1 |  |

## 训练年份采样次数

| station_code | year | episode_count |
| --- | --- | --- |
| SYA | 2005 | 3 |
| SYA | 2006 | 1 |
| SYA | 2007 | 2 |
| SYA | 2008 | 0 |
| SYA | 2009 | 2 |
| SYA | 2010 | 3 |
| SYA | 2011 | 0 |
| SYA | 2012 | 2 |
| SYA | 2013 | 2 |

## 验证集按 checkpoint 汇总

| station_code | site | checkpoint_step | validation_years | mean_final_grnwt | mean_total_irrigation | mean_total_n | mean_PFP_N | max_nstres | max_swfac | mean_early_reserve_penalty_unscaled | any_metric_win_four_count | mean_gap_yield_vs_four_max | mean_gap_pfp_n_vs_four_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 1000 | 10 | 7866.0738 | 150.0 | 240.0 | 32.7753 | 0.017 | 0.9945 |  | 0 |  |  |
| SYA | SY | 2000 | 10 | 8191.6497 | 150.0 | 240.0 | 34.1319 | 0.017 | 0.9999 |  | 0 |  |  |

## 逐年验证结果

| algorithm | policy_name | run_status | episode_length | final_grnwt | total_irrigation | total_n | profit_simple | PFP_N | reward_stress_aware_sum | stress_relief_bonus_sum_unscaled | early_dap1_10_irrigation | early_dap1_10_n | reached_both_caps_by_dap10 | irrigation_event_count | n_event_count | first_irrigation_dap | first_n_dap | swfac_stress_days_gt_0p05 | nstres_days_gt_0p05 | action_sequence | model_path | daily_csv_path | station_code | year | seed | checkpoint_step | max_swfac | swfac_days_gt_0p001 | swfac_days_gt_0p01 | swfac_days_gt_0p05 | max_nstres | nstres_days_gt_0p001 | nstres_days_gt_0p01 | baseline_rows | any_metric_win_four |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 144 | 5209.8407 | 150.0 | 240.0 | 4665.6407 | 21.7077 | 0.3012 | 22.2026 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 27 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP37 I15/N0; DAP60 I15/N0; DAP67 I15/N0; DAP74 I15/N0; DAP81 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2014_seed0_ckpt1000_daily.csv | SYA | 2014 | 0 | 1000 | 0.9866 | 28 | 28 | 27 | 0.0122 | 9 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 6957.9297 | 150.0 | 240.0 | 6413.7297 | 28.9914 | 0.5769 | 21.75 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 11 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP57 I15/N0; DAP64 I15/N0; DAP71 I15/N0; DAP78 I15/N0; DAP85 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2015_seed0_ckpt1000_daily.csv | SYA | 2015 | 0 | 1000 | 0.7979 | 11 | 11 | 11 | 0.0122 | 5 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 7961.1157 | 150.0 | 240.0 | 7416.9157 | 33.1713 | 0.7359 | 22.2528 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 0 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP37 I15/N0; DAP62 I15/N0; DAP69 I15/N0; DAP76 I15/N0; DAP83 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2016_seed0_ckpt1000_daily.csv | SYA | 2016 | 0 | 1000 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 130 | 5282.3138 | 150.0 | 240.0 | 4738.1138 | 22.0096 | 0.3912 | 100.8405 | 30.0 | 200.0 | False | 9 | 3 | 1 | 1 | 30 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP71 I15/N0; DAP78 I15/N0; DAP85 I15/N0; DAP96 I30/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2017_seed0_ckpt1000_daily.csv | SYA | 2017 | 0 | 1000 | 0.9945 | 30 | 30 | 30 | 0.0144 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 129 | 7640.8337 | 150.0 | 240.0 | 7096.6337 | 31.8368 | 0.6851 | 22.0035 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 7 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP55 I15/N0; DAP62 I15/N0; DAP69 I15/N0; DAP76 I15/N0; DAP83 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2018_seed0_ckpt1000_daily.csv | SYA | 2018 | 0 | 1000 | 0.8275 | 7 | 7 | 7 | 0.017 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 140 | 9200.6836 | 150.0 | 240.0 | 8656.4836 | 38.3362 | 0.9462 | 36.6648 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 12 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP57 I15/N0; DAP64 I15/N0; DAP71 I15/N0; DAP78 I15/N0; DAP85 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2019_seed0_ckpt1000_daily.csv | SYA | 2019 | 0 | 1000 | 0.8635 | 13 | 13 | 12 | 0.013 | 6 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 5931.3837 | 150.0 | 240.0 | 5387.1837 | 24.7141 | 0.4277 | 34.7571 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 20 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP37 I15/N0; DAP62 I15/N0; DAP69 I15/N0; DAP76 I15/N0; DAP83 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2020_seed0_ckpt1000_daily.csv | SYA | 2020 | 0 | 1000 | 0.8957 | 20 | 20 | 20 | 0.0162 | 7 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 10269.1174 | 150.0 | 240.0 | 9724.9174 | 42.788 | 1.1001 | 21.75 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 0 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP37 I15/N0; DAP64 I15/N0; DAP71 I15/N0; DAP78 I15/N0; DAP85 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2021_seed0_ckpt1000_daily.csv | SYA | 2021 | 0 | 1000 | 0.0 | 0 | 0 | 0 | 0.0136 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 142 | 11157.0264 | 150.0 | 240.0 | 10612.8264 | 46.4876 | 1.241 | 22.3589 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 1 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP37 I15/N0; DAP61 I15/N0; DAP68 I15/N0; DAP75 I15/N0; DAP82 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2022_seed0_ckpt1000_daily.csv | SYA | 2022 | 0 | 1000 | 0.3125 | 1 | 1 | 1 | 0.0122 | 6 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 9050.4932 | 150.0 | 240.0 | 8506.2932 | 37.7104 | 0.9075 | 21.75 | 30.0 | 200.0 | False | 10 | 3 | 1 | 1 | 13 | 0 | DAP1 I15/N120; DAP8 I0/N80; DAP9 I15/N0; DAP15 I0/N40; DAP16 I15/N0; DAP23 I15/N0; DAP30 I15/N0; DAP37 I15/N0; DAP71 I15/N0; DAP78 I15/N0; DAP85 I15/N0; DAP92 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2023_seed0_ckpt1000_daily.csv | SYA | 2023 | 0 | 1000 | 0.9858 | 13 | 13 | 13 | 0.016 | 6 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 144 | 5557.7655 | 150.0 | 240.0 | 5013.5655 | 23.1574 | 0.3452 | 44.2994 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 26 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP70 I15/N0; DAP77 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2014_seed0_ckpt2000_daily.csv | SYA | 2014 | 0 | 2000 | 0.999 | 26 | 26 | 26 | 0.0122 | 9 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 8135.4663 | 150.0 | 240.0 | 7591.2663 | 33.8978 | 0.7517 | 43.5 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 9 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP69 I15/N0; DAP76 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2015_seed0_ckpt2000_daily.csv | SYA | 2015 | 0 | 2000 | 0.6788 | 10 | 9 | 9 | 0.0122 | 5 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 141 | 8015.4657 | 150.0 | 240.0 | 7471.2657 | 33.3978 | 0.7337 | 44.4338 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 0 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP71 I15/N0; DAP78 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2016_seed0_ckpt2000_daily.csv | SYA | 2016 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 130 | 5143.4644 | 150.0 | 240.0 | 4599.2644 | 21.4311 | 0.2794 | 43.9029 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 29 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP67 I15/N0; DAP74 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2017_seed0_ckpt2000_daily.csv | SYA | 2017 | 0 | 2000 | 0.9999 | 29 | 29 | 29 | 0.0144 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 129 | 7392.2571 | 150.0 | 240.0 | 6848.0571 | 30.8011 | 0.6353 | 44.5616 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 7 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP66 I15/N0; DAP73 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2018_seed0_ckpt2000_daily.csv | SYA | 2018 | 0 | 2000 | 0.799 | 7 | 7 | 7 | 0.017 | 9 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 140 | 9404.3341 | 150.0 | 240.0 | 8860.1341 | 39.1847 | 0.9526 | 43.8952 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 7 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP71 I15/N0; DAP78 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2019_seed0_ckpt2000_daily.csv | SYA | 2019 | 0 | 2000 | 0.8744 | 8 | 8 | 7 | 0.013 | 6 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 6479.859 | 150.0 | 240.0 | 5935.659 | 26.9994 | 0.4908 | 44.1379 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 18 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP70 I15/N0; DAP77 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2020_seed0_ckpt2000_daily.csv | SYA | 2020 | 0 | 2000 | 0.9259 | 18 | 18 | 18 | 0.0162 | 7 | 4 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 10379.0662 | 150.0 | 240.0 | 9834.8662 | 43.2461 | 1.1062 | 43.5 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 0 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP72 I15/N0; DAP79 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2021_seed0_ckpt2000_daily.csv | SYA | 2021 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0136 | 7 | 3 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 142 | 11001.1292 | 150.0 | 240.0 | 10456.9292 | 45.838 | 1.2051 | 44.1089 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 0 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP74 I15/N0; DAP81 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2022_seed0_ckpt2000_daily.csv | SYA | 2022 | 0 | 2000 | 0.0 | 0 | 0 | 0 | 0.0122 | 6 | 2 | 0 |  |
| MaskablePPO | maskableppo_stress_aware_5k_seed0 | ok | 138 | 10407.6892 | 150.0 | 240.0 | 9863.4892 | 43.3654 | 1.1107 | 43.5 | 75.0 | 80.0 | False | 5 | 6 | 1 | 1 | 4 | 0 | DAP1 I30/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP70 I15/N0; DAP77 I15/N0 | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip | benchmark_results/040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k/daily_outputs/SYA/SYA_2023_seed0_ckpt2000_daily.csv | SYA | 2023 | 0 | 2000 | 0.5856 | 4 | 4 | 4 | 0.016 | 6 | 3 | 0 |  |
