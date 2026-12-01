# 040_13_lowic_rework_04020_100k SYA lowIC PPO 早期灌溉硬保留 mask 记录

## 结论先说

- 分支判定：`B_no_checkpoint_dominates_mainline`。
- 本轮训练步数：`100000`；checkpoint：`25000, 50000, 75000, 100000`。
- 本轮不是改 reward，而是在 action mask / safety layer 中加入早期灌溉硬约束。

## 唯一新增约束

```text
if DAP <= 30:
    cumulative_irrigation_after_action <= 90 mm
```

这意味着 PPO 仍然每天观察、每天自由决策，但不能在前30天把全季灌溉预算提前用光。

## 保持不变

- lowIC 输入目录不变。
- SYA 训练年份 2005–2013，验证年份 2014–2023。
- MaskablePPO 超参数、动作档位、单季水氮上限、7天最小间隔、DAP90后禁氮均沿用 040_00。
- reward 沿用 040_00 stress-aware reward，不叠加 040_10/040_11 的额外惩罚。

## 年份划分

| station_code | station_name | year | weather_file | scenario_type | has_water_stress | has_nitrogen_stress | irrigation_responsive | nitrogen_responsive | growing_season_rain | annual_rain | swfac_stress_days_gt_0p05 | max_swfac | mean_swfac | nstres_days_gt_0p05 | max_nstres | mean_nstres | yield_gain_from_irrigation_at_same_N | profit_gain_from_irrigation_low_water_cost | yield_gain_from_n_medium_vs_zero | recommended_for_calibration | recommended_for_validation | recommended_for_ppo_train | recommended_for_ppo_eval | notes | split | selected_for_train | selected_for_eval | selection_reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | Shenyang | 2005 | Leave_One_experiments\wth_generated_qc\SYA\SYA2005.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 569.2 | 690.8 | 0.0 | 0.0 | 0.0 | 99.0 | 0.4477 | 0.1799 | -416.4563 | -10.1646 | 6332.901 | False | False | True | False |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2006 | Leave_One_experiments\wth_generated_qc\SYA\SYA2006.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 433.1 | 597.6 | 0.0 | 0.0 | 0.0 | 102.0 | 0.4335 | 0.1786 | -72.951 | -6.7295 | 6829.9045 | False | False | True | False |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2007 | Leave_One_experiments\wth_generated_qc\SYA\SYA2007.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 419.1 | 565.9 | 0.0 | 0.0 | 0.0 | 95.0 | 0.4766 | 0.2041 | 181.1444 | -4.6596 | 6733.4442 | False | False | True | False |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2008 | Leave_One_experiments\wth_generated_qc\SYA\SYA2008.WTH | wet_year;nitrogen_stress_year;low_response_year | False | True | False | True | 584.4 | 672.8 | 0.0 | 0.0 | 0.0 | 86.0 | 0.4075 | 0.1679 | -745.5487 | -13.4555 | 7049.8996 | False | False | True | True |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2009 | Leave_One_experiments\wth_generated_qc\SYA\SYA2009.WTH | normal_year;water_stress_year;nitrogen_stress_year | True | True | False | True | 332.0 | 557.2 | 9.0 | 0.5943 | 0.0314 | 103.0 | 0.4255 | 0.2082 | 598.7427 | -3.5881 | 6861.2817 | False | False | True | False |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2010 | Leave_One_experiments\wth_generated_qc\SYA\SYA2010.WTH | wet_year;nitrogen_stress_year;low_response_year | False | True | False | True | 796.6 | 1075.4 | 0.0 | 0.0 | 0.0 | 106.0 | 0.4449 | 0.1832 | -149.8407 | -7.4984 | 6146.7809 | False | False | True | True |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2011 | Leave_One_experiments\wth_generated_qc\SYA\SYA2011.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 530.8 | 644.6 | 0.0 | 0.0 | 0.0 | 93.0 | 0.4361 | 0.1747 | -69.2279 | -6.6923 | 6993.7297 | False | False | True | False |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2012 | Leave_One_experiments\wth_generated_qc\SYA\SYA2012.WTH | wet_year;nitrogen_stress_year;low_response_year | False | True | False | True | 708.0 | 909.7 | 0.0 | 0.0 | 0.0 | 97.0 | 0.415 | 0.1813 | -739.9408 | -13.3994 | 6620.7898 | False | False | True | True |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2013 | Leave_One_experiments\wth_generated_qc\SYA\SYA2013.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 434.3 | 694.0 | 0.0 | 0.0 | 0.0 | 99.0 | 0.4271 | 0.1853 | 204.4397 | -3.9556 | 6918.951 | False | False | True | False |  | train | True | True | 032_22_half_split_batch |
| SYA | Shenyang | 2014 | Leave_One_experiments\wth_generated_qc\SYA\SYA2014.WTH | normal_year;water_stress_year;nitrogen_stress_year | True | True | False | True | 331.8 | 409.0 | 12.0 | 0.8005 | 0.0517 | 97.0 | 0.4378 | 0.2065 | 922.9803 | -1.2761 | 6135.3125 | False | False | True | False |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2015 | Leave_One_experiments\wth_generated_qc\SYA\SYA2015.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 420.1 | 628.5 | 0.0 | 0.0 | 0.0 | 99.0 | 0.4211 | 0.2003 | 9.1632 | -6.9603 | 6507.489 | False | False | True | False |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2016 | Leave_One_experiments\wth_generated_qc\SYA\SYA2016.WTH | wet_year;nitrogen_stress_year;low_response_year | False | True | False | True | 713.6 | 845.6 | 0.0 | 0.0 | 0.0 | 99.0 | 0.4278 | 0.1768 | -38.927 | -6.3893 | 5876.311 | False | False | True | True |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2017 | Leave_One_experiments\wth_generated_qc\SYA\SYA2017.WTH | dry_year;water_stress_year;nitrogen_stress_year;irrigation_responsive_year | True | True | True | True | 301.7 | 416.6 | 13.0 | 0.8179 | 0.0471 | 88.0 | 0.4694 | 0.2332 | 1058.0219 | 2.2807 | 5985.5188 | False | False | True | True |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2018 | Leave_One_experiments\wth_generated_qc\SYA\SYA2018.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 515.0 | 688.8 | 0.0 | 0.0 | 0.0 | 90.0 | 0.4298 | 0.1752 | -103.6926 | -7.0369 | 5891.0539 | False | False | True | False |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2019 | Leave_One_experiments\wth_generated_qc\SYA\SYA2019.WTH | wet_year;nitrogen_stress_year;low_response_year | False | True | False | True | 623.4 | 710.2 | 0.0 | 0.0 | 0.0 | 99.0 | 0.4575 | 0.2191 | 102.8815 | -4.9712 | 6222.0369 | False | False | True | True |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2020 | Leave_One_experiments\wth_generated_qc\SYA\SYA2020.WTH | normal_year;water_stress_year;nitrogen_stress_year | True | True | False | True | 570.7 | 680.5 | 3.0 | 0.6626 | 0.0085 | 93.0 | 0.4478 | 0.2123 | 391.7474 | -2.787 | 5743.4723 | True | False | True | False |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2021 | Leave_One_experiments\wth_generated_qc\SYA\SYA2021.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 562.2 | 878.8 | 0.0 | 0.0 | 0.0 | 90.0 | 0.4473 | 0.1788 | -370.13 | -9.7013 | 6650.1474 | True | False | True | False |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2022 | Leave_One_experiments\wth_generated_qc\SYA\SYA2022.WTH | wet_year;nitrogen_stress_year;low_response_year | False | True | False | True | 687.1 | 979.5 | 0.0 | 0.0 | 0.0 | 95.0 | 0.4416 | 0.1832 | -559.5819 | -11.9796 | 6777.926 | False | True | True | True |  | validation | False | True | 032_22_half_split_batch |
| SYA | Shenyang | 2023 | Leave_One_experiments\wth_generated_qc\SYA\SYA2023.WTH | normal_year;nitrogen_stress_year;low_response_year | False | True | False | True | 491.7 | 682.3 | 0.0 | 0.0 | 0.0 | 92.0 | 0.4717 | 0.2134 | 277.1948 | -3.7685 | 6840.1225 | False | True | True | False |  | validation | False | True | 032_22_half_split_batch |

## 训练 checkpoint 库存

| station_code | site | train_years | seed | checkpoint_step | run_status | model_path | model_sha256 | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 25000 | ok | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt25000.zip | 04c0f40838c70c291e85fb0d965de66207b1cb6c49aa268e01de3969aa17e2c4 |  |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 50000 | ok | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt50000.zip | b77adbac7645468692ef98b9b45656e82ac50f19f5f52be4b4b322b2e8ee6cc6 |  |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 75000 | ok | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt75000.zip | b8413ef48dbcc1169e8f5642183e33a7df782f1a996f04c810a8301172bc027d |  |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 100000 | ok | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt100000.zip | 1cf95d294a9421097164ffe7c520e2822c74b6d86399dc4fe5c40958c832b7a4 |  |

## 验证集按 checkpoint 汇总

| station_code | site | checkpoint_step | validation_years | mean_final_grnwt | mean_total_irrigation | mean_total_n | mean_PFP_N | max_nstres | max_swfac | mean_early_reserve_penalty_unscaled | any_metric_win_four_count | mean_gap_yield_vs_four_max | mean_gap_pfp_n_vs_four_max | mean_early_dap1_30_irrigation | mean_irrigation_after_dap30 | early_cap_violation_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 25000 | 10 | 7598.1084 | 135.0 | 240.0 | 31.6588 | 0.017 | 1.0 |  | 0 |  |  | 90.0 | 45.0 | 0 |
| SYA | SY | 50000 | 10 | 7598.1084 | 135.0 | 240.0 | 31.6588 | 0.017 | 1.0 |  | 0 |  |  | 90.0 | 45.0 | 0 |
| SYA | SY | 75000 | 10 | 7598.1084 | 135.0 | 240.0 | 31.6588 | 0.017 | 1.0 |  | 0 |  |  | 90.0 | 45.0 | 0 |
| SYA | SY | 100000 | 10 | 7794.672 | 150.0 | 240.0 | 32.4778 | 0.017 | 1.0 |  | 0 |  |  | 90.0 | 60.0 | 0 |

## 相对 040_00 checkpoint 75000 的逐年差异

| checkpoint_step | year | final_grnwt | delta_yield_vs_040_00_ckpt75000 | total_irrigation | delta_irrigation_vs_040_00_ckpt75000 | swfac_days_gt_0p05 | delta_swfac_days_vs_040_00_ckpt75000 | early_dap1_30_irrigation | irrigation_after_dap30 | action_sequence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25000 | 2014 | 5124.032 | -382.1228 | 135.0 | -15.0 | 31 | 4 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2015 | 5300.9192 | -2650.8881 | 135.0 | -15.0 | 12 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2016 | 7984.6484 | -13.9148 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2017 | 4752.9086 | -451.2814 | 135.0 | -15.0 | 31 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2018 | 7697.1991 | 376.1652 | 135.0 | -15.0 | 7 | -1 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2019 | 8131.1035 | -423.0377 | 135.0 | -15.0 | 10 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2020 | 6317.6263 | -311.8262 | 135.0 | -15.0 | 20 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2021 | 10391.0925 | -46.853 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2022 | 10849.1284 | -49.1724 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 25000 | 2023 | 9432.4255 | -643.3258 | 135.0 | -15.0 | 6 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2014 | 5124.032 | -382.1228 | 135.0 | -15.0 | 31 | 4 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2015 | 5300.9192 | -2650.8881 | 135.0 | -15.0 | 12 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2016 | 7984.6484 | -13.9148 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2017 | 4752.9086 | -451.2814 | 135.0 | -15.0 | 31 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2018 | 7697.1991 | 376.1652 | 135.0 | -15.0 | 7 | -1 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2019 | 8131.1035 | -423.0377 | 135.0 | -15.0 | 10 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2020 | 6317.6263 | -311.8262 | 135.0 | -15.0 | 20 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2021 | 10391.0925 | -46.853 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2022 | 10849.1284 | -49.1724 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 50000 | 2023 | 9432.4255 | -643.3258 | 135.0 | -15.0 | 6 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2014 | 5124.032 | -382.1228 | 135.0 | -15.0 | 31 | 4 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2015 | 5300.9192 | -2650.8881 | 135.0 | -15.0 | 12 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2016 | 7984.6484 | -13.9148 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2017 | 4752.9086 | -451.2814 | 135.0 | -15.0 | 31 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2018 | 7697.1991 | 376.1652 | 135.0 | -15.0 | 7 | -1 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2019 | 8131.1035 | -423.0377 | 135.0 | -15.0 | 10 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2020 | 6317.6263 | -311.8262 | 135.0 | -15.0 | 20 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2021 | 10391.0925 | -46.853 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2022 | 10849.1284 | -49.1724 | 135.0 | -15.0 | 0 | 0 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 75000 | 2023 | 9432.4255 | -643.3258 | 135.0 | -15.0 | 6 | 2 | 90.0 | 45.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP31 I45/N0; DAP36 I0/N40 |
| 100000 | 2014 | 5192.2095 | -313.9453 | 150.0 | 0.0 | 30 | 3 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2015 | 5801.3562 | -2150.451 | 150.0 | 0.0 | 12 | 2 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2016 | 7974.0692 | -24.494 | 150.0 | 0.0 | 0 | 0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2017 | 4906.5976 | -297.5925 | 150.0 | 0.0 | 31 | 0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2018 | 7986.5717 | 665.5377 | 150.0 | 0.0 | 4 | -4 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2019 | 8535.3772 | -18.764 | 150.0 | 0.0 | 8 | 0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2020 | 7008.2666 | 378.8141 | 150.0 | 0.0 | 15 | -3 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2021 | 10319.3542 | -118.5913 | 150.0 | 0.0 | 0 | 0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2022 | 10766.8811 | -131.4197 | 150.0 | 0.0 | 0 | 0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |
| 100000 | 2023 | 9456.037 | -619.7144 | 150.0 | 0.0 | 6 | 2 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N0; DAP9 I0/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP31 I45/N0; DAP37 I0/N40; DAP38 I15/N0 |

## 解释边界

- 本轮测试的是硬保留约束是否比软 reward 惩罚更稳。
- 如果失败，不自动调 DAP30 或 90mm 阈值；需要另开任务重新预注册。
