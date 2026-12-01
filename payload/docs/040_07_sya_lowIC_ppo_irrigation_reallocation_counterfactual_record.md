# 040_07 SYA lowIC PPO 灌溉预算重分配反事实记录

## 结论先说

- 本任务固定 PPO 75k checkpoint，不重新训练。
- 目标是区分 2014/2017 失败到底是“总水量不够”，还是“同样总水量但前期用水过早”。
- `early_cap_I90_transfer_to_stress` 分支保持季节总灌溉量与 PPO 原始策略相同，不使用 040_05 的 I205 放宽。

## 预注册动作计划

| station_code | year | branch | ppo_checkpoint_step | first_original_swfac_gt_0p05_dap | planned_total_irrigation | planned_total_n | early_I_DAP1_30 | withheld_from_early | action_sequence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | 2014 | original_replay | 75000 | 86 | 150.0 | 240.0 | 150.0 | 0.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I30/N0; DAP16 I0/N40; DAP22 I30/N0; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40 |
| SYA | 2014 | early_cap_I90_no_transfer | 75000 | 86 | 90.0 | 240.0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40 |
| SYA | 2014 | early_cap_I90_transfer_to_stress | 75000 | 86 | 150.0 | 240.0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40; DAP86 I45/N0; DAP93 I15/N0 |
| SYA | 2017 | original_replay | 75000 | 68 | 150.0 | 240.0 | 150.0 | 0.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I15/N80 |
| SYA | 2017 | early_cap_I90_no_transfer | 75000 | 68 | 90.0 | 240.0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 |
| SYA | 2017 | early_cap_I90_transfer_to_stress | 75000 | 68 | 150.0 | 240.0 | 90.0 | 60.0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80; DAP68 I45/N0; DAP75 I15/N0 |

## 动作编辑明细

| dap | original_i | original_n | capped_i | capped_n | withheld_i | station_code | year | edit_type | transfer_dap | transfer_i | remaining_after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |  |  |  |
| 8.0 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |  |  |  |
| 15.0 | 30.0 | 0.0 | 0.0 | 0.0 | 30.0 | SYA | 2014 | early_cap |  |  |  |
| 16.0 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |  |  |  |
| 22.0 | 30.0 | 0.0 | 0.0 | 0.0 | 30.0 | SYA | 2014 | early_cap |  |  |  |
| 23.0 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |  |  |  |
| 30.0 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |  |  |  |
| 37.0 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |  |  |  |
|  |  |  |  |  |  | SYA | 2014 | transfer_to_stress | 86.0 | 45.0 | 15.0 |
|  |  |  |  |  |  | SYA | 2014 | transfer_to_stress | 93.0 | 15.0 | 0.0 |
| 1.0 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2017 | early_cap |  |  |  |
| 8.0 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2017 | early_cap |  |  |  |
| 15.0 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2017 | early_cap |  |  |  |
| 22.0 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2017 | early_cap |  |  |  |
| 29.0 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2017 | early_cap |  |  |  |
|  |  |  |  |  |  | SYA | 2017 | transfer_to_stress | 68.0 | 45.0 | 15.0 |
|  |  |  |  |  |  | SYA | 2017 | transfer_to_stress | 75.0 | 15.0 | 0.0 |

## DSSAT 反事实结果

| algorithm | policy_name | run_status | episode_length | final_grnwt | total_irrigation | total_n | profit_simple | PFP_N | reward_stress_aware_sum | stress_relief_bonus_sum_unscaled | early_dap1_10_irrigation | early_dap1_10_n | reached_both_caps_by_dap10 | irrigation_event_count | n_event_count | first_irrigation_dap | first_n_dap | swfac_stress_days_gt_0p05 | nstres_days_gt_0p05 | action_sequence | model_path | daily_csv_path | station_code | year | branch | max_swfac | swfac_days_gt_0p001 | swfac_days_gt_0p01 | swfac_days_gt_0p05 | max_nstres | nstres_days_gt_0p001 | nstres_days_gt_0p01 | delta_yield_vs_original_replay | delta_swfac_days_gt_0p05_vs_original_replay | delta_total_irrigation_vs_original_replay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_schedule_counterfactual | fixed_schedule_counterfactual_stress_aware_5k_seed0 | ok | 144 | 5506.1548 | 150.0 | 240.0 | 4961.9548 | 22.9423 | 0.3913 | 65.5034 | 90.0 | 80.0 | False | 4 | 6 | 1 | 1 | 27 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I30/N0; DAP16 I0/N40; DAP22 I30/N0; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40 | not_a_model.zip | benchmark_results/040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual/daily_outputs/SYA_2014_original_replay_daily.csv | SYA | 2014 | original_replay | 1.0 | 27 | 27 | 27 | 0.0122 | 9 | 2 | 0.0 | 0 | 0.0 |
| fixed_schedule_counterfactual | fixed_schedule_counterfactual_stress_aware_5k_seed0 | ok | 144 | 4009.2175 | 90.0 | 240.0 | 3531.0175 | 16.7051 | 0.2208 | 65.5034 | 90.0 | 80.0 | False | 2 | 6 | 1 | 1 | 38 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40 | not_a_model.zip | benchmark_results/040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual/daily_outputs/SYA_2014_early_cap_I90_no_transfer_daily.csv | SYA | 2014 | early_cap_I90_no_transfer | 1.0 | 38 | 38 | 38 | 0.0122 | 9 | 2 | -1496.9373 | 11 | -60.0 |
| fixed_schedule_counterfactual | fixed_schedule_counterfactual_stress_aware_5k_seed0 | ok | 144 | 7508.5315 | 150.0 | 240.0 | 6964.3315 | 31.2855 | 0.7077 | 65.5034 | 90.0 | 80.0 | False | 4 | 6 | 1 | 1 | 27 | 1 | DAP1 I45/N40; DAP8 I45/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40; DAP86 I45/N0; DAP93 I15/N0 | not_a_model.zip | benchmark_results/040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual/daily_outputs/SYA_2014_early_cap_I90_transfer_to_stress_daily.csv | SYA | 2014 | early_cap_I90_transfer_to_stress | 0.9482 | 27 | 27 | 27 | 0.0555 | 21 | 14 | 2002.3767 | 0 | 0.0 |
| fixed_schedule_counterfactual | fixed_schedule_counterfactual_stress_aware_5k_seed0 | ok | 130 | 5204.1901 | 150.0 | 240.0 | 4659.9901 | 21.6841 | 0.3437 | 65.6529 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 31 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I15/N80 | not_a_model.zip | benchmark_results/040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual/daily_outputs/SYA_2017_original_replay_daily.csv | SYA | 2017 | original_replay | 0.9491 | 31 | 31 | 31 | 0.0144 | 7 | 3 | 0.0 | 0 | 0.0 |
| fixed_schedule_counterfactual | fixed_schedule_counterfactual_stress_aware_5k_seed0 | ok | 130 | 3558.2794 | 90.0 | 240.0 | 3080.0794 | 14.8262 | 0.1497 | 65.6529 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 40 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 | not_a_model.zip | benchmark_results/040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual/daily_outputs/SYA_2017_early_cap_I90_no_transfer_daily.csv | SYA | 2017 | early_cap_I90_no_transfer | 1.0 | 40 | 40 | 40 | 0.0144 | 7 | 3 | -1645.9106 | 9 | -60.0 |
| fixed_schedule_counterfactual | fixed_schedule_counterfactual_stress_aware_5k_seed0 | ok | 130 | 5392.561 | 150.0 | 240.0 | 4848.361 | 22.469 | 0.3735 | 65.6529 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 29 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80; DAP68 I45/N0; DAP75 I15/N0 | not_a_model.zip | benchmark_results/040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual/daily_outputs/SYA_2017_early_cap_I90_transfer_to_stress_daily.csv | SYA | 2017 | early_cap_I90_transfer_to_stress | 0.9818 | 29 | 29 | 29 | 0.0144 | 7 | 3 | 188.371 | -2 | 0.0 |

## 判读边界

- 如果早期截水不转移变差、但转移到胁迫期明显改善，说明 PPO 的主要问题是灌溉时机分配，而不是单纯水量不足。
- 如果转移后仍无法恢复，说明仅靠简单重分配不足，下一步才考虑正式修改训练 reward、checkpoint guardrail 或动作约束。
