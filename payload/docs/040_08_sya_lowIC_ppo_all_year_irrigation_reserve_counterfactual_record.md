# 040_08 SYA lowIC PPO 全验证年灌溉预算保留反事实记录

## 结论先说

- 本任务固定 PPO 75k checkpoint，不重新训练。
- 本任务把 040_07 的早期灌溉预算保留机制扩展到 2014-2023 全部验证年份。
- `stress_trigger_transfer` 分支不增加季节总灌溉量，只在 DAP30 后真实出现水分胁迫时释放早期截留的水。

## 动作计划

| station_code | year | branch | ppo_checkpoint_step | planned_base_irrigation | planned_total_n | early_I_DAP1_30 | reserve_available_for_dynamic_transfer | dynamic_transfer_enabled | original_total_irrigation | original_yield | original_swfac_days_gt_0p05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | 2014 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 5506.1548 | 27 |
| SYA | 2014 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 5506.1548 | 27 |
| SYA | 2014 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 5506.1548 | 27 |
| SYA | 2015 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 7951.8073 | 10 |
| SYA | 2015 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 7951.8073 | 10 |
| SYA | 2015 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 7951.8073 | 10 |
| SYA | 2016 | original_replay | 75000 | 150.0 | 240.0 | 135.0 | 0.0 | False | 150.0 | 7998.5632 | 0 |
| SYA | 2016 | early_cap_I90_no_transfer | 75000 | 105.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 7998.5632 | 0 |
| SYA | 2016 | early_cap_I90_stress_trigger_transfer | 75000 | 105.0 | 240.0 | 90.0 | 45.0 | True | 150.0 | 7998.5632 | 0 |
| SYA | 2017 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 5204.1901 | 31 |
| SYA | 2017 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 5204.1901 | 31 |
| SYA | 2017 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 5204.1901 | 31 |
| SYA | 2018 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 7321.0339 | 8 |
| SYA | 2018 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 7321.0339 | 8 |
| SYA | 2018 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 7321.0339 | 8 |
| SYA | 2019 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 8554.1412 | 8 |
| SYA | 2019 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 8554.1412 | 8 |
| SYA | 2019 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 8554.1412 | 8 |
| SYA | 2020 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 6629.4525 | 18 |
| SYA | 2020 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 6629.4525 | 18 |
| SYA | 2020 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 6629.4525 | 18 |
| SYA | 2021 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 10437.9456 | 0 |
| SYA | 2021 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 10437.9456 | 0 |
| SYA | 2021 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 10437.9456 | 0 |
| SYA | 2022 | original_replay | 75000 | 150.0 | 240.0 | 150.0 | 0.0 | False | 150.0 | 10898.3008 | 0 |
| SYA | 2022 | early_cap_I90_no_transfer | 75000 | 90.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 10898.3008 | 0 |
| SYA | 2022 | early_cap_I90_stress_trigger_transfer | 75000 | 90.0 | 240.0 | 90.0 | 60.0 | True | 150.0 | 10898.3008 | 0 |
| SYA | 2023 | original_replay | 75000 | 150.0 | 240.0 | 135.0 | 0.0 | False | 150.0 | 10075.7513 | 4 |
| SYA | 2023 | early_cap_I90_no_transfer | 75000 | 105.0 | 240.0 | 90.0 | 0.0 | False | 150.0 | 10075.7513 | 4 |
| SYA | 2023 | early_cap_I90_stress_trigger_transfer | 75000 | 105.0 | 240.0 | 90.0 | 45.0 | True | 150.0 | 10075.7513 | 4 |

## 早期截水明细

| dap | original_i | original_n | capped_i | capped_n | withheld_i | station_code | year | edit_type |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |
| 15 | 30.0 | 0.0 | 0.0 | 0.0 | 30.0 | SYA | 2014 | early_cap |
| 16 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |
| 22 | 30.0 | 0.0 | 0.0 | 0.0 | 30.0 | SYA | 2014 | early_cap |
| 23 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |
| 30 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |
| 37 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2014 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2015 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2015 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2015 | early_cap |
| 22 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2015 | early_cap |
| 29 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2015 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2016 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2016 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2016 | early_cap |
| 22 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2016 | early_cap |
| 29 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2016 | early_cap |
| 36 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2016 | early_cap |
| 64 | 15.0 | 0.0 | 15.0 | 0.0 | 0.0 | SYA | 2016 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2017 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2017 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2017 | early_cap |
| 22 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2017 | early_cap |
| 29 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2017 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2018 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2018 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2018 | early_cap |
| 22 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2018 | early_cap |
| 29 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2018 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2019 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2019 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2019 | early_cap |
| 22 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2019 | early_cap |
| 29 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2019 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2020 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2020 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2020 | early_cap |
| 22 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2020 | early_cap |
| 29 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2020 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2021 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2021 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2021 | early_cap |
| 22 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2021 | early_cap |
| 29 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2021 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2022 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2022 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2022 | early_cap |
| 22 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2022 | early_cap |
| 29 | 15.0 | 80.0 | 0.0 | 80.0 | 15.0 | SYA | 2022 | early_cap |
| 1 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2023 | early_cap |
| 8 | 45.0 | 40.0 | 45.0 | 40.0 | 0.0 | SYA | 2023 | early_cap |
| 15 | 45.0 | 40.0 | 0.0 | 40.0 | 45.0 | SYA | 2023 | early_cap |
| 22 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2023 | early_cap |
| 29 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2023 | early_cap |
| 36 | 0.0 | 40.0 | 0.0 | 40.0 | 0.0 | SYA | 2023 | early_cap |
| 69 | 15.0 | 0.0 | 15.0 | 0.0 | 0.0 | SYA | 2023 | early_cap |

## 反事实结果

| algorithm | policy_name | run_status | episode_length | final_grnwt | total_irrigation | total_n | profit_simple | PFP_N | reward_stress_aware_sum | stress_relief_bonus_sum_unscaled | early_dap1_10_irrigation | early_dap1_10_n | reached_both_caps_by_dap10 | irrigation_event_count | n_event_count | first_irrigation_dap | first_n_dap | swfac_stress_days_gt_0p05 | nstres_days_gt_0p05 | action_sequence | model_path | daily_csv_path | station_code | year | branch | initial_reserve_mm | unused_reserve_mm | transfer_event_count | max_swfac | swfac_days_gt_0p001 | swfac_days_gt_0p01 | swfac_days_gt_0p05 | max_nstres | nstres_days_gt_0p001 | nstres_days_gt_0p01 | delta_yield_vs_original_replay | delta_swfac_days_gt_0p05_vs_original_replay | delta_total_irrigation_vs_original_replay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 144 | 5506.1548 | 150.0 | 240.0 | 4961.9548 | 22.9423 | 0.3913 | 65.5034 | 90.0 | 80.0 | False | 4 | 6 | 1 | 1 | 27 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I30/N0; DAP16 I0/N40; DAP22 I30/N0; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2014_original_replay_daily.csv | SYA | 2014 | original_replay | 0.0 | 0.0 | 0 | 1.0 | 27 | 27 | 27 | 0.0122 | 9 | 2 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 144 | 4009.2175 | 90.0 | 240.0 | 3531.0175 | 16.7051 | 0.2208 | 65.5034 | 90.0 | 80.0 | False | 2 | 6 | 1 | 1 | 38 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2014_early_cap_I90_no_transfer_daily.csv | SYA | 2014 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 1.0 | 38 | 38 | 38 | 0.0122 | 9 | 2 | -1496.9373 | 11 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 144 | 6240.2789 | 150.0 | 240.0 | 5696.0789 | 26.0012 | 0.5073 | 65.5034 | 90.0 | 80.0 | False | 4 | 6 | 1 | 1 | 24 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP16 I0/N40; DAP23 I0/N40; DAP30 I0/N40; DAP37 I0/N40; DAP77 I45/N0; DAP104 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2014_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2014 | early_cap_I90_stress_trigger_transfer | 60.0 | 0.0 | 2 | 0.9886 | 25 | 25 | 24 | 0.0122 | 9 | 2 | 734.1241 | -3 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 141 | 7951.8073 | 150.0 | 240.0 | 7407.6073 | 33.1325 | 0.7774 | 65.25 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 10 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I15/N80; DAP29 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2015_original_replay_daily.csv | SYA | 2015 | original_replay | 0.0 | 0.0 | 0 | 0.6382 | 10 | 10 | 10 | 0.0122 | 5 | 2 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 141 | 3326.5918 | 90.0 | 240.0 | 2848.3918 | 13.8608 | 0.1127 | 65.25 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 20 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N80; DAP29 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2015_early_cap_I90_no_transfer_daily.csv | SYA | 2015 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.9442 | 20 | 20 | 20 | 0.0122 | 5 | 2 | -4625.2155 | 10 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 141 | 10031.7389 | 150.0 | 240.0 | 9487.5389 | 41.7989 | 1.2501 | 209.3111 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 6 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N80; DAP29 I0/N40; DAP82 I45/N0; DAP92 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2015_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2015 | early_cap_I90_stress_trigger_transfer | 60.0 | 0.0 | 2 | 0.6578 | 6 | 6 | 6 | 0.0122 | 5 | 2 | 2079.9316 | -4 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 141 | 7998.5632 | 150.0 | 240.0 | 7454.3632 | 33.3273 | 0.7858 | 66.1835 | 90.0 | 80.0 | False | 4 | 6 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP64 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2016_original_replay_daily.csv | SYA | 2016 | original_replay | 0.0 | 0.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 141 | 8024.4934 | 105.0 | 240.0 | 7529.7934 | 33.4354 | 0.8394 | 66.1837 | 90.0 | 80.0 | False | 3 | 6 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP64 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2016_early_cap_I90_no_transfer_daily.csv | SYA | 2016 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 25.9302 | 0 | -45.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 141 | 8024.4934 | 105.0 | 240.0 | 7529.7934 | 33.4354 | 0.8394 | 66.1837 | 90.0 | 80.0 | False | 3 | 6 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP64 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2016_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2016 | early_cap_I90_stress_trigger_transfer | 45.0 | 45.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0152 | 8 | 4 | 25.9302 | 0 | -45.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 130 | 5204.1901 | 150.0 | 240.0 | 4659.9901 | 21.6841 | 0.3437 | 65.6529 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 31 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I15/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2017_original_replay_daily.csv | SYA | 2017 | original_replay | 0.0 | 0.0 | 0 | 0.9491 | 31 | 31 | 31 | 0.0144 | 7 | 3 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 130 | 3558.2794 | 90.0 | 240.0 | 3080.0794 | 14.8262 | 0.1497 | 65.6529 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 40 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2017_early_cap_I90_no_transfer_daily.csv | SYA | 2017 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 1.0 | 40 | 40 | 40 | 0.0144 | 7 | 3 | -1645.9106 | 9 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 130 | 5182.2595 | 150.0 | 240.0 | 4638.0595 | 21.5927 | 0.3402 | 65.6529 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 28 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80; DAP54 I45/N0; DAP70 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2017_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2017 | early_cap_I90_stress_trigger_transfer | 60.0 | 0.0 | 2 | 0.9976 | 28 | 28 | 28 | 0.0144 | 7 | 3 | -21.9305 | -3 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 129 | 7321.0339 | 150.0 | 240.0 | 6776.8339 | 30.5043 | 0.6788 | 66.2814 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 8 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I15/N80; DAP29 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2018_original_replay_daily.csv | SYA | 2018 | original_replay | 0.0 | 0.0 | 0 | 0.7918 | 8 | 8 | 8 | 0.017 | 9 | 4 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 129 | 5956.5118 | 90.0 | 240.0 | 5478.3118 | 24.8188 | 0.5284 | 65.5035 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 14 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N80; DAP29 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2018_early_cap_I90_no_transfer_daily.csv | SYA | 2018 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.9481 | 14 | 14 | 14 | 0.017 | 8 | 4 | -1364.5221 | 6 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 129 | 8238.8855 | 150.0 | 240.0 | 7694.6855 | 34.3287 | 0.8518 | 94.296 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 4 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N80; DAP29 I0/N40; DAP76 I45/N0; DAP104 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2018_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2018 | early_cap_I90_stress_trigger_transfer | 60.0 | 0.0 | 2 | 0.5684 | 4 | 4 | 4 | 0.017 | 8 | 4 | 917.8516 | -4 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 140 | 8554.1412 | 150.0 | 240.0 | 8009.9412 | 35.6423 | 0.873 | 65.6452 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 8 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I15/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2019_original_replay_daily.csv | SYA | 2019 | original_replay | 0.0 | 0.0 | 0 | 0.8779 | 8 | 8 | 8 | 0.013 | 6 | 3 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 140 | 6045.459 | 90.0 | 240.0 | 5567.259 | 25.1894 | 0.5426 | 65.6452 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 17 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2019_early_cap_I90_no_transfer_daily.csv | SYA | 2019 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.944 | 18 | 18 | 17 | 0.013 | 7 | 3 | -2508.6823 | 9 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 140 | 9905.8075 | 150.0 | 240.0 | 9361.6075 | 41.2742 | 1.1254 | 104.5279 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 7 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80; DAP66 I45/N0; DAP95 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2019_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2019 | early_cap_I90_stress_trigger_transfer | 60.0 | 0.0 | 2 | 0.829 | 7 | 7 | 7 | 0.013 | 6 | 3 | 1351.6663 | -1 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 6629.4525 | 150.0 | 240.0 | 6085.2525 | 27.6227 | 0.5691 | 65.8879 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 18 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I15/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2020_original_replay_daily.csv | SYA | 2020 | original_replay | 0.0 | 0.0 | 0 | 0.9282 | 18 | 18 | 18 | 0.0162 | 7 | 4 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 4366.2955 | 90.0 | 240.0 | 3888.0955 | 18.1929 | 0.2776 | 65.8879 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 28 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2020_early_cap_I90_no_transfer_daily.csv | SYA | 2020 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.9859 | 28 | 28 | 28 | 0.0435 | 8 | 5 | -2263.157 | 10 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 6998.244 | 150.0 | 240.0 | 6454.044 | 29.1594 | 0.6362 | 74.7021 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 16 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80; DAP73 I45/N0; DAP84 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2020_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2020 | early_cap_I90_stress_trigger_transfer | 60.0 | 0.0 | 2 | 0.8939 | 16 | 16 | 16 | 0.0162 | 7 | 4 | 368.7915 | -2 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 10437.9456 | 150.0 | 240.0 | 9893.7456 | 43.4914 | 1.1702 | 65.25 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I15/N80; DAP29 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2021_original_replay_daily.csv | SYA | 2021 | original_replay | 0.0 | 0.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0136 | 7 | 3 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 10024.6228 | 90.0 | 240.0 | 9546.4228 | 41.7693 | 1.1709 | 65.25 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 3 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N80; DAP29 I0/N40 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2021_early_cap_I90_no_transfer_daily.csv | SYA | 2021 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.5334 | 3 | 3 | 3 | 0.0136 | 7 | 3 | -413.3228 | 3 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 10286.4575 | 135.0 | 240.0 | 9758.7575 | 42.8602 | 1.1628 | 65.25 | 90.0 | 80.0 | False | 3 | 5 | 1 | 1 | 2 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N80; DAP29 I0/N40; DAP98 I45/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2021_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2021 | early_cap_I90_stress_trigger_transfer | 60.0 | 15.0 | 1 | 0.5334 | 2 | 2 | 2 | 0.0136 | 7 | 3 | -151.488 | 2 | -15.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 142 | 10898.3008 | 150.0 | 240.0 | 10354.1008 | 45.4096 | 1.2436 | 65.8589 | 90.0 | 80.0 | False | 4 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I15/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2022_original_replay_daily.csv | SYA | 2022 | original_replay | 0.0 | 0.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0122 | 6 | 2 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 142 | 11067.1313 | 90.0 | 240.0 | 10588.9313 | 46.113 | 1.3363 | 65.8589 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2022_early_cap_I90_no_transfer_daily.csv | SYA | 2022 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0122 | 6 | 2 | 168.8306 | 0 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 142 | 11067.1313 | 90.0 | 240.0 | 10588.9313 | 46.113 | 1.3363 | 65.8589 | 90.0 | 80.0 | False | 2 | 5 | 1 | 1 | 0 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N80 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2022_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2022 | early_cap_I90_stress_trigger_transfer | 60.0 | 60.0 | 0 | 0.0 | 0 | 0 | 0 | 0.0122 | 6 | 2 | 168.8306 | 0 | -60.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 10075.7513 | 150.0 | 240.0 | 9531.5513 | 41.9823 | 1.113 | 65.25 | 90.0 | 80.0 | False | 4 | 6 | 1 | 1 | 4 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I45/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP69 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2023_original_replay_daily.csv | SYA | 2023 | original_replay | 0.0 | 0.0 | 0 | 0.6336 | 4 | 4 | 4 | 0.016 | 6 | 3 | 0.0 | 0 | 0.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 8555.3644 | 105.0 | 240.0 | 8060.6644 | 35.6474 | 1.0359 | 178.8358 | 90.0 | 80.0 | False | 3 | 6 | 1 | 1 | 14 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP69 I15/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2023_early_cap_I90_no_transfer_daily.csv | SYA | 2023 | early_cap_I90_no_transfer | 0.0 | 0.0 | 0 | 0.8458 | 14 | 14 | 14 | 0.016 | 6 | 3 | -1520.387 | 10 | -45.0 |
| irrigation_reserve_counterfactual | irrigation_reserve_counterfactual_stress_aware_5k_seed0 | ok | 138 | 9419.5587 | 135.0 | 240.0 | 8891.8587 | 39.2482 | 1.0258 | 65.25 | 90.0 | 80.0 | False | 3 | 6 | 1 | 1 | 8 | 0 | DAP1 I45/N40; DAP8 I45/N40; DAP15 I0/N40; DAP22 I0/N40; DAP29 I0/N40; DAP36 I0/N40; DAP64 I45/N0 | not_a_model.zip | benchmark_results/040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual/daily_outputs/SYA_2023_early_cap_I90_stress_trigger_transfer_daily.csv | SYA | 2023 | early_cap_I90_stress_trigger_transfer | 45.0 | 0.0 | 1 | 0.7784 | 8 | 8 | 8 | 0.016 | 6 | 3 | -656.1926 | 4 | -15.0 |
