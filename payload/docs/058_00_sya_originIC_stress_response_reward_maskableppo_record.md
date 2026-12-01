# 058_00 SYA stress-response reward MaskablePPO record

## Design

- Reference run: `046_10_sya_originIC_expanded_action_maskableppo`.
- Controlled change: add local SWFAC/NSTRES response reward shaping.
- Unchanged: weather features, observation contract, action grid, train/validation years, seed, and first-pass safety constraints.
- Reward config: `{'enabled': True, 'reward_scale': 0.001, 'water_stress_threshold': 0.05, 'nitrogen_stress_threshold': 0.05, 'water_response_start_dap': 31, 'water_response_end_dap': 150, 'nitrogen_response_start_dap': 31, 'nitrogen_response_end_dap': 90, 'water_response_bonus_unscaled': 25.0, 'nitrogen_response_bonus_unscaled': 60.0, 'missed_water_stress_penalty_unscaled': 35.0, 'missed_nitrogen_stress_penalty_unscaled': 80.0, 'low_stress_irrigation_penalty_per_mm_unscaled': 0.35, 'low_stress_nitrogen_penalty_per_kg_unscaled': 2.0, 'post_step_water_stress_penalty_coef_unscaled': 25.0, 'post_step_nitrogen_stress_penalty_coef_unscaled': 45.0, 'dap1_positive_action_penalty_unscaled': 20.0, 'note': 'Reward-only stress-response shaping. No weather, no observation change, no action-grid change, and no DAP90 nitrogen safety override in this first branch.'}`.
- Output root: `benchmark_results/058_00_sya_originIC_stress_response_reward_maskableppo`.

## Post-run audit summary

Conclusion: `058_00` is not promoted as a replacement for the accepted SYA PPO result. The reward wrapper executed correctly, but the retrained policy did not improve the accepted no-forecast `046_10` PPO endpoint and did not learn an auto-0.05-like nitrogen response pattern.

Reference for comparison: accepted SYA PPO from `046_06` / `046_10`, mean yield `10072.7 kg/ha`, mean `PFP_N 42.66`. Native 058 training summaries do not contain `WP_ET`, so final WP_ET non-inferiority would require a later five-scenario replay if this branch were reconsidered.

| checkpoint | mean yield | mean I | mean N | mean PFP_N | yield gap vs accepted PPO | PFP_N gap vs accepted PPO | stress reward nonzero days | water-stress action days | N-stress action days | interpretation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 25000 | 9987.200 | 240.0 | 240.0 | 41.613 | -85.500 | -1.047 | 108 | 10 | 0 | closest yield, still worse than accepted PPO |
| 50000 | 9248.367 | 88.5 | 240.0 | 38.535 | -824.333 | -4.125 | 80 | 10 | 0 | poor yield and PFP_N |
| 75000 | 9860.201 | 127.5 | 240.0 | 41.084 | -212.499 | -1.576 | 48 | 10 | 0 | still inferior |
| 100000 | 9354.905 | 82.5 | 220.0 | 42.914 | -717.795 | +0.254 | 70 | 10 | 0 | PFP_N slightly higher only because yield and N both lower; yield unacceptable |

Mechanism audit:

- Daily files exist for all 10 validation years and all actions stayed on the declared 16-action grid.
- Stress-response reward columns are present and active.
- `nitrogen_stress_action_days` is `0` at every checkpoint; the policy did not learn the desired "apply N after NSTRES stress appears" behavior.
- Nitrogen remained mostly early: mean `nitrogen_dap1_30` is `200-240 kg/ha` and later N is nearly absent.
- The branch is useful as a negative reward-shaping audit: adding the current SWFAC/NSTRES process reward alone is insufficient for SYA originIC.

Posthoc checkpoint audit CSV: `benchmark_results/058_00_sya_originIC_stress_response_reward_maskableppo/audits/058_00_posthoc_checkpoint_audit_summary.csv`.

## 100K formal gate

- `final_checkpoint`: `100000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `True`
- `not_all_positive_actions_at_dap1`: `True`
- `stress_reward_columns_present`: `True`
- `stress_reward_active`: `True`
- `next_step_allowed`: `True`

## Formal smoke verification

- `smoke_result_exists`: `True`
- `smoke_manifest_exists`: `True`
- `smoke_status_completed`: `True`
- `smoke_gate_passed`: `True`
- `smoke_timesteps_match`: `True`
- `smoke_checkpoints_match`: `True`
- `smoke_input_profile_match`: `True`
- `smoke_station_match`: `True`
- `smoke_actions_match`: `True`
- `smoke_reward_match`: `True`
- `smoke_output_root`: `benchmark_results/058_00_sya_originIC_stress_response_reward_maskableppo_smoke2k`
- `next_step_allowed`: `True`

## Year-level action and reward audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   stress_reward_required_column_count |   stress_reward_present_column_count |   stress_reward_nonzero_days |   stress_reward_sum_unscaled |   water_stress_action_days |   nitrogen_stress_action_days |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|--------------------------------------:|-------------------------------------:|-----------------------------:|-----------------------------:|---------------------------:|------------------------------:|
|             25000 |   2014 | True           |         144 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2015 | True           |         141 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2016 | True           |         141 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2017 | True           |         130 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2018 | True           |         129 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2019 | True           |         140 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2020 | True           |         138 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2021 | True           |         138 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             25000 |   2022 | True           |         142 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           18 |                    -139.982  |                          1 |                             0 |
|             25000 |   2023 | True           |         138 |                          0 |                        0 |                     13 |                                12 |                                     6 |                                    6 |                           10 |                     -77.75   |                          1 |                             0 |
|             50000 |   2014 | True           |         144 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           25 |                    -860.14   |                          1 |                             0 |
|             50000 |   2015 | True           |         141 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|             50000 |   2016 | True           |         141 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|             50000 |   2017 | True           |         130 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           26 |                   -1037.23   |                          1 |                             0 |
|             50000 |   2018 | True           |         129 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            5 |                     -47.6573 |                          1 |                             0 |
|             50000 |   2019 | True           |         140 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|             50000 |   2020 | True           |         138 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           12 |                    -345.07   |                          1 |                             0 |
|             50000 |   2021 | True           |         138 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|             50000 |   2022 | True           |         142 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|             50000 |   2023 | True           |         138 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|             75000 |   2014 | True           |         144 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                           12 |                    -331.439  |                          1 |                             0 |
|             75000 |   2015 | True           |         141 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                     -35.75   |                          1 |                             0 |
|             75000 |   2016 | True           |         141 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            3 |                     -41      |                          1 |                             0 |
|             75000 |   2017 | True           |         130 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           16 |                    -409.61   |                          1 |                             0 |
|             75000 |   2018 | True           |         129 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                     -35.75   |                          1 |                             0 |
|             75000 |   2019 | True           |         140 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                     -35.75   |                          1 |                             0 |
|             75000 |   2020 | True           |         138 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            3 |                     -41      |                          1 |                             0 |
|             75000 |   2021 | True           |         138 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            3 |                     -41      |                          1 |                             0 |
|             75000 |   2022 | True           |         142 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            2 |                     -35.75   |                          1 |                             0 |
|             75000 |   2023 | True           |         138 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            3 |                     -41      |                          1 |                             0 |
|            100000 |   2014 | True           |         144 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                           24 |                    -836.657  |                          1 |                             0 |
|            100000 |   2015 | True           |         141 |                          0 |                        0 |                      4 |                                 3 |                                     6 |                                    6 |                            1 |                     -20      |                          1 |                             0 |
|            100000 |   2016 | True           |         141 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|            100000 |   2017 | True           |         130 |                          0 |                        0 |                      4 |                                 3 |                                     6 |                                    6 |                           22 |                    -836.446  |                          1 |                             0 |
|            100000 |   2018 | True           |         129 |                          0 |                        0 |                      4 |                                 3 |                                     6 |                                    6 |                            1 |                     -20      |                          1 |                             0 |
|            100000 |   2019 | True           |         140 |                          0 |                        0 |                      4 |                                 3 |                                     6 |                                    6 |                            5 |                     -69.3256 |                          1 |                             0 |
|            100000 |   2020 | True           |         138 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                           10 |                    -267.699  |                          1 |                             0 |
|            100000 |   2021 | True           |         138 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |
|            100000 |   2022 | True           |         142 |                          0 |                        0 |                      4 |                                 3 |                                     6 |                                    6 |                            1 |                     -20      |                          1 |                             0 |
|            100000 |   2023 | True           |         138 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            2 |                    -105.25   |                          1 |                             0 |

## Normalized outputs

- `evaluation/058_00_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/058_00_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/058_00_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `058_00_engine_result.json` <- `042_10_result.json`
