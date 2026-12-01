# 059_00 LCA stress-response reward MaskablePPO record

## Design

- Reference run: `053_00_lca_lowIC_expanded_action_maskableppo`.
- Controlled change: add local SWFAC/NSTRES response reward shaping.
- Unchanged: weather features, observation contract, action grid, train/validation years, seed, and first-pass safety constraints.
- Reward config: `{'enabled': True, 'reward_scale': 0.001, 'water_stress_threshold': 0.05, 'nitrogen_stress_threshold': 0.05, 'water_response_start_dap': 31, 'water_response_end_dap': 150, 'nitrogen_response_start_dap': 31, 'nitrogen_response_end_dap': 90, 'water_response_bonus_unscaled': 25.0, 'nitrogen_response_bonus_unscaled': 60.0, 'missed_water_stress_penalty_unscaled': 35.0, 'missed_nitrogen_stress_penalty_unscaled': 80.0, 'low_stress_irrigation_penalty_per_mm_unscaled': 0.35, 'low_stress_nitrogen_penalty_per_kg_unscaled': 2.0, 'post_step_water_stress_penalty_coef_unscaled': 25.0, 'post_step_nitrogen_stress_penalty_coef_unscaled': 45.0, 'dap1_positive_action_penalty_unscaled': 20.0, 'note': 'Reward-only stress-response shaping. No weather, no observation change, no action-grid change, and no DAP90 nitrogen safety override in this first branch.'}`.
- Output root: `benchmark_results/059_00_lca_lowIC_stress_response_reward_maskableppo_smoke2k`.

## 2K smoke gate

- `final_checkpoint`: `2000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `True`
- `not_all_positive_actions_at_dap1`: `True`
- `stress_reward_columns_present`: `True`
- `stress_reward_active`: `True`
- `next_step_allowed`: `True`

## Year-level action and reward audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   stress_reward_required_column_count |   stress_reward_present_column_count |   stress_reward_nonzero_days |   stress_reward_sum_unscaled |   water_stress_action_days |   nitrogen_stress_action_days |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|--------------------------------------:|-------------------------------------:|-----------------------------:|-----------------------------:|---------------------------:|------------------------------:|
|              1000 |   2014 | True           |         102 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            5 |                     -77.75   |                          1 |                             0 |
|              1000 |   2015 | True           |          99 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                     -80.913  |                          1 |                             0 |
|              1000 |   2016 | True           |          93 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            4 |                     -62      |                          1 |                             0 |
|              1000 |   2017 | True           |          94 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            7 |                     -81.4934 |                          2 |                             0 |
|              1000 |   2018 | True           |          87 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                           10 |                    -255.548  |                          1 |                             0 |
|              1000 |   2019 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            9 |                     -84.6012 |                          2 |                             0 |
|              1000 |   2020 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            4 |                     -62      |                          1 |                             0 |
|              1000 |   2021 | True           |          96 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            5 |                     -77.75   |                          1 |                             0 |
|              1000 |   2022 | True           |          95 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            4 |                     -62      |                          1 |                             0 |
|              1000 |   2023 | True           |          88 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            6 |                     -64.7865 |                          2 |                             0 |
|              2000 |   2014 | True           |         102 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                    -152.5    |                          1 |                             0 |
|              2000 |   2015 | True           |          99 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            7 |                    -155.663  |                          1 |                             0 |
|              2000 |   2016 | True           |          93 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            5 |                    -142      |                          1 |                             0 |
|              2000 |   2017 | True           |          94 |                          0 |                        0 |                     10 |                                 9 |                                     6 |                                    6 |                           10 |                    -114.868  |                          2 |                             0 |
|              2000 |   2018 | True           |          87 |                          0 |                        0 |                     10 |                                 9 |                                     6 |                                    6 |                           12 |                    -247.431  |                          1 |                             0 |
|              2000 |   2019 | True           |          92 |                          0 |                        0 |                     10 |                                 9 |                                     6 |                                    6 |                           11 |                     -99.892  |                          2 |                             0 |
|              2000 |   2020 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            5 |                    -142      |                          1 |                             0 |
|              2000 |   2021 | True           |          96 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                    -152.5    |                          1 |                             0 |
|              2000 |   2022 | True           |          95 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                    -142      |                          1 |                             0 |
|              2000 |   2023 | True           |          88 |                          0 |                        0 |                     10 |                                 9 |                                     6 |                                    6 |                            9 |                     -97.9876 |                          2 |                             0 |

## Normalized outputs

- `evaluation/059_00_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/059_00_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/059_00_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `059_00_engine_result.json` <- `042_10_result.json`
