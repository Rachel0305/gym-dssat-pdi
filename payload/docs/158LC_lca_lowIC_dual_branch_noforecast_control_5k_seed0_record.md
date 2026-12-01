# 158LC LC matched-architecture 无预报对照记录

## 设计

- 保留 LC-E2 的 26 维基础分支 + 12 维天气分支，输出 96 维 latent。
- 12 个天气分支输入固定为 0，不读取天气数据。
- reward、动作网格、安全约束、lowIC 输入、年份和 PPO 设置保持不变。
- 当前阶段：`100K formal`；输出目录：`benchmark_results/158LC_lca_lowIC_dual_branch_noforecast_control_5k_seed0`。

## gate

- `final_checkpoint`: `5000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `True`
- `not_all_positive_actions_at_dap1`: `True`
- `zero_weather_columns_present_and_all_zero`: `True`
- `next_step_allowed`: `True`

## zero-weather audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   forecast_required_column_count |   forecast_present_column_count | zero_weather_columns_all_zero   |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|---------------------------------:|--------------------------------:|:--------------------------------|
|              2000 |   2014 | True           |         102 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 | True                            |
|              2000 |   2015 | True           |          99 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 | True                            |
|              2000 |   2016 | True           |          93 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              2000 |   2017 | True           |          94 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              2000 |   2018 | True           |          87 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              2000 |   2019 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              2000 |   2020 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              2000 |   2021 | True           |          96 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 | True                            |
|              2000 |   2022 | True           |          95 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              2000 |   2023 | True           |          88 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 | True                            |
|              5000 |   2014 | True           |         102 |                          0 |                        0 |                     10 |                                 9 |                               24 |                              24 | True                            |
|              5000 |   2015 | True           |          99 |                          0 |                        0 |                     10 |                                 9 |                               24 |                              24 | True                            |
|              5000 |   2016 | True           |          93 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |
|              5000 |   2017 | True           |          94 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |
|              5000 |   2018 | True           |          87 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |
|              5000 |   2019 | True           |          92 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |
|              5000 |   2020 | True           |          92 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |
|              5000 |   2021 | True           |          96 |                          0 |                        0 |                     10 |                                 9 |                               24 |                              24 | True                            |
|              5000 |   2022 | True           |          95 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |
|              5000 |   2023 | True           |          88 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 | True                            |

## 解释边界

- 这是与 LC-E2 同结构的无天气信号对照，不是最终 forecast 优势证明。
- 只有 E2 在同 checkpoint、同 seed 下优于本对照，才支持天气信号具有额外价值。

## smoke verification

- `smoke_result_exists`: `True`
- `smoke_manifest_exists`: `True`
- `smoke_status_completed`: `True`
- `smoke_gate_passed`: `True`
- `smoke_timesteps_match`: `True`
- `smoke_checkpoints_match`: `True`
- `smoke_input_profile_match`: `True`
- `smoke_station_match`: `True`
- `smoke_actions_match`: `True`
- `smoke_forecast_features_match`: `True`
- `smoke_output_root`: `benchmark_results/158LC_lca_lowIC_dual_branch_noforecast_control_5k_seed0_smoke2k`
- `next_step_allowed`: `True`
