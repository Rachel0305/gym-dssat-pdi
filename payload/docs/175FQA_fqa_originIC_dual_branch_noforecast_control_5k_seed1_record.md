# 175FQA FQA SY weather framework transfer

- Phase: `100K formal`; output: `benchmark_results/175FQA_fqa_originIC_dual_branch_noforecast_control_5k_seed1`.
- Reward, safety, action grid, station years and PPO settings are held fixed.
- Weather enabled: `False`; mode: `matched_architecture_zero_weather_control`.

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

## smoke verification

- `smoke_result_exists`: `True`
- `smoke_manifest_exists`: `True`
- `status_completed_smoke`: `True`
- `smoke_gate_passed`: `True`
- `isolation_passed`: `True`
- `next_step_allowed`: `True`

## action audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   forecast_required_column_count |   forecast_present_column_count | zero_weather_columns_all_zero   |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|---------------------------------:|--------------------------------:|:--------------------------------|
|              2000 |   2014 | True           |         114 |                          0 |                        0 |                     16 |                                15 |                               24 |                              24 | True                            |
|              2000 |   2015 | True           |         106 |                          0 |                        0 |                     15 |                                14 |                               24 |                              24 | True                            |
|              2000 |   2016 | True           |         101 |                          0 |                        0 |                     14 |                                13 |                               24 |                              24 | True                            |
|              2000 |   2017 | True           |         104 |                          0 |                        0 |                     15 |                                14 |                               24 |                              24 | True                            |
|              2000 |   2018 | True           |          83 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 | True                            |
|              2000 |   2019 | True           |         113 |                          0 |                        0 |                     16 |                                15 |                               24 |                              24 | True                            |
|              2000 |   2020 | True           |         107 |                          0 |                        0 |                     15 |                                14 |                               24 |                              24 | True                            |
|              2000 |   2021 | True           |         107 |                          0 |                        0 |                     15 |                                14 |                               24 |                              24 | True                            |
|              2000 |   2022 | True           |         102 |                          0 |                        0 |                     14 |                                13 |                               24 |                              24 | True                            |
|              2000 |   2023 | True           |          99 |                          0 |                        0 |                     14 |                                13 |                               24 |                              24 | True                            |
|              5000 |   2014 | True           |         114 |                          0 |                        0 |                      4 |                                 3 |                               24 |                              24 | True                            |
|              5000 |   2015 | True           |         106 |                          0 |                        0 |                      4 |                                 3 |                               24 |                              24 | True                            |
|              5000 |   2016 | True           |         101 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 | True                            |
|              5000 |   2017 | True           |         104 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 | True                            |
|              5000 |   2018 | True           |          83 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 | True                            |
|              5000 |   2019 | True           |         113 |                          0 |                        0 |                      4 |                                 3 |                               24 |                              24 | True                            |
|              5000 |   2020 | True           |         107 |                          0 |                        0 |                      4 |                                 3 |                               24 |                              24 | True                            |
|              5000 |   2021 | True           |         107 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 | True                            |
|              5000 |   2022 | True           |         102 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 | True                            |
|              5000 |   2023 | True           |          99 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 | True                            |
