# 172YCA YCA SY weather framework transfer

- Phase: `100K formal`; output: `benchmark_results/172YCA_yca_lowIC_dual_branch_weather_reader_5k_seed1`.
- Reward, safety, action grid, station years and PPO settings are held fixed.
- Weather enabled: `True`; mode: `rolling_7d_actionable_prefix_encoding`.

## gate

- `final_checkpoint`: `5000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `False`
- `not_all_positive_actions_at_dap1`: `False`
- `forecast_columns_present`: `True`
- `forecast_columns_vary_within_seasons`: `True`
- `next_step_allowed`: `False`

## smoke verification

- `smoke_result_exists`: `True`
- `smoke_manifest_exists`: `True`
- `status_completed_smoke`: `True`
- `smoke_gate_passed`: `True`
- `isolation_passed`: `True`
- `next_step_allowed`: `True`

## action audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   forecast_required_column_count |   forecast_present_column_count |   forecast_nonconstant_column_count | forecast_missing_columns   |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|---------------------------------:|--------------------------------:|------------------------------------:|:---------------------------|
|              2000 |   2014 | True           |          93 |                          0 |                        0 |                      2 |                                 1 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2015 | True           |         108 |                          0 |                        0 |                      2 |                                 1 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2016 | True           |          99 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2017 | True           |         101 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2018 | True           |          93 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2019 | True           |          93 |                          0 |                        0 |                      2 |                                 1 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2020 | True           |         104 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2021 | True           |         104 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2022 | True           |         102 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2023 | True           |          97 |                          0 |                        0 |                      3 |                                 2 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2014 | True           |         107 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2015 | True           |         108 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2016 | True           |          99 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2017 | True           |         101 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2018 | True           |          93 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2019 | True           |         101 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2020 | True           |         104 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2021 | True           |         104 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2022 | True           |         102 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2023 | True           |          97 |                          0 |                        0 |                      0 |                                 0 |                               24 |                              24 |                                  22 |                            |
