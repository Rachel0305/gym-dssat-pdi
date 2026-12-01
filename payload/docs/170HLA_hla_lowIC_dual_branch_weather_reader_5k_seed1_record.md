# 170HLA HLA SY weather framework transfer

- Phase: `100K formal`; output: `benchmark_results/170HLA_hla_lowIC_dual_branch_weather_reader_5k_seed1`.
- Reward, safety, action grid, station years and PPO settings are held fixed.
- Weather enabled: `True`; mode: `rolling_7d_actionable_prefix_encoding`.

## gate

- `final_checkpoint`: `5000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `True`
- `not_all_positive_actions_at_dap1`: `True`
- `forecast_columns_present`: `True`
- `forecast_columns_vary_within_seasons`: `True`
- `next_step_allowed`: `True`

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
|              2000 |   2014 | True           |         146 |                          0 |                        0 |                     10 |                                 9 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2015 | True           |         162 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2016 | True           |         138 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2017 | True           |         147 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2018 | True           |         134 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2019 | True           |         150 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2020 | True           |         142 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2021 | True           |         137 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2022 | True           |         141 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2023 | True           |         135 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2014 | True           |         146 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2015 | True           |         162 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2016 | True           |         138 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2017 | True           |         147 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2018 | True           |         134 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2019 | True           |         150 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2020 | True           |         142 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2021 | True           |         137 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2022 | True           |         141 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
|              5000 |   2023 | True           |         135 |                          0 |                        0 |                     12 |                                11 |                               24 |                              24 |                                  22 |                            |
