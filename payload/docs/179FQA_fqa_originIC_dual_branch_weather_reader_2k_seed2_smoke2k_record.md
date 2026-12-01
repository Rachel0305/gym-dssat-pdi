# 179FQA FQA SY weather framework transfer

- Phase: `2K smoke`; output: `benchmark_results/179FQA_fqa_originIC_dual_branch_weather_reader_2k_seed2_smoke2k`.
- Reward, safety, action grid, station years and PPO settings are held fixed.
- Weather enabled: `True`; mode: `rolling_7d_actionable_prefix_encoding`.

## gate

- `final_checkpoint`: `2000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `True`
- `not_all_positive_actions_at_dap1`: `True`
- `forecast_columns_present`: `True`
- `forecast_columns_vary_within_seasons`: `True`
- `next_step_allowed`: `True`

## action audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   forecast_required_column_count |   forecast_present_column_count |   forecast_nonconstant_column_count | forecast_missing_columns   |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|---------------------------------:|--------------------------------:|------------------------------------:|:---------------------------|
|              1000 |   2014 | True           |         114 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2015 | True           |         106 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2016 | True           |         101 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2017 | True           |         104 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2018 | True           |          83 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2019 | True           |         113 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2020 | True           |         107 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2021 | True           |         107 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2022 | True           |         102 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2023 | True           |          99 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2014 | True           |         114 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2015 | True           |         106 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2016 | True           |         101 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2017 | True           |         104 |                          0 |                        0 |                      6 |                                 5 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2018 | True           |          83 |                          0 |                        0 |                      6 |                                 5 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2019 | True           |         113 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2020 | True           |         107 |                          0 |                        0 |                      6 |                                 5 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2021 | True           |         107 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2022 | True           |         102 |                          0 |                        0 |                      6 |                                 5 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2023 | True           |          99 |                          0 |                        0 |                      6 |                                 5 |                               24 |                              24 |                                  22 |                            |
