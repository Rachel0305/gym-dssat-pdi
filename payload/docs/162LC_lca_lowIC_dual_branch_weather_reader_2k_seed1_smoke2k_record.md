# 162LC LCA engineered forecast MaskablePPO record

## Design

- Reference run: `155LC_lca_lowIC_dual_branch_weather_reader_smoke2k`.
- Controlled change: append normalized engineered short-term weather-forecast summaries to the PPO observation.
- Unchanged: base DSSAT observation, reward/safety logic, action grid, train/validation years, seed, and input profile.
- Forecast mode: `rolling_7d_actionable_prefix_encoding`.
- Forecast source: `historical_WTH_as_perfect_rolling_7d_forecast`.
- Forecast features: `['rain_next1_norm', 'rain_next3_norm', 'rain_next7_norm', 'rain_max_next7_norm', 'rain_days_next7_norm', 'first_rain_lead_norm', 'tmax_mean_next7_norm', 'tmax_max_next7_norm', 'tmin_mean_next7_norm', 'srad_mean_next7_norm', 'valid_days_next7_norm', 'dry_spell_next7_flag']`.
- Observation smoke audit: `benchmark_results/162LC_lca_lowIC_dual_branch_weather_reader_2k_seed1_smoke2k/audits/162LC_forecast_observation_smoke.csv`.
- Forecast calendar audit: `benchmark_results/162LC_lca_lowIC_dual_branch_weather_reader_2k_seed1_smoke2k/audits/162LC_forecast_calendar_audit.csv`.
- Output root: `benchmark_results/162LC_lca_lowIC_dual_branch_weather_reader_2k_seed1_smoke2k`.

## 2K smoke gate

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

## Year-level action and forecast-column audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   forecast_required_column_count |   forecast_present_column_count |   forecast_nonconstant_column_count | forecast_missing_columns   |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|---------------------------------:|--------------------------------:|------------------------------------:|:---------------------------|
|              1000 |   2014 | True           |         102 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2015 | True           |          99 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2016 | True           |          93 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2017 | True           |          94 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2018 | True           |          87 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2019 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2020 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2021 | True           |          96 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2022 | True           |          95 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              1000 |   2023 | True           |          88 |                          0 |                        0 |                      7 |                                 6 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2014 | True           |         102 |                          0 |                        0 |                     14 |                                13 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2015 | True           |          99 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2016 | True           |          93 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2017 | True           |          94 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2018 | True           |          87 |                          0 |                        0 |                      9 |                                 8 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2019 | True           |          92 |                          0 |                        0 |                     11 |                                10 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2020 | True           |          92 |                          0 |                        0 |                      8 |                                 7 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2021 | True           |          96 |                          0 |                        0 |                     10 |                                 9 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2022 | True           |          95 |                          0 |                        0 |                     11 |                                10 |                               24 |                              24 |                                  22 |                            |
|              2000 |   2023 | True           |          88 |                          0 |                        0 |                     11 |                                10 |                               24 |                              24 |                                  22 |                            |

## Normalized outputs

- `evaluation/162LC_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/162LC_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/162LC_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `162LC_engine_result.json` <- `042_10_result.json`
