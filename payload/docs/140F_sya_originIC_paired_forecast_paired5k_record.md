# 140F SYA engineered forecast MaskablePPO record

## Design

- Reference run: `046_02_sya_originIC_binary_timing_ppo`.
- Controlled change: append normalized engineered short-term weather-forecast summaries to the PPO observation.
- Unchanged: base DSSAT observation, reward/safety logic, action grid, train/validation years, seed, and input profile.
- Forecast mode: `rolling_7d_perfect_hindcast`.
- Forecast source: `historical_WTH_as_perfect_rolling_7d_forecast`.
- Forecast features: `['rain_d1_norm', 'srad_d1_norm', 'tmax_d1_norm', 'tmin_d1_norm', 'rain_d2_norm', 'srad_d2_norm', 'tmax_d2_norm', 'tmin_d2_norm', 'rain_d3_norm', 'srad_d3_norm', 'tmax_d3_norm', 'tmin_d3_norm', 'rain_d4_norm', 'srad_d4_norm', 'tmax_d4_norm', 'tmin_d4_norm', 'rain_d5_norm', 'srad_d5_norm', 'tmax_d5_norm', 'tmin_d5_norm', 'rain_d6_norm', 'srad_d6_norm', 'tmax_d6_norm', 'tmin_d6_norm', 'rain_d7_norm', 'srad_d7_norm', 'tmax_d7_norm', 'tmin_d7_norm']`.
- Observation smoke audit: `benchmark_results/140F_sya_originIC_paired_forecast_paired5k/audits/140F_forecast_observation_smoke.csv`.
- Forecast calendar audit: `benchmark_results/140F_sya_originIC_paired_forecast_paired5k/audits/140F_forecast_calendar_audit.csv`.
- Output root: `benchmark_results/140F_sya_originIC_paired_forecast_paired5k`.

## 100K formal gate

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
- `smoke_forecast_features_match`: `True`
- `smoke_output_root`: `benchmark_results/140F_sya_originIC_paired_forecast_paired2k`
- `next_step_allowed`: `True`

## Year-level action and forecast-column audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   forecast_required_column_count |   forecast_present_column_count |   forecast_nonconstant_column_count | forecast_missing_columns   |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|---------------------------------:|--------------------------------:|------------------------------------:|:---------------------------|
|              2000 |   2014 | True           |         144 |                          0 |                        0 |                      7 |                                 6 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2015 | True           |         141 |                          0 |                        0 |                      6 |                                 5 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2016 | True           |         141 |                          0 |                        0 |                      7 |                                 6 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2017 | True           |         130 |                          0 |                        0 |                      7 |                                 6 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2018 | True           |         129 |                          0 |                        0 |                      6 |                                 5 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2019 | True           |         140 |                          0 |                        0 |                      6 |                                 5 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2020 | True           |         138 |                          0 |                        0 |                      8 |                                 7 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2021 | True           |         138 |                          0 |                        0 |                      7 |                                 6 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2022 | True           |         142 |                          0 |                        0 |                      7 |                                 6 |                               56 |                              56 |                                  56 |                            |
|              2000 |   2023 | True           |         138 |                          0 |                        0 |                      7 |                                 6 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2014 | True           |         144 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2015 | True           |         141 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2016 | True           |         141 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2017 | True           |         130 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2018 | True           |         129 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2019 | True           |         140 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2020 | True           |         138 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2021 | True           |         138 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2022 | True           |         142 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |
|              5000 |   2023 | True           |         138 |                          0 |                        0 |                      2 |                                 1 |                               56 |                              56 |                                  56 |                            |

## Normalized outputs

- `evaluation/140F_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/140F_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/140F_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `140F_engine_result.json` <- `042_10_result.json`
