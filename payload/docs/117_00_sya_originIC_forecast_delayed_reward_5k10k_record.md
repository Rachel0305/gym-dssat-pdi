# 117_00 SYA engineered forecast MaskablePPO record

## Design

- Reference run: `046_06_sya_originIC_046_10_sya_originIC_expanded_action_maskableppo_nstd050_minimal_auto_nstd050_minimal_five_scenario_daily_ckpt100000_auto_nstd050_minimal_run_auto_nstd050_minimal`.
- Controlled change: append normalized engineered short-term weather-forecast summaries to the PPO observation.
- Unchanged: base DSSAT observation, reward/safety logic, action grid, train/validation years, seed, and input profile.
- Forecast mode: `rolling_7d_compact_perfect_hindcast`.
- Forecast source: `historical_WTH_as_perfect_rolling_7d_forecast`.
- Forecast features: `['rain_next7_norm', 'tmax_mean_next7_norm', 'dry_spell_next7_flag']`.
- Observation smoke audit: `benchmark_results/117_00_sya_originIC_forecast_delayed_reward_5k10k/audits/117_00_forecast_observation_smoke.csv`.
- Forecast calendar audit: `benchmark_results/117_00_sya_originIC_forecast_delayed_reward_5k10k/audits/117_00_forecast_calendar_audit.csv`.
- Output root: `benchmark_results/117_00_sya_originIC_forecast_delayed_reward_5k10k`.

## 2K smoke gate

- `final_checkpoint`: `10000`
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
|              2000 |   2014 | True           |         144 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2015 | True           |         141 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2016 | True           |         141 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2017 | True           |         130 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2018 | True           |         129 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2019 | True           |         140 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2020 | True           |         138 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2021 | True           |         138 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2022 | True           |         142 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              2000 |   2023 | True           |         138 |                          0 |                        0 |                     13 |                                12 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2014 | True           |         144 |                          0 |                        0 |                     10 |                                 9 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2015 | True           |         141 |                          0 |                        0 |                     10 |                                 9 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2016 | True           |         141 |                          0 |                        0 |                     10 |                                 9 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2017 | True           |         130 |                          0 |                        0 |                     12 |                                11 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2018 | True           |         129 |                          0 |                        0 |                     11 |                                10 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2019 | True           |         140 |                          0 |                        0 |                     10 |                                 9 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2020 | True           |         138 |                          0 |                        0 |                     12 |                                11 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2021 | True           |         138 |                          0 |                        0 |                     12 |                                11 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2022 | True           |         142 |                          0 |                        0 |                     12 |                                11 |                                6 |                               6 |                                   6 |                            |
|              5000 |   2023 | True           |         138 |                          0 |                        0 |                     11 |                                10 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2014 | True           |         144 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2015 | True           |         141 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2016 | True           |         141 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2017 | True           |         130 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2018 | True           |         129 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2019 | True           |         140 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2020 | True           |         138 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2021 | True           |         138 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2022 | True           |         142 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |
|             10000 |   2023 | True           |         138 |                          0 |                        0 |                     15 |                                14 |                                6 |                               6 |                                   6 |                            |

## Normalized outputs

- `evaluation/117_00_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/117_00_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/117_00_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `117_00_engine_result.json` <- `042_10_result.json`
