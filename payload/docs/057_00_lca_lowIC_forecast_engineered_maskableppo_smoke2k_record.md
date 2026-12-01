# 057_00 LCA engineered forecast MaskablePPO record

## Design

- Reference run: `053_00_lca_lowIC_expanded_action_maskableppo`.
- Controlled change: append normalized engineered short-term weather-forecast summaries to the PPO observation.
- Unchanged: base DSSAT observation, reward/safety logic, action grid, train/validation years, seed, and input profile.
- Forecast mode: `engineered_perfect_hindcast_lookahead`.
- Forecast source: `historical_WTH_as_perfect_short_term_forecast`.
- Forecast features: `['rain_next3_norm', 'rain_next7_norm', 'rain_next14_norm', 'rain_past7_norm', 'tmean_next7_norm', 'tmax_mean_next7_norm', 'heat_days_next7_norm', 'srad_next7_norm', 'heavy_rain_next3_flag', 'dry_spell_next7_flag', 'n_leach_risk_next3_flag']`.
- Observation smoke audit: `benchmark_results/057_00_lca_lowIC_forecast_engineered_maskableppo_smoke2k/audits/057_00_forecast_observation_smoke.csv`.
- Forecast calendar audit: `benchmark_results/057_00_lca_lowIC_forecast_engineered_maskableppo_smoke2k/audits/057_00_forecast_calendar_audit.csv`.
- Output root: `benchmark_results/057_00_lca_lowIC_forecast_engineered_maskableppo_smoke2k`.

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
|              1000 |   2014 | True           |         102 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2015 | True           |          99 |                          0 |                        0 |                      3 |                                 2 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2016 | True           |          93 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2017 | True           |          94 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2018 | True           |          87 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2019 | True           |          92 |                          0 |                        0 |                      3 |                                 2 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2020 | True           |          92 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2021 | True           |          96 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2022 | True           |          95 |                          0 |                        0 |                      1 |                                 0 |                               22 |                              22 |                                  22 |                            |
|              1000 |   2023 | True           |          88 |                          0 |                        0 |                      3 |                                 2 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2014 | True           |         102 |                          0 |                        0 |                      7 |                                 6 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2015 | True           |          99 |                          0 |                        0 |                      7 |                                 6 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2016 | True           |          93 |                          0 |                        0 |                      6 |                                 5 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2017 | True           |          94 |                          0 |                        0 |                      6 |                                 5 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2018 | True           |          87 |                          0 |                        0 |                      5 |                                 4 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2019 | True           |          92 |                          0 |                        0 |                      6 |                                 5 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2020 | True           |          92 |                          0 |                        0 |                      6 |                                 5 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2021 | True           |          96 |                          0 |                        0 |                      7 |                                 6 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2022 | True           |          95 |                          0 |                        0 |                      6 |                                 5 |                               22 |                              22 |                                  22 |                            |
|              2000 |   2023 | True           |          88 |                          0 |                        0 |                      6 |                                 5 |                               22 |                              22 |                                  22 |                            |

## Normalized outputs

- `evaluation/057_00_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/057_00_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/057_00_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `057_00_engine_result.json` <- `042_10_result.json`
