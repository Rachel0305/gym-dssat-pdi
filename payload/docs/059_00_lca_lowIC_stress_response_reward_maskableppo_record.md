# 059_00 LCA stress-response reward MaskablePPO record

## Design

- Reference run: `053_00_lca_lowIC_expanded_action_maskableppo`.
- Controlled change: add local SWFAC/NSTRES response reward shaping.
- Unchanged: weather features, observation contract, action grid, train/validation years, seed, and first-pass safety constraints.
- Reward config: `{'enabled': True, 'reward_scale': 0.001, 'water_stress_threshold': 0.05, 'nitrogen_stress_threshold': 0.05, 'water_response_start_dap': 31, 'water_response_end_dap': 150, 'nitrogen_response_start_dap': 31, 'nitrogen_response_end_dap': 90, 'water_response_bonus_unscaled': 25.0, 'nitrogen_response_bonus_unscaled': 60.0, 'missed_water_stress_penalty_unscaled': 35.0, 'missed_nitrogen_stress_penalty_unscaled': 80.0, 'low_stress_irrigation_penalty_per_mm_unscaled': 0.35, 'low_stress_nitrogen_penalty_per_kg_unscaled': 2.0, 'post_step_water_stress_penalty_coef_unscaled': 25.0, 'post_step_nitrogen_stress_penalty_coef_unscaled': 45.0, 'dap1_positive_action_penalty_unscaled': 20.0, 'note': 'Reward-only stress-response shaping. No weather, no observation change, no action-grid change, and no DAP90 nitrogen safety override in this first branch.'}`.
- Output root: `benchmark_results/059_00_lca_lowIC_stress_response_reward_maskableppo`.

## Post-run audit summary

Conclusion: `059_00` is a performance candidate for LCA/LC, but it is not yet a confirmed replacement for the accepted `053_00` PPO result because the native training summary does not contain `WP_ET`. It also did not learn the intended auto-0.05-like nitrogen trigger; the performance gain is mainly a lower-N early-template policy.

Reference for comparison: accepted LCA/LC PPO from `053_03` / `053_00`, mean yield `9140.7 kg/ha`, mean `PFP_N 38.09`. Native 059 training summaries do not contain `WP_ET`; therefore the 50K and 100K candidates require a five-scenario replay/figure build before being used in the manuscript.

| checkpoint | mean yield | mean I | mean N | mean PFP_N | yield gap vs accepted PPO | PFP_N gap vs accepted PPO | any-metric wins vs four baselines | stress reward nonzero days | water-stress action days | N-stress action days | interpretation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 25000 | 8884.648 | 204.0 | 200.0 | 44.423 | -256.052 | +6.333 | 9 | 71 | 14 | 0 | lower yield, not accepted |
| 50000 | 9193.405 | 204.0 | 200.0 | 45.967 | +52.705 | +7.877 | 10 | 76 | 13 | 0 | best candidate pending WP_ET replay |
| 75000 | 9126.348 | 204.0 | 200.0 | 45.632 | -14.352 | +7.542 | 10 | 58 | 13 | 0 | nearly tied yield, strong PFP_N |
| 100000 | 9186.240 | 208.5 | 200.0 | 45.931 | +45.540 | +7.841 | 10 | 68 | 13 | 0 | second candidate pending WP_ET replay |

Mechanism audit:

- Daily files exist for all 10 validation years and all actions stayed on the declared 16-action grid.
- Stress-response reward columns are present and active.
- `nitrogen_stress_action_days` is `0` at every checkpoint; the policy did not learn a true "wait until NSTRES stress, then fertilize" strategy.
- Nitrogen is an early template: mean `nitrogen_dap1_30` is `200 kg/ha` and mean `nitrogen_dap31_60` / `nitrogen_dap61_90` are `0`.
- The branch may still be practically useful for LC because it reduces total N from the accepted PPO reference level while maintaining or improving yield in the 50K/100K native summaries, but this cannot be finalized without WP_ET.

Recommended next step: build a five-scenario replay for `059_00` checkpoint `50000` first; if WP_ET is not lower than the accepted `053_00` result, then also replay `100000` as a robustness candidate.

Posthoc checkpoint audit CSV: `benchmark_results/059_00_lca_lowIC_stress_response_reward_maskableppo/audits/059_00_posthoc_checkpoint_audit_summary.csv`.

## 100K formal gate

- `final_checkpoint`: `100000`
- `expected_validation_rows`: `10`
- `observed_validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `all_actions_on_declared_grid`: `True`
- `positive_actions_present`: `True`
- `not_all_positive_actions_at_dap1`: `True`
- `stress_reward_columns_present`: `True`
- `stress_reward_active`: `True`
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
- `smoke_reward_match`: `True`
- `smoke_output_root`: `benchmark_results/059_00_lca_lowIC_stress_response_reward_maskableppo_smoke2k`
- `next_step_allowed`: `True`

## Year-level action and reward audit

|   checkpoint_step |   year | daily_exists   |   row_count |   off_grid_irrigation_rows |   off_grid_nitrogen_rows |   positive_action_rows |   positive_action_rows_after_dap1 |   stress_reward_required_column_count |   stress_reward_present_column_count |   stress_reward_nonzero_days |   stress_reward_sum_unscaled |   water_stress_action_days |   nitrogen_stress_action_days |
|------------------:|-------:|:---------------|------------:|---------------------------:|-------------------------:|-----------------------:|----------------------------------:|--------------------------------------:|-------------------------------------:|-----------------------------:|-----------------------------:|---------------------------:|------------------------------:|
|             25000 |   2014 | True           |         102 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            6 |                     -72.5    |                          1 |                             0 |
|             25000 |   2015 | True           |          99 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            7 |                     -74.4304 |                          1 |                             0 |
|             25000 |   2016 | True           |          93 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -62      |                          1 |                             0 |
|             25000 |   2017 | True           |          94 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           10 |                    -115.885  |                          3 |                             0 |
|             25000 |   2018 | True           |          87 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           13 |                    -384.547  |                          1 |                             0 |
|             25000 |   2019 | True           |          92 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            7 |                     -78.709  |                          2 |                             0 |
|             25000 |   2020 | True           |          92 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -62      |                          1 |                             0 |
|             25000 |   2021 | True           |          96 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            6 |                     -72.5    |                          1 |                             0 |
|             25000 |   2022 | True           |          95 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -62      |                          1 |                             0 |
|             25000 |   2023 | True           |          88 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            7 |                     -78.3941 |                          2 |                             0 |
|             50000 |   2014 | True           |         102 |                          0 |                        0 |                      9 |                                 8 |                                     6 |                                    6 |                            7 |                     -72.5    |                          1 |                             0 |
|             50000 |   2015 | True           |          99 |                          0 |                        0 |                      9 |                                 8 |                                     6 |                                    6 |                            8 |                     -74.4733 |                          1 |                             0 |
|             50000 |   2016 | True           |          93 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                     -62      |                          1 |                             0 |
|             50000 |   2017 | True           |          94 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            8 |                     -83.546  |                          2 |                             0 |
|             50000 |   2018 | True           |          87 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                           12 |                    -231.112  |                          1 |                             0 |
|             50000 |   2019 | True           |          92 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            8 |                     -78.709  |                          2 |                             0 |
|             50000 |   2020 | True           |          92 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                     -62      |                          1 |                             0 |
|             50000 |   2021 | True           |          96 |                          0 |                        0 |                      9 |                                 8 |                                     6 |                                    6 |                            7 |                     -72.5    |                          1 |                             0 |
|             50000 |   2022 | True           |          95 |                          0 |                        0 |                      8 |                                 7 |                                     6 |                                    6 |                            6 |                     -62      |                          1 |                             0 |
|             50000 |   2023 | True           |          88 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            8 |                     -78.3941 |                          2 |                             0 |
|             75000 |   2014 | True           |         102 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -72.5    |                          1 |                             0 |
|             75000 |   2015 | True           |          99 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            6 |                     -74.4304 |                          1 |                             0 |
|             75000 |   2016 | True           |          93 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            4 |                     -62      |                          1 |                             0 |
|             75000 |   2017 | True           |          94 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            6 |                     -70.31   |                          2 |                             0 |
|             75000 |   2018 | True           |          87 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                           10 |                    -257.295  |                          1 |                             0 |
|             75000 |   2019 | True           |          92 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            8 |                     -81.7053 |                          2 |                             0 |
|             75000 |   2020 | True           |          92 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            4 |                     -62      |                          1 |                             0 |
|             75000 |   2021 | True           |          96 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -72.5    |                          1 |                             0 |
|             75000 |   2022 | True           |          95 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            4 |                     -62      |                          1 |                             0 |
|             75000 |   2023 | True           |          88 |                          0 |                        0 |                      5 |                                 4 |                                     6 |                                    6 |                            6 |                     -64.8108 |                          2 |                             0 |
|            100000 |   2014 | True           |         102 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            6 |                     -77.75   |                          1 |                             0 |
|            100000 |   2015 | True           |          99 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            7 |                     -79.6804 |                          1 |                             0 |
|            100000 |   2016 | True           |          93 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -62      |                          1 |                             0 |
|            100000 |   2017 | True           |          94 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            7 |                     -70.31   |                          2 |                             0 |
|            100000 |   2018 | True           |          87 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                           11 |                    -238.51   |                          1 |                             0 |
|            100000 |   2019 | True           |          92 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            9 |                     -67.0614 |                          2 |                             0 |
|            100000 |   2020 | True           |          92 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -62      |                          1 |                             0 |
|            100000 |   2021 | True           |          96 |                          0 |                        0 |                      7 |                                 6 |                                     6 |                                    6 |                            6 |                     -77.75   |                          1 |                             0 |
|            100000 |   2022 | True           |          95 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            5 |                     -62      |                          1 |                             0 |
|            100000 |   2023 | True           |          88 |                          0 |                        0 |                      6 |                                 5 |                                     6 |                                    6 |                            7 |                     -64.8108 |                          2 |                             0 |

## Normalized outputs

- `evaluation/059_00_training_checkpoint_inventory.csv` <- `evaluation/042_10_training_checkpoint_inventory.csv`
- `evaluation/059_00_checkpoint_validation_summary.csv` <- `evaluation/042_10_checkpoint_validation_summary.csv`
- `evaluation/059_00_validation_summary_by_station_checkpoint.csv` <- `evaluation/042_10_validation_summary_by_station_checkpoint.csv`
- `059_00_engine_result.json` <- `042_10_result.json`

## 2026-08-08 five-scenario replay audit: checkpoint 50000

The `059_00` checkpoint `50000` model was replayed through the LCA lowIC five-scenario figure workflow using:

```bash
python 053_lca_lowIC_site_transfer/run_053_03_lca_lowIC_five_scenario_figures.py \
  --config ../configs/059_00_lca_lowIC_stress_response_reward_maskableppo.json \
  --auto-config ../configs/053_01_lca_lowIC_external_auto_n_rule_nstd030_minimal.json \
  --checkpoint 50000 \
  --ppo-run-dir ../benchmark_results/059_00_lca_lowIC_stress_response_reward_maskableppo \
  --auto-run-id auto_nstd030_minimal \
  --label 05900_ckpt50000
```

Output directory:

`benchmark_results/053_03_lca_lowIC_059_00_lca_lowIC_stress_response_reward_maskableppo_auto_nstd030_minimal_five_scenario_figures_ckpt50000_05900_ckpt50000_run_auto_nstd030_minimal`

Mean `rl_candidate` performance across 2014-2023:

- grain_yield_kg_ha: `9193.400`
- WP_ET_kg_m3: `2.739`
- PFP_N_kg_kg: `45.980`
- actual_irrigation_mm: `204.000`
- actual_nitrogen_kg_ha: `200.000`

Compared with the previously accepted LCA PPO result (`053_03` checkpoint `100000`, approximate means: yield `9140.7`, WP_ET `2.723`, PFP_N `38.09`), checkpoint `50000` improved all three headline means: yield `+52.7 kg/ha`, WP_ET `+0.016 kg/m3`, and PFP_N `+7.89 kg/kg`.

Five-scenario win counts versus the best of the other four scenarios:

- grain_yield_kg_ha: `7/10`
- WP_ET_kg_m3: `5/10`
- PFP_N_kg_kg: `5/10`

Decision: keep `059_00` checkpoint `50000` as an acceptable LCA performance candidate. Do not claim that it learned the `0.05-auto` nitrogen-threshold behavior; the posthoc action audit still shows `nitrogen_stress_action_days = 0`, and the policy is better described as a reward-regularized, high-performance PPO candidate with stable early-season N use.
