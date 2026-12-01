# 096_00 FQ ncost=2.5 25K checkpoint and native-auto five-scenario replay

- 唯一 reward 干预：`nitrogen_cost 1.58 -> 2.5`。
- 论文五情景为 `null`、`recorded_farmer_template`、`dssat_auto`（DSSAT 原生自动灌溉）、`official_extension_expert` 和 PPO；不含 external-N。
- 原始 2018 replay 用于训练 endpoint oracle；修正 2018 replay 单独记录，不与原始 0 产量作等值比较。

## 25K action gate

- `validation_rows`: `10`
- `expected_validation_rows`: `10`
- `raw_to_safe_mismatch_rows`: `0`
- `safe_to_dssat_mismatch_rows`: `0`
- `off_grid_rows`: `0`
- `nonzero_action_pair_count`: `3`
- `positive_action_rows_after_dap1`: `30`
- `cross_year_distinct_signatures`: `1`
- `minority_signature_year_count`: `0`
- `non_2018_cross_year_distinct_signatures`: `1`
- `mechanism_pass`: `False`

## Five-scenario output

- `{'rows': 50, 'years': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023], 'scenarios': ['dssat_auto', 'null', 'official_extension_expert', 'ppo', 'recorded_farmer_template'], 'ppo_win_counts': {'PFP_N_kg_kg': 0, 'WP_ET_kg_m3': 1, 'grain_yield_kg_ha': 0}, 'site_means': [{'scenario': 'dssat_auto', 'grain_yield_kg_ha': 8006.0, 'WP_ET_kg_m3': 2.365, 'PFP_N_kg_kg': nan, 'actual_irrigation_mm': 39.0, 'actual_nitrogen_kg_ha': 0.0}, {'scenario': 'null', 'grain_yield_kg_ha': 7567.6, 'WP_ET_kg_m3': 2.3630000000000004, 'PFP_N_kg_kg': nan, 'actual_irrigation_mm': 0.0, 'actual_nitrogen_kg_ha': 0.0}, {'scenario': 'official_extension_expert', 'grain_yield_kg_ha': 8140.1, 'WP_ET_kg_m3': 2.3120000000000003, 'PFP_N_kg_kg': 33.22, 'actual_irrigation_mm': 217.0, 'actual_nitrogen_kg_ha': 245.0}, {'scenario': 'ppo', 'grain_yield_kg_ha': 7958.4, 'WP_ET_kg_m3': 2.341, 'PFP_N_kg_kg': 33.15, 'actual_irrigation_mm': 75.0, 'actual_nitrogen_kg_ha': 240.0}, {'scenario': 'recorded_farmer_template', 'grain_yield_kg_ha': 7940.9, 'WP_ET_kg_m3': 2.387, 'PFP_N_kg_kg': 55.15, 'actual_irrigation_mm': 75.0, 'actual_nitrogen_kg_ha': 144.0}], 'daily_table': 'benchmark_results/096_00_fqa_originIC_reward_ncost25_ckpt25k_five_scenario/tables/096_00_fqa_five_scenario_daily.csv', 'season_summary': 'benchmark_results/096_00_fqa_originIC_reward_ncost25_ckpt25k_five_scenario/tables/096_00_fqa_five_scenario_season_summary.csv', 'management_events': 'benchmark_results/096_00_fqa_originIC_reward_ncost25_ckpt25k_five_scenario/tables/096_00_fqa_five_scenario_management_events.csv', 'gaps': 'benchmark_results/096_00_fqa_originIC_reward_ncost25_ckpt25k_five_scenario/tables/096_00_fqa_metric_gaps_vs_four_native_baselines.csv'}`

- 不自动启动 50K/75K/100K。
