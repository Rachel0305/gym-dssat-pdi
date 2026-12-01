# 053_03 LCA lowIC five-scenario figures record

- PPO checkpoint: `50000`.
- Years: `[2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]`.
- PPO run dir: `benchmark_results/059_00_lca_lowIC_stress_response_reward_maskableppo`.
- Baseline root: `benchmark_results/053_02_lca_lowIC_four_baselines_static_level1`.
- Four non-PPO baselines are expected to come from 053_02 static level-1 corrected baseline outputs, not old 034_00 outputs.
- Auto root: `benchmark_results/053_01_lca_lowIC_external_auto_n_rule_nstd030_minimal_run_auto_nstd030_minimal`.
- PFP_N is kept as N/A when actual nitrogen is zero.
- PPO win counts versus the best of the other four scenarios: `{'PFP_N_kg_kg': 5, 'WP_ET_kg_m3': 5, 'grain_yield_kg_ha': 7}`.
- Daily table: `benchmark_results/053_03_lca_lowIC_059_00_lca_lowIC_stress_response_reward_maskableppo_auto_nstd030_minimal_five_scenario_figures_ckpt50000_05900_ckpt50000_run_auto_nstd030_minimal/tables/053_03_lca_five_scenario_daily.csv`.
- Season summary: `benchmark_results/053_03_lca_lowIC_059_00_lca_lowIC_stress_response_reward_maskableppo_auto_nstd030_minimal_five_scenario_figures_ckpt50000_05900_ckpt50000_run_auto_nstd030_minimal/tables/053_03_lca_five_scenario_season_summary.csv`.
- Gap table: `benchmark_results/053_03_lca_lowIC_059_00_lca_lowIC_stress_response_reward_maskableppo_auto_nstd030_minimal_five_scenario_figures_ckpt50000_05900_ckpt50000_run_auto_nstd030_minimal/tables/053_03_lca_metric_gaps_vs_four_baseline_max.csv`.

## 2026-08-08 post-run audit

This replay used the `059_00` stress-response-reward PPO at checkpoint `50000` inside the existing `053_03` LCA lowIC five-scenario figure workflow. The replay completed and produced daily, management-event, season-summary, and metric-gap tables.

Mean performance across 2014-2023:

| scenario | grain_yield_kg_ha | WP_ET_kg_m3 | PFP_N_kg_kg | actual_irrigation_mm | actual_nitrogen_kg_ha |
|---|---:|---:|---:|---:|---:|
| dssat_auto_external_n | 6983.900 | 2.041 | 110.183 | 181.200 | 47.500 |
| null | 3191.800 | 1.495 | N/A | 0.000 | 0.000 |
| official_extension_expert | 7951.400 | 2.581 | 32.460 | 199.000 | 245.000 |
| recorded_farmer_template | 8328.200 | 2.572 | 33.320 | 130.000 | 250.000 |
| rl_candidate | 9193.400 | 2.739 | 45.980 | 204.000 | 200.000 |

Comparison with the previously accepted LCA lowIC PPO result (`053_03` checkpoint `100000`, approximate accepted means: yield `9140.7`, WP_ET `2.723`, PFP_N `38.09`):

| metric | 059_00 ckpt50000 replay | accepted 053_03 PPO | delta |
|---|---:|---:|---:|
| grain_yield_kg_ha | 9193.400 | 9140.700 | +52.700 |
| WP_ET_kg_m3 | 2.739 | 2.723 | +0.016 |
| PFP_N_kg_kg | 45.980 | 38.090 | +7.890 |

Year-level win counts versus the best of the other four scenarios were unchanged from the generated record: yield `7/10`, WP_ET `5/10`, and PFP_N `5/10`.

Interpretation: `059_00` checkpoint `50000` is acceptable as an LCA performance candidate because all three headline means are at least equal to, and in this replay slightly better than, the currently accepted LCA PPO result. However, it should not be described as having learned the `0.05-auto` reactive nitrogen-trigger behavior. The candidate applies a stable mean `200 kg/ha` N and `204 mm` irrigation, with the earlier posthoc audit showing `nitrogen_stress_action_days = 0` for this checkpoint. Therefore, the defensible wording is performance improvement / reward-regularized candidate, not auto-threshold imitation.
