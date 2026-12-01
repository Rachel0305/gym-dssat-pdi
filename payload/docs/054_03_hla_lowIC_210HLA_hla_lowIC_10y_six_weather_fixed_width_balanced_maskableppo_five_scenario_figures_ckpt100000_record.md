# 054_03 HLA lowIC five-scenario figures record

- PPO checkpoint: `100000`.
- Years: `[2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]`.
- PPO run dir: `benchmark_results/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo`.
- Baseline root: `benchmark_results/054_02_hla_lowIC_four_baselines_static_level1`.
- Auto root: `benchmark_results/054_01_hla_lowIC_external_auto_n_rule_nstd050_minimal`.
- Four non-PPO baselines are expected to come from 054_02 static level-1 corrected baseline outputs, not old 034_00 outputs.
- PFP_N is kept as N/A when actual nitrogen is zero.
- PPO win counts versus the best of the other four scenarios: `{'PFP_N_kg_kg': 0, 'WP_ET_kg_m3': 2, 'grain_yield_kg_ha': 6}`.
- Daily table: `benchmark_results/054_03_hla_lowIC_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000_exact211/tables/054_03_hla_five_scenario_daily.csv`.
- Season summary: `benchmark_results/054_03_hla_lowIC_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000_exact211/tables/054_03_hla_five_scenario_season_summary.csv`.
- Gap table: `benchmark_results/054_03_hla_lowIC_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000_exact211/tables/054_03_hla_metric_gaps_vs_four_baseline_max.csv`.
