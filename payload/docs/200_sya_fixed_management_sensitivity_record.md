# 200 SYA fixed-management sensitivity

- Training executed: no; this is a fixed DSSAT replay matrix.
- Episodes: `42` = `6` weather variants x `7` management cases.
- Nitrogen sensitivity: I0_N0/I0_N100/I0_N200/I0_N300.
- Irrigation sensitivity at fixed N200: I60_N200/I120_N200/I240_N200.
- WP_ET uses Summary.OUT ETCP; PFP_N uses Summary.OUT NICM; N uptake and leaching use NUCM/NLCM.

- Daily table: `benchmark_results/200_sya_fixed_management_sensitivity_retry1/evaluation/six_weather_fixed_management_daily.csv`.
- Summary: `benchmark_results/200_sya_fixed_management_sensitivity_retry1/evaluation/six_weather_fixed_management_summary.csv`.
- Treatment effect vs I0_N200: `benchmark_results/200_sya_fixed_management_sensitivity_retry1/evaluation/treatment_effect_vs_I0_N200.csv`.
- Raw snapshots: `benchmark_results/200_sya_fixed_management_sensitivity_retry1/snapshots`.
