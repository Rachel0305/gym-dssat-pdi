# 199 SYA six-weather rainfed daily water-balance audit

- Training executed: no; this is six fixed-management DSSAT replays.
- Management: no irrigation; N requests at DAP 1/30/60, 50 kg/ha each.
- Completed episodes: `6/6`.
- `SoilWat.OUT` and `SoilNi.OUT` snapshots are copied for independent inspection.
- `SWTD` is profile soil-water storage; `SWXD` is extractable water, while `soil_water_profile_daily_delta_mm` is computed from `SWTD.diff()`.
- `WSPD/NSTD` are read directly from the final-block `PlantGro.OUT`; `raw_field_audit.csv` records their raw nonzero counts.
- `ROFD/ROFC`, `DRNC`, `TDFD/TDFC` are kept as DSSAT raw columns; PDI `tleachd/cleach` are nitrogen-leaching fields and are not called water drainage.
- `rainfed_N` means zero irrigation but nonzero fixed nitrogen; the actual requested totals are included in the scenario summary.

- Combined daily table: `benchmark_results/199_sya_rainfed_daily_water_balance_audit_retry4/evaluation/rainfed_N_six_weather_daily.csv`.
- Scenario summary: `benchmark_results/199_sya_rainfed_daily_water_balance_audit_retry4/evaluation/rainfed_N_six_weather_summary.csv`.
- Raw field audit: `benchmark_results/199_sya_rainfed_daily_water_balance_audit_retry4/evaluation/raw_field_audit.csv`.
- Same-DAP cross-weather ranges: `benchmark_results/199_sya_rainfed_daily_water_balance_audit_retry4/evaluation/same_dap_cross_weather_range.csv`.
- Raw snapshots: `benchmark_results/199_sya_rainfed_daily_water_balance_audit_retry4/snapshots`.
