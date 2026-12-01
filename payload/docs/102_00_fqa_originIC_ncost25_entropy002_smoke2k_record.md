# 102_00 FQ ncost=2.5 + entropy=0.02 seed=1 2K smoke

- training completed in the isolated runner; final audit was completed without retraining
- no external-N; no weather forecast; no full replay

## Gate

- `validation_rows`: `10`
- `expected_validation_rows`: `10`
- `raw_to_safe_mismatch_rows`: `0`
- `safe_to_dssat_mismatch_rows`: `0`
- `off_grid_rows`: `0`
- `nonzero_action_pair_count`: `3`
- `positive_action_rows_after_dap1`: `106`
- `cross_year_distinct_signatures`: `1`
- `minority_signature_year_count`: `0`
- `non_2018_cross_year_distinct_signatures`: `1`
- `mechanism_pass`: `False`

- WP_ET 未从 2K training summary 推断。
- 仅 gate 通过才允许另行设计 5K/10K replay。
