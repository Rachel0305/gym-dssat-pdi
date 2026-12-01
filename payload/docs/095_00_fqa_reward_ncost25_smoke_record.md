# 095_00 FQ low-N reward 2K smoke

- 唯一 reward 干预：`nitrogen_cost 1.58 -> 2.5`。
- 无 external-N；WP_ET 未由 2K evaluator 导出。

## Gate

- `validation_rows`: `10`
- `expected_validation_rows`: `10`
- `raw_to_safe_mismatch_rows`: `0`
- `safe_to_dssat_mismatch_rows`: `0`
- `off_grid_rows`: `0`
- `nonzero_action_pair_count`: `7`
- `positive_action_rows_after_dap1`: `81`
- `cross_year_distinct_signatures`: `2`
- `minority_signature_year_count`: `2`
- `non_2018_cross_year_distinct_signatures`: `2`
- `mechanism_pass`: `True`

- 只有 `mechanism_pass=True` 才允许后续 25K；否则停止。
