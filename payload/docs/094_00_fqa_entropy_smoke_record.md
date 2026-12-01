# 094_00 FQ entropy regularization 2K smoke

- 唯一干预：`ent_coef 0.01 -> 0.02`。
- 无 external-N；WP_ET 未由 2K evaluator 导出。

## Gate

- `validation_rows`: `10`
- `expected_validation_rows`: `10`
- `raw_to_safe_mismatch_rows`: `0`
- `safe_to_dssat_mismatch_rows`: `0`
- `off_grid_rows`: `0`
- `nonzero_action_pair_count`: `6`
- `positive_action_rows_after_dap1`: `139`
- `cross_year_distinct_signatures`: `2`
- `minority_signature_year_count`: `1`
- `non_2018_cross_year_distinct_signatures`: `1`（排除已知 2018 原始输入异常后，其他 9 个年份仍是同一签名）
- `mechanism_pass`: `False`

- 只有 `mechanism_pass=True` 才允许后续 25K；否则停止。
