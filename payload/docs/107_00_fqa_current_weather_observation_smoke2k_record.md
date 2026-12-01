# 107_00 FQ current-weather observation seed=1 2K smoke

- 只追加当日 rain/srad/tmax/tmin 四个观测字段；无 future forecast、无 external-N。
- 训练与验证已完成 2K；本文件是只读 finalization，初始 runner 在写审计时因缺少 `audits/` 目录停止，未发生重训。

## Observation

- 观测维度记录：`[27]`（原始维度 23，追加 4 后为 27）。

## Registered prompt gate

- `validation_rows_10_of_10`: `True`
- `observation_dim_27`: `True`
- `raw_to_safe_mismatch_zero`: `True`
- `safe_to_dssat_mismatch_zero`: `True`
- `off_grid_zero`: `True`
- `post_dap1_actions_present`: `True`
- `cross_year_signatures_at_least_2`: `True`
- `nonzero_action_pairs_at_least_3`: `True`
- `mechanism_pass`: `True`

## Stronger legacy gate (reported separately)

- `validation_rows`: `10`
- `expected_validation_rows`: `10`
- `raw_to_safe_mismatch_rows`: `0`
- `safe_to_dssat_mismatch_rows`: `0`
- `off_grid_rows`: `0`
- `nonzero_action_pair_count`: `6`
- `positive_action_rows_after_dap1`: `41`
- `cross_year_distinct_signatures`: `6`
- `minority_signature_year_count`: `1`
- `non_2018_cross_year_distinct_signatures`: `6`
- `mechanism_pass`: `False`

- 本 prompt gate 通过时，只允许另行申请 5K/10K 或五情景验证设计；不自动进入 25K/100K，也不能直接冻结。
- WP_ET 未从 2K summary 推断。
