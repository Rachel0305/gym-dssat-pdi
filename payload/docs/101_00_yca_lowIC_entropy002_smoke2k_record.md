# 101_00 YC adaptive 2K smoke

- intervention: `{'ent_coef': 0.02}`
- external-N: false; weather forecast: false; full replay: false

## Gate

- `validation_rows`: `10`
- `all_daily_files_exist`: `True`
- `off_grid_rows`: `0`
- `requested_to_safe_changed_rows`: `0`
- `raw_to_safe_changed_rows`: `0`
- `safe_to_dssat_mismatch_rows`: `0`
- `unique_nonzero_action_pairs`: `5`
- `mean_after_dap1_actions`: `8.7`
- `crossyear_action_signature_count`: `1`
- `technical_pass`: `False`
- `crossyear_signature_gate`: `False`

- WP_ET 未从 2K training summary 推断。
- 仅 gate 通过才允许另行设计 5K/10K replay。
