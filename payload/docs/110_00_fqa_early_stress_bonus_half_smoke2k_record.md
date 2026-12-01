# 110_00 FQ early water-stress bonus half 2K smoke

- 训练已完成；本文件由只读 finalizer 补全，未重训。
- 唯一干预：water_stress_relief_coef 10.0 -> 5.0。
- 保持当前天气观测、PPO、动作格、DSSAT 自动灌溉和安全 mask 不变。

## Result

- metrics_mean_ckpt2000: `{'final_grnwt': 7194.0989990234375, 'total_irrigation': 57.0, 'total_n': 224.0, 'PFP_N': 33.031541773478196}`
- action_gate: `{'validation_rows': 10, 'expected_validation_rows': 10, 'raw_to_safe_mismatch_rows': 0, 'safe_to_dssat_mismatch_rows': 0, 'off_grid_rows': 0, 'nonzero_action_pair_count': 5, 'positive_action_rows_after_dap1': 36, 'cross_year_distinct_signatures': 4, 'minority_signature_year_count': 1, 'non_2018_cross_year_distinct_signatures': 4, 'mechanism_pass': False}`
- total_post_dap1_rows: `36`
- WP_ET 未从 2K summary 推断。
- 不自动进入 5K/25K/100K。
