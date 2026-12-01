# 092_00 FQ N-cap 120 单因素 2K smoke

- 唯一干预：season_n_soft_limit 250 -> 120 kg/ha；其他配置保持 051/046_10 不变。
- 无 external-N、无天气预报、无长训练；WP_ET 未由 2K evaluator 导出时不推断。
- 2K 单进程运行约 84 秒，容器内存峰值约 417 MiB；未见 OOM。
- 2018 验证年仍为 0 产量，和此前 FQ originIC smoke 的共同输入异常一致；本次不把它归因于 PPO，也不以该年指标支持性能结论。

## 严格闸门

- `checkpoint`: `2000`
- `base_action_gate`: `{'final_checkpoint': 2000, 'expected_validation_rows': 10, 'observed_validation_rows': 10, 'all_daily_files_exist': True, 'all_actions_on_declared_grid': True, 'positive_actions_present': True, 'positive_actions_transmitted': True, 'not_all_positive_actions_at_dap1': True, 'multiple_nonzero_action_pairs': True, 'new_action_levels_used': True, 'next_step_allowed': True}`
- `validation_rows`: `10`
- `expected_validation_rows`: `10`
- `max_cumulative_n_kg_ha`: `120.0`
- `cap_compliant`: `True`
- `nonzero_action_pair_count`: `4`
- `action_diversity_pass`: `True`
- `positive_action_rows_after_dap1`: `94`
- `post_dap1_pass`: `True`
- `cross_year_distinct_signatures`: `1`
- `cross_year_signature_pass`: `False`
- `transmission_pass`: `True`
- `next_step_allowed`: `False`

## 解释边界

- 该 smoke 只检验低氮约束下的动作机制与跨年签名，不是正式 PPO 性能结论。
- 只有严格闸门全部通过，才允许另行批准更长 checkpoint；否则停止该分支。
