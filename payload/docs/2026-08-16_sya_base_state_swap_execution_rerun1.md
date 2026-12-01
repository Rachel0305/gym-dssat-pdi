# 136_00 SY 基础土壤/作物状态替换只读诊断

- 使用既有 SY seed=0 的 2K 和 10K checkpoint；未重新训练。
- 每个 checkpoint 采集 `10` 个验证年份的状态，并在同一 DAP 内跨年份循环替换基础 observation。
- 目标状态的 DAP、真实未来 7 天天气和 action mask 保持不变；没有执行 DSSAT 反事实动作。
- 同 DAP 的基础状态替换可能不是物理一致的完整轨迹，因此只能判断策略是否读取状态差异，不能解释为产量结果。

## 汇总

| checkpoint   |   all_states |   paired_states |   unpaired_states |   swap_action_change_rate |   swap_action_change_rate_after_dap1 |   changed_rows | all_real_actions_legal   | all_swap_actions_legal   |   mean_base_max_feature_delta |   max_base_feature_delta |
|:-------------|-------------:|----------------:|------------------:|--------------------------:|-------------------------------------:|---------------:|:-------------------------|:-------------------------|------------------------------:|-------------------------:|
| ckpt2000     |         1381 |            1379 |                 2 |                0.0137781  |                           0.0139809  |             19 | True                     | True                     |                       651.586 |                  4558    |
| ckpt10000    |         1381 |            1379 |                 2 |                0.00725163 |                           0.00735835 |             10 | True                     | True                     |                       598.401 |                  3569.94 |

## 输出

- JSON：`benchmark_results/136_00_sya_base_state_swap_readonly_rerun1/136_00_summary.json`
- CSV：`benchmark_results/136_00_sya_base_state_swap_readonly_rerun1/136_00_summary.csv`

本轮不批准 25K/50K/75K/100K 长训练。
