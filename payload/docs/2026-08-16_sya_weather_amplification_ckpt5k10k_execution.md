# 135_00 SY 5K/10K checkpoint 天气敏感性只读审计

- 使用 126_00 已保存的 seed=0、5K 和 10K 模型；未重新训练。
- 每个 checkpoint 审计 10 个验证年份，共 `10` 个决策状态；固定作物状态、DAP 和 action mask。
- 只修改未来 7 天 28 个天气特征；没有执行 DSSAT 反事实动作。

## 场景结果

| checkpoint   | scenario       |   decision_states |   action_change_rate |   action_change_rate_after_dap1 |   changed_rows | all_actions_legal   |   clipped_feature_row_rate |   mean_max_feature_delta |   max_feature_delta |
|:-------------|:---------------|------------------:|---------------------:|--------------------------------:|---------------:|:--------------------|---------------------------:|-------------------------:|--------------------:|
| ckpt5000     | real           |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0        |            0        |
| ckpt5000     | rain_half      |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.294587 |            1.58333  |
| ckpt5000     | rain_double    |              1381 |          0           |                     0           |              0 | True                |                  0.0340333 |                 0.56747  |            2.4      |
| ckpt5000     | heat_minus3c   |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.3      |            0.3      |
| ckpt5000     | heat_plus3c    |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.3      |            0.3      |
| ckpt5000     | srad_half      |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.434776 |            0.506867 |
| ckpt5000     | srad_double    |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.869552 |            1.01373  |
| ckpt5000     | dry_hot_bright |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.550034 |            2.375    |
| ckpt10000    | real           |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0        |            0        |
| ckpt10000    | rain_half      |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.294587 |            1.58333  |
| ckpt10000    | rain_double    |              1381 |          0           |                     0           |              0 | True                |                  0.0340333 |                 0.56747  |            2.4      |
| ckpt10000    | heat_minus3c   |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.3      |            0.3      |
| ckpt10000    | heat_plus3c    |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |                  0         |                 0.3      |            0.3      |
| ckpt10000    | srad_half      |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |                  0         |                 0.434776 |            0.506867 |
| ckpt10000    | srad_double    |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |                  0         |                 0.869552 |            1.01373  |
| ckpt10000    | dry_hot_bright |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |                  0         |                 0.550034 |            2.375    |

## 输出

- 汇总：`benchmark_results/135_00_sya_weather_amplification_ckpt5k10k_readonly/135_00_checkpoint_scenario_summary.csv`
- JSON：`benchmark_results/135_00_sya_weather_amplification_ckpt5k10k_readonly/135_00_summary.json`

本实验仅用于比较天气输入敏感性，不新增产量、WP_ET 或 PFP_N 结论；不批准长训练。
