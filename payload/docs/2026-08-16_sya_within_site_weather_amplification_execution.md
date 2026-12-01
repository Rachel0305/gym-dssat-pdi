# 134_00 SY 站内天气放大/缩小只读敏感性审计

## 结论边界

- 使用 SY 111_00 seed=0 ckpt2000；固定 SY 作物状态、DAP 和 action mask，只改变观测中的未来 7 天 28 个天气特征。
- 共审计 `1381` 个决策状态；没有训练，也没有把反事实动作执行进 DSSAT。
- 本实验只能判断策略输入敏感性，不能产生产量、WP_ET 或 PFP_N 证据。

## 场景结果

| scenario       |   decision_states |   action_change_rate |   action_change_rate_after_dap1 |   changed_rows | all_actions_legal   |   clipped_feature_row_rate |   mean_max_feature_delta |   max_feature_delta |
|:---------------|------------------:|---------------------:|--------------------------------:|---------------:|:--------------------|---------------------------:|-------------------------:|--------------------:|
| real           |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0        |            0        |
| rain_half      |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.294587 |            1.58333  |
| rain_double    |              1381 |          0           |                     0           |              0 | True                |                  0.0340333 |                 0.56747  |            2.4      |
| heat_minus3c   |              1381 |          0.00144823  |                     0.00146951  |              2 | True                |                  0         |                 0.3      |            0.3      |
| heat_plus3c    |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.3      |            0.3      |
| srad_half      |              1381 |          0           |                     0           |              0 | True                |                  0         |                 0.434776 |            0.506867 |
| srad_double    |              1381 |          0.00217234  |                     0.00220426  |              3 | True                |                  0         |                 0.869552 |            1.01373  |
| dry_hot_bright |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |                  0         |                 0.550034 |            2.375    |

## 输出

- 逐状态结果：`benchmark_results/134_00_sya_within_site_weather_amplification_readonly/134_00_weather_amplification_decisions.csv`
- 场景汇总：`benchmark_results/134_00_sya_within_site_weather_amplification_readonly/134_00_scenario_summary.csv`
- JSON：`benchmark_results/134_00_sya_within_site_weather_amplification_readonly/134_00_summary.json`

## 判定规则

- 若大幅天气扰动下动作仍接近 0% 变化，说明当前策略对天气分支确实不敏感，不能只归因于自然年份差异太小。
- 若动作变化只出现在大量特征裁剪的场景，不能称为稳定天气响应。
- 本轮不批准 25K/50K/75K/100K 长训练。
