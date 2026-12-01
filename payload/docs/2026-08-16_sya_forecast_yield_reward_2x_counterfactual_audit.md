# 131_00 SY 130 模型天气敏感性只读审计

## 结论先说

- 130 的有效终点产量系数为 `0.316`；本轮没有训练，也没有把反事实动作写回 DSSAT。
- 共审计 `1381` 个验证决策状态；所有 real/swap/shuffled 动作均合法：`True`。
- same-DAP 天气 swap 动作变化率：`0.0000%`；shuffled 变化率：`0.0000%`。
- `weather_response_detected`（>1% 的诊断阈值）：`False`。
- 该结果只判断“策略是否改变动作”，不证明天气响应会提高产量；本轮仍禁止长训练。

## 输出

- 状态轨迹：`benchmark_results/131_00_sya_forecast_yield_reward_2x_counterfactual_audit_rerun1/131_00_state_trace.json`
- 逐状态预测：`benchmark_results/131_00_sya_forecast_yield_reward_2x_counterfactual_audit_rerun1/131_00_counterfactual_decisions.csv`
- 按年汇总：`benchmark_results/131_00_sya_forecast_yield_reward_2x_counterfactual_audit_rerun1/131_00_by_year_summary.csv`
- JSON：`benchmark_results/131_00_sya_forecast_yield_reward_2x_counterfactual_audit_rerun1/131_00_counterfactual_summary.json`
