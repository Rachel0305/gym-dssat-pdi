# 042_06 SYA lowIC 天气响应性 checkpoint 选择审计记录

## 任务性质

- 只读取 042_05 guardrail 表和 action sequence 表。
- 不训练 PPO，不运行 DSSAT，不修改 checkpoint。
- 固定沿用 042_05 的天气响应性门槛，不现场降低标准。

## 选择规则

checkpoint 必须同时满足：

1. `any_metric_win_years == 10` 且 `all3_win_years >= 5`；
2. `unique_nonzero_action_signatures >= 3`；
3. `mean_irrigation_event_dap_sd >= 3` 或 `irrigation_future7_rain_abs_std_diff >= 0.2`；
4. `mean_nitrogen_event_dap_sd >= 3` 或 `nitrogen_nstres_abs_std_diff >= 0.2`。

## 选择结果表

| checkpoint_step | any_metric_win_years | all3_win_years | mean_yield | mean_wp_et | mean_pfp_n | unique_nonzero_action_signatures | mean_irrigation_event_dap_sd | irrigation_future7_rain_abs_std_diff | mean_nitrogen_event_dap_sd | nitrogen_nstres_abs_std_diff | endpoint_pass_04206 | non_template_pass_04206 | irrigation_response_pass_04206 | nitrogen_response_pass_04206 | selected_candidate_pass_04206 | failure_reason_04206 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 10 | 2 | 9955.0 | 2.104 | 41.49 | 1 | 0.0 | 0.2006 | 0.0 | 0.0522 | False | False | True | False | False | 终点指标未通过；非零动作模板化；施肥胁迫响应不足 |
| 25000 | 0 | 0 | 3847.4 | 0.893 |  | 1 | 0.0 | 0.1613 | 0.0 |  | False | False | False | False | False | 终点指标未通过；非零动作模板化；灌溉天气响应不足；施肥胁迫响应不足 |
| 50000 | 0 | 0 | 3847.4 | 0.893 |  | 1 | 0.0 | 0.1613 | 0.0 |  | False | False | False | False | False | 终点指标未通过；非零动作模板化；灌溉天气响应不足；施肥胁迫响应不足 |
| 75000 | 10 | 6 | 9931.7 | 2.145 | 41.36 | 1 | 0.0 | 0.1613 | 0.0 | 0.0651 | True | False | False | False | False | 非零动作模板化；灌溉天气响应不足；施肥胁迫响应不足 |
| 100000 | 0 | 0 | 3847.4 | 0.893 |  | 1 | 0.0 | 0.1613 | 0.0 |  | False | False | False | False | False | 终点指标未通过；非零动作模板化；灌溉天气响应不足；施肥胁迫响应不足 |

## 判定

- 分支：`C_no_checkpoint_selected_under_weather_response_guardrail`
- 选中 checkpoint：`None`
- 结论：当前 042_02 的所有 checkpoint 中，没有一个可以同时作为“高指标 + 非模板化天气响应”的最终候选。
- 75K 仍可作为阶段性“指标型候选”保留，但不能被表述为已经学会天气自适应管理。
- 下一步应修改训练目标、teacher 数据或模型选择机制，让天气/土壤响应性进入学习过程，而不是继续硬挑 checkpoint。

## 输出

- selection table: `benchmark_results\042_06_sya_lowIC_weather_response_checkpoint_selection\tables\042_06_checkpoint_selection_table.csv`
- failure reasons: `benchmark_results\042_06_sya_lowIC_weather_response_checkpoint_selection\tables\042_06_checkpoint_failure_reasons.csv`
