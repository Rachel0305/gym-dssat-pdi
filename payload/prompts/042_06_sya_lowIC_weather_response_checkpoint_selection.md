# 042_06 SYA lowIC 天气响应性 checkpoint 选择审计

## 背景

042_02 rerun100k 中，75K checkpoint 在终点指标上表现最好：10 个验证年份均至少一项指标超过四情景最高值，6/10 年份三项全超。

但 042_05 进一步证明：75K 的非零管理动作在 2014–2023 十个验证年中只有 1 套 signature，灌溉和施肥时机跨年标准差均为 0，说明它更像一个“模板型高指标策略”，不能直接解释为“根据天气/土壤胁迫自适应决策”。

因此 042_06 不再重新训练，而是正式执行一次带天气响应 guardrail 的 checkpoint selection：检查当前 042_02 已有的 0、25K、50K、75K、100K checkpoint 中，是否存在一个既满足终点指标，又满足天气响应性要求的候选。

## 任务性质

- 只读取 042_05 的 guardrail summary 和 action sequence 表。
- 不训练 PPO。
- 不运行 DSSAT。
- 不修改 checkpoint。
- 不修改 042_05 的预注册门槛。
- 不允许事后降低天气响应性要求来保留 75K。

## 输入

- `benchmark_results/042_05_sya_lowIC_04202_checkpoint_weather_response_guardrail/tables/042_05_checkpoint_response_guardrail_summary.csv`
- `benchmark_results/042_05_sya_lowIC_04202_checkpoint_weather_response_guardrail/tables/042_05_action_sequence_by_year_checkpoint.csv`

## 选择规则

按以下固定顺序筛选：

1. 终点指标通过：
   - `any_metric_win_years == 10`
   - `all3_win_years >= 5`
2. 非模板化通过：
   - `unique_nonzero_action_signatures >= 3`
3. 灌溉响应通过：
   - `mean_irrigation_event_dap_sd >= 3`
   - 或 `irrigation_future7_rain_abs_std_diff >= 0.2`
4. 施肥响应通过：
   - `mean_nitrogen_event_dap_sd >= 3`
   - 或 `nitrogen_nstres_abs_std_diff >= 0.2`
5. 总通过：
   - 上述 1–4 全部通过。

若多个 checkpoint 总通过，则优先选择：

1. `all3_win_years` 最大；
2. `any_metric_win_years` 最大；
3. `unique_nonzero_action_signatures` 最大；
4. `checkpoint_step` 较小者。

若没有 checkpoint 总通过，则：

- 不冻结任何 checkpoint 为“天气响应型策略”；
- 75K 可保留为“指标型/模板型阶段性候选”，但不能作为最终智能响应策略；
- 下一步应进入训练目标或 teacher 数据设计修改，而不是继续筛 checkpoint。

## 输出

- `benchmark_results/042_06_sya_lowIC_weather_response_checkpoint_selection/tables/042_06_checkpoint_selection_table.csv`
- `benchmark_results/042_06_sya_lowIC_weather_response_checkpoint_selection/tables/042_06_checkpoint_failure_reasons.csv`
- `docs/042_06_sya_lowIC_weather_response_checkpoint_selection_record.md`

## 停止条件

- 输入表缺失则停止。
- 若 042_05 没有输出响应性字段，则停止。
- 若没有 checkpoint 通过，不补跑、不改门槛，只记录阴性选择结果。
