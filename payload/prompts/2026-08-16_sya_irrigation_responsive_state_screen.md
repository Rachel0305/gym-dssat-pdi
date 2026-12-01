# SY 灌溉响应状态筛选

## 目的

121 的天气情景全季 oracle 使用了 2014、2018、2022 的固定 DAP 状态。下一轮天气—动作实验应优先使用 DSSAT 情景池中确实存在水分胁迫、且灌溉能够带来产量或利润改善的年份。本轮只读取既有情景池，不运行 DSSAT，不训练 PPO。

## 筛选规则

- 站点固定为 SYA。
- 水分胁迫候选：`has_water_stress=true`，或 `swfac_stress_days_gt_0p05>0`，或 `max_swfac>0.05`。
- 灌溉响应候选：`irrigation_responsive=true`，或 `yield_gain_from_irrigation_at_same_N>0`。
- 优先级：灌溉响应 > 水分胁迫 > 同氮灌溉增产幅度 > 水分胁迫天数；保留年份、情景类型和原始字段。
- 不把筛选结果当作 PPO 性能结果；它只决定下一轮天气滚动 oracle 的候选年份。

## 禁止事项

- 不训练 PPO，不修改 WTH/MZX/SOL，不启动 DSSAT。
- 不把训练/校准情景和验证情景混为一谈；输出中保留原始 `recommended_for_ppo_eval` 等标记。

## 输出

输出完整 SY 年份表、候选优先级表和建议的下一轮候选年份。下一轮应从排名靠前且属于 PPO 验证范围的年份中选择 DAP，再做 PPO linked-management 的滚动天气情景实验；native automatic irrigation 仍是独立比较情景。
