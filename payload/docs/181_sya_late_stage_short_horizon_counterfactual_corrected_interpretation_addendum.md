# Task 181 tie-aware 结果解读补充

- 该审计只读取已完成的 96 条 candidate-horizon 记录，没有运行 DSSAT 或 PPO。
- 24 个情景×目标DAP×horizon 组合中，PPO 目标动作和 reward 最优动作均为 no-op。
- reward 排序均为 `0>4>8>12`，对应灌溉成本递增。
- GRNWT 的正确并列表示均为 `0=4=8=12`；原始 action-index 排名不应解释为产量优劣。
- 同一组合内最大 GRNWT 差异为 0，天气改变了总体生长量，但没有改变目标日灌溉的 7/14 天边际产量价值。
- 仅 early_wet 和 mid_wet 的 DAP111、14天、I45 分支出现轻微 NSTRES 增加，GRNWT 仍未改变。
- 结论边界：不能由 14 天结果推断整季灌溉无效。
