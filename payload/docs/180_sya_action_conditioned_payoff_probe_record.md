# Task 180：SYA action-conditioned payoff / threshold probe

> 只读 inference audit；没有训练 PPO，没有改变天气、观测、reward、mask 或 action grid。

- checkpoint：`2000`；情景数：`6`；目标 DAP：`[8, 31, 61]`。
- 候选动作记录行数：`288`；physical gate：`True`。
- diagnosis：`local_action_payoff_ordering_is_fixed_across_tested_weather_scenarios`。
- 相对 original 的 top action 改变次数：`0`。
- 相对 original 的完整 action ranking 改变次数：`0`。

## 解释边界

候选动作只执行一步，因此结果用于判断局部 action-conditioned payoff 是否有差异；不能直接当作整季最优动作。若排序随情景改变，下一步应做固定前缀、长时域反事实 rollout；若排序不变，则应重点检查延迟产量信用分配、观测归一化和策略阈值。

## 输出

- `benchmark_results/180_sya_action_conditioned_payoff_probe/180_result.json`
- `benchmark_results/180_sya_action_conditioned_payoff_probe/evaluation/180_action_grid_probe.csv`
- `benchmark_results/180_sya_action_conditioned_payoff_probe/evaluation/180_action_grid_summary.csv`
- `benchmark_results/180_sya_action_conditioned_payoff_probe/evaluation/180_action_ranking_comparison.csv`
