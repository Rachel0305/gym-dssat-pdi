# 173 灌溉最小间隔掩码敏感性解释

## 实验有效性

- 继承 task 172 的直接 `rain` 观测，观测维度为 26；
- 保存模型实际 `ent_coef=0.02`；
- reward、动作网格、天气情景和物理年份均未改变；
- 唯一掩码改变为 `min_days_between_irrigation: 7 -> 1`；
- 施肥最小间隔仍为 7 天，季节上限、DAP 范围和 DAP90 后期保留规则不变。

## 结果

`action_response_passed=false`。

在 2K checkpoint：

- 六个天气情景 DAP1 之后的动作变化率均为 0；
- 六个情景的动作序列完全相同；
- 总灌溉均为 240 mm，总施氮均为 240 kg/ha；
- 与 task 172 的 2K 结果相比，灌溉非零事件数由 6 次增加到 16 次，说明放宽 7 天灌溉间隔确实扩大了可执行动作空间并减少了强制 no-op；
- 但动作仍不随天气情景改变。

## 诊断含义

该实验确认：

1. 七天灌溉间隔是“动作稀疏/大量 no-op”的真实贡献因素；
2. 七天灌溉间隔不是“六个天气情景最终采取固定策略”的充分原因；
3. 在当前 reward、观测和剩余掩码约束下，PPO 仍然选择同一套跨情景管理日程。

因此下一步不应继续放宽更多安全规则来追求 PPO 产生差异，而应转向 reward credit assignment：先隔离终点产量项、即时水氮成本和 SWFAC 过程惩罚中的一个因素。所有掩码规则都放开会改变管理问题本身，无法继续解释当前策略坍缩原因。

## 结果文件

- [结果 JSON](../benchmark_results/173_sya_weather_aug_rain_obs_irrigation_gap1_smoke2k/173_result.json)
- [动作变化摘要](../benchmark_results/173_sya_weather_aug_rain_obs_irrigation_gap1_smoke2k/evaluation/173_action_change_summary.csv)
- [情景指标](../benchmark_results/173_sya_weather_aug_rain_obs_irrigation_gap1_smoke2k/evaluation/173_scenario_episode_metrics.csv)
- [实验 Prompt](../prompts/2026-08-19_sya_weather_aug_rain_obs_irrigation_gap1_smoke2k.md)
