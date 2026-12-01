# Task 175：SYA PPO reward 分量审计（只读、无训练）

## 目的

基于任务 172 和 174 已完成的正式 smoke 输出，回答：

1. 每个 reward 分量在一个 episode 中实际贡献了多少；
2. 这些分量在什么 DAP/生育阶段发生；
3. SWFAC guardrail 是否真的触发过；
4. CSV 中的分量是否能够重构 `reward_unscaled`；
5. 下一项 reward 消融应该优先检查哪个分量。

## 严格边界

- 只读取 `benchmark_results/172_sya_weather_aug_rain_observation_smoke2k` 和 `benchmark_results/174_sya_weather_aug_rain_obs_no_swfac_guardrail_smoke2k`。
- 不重新训练 PPO，不修改原始 WTH、模型、环境、奖励函数和已有结果。
- 使用两个任务中所有 SYA `*_daily.csv` 文件，按 weather variant 和 checkpoint 配对比较。
- 重点审计 `yield_component`、`resource_cost`、`stress_relief_bonus`，以及可用时的 `swfac_guardrail_penalty_unscaled/scaled`。
- 对每个文件报告逐日非零次数、DAP 范围、episode 总量、绝对贡献占比、reward 重构误差。
- 终点产量项不能只看总和；必须同时报告它首次/最后出现的 DAP 和非零行数。
- 若 174 没有 guardrail 数值列，则记录为“字段不存在/按 0 计”，并使用 172 的实际字段检查是否曾触发。

## 输出

在 `benchmark_results/175_sya_reward_component_audit/` 生成：

- `175_episode_reward_components.csv`：每个 daily 文件一行；
- `175_component_summary_by_experiment_checkpoint.csv`：按任务和 checkpoint 汇总；
- `175_component_delta_174_vs_172.csv`：相同情景和 checkpoint 的差值；
- `175_reward_component_audit.json`：机器可读结论和下一步建议。

并生成 `docs/175_sya_reward_component_audit_record.md`，明确区分：

- “guardrail 没有触发”；
- “guardrail 不是造成固定策略的原因”；
- “reward 的主要有效驱动是什么”；
- “下一步应该消融什么”；

## 判定原则

- 先确认数据完整和 reward 重构误差，再讨论机制解释。
- 若 guardrail 绝对贡献总和为 0，结论只能是“在当前 SYA 2005 六情景和两个 checkpoint 中未触发”，不能推广到其他年份或站点。
- 若资源成本、胁迫缓解奖励或终点产量项明显占主导，下一项实验只消融其中一个分量，继续保持天气观测、动作空间和其他奖励项不变。
- 本任务本身不启动 5K/10K/20K 训练；训练决策必须等审计结果后再做。
