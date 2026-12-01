# Task 175：SYA PPO reward 分量审计记录

> 本任务为只读审计，不包含 PPO 训练，不修改环境、奖励函数或原始结果。

## 数据范围

- 任务 172：12 个 daily CSV。
- 任务 174：12 个 daily CSV。
- 覆盖 checkpoint：[1000, 2000]。
- 覆盖情景：['early_dry', 'early_wet', 'late_dry', 'mid_dry', 'mid_wet', 'original']。

## 审计结果

- reward 重构误差最大绝对值：`2.8421709e-14`；通过阈值检查：`True`。
- SWFAC guardrail 非零行数：`0`。
- 对任务 172，guardrail 数值列存在但在当前六个 SYA 2005 情景中没有非零惩罚；对任务 174，guardrail 被关闭，字段本身不再输出。
- 因此可以排除“当前这组实验中 SWFAC guardrail 触发导致策略固定”，但不能据此推广到其他年份、站点或更强胁迫情景。

## 任务 172 与 174 的配对差异

- 相同 weather variant/checkpoint 的最大数值差异：`0`。
- 若该值为 0，说明关闭 guardrail 在当前输入上没有改变实际 reward 轨迹；这与 guardrail 从未触发相一致。

## 分量主导性

- `yield_component`：跨文件平均绝对 episode 总量 `1499.19`。
- `resource_cost`：跨文件平均绝对 episode 总量 `393.025`。
- `stress_relief_bonus`：跨文件平均绝对 episode 总量 `58.1864`。
- `swfac_guardrail_penalty`：跨文件平均绝对 episode 总量 `0`。

- 按平均绝对 episode 总量，当前主导分量是：`yield_component`。

## 下一步建议

- 优先审计终点 yield_component 的系数/尺度；先做低成本 reward 计算审计，再决定是否训练。
- 下一项实验仍应只改变一个因素，并先做 2K smoke；不能把本审计结果直接当成 PPO 泛化证明。

## 输出文件

- `benchmark_results/175_sya_reward_component_audit/175_episode_reward_components.csv`
- `benchmark_results/175_sya_reward_component_audit/175_component_summary_by_experiment_checkpoint.csv`
- `benchmark_results/175_sya_reward_component_audit/175_component_delta_174_vs_172.csv`
- `benchmark_results/175_sya_reward_component_audit/175_reward_component_audit.json`
