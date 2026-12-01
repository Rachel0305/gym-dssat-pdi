# Task 178：SYA 天气观测—action mask—策略响应通路审计

## 目的

任务 177 的每日籽粒增量 reward 没有让 PPO 在六个降雨情景之间改变管理动作。本任务只读使用任务 177 的 checkpoint，定位问题发生在：

1. 天气情景是否真的产生了不同的 `rain` 观测；
2. action mask 是否意外地随天气改变，或反过来完全没有提供天气相关信息；
3. 在保持当前环境状态和 action mask 不变时，仅替换观测中的 rain 通道，PPO 是否会改变动作。

## 严格边界

- 不训练 PPO；使用任务 177 的 checkpoint 1000 和 2000。
- 不修改 reward、环境、动作空间、action mask、模型和原始 177 输出。
- 只新建 `benchmark_results/178_sya_weather_signal_pathway_audit/` 输出。
- 仍使用 SYA、六个 2005 物理情景、seed 0。
- 使用确定性 `model.predict(..., deterministic=True)`。

## 审计方法

对每个 checkpoint 和每个天气情景逐日运行环境：

1. 读取实际 observation 和当前 action mask；
2. 保存实际 `rain` 值、mask 位向量、实际 PPO action；
3. 构造一个只修改最后一维 rain 的 counterfactual observation：

```text
obs_counterfactual = obs_actual.copy()
obs_counterfactual[-1] = rain_original_same_DAP
```

4. 使用同一个当前 action mask，把实际 observation 和 counterfactual observation 分别送入同一个 PPO checkpoint；
5. 比较两次 action 是否不同；
6. 同时将各情景实际 mask 与 original 情景同 DAP 的 mask 比较。

## 输出

生成：

- `178_stepwise_weather_signal_audit.csv`：逐 checkpoint、情景、DAP 的 rain、mask、实际 action 和 rain-swap action；
- `178_pathway_summary.csv`：按 checkpoint/情景汇总 rain 差异、mask 差异、实际跨情景 action 差异、rain-swap action 差异；
- `178_result.json`：机器可读的路径诊断结论；
- `docs/178_sya_weather_signal_pathway_audit_record.md`：人工可读记录。

## 判定逻辑

- `rain` 情景值不变：天气生成、renderer 或 observation 读取链路有问题；
- `rain` 不同但 mask 也不同：检查 mask 是否意外使用了天气；
- `rain` 不同、mask 相同、rain-swap 能改变 action：PPO 具备读取天气通道的能力，真实情景仍固定可能是训练/情景 payoff 问题；
- `rain` 不同、mask 相同、rain-swap 也不能改变 action：当前 PPO checkpoint 对该天气通道不敏感，需继续检查通道尺度、训练信号或策略坍缩；
- 所有结论只针对任务 177 的 checkpoint 和当前六个情景，不能推广到其他站点或年份。
