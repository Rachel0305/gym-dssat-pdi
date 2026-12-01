# Task 179：SYA rain 观测尺度与 PPO 策略敏感性审计

## 目的

任务 178 已确认：rain 进入 observation、action mask 与天气无关，但任务 177 checkpoint 在真实 rain swap 下不改变动作。本任务进一步区分：

1. PPO 是否对 rain 通道在更大范围内完全不敏感；
2. 实际天气扰动的 rain 幅度是否太小，落在策略不改变动作的平坦区；
3. 26 维 observation 中 raw rain 的数值尺度是否明显偏弱或偏强。

## 严格边界

- 只读取任务 177 的 checkpoint 1000/2000；不训练、不更新模型。
- 不修改环境、reward、action mask、原始 task 177 输出。
- 新输出只写入 `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit/`。
- 对每个 checkpoint、每个六情景、每个逐日状态，固定当前基础 observation 的前 25 维和当前 action mask，只改变 observation 最后一维 rain。

## counterfactual rain sweep

使用确定性 PPO 推理，对同一个当前状态测试：

```text
rain_sweep = [0, 1, 5, 10, 20, 30, 50, 100, 250, 500]
```

其中 `500` 是当前 RainObservationWrapper 的 observation 上界，用于测试极端敏感性；它不是物理天气情景，也不写回 DSSAT。

## 必须记录

- 实际 observation 的 26 个维度逐维 min/max/mean/std；
- 实际 rain 的 min/max/std 和非零次数；
- 每个 rain sweep 值对应的 PPO action；
- 固定 mask 下 sweep action 是否改变、改变发生在哪些 rain 值；
- 实际 rain 范围内是否有 action 改变；
- 任务 177 checkpoint 1000/2000 是否一致。

## 判定原则

- 实际 rain 有变化，但从 `0–500` sweep 都不改变 action：checkpoint 对 rain 通道完全不敏感，问题更像 observation 使用/策略坍缩；
- 只有极端 rain 才改变 action，而实际 rain 范围内不变：可能是 rain 数值尺度或实际扰动幅度不足；
- 实际 rain 范围内 sweep 能改变 action，但六情景实际 action 仍固定：需要转向 action-conditioned payoff/情景差异诊断；
- 不把 counterfactual rain sweep 当作新的物理情景，也不把它作为正式泛化验证。
