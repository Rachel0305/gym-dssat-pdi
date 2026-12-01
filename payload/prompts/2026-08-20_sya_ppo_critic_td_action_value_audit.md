# Task 184：SYA PPO critic/one-step TD 动作价值审计

## 实验问题

本实验只回答一个问题：

> task 177 的 PPO 在 DAP 97/104 选择低价值 `I45/N0`，是因为 critic/value 也把 `I45` 估得更高，还是 actor 在近乎均匀概率下通过 deterministic argmax 漂到了 `I45`？

## 审计对象

- PPO 来源：task 177；
- checkpoint：1000 和 2000；
- seed：0；
- 站点：SYA；
- 天气情景：original、early_dry、mid_dry、late_dry、early_wet、mid_wet；
- 目标 DAP：97 和 104；
- 候选动作：目标状态真实合法动作，重点是 `I0/N0`、`I15/N0`、`I30/N0`、`I45/N0`。

## 方法

对每个 checkpoint、情景和目标 DAP：

1. 按该 checkpoint 的 PPO 确定性动作重放到目标 DAP 决策前；
2. 记录 actor probability 和 critic `V(s)`；
3. 从同一个目标状态重新开分支，分别执行每个合法候选动作一次；
4. 记录即时 reward、reward_unscaled、yield_component、resource_cost、stress_bonus；
5. 记录动作后下一状态 critic `V(s')`；
6. 计算 one-step critic TD proxy：`reward_scaled + gamma * V(s')`；
7. 比较 actor 选中的动作是否也是 one-step TD 最高动作。

## 解释边界

PPO 的 critic 是 state-value，不是 action-value。本实验构造的 `r + gamma * V(s')` 是一个局部一阶 TD proxy，用于判断 critic 是否在目标状态附近支持 `I45`，不能替代 task 182 的全季动作消融收益。

## 固定条件

本实验只读，不训练 PPO，不修改 reward、observation、weather、action mask、action grid、品种、土壤或基础管理。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_184_sya_ppo_critic_td_action_value_audit.py --config configs/184_sya_ppo_critic_td_action_value_audit.json
```
