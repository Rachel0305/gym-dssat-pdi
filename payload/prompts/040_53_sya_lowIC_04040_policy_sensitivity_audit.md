# 040_53 SYA lowIC 040_40 PPO 策略状态敏感性审计

## 目的

本任务不训练模型、不修改 DSSAT 输入、不修改 reward、不修改 action mask。

问题来自 040_44：040_40 checkpoint100000 在 SYA 2014–2023 十个验证年中的灌溉序列完全一致，说明当前 PPO 候选虽然指标表现尚可，但管理措施看起来像固定模板。040_53 要回答一个更基础的问题：

> 040_40 PPO 在决策时到底会不会响应观测状态变化？

## 固定对象

- 模型：`benchmark_results/040_40_sya_lowIC_ppo_yield_guardrail_v3/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt100000.zip`
- 输入目录：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 年份：SYA 2014–2023 验证年
- 训练：无
- DSSAT 反事实重跑：无

## 审计方法

沿 040_40 原 checkpoint100000 的确定性策略轨迹正常运行每个验证年。在若干关键 DAP 的动作决策之前，复制当前 policy observation，并构造以下扰动版本：

- `baseline`：原始观测；
- `low_sw`：把 040_47 已解析的 `sw` 观测维度设为经验低分位；
- `high_sw`：把 `sw` 设为经验高分位；
- `high_nstres`：把 040_47 已解析的 `nstres` 维度设为高胁迫值；
- `low_srad` / `high_srad`：把 040_47 已解析的 `srad` 维度设为经验低/高分位。

对每个扰动版本，使用同一个 action mask 和同一个 PPO checkpoint 重新计算 deterministic action。记录：

- 原始 action；
- 扰动后 action；
- 是否改变；
- 对应灌溉/施氮档位；
- 如果接口可用，记录 masked action probability。

## 预注册判读

- 若多数状态扰动后 action 完全不变，则说明当前 040_40 策略对这些已解析环境变量的局部敏感性不足，后续应优先考虑 observation/reward/训练年份分布，而不是继续换算法。
- 若扰动能系统改变 action，但真实年份输出仍趋同，则说明模型具备响应能力，但真实验证年份输入状态没有把策略推过动作阈值，后续应检查训练分布和 reward 强度。
- 若概率变化但 deterministic action 不变，则说明策略可能有弱敏感性但 argmax margin 太大，后续应记录为“固定模板倾向”，不直接判为输入无效。

## 停止线

本任务只允许输出审计表和记录文档；不得根据结果现场修改 reward、约束或训练配置。
