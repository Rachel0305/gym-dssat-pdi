# Task 180：SYA action-conditioned payoff / threshold probe

## 目的

在不继续训练 PPO 的前提下，检查同一个天气情景、同一个生育阶段和同一个前序管理轨迹下，16 个候选水氮动作是否产生不同的 DSSAT 即时响应，以及不同天气情景的候选动作收益排序是否发生变化。

## 控制条件

- 使用 task 177 的 dense daily grain-growth reward、直接当前 `RAIN` 观测、原 7-day action mask、关闭 SWFAC guardrail 的运行时环境。
- 使用 task 177 的 checkpoint 2000，确定性地重放每个情景到 DAP 8、31、61。
- 每个目标 DAP 先记录 PPO 生成的前序动作序列；随后为每个候选动作重新初始化 DSSAT 并重放完全相同的前序动作，确保候选动作从同一个状态出发。
- 只替换当前一步动作；不改变天气、不改变观测、不改变 mask、不改变奖励函数、不继续训练。
- 每个目标 DAP 的候选动作仅限实际 action mask 允许的动作。

## 记录内容

记录候选动作的灌溉量、施氮量、即时 reward、未缩放 reward、daily GRNWT 增量、资源成本、胁迫缓解 bonus、SWFAC/NSTRES 前后值和当前 rain。

## 解释边界

这是局部 action-conditioned payoff probe。它可以回答“动作是否有可区分的即时物理/奖励响应”和“情景是否改变局部动作排序”，不能直接证明某个动作是整季最优动作；若即时排序几乎不变，还需要长时域反事实 rollout 才能判断延迟产量收益。
