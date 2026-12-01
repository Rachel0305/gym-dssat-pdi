# 040_15 SYA lowIC PPO 施氮合并反事实审计

## 背景

040_13 的 hard-reserve MaskablePPO 在 SYA lowIC 验证年 2014–2023 上显著改善了灌溉时序，选中的 checkpoint25k 在水分胁迫控制和产量上比 040_00 更好。

但 040_14 的逐年五情景图显示，PPO 的施氮措施仍表现为前期频繁小剂量施肥：

- DAP1 N40
- DAP8 N40
- DAP15 N40
- DAP22 N40
- DAP29 N40
- DAP36 N40

总施氮量为 N240。这个行为满足当前约束，但农艺解释上偏弱，因为现实管理中每次施肥通常有人工、机械、作业成本，频繁 N40 不一定合理。

## 本任务问题

不重新训练 PPO，只回答一个问题：

> PPO 的前期频繁 N40 是否对产量/胁迫控制确实必要？

如果把 N240 合并成更少次数的施肥，且保持 PPO 原灌溉方案不变，DSSAT 结果是否明显变差？

## 固定边界

- 不训练 PPO/DQN。
- 不修改 reward。
- 不修改 lowIC 输入。
- 不修改 040_13 checkpoint 选择。
- 只使用 SYA 2014–2023。
- 原 PPO 结果使用 040_14 从 040_13 validation daily CSV 提取的权威结果。
- 合并方案通过 DSSAT 静态管理表执行。
- 所有合并方案保持总施氮量 N240，不改变 PPO 原灌溉总量和灌溉日期。

## 反事实方案

基准：

- `ppo_original`: 040_13 ckpt25k 原 PPO 措施。
- `ppo_static_original`: 把 PPO 原 N40×6 和原灌溉方案写入静态 MZX 管理表再跑一遍，用于校准静态 DSSAT 路径能否复现在线 PPO 路径。

合并施氮方案：

- `n_merge_3_early`: DAP1 N80, DAP15 N80, DAP29 N80。
- `n_merge_2_early`: DAP1 N120, DAP22 N120。
- `n_merge_3_mid`: DAP1 N80, DAP30 N80, DAP50 N80。

灌溉全部沿用 PPO：

- DAP1 I45
- DAP8 I45
- DAP31 I30
- DAP38 I30

## 判定标准

逐年比较每个合并方案相对 `ppo_original` 的变化：

- `yield_delta_kg_ha = merged_yield - ppo_original_yield`
- `max_nstd_delta = merged_max_nstd - ppo_original_max_nstd`
- `PFP_N_delta = merged_PFP_N - ppo_original_PFP_N`
- `operation_count_delta = merged_n_events - ppo_original_n_events`

解释分支：

- 校准前提：若 `ppo_static_original` 与 `ppo_original` 的产量/胁迫差异很大，则说明静态 MZX 路径和在线 PPO action 路径不可直接比较；本任务只能作为执行路径诊断，不能直接判定合并施肥是否必要。
- A：若某个合并方案在多数年份产量下降很小、氮胁迫不明显增加，同时施肥次数显著下降，则说明 PPO 频繁 N40 不是必要行为。下一版训练可加入最大施肥事件数、施肥事件成本或更长施肥间隔。
- B：若所有合并方案都显著降产或显著增加氮胁迫，则说明 PPO 频繁小施可能在 lowIC 条件下有功能性作用。下一步应保留该现象，但需要用“前期分次追肥/类 fertigation”谨慎解释。
- C：若不同年份反应不一致，则不能直接加统一硬约束，应先按年份或胁迫类型分层。

## 输出

- 方案×年份终值表。
- 方案×年份管理事件表。
- 相对 PPO 原方案差值表。
- 每年一张施氮合并反事实日过程图。
- 中文实验记录。
