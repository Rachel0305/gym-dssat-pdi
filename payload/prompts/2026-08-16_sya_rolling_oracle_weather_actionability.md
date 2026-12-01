# 139_00 SY rolling oracle 天气动作可利用性验证

## 目的

上一轮 138 的 PPO 在真实、干和湿天气下几乎保持相同动作。本轮不再训练 PPO，而是构造一个“理论上知道未来 7 天并逐日试算候选动作”的 rolling oracle，回答：天气是否真的会改变可达到更高产量的灌溉动作。

这只是动作可利用性上限参照，不是 PPO 性能结果，也不代表可部署的在线控制器。

## 循环定义

在每个目标 DAP 的 7 日窗口内：

1. 使用当前天气情景的 DSSAT 状态；
2. 查看从明天开始的 7 天天气窗口；
3. 对 I=[0,15,30,45] mm、N=0 的每个合法候选动作做独立 DSSAT 重放；
4. 以季末 grain weight 最大为主判据、同产量时选择较少灌溉；
5. 把选中动作带入下一天，再重复 7 日。

候选动作之外的前缀和后缀沿用同一 checkpoint 的参考动作，以隔离当前天气窗口与当前灌溉动作的作用。

## 固定范围

- SYA/SY、originIC、seed=0；参考动作来自 126_00 已存在的 2K rolling-forecast checkpoint daily trajectory。
- 年份：2017、2019、2023；目标 DAP：45、60。
- 情景：actual（原始未来 7 天）、wet（未来 7 天每天 15 mm）、dry（未来 7 天每天 0 mm）。
- 只改变每个目标窗口的 rendered WTH 副本；源 WTH 不得修改。
- 不启用 native DSSAT automatic irrigation，不使用 `dssat_auto_external_n`，不训练、不做五情景 replay。

## 必须记录和闸门

- 每个候选的合法性、候选终点产量、选中动作、7 日动作序列、候选动作范围和 mask/传输 mismatch。
- smoke 先只跑 2017/DAP45/actual；通过后才运行完整 3 年 × 2 个 DAP × 3 情景。
- 若不同天气情景选出不同动作，说明天气具有可利用的动作增量；若 oracle 也选出相同动作，才支持“该天气窗口对当前动作确实不重要”。
- 无论结果如何，都不能把 oracle 结果写成 PPO 已经优于基线；也不能从没有 ETCP 的输出推断 WP_ET。
- 串行运行，禁止长训练、25K/50K/75K/100K 和并行 DSSAT。
