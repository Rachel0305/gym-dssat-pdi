# 040_13 SYA lowIC PPO early irrigation hard reserve mask

## 背景

040_00 的 SYA lowIC 自由时序 MaskablePPO 在验证年 2014–2023 中表现出一个稳定问题：灌溉预算几乎全部集中在 DAP1–30，导致 2014、2017 等年份中后期水分胁迫无法压住。

040_08 的反事实结果显示：如果不增加全季灌溉总量，只是把一部分早期灌溉预算保留到 DAP30 以后并在水分胁迫出现时释放，10个验证年中有7年产量改善，平均产量提高约482 kg/ha。但这只是反事实规则，不是训练结果。

040_10/040_11 尝试把这一思想写成 reward 惩罚，结果没有稳定超过 040_00。说明弱 reward 惩罚不足以保证 PPO 学会保留中后期水分预算。

## 本轮问题

是否可以把“前期不能用光全季水分预算”作为 action mask / safety layer 的硬约束，而不是 reward 惩罚？

## 唯一改动

在既有 action safety 基础上新增一条硬 mask：

```text
if DAP <= 30:
    cumulative_irrigation_after_action <= 90 mm
```

也就是说，DAP1–30 内累计灌溉最多 90 mm；剩余水量仍可在 DAP31 之后由 PPO 自由决定是否使用。

## 保持不变

- 输入数据：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 站点：SYA
- 训练年份：2005–2013
- 验证年份：2014–2023
- 算法：MaskablePPO
- 总训练步数：100000
- checkpoint：25000、50000、75000、100000
- 动作档位：
  - 灌溉 `{0, 15, 30, 45}` mm
  - 施氮 `{0, 40, 80, 120}` kg/ha
- 原有 action safety：
  - 单季灌溉 soft limit 160 mm
  - 单季施氮 soft limit 250 kg/ha
  - 灌溉最小间隔 7 天
  - 施氮最小间隔 7 天
  - DAP90 后禁氮
- reward：沿用 032/040_00 stress-aware reward，不叠加 040_10/040_11 的额外惩罚。

## 预注册判据

### 通过

若某个 checkpoint 相比 040_00 checkpoint 75000：

- 平均产量不低于 040_00；
- 最低产量不低于 040_00；
- 平均水分胁迫天数不高于 040_00；
- 且 DAP1–30 灌溉累计不超过 90 mm；

则可作为下一步扩大到其他站点/seed 的候选。

### 接近但未通过

若平均产量略低，但最低产量或水分胁迫明显改善，则记录为“机制有效但产量代价未解决”，不得现场继续调阈值。

### 不通过

若平均产量明显下降，或水分胁迫没有改善，则停止该 hard reserve mask 方向，不继续现场调 DAP 或 90mm 阈值。

## 执行纪律

先 dry-run，再 2k smoke，再决定是否运行 100k。所有 prompt、脚本、记录、轻量表格均保留。

