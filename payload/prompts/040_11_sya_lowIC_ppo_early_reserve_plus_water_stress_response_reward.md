# 040_11 SYA lowIC PPO 早期保留 + 水分胁迫响应奖励

## 背景

040_10 证明单纯惩罚 DAP1-30 早期过量灌溉可以减少早期用水，但不能保证 PPO 在后期水分胁迫出现时及时补水，结果整体产量和水分胁迫反而变差。

因此 040_11 在 040_10 基础上只新增一个过程项：

> DAP30 后，如果当前状态存在水分胁迫 `swfac > 0.05`，且本步没有灌溉，则给予惩罚；如果本步灌溉，则不扣该项。

这不是强制规则，PPO 仍然每天自由选择是否灌溉；但 reward 明确告诉它：后期水分胁迫出现时不能无响应。

## 与 040_10 保持一致的部分

- 输入：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 站点：SYA
- 训练年份：2005-2013
- 验证年份：2014-2023
- 算法：MaskablePPO
- seed：0
- 动作空间：I `{0,15,30,45}`，N `{0,40,80,120}`
- 约束：I160、N250、灌溉/施肥最小间隔7天、DAP90后禁氮
- PPO 参数：沿用 040_00/040_10
- 早期灌溉保留惩罚：沿用 040_10

## 新增 reward 项

在 040_10 reward 基础上，新增：

```text
if DAP > 30 and swfac_before_action > 0.05 and irrigation == 0:
    no_response_penalty = water_stress_no_response_cost * swfac_before_action
else:
    no_response_penalty = 0

reward_04011 = reward_04010 - no_response_penalty * reward_scale
```

固定参数：

```text
water_stress_response_start_dap = 31
water_stress_threshold = 0.05
water_stress_no_response_cost = 45.0
```

选择依据：

- 040_08 表明一次 I45 中后期灌溉对失败年有明显改善；
- 因此 no-response 的单位惩罚用 45 作为第一版固定值；
- 不做系数扫描。

## 判读标准

重点比较 040_11、040_10、040_00：

1. 是否仍能避免 DAP1-30 几乎打满；
2. DAP30 后是否出现更多真实灌溉响应；
3. 2014/2017 水分胁迫失败是否缓解；
4. 是否避免 040_10 中 2015/2019/2020 大幅减产的问题；
5. 是否出现 reward hacking，例如故意制造胁迫后灌水、后期无意义补水或完全打满。

## 停止线

- 先跑 2k smoke；
- smoke 运行失败或 reward 项不触发：停止；
- smoke 通过后才跑 100k；
- 100k 后如果仍然平均产量低于 040_00 且水分胁迫不降，不现场调系数。

