# 040_10 SYA lowIC PPO 早期灌溉预算保留惩罚

## 背景

040_04 发现 SYA lowIC PPO 75k 在 2014 和 2017 存在明确水分胁迫失败。040_06 发现 PPO 的灌溉高度集中于 DAP1-30。040_08 进一步证明：如果把一部分早期灌溉预算保留到后期水分胁迫出现时释放，多数年份产量提高；但硬性重分配会伤害少数年份，因此不宜直接改成硬规则。

本任务正式修改 PPO reward，但只改一个机制：

> 对 DAP1-30 内累计灌溉超过 90 mm 的新增部分施加软惩罚，鼓励 PPO 保留后期灌溉响应能力。

## 与 040_00 保持一致的部分

- 输入数据：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 站点：SYA
- 训练年份：2005-2013
- 验证年份：2014-2023
- 算法：MaskablePPO
- seed：0
- 正式训练步数：100000
- checkpoint：25000、50000、75000、100000
- PPO 参数沿用 040_00：
  - learning_rate 0.0003
  - gamma 1.0
  - gae_lambda 1.0
  - n_steps 144
  - batch_size 144
  - n_epochs 5
  - ent_coef 0.01
  - clip_range 0.2
  - net_arch [64, 64]
- 动作空间不变：
  - irrigation_levels `{0, 15, 30, 45}` mm
  - nitrogen_levels `{0, 40, 80, 120}` kg/ha
- 安全约束不变：
  - 单季灌溉上限 160 mm
  - 单季施氮上限 250 kg/ha
  - 灌溉最小间隔 7 天
  - 施肥最小间隔 7 天
  - DAP90 后禁氮

## 新增 reward 项

原 040_00 reward：

```text
reward_unscaled =
    terminal_yield_component
    - water_cost * irrigation
    - nitrogen_cost * nitrogen
    + stress_relief_bonus
```

040_10 新增：

```text
early_overuse_increment =
    max(0, cumulative_irrigation_after - 90)
    - max(0, cumulative_irrigation_before - 90)
    only if DAP <= 30

early_reserve_penalty =
    early_overuse_cost * early_overuse_increment
```

最终：

```text
reward_unscaled_04010 =
    reward_unscaled_04000
    - early_reserve_penalty
```

固定参数：

```text
early_reserve_dap_end = 30
early_irrigation_free_allowance = 90 mm
early_overuse_cost = water_cost = 1.1
```

注意：这不是硬约束。PPO 仍然可以在 DAP1-30 使用超过 90 mm 的水，只是如果这么做，需要用更高的最终产量/胁迫缓解收益来抵消额外惩罚。

## 判读标准

重点比较 040_10 与 040_00：

1. DAP1-30 灌溉占比是否下降；
2. 2014/2017 水分胁迫是否下降；
3. 平均产量是否不低于 040_00 75k；
4. 是否伤害 2016/2021/2022 等原本较好年份；
5. 是否出现新的不合理行为，例如完全不灌水、极端晚灌或氮管理崩溃。

## 停止线

- smoke 失败或 reward closure 明显异常：不进入 100k。
- 100k 后如果仍然早期打满且产量无改善：不继续现场调系数，先记录为阴性。
- 不做 early_overuse_cost 网格扫描；如果需要调该系数，另立新任务。

