# 040_09 SYA lowIC PPO checkpoint 水分 guardrail 离线审计

## 背景

040_04 发现 PPO 75k 在 SYA lowIC 验证期 2014/2017 存在明确水分胁迫失败。040_06 发现 75k 的灌溉预算高度集中在 DAP1-30。040_08 证明把早期水分预算转移到后期胁迫期，在多数年份能提高产量，但会伤害少数年份，因此不宜直接变成硬规则。

本任务不重新训练、不重新跑 DSSAT，而是回看 040_00 已经保存的 PPO checkpoints，判断现有训练轨迹里是否已经路过更好的 checkpoint。

## 输入

- 040_00 PPO evaluation summary：
  `benchmark_results/040_00_sya_lowIC_free_timing_maskableppo/evaluation/040_00_checkpoint_validation_summary.csv`
- 040_00 PPO daily outputs，用于重新统计灌溉在 DAP1-30、31-60、61-90、91+ 的分布。

## 固定候选

- checkpoint 25000
- checkpoint 50000
- checkpoint 75000
- checkpoint 100000

## 审计指标

每个 checkpoint 汇总 2014-2023 验证期：

- 平均产量
- 最低产量
- 平均总灌溉
- 平均总施氮
- 平均水分胁迫天数 `swfac_days_gt_0p05`
- 最大水分胁迫天数
- 水分失败年份数：`swfac_days_gt_0p05 >= 20`
- DAP1-30 灌溉占比
- 是否存在 DAP30 后灌溉
- 每年逐项表现

## 判读方式

不用新 reward 权重，不做调参式重排序。

1. 先确定原始选择：平均产量最高 checkpoint。
2. 再做 Pareto 审计：
   - A 支配 B 的条件：
     - A 平均产量不低于 B；
     - A 平均水分胁迫天数不高于 B；
     - A 最大水分胁迫天数不高于 B；
     - 三项至少一项严格更好。
3. 如果存在支配原始选择的 checkpoint，说明可直接换 checkpoint 选择规则。
4. 如果不存在支配原始选择的 checkpoint，但存在“产量接近、胁迫明显更低”的 checkpoint，则只能作为候选，不能直接替代，需要后续明确 guardrail 判据。
5. 如果没有这样的 checkpoint，说明现有 PPO 训练轨迹没有路过明显更合理水分分配，下一步需要改训练机制或约束，而不是只改 checkpoint 选择。

## 输出

- `040_09_checkpoint_guardrail_summary.csv`
- `040_09_checkpoint_year_detail.csv`
- `040_09_pareto_dominance.csv`
- `040_09_result.json`
- `docs/040_09_sya_lowIC_ppo_checkpoint_water_guardrail_audit_record.md`

