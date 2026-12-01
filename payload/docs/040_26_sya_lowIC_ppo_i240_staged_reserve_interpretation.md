# 040_26 SYA lowIC PPO I240 结果解释

## 一句话结论

040_26 没有训练成功。

040_25 已经证明“约 240 mm 灌溉总量在物理上/农学模拟上是可行的”：在 040_24 固定策略基础上，中后期补水到约 240 mm 后，验证年均值产量几乎追平 official expert，同时仍有节水、节氮和更高 PFP_N 的空间。

但 040_26 把这个 I240 空间接入 PPO 训练后，PPO 并没有主动学会使用这部分水。随着训练推进，策略反而变得更省水、更低产：

- 25k：平均灌溉 105 mm，平均产量 6683 kg/ha；
- 50k：平均灌溉 30 mm，平均产量 3605 kg/ha；
- 75k：平均灌溉 30 mm，平均产量 1816 kg/ha；
- 100k：平均灌溉 45 mm，平均产量 5559 kg/ha。

因此，这次结果说明：

> “I240 可行”不等于“当前 reward + PPO 会自动学会用到 I240”。当前训练目标仍然倾向于低投入解，或者缺少足够强的产量/水分胁迫 guardrail 来阻止策略为了省成本而牺牲产量。

## 关键对比

| 来源 | checkpoint/分支 | 平均产量 kg/ha | 平均灌溉 mm | 平均施氮 kg/ha | 平均 PFP_N |
|---|---:|---:|---:|---:|---:|
| 040_24 训练 I160 | 100k | 8139 | 150 | 240 | 33.91 |
| 040_25 反事实补水 | plus90_to_240 | 10061 | 240 | 240 | 41.92 |
| 040_26 训练 I240 | 25k | 6683 | 105 | 240 | 27.85 |
| 040_26 训练 I240 | 50k | 3605 | 30 | 40 | 90.13 |
| 040_26 训练 I240 | 75k | 1816 | 30 | 0 | NA |
| 040_26 训练 I240 | 100k | 5559 | 45 | 204 | 27.26 |

## 对下一步的含义

下一步不应继续微调 75/150/240 mm 阈值，因为 040_26 的失败不是 cap 违规，也不是 I240 不可行。更可能的问题是：

1. reward/checkpoint 选择仍然把“省成本”看得过重；
2. 对低产或长期水分胁迫缺少硬 guardrail；
3. PPO 在当前 reward 下会把额外可用水视为可以不用的成本，而不是产量恢复所需资源。

建议下一步改进方向：

- 保留 I240 的动作空间和分阶段储备；
- 新增明确的产量或水分胁迫 guardrail；
- guardrail 只用于 checkpoint 选择或轻量惩罚，先不要同时改很多东西；
- 继续保留 040_25 作为“目标可行性上界”证据。

## 输出位置

- 主汇总：`benchmark_results/040_26_sya_lowIC_ppo_i240_staged_reserve/evaluation/040_26_validation_summary_by_station_checkpoint.csv`
- 逐年表：`benchmark_results/040_26_sya_lowIC_ppo_i240_staged_reserve/evaluation/040_26_checkpoint_validation_summary.csv`
- 关键对比表：`benchmark_results/040_26_sya_lowIC_ppo_i240_staged_reserve/evaluation/040_26_key_comparison_vs_04024_04025.csv`
- 自动记录：`docs/040_26_sya_lowIC_ppo_i240_staged_reserve_record.md`

