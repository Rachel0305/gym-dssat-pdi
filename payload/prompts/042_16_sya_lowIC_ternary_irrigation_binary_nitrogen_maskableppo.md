# 042_16 SYA lowIC ternary-irrigation / binary-nitrogen MaskablePPO

## 背景

042_10--042_15 已经冻结了一条 SYA/SY 站点 lowIC 条件下的 binary-timing PPO 流程：

- 每日环境运行，agent 每天观察并决策；
- 动作受 action mask、安全层、7 天最小操作间隔、单季水氮上限、DAP90 后禁氮、后期灌溉 reserve mask 限制；
- 动作空间被压缩为灌溉 `[0,45]` mm、施氮 `[0,80]` kg/ha；
- 25K checkpoint 在指标和措施合理性上目前表现最好，但灌溉剂量表达能力偏粗。

本任务只做一个窄改动：给灌溉增加一个中等档位 30 mm，检查“水量档位过粗”是否限制了 PPO 在不同年份中的灌溉响应。

## 固定不变项

继承 042_10/040_36 的以下设置，不改 reward、不改训练框架、不改输入数据、不改年份划分：

- 输入数据：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 站点：`SYA`
- 训练/验证年份划分：沿用 032_22/042_10 的 half split
- 算法：MaskablePPO
- 奖励函数：继承 040_36/040_28
- 安全约束：继承 040_36，包括 7 天间隔、单季上限、DAP90 后禁氮、后期灌溉 reserve mask
- checkpoint：默认 25K/50K/75K/100K

## 唯一改动

动作空间从 042_10 的：

```text
irrigation: [0, 45]
nitrogen:   [0, 80]
```

改为：

```text
irrigation: [0, 30, 45]
nitrogen:   [0, 80]
```

组合动作数从 4 个增加到 6 个。

## 预注册解释

如果 042_16 比 042_10/042_12 表现更好：

- 说明单一 45 mm 灌溉档位可能过粗；
- 30 mm 中等灌溉档位有助于在湿润年份或轻度缺水年份减少不必要灌溉。

如果 042_16 措施再次变得频繁或模板化：

- 说明增加剂量自由度会重新带来措施合理性风险；
- 后续不应继续盲目增加动作档位，而应先强化动作响应性/事件成本/guardrail。

## 执行顺序

1. 先运行 dry-run，确认 lowIC 路径、动作档位、年份划分、reward、安全约束均正确；
2. 运行 2K smoke，确认代码链路能跑通；
3. 若 smoke 通过，再运行默认 100K；
4. 后续复用 042_14 类似 checkpoint guardrail，不只按 endpoint 指标挑 checkpoint。

## 输出

- 记录文档：`docs/042_16_sya_lowIC_ternary_irrigation_binary_nitrogen_maskableppo_record.md`
- 结果目录：`benchmark_results/042_16_sya_lowIC_ternary_irrigation_binary_nitrogen_maskableppo/`
- 训练库存、验证汇总、逐年 daily 输出由 042_10/032_22 框架自动生成。

