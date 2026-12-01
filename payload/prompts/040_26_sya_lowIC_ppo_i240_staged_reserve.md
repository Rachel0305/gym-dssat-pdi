# 040_26 SYA lowIC PPO：I240 分阶段储备约束训练

## 背景

040_24 在 SYA lowIC 输入下使用自由时序 MaskablePPO，并通过分阶段灌溉储备 mask 限制早期过度用水：

- DAP ≤ 30：累计灌溉不超过 60 mm
- DAP ≤ 60：累计灌溉不超过 105 mm
- 单季灌溉上限仍为 160 mm

040_25 随后做了不训练的反事实审计：在 040_24 checkpoint100000 的确定性动作基础上，只在中后期补灌，使总灌溉约为 240 mm。结果显示 `plus90_to_240` 分支平均产量几乎追平 official expert，同时仍比 expert 少灌约 26 mm、少施氮约 57 kg/ha，并提高 WP_ET 和 PFP_N。

因此，040_26 的改动依据不是调参猜测，而是 040_25 反事实结果：当前 PPO 的主要瓶颈不是 reward 形式，而是 I160 水分预算过低，导致后期水分胁迫无法压住。

## 本次只改什么

只改变灌溉预算和对应分阶段储备阈值：

```text
season_irrigation_soft_limit: 160 -> 240 mm
DAP <= 30 cumulative irrigation after action <= 75 mm
DAP <= 60 cumulative irrigation after action <= 150 mm
```

## 本次不改什么

- 不改 lowIC 输入路径
- 不改训练/验证年份划分：SYA 2005–2013 训练，2014–2023 验证
- 不改算法：MaskablePPO
- 不改 reward
- 不改施氮上限：250 kg/ha
- 不改最小操作间隔：灌溉 7 天，施肥 7 天
- 不改单次动作档位：I ∈ {0,15,30,45}，N ∈ {0,40,80,120}
- 不做 checkpoint 事后挑选；保留 25k/50k/75k/100k 检查点供诊断

## 执行顺序

1. dry-run：检查 lowIC 路径、年份划分、约束参数。
2. 2k smoke：确认新 action mask 可运行，输出路径和记录正常。
3. 100k 正式训练：只有 smoke 通过后才运行。

## 主要判读

验证年 2014–2023 按 checkpoint 汇总：

- 产量是否较 040_24 明显恢复；
- 总灌溉是否接近 240 mm 而不是继续卡在 150–160 mm；
- 是否仍能比 official expert 少水或少氮；
- WP_ET、PFP_N 是否相对 040_24 改善；
- DAP1–30、DAP31–60、DAP61–90、DAP91+ 的灌溉分布是否更合理。

## 停止线

如果 I240 后产量仍明显低于 expert，且后期水分胁迫没有改善，则不继续在同一 reward 下微调储备阈值；应转向 reward/checkpoint guardrail 或重新检查水分胁迫信号。

