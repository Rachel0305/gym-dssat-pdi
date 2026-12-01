# 040_36 SYA lowIC 自由时序 PPO：晚期灌溉保留 mask

## 背景

040_33 在 SYA lowIC 输入、I240、SWFAC guardrail、粗动作档位条件下，解决了频繁 15mm 小灌和 40kg/ha 小施氮的问题，但 25k checkpoint 仍把 240mm 灌溉预算在 DAP68 前全部用完。040_35 的固定反事实显示，将最后一次 DAP68 的 45mm 灌溉挪到 DAP96，可显著改善 2014/2017 的晚期水分胁迫和产量，尤其 2017 增产约 706.6 kg/ha。

本任务不把 DAP96 写死进策略，不做精确时点答案编码；只加入一个宽泛的晚期留水约束，用于检验“保留至少一次晚期灌溉机会”是否能改善 040_33 的早耗尽问题。

## 本次唯一改动

在 040_33 基础上增加 late irrigation reserve action mask：

```text
season_irrigation_soft_limit = 240 mm
if DAP <= 30: cumulative_irrigation_after_action <= 75 mm
if DAP <= 60: cumulative_irrigation_after_action <= 150 mm
if DAP <= 90: cumulative_irrigation_after_action <= 195 mm
```

也就是说，DAP90 之前最多只能用 195mm，至少保留 45mm 到 DAP91 以后。PPO 仍然每天观察、每天决策；是否在 DAP91+ 使用这 45mm、具体哪一天使用，由 PPO 自己决定。

## 固定不变项

- 输入数据：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 站点：SYA
- 年份划分：2005–2013 训练，2014–2023 验证
- 算法：MaskablePPO
- seed：0
- PPO 超参数沿用 040_33/040_28
- reward 沿用 040_28，不新增 reward 项
- 动作档位沿用 040_33：
  - 灌溉：`[0, 30, 45]` mm
  - 施氮：`[0, 80, 120]` kg/ha
- 总灌溉上限 240mm
- 总施氮上限 250kg/ha
- 灌溉/施氮最小间隔 7 天
- DAP90 后禁氮

## 执行顺序

1. 写脚本并 dry-run，确认输入路径、年份划分、动作档位、mask 参数正确。
2. 运行 DSSAT 输入 preflight，确认 SYA lowIC 源模板使用正确的 `CNSY1201.MZX` 且灌溉/施肥模式为 `R`。
3. 先跑 2k smoke：
   - checkpoint：1000、2000
   - 只检查动作 mask 是否可运行、无 forbidden action、无 DAP90 前超过 195mm。
4. 只有 smoke 通过后，才考虑 100k 正式训练。

## Smoke 通过标准

- 训练和验证流程能完整运行。
- 没有 15mm 灌溉或 40kg/ha 施氮。
- DAP≤90 累计灌溉不超过 195mm。
- daily CSV 中能够记录 DAP1–30、31–60、61–90、91+ 四段灌溉分布。

## 解释边界

- 040_36 不是调 reward，也不是把 DAP96 写成答案。
- 若 smoke 失败，只说明该 mask 与当前动作空间/训练流程不兼容，不进入 100k。
- 若 smoke 通过但 100k 表现仍不好，优先比较其灌溉分布与 040_33，而不是现场再加新约束。
