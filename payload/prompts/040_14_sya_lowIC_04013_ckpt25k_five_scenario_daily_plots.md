# 040_14 SYA lowIC 040_13 checkpoint25k five-scenario daily plots

## 目的

040_13 在 SYA lowIC seed0 中得到明显正向结果。数字表明 checkpoint 25000 相比 040_00 主线显著改善了 2014/2017 等失败年，但需要检查每年的实际水氮措施是否合理。

本任务生成 SYA 2014–2023 每年的五情景日过程对照图，样式沿用之前 advisor package：

- 天气：降雨、最高/最低温；
- 土壤水；
- 水分胁迫；
- 氮胁迫；
- 灌溉事件；
- 施氮事件；
- 籽粒产量和生物量；
- 统一累计奖励。

## 五情景

- `null`
- `recorded_farmer_template`
- `dssat_auto`
- `official_extension_expert`
- `rl_candidate`：040_13 MaskablePPO checkpoint 25000

注意：`recorded_farmer_template` 是项目中已有的 recorded farmer 模板复用基线，不冒充逐年真实农户记录。

## 输入

- 三条 lowIC 基线来自 039_02：
  - null
  - dssat_auto
  - official_extension_expert
- recorded farmer template 本任务补跑，只跑 DSSAT 前向，不训练。
- PPO 情景冻结重放 040_13 checkpoint 25000，只评估并保存 DSSAT snapshot，不训练、不更新模型。

## 输出

- 每年一张 PNG 和 SVG 五情景日过程图；
- 五情景逐日合并 CSV；
- 五情景终值汇总 CSV；
- 中文实验记录。

## 执行纪律

本任务不训练模型、不调参、不改 reward、不改 040_13 结果，只做冻结重放、基线补齐和绘图。

