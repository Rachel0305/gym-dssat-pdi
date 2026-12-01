# LC E2 天气预报迁移：5K seed0

## 目的

在已经通过的 `155LC` 2K smoke 基础上，把同一套 SY-E2 天气输入表达和双分支策略阅读器延长到 5K，观察 LC 的学习曲线是否继续形成有效、可复现的天气响应。天气仍是历史 WTH 的 perfect hindcast，用于框架验证，不代表真实预报误差评估。

## 本次唯一变化

- 相对 `155LC` 2K smoke，仅将训练步数从 2K 延长到 5K。
- checkpoint：2K、5K。

## 全部冻结项

- 站点/输入：LCA/LC、`lowIC`；LC 的 base observation 为 26 维。
- 天气编码：SY-E2 的 12 个 actionable prefix features，窗口为 date+1 到 date+7，不含当天。
- 策略结构：26 维 base branch + 12 维 weather branch，LayerNorm/Tanh，拼接为 96 维，下游 `[64, 64]`。
- 奖励函数、终止条件、安全约束、动作评价机制。
- 动作：灌溉 `[0, 15, 30, 45]` mm × 氮 `[0, 40, 80, 120]` kg/ha。
- seed 0、训练年份 2005–2013、验证年份 2014–2023。
- 不启用 external N 或 DSSAT native automatic irrigation。

## 执行门槛

runner 必须先验证 `155LC` 2K smoke 的 manifest、gate、观测维度和隔离审计全部通过；若 gate 不通过则拒绝训练。不得延长到 10K、25K、50K、75K 或 100K。

## 5K 输出检查

记录 2K/5K checkpoint 的逐年产量、WP_ET、PFP-N、灌溉/施氮总量、动作序列和天气列变化；与 LC no-forecast 基线做同 seed、同年份的比较。5K 结果只用于判断是否值得做独立 seed 验证，不直接宣称 LC 普遍优于 no-forecast。
