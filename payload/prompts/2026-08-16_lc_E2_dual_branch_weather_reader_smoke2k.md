# LC E2 天气预报迁移：2K smoke

## 目的

把已经在 SY 站点冻结的 E2 天气输入表达方式迁移到 LCA/LC，先做一个低成本 2K smoke，判断 LC 是否能正确读取并响应同一套天气特征。这里的天气是用历史 WTH 做的 perfect hindcast，用于验证框架和可行动性，不等同于真实预报精度评估。

## 唯一实验改动

- 站点/输入：LCA/LC、`lowIC`。
- 在 LC 原有 26 维 `046_02_raw_observation` 后追加 12 维 E2 actionable prefix weather encoding。LC 的 base 状态比 SY 多 1 维，这是站点输入契约差异，不改其含义。
- 策略网络使用 LC 的 26 维 base branch + 12 维 weather branch，分别 LayerNorm/Tanh 后拼接成 96 维，再接 `[64, 64]`；天气分支和 SY E2 完全一致。

## 明确保持不变

- 奖励函数、终止条件、安全约束和动作评价机制。
- 16 个动作：灌溉 `[0, 15, 30, 45]` mm × 氮 `[0, 40, 80, 120]` kg/ha。
- 训练年份 2005–2013、验证年份 2014–2023、seed 0。
- base observation 不归一化；未来窗口严格使用 date+1 到 date+7，不包含当天。
- 不启用 external N 或 DSSAT native automatic irrigation。

## 2K 门槛

先完成配置/输入/观测维度审计，再运行 2K（checkpoint 1K、2K）。检查：

1. LCA/LC 的 `CNLC0801.MZX` 和 `lowIC` 输入可复现读取；
2. 观测维度为 38（LC 的 26+12），数值有限；
3. action mask、动作序列和天气列审计通过，天气列不是常数；
4. 训练完成且不覆盖任何已有结果。

只有 smoke 门槛通过后，才单独讨论是否授权 LC 的 5K 延长；本 prompt 不授权 5K、10K 或更长训练。
