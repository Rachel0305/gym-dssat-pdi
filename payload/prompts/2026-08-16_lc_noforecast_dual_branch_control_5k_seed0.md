# LC 无预报 matched-architecture control（2K smoke → 5K seed0）

## 目的

在 LC 上构造与 E2 完全相同的 dual-branch policy architecture，但把 12 个天气输入固定为 0，用于和 LC-E2 5K 做同 checkpoint 的 forecast/no-forecast 对照。

## 唯一变化

- 保留 LC-E2 的 26 维基础观测分支 + 12 维天气分支、96 维 latent 和 downstream `[64, 64]`。
- 天气分支每个决策日固定为 12 个 0；不读取天气、不生成 forecast signal。
- reward、动作 mask、安全约束、动作网格、lowIC 输入、训练/验证年份、seed0 和 PPO 其他设置保持不变。

## 固定设置

- 站点：LCA / LC；输入：lowIC。
- 动作：灌溉 `[0, 15, 30, 45]` mm × 施氮 `[0, 40, 80, 120]` kg/ha。
- 训练年份：2005–2013；验证年份：2014–2023。
- 2K smoke 保存 1K/2K；通过后执行 5K，保存 2K/5K。
- 不运行 10K、25K、50K、75K 或 100K。

## 2K smoke gate

1. observation 为 38 维（26 基础 + 12 零天气），latent 为 96 维；
2. 10 个验证年份 daily 输出都存在并完成；
3. 动作全部在声明网格内，且存在 DAP1 之后的非零动作；
4. 12 个天气 raw/normalized 列存在且全为 0；
5. reward、mask 和安全逻辑没有改变。

只有 smoke gate 通过，才允许执行 5K。

