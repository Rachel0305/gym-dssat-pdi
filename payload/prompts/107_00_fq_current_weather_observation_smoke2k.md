# 107_00 FQ current-weather observation append, seed=1, 2K smoke

这是 106_00 只读审计后的单因素验证：审计确认 FQ 当前天气在同一 DAP 跨年有变化，但 seed=1 的非强制动作仍保持不变。因此仅在原 FQ `seed=1`、`nitrogen_cost=2.5`、`ent_coef=0.02`、16 格动作和 2K smoke 框架上，追加四个当日天气字段：rain、srad、tmax、tmin。

严格约束：

- 只追加当前天气，不使用 future forecast，不使用天气预报、不使用 `dssat_auto_external_n`，保留 DSSAT 自动灌溉和原安全 mask。
- 不改 reward、动作格、训练/验证年份、PPO 超参数、随机种子；不修改旧 runner，结果写入新的 107 输出根。
- 仅运行 1K/2K checkpoint；不运行 25K、50K、75K、100K，不做五情景 replay。

2K 通过门槛：10/10 daily 字段完整；observation 维度比基线增加 4；动作格、raw→safe、safe→DSSAT 传递无错；DAP1 后存在动作；跨年份 action signature 至少 2 个且至少 3 个非零动作对。未通过即停止，不进入长训练；即使通过也只能另行申请 25K/五情景验证，不能直接冻结。
