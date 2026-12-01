# SY 2017 滚动天气决策 oracle（低成本验证）

## 目的

验证“每次决策时重新查看未来 7 天，天气情景是否会逐日改变灌溉动作”。本轮不是 PPO 训练，也不是声称 PPO 已经学会天气响应，而是用同一 DSSAT/PPO linked-management 环境建立一个可审计的滚动动作上限参照。

## 固定条件

- 只做 SYA/SY、originIC、seed=0、2017 年；只检查 DAP45 和 DAP60。
- 每个目标 DAP 构造 actual、wet（未来7天每天15 mm）和 dry（未来7天每天0 mm）三种 WTH；窗口按决策日之后的 7 天定义。
- PPO linked-management：`IRRIG=L, FERTI=L`；不启用 DSSAT native automatic irrigation，不使用 `dssat_auto_external_n`。
- N 固定为 0，只在 I=[0,15,30,45] mm 中选择。
- 先按参考轨迹走到目标 DAP；随后连续 7 个决策日逐日选择动作。每个候选动作均用独立环境重放“已选前缀 + 当前候选 + 参考后缀”到季末，以季末 `grnwt` 最大为主判据、同产量时选择较少灌溉。
- 记录候选动作、选中动作、合法性、mask 传输、候选产量范围、窗口内动作序列和最终产量。安全 mask 触发时必须记录 override，不能静默改动作。

## 闸门与停止规则

- `--dry-run` 必须通过：输入根、年份、动作网格、forecast=false、native automatic=false、输出目录均正确。
- `--smoke` 只运行 2017/DAP45/actual 的一个 7 日窗口；若有环境错误、动作越界、传输 mismatch 或输出覆盖风险，立即停止。
- 完整运行仅在 smoke 通过后进行；完整运行最多 2 个 DAP × 3 天气情景 × 7 日 × 4 个候选动作，禁止训练、25K/50K/75K/100K 和五情景 replay。
- 结论只能回答“滚动 oracle 是否对天气做出不同动作、以及动作是否带来产量变化”；不能把 oracle 结果写成 PPO 性能结果。
