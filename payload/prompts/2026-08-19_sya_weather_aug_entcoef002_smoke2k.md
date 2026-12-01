# 169 SYA weather augmentation PPO exploration smoke

## Objective

在 168 已通过物理天气响应门槛的六套 SYA 2005 年降雨扰动情景上，单独提高 PPO 熵系数，检查更强的策略探索是否能够增加不同天气情景下的管理行为响应，并确认没有造成训练或产量崩溃。

## Only changed factor

- PPO `ent_coef`: `0.01` -> `0.02`。

## Frozen factors

- 站点：SYA；同一品种、土壤和管理输入。
- 情景：`original`、`early_dry`、`mid_dry`、`late_dry`、`early_wet`、`mid_wet`。
- 所有情景的 DSSAT 模拟年份：2005；内部情景键不是 DSSAT 年份。
- 仅扰动逐日 RAIN；不扰动温度、辐射、品种参数、播期、密度、施肥或灌溉规则。
- reward、动作空间、动作掩码、安全约束、观测变量、随机种子保持不变。
- seed：0；训练步数：2000；checkpoint：1000、2000。
- 不执行 2014 年验证；本任务只检查训练期的情景响应和探索行为。

## Acceptance audit

1. `ent_coef=0.02` 必须在实际 MaskablePPO 构造配置中生效。
2. 所有动作必须落在合法灌溉/施氮网格内。
3. 非原始天气情景至少有一个情景在 DAP1 之后出现可观测 action change。
4. 不出现低产量或模拟失败崩溃。
5. 同时保留每个 checkpoint 的逐情景产量、灌溉量、施氮量和 action change rate。

## Interpretation boundary

本 smoke 只判断“提高熵系数是否增加探索和情景响应”，不判断 PPO 是否优于农户基线，也不证明已经找到最优策略。若 `ent_coef=0.02` 仍然没有响应，应优先检查观测读取和动作掩码，而不是继续盲目增大熵系数。
