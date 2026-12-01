# 170 SYA weather augmentation PPO ent_coef=0.02 20K run

## Objective

在 169 的 2K smoke 通过后，将同一套六种 SYA 2005 年 RAIN-only 情景用于 20K PPO 训练，观察提高熵系数后策略探索、天气情景响应和管理行为是否随训练步数稳定形成。

## Only changed learning factor

- PPO `ent_coef`: `0.01` -> `0.02`。

## Frozen factors

- 站点：SYA；同一品种、土壤和作物输入。
- 情景：`original`、`early_dry`、`mid_dry`、`late_dry`、`early_wet`、`mid_wet`。
- 所有情景的 DSSAT 模拟年份：2005；内部情景键不是 DSSAT 年份。
- 仅扰动逐日 RAIN；温度、辐射、品种参数、播期、密度和管理参数不扰动。
- reward、观测变量、动作空间、动作掩码、安全约束保持不变。
- seed：0；总训练步数：20000。
- checkpoint：2000、5000、10000、15000、20000。
- 不执行 2014 年验证；本任务是天气增强训练行为审计，不是原始年份泛化验证。

## Required audit

1. 实际 MaskablePPO 配置记录 `ent_coef=0.02`。
2. 五个 checkpoint 均成功生成并完成六情景评估。
3. 报告每个 checkpoint、每个天气情景的 action change rate、最终产量、总灌溉量和总施氮量。
4. 检查动作是否始终落在合法网格内，是否出现低产量/模拟失败崩溃。
5. 检查动作响应随训练步数的变化，不根据单个 checkpoint 的最高产量挑选结论。

## Interpretation boundary

本任务只判断 PPO 是否在扩增天气情景上形成稳定且多样的管理响应，不宣称 PPO 已经优于农户基线或找到全局最优策略。若 20K 后仍只有少数情景响应，应检查观测变量和动作掩码，而不是仅继续增大 `ent_coef`。
