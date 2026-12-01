# 105_00 FQ checkpoint selection

- 只读复用 098 五情景 replay 表；未训练、未重新运行 DSSAT。
- 按预注册规则选择的最早 checkpoint：`10000`。
- seed=1 稳定性 gate 未通过，因此该 checkpoint 只能作为探索性结果，不能替换正式论文结果。

## Checkpoint decisions

|   checkpoint_step |   ppo_mean_yield |   official_mean_yield |   ppo_mean_wp_et |   official_mean_wp_et |   ppo_mean_pfp_n |   official_mean_pfp_n | yield_guardrail_pass   | wp_et_guardrail_pass   |
|------------------:|-----------------:|----------------------:|-----------------:|----------------------:|-----------------:|----------------------:|:-----------------------|:-----------------------|
|              2000 |           8043.1 |                8140.1 |            2.241 |                 2.312 |            33.52 |                 33.22 | False                  | False                  |
|              5000 |           8106.3 |                8140.1 |            2.287 |                 2.312 |            33.77 |                 33.22 | False                  | False                  |
|             10000 |           8162.7 |                8140.1 |            2.389 |                 2.312 |            34.03 |                 33.22 | True                   | True                   |

## Boundary

- PFP_N 单独报告，不用单一指标选择 checkpoint。
- 不将 checkpoint 选择解释为跨 seed 稳定性证明。
