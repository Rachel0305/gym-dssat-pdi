# 162_sya_weather_aug_response_audit

- 只读加载 161 的 2K checkpoint；不训练、不修改 160 天气库。
- 在 SYA 2005 的六个天气情景上分别运行 DSSAT episode。
- 动作变化率是按 DAP 对齐的 paired-episode replay，不是同状态天气反事实。
- 只有在非 original 情景的 DAP>1 动作变化率最高超过 1%，且动作均在合法网格内时，才通过本轮响应门槛。

## 情景汇总

|   checkpoint_step | weather_variant   |   source_year |   pseudo_year |   matched_decision_states |   action_changed_rows |   action_change_rate |   action_changed_rows_after_dap1 |   action_change_rate_after_dap1 | all_actions_on_grid   |   unique_nonzero_action_pairs | action_sequence                                                                                                                                                                                                               |
|------------------:|:------------------|--------------:|--------------:|--------------------------:|----------------------:|---------------------:|---------------------------------:|--------------------------------:|:----------------------|------------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|              2000 | original          |          2005 |          2005 |                       150 |                     2 |            0.0133333 |                                0 |                               0 | True                  |                             3 | DAP1 I45/N80; DAP8 I15/N0; DAP9 I0/N80; DAP15 I15/N0; DAP16 I0/N80; DAP31 I15/N0; DAP38 I15/N0; DAP45 I15/N0; DAP52 I15/N0; DAP59 I15/N0; DAP66 I15/N0; DAP73 I15/N0; DAP80 I15/N0; DAP91 I15/N0; DAP98 I15/N0; DAP105 I15/N0 |
|              2000 | early_dry         |          2005 |          2030 |                       150 |                     2 |            0.0133333 |                                0 |                               0 | True                  |                             3 | DAP1 I45/N80; DAP8 I15/N0; DAP9 I0/N80; DAP15 I15/N0; DAP16 I0/N80; DAP31 I15/N0; DAP38 I15/N0; DAP45 I15/N0; DAP52 I15/N0; DAP59 I15/N0; DAP66 I15/N0; DAP73 I15/N0; DAP80 I15/N0; DAP91 I15/N0; DAP98 I15/N0; DAP105 I15/N0 |
|              2000 | mid_dry           |          2005 |          2042 |                       150 |                     2 |            0.0133333 |                                0 |                               0 | True                  |                             3 | DAP1 I45/N80; DAP8 I15/N0; DAP9 I0/N80; DAP15 I15/N0; DAP16 I0/N80; DAP31 I15/N0; DAP38 I15/N0; DAP45 I15/N0; DAP52 I15/N0; DAP59 I15/N0; DAP66 I15/N0; DAP73 I15/N0; DAP80 I15/N0; DAP91 I15/N0; DAP98 I15/N0; DAP105 I15/N0 |
|              2000 | late_dry          |          2005 |          2054 |                       150 |                     2 |            0.0133333 |                                0 |                               0 | True                  |                             3 | DAP1 I45/N80; DAP8 I15/N0; DAP9 I0/N80; DAP15 I15/N0; DAP16 I0/N80; DAP31 I15/N0; DAP38 I15/N0; DAP45 I15/N0; DAP52 I15/N0; DAP59 I15/N0; DAP66 I15/N0; DAP73 I15/N0; DAP80 I15/N0; DAP91 I15/N0; DAP98 I15/N0; DAP105 I15/N0 |
|              2000 | early_wet         |          2005 |          2066 |                       150 |                     2 |            0.0133333 |                                0 |                               0 | True                  |                             3 | DAP1 I45/N80; DAP8 I15/N0; DAP9 I0/N80; DAP15 I15/N0; DAP16 I0/N80; DAP31 I15/N0; DAP38 I15/N0; DAP45 I15/N0; DAP52 I15/N0; DAP59 I15/N0; DAP66 I15/N0; DAP73 I15/N0; DAP80 I15/N0; DAP91 I15/N0; DAP98 I15/N0; DAP105 I15/N0 |
|              2000 | mid_wet           |          2005 |          2078 |                       150 |                     2 |            0.0133333 |                                0 |                               0 | True                  |                             3 | DAP1 I45/N80; DAP8 I15/N0; DAP9 I0/N80; DAP15 I15/N0; DAP16 I0/N80; DAP31 I15/N0; DAP38 I15/N0; DAP45 I15/N0; DAP52 I15/N0; DAP59 I15/N0; DAP66 I15/N0; DAP73 I15/N0; DAP80 I15/N0; DAP91 I15/N0; DAP98 I15/N0; DAP105 I15/N0 |

## 结果边界

- 本审计判断天气情景是否伴随管理行为变化，不判断 PPO 是否优于任何基线。
- 由于不同天气会改变 DSSAT 状态，这里的动作差异不能单独解释为纯粹的同状态因果效应。
- response_passed: `False`
