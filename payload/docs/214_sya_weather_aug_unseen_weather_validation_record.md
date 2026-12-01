# 214 SYA weather-only unseen-weather validation

- 只读验证 task 168 的冻结 PPO checkpoint；本任务不训练、不修改 168 输出。
- 训练天气：task 168 的 2005 六情景在线训练；验证天气：原始 SYA 2014-2023，均未用于 task 168 训练。
- 主 checkpoint：2000；诊断 checkpoint：1000, 2000。
- 稳定性门：`True`。

## Checkpoint 汇总

|   checkpoint_step |   validation_years |   completed_episodes | all_actions_on_grid   |   all_zero_management_episodes |   mean_final_grnwt |   std_final_grnwt |   min_final_grnwt |   mean_PFP_N |   mean_total_irrigation |   mean_total_n |   unique_action_signatures |   mean_positive_action_rows |   max_swfac |   max_nstres |
|------------------:|-------------------:|---------------------:|:----------------------|-------------------------------:|-------------------:|------------------:|------------------:|-------------:|------------------------:|---------------:|---------------------------:|----------------------------:|------------:|-------------:|
|              1000 |                 10 |                   10 | True                  |                              0 |            9991.62 |           1021.93 |           7980.49 |      41.6318 |                     183 |            240 |                          5 |                         7.7 |     0.58124 |    0.0230935 |
|              2000 |                 10 |                   10 | True                  |                              0 |           10054    |           1137.22 |           7708.54 |      41.8918 |                     240 |            240 |                          9 |                        13.5 |     0       |    0.312627  |

## 结果边界

- 本审计判断未见天气上的运行稳定性、动作合法性和是否出现全零管理坍缩。
- 不把未见天气结果解释为天气因果或 PPO 普遍优越性。
- WP_ET 仍需 Summary.OUT/ETCP 精确回放后才能报告。

## Errors

```text
none
```
