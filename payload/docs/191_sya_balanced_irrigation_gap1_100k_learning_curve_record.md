# Task 191：SYA 平衡六天气情景 gap=1 PPO 100K 学习曲线记录

## 1. 实验目的

判断在已完成Task190 50K训练后，继续从零训练到100K是否仍带来稳定改善，或策略是否平台化/坍缩。

## 2. 与 Task190 的唯一变化

相对Task190，唯一改变是从零训练总步数由50,000增至100,000，并在既有1K/2K/5K/10K/20K/30K/40K/50K检查点外增加75K和100K。天气、reward、observation、动作网格、gap=1、240 mm上限、seed和PPO参数保持完全一致。

## 3. 代码、输入和命令

- prompt：`prompts/2026-08-20_sya_balanced_irrigation_gap1_100k_learning_curve.md`
- config：`configs/191_sya_balanced_irrigation_gap1_100k_learning_curve.json`
- 主脚本：`src/run_191_sya_balanced_irrigation_gap1_100k_learning_curve.py`
- 复用运行链：`src/run_188_sya_balanced_irrigation_gap1_smoke2k.py`、`src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py`。
- 已核对Task190 config：`configs/190_sya_balanced_irrigation_gap1_50k_learning_curve.json`；对照结果：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/190_result.json`。
- 六天气情景 manifest：`benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv`。

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_191_sya_balanced_irrigation_gap1_100k_learning_curve.py --config configs/191_sya_balanced_irrigation_gap1_100k_learning_curve.json
```

## 4. Preflight

- 状态：`passed`；物理天气响应 gate：`True`。
- 已核对：100K、10个 checkpoint、六情景固定顺序、seed=0、gap=1、N gap=7、季节灌溉上限240 mm，以及 Task190 reward、observation、action grid和PPO参数一致。
- Docker 语法检查由启动前的外部命令执行；本脚本在创建结果目录前再次执行配置、manifest、gate 和输出目录检查。
- 修正记录：首次只读preflight的临时`python -c`命令未将`/workspace/src`加入模块路径，报`ModuleNotFoundError`后已修正；当时未启动训练、未创建输出目录。修正后的preflight已通过。

## 5. 每 checkpoint 学习曲线

|   checkpoint_step |   scenario_rows |   mean_final_grnwt |   min_final_grnwt |   max_final_grnwt |   mean_profit_simple |   min_profit_simple |   max_profit_simple |   mean_total_irrigation |   mean_total_n |   mean_PFP_N |   action_diversity_unique_full_season_sequences |   action_diversity_fraction |   mean_action_change_rate_after_dap1 |   max_action_change_rate_after_dap1 |   weather_response_rate_nonoriginal_fraction_gt_0p01 | all_scenarios_reached_i240   |   mean_first_i240_dap |   late_pre_action_noop_only_rate | all_target_dap97_104_noop_only   |
|------------------:|----------------:|-------------------:|------------------:|------------------:|---------------------:|--------------------:|--------------------:|------------------------:|---------------:|-------------:|------------------------------------------------:|----------------------------:|-------------------------------------:|------------------------------------:|-----------------------------------------------------:|:-----------------------------|----------------------:|---------------------------------:|:---------------------------------|
|              1000 |               6 |            9315.48 |           9183.16 |           9518.48 |              8672.28 |             8539.96 |             8875.28 |                     240 |            240 |      38.8145 |                                               1 |                      0.1667 |                               0      |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |
|              2000 |               6 |            9313.97 |           9181.3  |           9516.65 |              8670.77 |             8538.1  |             8873.45 |                     240 |            240 |      38.8082 |                                               1 |                      0.1667 |                               0      |                              0      |                                                  0   | True                         |                    91 |                           0.9783 | True                             |
|              5000 |               6 |            9321.1  |           9194.01 |           9520.05 |              8677.9  |             8550.81 |             8876.85 |                     240 |            240 |      38.8379 |                                               1 |                      0.1667 |                               0      |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |
|             10000 |               6 |            9326.04 |           9210.43 |           9563.25 |              8682.84 |             8567.23 |             8920.05 |                     240 |            240 |      38.8585 |                                               2 |                      0.3333 |                               0.003  |                              0.0149 |                                                  0.2 | True                         |                    91 |                           0.9783 | True                             |
|             20000 |               6 |            9325.51 |           9201.96 |           9524.9  |              8682.31 |             8558.76 |             8881.7  |                     240 |            240 |      38.8563 |                                               1 |                      0.1667 |                               0      |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |
|             30000 |               6 |            9094.49 |           8832.7  |           9352.73 |              8451.29 |             8189.5  |             8709.53 |                     240 |            240 |      37.8937 |                                               4 |                      0.6667 |                               0.0149 |                              0.0299 |                                                  0.8 | True                         |                    91 |                           0.9783 | True                             |
|             40000 |               6 |            9406.07 |           9312.2  |           9601.42 |              8762.87 |             8669    |             8958.22 |                     240 |            240 |      39.1919 |                                               2 |                      0.3333 |                               0.003  |                              0.0149 |                                                  0.2 | True                         |                    91 |                           0.9783 | True                             |
|             50000 |               6 |            9399.88 |           9305.02 |           9577.56 |              8756.68 |             8661.82 |             8934.36 |                     240 |            240 |      39.1662 |                                               2 |                      0.3333 |                               0.009  |                              0.0448 |                                                  0.2 | True                         |                    93 |                           0.9348 | True                             |
|             75000 |               6 |            9395.1  |           9276.66 |           9587.86 |              8751.9  |             8633.46 |             8944.66 |                     240 |            240 |      39.1463 |                                               1 |                      0.1667 |                               0      |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |
|            100000 |               6 |            9401.75 |           9295.87 |           9591.92 |              8758.55 |             8652.67 |             8948.72 |                     240 |            240 |      39.174  |                                               1 |                      0.1667 |                               0      |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |

字段说明：action diversity 是六个天气情景中不同完整管理序列的数目；weather response rate 是五个非 original 情景中 post-DAP1 action change rate 大于0.01的比例；late no-op rate 使用 action 后 mask 前移一日得到 pre-action mask，避免把下一状态误当决策状态。

## 6. 50K、75K、100K直接比较

|   checkpoint_step |   scenario_rows |   mean_final_grnwt |   min_final_grnwt |   max_final_grnwt |   mean_profit_simple |   min_profit_simple |   max_profit_simple |   mean_total_irrigation |   mean_total_n |   mean_PFP_N |   action_diversity_unique_full_season_sequences |   action_diversity_fraction |   mean_action_change_rate_after_dap1 |   max_action_change_rate_after_dap1 |   weather_response_rate_nonoriginal_fraction_gt_0p01 | all_scenarios_reached_i240   |   mean_first_i240_dap |   late_pre_action_noop_only_rate | all_target_dap97_104_noop_only   |
|------------------:|----------------:|-------------------:|------------------:|------------------:|---------------------:|--------------------:|--------------------:|------------------------:|---------------:|-------------:|------------------------------------------------:|----------------------------:|-------------------------------------:|------------------------------------:|-----------------------------------------------------:|:-----------------------------|----------------------:|---------------------------------:|:---------------------------------|
|             50000 |               6 |            9399.88 |           9305.02 |           9577.56 |              8756.68 |             8661.82 |             8934.36 |                     240 |            240 |      39.1662 |                                               2 |                      0.3333 |                                0.009 |                              0.0448 |                                                  0.2 | True                         |                    93 |                           0.9348 | True                             |
|             75000 |               6 |            9395.1  |           9276.66 |           9587.86 |              8751.9  |             8633.46 |             8944.66 |                     240 |            240 |      39.1463 |                                               1 |                      0.1667 |                                0     |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |
|            100000 |               6 |            9401.75 |           9295.87 |           9591.92 |              8758.55 |             8652.67 |             8948.72 |                     240 |            240 |      39.174  |                                               1 |                      0.1667 |                                0     |                              0      |                                                  0   | True                         |                    93 |                           0.9348 | True                             |

可复现性核对：Task191 的 50K 平均 `final_grnwt=9399.8795 kg/ha`、`profit_simple=8756.6795`，与 Task190 的 50K 值完全一致（两项差值均为0）。因此，50K前的训练轨迹确实复现；Task191 相对Task190只有训练长度与检查点安排变化。

## 7. 灌溉上限与后期 mask 明细

|   checkpoint_step | weather_variant   | reached_i240   |   first_i240_dap |   late_pre_action_noop_only_rate | target_dap97_104_noop_only   |
|------------------:|:------------------|:---------------|-----------------:|---------------------------------:|:-----------------------------|
|              1000 | original          | True           |               93 |                           0.9348 | True                         |
|              1000 | early_dry         | True           |               93 |                           0.9348 | True                         |
|              1000 | mid_dry           | True           |               93 |                           0.9348 | True                         |
|              1000 | late_dry          | True           |               93 |                           0.9348 | True                         |
|              1000 | early_wet         | True           |               93 |                           0.9348 | True                         |
|              1000 | mid_wet           | True           |               93 |                           0.9348 | True                         |
|              2000 | original          | True           |               91 |                           0.9783 | True                         |
|              2000 | early_dry         | True           |               91 |                           0.9783 | True                         |
|              2000 | mid_dry           | True           |               91 |                           0.9783 | True                         |
|              2000 | late_dry          | True           |               91 |                           0.9783 | True                         |
|              2000 | early_wet         | True           |               91 |                           0.9783 | True                         |
|              2000 | mid_wet           | True           |               91 |                           0.9783 | True                         |
|              5000 | original          | True           |               93 |                           0.9348 | True                         |
|              5000 | early_dry         | True           |               93 |                           0.9348 | True                         |
|              5000 | mid_dry           | True           |               93 |                           0.9348 | True                         |
|              5000 | late_dry          | True           |               93 |                           0.9348 | True                         |
|              5000 | early_wet         | True           |               93 |                           0.9348 | True                         |
|              5000 | mid_wet           | True           |               93 |                           0.9348 | True                         |
|             10000 | original          | True           |               91 |                           0.9783 | True                         |
|             10000 | early_dry         | True           |               91 |                           0.9783 | True                         |
|             10000 | mid_dry           | True           |               91 |                           0.9783 | True                         |
|             10000 | late_dry          | True           |               91 |                           0.9783 | True                         |
|             10000 | early_wet         | True           |               91 |                           0.9783 | True                         |
|             10000 | mid_wet           | True           |               91 |                           0.9783 | True                         |
|             20000 | original          | True           |               93 |                           0.9348 | True                         |
|             20000 | early_dry         | True           |               93 |                           0.9348 | True                         |
|             20000 | mid_dry           | True           |               93 |                           0.9348 | True                         |
|             20000 | late_dry          | True           |               93 |                           0.9348 | True                         |
|             20000 | early_wet         | True           |               93 |                           0.9348 | True                         |
|             20000 | mid_wet           | True           |               93 |                           0.9348 | True                         |
|             30000 | original          | True           |               91 |                           0.9783 | True                         |
|             30000 | early_dry         | True           |               91 |                           0.9783 | True                         |
|             30000 | mid_dry           | True           |               91 |                           0.9783 | True                         |
|             30000 | late_dry          | True           |               91 |                           0.9783 | True                         |
|             30000 | early_wet         | True           |               91 |                           0.9783 | True                         |
|             30000 | mid_wet           | True           |               91 |                           0.9783 | True                         |
|             40000 | original          | True           |               91 |                           0.9783 | True                         |
|             40000 | early_dry         | True           |               91 |                           0.9783 | True                         |
|             40000 | mid_dry           | True           |               91 |                           0.9783 | True                         |
|             40000 | late_dry          | True           |               91 |                           0.9783 | True                         |
|             40000 | early_wet         | True           |               91 |                           0.9783 | True                         |
|             40000 | mid_wet           | True           |               91 |                           0.9783 | True                         |
|             50000 | original          | True           |               93 |                           0.9348 | True                         |
|             50000 | early_dry         | True           |               93 |                           0.9348 | True                         |
|             50000 | mid_dry           | True           |               93 |                           0.9348 | True                         |
|             50000 | late_dry          | True           |               93 |                           0.9348 | True                         |
|             50000 | early_wet         | True           |               93 |                           0.9348 | True                         |
|             50000 | mid_wet           | True           |               93 |                           0.9348 | True                         |
|             75000 | original          | True           |               93 |                           0.9348 | True                         |
|             75000 | early_dry         | True           |               93 |                           0.9348 | True                         |
|             75000 | mid_dry           | True           |               93 |                           0.9348 | True                         |
|             75000 | late_dry          | True           |               93 |                           0.9348 | True                         |
|             75000 | early_wet         | True           |               93 |                           0.9348 | True                         |
|             75000 | mid_wet           | True           |               93 |                           0.9348 | True                         |
|            100000 | original          | True           |               93 |                           0.9348 | True                         |
|            100000 | early_dry         | True           |               93 |                           0.9348 | True                         |
|            100000 | mid_dry           | True           |               93 |                           0.9348 | True                         |
|            100000 | late_dry          | True           |               93 |                           0.9348 | True                         |
|            100000 | early_wet         | True           |               93 |                           0.9348 | True                         |
|            100000 | mid_wet           | True           |               93 |                           0.9348 | True                         |

## 8. 运行状态、失败与修正

- 训练状态：`completed`；是否达到100K：`True`。
- 训练运行失败/重跑：无；本任务只启动一次长训练，不进行自动重试。
- 运行前检查修正：首次只读preflight的临时导入命令缺少`/workspace/src`，已在未创建输出目录、未启动训练的前提下修正；不属于训练失败或重跑。

## 9. 结论和证据边界

C. 支持“问题不只是训练步数”：50K、75K、100K的收益在1%以内平台化，且仍提前耗尽240 mm、DAP97/104只剩no-op；应转向critic校准、时间信用、reward或action-mask审计。
学习曲线只判断该固定站点、固定品种、2005 派生六天气情景下的训练动力学；它不证明跨站点、跨品种或真实未来气候的普适最优性。

## 10. 输出文件

- 结果摘要：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/191_result.json`
- checkpoint inventory：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/evaluation/191_training_checkpoint_inventory.csv`
- 学习曲线：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/evaluation/191_learning_curve_by_checkpoint.csv`
- 六情景指标：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/evaluation/191_scenario_episode_metrics.csv`
- 天气响应与动作差异：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/evaluation/191_action_change_summary.csv`
- 上限/mask 明细：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/evaluation/191_checkpoint_cap_mask_detail.csv`
- 逐日回放：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/daily_outputs/SYA`
