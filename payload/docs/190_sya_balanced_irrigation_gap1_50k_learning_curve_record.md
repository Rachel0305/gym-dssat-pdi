# Task 190：SYA 平衡六天气情景 gap=1 PPO 50K 学习曲线记录

## 1. 实验目的

判断 Task188 的 2K PPO 是否仅仅因为训练不足，还是在更长训练中保持低质量固定策略或发生后期坍缩。

## 2. 与 Task188 的唯一变化

仅将训练步数从 2,000 增至 50,000，并把 checkpoint 扩展为 1K/2K/5K/10K/20K/30K/40K/50K。训练从零开始，不加载或续训 Task188 模型；天气、reward、observation、动作网格、gap=1、240 mm 上限、seed 和 PPO 参数保持不变。

## 3. 代码、输入和命令

- prompt：`prompts/2026-08-20_sya_balanced_irrigation_gap1_50k_learning_curve.md`
- config：`configs/190_sya_balanced_irrigation_gap1_50k_learning_curve.json`
- 主脚本：`src/run_190_sya_balanced_irrigation_gap1_50k_learning_curve.py`
- 复用运行链：`src/run_188_sya_balanced_irrigation_gap1_smoke2k.py`、`src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py`。
- Task188 对照结果：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/188_result.json`。
- 六天气情景 manifest：`benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv`。

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_190_sya_balanced_irrigation_gap1_50k_learning_curve.py --config configs/190_sya_balanced_irrigation_gap1_50k_learning_curve.json
```

## 4. Preflight

- 状态：`passed`；物理天气响应 gate：`True`。
- 已核对：50K、8 个 checkpoint、六情景固定顺序、seed=0、gap=1、N gap=7、季节灌溉上限240 mm，以及 Task188 PPO 参数一致。
- Docker 语法检查由启动前的外部命令执行；本脚本在创建结果目录前再次执行配置、manifest、gate 和输出目录检查。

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

字段说明：action diversity 是六个天气情景中不同完整管理序列的数目；weather response rate 是五个非 original 情景中 post-DAP1 action change rate 大于0.01的比例；late no-op rate 使用 action 后 mask 前移一日得到 pre-action mask，避免把下一状态误当决策状态。

## 6. 灌溉上限与后期 mask 明细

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

## 7. 运行状态、失败与修正

- 训练状态：`completed`；是否达到50K：`True`。
- 失败/修正：无；本任务只启动一次长训练，不进行自动重试。

## 8. 结论和证据边界

A. 支持 2K 训练不足，但训练步数不是唯一问题。

- 2K 到50K：六情景平均 `final_grnwt` 从 `9313.97` 增至 `9399.88 kg/ha`，平均 `profit_simple` 从 `8670.77` 增至 `8756.68`，非 original 情景的天气响应比例从 `0.0` 升至 `0.2`。
- 40K 的平均 profit 为 `8762.87`，只比50K高 `6.19`（约 `0.07%`）。这不是“明显优于”，不能称作后期坍缩。30K 一度下降到 `8451.29`，但40K和50K已恢复，说明训练轨迹有波动，而非已证实的单向后期坍缩。
- 但所有 checkpoint、所有六个情景仍在 DAP91–93 左右用完240 mm灌溉额度，DAP97/104仍是 no-op-only。因此，延长训练确实使策略较2K有所改善并出现有限天气响应，却没有解决早期耗水和后期动作被资源上限压缩的问题。

下一步应在固定50K checkpoint 的基础上进行 critic 校准/时间信用分配审计，并将其与早期灌溉导致的整季真实剩余 profit 对照；不应仅靠继续加训练步数来推断问题已经解决。
学习曲线只判断该固定站点、固定品种、2005 派生六天气情景下的训练动力学；它不证明跨站点、跨品种或真实未来气候的普适最优性。

## 9. 输出文件

- 结果摘要：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/190_result.json`
- checkpoint inventory：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/evaluation/190_training_checkpoint_inventory.csv`
- 学习曲线：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/evaluation/190_learning_curve_by_checkpoint.csv`
- 六情景指标：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/evaluation/190_scenario_episode_metrics.csv`
- 天气响应与动作差异：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/evaluation/190_action_change_summary.csv`
- 上限/mask 明细：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/evaluation/190_checkpoint_cap_mask_detail.csv`
- 逐日回放：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/daily_outputs/SYA`
