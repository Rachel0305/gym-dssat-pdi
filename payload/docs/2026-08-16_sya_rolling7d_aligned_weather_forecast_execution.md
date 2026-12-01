# 138_00 SY 滚动 7 天完美天气预报执行记录

本轮只读评估把 DSSAT rendered WTH 与 forecast observation 绑定到同一情景，并在每个 DSSAT 日步重新计算 date+1 到 date+7 的天气窗口。没有训练，没有 native automatic irrigation，也没有 `dssat_auto_external_n`。

## 对照结果

| scenario    |   model_year_pairs |   matched_steps |   forecast_d1_rain_mean_abs_delta_mm |   action_changed_rows |   action_change_rate |   action_change_rate_after_dap1 |   mean_abs_swfac_delta |   max_abs_grnwt_delta | all_perturbed_actions_legal   |   perturbed_request_safe_mismatch_count |
|:------------|-------------------:|----------------:|-------------------------------------:|----------------------:|---------------------:|--------------------------------:|-----------------------:|----------------------:|:------------------------------|----------------------------------------:|
| rain_half   |                  6 |             801 |                              1.598   |                     0 |           0          |                      0          |              0.0837529 |               4988.41 | True                          |                                       0 |
| rain_double |                  6 |             816 |                              3.27525 |                     1 |           0.00122549 |                      0.00128205 |              0.0252187 |               3883.71 | True                          |                                       0 |

## 输出

- 日轨迹：`benchmark_results/138_00_sya_rolling7d_aligned_weather_forecast_counterfactual_rerun2/138_00_daily_trajectories.csv`
- 终点指标：`benchmark_results/138_00_sya_rolling7d_aligned_weather_forecast_counterfactual_rerun2/138_00_endpoints.csv`
- 滚动窗口审计：`benchmark_results/138_00_sya_rolling7d_aligned_weather_forecast_counterfactual_rerun2/138_00_forecast_window_audit.csv`
- WTH provenance：`benchmark_results/138_00_sya_rolling7d_aligned_weather_forecast_counterfactual_rerun2/138_00_weather_provenance.json`
- 汇总：`benchmark_results/138_00_sya_rolling7d_aligned_weather_forecast_counterfactual_rerun2/138_00_summary.json`

WP_ET 只有在 Summary.OUT/ETCP 有效时才报告；缺失时保持 unavailable，不从不完整的逐日 CSV 推算。

## 闸门核验与解释

- 完整运行包含 18 条轨迹（2 个 checkpoint × 3 年 × 3 情景），2433 条日记录；所有动作在 16 格内，request→safe mismatch=0，Summary.OUT 均成功读出。
- forecast audit 的 18 条轨迹在去重后均为逐日滚动窗口，窗口从 date+1 开始、长度 7 天；同一轨迹的非重复 forecast 日期没有跳日。
- `rain_half` 使状态和产量明显下降，但相对 real 的动作变化率为 0%；`rain_double` 的动作变化率只有 1/816（0.12%）。
- 三种情景的平均产量分别为 real 9674.95、rain_half 5579.01、rain_double 10751.91 kg/ha；平均 WP_ET 分别为 2.10、1.40、2.23 kg/m³。也就是说天气确实改变了 DSSAT 状态和结果，但现有 PPO 几乎没有把这条信息转成不同管理动作。
- 因此本轮不支持“完美 7 天预报已经改善 PPO 决策”；它支持的是更具体的结论：在严格滚动、天气与 DSSAT 完全同步的实现下，天气增量对当前策略的可利用性仍接近于零。后续若要继续，应先做滚动 oracle 或重新训练天气感知模型，而不是直接冻结为天气预报收益。
