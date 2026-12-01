# 140_00 SY paired forecast/no-forecast response gate

本轮将同一 seed、动作空间、reward、安全层和年份下的 rolling-forecast PPO 与 raw-observation PPO 配对比较。未启用自动灌溉或 `dssat_auto_external_n`，未运行 25K/100K。

## 汇总

| phase   |   checkpoint_step |   mean_forecast_yield |   mean_no_forecast_yield |   mean_yield_delta |   mean_action_change_rate |   mean_forecast_signatures |   mean_no_forecast_signatures |
|:--------|------------------:|----------------------:|-------------------------:|-------------------:|--------------------------:|---------------------------:|------------------------------:|
| smoke2k |              1000 |               9453.51 |                  9963.41 |           -509.901 |                 0.12651   |                        5   |                           4.1 |
| smoke2k |              2000 |               9752.27 |                 10005    |           -252.686 |                 0.0987453 |                        5.3 |                           7   |
| train5k |              2000 |               9752.27 |                 10005    |           -252.686 |                 0.0987453 |                        5.3 |                           7   |
| train5k |              5000 |               8807.93 |                 10009.4  |          -1201.45  |                 0.101387  |                        3   |                           6   |

WP_ET 未从缺少有效 ETCP 的逐日 CSV 推断。只有 forecast 分支既产生天气响应又不牺牲产量/PFP_N，才允许继续独立 seed 验证。

## 关键结果

- 2K checkpoint：forecast 平均产量 9752.27 kg/ha，no-forecast 10004.95 kg/ha；forecast 少 252.69 kg/ha。两边总 N 都为 240 kg/ha，forecast PFP_N 为 40.63，低于 no-forecast 的 41.69；forecast 相对 no-forecast 的对齐动作变化率约 9.87%。
- 5K checkpoint：forecast 平均产量 8807.93 kg/ha，no-forecast 10009.38 kg/ha；forecast 少 1201.45 kg/ha。forecast 灌溉 45 mm、总 N 160 kg/ha，而 no-forecast 灌溉 240 mm、总 N 240 kg/ha；forecast PFP_N 虽为 55.05，但这是低 N 造成的效率表观上升，不能抵消明显的产量损失。
- forecast 5K 的平均跨年动作 signature 数降到 3，而 no-forecast 为 6；这更像训练后期收缩/塌缩，而不是成功的天气适应。
- 因此本轮结论是：加入 rolling forecast 确实改变了 PPO 行为（约 10% 对齐动作不同），但 5K 没有带来产量收益，反而出现更强的后期策略收缩；不批准继续直接增加训练步数，也不批准冻结 forecast 结果。

详细指标：`benchmark_results/140_00_sya_paired_forecast_noforecast_response_gate/140_00_paired_metric_detail.json`。
