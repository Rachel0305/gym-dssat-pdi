# Task 178：SYA 天气信号通路审计记录

> 只读 inference audit；没有训练 PPO，也没有修改 task 177 的模型或输出。

> 最终版本按逐步 `step_index` 对齐；同一 DAP 的重复行不会被覆盖。

- checkpoint：`[1000, 2000]`；情景数：`6`；物理 gate：`True`。
- diagnosis：`policy_checkpoint_is_insensitive_to_rain_channel_under_fixed_mask`。
- rain 通道实际差异行数：`102`。
- 与 original 相比的 mask 差异行数：`0`。
- 固定 mask 下 rain swap 引起的 action 改变次数：`0`。
- 实际情景 action 与 original 的改变次数：`0`。

## 输出

- `benchmark_results/178_sya_weather_signal_pathway_audit_corrected/178_result.json`
- `benchmark_results/178_sya_weather_signal_pathway_audit_corrected/evaluation/178_stepwise_weather_signal_audit.csv`
- `benchmark_results/178_sya_weather_signal_pathway_audit_corrected/evaluation/178_pathway_summary.csv`
