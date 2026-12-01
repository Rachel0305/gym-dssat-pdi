# Task 179：SYA rain 观测尺度与 PPO 策略敏感性审计记录

> 只读 inference audit；没有训练 PPO，也没有修改任务 177 模型或环境。

- checkpoint：`[1000, 2000]`；情景数：`6`；物理 gate：`True`。
- diagnosis：`policy_is_sensitive_within_actual_rain_range`。
- 实际 rain 范围内 action 改变次数：`21`。
- 全部 `0–500` rain sweep 的 action 改变次数：`215`。

## 输出

- `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit/179_result.json`
- `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit/evaluation/179_rain_scale_sensitivity_summary.csv`
- `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit/evaluation/179_observation_feature_stats.csv`
