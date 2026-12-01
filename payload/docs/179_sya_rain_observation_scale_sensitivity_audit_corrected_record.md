# Task 179：SYA rain 观测尺度与 PPO 策略敏感性审计记录

> 只读 inference audit；没有训练 PPO，也没有修改任务 177 模型或环境。

- checkpoint：`[1000, 2000]`；情景数：`6`；物理 gate：`True`。
- diagnosis：`policy_is_sensitive_within_actual_rain_range`。
- 实际 rain 范围内 action 改变次数：`21`。
- 全部 `0–500` rain sweep 的 action 改变次数：`215`。

## 解释补充

- 真实六情景的 rain 观测范围约为 `0–63`，跨所有审计状态的均值约为 `4.14`，标准差约为 `9.57`。
- 26 维 observation 中最后一维确实是 rain；当前实现未启用 observation normalization，其他维度同时存在约 `0.15–0.46`、`100–200`、甚至数千到上万的原始量级，因此尺度仍值得后续单独验证。
- 但把 rain 从 `0` 扫到 `500` 时，checkpoint 1000/2000 均出现动作变化；在 `0–63` 的全局实际范围内也有少量变化。因此不能说 PPO 完全没有读取 rain。
- 结合任务 178 的结果，当前更准确的解释是：PPO 对 rain 的策略映射是分段/阈值式的，真实六情景在相同基础状态下没有让动作跨过这些阈值，所以真实情景 action 仍固定。
- `0–63` 的“实际范围内变化”是 counterfactual sweep 结果，并不等于真实六情景已经产生了不同动作；正式情景 action response 仍为 0。

## 输出

- `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit_corrected/179_result.json`
- `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit_corrected/evaluation/179_rain_scale_sensitivity_summary.csv`
- `benchmark_results/179_sya_rain_observation_scale_sensitivity_audit_corrected/evaluation/179_observation_feature_stats.csv`
