# 172 直接降雨观测 2K smoke 解释

## 实验有效性

正式重跑已确认：

- 训练完成，SYA，六个 RAIN-only 情景，物理年份均为 2005；
- 保存模型观测维度为 26，即原 25 维观测加 1 维当前 DSSAT `rain`；
- 保存模型实际 `ent_coef=0.02`，与 task 170 一致；
- reward、action grid、action mask 和 PPO 其他参数未改变；
- daily CSV 的 `rain/srad/tmax/tmin` 来自实际当前 DSSAT `_state`，并记录 `source_year=2005`、`weather_variant`、`weather_yrdoy`。

## 结果

`action_response_passed=false`。

- 1000 步：只有 `mid_wet` 在 DAP1 之后出现约 0.75% 的动作变化，低于预设的 1% 响应阈值；其余情景为 0。
- 2000 步：六个情景 DAP1 之后动作变化均为 0。
- 2000 步六情景执行同一非零动作序列：`DAP0 I15/N120; DAP8 I15/N0; DAP15 I15/N0; DAP22 I15/N0; DAP29 I15/N0; DAP36 I15/N0`。

## 诊断含义

这不能解释为“增加 rain 观测没有任何作用”，因为本次只做了 2K、单随机种子，而且动作掩码和奖励结构保持不变；但它已经排除了一个过强的假设：**仅仅把当前 rain 加入观测，就足以让 PPO 在当前设置下自动形成情景依赖策略。**

因此后续优先级应转向：

1. 先审计 pre-action 合法动作数和掩码导致的强制 no-op；
2. 再做一个只放宽单条掩码规则的 2K smoke；
3. 最后做 reward credit ablation，区分终点产量、即时资源成本和 SWFAC 过程惩罚的影响。

不要把本次结果写成“rain 观测无效”，应写成：在当前 reward/mask/2K 训练条件下，直接 rain 观测尚未恢复稳定的情景依赖动作。

## 结果文件

- [结果 JSON](../benchmark_results/172_sya_weather_aug_rain_observation_smoke2k/172_result.json)
- [动作变化摘要](../benchmark_results/172_sya_weather_aug_rain_observation_smoke2k/evaluation/172_action_change_summary.csv)
- [情景指标](../benchmark_results/172_sya_weather_aug_rain_observation_smoke2k/evaluation/172_scenario_episode_metrics.csv)
- [实际情景天气 daily CSV 示例](../benchmark_results/172_sya_weather_aug_rain_observation_smoke2k/daily_outputs/SYA/SYA_2005_early_wet_seed0_ckpt2000_daily.csv)
- [ent_coef 未覆盖的无效审计](../benchmark_results/172_sya_weather_aug_rain_observation_smoke2k_entcoef001_audit/172_result.json)
