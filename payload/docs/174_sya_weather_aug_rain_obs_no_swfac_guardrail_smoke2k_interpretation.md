# 174 SWFAC guardrail reward 消融解释

## 实验有效性

- 继承 task 172 的直接 `rain` 观测和原始 7 天灌溉间隔；
- 保存模型实际 `ent_coef=0.02`；
- 实际 reward step 使用了不含 SWFAC guardrail 扣减的 wrapper，daily CSV 中 `swfac_guardrail_enabled=False`；
- 观测、天气、动作网格、动作掩码和其他 reward 项未改变。

## 结果

`action_response_passed=false`，且 task 174 与 task 172 的 1000/2000 步动作序列和主要指标完全一致：

- 六个情景 DAP1 之后动作变化率仍为 0；
- 2000 步总灌溉 90 mm、总施氮 120 kg/ha；
- guardrail 惩罚列没有非零记录；
- 当前 SYA 2005 六情景中 `swfac` 没有超过 guardrail 阈值，原始 guardrail 实际没有触发。

## 诊断含义

本实验说明：

1. SWFAC guardrail 在当前 SYA 2005 训练情景中不是策略固定的有效原因；
2. 172 与 174 行为相同不是“消融失败”，而是因为被消融项原本没有产生 reward 影响；
3. 这不能排除终点产量奖励、即时水氮成本或 stress-relief reward 对策略固定的影响。

下一步应优先设计一个只改变即时水氮成本或终点产量信用分配的 reward 对照，并先检查该项在原始 daily reward 中确实有非零贡献。

## 结果文件

- [结果 JSON](../benchmark_results/174_sya_weather_aug_rain_obs_no_swfac_guardrail_smoke2k/174_result.json)
- [动作变化摘要](../benchmark_results/174_sya_weather_aug_rain_obs_no_swfac_guardrail_smoke2k/evaluation/174_action_change_summary.csv)
- [情景指标](../benchmark_results/174_sya_weather_aug_rain_obs_no_swfac_guardrail_smoke2k/evaluation/174_scenario_episode_metrics.csv)
- [实际 guardrail 状态 daily CSV](../benchmark_results/174_sya_weather_aug_rain_obs_no_swfac_guardrail_smoke2k/daily_outputs/SYA/SYA_2005_early_dry_seed0_ckpt2000_daily.csv)
