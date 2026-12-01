# Task 176：SYA 终点产量奖励系数与尺度审计（只读、无训练）

## 目的

任务 175 表明当前 episode reward 的绝对贡献主要来自终点产量项。因此本任务不直接修改 reward，而是确认：

1. `yield_coef` 和 `reward_scale` 的实际运行值来自哪个配置；
2. 源码中的终点产量奖励公式是什么；
3. `yield_component` 是否只在 episode 终止时出现；
4. daily CSV 中的 `yield_component` 是否等于 `yield_coef × grnwt`；
5. `reward_stress_aware` 是否等于 `reward_unscaled × reward_scale`；
6. 终点奖励的稀疏时序是否可能造成信用分配困难。

## 数据和源码范围

只读以下内容：

- `benchmark_results/172_sya_weather_aug_rain_observation_smoke2k/daily_outputs/SYA/*_daily.csv`；
- `benchmark_results/174_sya_weather_aug_rain_obs_no_swfac_guardrail_smoke2k/daily_outputs/SYA/*_daily.csv`；
- `experiments/ppo_observed_years/config_032_00_free_timing_stress_aware_ppo_dqn_smoke.yaml`；
- 两个任务输出目录中保存的同名 resolved config；
- `src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py` 的 reward 计算段；
- 172/174 runner 的配置继承链，只用于确定 provenance。

## 核心公式

根据源码核对：

```text
final_yield_component = yield_coef × grnwt       # 仅 terminated/truncated
resource_cost = nitrogen_cost × safe_n + water_cost × safe_i
stress_relief_bonus = water_coef × safe_i × water_relief
                     + nitrogen_coef × safe_n × nitrogen_relief
reward_unscaled = final_yield_component - resource_cost + stress_relief_bonus
reward = reward_unscaled × reward_scale
```

任务 174 的 SWFAC guardrail 只作为额外惩罚路径记录；本审计重点仍是终点产量项和尺度，不重新计算训练。

## 输出

生成 `benchmark_results/176_sya_yield_reward_scale_audit/`：

- `176_runtime_reward_config.json`：配置来源、继承链、有效 reward 参数和源码定位；
- `176_yield_timing_by_episode.csv`：每个 daily 文件的终点奖励时序；
- `176_reward_scale_consistency.csv`：CSV reward 与公式重构的误差；
- `176_sya_yield_reward_scale_audit.json`：机器可读结论。

生成 `docs/176_sya_yield_reward_scale_audit_record.md`，明确区分：

- 数值尺度是否一致；
- 终点奖励是否稀疏；
- 这是否只是“可能的信用分配风险”，而不是已经证明的策略坍缩原因。

## 判定原则

- 如果所有文件的隐含 `yield_coef` 都接近 0.158，说明终点产量项系数没有运行时漂移。
- 如果所有文件的 `reward_scale` 都为 0.001，且缩放重构误差接近机器精度，说明尺度实现一致。
- 如果 `yield_component` 只在终止行非零，结论是“终点信用稀疏”；不能直接说 PPO 因此必然坍缩。
- 本任务不启动任何训练，也不改变 reward。是否做 `yield_coef` 消融，必须根据本审计结果另行决定。
