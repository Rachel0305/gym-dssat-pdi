# SY forecast 2K/5K/10K 策略塌缩原因诊断

## 目的

126 的 rolling-7d forecast PPO 在 5K 出现跨年动作序列收缩，10K 只有部分恢复。本轮只读取 126 的逐日 CSV，不重新训练、不重跑 DSSAT，定位塌缩来源。

## 诊断内容

- 每个 checkpoint × 验证年份：安全动作对频率、动作熵、灌溉熵、氮素熵、非零动作比例、动作签名数。
- 每个 checkpoint：跨 10 年动作序列数、动作安全替换次数、mask 强制 noop 次数、请求动作与安全动作不一致次数。
- 奖励分量：reward、reward_unscaled、reward_stress_aware、yield_component、resource_cost、water/nitrogen_stress_relief、stress_relief_bonus、SWFAC guardrail reward。
- 将安全灌溉动作与 28 个 forecast_raw 特征做同年逐日相关性描述；只作为诊断，不解释为因果。
- 明确 WP_ET 是否存在；缺失时禁止推算。

## 闸门

- 所有输入逐日 CSV 存在且 checkpoint/年份齐全。
- 动作必须位于 I=[0,15,30,45]、N=[0,40,80,120]；若不在网格，记录并停止解释。
- 这是只读诊断，不启动任何训练、DSSAT 重跑、五情景 replay 或 25K/100K。

## 判定规则

- 若 5K 熵和跨年签名显著下降，同时安全替换接近 0，则优先判断为策略/优化塌缩，而非安全包装造成。
- 若 forecast 特征季内有变化，但动作-forecast 相关性接近 0，说明模型没有把天气输入转成动作信号。
- 若奖励长期由 resource_cost 或 guardrail 惩罚主导，需要先检查奖励权重，再决定是否改奖励；不直接增加训练步数。
