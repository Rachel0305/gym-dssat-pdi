# FQ E4 weather residual seed1/seed2 stability summary

两次 paired 2K smoke 均从各自 seed 的 FQ no-forecast 2K checkpoint warm-start；奖励、动作评价、安全约束和输入保持不变。

## 每个 seed 的 forecast − no-forecast

| seed | yield kg/ha | WP_ET kg/m³ | PFP_N kg/kg | irrigation mm | N kg/ha |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed1 | -25.42 | -0.042 | -0.156 | 0.0 | 0.0 |
| seed2 | -75.29 | 0.027 | -2.600 | 3.0 | 16.0 |

## 两 seed pooled mean

- forecast yield: `7265.04` kg/ha; no-forecast: `7315.39` kg/ha; delta: `-50.35`.
- forecast WP_ET: `1.958`; no-forecast: `1.966`; delta: `-0.007`.
- forecast PFP_N: `33.633`; no-forecast: `35.011`; delta: `-1.378`.

## 结论

- 两个 seed 中 forecast 产量和 PFP_N 均低于配对 no-forecast；WP_ET 一升一降，不能称为稳定改善。
- 两个 seed 的 weather branch 参数都发生了非零更新，因此不是“天气分支完全没有训练到”。
- FQ E4 天气预报方向冻结，不扩展 5K；论文中作为站点和指标依赖的结果报告。
