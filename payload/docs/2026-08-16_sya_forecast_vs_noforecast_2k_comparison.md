# 125：SY forecast 与 no-forecast 2K 对照审计

## 对照对象

本轮只读取既有结果，不重复训练：

- no-forecast：`benchmark_results/046_10_sya_originIC_expanded_action_maskableppo_smoke2k`；
- rolling-7d forecast：`benchmark_results/111_00_sya_originIC_rolling7d_perfect_forecast_smoke2k_smoke2k`。

两套结果均为 SYA/SY、originIC、seed=0、2K checkpoint、相同 9 个训练年、10 个验证年和 16 格动作。两套均使用 PPO linked-management；DSSAT 原生自动灌溉和 `dssat_auto_external_n` 均未启用。

## 2K 对照结果

| 指标 | forecast 均值 | no-forecast 均值 | forecast - no-forecast |
|---|---:|---:|---:|
| 产量 kg/ha | 9752.3 | 10005.0 | -252.7 |
| 灌溉 mm | 124.5 | 240.0 | -115.5 |
| PFP_N | 40.63 | 41.69 | -1.05 |
| 对齐日动作变化率 | 9.87% | — | — |

WP_ET：两套源汇总和逐日 CSV 均没有 ET 字段，本轮标记为 unavailable，没有自行推算。

## SY 2017

- forecast 产量 9016.7 kg/ha、灌溉 135 mm、PFP_N 37.57；
- no-forecast 产量 11125.8 kg/ha、灌溉 240 mm、PFP_N 46.36；
- 对齐日动作变化率 11.43%（16/140 个决策日发生变化）；
- forecast 28 个天气字段均存在且在季内变化；两套动作均在声明的动作网格内。

## 判断

1. forecast PPO **已经产生了天气相关的行为变化**，所以“天气信息完全不起作用”不成立。
2. 但是在 2K 阶段，forecast PPO 的平均产量和 PFP_N 低于 no-forecast，2017 年差距尤其明显；因此不能声称加入未来 7 天天气后性能更好。
3. 这仍然是短训练结果。forecast 分支增加了 28 维观测，2K 可能不足以学会把天气变化转化为正确灌溉；同时动作变化也可能是尚未收敛造成的。

## 下一步建议

不直接冻结 forecast 版本，也不直接跑 100K。若继续，最合理的是同一配置、同一 seed=0 先延长到 5K，再到 10K，并在每个 checkpoint 检查动作变化、产量、PFP_N 和 WP_ET 可用性。若 10K 仍低于 no-forecast，则将论文结论写为：天气输入能改变 PPO 行为，但在当前奖励和训练框架下未带来稳定性能收益。
