# 212HLA HLA 固定宽度天气增强 100K 综合诊断

## 结论先说

- 修复后的增强数据可以训练出非固定 HLA PPO：10K 为 10/10 动作序列，100K 为 6/10；75K 的坍缩在 100K 恢复。
- 100K 延长训练有帮助，但恢复的是高投入策略：yield=6840.5 kg/ha、WP_ET=1.49 kg/m³、PFP_N=28.50、I=240 mm、N=240 kg/ha。
- 行为优先候选为 10K：10 种动作序列、最高 WP_ET=1.50、yield=6822.3，且与 100K 的产量差仅约 0.27%。
- 不能声称增强改善了旧 HLA 最优前沿：旧 25K 的 yield=6844.4、WP_ET=1.514、PFP_N=28.52、I=225、N=240，仍略优于新 10K。

## v1 根因与 v2 修复

- v1 天气数据行 35 字符：DATE 后四个天气字段各宽 7；DSSAT 原始固定格式应为各宽 6、整行 31 字符。
- v1 五个伪年份变体训练 reward 均为负；v2 六变体 mean reward 均为正，209HLA 也验证全部正常成熟。
- 因此 204HLA 100K 只保留为负面工程诊断，不能作为有效增强效果。

## 修复后 checkpoint

|   checkpoint_step |   v2_yield_kg_ha |   v2_WP_ET_kg_m3 |   v2_PFP_N_kg_kg |   v2_irrigation_mm |   v2_nitrogen_kg_ha |   v2_unique_action_signatures |   v2_validation_noop_rate |
|------------------:|-----------------:|-----------------:|-----------------:|-------------------:|--------------------:|------------------------------:|--------------------------:|
|             10000 |          6822.34 |            1.502 |          28.4264 |                228 |                 240 |                            10 |                  0.932867 |
|             25000 |          6833.61 |            1.445 |          28.4734 |                240 |                 240 |                             1 |                  0.887933 |
|             50000 |          6482.73 |            1.46  |          33.2354 |                102 |                 196 |                             2 |                  0.979734 |
|             75000 |          5586.34 |            1.346 |          46.5528 |                 45 |                 120 |                             1 |                  0.992996 |
|            100000 |          6840.5  |            1.489 |          28.5021 |                240 |                 240 |                             6 |                  0.873925 |

## v1/v2 训练情景 reward

| dataset           | weather_variant   |   episodes |   mean_episode_reward |
|:------------------|:------------------|-----------:|----------------------:|
| v1_invalid_width7 | early_dry         |        115 |             -0.563342 |
| v1_invalid_width7 | early_wet         |        113 |             -0.556883 |
| v1_invalid_width7 | late_dry          |        116 |             -0.617871 |
| v1_invalid_width7 | mid_dry           |        114 |             -0.556807 |
| v1_invalid_width7 | mid_wet           |        116 |             -0.579628 |
| v1_invalid_width7 | original          |        114 |              0.179195 |
| v2_fixed_width6   | early_dry         |        114 |              0.196804 |
| v2_fixed_width6   | early_wet         |        113 |              0.223219 |
| v2_fixed_width6   | late_dry          |        115 |              0.215677 |
| v2_fixed_width6   | mid_dry           |        114 |              0.228694 |
| v2_fixed_width6   | mid_wet           |        115 |              0.212007 |
| v2_fixed_width6   | original          |        114 |              0.231445 |

## 过程解释

- 坍缩 checkpoint（验证动作序列≤1）：`[25000, 75000]`；100K 恢复：`True`。
- critic 在各阶段都有短暂 explained variance<0/value-loss 尖峰，但 KL 与训练动作分布未同步发散；它是风险信号，不是坍缩的单一因果证明。
- 下一轮不应先改 reward；应冻结 v2 数据格式和场景门槛，再做 HLA 专属资源约束/奖励的小规模 10K 对照。

## 复现文件

- v2 数据生成：`src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py`。
- 物理门槛：`src/audit_209HLA_hla_lowIC_v2_weather_physical_gate.py`。
- 训练：`src/run_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.py`。
- 精确 WP_ET：`src/run_211HLA_hla_v2_exact_wp_et_replays.py`。
- 本汇总：`src/analyze_212HLA_hla_fixed_width_100k_diagnostics.py`；机器结果：`benchmark_results/212HLA_hla_fixed_width_100k_diagnostics/212HLA_result.json`。
