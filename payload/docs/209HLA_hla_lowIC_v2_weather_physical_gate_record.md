# 209HLA HLA v2 天气增强训练前物理门槛

## 结论

- `allow_2k_smoke=True`；该任务不训练。
- 六个 DSSAT 回放已全部完成：日志降雨与 WTH 差值均不超过 2 mm，均正常成熟且产量为正。
- 旧 204HLA 10K 策略动作不响应天气，但这是旧策略诊断，不否定 v2 输入的物理有效性。

## 失败与修复

- 首次脚本在六次回放完成后写 JSON 时因 `numpy.bool_` 不可序列化停止；日值、日志和明细 CSV 均已保存。
- 修复为显式 Python `bool`，并由本 finalizer 读取已保存 CSV 完成汇总；没有重复 DSSAT 回放或训练。
- 修复前备份：`backups/2026-08-24_209HLA_physical_gate_before_bool_serialization_fix.py`。

## 门槛

```json
{
  "all_six_scenarios_completed": true,
  "all_weather_log_rain_matches_wth_within_2mm": true,
  "all_scenarios_matured": true,
  "all_scenarios_positive_yield": true,
  "physical_yield_response_detected": true,
  "old_10k_policy_action_response_detected": false,
  "allow_2k_smoke": true
}
```

## 六情景结果

| weather_variant   |   year |   wth_expected_season_rain_mm |   rain |   flo |   mat |   final_grnwt |   yield_delta_vs_original_kg_ha |   total_irrigation |   total_n | action_changed_vs_original   |
|:------------------|-------:|------------------------------:|-------:|------:|------:|--------------:|--------------------------------:|-------------------:|----------:|:-----------------------------|
| early_dry         |   1951 |                         436.6 |    438 |    89 |   162 |       7891.53 |                       -183.066  |                240 |       240 | False                        |
| early_wet         |   1981 |                         523.3 |    525 |    89 |   162 |       7989.38 |                        -85.2148 |                240 |       240 | False                        |
| late_dry          |   1971 |                         411.9 |    413 |    89 |   162 |       7964.15 |                       -110.439  |                240 |       240 | False                        |
| mid_dry           |   1961 |                         450.8 |    452 |    89 |   162 |       7907.95 |                       -166.638  |                240 |       240 | False                        |
| mid_wet           |   1991 |                         509.1 |    510 |    89 |   162 |       8024.03 |                        -50.5585 |                240 |       240 | False                        |
| original          |   2005 |                         480   |    481 |    89 |   162 |       8074.59 |                          0      |                240 |       240 | False                        |

## 复现

- 回放代码：`src/audit_209HLA_hla_lowIC_v2_weather_physical_gate.py`。
- 汇总代码：`src/finalize_209HLA_hla_lowIC_v2_weather_physical_gate.py`。
- 情景清单：`benchmark_results/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width/208HLA_weather_scenario_manifest.csv`。
- 逐情景结果：`benchmark_results/209HLA_hla_lowIC_v2_weather_physical_gate/evaluation/209HLA_scenario_physical_gate_details.csv`。
