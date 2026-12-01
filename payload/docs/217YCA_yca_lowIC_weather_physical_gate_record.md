# 217YCA YC 天气增强训练前物理门槛

## 结论

- `allow_2k_smoke=True`；本任务只做 DSSAT 物理回放，不训练。
- 六种天气均正常完成、成熟且产量为正；增强天气产生了明确的产量响应。
- 雨量一致性按 YC 的播后 DAP1--101 成熟窗口计算；日志与 WTH 的差值均在 2 mm 内。
- 旧 055_00 策略在六情景中的动作序列没有响应天气，但这不否定天气输入本身的物理有效性。

## 修正记录

- 首次审计复用了 HLA 的 162 天窗口，造成成熟后的雨量被多计；原始 JSON/CSV/记录已备份。
- 修正只重算已保存 CSV 的雨量口径，没有重复 DSSAT 回放。

## 门槛

```json
{
  "all_six_scenarios_completed": true,
  "all_weather_log_rain_matches_wth_within_2mm": true,
  "all_scenarios_matured": true,
  "all_scenarios_positive_yield": true,
  "physical_yield_response_detected": true,
  "old_055_policy_action_response_detected": false,
  "allow_2k_smoke": true
}
```

## 六情景结果

| weather_variant   |   year |   wth_expected_season_rain_mm |   rain |   flo |   mat |   final_grnwt |   yield_delta_vs_original_kg_ha |   total_irrigation |   total_n | action_changed_vs_original   |
|:------------------|-------:|------------------------------:|-------:|------:|------:|--------------:|--------------------------------:|-------------------:|----------:|:-----------------------------|
| early_dry         |   1951 |                         471.6 |    472 |    55 |   101 |       6093.31 |                       -2339.41  |                 45 |       160 | False                        |
| early_wet         |   1981 |                         605.3 |    605 |    55 |   101 |       9047.65 |                         614.93  |                 45 |       160 | False                        |
| late_dry          |   1971 |                         505   |    505 |    55 |   101 |       8105.33 |                        -327.388 |                 45 |       160 | False                        |
| mid_dry           |   1961 |                         444   |    444 |    55 |   101 |       5719.83 |                       -2712.88  |                 45 |       160 | False                        |
| mid_wet           |   1991 |                         633   |    633 |    55 |   101 |       9085.01 |                         652.29  |                 45 |       160 | False                        |
| original          |   2005 |                         538.4 |    538 |    55 |   101 |       8432.72 |                           0     |                 45 |       160 | False                        |

## 复现

- 回放代码：`src/audit_217YCA_yca_lowIC_weather_physical_gate.py`。
- 修正代码：`src/finalize_217YCA_yca_lowIC_weather_physical_gate_window_fix.py`。
- 明细：`benchmark_results/217YCA_yca_lowIC_weather_physical_gate/evaluation/217YCA_scenario_physical_gate_details.csv`。
