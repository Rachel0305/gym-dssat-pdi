# 217YCA YC lowIC 十年六天气固定宽度情景库

## 设计

- 训练情景：2004--2013 十个源年 × original/early_dry/mid_dry/late_dry/early_wet/mid_wet 六种天气。
- 只改变训练 WTH 的 RAIN；土壤、MZX、品种文件和验证天气不改。
- 增强窗口按 YC 代表播期 DAP 1--90 定义，代表播期为 DOY 170。
- 数据行严格使用 DATE(7)+4×weather(6)=31 字符，避免 DSSAT 固定列错位。

## 生成审计

```json
{
  "task": "217YCA_yca_lowIC_weather_scenario_bank_v1_fixed_width",
  "status": "completed_generation_and_audit",
  "train_rows": 60,
  "validation_rows": 10,
  "source_years": 10,
  "variants": 6,
  "unique_training_years": 60,
  "augmented_year_range": [
    1950,
    1999
  ],
  "dssat_data_line_width": 31,
  "source_weather_modified": false,
  "validation_weather_hash_mismatch_rows": 0,
  "static_hash_match": true,
  "issues": [],
  "physical_gate_required_before_training": true,
  "manifest": "benchmark_results/217YCA_yca_lowIC_weather_scenario_bank_v1_fixed_width/217YCA_weather_scenario_manifest.csv",
  "target_input_root": "DSSAT_auto_validation/yca_lowIC_weather_scenario_bank_217_v1_fixed_width"
}
```

## 下一门槛

- 训练前必须完成 YC 六情景 DSSAT 物理响应审计；通过后才允许 2K smoke。
