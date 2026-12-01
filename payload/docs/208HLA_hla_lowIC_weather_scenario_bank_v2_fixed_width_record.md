# 208HLA HLA lowIC 十年六天气 v2 固定宽度情景库

## 修复

- v1 将 WTH 的 SRAD/TMAX/TMIN/RAIN 误写为每列宽度 7；DSSAT 原输入契约为每列宽度 6。
- v2 强制 `DATE(7)+4×weather(6)=31` 字符；只改变训练 RAIN。
- 50 个增强情景映射到 1950--1999，10 个 original 保持 2004--2013；验证 2014--2023 原样复制。
- 新输入根独立生成；原 WTH、MZX、SOL、CUL 均未修改。

## 生成审计

```json
{
  "task": "208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width",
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
  "manifest": "benchmark_results/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width/208HLA_weather_scenario_manifest.csv"
}
```

## 下一门槛

- 训练前必须用 original、无扰动克隆、dry、wet 做 DSSAT 物理响应审计；门槛通过后才允许 2K smoke。
