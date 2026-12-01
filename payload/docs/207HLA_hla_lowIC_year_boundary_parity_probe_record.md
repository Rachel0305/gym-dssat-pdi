# 207HLA HLA 两位年份边界同天气克隆探针

## 结论

- `year_boundary_failure_supported=False`。
- The probe does not isolate a sharp 2029/2030 boundary; keep the cause at the broader pseudo-year rendering level.
- 该探针不训练；复用 204HLA 10K checkpoint、原 reward、16 格动作和 mask。
- 2005、2029、2030 的逐日 SRAD/TMAX/TMIN/RAIN 完全一致，只有 WTH DATE 的四位年份不同。

## 结果

|   year |   final_grnwt |   total_irrigation |   total_n |   flo |   mat |   rain |   yield_delta_vs_2005_kg_ha | action_sequence_equal_2005   | parity_yield_within_1kg_ha   |
|-------:|--------------:|-------------------:|----------:|------:|------:|-------:|----------------------------:|:-----------------------------|:-----------------------------|
|   2005 |       8074.59 |                240 |       240 |    89 |   162 |    481 |                      0      | True                         | True                         |
|   2029 |       8134.81 |                240 |       240 |    89 |   162 |    481 |                     60.2136 | True                         | False                        |
|   2030 |       8134.81 |                240 |       240 |    89 |   162 |    481 |                     60.2136 | True                         | False                        |

## 文件

- 配置：`configs/207HLA_hla_lowIC_year_boundary_parity_probe.json`。
- 代码：`src/audit_207HLA_hla_lowIC_year_boundary_parity_probe.py`。
- 天气克隆来源：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0501.WTH`；原文件未修改。
- 克隆审计：`benchmark_results/207HLA_hla_lowIC_year_boundary_parity_probe/configs/207HLA_weather_clone_provenance.csv`。
- 逐年结果：`benchmark_results/207HLA_hla_lowIC_year_boundary_parity_probe/evaluation/207HLA_year_boundary_parity_results.csv`。
