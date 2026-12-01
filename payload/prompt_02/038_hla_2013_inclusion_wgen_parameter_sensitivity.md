# 038 HLA 2013 年纳入拟合的 WGEN 参数敏感性

## 目标

只处理 HLA，回答：2013 年已选降水量级偏高、另有 111 天仅格点参考填补，这一年纳入 2004–2013 拟合后，对 12 个月 WGEN 参数的影响有多大？该影响是否比五种格点填补方案之间的差异更值得优先处理？

本任务是拟合输入诊断，不选择正式降水源，不产生随机天气，不运行 DSSAT/WGEN/PPO。037 的 FIELD 坐标问题保留为已知运行限制，不再做源码考古或重复 smoke。

## 冻结输入

- 029 五条独立拟合轨道的 `fitting_weather.csv`、`monthly_wgen_statistics.csv` 与清单哈希；
- 014 `daily_source_selection_after_014.csv` 和 `2013_climate_sanity.json`；
- 024 `diagnostic_summary.json`；
- 项目函数 `scripts/build_dssat_cli.py:fit_monthly_statistics`，仅用于重新拟合，不修改函数。

先检查五份原输入与 029 清单 SHA-256 一致、2004–2012 年 3288 日完全相同、日期连续、没有缺值；不满足则停止并记录失败。不得覆盖 029 或其他历史结果。

## 单因素比较

1. 对共同的 2004–2012 年资料（不含 2013）拟合一次 12×14 个 WGEN 参数；保留完整精度及 CLI 实际序列化精度。该资料只作反事实敏感性参考，不写入正式 `CNHL.CLI`。
2. 与 029 每条 2004–2013 五情景的月参数逐项对照，记录差值、相对差、CLI 精度前后差；不得因五情景间差小就假定 2013 没影响。
3. 计算每个月：加入 2013 后五轨道参数变化范围，以及五轨道本身最大跨度。分开报告直接降水参数 `ALPHA/RTOT/PDW/RNUM`、按雨日分组的 SRAD/TMAX 参数和 Tmin 参数。
4. 记录 2013 已选值 `1149.8 mm/254 日`、111 天格点填补 `2.84–3.10 mm`、五情景全年范围 `1152.640–1152.899 mm`，并核对这些数字的来源。不得把不完整的 1149.8 mm 叫全年总量，不得把五方案称正式站点观测。
5. 不设事后“显著”阈值，不挑胜出情景；只给数据驱动的优先级结论。

## 输出

新建 `results/hla_2013_inclusion_sensitivity_038/`，至少包括：

- `input_manifest.json`
- `common_2004_2012_wgen_parameters.csv`
- `monthly_parameter_comparison.csv`
- `parameter_impact_summary.csv`
- `final_gate.json`
- `run_analysis.py`（独立、可复跑，仅读现有输入）

中文报告 `docs/hla_2013_inclusion_wgen_sensitivity_038.md`。说明共同九年基线、五情景十年拟合、降水来源和量级限制、最敏感月份/参数、结果适用边界，以及下一步是否优先核查 2013 年已选大雨而非继续比较 111 天格点小雨。

`final_gate.json` 至少记录 HLA 单站、输入冻结检查、共同九年资料检查、参数计算状态、WGEN/DSSAT/PPO 均未运行、正式来源未选、是否允许正式训练。若任一输入校验失败，保留失败记录并停止；不得继续生成候选。
