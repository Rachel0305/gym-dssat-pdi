# 038 HLA 2013 年纳入拟合的 WGEN 参数敏感性

## 结论

本次按 [038 计划](../prompt_02/038_hla_2013_inclusion_wgen_parameter_sensitivity.md)完成 HLA 单站的**静态参数审计**。2004–2012 年共同九年基线与五份 2004–2013 年拟合输入的冻结哈希、日期和既有月参数一致。纳入 2013 年后，12 月 × 14 字段共 168 个参数位置中，131 个在 CLI 序列化精度下至少有一条情景发生变化；162 个位置的最大纳入变化大于五种 2013 年补缺方案之间的跨度。这说明需要优先核查 2013 年整体观测与已选大雨事件的来源和量级，继续细分 111 天格点小雨对当前拟合差异的解释力有限。

这**不是**判定 2013 年观测错误的检验，也不能将九年拟合或五种参考情景升格为正式天气输入。没有生成 WGEN 天气、运行 DSSAT 或 PPO。机器结论见 [final_gate.json](../results/hla_2013_inclusion_sensitivity_038/final_gate.json)。

## 输入与计算

复用项目内 `scripts/build_dssat_cli.py` 的 `read_weather`、`fit_monthly_statistics` 和 CLI 字段精度。五份 029 `fitting_weather.csv` 与对应 `CNHL.CLI` 的 SHA-256 均与冻结清单一致；各自重新拟合的 2004–2013 月参数也与冻结的 `monthly_wgen_statistics.csv` 逐项一致。五份 2004–2012 资料均是同一组连续、无缺失的 3288 天，故九年参数只拟合一次。输入路径、哈希和 2013 年来源核对值见 [input_manifest.json](../results/hla_2013_inclusion_sensitivity_038/input_manifest.json)。完整九年参数、840 条五情景对照、168 条逐月摘要分别见 [common_2004_2012_wgen_parameters.csv](../results/hla_2013_inclusion_sensitivity_038/common_2004_2012_wgen_parameters.csv)、[monthly_parameter_comparison.csv](../results/hla_2013_inclusion_sensitivity_038/monthly_parameter_comparison.csv)、[parameter_impact_summary.csv](../results/hla_2013_inclusion_sensitivity_038/parameter_impact_summary.csv)。计算脚本为 [run_analysis.py](../results/hla_2013_inclusion_sensitivity_038/run_analysis.py)。

014 的 2013 年逐日选源表有 254 个已解决日，降水**小计** 1149.8 mm；另 111 天未有正式逐日来源。024 五种格点参考填补增加 2.840–3.099 mm，使五份 2013 全年情景总量为 1152.640–1152.899 mm，跨度约 0.259 mm。014 已将 2013 年标为 `SUSPICIOUS`；该标记没有被本次静态拟合解除。

## 参数影响

| 参数组 | 逐月位置数 | 纳入 2013 的最大绝对变化超过五情景跨度 | CLI 精度下发生变化 |
| --- | ---: | ---: | ---: |
| 直接降水 `ALPHA/RTOT/PDW/RNUM` | 48 | 43 | 45 |
| 最低温 `NAMN/NASD` | 24 | 24 | 17 |
| 按雨日分组的辐射参数 | 48 | 47 | 32 |
| 按雨日分组的最高温参数 | 48 | 48 | 37 |
| 合计 | 168 | 162 | 131 |

这里的“超过”只是两种差值的逐位置算术比较，**没有统计显著性阈值**。2013 年纳入比较同时加入了一整年的温度、辐射和降水，不能将所有变化归因于降水，更不能单凭此表定位某场暴雨是否真实。五情景跨度只反映 111 天格点填补方案之间的差异，不代表降水来源全部不确定性。

直接降水中，7 月 `RTOT` 从九年均值 149.678 mm 增至五情景均为 179.330 mm，纳入变化 29.652 mm、五情景跨度为 0；8 月从 97.800 mm 增至 121.940–121.974 mm，纳入变化最大 24.174 mm，而五情景跨度约 0.034 mm。9 月 `RTOT` 纳入变化 7.116 mm，五情景跨度为 0。`RTOT` 是月均统计量，以上差值**不是**某一日或 2013 全年的降水增量。非降水参数同样有变化，例如 3 月雨日最高温均值 `XWMN` 最大变化 1.295 °C，五情景跨度 0.088 °C；这也体现了“加入整年”的共同影响。

## 决策边界与下一步

应先针对 2013 年**已选**大雨日开展事件级来源复核，特别是 014 已标出的 7 月 30 日 178.2 mm；核对原始记录、日期锚点、计量单位、同站或附近独立记录，并保留不能判定的状态。只有这些来源问题有可审计结论后，才值得讨论九年拟合、修订后的十年拟合或正式降水源如何选择。当前五条轨道仍只用于敏感性；037 的 FIELD 坐标影响仍未解决；029 的官方全年 WGEN 候选门禁也未通过。**正式训练不放行。**

本次只新建 038 结果和本报告；未修改原始 `.WTH`、D222、历史拟合或模型结果。
