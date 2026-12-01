# 089_00 FQ 2018 修正后的论文口径十年汇总记录

## 执行状态

- 状态：完成，`nifty_taussig` 容器内只读汇总通过。
- 任务：`089_00_fq2018_corrected_ten_year_paper_summary`。
- 本任务没有训练、没有重新运行 DSSAT，也没有改变 PPO、奖励函数或动作空间。
- 旧的 `051_02`、`051_03` 输出未覆盖；所有新表位于 `benchmark_results/089_00_fq2018_corrected_ten_year_paper_summary/`。
- 论文口径不包含 `dssat_auto_external_n`，仅包含 DSSAT 原生自动灌溉 `dssat_auto`。

## 数据整合规则

2014--2017、2019--2023 沿用既有结果；2018 年四个 native-DSSAT 基线来自 088 隔离天气修正复跑，PPO 来自已训练 seed0 模型在修正天气上的 100K checkpoint replay。原始 `FQ/CNFQ1801.WTH` 保持不变。

修正的原因和证据见 `docs/088_00_fq2018_input_quality_correction_record.md` 及 `benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json`：2018 年 15 个夏季天气行存在 `TMAX>15°C` 与负 `TMIN` 的符号异常，仅在隔离副本中将这些 `TMIN` 改为绝对值。

## 2018 年替换后的结果

| 情景 | 产量 (kg/ha) | WP_ET (kg/m³) | PFP_N (kg/kg) | 灌溉 (mm) | N (kg/ha) | ETc (mm) | 末 DAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| null | 6142.1 | 2.18 | N/A | 0 | 0 | 281.5 | 92 |
| recorded_farmer_template | 7391.5 | 2.42 | 51.3 | 75 | 144 | 305.3 | 92 |
| dssat_auto | 8278.4 | 2.40 | N/A | 100 | 0 | 344.9 | 92 |
| official_extension_expert | 8281.7 | 2.33 | 33.8 | 199 | 245 | 355.5 | 92 |
| PPO 100K | 8307.0 | 2.31 | 34.6 | 210 | 240 | 360.0 | 92 |

旧天气记录中四个基线和 PPO 的 2018 产量均为 0、末 DAP 为 78；该异常不再用于论文表。完整逐指标替换前后差异见 `tables/089_00_fqa_native_auto_corrected_2018_replacement.csv`。

## 2014--2023 十年均值

| 情景 | 平均产量 (kg/ha) | 平均 WP_ET (kg/m³) | 平均 PFP_N (kg/kg) | 平均灌溉 (mm) | 平均 N (kg/ha) |
| --- | ---: | ---: | ---: | ---: | ---: |
| null | 7567.5 | 2.363 | N/A | 0 | 0 |
| recorded_farmer_template | 7940.9 | 2.387 | 55.15 | 75 | 144 |
| dssat_auto | 8006.0 | 2.365 | N/A | 39 | 0 |
| official_extension_expert | 8140.2 | 2.312 | 33.22 | 217 | 245 |
| PPO 100K | 8146.0 | 2.227 | 33.94 | 222 | 240 |

PFP_N 的 N/A 表示该情景十年均为零氮或没有可定义的 PFP_N，未进行伪比较。

## PPO 相对四个 native-DSSAT 基线的逐年胜场

- 产量：4/10 年严格高于当年四个基线中的最佳值；十年平均差值为 `-63.2 kg/ha`，因此不能称为十年产量普遍优越。
- WP_ET：1/10 年严格胜出；十年平均差值为 `-0.206 kg/m³`。
- PFP_N：0/10 年胜出；仅对有非零氮投入且 PFP_N 可定义的基线比较，平均差值为 `-21.21 kg/kg`。

这支持一个谨慎的论文结论：FQ 的 PPO 在修正 2018 输入后不再是“2018 全部失败”的假象，且在部分年份产量可超过 native-DSSAT 基线；但其十年 WP_ET、PFP_N 没有总体优势，结论仍然是站点、年份和指标依赖。

## 输出与复核

- `tables/089_00_fqa_native_auto_corrected_season_summary_10y.csv`：50 行，10 年 × 5 情景。
- `tables/089_00_fqa_native_auto_corrected_2018_replacement.csv`：35 个 2018 替换指标行。
- `tables/089_00_fqa_native_auto_corrected_site_means.csv`：十年均值。
- `tables/089_00_fqa_native_auto_corrected_ppo_yearly_comparison.csv`：逐年三指标比较。
- `tables/089_00_fqa_native_auto_corrected_ppo_metric_comparison.csv`：胜场与平均差值。
- `089_00_result.json`、`089_00_manifest.json`：输入 SHA256、修正清单和输出 SHA256。

验收结果：行数为 50；年份完整为 2014--2023；情景集合为 `null`、`recorded_farmer_template`、`dssat_auto`、`official_extension_expert`、`ppo`；不含 `dssat_auto_external_n`；旧输出保留。

