# 040_17 SYA lowIC 输入版本溯源审计记录

## 结论

- 分支：`B_input_version_drift_confirmed`，更准确地说是 `04013_origin_template_misroute`。
- 040_13 与 040_16 的天气文件哈希一致；主要差异来自渲染模板中的初始土壤水分/氮条件。
- 后续核查表明，040_13 渲染模板与 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY1201.MZX` 原始模板一致，而不是与当前 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/SY/CNSY1201.MZX` 一致。
- 因此该问题不应表述为“用户后来修改了 lowIC”，而应表述为“040_13 虽然任务名为 lowIC，但实际渲染评估模板回到了 origin IC”。
- 040_16 已经证明当前 replay 的 PPO 动作、daily 输出和 DSSAT `Summary.OUT` 能闭合，因此当前证据不支持“动作完全没有进入 DSSAT”。
- 040_13/040_14 的高产 daily 结果在当前 lowIC 输入版本下不能复现，必须暂时隔离，不能继续作为可信 PPO 结果汇报或解释。

## 关键证据

- 040_13 与 040_16 的 PPO 动作逐日一致，但作物生长轨迹分叉；这说明问题不在动作序列不同。
- 040_13 rendered template 与 040_16 rendered template 的 `ICBL/SH2O/SNH4/SNO3` 不一致。
- 040_13 rendered template 的 IC 值等于 origin 源模板；040_16 rendered template 的 IC 值等于当前 lowIC 源模板。
- 例：SYA2014 treatment 1 前三层如下。

| ICBL | SH2O 040_13 | SH2O 040_16 | SNH4 040_13 | SNH4 040_16 | SNO3 040_13 | SNO3 040_16 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.27 | 0.14 | 4.6 | 2.3 | 2.6 | 1.3 |
| 20 | 0.24 | 0.12 | 4.6 | 2.3 | 2.6 | 1.3 |
| 30 | 0.24 | 0.12 | 4.1 | 2.1 | 2.5 | 1.3 |

## 输出文件

- IC 逐层表：`benchmark_results\040_17_sya_lowIC_input_version_provenance_audit\tables\040_17_ic_rows.csv`
- 040_13 vs 040_16 IC 差异表：`benchmark_results\040_17_sya_lowIC_input_version_provenance_audit\tables\040_17_04013_vs_04016_ic_diff.csv`
- 文件哈希表：`benchmark_results\040_17_sya_lowIC_input_version_provenance_audit\tables\040_17_file_hashes.csv`
- JSON 摘要：`benchmark_results\040_17_sya_lowIC_input_version_provenance_audit\040_17_result.json`

## 后续要求

下一轮 PPO/DQN 评估必须固定输入版本，并保存 DSSAT 原始快照（至少 `Summary.OUT`、`PlantGro.OUT`、`SoilWat.OUT`、`MgmtEvent.OUT`）。不得再只依赖 daily CSV 作为唯一证据。

## 返工边界补充

- 040_00/040_01/040_02/040_10/040_11 的 SYA2014 rendered template 抽查为 LOWIC。
- 040_13 与 040_13 smoke 的 SYA2014 rendered template 抽查为 ORIGIN。
- 040_14 的基线渲染为 LOWIC，但 PPO 曲线引用 040_13 daily，因此 040_14 属于混合来源结果，应隔离。
