# 088_00 FQA/FQ originIC four-baseline static level-1 record

- Input root: `benchmark_results/088_00_fq2018_input_quality_correction/corrected_input`.
- Source MZX: `benchmark_results/088_00_fq2018_input_quality_correction/corrected_input/FQ/CNFQ0801.MZX`.
- Source MZX SHA256: `3bfe509af06d2c724b0635d0150ba31544d338039634ba6cc98b64d1c8422135`.
- Years: `[2018]`.
- Elapsed: `11.4` s.
- Static recorded/expert rows were rendered with DSSAT management level ID `1` using the 037_07 correction.
- Recorded farmer template remains frozen/static; it is not tuned for PPO and does not represent each year's true farmer management.
- Recorded template totals: `75.0` mm irrigation / `144.0` kg/ha nitrogen.
- Summary CSV: `benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/evaluation/051_02_baseline_summary.csv`.
- Event audit CSV: `benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/evaluation/051_02_management_event_audit.csv`.

## Scenario means

| scenario | years | mean_grain_yield_kg_ha | mean_biomass_kg_ha | mean_irrigation_mm | mean_nitrogen_kg_ha | mean_WP_ET_kg_m3 | mean_PFP_N_kg_kg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dssat_auto | 1 | 8278.3917 | 14483.2275 | 100.0 | 0.0 | 2.4 |  |
| null | 1 | 6142.1088 | 11347.6807 | 0.0 | 0.0 | 2.18 |  |
| official_extension_expert | 1 | 8281.6638 | 14481.3806 | 199.0 | 245.0 | 2.33 | 33.8 |
| recorded_farmer_template | 1 | 7391.5118 | 12856.4099 | 75.0 | 144.0 | 2.42 | 51.3 |

## Non-ok manifest rows

_No rows._

## Event-chain audit preview

| year | scenario | planned_i_events | planned_i_total | mgmt_i_events | mgmt_i_total | planned_n_events | planned_n_total | mgmt_n_events | mgmt_n_total | status | issues | planned_vs_inp_notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018 | null | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | ok |  |  |
| 2018 | recorded_farmer_template | 1 | 75.0 | 1 | 75.0 | 1 | 144.0 | 1 | 144.0 | ok |  |  |
| 2018 | dssat_auto | 0 | 0.0 | 5 | 99.7 | 0 | 0.0 | 0 | 0.0 | ok |  |  |
| 2018 | official_extension_expert | 5 | 198.75 | 5 | 198.8 | 5 | 247.5 | 5 | 245.0 | ok |  | irrigation_event_count_planned_vs_inp;irrigation_total_planned_vs_inp;nitrogen_total_planned_vs_inp |

## 2018 weather diagnosis and correction

- 原始天气文件：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013/FQ/CNFQ1801.WTH`；修正前 SHA256 为 `d0d5de41d10ea45d4d8e8942cd8758898c5c1fa2a06513c3860770b35355c71e`。
- 在 DOY 213--242 共 15 行出现 `TMAX=24.7--37.3°C`、`TMIN=-18.6--28.9°C` 的符号异常；原始 `my_data/T2.xls` 的 FQA2018 记录也保留相同负号，且日平均温度与 `TMAX`、`abs(TMIN)` 一致，因此不是 PPO 或管理情景特有现象。
- 仅在隔离副本中按固定列替换这 15 行的 `TMIN` 为绝对值；没有修改原始 `.WTH`、`.MZX`、土壤或品种文件。修正清单和 SHA256 见 `benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json`。
- 诊断过程中的一次初版副本曾用空格重排整行，触发 DSSAT 固定列读取的假 precipitation error；该副本未用于结论，最终版本仅替换 TMIN 固定列并通过四情景复核。
- 原始四情景均 `HWAM=0`、DAP51 异常终止，并有 2018 共享的 `slowed grain filling`；修正后四情景均正常到 DAP92，产量为 `null=6142.1`、`recorded=7391.5`、`dssat_auto=8278.4`、`official=8281.7 kg/ha`，不再出现 `slowed grain filling` 或 `precipitation data error`。

## Corrected-weather PPO replay

- 仅加载已有 FQA seed0 PPO 模型，未训练、未改变奖励或动作空间；重放 checkpoint `25K/50K/75K/100K`，输出在 `benchmark_results/088_00_fq2018_input_quality_correction/ppo_replay_corrected2018_rerun2/`。
- corrected FQ2018 PPO 产量分别为 `8301.0/8310.0/8307.0/8307.0 kg/ha`；四个 checkpoint 均 DAP92、无天气错误。
- 100K corrected PPO：`yield=8307.0 kg/ha`、`WP_ET=2.31 kg/m³`、`PFP_N=34.6 kg/kg`、`I=210 mm`、`N=240 kg/ha`。
- 与 corrected native baselines 比较：100K PPO 的产量略高于 `dssat_auto=8278.4` 和 `official=8281.7`，但 `WP_ET` 低于 recorded/official，`PFP_N` 低于 recorded；结论仍为指标与情景依赖，不宣称普遍优越。
- 原 051_00 的 FQ2018=0 endpoint 是损坏天气下的旧记录，不能作为 corrected replay 的 endpoint oracle；因此 corrected replay 单独记录，不覆盖旧结果。
