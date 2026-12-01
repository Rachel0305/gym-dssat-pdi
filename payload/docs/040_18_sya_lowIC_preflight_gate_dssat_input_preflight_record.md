# 040_18_sya_lowIC_preflight_gate DSSAT 输入预检查记录

- 输入根目录：`DSSAT_auto_validation\multisite_new_cultivar_inputs_013_lowIC_manual`
- 站点：`SYA`
- 预期 IRRIG：`L`
- 预期 FERTI：`L`
- 是否通过：`False`
- 问题数：`5`

## 输出

- 输入 manifest：`benchmark_results\000_dssat_input_preflight_gate\040_18_sya_lowIC_preflight_gate\tables\input_manifest.csv`
- IC/管理模式检查：`benchmark_results\000_dssat_input_preflight_gate\040_18_sya_lowIC_preflight_gate\tables\mzx_ic_management_checks.csv`
- 问题清单：`benchmark_results\000_dssat_input_preflight_gate\040_18_sya_lowIC_preflight_gate\tables\preflight_issues.csv`
- manifest 对比：`benchmark_results\000_dssat_input_preflight_gate\040_18_sya_lowIC_preflight_gate\tables\manifest_compare.csv`
- JSON 摘要：`benchmark_results\000_dssat_input_preflight_gate\040_18_sya_lowIC_preflight_gate\preflight_result.json`

## 问题

- SYA: CNSY1201(1).MZX IRRIG=R expected L
- SYA: CNSY1201(1).MZX FERTI=R expected L
- SYA: CNSY1201(1).MZX treatment 2 IC=0 not enabled or missing IC block
- SYA: CNSY1201.MZX IRRIG=R expected L
- SYA: CNSY1201.MZX FERTI=R expected L
