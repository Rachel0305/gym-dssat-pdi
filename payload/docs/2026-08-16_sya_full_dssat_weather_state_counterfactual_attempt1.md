# 137_00 SY full-DSSAT 天气状态反事实：第一次启动失败记录

- 第一次实际启动在创建第一个 DSSAT 环境前停止，原因是紧凑实验 manifest 没有重复 126_00 的 `forecast_features` 合同，触发 `KeyError: 'forecast_features'`。
- 修正后第一次重跑虽然进入 DSSAT，但 WTH 改写器将四个固定宽度 6 字符天气字段写成 7 字符，导致 RAIN 列错位；半雨和双雨轨迹出现相同异常终点（2017 DAP185、产量约 526 kg/ha）。
- 该目录 `benchmark_results/137_00_sya_full_dssat_weather_state_counterfactual_rerun1` 仅作为失败 provenance，不能用于科学结论。
- 修正为 DSSAT 原始 `DATE=7 + SRAD/TMAX/TMIN/RAIN=6` 固定列后，使用新目录 `..._rerun2` 完成有效实验。
