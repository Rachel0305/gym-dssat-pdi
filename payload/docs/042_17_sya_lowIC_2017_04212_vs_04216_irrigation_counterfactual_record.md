# 042_17 SYA lowIC 2017：042_12 vs 042_16 灌溉差异反事实审计记录

## 任务性质

- 不训练 PPO，不改 reward，不改输入数据。
- 只把 042_12 和 042_16 的 2017 固定动作 schedule 拿出来做 DSSAT 反事实重放。
- 目的：定位 042_16 改善 2017 的原因到底主要来自灌溉、施氮，还是两者共同作用。

## 动作计划

| branch | planned_total_irrigation | planned_total_n | irrigation_events | nitrogen_events | action_sequence |
| --- | --- | --- | --- | --- | --- |
| baseline_04212_full | 225.0 | 240.0 | 5 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP63 I45/N0; DAP64 I0/N80; DAP70 I45/N0; DAP71 I0/N80; DAP77 I45/N0; DAP91 I45/N0 |
| candidate_04216_full | 240.0 | 240.0 | 7 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_irrigation_04212_nitrogen | 240.0 | 240.0 | 7 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP9 I30/N0; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP64 I0/N80; DAP71 I0/N80; DAP91 I30/N0; DAP98 I30/N0 |
| 04212_irrigation_04216_nitrogen | 225.0 | 240.0 | 5 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP15 I0/N80; DAP63 I45/N0; DAP70 I45/N0; DAP77 I45/N0; DAP91 I45/N0 |
| 04216_without_I_DAP1 | 195.0 | 240.0 | 6 | 3 | DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_I_DAP9 | 210.0 | 240.0 | 6 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_I_DAP31 | 210.0 | 240.0 | 6 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_I_DAP38 | 195.0 | 240.0 | 6 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_I_DAP61 | 210.0 | 240.0 | 6 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_I_DAP91 | 210.0 | 240.0 | 6 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP98 I30/N0 |
| 04216_without_I_DAP98 | 210.0 | 240.0 | 6 | 3 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0 |
| 04216_without_N_DAP2 | 240.0 | 160.0 | 7 | 2 | DAP1 I45/N0; DAP8 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_N_DAP8 | 240.0 | 160.0 | 7 | 2 | DAP1 I45/N0; DAP2 I0/N80; DAP9 I30/N0; DAP15 I0/N80; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |
| 04216_without_N_DAP15 | 240.0 | 160.0 | 7 | 2 | DAP1 I45/N0; DAP2 I0/N80; DAP8 I0/N80; DAP9 I30/N0; DAP31 I30/N0; DAP38 I45/N0; DAP61 I30/N0; DAP91 I30/N0; DAP98 I30/N0 |

## 反事实结果

| branch | grain_yield_kg_ha | actual_irrigation_mm | actual_nitrogen_kg_ha | WP_ET_kg_m3 | PFP_N_kg_kg | swfac_days_gt_0p05 | nstres_days_gt_0p05 | delta_yield_vs_04212 | delta_yield_vs_04216 | delta_swfac_days_gt_0p05_vs_04212 | delta_swfac_days_gt_0p05_vs_04216 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_04212_full | 8916.944 | 225.0 | 240.0 | 2.55 | 37.2 | 17 | 0 | 0.0 | -1149.411 | 0 | 8 |
| candidate_04216_full | 10066.355 | 240.0 | 240.0 | 2.39 | 41.9 | 9 | 0 | 1149.411 | 0.0 | -8 | 0 |
| 04216_irrigation_04212_nitrogen | 10075.1868 | 240.0 | 240.0 | 2.39 | 42.0 | 9 | 0 | 1158.2428 | 8.8318 | -8 | 0 |
| 04212_irrigation_04216_nitrogen | 8903.2764 | 225.0 | 240.0 | 2.54 | 37.1 | 17 | 0 | -13.6676 | -1163.0786 | 0 | 8 |
| 04216_without_I_DAP1 | 8223.1976 | 195.0 | 240.0 | 2.07 | 34.3 | 13 | 0 | -693.7463 | -1843.1573 | -4 | 4 |
| 04216_without_I_DAP9 | 9654.1022 | 210.0 | 240.0 | 2.45 | 40.2 | 12 | 0 | 737.1582 | -412.2528 | -5 | 3 |
| 04216_without_I_DAP31 | 8941.2036 | 210.0 | 240.0 | 2.27 | 37.3 | 17 | 0 | 24.2596 | -1125.1514 | 0 | 8 |
| 04216_without_I_DAP38 | 8204.527 | 195.0 | 240.0 | 2.17 | 34.2 | 20 | 0 | -712.417 | -1861.828 | 3 | 11 |
| 04216_without_I_DAP61 | 8448.3386 | 210.0 | 240.0 | 2.15 | 35.2 | 16 | 0 | -468.6053 | -1618.0164 | -1 | 7 |
| 04216_without_I_DAP91 | 8300.9875 | 210.0 | 240.0 | 2.1 | 34.6 | 17 | 0 | -615.9564 | -1765.3674 | 0 | 8 |
| 04216_without_I_DAP98 | 8257.9272 | 210.0 | 240.0 | 2.09 | 34.4 | 18 | 0 | -659.0167 | -1808.4277 | 1 | 9 |
| 04216_without_N_DAP2 | 9176.1719 | 240.0 | 160.0 | 2.18 | 57.3 | 9 | 18 | 259.2279 | -890.1831 | -8 | 0 |
| 04216_without_N_DAP8 | 9175.3223 | 240.0 | 160.0 | 2.18 | 57.3 | 9 | 19 | 258.3783 | -891.0327 | -8 | 0 |
| 04216_without_N_DAP15 | 9174.6289 | 240.0 | 160.0 | 2.18 | 57.3 | 9 | 19 | 257.6849 | -891.7261 | -8 | 0 |

## 初步判读

- 只替换灌溉分支相对 042_12 的产量变化：1158.24 kg/ha。
- 只替换施氮分支相对 042_12 的产量变化：-13.67 kg/ha。
- 完整 042_16 相对 042_12 的产量变化：1149.41 kg/ha。

## 边界

- 本任务只解释 2017 年机制，不自动推广到所有年份。
- 若要把发现写进下一轮训练约束或 reward，必须另开任务预注册。
