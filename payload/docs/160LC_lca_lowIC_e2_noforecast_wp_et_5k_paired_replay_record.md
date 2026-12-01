# LC-E2 与 matched no-forecast 5K WP_ET 对照

- 站点：LCA/LC，lowIC，验证年 2014–2023。
- 两个策略均为 seed0、5000-step checkpoint；E2 使用 12 个 rolling-7d 天气特征，无预报 control 保留相同 dual-branch 结构但天气分支全为 0。
- reward、动作网格、mask、安全约束和 DSSAT 输入保持一致。

## 策略汇总

| policy   |   years |   mean_yield |   mean_etcp_mm |   mean_WP_ET |   mean_PFP_N |   total_yield |   total_n |   total_etcp_mm |   weighted_WP_ET |   weighted_PFP_N |
|:---------|--------:|-------------:|---------------:|-------------:|-------------:|--------------:|----------:|----------------:|-----------------:|-----------------:|
| e2_s0    |      10 |      8883.44 |         334.27 |        2.647 |        44.42 |       88834.4 |      2000 |          3342.7 |           2.6576 |          44.4172 |
| nof_s0   |      10 |      8881.77 |         334.27 |        2.647 |        37    |       88817.7 |      2400 |          3342.7 |           2.6571 |          37.0074 |

## 同 seed 配对差值（E2 - no-forecast）

|   seed |   years |   mean_yield_delta |   mean_WP_ET_delta |   mean_PFP_N_delta |   yield_win_years |   WP_ET_win_years |   weighted_forecast_WP_ET |   weighted_noforecast_WP_ET |
|-------:|--------:|-------------------:|-------------------:|-------------------:|------------------:|------------------:|--------------------------:|----------------------------:|
|      0 |      10 |             1.6635 |                 -0 |               7.42 |                 6 |                 1 |                    2.6576 |                      2.6571 |

## 相对四基线逐年最高值

| metric            |   years |   strict_wins_vs_four_baseline_max |   mean_gap |
|:------------------|--------:|-----------------------------------:|-----------:|
| grain_yield_kg_ha |      10 |                                  6 |    246.522 |
| WP_ET_kg_m3       |      10 |                                  3 |     -0.04  |
| PFP_N_kg_kg       |      10 |                                 10 |      9.72  |

## 解释边界

这是同 checkpoint 的 LC 配对对照，不等于多 seed 稳定性，也不等于真实预报误差评估。
