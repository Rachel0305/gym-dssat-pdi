# LC-E2 seed1 与 matched no-forecast seed1 5K WP_ET/PFP-N 对照

- 站点：LCA/LC，lowIC；验证年 2014–2023。
- 两策略均为 5000-step checkpoint；E2 使用 rolling-7d 天气特征，无预报 control 保留相同 dual-branch 结构但天气分支全为 0。
- reward、动作网格、安全约束和 DSSAT 输入保持一致。

## 策略汇总

| policy   |   years |   mean_yield |   mean_etcp_mm |   mean_WP_ET |   mean_PFP_N |   total_yield |   total_n |   total_etcp_mm |   weighted_WP_ET |   weighted_PFP_N |
|:---------|--------:|-------------:|---------------:|-------------:|-------------:|--------------:|----------:|----------------:|-----------------:|-----------------:|
| e2_s1    |      10 |      8789.5  |         330.71 |        2.638 |        36.62 |       87895   |      2400 |          3307.1 |           2.6578 |          36.6229 |
| nof_s1   |      10 |      9171.28 |         335.96 |        2.73  |        38.21 |       91712.8 |      2400 |          3359.6 |           2.7299 |          38.2137 |

## 同 seed 配对差值（E2 - no-forecast）

|   seed |   years |   mean_yield_delta |   mean_WP_ET_delta |   mean_PFP_N_delta |   yield_win_years |   WP_ET_win_years |   PFP_N_win_years |   weighted_forecast_WP_ET |   weighted_noforecast_WP_ET |
|-------:|--------:|-------------------:|-------------------:|-------------------:|------------------:|------------------:|------------------:|--------------------------:|----------------------------:|
|      1 |      10 |           -381.779 |             -0.092 |              -1.59 |                 2 |                 3 |                 1 |                    2.6578 |                      2.7299 |

## 相对四基线逐年最高值

| policy   | metric            |   years |   strict_wins_vs_four_baseline_max |   mean_gap |
|:---------|:------------------|--------:|-----------------------------------:|-----------:|
| e2_s1    | grain_yield_kg_ha |      10 |                                  6 |    152.588 |
| e2_s1    | WP_ET_kg_m3       |      10 |                                  3 |     -0.049 |
| e2_s1    | PFP_N_kg_kg       |      10 |                                  8 |      1.92  |
| nof_s1   | grain_yield_kg_ha |      10 |                                  6 |    534.366 |
| nof_s1   | WP_ET_kg_m3       |      10 |                                  5 |      0.043 |
| nof_s1   | PFP_N_kg_kg       |      10 |                                 10 |      3.51  |

## 边界

这是 seed1 的同 checkpoint 配对回放；它用于检验天气信号的增量价值，不等于真实预报误差评估。
