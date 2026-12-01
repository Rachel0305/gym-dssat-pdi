# HL / YC / FQ SY 天气预报框架迁移验证

- seed=1；每站点 forecast 与 matched no-forecast 使用同一 reward、动作网格、安全约束和训练/验证年份。
- 基础观测维度按站点原始 046_02 接口适配：HLA=24、YCA=22、FQA=23；天气分支固定为 12 维。
- 2K/5K 均为独立训练 checkpoint；WP_ET 需要额外 DSSAT Summary.OUT 回放，本表先报告产量、灌溉、施氮、PFP-N 和动作多样性。

## 汇总

| site   | policy     |   checkpoint_step |   years |   mean_yield |   mean_irrigation |   mean_n |   mean_PFP_N |   action_sequence_count |   positive_action_rows |
|:-------|:-----------|------------------:|--------:|-------------:|------------------:|---------:|-------------:|------------------------:|-----------------------:|
| HLA    | forecast   |              2000 |      10 |      6792.16 |             240   |      240 |       28.301 |                       2 |                     10 |
| HLA    | noforecast |              2000 |      10 |      6834.78 |             240   |      240 |       28.478 |                       2 |                     10 |
| HLA    | forecast   |              5000 |      10 |      6796.66 |             240   |      240 |       28.319 |                       8 |                     10 |
| HLA    | noforecast |              5000 |      10 |      6833.42 |             240   |      240 |       28.473 |                       3 |                     10 |
| YCA    | forecast   |              2000 |      10 |      6464.84 |              81   |      216 |       29.386 |                       8 |                     10 |
| YCA    | noforecast |              2000 |      10 |      5616.96 |              30   |      240 |       23.404 |                       1 |                     10 |
| YCA    | forecast   |              5000 |      10 |      3290.88 |               0   |        0 |      nan     |                       1 |                      0 |
| YCA    | noforecast |              5000 |      10 |      6721.46 |              70.5 |      240 |       28.006 |                       2 |                     10 |
| FQA    | forecast   |              2000 |      10 |      7310.52 |             216   |      240 |       30.461 |                       9 |                     10 |
| FQA    | noforecast |              2000 |      10 |      7273.49 |             219   |      240 |       30.306 |                       4 |                     10 |
| FQA    | forecast   |              5000 |      10 |      7222.99 |             229.5 |      240 |       30.096 |                      10 |                     10 |
| FQA    | noforecast |              5000 |      10 |      7215.78 |              81   |      240 |       30.066 |                       2 |                     10 |

## forecast - no-forecast

| site   |   checkpoint_step |   yield_forecast_minus_noforecast |   irrigation_forecast_minus_noforecast |   PFP_N_forecast_minus_noforecast |   yield_win_years |
|:-------|------------------:|----------------------------------:|---------------------------------------:|----------------------------------:|------------------:|
| HLA    |              2000 |                           -42.613 |                                    0   |                            -0.178 |                 1 |
| HLA    |              5000 |                           -36.76  |                                    0   |                            -0.153 |                 0 |
| YCA    |              2000 |                           847.877 |                                   51   |                             5.982 |                 7 |
| YCA    |              5000 |                         -3430.58  |                                  -70.5 |                           nan     |                 1 |
| FQA    |              2000 |                            37.034 |                                   -3   |                             0.154 |                 8 |
| FQA    |              5000 |                             7.209 |                                  148.5 |                             0.03  |                 4 |

## 初步解释

- HLA：forecast 在 2K/5K 均略低于无预报。
- YC：forecast 在 2K 有明显产量/PFP-N优势，但 5K 变为全零动作并触发正式 gate 失败，属于训练坍缩，不能作为成功结果。
- FQ：forecast 在 2K/5K 均略高于无预报，但优势很小，需 WP_ET 回放和独立 seed 才能确认。

## 边界

本报告验证的是 SY 天气编码在三个站点的迁移潜力，不代表真实天气预报误差，也不证明跨 seed 稳定性。
