# LC-E2 seed0/seed1 5K 产量、WP_ET、PFP-N 比较

- 两个 E2 checkpoint 均为只读 10 年回放，不重新训练。
- 四基线为 LC lowIC 053_02；无预报对照目前只有 matched seed0，未把它误标为 seed1。
- WP_ET = grain yield / (10 × ETCP)；PFP-N = grain yield / total N。

## E2 与无预报 seed0 汇总

| policy   |   seed |   years |   mean_yield |   mean_irrigation |   mean_n |   mean_ETCP |   mean_WP_ET |   mean_PFP_N |   total_yield |   total_n |   total_ETCP |   weighted_WP_ET |   weighted_PFP_N |
|:---------|-------:|--------:|-------------:|------------------:|---------:|------------:|-------------:|-------------:|--------------:|----------:|-------------:|-----------------:|-----------------:|
| e2_s0    |      0 |      10 |      8883.44 |               204 |      200 |      334.27 |        2.647 |        44.42 |       88834.4 |      2000 |       3342.7 |           2.6576 |          44.4172 |
| nof_s0   |      0 |      10 |      8881.77 |               204 |      240 |      334.27 |        2.647 |        37    |       88817.7 |      2400 |       3342.7 |           2.6571 |          37.0074 |

## 两个 seed 的相对四基线最高值

| policy   | metric            |   years |   strict_wins_vs_four_baseline_max |   mean_gap |
|:---------|:------------------|--------:|-----------------------------------:|-----------:|
| e2_s0    | grain_yield_kg_ha |      10 |                                  6 |    246.522 |
| e2_s0    | WP_ET_kg_m3       |      10 |                                  3 |     -0.04  |
| e2_s0    | PFP_N_kg_kg       |      10 |                                 10 |      9.72  |
| e2_s1    | grain_yield_kg_ha |      10 |                                  6 |    152.588 |
| e2_s1    | WP_ET_kg_m3       |      10 |                                  3 |     -0.049 |
| e2_s1    | PFP_N_kg_kg       |      10 |                                  8 |      1.92  |

## seed1 - seed0

| metric            |   mean_seed1_minus_seed0 |   seed1_win_years |   seed0_win_years |
|:------------------|-------------------------:|------------------:|------------------:|
| grain_yield_kg_ha |                 -93.9341 |                 3 |                 6 |
| WP_ET_kg_m3       |                  -0.009  |                 4 |                 5 |
| PFP_N_kg_kg       |                  -7.8    |                 0 |                10 |

## 解释边界

相对四基线的胜出不等于天气预报的因果收益；要做 seed1 的严格天气信号因果对照，还需另跑 matched seed1 no-forecast control。
