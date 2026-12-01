# 178 HL/YC/FQ transfer WP_ET replay

- 本轮只读串行回放冻结 checkpoint，不训练，不覆盖原始结果。
- FQ：2K/5K forecast 与 no-forecast；YC：2K forecast 与 no-forecast。
- WP_ET = YPEM × 0.1；若 YPEM 不可用，则用 HWAM / (ETCP × 10)，ETCP 单位为 mm。

## policy summary

| station   | site   | policy            |   checkpoint_step |   years |   mean_yield |   mean_etcp_mm |   mean_WP_ET |   total_yield |   total_etcp_mm |   mean_PFP_N |   total_n |   weighted_WP_ET |   weighted_PFP_N |
|:----------|:-------|:------------------|------------------:|--------:|-------------:|---------------:|-------------:|--------------:|----------------:|-------------:|----------:|-----------------:|-----------------:|
| HLA       | HL     | hla_forecast_5k   |              5000 |      10 |      6796.66 |         457.56 |        1.484 |       67966.6 |          4575.6 |        28.31 |      2400 |           1.4854 |          28.3194 |
| HLA       | HL     | hla_noforecast_5k |              5000 |      10 |      6833.42 |         474.36 |        1.44  |       68334.2 |          4743.6 |        28.48 |      2400 |           1.4406 |          28.4726 |
| YCA       | YC     | yca_forecast_5k   |              5000 |      10 |      3290.88 |         291.9  |        1.14  |       32908.8 |          2919   |       nan    |         0 |           1.1274 |         nan      |
| YCA       | YC     | yca_noforecast_5k |              5000 |      10 |      6721.46 |         335.55 |        1.953 |       67214.6 |          3355.5 |        27.99 |      2400 |           2.0031 |          28.0061 |

## paired deltas

无配对结果。

- 逐年明细：`benchmark_results/190_weather_wp_et_missing_replay/178_wp_et_replay_by_policy_year.csv`
- 配对逐年差值：`benchmark_results/190_weather_wp_et_missing_replay/178_wp_et_paired_delta_by_year.csv`
