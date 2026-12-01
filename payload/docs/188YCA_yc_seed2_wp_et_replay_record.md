# 178 HL/YC/FQ transfer WP_ET replay

- 本轮只读串行回放冻结 checkpoint，不训练，不覆盖原始结果。
- FQ：2K/5K forecast 与 no-forecast；YC：2K forecast 与 no-forecast。
- WP_ET = YPEM × 0.1；若 YPEM 不可用，则用 HWAM / (ETCP × 10)，ETCP 单位为 mm。

## policy summary

| station   | site   | policy                  |   checkpoint_step |   years |   mean_yield |   mean_etcp_mm |   mean_WP_ET |   total_yield |   total_etcp_mm |   mean_PFP_N |   total_n |   weighted_WP_ET |   weighted_PFP_N |
|:----------|:-------|:------------------------|------------------:|--------:|-------------:|---------------:|-------------:|--------------:|----------------:|-------------:|----------:|-----------------:|-----------------:|
| YCA       | YC     | yca_forecast_2k_seed2   |              2000 |      10 |      8202.75 |         368.9  |        2.222 |       82027.5 |          3689   |        34.18 |      2400 |           2.2236 |          34.1781 |
| YCA       | YC     | yca_noforecast_2k_seed2 |              2000 |      10 |      8197.11 |         371.72 |        2.202 |       81971.1 |          3717.2 |        34.16 |      2400 |           2.2052 |          34.1546 |

## paired deltas

| station   |   checkpoint_step |   years |   mean_yield_delta |   mean_WP_ET_delta |   mean_PFP_N_delta |   WP_ET_win_years |   yield_win_years |
|:----------|------------------:|--------:|-------------------:|-------------------:|-------------------:|------------------:|------------------:|
| YCA       |              2000 |      10 |             5.6484 |               0.02 |               0.02 |                 7 |                 8 |

- 逐年明细：`benchmark_results/188YCA_yc_seed2_wp_et_replay/178_wp_et_replay_by_policy_year.csv`
- 配对逐年差值：`benchmark_results/188YCA_yc_seed2_wp_et_replay/178_wp_et_paired_delta_by_year.csv`
