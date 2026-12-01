# 178 HL/YC/FQ transfer WP_ET replay

- 本轮只读串行回放冻结 checkpoint，不训练，不覆盖原始结果。
- FQ：2K/5K forecast 与 no-forecast；YC：2K forecast 与 no-forecast。
- WP_ET = YPEM × 0.1；若 YPEM 不可用，则用 HWAM / (ETCP × 10)，ETCP 单位为 mm。

## policy summary

| station   | site   | policy                  |   checkpoint_step |   years |   mean_yield |   mean_etcp_mm |   mean_WP_ET |   total_yield |   total_etcp_mm |   mean_PFP_N |   total_n |   weighted_WP_ET |   weighted_PFP_N |
|:----------|:-------|:------------------------|------------------:|--------:|-------------:|---------------:|-------------:|--------------:|----------------:|-------------:|----------:|-----------------:|-----------------:|
| FQA       | FQ     | fqa_forecast_seed2_2k   |              2000 |      10 |      7262.7  |         325.64 |        2.145 |       72627   |          3256.4 |      33.6333 |      2400 |           2.2303 |          30.2612 |
| FQA       | FQ     | fqa_noforecast_seed2_2k |              2000 |      10 |      7298.75 |         361.65 |        1.951 |       72987.5 |          3616.5 |      33.7778 |      2400 |           2.0182 |          30.4115 |

## paired deltas

| station   |   checkpoint_step |   years |   mean_yield_delta |   mean_WP_ET_delta |   mean_PFP_N_delta |   WP_ET_win_years |   yield_win_years |
|:----------|------------------:|--------:|-------------------:|-------------------:|-------------------:|------------------:|------------------:|
| FQA       |              2000 |      10 |             -36.05 |              0.194 |            -0.1444 |                 9 |                 5 |

- 逐年明细：`benchmark_results/181FQA_fqa_seed2_2k_wp_et_replay/178_wp_et_replay_by_policy_year.csv`
- 配对逐年差值：`benchmark_results/181FQA_fqa_seed2_2k_wp_et_replay/178_wp_et_paired_delta_by_year.csv`
