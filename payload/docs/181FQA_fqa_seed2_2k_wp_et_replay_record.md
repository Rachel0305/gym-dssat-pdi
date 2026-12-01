# 181 FQ seed2 2K WP_ET replay

- 本轮只读串行回放 FQ seed2 forecast/no-forecast 的 2K checkpoint，共 20 个年度组合；没有重新训练。
- 与 FQ seed1 2K 配对结果合并检查跨 seed 稳定性。
- WP_ET = YPEM × 0.1；若 YPEM 不可用，则用 HWAM / (ETCP × 10)。

## seed1/seed2 paired stability

| station   |   checkpoint_step |   seed |   years |   mean_yield_delta |   mean_WP_ET_delta |   mean_PFP_N_delta |   WP_ET_win_years |   yield_win_years |
|:----------|------------------:|-------:|--------:|-------------------:|-------------------:|-------------------:|------------------:|------------------:|
| FQA       |              2000 |      1 |      10 |            37.0338 |              0.092 |             0.1889 |                 8 |                 8 |
| FQA       |              2000 |      2 |      10 |           -36.05   |              0.194 |            -0.1444 |                 9 |                 5 |

- 逐年 delta：`benchmark_results/181FQA_fqa_seed2_2k_wp_et_replay/181FQA_seed1_seed2_wp_et_delta_by_year.csv`。
- 汇总：`benchmark_results/181FQA_fqa_seed2_2k_wp_et_replay/181FQA_seed1_seed2_wp_et_stability_summary.csv`。
