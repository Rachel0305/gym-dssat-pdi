# 040_23 SYA lowIC PPO snapshot 与 WP_ET 指标补全记录

## 结论边界

- 本任务只加载 040_20 已有 PPO checkpoint 冻结重评估，没有重新训练。
- 目的只是补齐 DSSAT `Summary.OUT`、`ETCP`、`WP_ET`，并和 040_21 四基线同源比较。

- 耗时：40.6 秒

## checkpoint 均值

| checkpoint_step | n | mean_yield | mean_irrigation | mean_n | mean_WP_ET | mean_PFP_N | mean_gap_yield_vs_expert | mean_gap_WP_ET_vs_expert | mean_gap_PFP_N_vs_expert | any_metric_win_four_count | max_swfac | max_nstres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100000 | 10 | 7794.672 | 150.0 | 240.0 | 1.751 | 32.48 | -2278.7901 | -0.378 | -1.44 | 6 | 1.0 | 0.017 |

## 年度结果

| year | checkpoint_step | final_grnwt | total_irrigation | total_n | WP_ET_kg_m3 | PFP_N_kg_kg | gap_yield_vs_expert | gap_WP_ET_vs_expert | gap_PFP_N_vs_expert | any_metric_win_four | max_swfac | max_nstres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014 | 100000 | 5192.2095 | 150.0 | 240.0 | 1.26 | 21.6 | -5648.1372 | -0.89 | -14.9 | False | 0.9985 | 0.0122 |
| 2015 | 100000 | 5801.3562 | 150.0 | 240.0 | 1.25 | 24.2 | -5056.5112 | -1.02 | -12.4 | False | 0.7309 | 0.0122 |
| 2016 | 100000 | 7974.0692 | 150.0 | 240.0 | 1.65 | 33.2 | 102.2906 | 0.02 | 6.7 | True | 0.0 | 0.0152 |
| 2017 | 100000 | 4906.5976 | 150.0 | 240.0 | 1.46 | 20.4 | -5989.44 | -0.99 | -16.3 | False | 1.0 | 0.0144 |
| 2018 | 100000 | 7986.5717 | 150.0 | 240.0 | 1.8 | 33.3 | -107.6044 | 0.0 | 6.0 | True | 0.6332 | 0.017 |
| 2019 | 100000 | 8535.3772 | 150.0 | 240.0 | 1.81 | 35.6 | -1829.1565 | -0.31 | 0.7 | True | 0.87 | 0.013 |
| 2020 | 100000 | 7008.2666 | 150.0 | 240.0 | 1.68 | 29.2 | -2862.4261 | -0.42 | -4.0 | False | 0.9116 | 0.0162 |
| 2021 | 100000 | 10319.3542 | 150.0 | 240.0 | 2.26 | 43.0 | 239.3793 | 0.12 | 9.1 | True | 0.0 | 0.0136 |
| 2022 | 100000 | 10766.8811 | 150.0 | 240.0 | 2.31 | 44.9 | -155.5676 | -0.05 | 8.1 | True | 0.0 | 0.0122 |
| 2023 | 100000 | 9456.037 | 150.0 | 240.0 | 2.03 | 39.4 | -1480.7281 | -0.24 | 2.6 | True | 0.7589 | 0.016 |

## 输出文件

- 补全 summary：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/evaluation/040_23_ppo_metric_completed_summary.csv`
- checkpoint 汇总：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/evaluation/040_23_ppo_metric_completed_by_checkpoint.csv`
- daily 输出目录：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/daily_outputs/SYA`
- snapshot 输出目录：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/snapshots/SYA`
