# 093_00 FQ 输入链路与 checkpoint 塌缩诊断记录

## 范围

- 只读回放已有 FQ seed=0 PPO checkpoint；无训练、无 external-N、无天气预报。
- 2018 原始天气与 088 修正天气各回放 25K/50K/75K/100K。

## 既有 checkpoint 塌缩汇总

|   checkpoint_step |   validation_years |   cross_year_distinct_signatures |   union_positive_action_pair_count |   mean_positive_action_entropy_bits |   mean_all_action_entropy_bits |   mean_total_irrigation_mm |   mean_total_n_kg_ha |   mean_positive_action_rows_after_dap1 | all_grid_pass   |
|------------------:|-------------------:|---------------------------------:|-----------------------------------:|------------------------------------:|-------------------------------:|---------------------------:|---------------------:|---------------------------------------:|:----------------|
|             25000 |                 10 |                                2 |                                  5 |                            1.15433  |                       0.708739 |                        219 |                  240 |                                   12.5 | True            |
|             50000 |                 10 |                                1 |                                  4 |                            1.31873  |                       0.733975 |                        219 |                  240 |                                   12.6 | True            |
|             75000 |                 10 |                                1 |                                  4 |                            1.20872  |                       0.793836 |                        219 |                  240 |                                   14.6 | True            |
|            100000 |                 10 |                                1 |                                  3 |                            0.923911 |                       0.717093 |                        219 |                  240 |                                   13.6 | True            |

25K 的第二个 signature 只出现在 2019 一个年份；因此虽然 distinct signature=2，但没有形成至少两个年份的稳定跨年适应性。

## 2018 输入对照回放

|   checkpoint_step | input_label   |   final_grain_yield_kg_ha |   total_irrigation_mm |   total_n_kg_ha | action_signature                  | snapshot_path                                                                              |
|------------------:|:--------------|--------------------------:|----------------------:|----------------:|:----------------------------------|:-------------------------------------------------------------------------------------------|
|             25000 | original2018  |                         0 |                   180 |             240 | I0/N40; I15/N0; I15/N120; I45/N80 | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/original2018/ckpt25000   |
|             25000 | corrected2018 |                      8301 |                   210 |             240 | I0/N40; I15/N0; I15/N120; I45/N80 | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/corrected2018/ckpt25000  |
|             50000 | original2018  |                         0 |                   180 |             240 | I0/N40; I15/N0; I30/N80; I45/N80  | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/original2018/ckpt50000   |
|             50000 | corrected2018 |                      8310 |                   210 |             240 | I0/N40; I15/N0; I30/N80; I45/N80  | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/corrected2018/ckpt50000  |
|             75000 | original2018  |                         0 |                   180 |             240 | I0/N40; I0/N80; I15/N0; I45/N80   | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/original2018/ckpt75000   |
|             75000 | corrected2018 |                      8307 |                   210 |             240 | I0/N40; I0/N80; I15/N0; I45/N80   | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/corrected2018/ckpt75000  |
|            100000 | original2018  |                         0 |                   180 |             240 | I0/N80; I15/N0; I45/N80           | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/original2018/ckpt100000  |
|            100000 | corrected2018 |                      8307 |                   210 |             240 | I0/N80; I15/N0; I45/N80           | benchmark_results/093_00_fq_input_checkpoint_diagnostic/snapshots/corrected2018/ckpt100000 |

## 判定边界

- corrected 2018 是否恢复产量：`True`。
- 是否存在跨年 signature>1 的已有 checkpoint：`True`。
- 是否存在至少两个年份采用不同 signature 的 checkpoint：`False`。
- 后续 checkpoint replay 是否允许：`False`。
- WP_ET 未由本诊断直接计算，不作推断。
