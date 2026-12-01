# 042_09 SYA lowIC teacher action observation learnability audit

## 结论

- 分支：`C_current_observation_teacher_labels_not_reliably_learnable`
- 解释：当前 observation + teacher 标签不足以可靠学习跨年动作差异，不建议继续单纯调 PPO/BC。
- next_step_allowed：`false`

## 数据概况

- 总样本：1398
- 年份数：10
- no-op 样本：1325
- 非零动作样本：73
- 非零动作比例：0.0522

## 可学习性指标

- 二分类 leave-one-year-out 平均 balanced accuracy：0.6708078254787466
- 二分类 dummy baseline 平均 balanced accuracy：0.5
- 非零动作多分类 leave-one-year-out 平均 macro-F1：0.2249206349206349
- 非零动作多分类 dummy baseline 平均 macro-F1：0.08671652421652422
- 多分类 macro-F1 增益：0.1382041107041107
- 非零动作 DAP 冲突数：6
- 非零动作 DAP 冲突比例：0.3529

## 动作分布

|   teacher_action_index |   samples |       share |
|-----------------------:|----------:|------------:|
|                      0 |      1325 | 0.947783    |
|                      1 |        16 | 0.0114449   |
|                      2 |         3 | 0.00214592  |
|                      3 |        20 | 0.0143062   |
|                      6 |        27 | 0.0193133   |
|                      7 |         6 | 0.00429185  |
|                      8 |         1 | 0.000715308 |

## 年份剖面

|   year |   rows |   nonzero_rows |   unique_actions |   unique_nonzero_actions |   nonzero_rate |
|-------:|-------:|---------------:|-----------------:|-------------------------:|---------------:|
|   2014 |    152 |              9 |                4 |                        3 |      0.0592105 |
|   2015 |    141 |              6 |                5 |                        4 |      0.0425532 |
|   2016 |    141 |              6 |                4 |                        3 |      0.0425532 |
|   2017 |    139 |              9 |                4 |                        3 |      0.0647482 |
|   2018 |    129 |              8 |                5 |                        4 |      0.0620155 |
|   2019 |    140 |              7 |                5 |                        4 |      0.05      |
|   2020 |    138 |              8 |                5 |                        4 |      0.057971  |
|   2021 |    138 |              7 |                4 |                        3 |      0.0507246 |
|   2022 |    142 |              6 |                5 |                        4 |      0.0422535 |
|   2023 |    138 |              7 |                5 |                        4 |      0.0507246 |

## 输出文件

- action_counts: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_action_counts.csv`
- by_year_profile: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_by_year_profile.csv`
- mask_counts: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_mask_counts.csv`
- feature_summary: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_feature_summary.csv`
- binary_loso: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_binary_nonzero_loso.csv`
- nonzero_multiclass_loso: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_nonzero_action_multiclass_loso.csv`
- dap_conflicts: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_nonzero_action_dap_conflicts.csv`
- feature_action_association: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/tables/042_09_feature_nonzero_action_association.csv`
- record_md: `docs/042_09_sya_lowIC_teacher_action_observation_learnability_audit_record.md`
- result_json: `benchmark_results/042_09_sya_lowIC_teacher_action_observation_learnability_audit/042_09_result.json`
