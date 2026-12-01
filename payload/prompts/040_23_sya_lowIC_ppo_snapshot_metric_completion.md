# 040_23 SYA lowIC PPO snapshot 与 WP_ET 指标补全任务书

## 本任务回答的问题

040_20 的 PPO 结果只有 daily CSV 和模型文件，没有保存 DSSAT `Summary.OUT` 快照，因此缺少 `ETCP` 和 `WP_ET`。本任务不重新训练，只加载 040_20 已有 PPO checkpoint，在同一 lowIC 输入和同一安全约束下冻结重评估，保存 DSSAT 原始快照，并从 `Summary.OUT` 补全季节指标。

## 固定边界

- 不训练 PPO。
- 不修改奖励函数。
- 不修改动作约束。
- 输入源固定为：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/`
- PPO 来源固定为：`040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k`
- 评估年份固定为：SYA 2014–2023
- checkpoint 固定为 040_20 已有 checkpoint：25000、50000、75000、100000。

## 输出

- 冻结重评估 daily：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/daily_outputs/SYA/`
- DSSAT snapshot：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/snapshots/SYA/<year>/ckpt<step>/`
- PPO 指标补全表：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/evaluation/040_23_ppo_metric_completed_summary.csv`
- PPO + 040_21 四基线拼表：`benchmark_results/040_23_sya_lowIC_ppo_snapshot_metric_completion/evaluation/040_23_ppo_vs_four_baseline_completed_summary.csv`
- 记录：`docs/040_23_sya_lowIC_ppo_snapshot_metric_completion_record.md`

