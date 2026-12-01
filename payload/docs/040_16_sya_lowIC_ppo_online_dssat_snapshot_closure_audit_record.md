# 040_16 SYA lowIC PPO 在线评估与 DSSAT 原始输出闭合审计记录

分支判定：`B_online_daily_summary_yield_not_closed`

## 关键结论

- 本任务不训练模型，只重放 040_13 ckpt25k。
- 目标是检查 online daily 终值、在线动作总量、DSSAT Summary.OUT、MgmtEvent.OUT 是否在同一次运行中闭合。

## 040_16 在线重放 vs 同次 DSSAT Summary

| station_code | year | checkpoint_step | daily_final_grnwt | daily_total_i | daily_total_n | mgmt_event_i | mgmt_event_n | snapshot_path | summary_hwam | summary_ircm | summary_nicm | summary_row_index | summary_row_count | daily_minus_summary_hwam | daily_i_minus_summary_ircm | daily_n_minus_summary_nicm | event_i_minus_summary_ircm | event_n_minus_summary_nicm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | 2014 | 25000 | 5158.3453 | 150.0 | 240.0 | 150.0 | 240.0 | benchmark_results/040_16_sya_lowIC_ppo_online_dssat_snapshot_closure_audit/snapshots/SYA/2014/online_replay | 5158.0 | 150.0 | 240.0 | 2 | 3 | 0.3453 | 0.0 | 0.0 | 0.0 | 0.0 |
| SYA | 2017 | 25000 | 4897.9364 | 150.0 | 240.0 | 150.0 | 240.0 | benchmark_results/040_16_sya_lowIC_ppo_online_dssat_snapshot_closure_audit/snapshots/SYA/2017/online_replay | 4898.0 | 150.0 | 240.0 | 2 | 3 | -0.0636 | 0.0 | 0.0 | 0.0 | 0.0 |

## 与 040_13 已发布评估表对比

| year | final_grnwt | total_irrigation | total_n | daily_csv_path | model_path | station_code | checkpoint_step | daily_final_grnwt | daily_total_i | daily_total_n | mgmt_event_i | mgmt_event_n | snapshot_path | summary_hwam | summary_ircm | summary_nicm | summary_row_index | summary_row_count | daily_minus_summary_hwam | daily_i_minus_summary_ircm | daily_n_minus_summary_nicm | event_i_minus_summary_ircm | event_n_minus_summary_nicm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014 | 10760.6775 | 150.0 | 240.0 | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask/daily_outputs/SYA/SYA_2014_seed0_ckpt25000_daily.csv | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt25000.zip | SYA | 25000 | 5158.3453 | 150.0 | 240.0 | 150.0 | 240.0 | benchmark_results/040_16_sya_lowIC_ppo_online_dssat_snapshot_closure_audit/snapshots/SYA/2014/online_replay | 5158.0 | 150.0 | 240.0 | 2 | 3 | 0.3453 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2017 | 10327.3975 | 150.0 | 240.0 | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask/daily_outputs/SYA/SYA_2017_seed0_ckpt25000_daily.csv | benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt25000.zip | SYA | 25000 | 4897.9364 | 150.0 | 240.0 | 150.0 | 240.0 | benchmark_results/040_16_sya_lowIC_ppo_online_dssat_snapshot_closure_audit/snapshots/SYA/2017/online_replay | 4898.0 | 150.0 | 240.0 | 2 | 3 | -0.0636 | 0.0 | 0.0 | 0.0 | 0.0 |

## 失败记录

无记录。
