# 040_18 SYA rendered template IC 来源家族审计记录

## 结论

- 扫描 SYA2014 rendered template：38 个。
- 出现 ORIGIN IC 的任务目录：040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask, 040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_smoke2k。
- 若任务名含 lowIC 但 rendered template 被标记为 ORIGIN，该任务结果必须隔离，不能作为当前 lowIC 证据。

## 任务级汇总

| task_dir | LOWIC | ORIGIN | UNKNOWN | total | dominant |
|---|---:|---:|---:|---:|---|
| 040_00_sya_lowIC_free_timing_maskableppo | 4 | 0 | 0 | 4 | LOWIC |
| 040_01_sya_lowIC_free_timing_dqn | 4 | 0 | 0 | 4 | LOWIC |
| 040_02_sya_lowIC_strict_maskable_dqn | 4 | 0 | 0 | 4 | LOWIC |
| 040_02_sya_lowIC_strict_maskable_dqn_smoke2k | 2 | 0 | 0 | 2 | LOWIC |
| 040_05_sya_lowIC_ppo_extra_irrigation_counterfactual | 1 | 0 | 0 | 1 | LOWIC |
| 040_07_sya_lowIC_ppo_irrigation_reallocation_counterfactual | 1 | 0 | 0 | 1 | LOWIC |
| 040_08_sya_lowIC_ppo_all_year_irrigation_reserve_counterfactual | 1 | 0 | 0 | 1 | LOWIC |
| 040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty | 4 | 0 | 0 | 4 | LOWIC |
| 040_10_sya_lowIC_ppo_early_irrigation_reserve_penalty_smoke2k | 2 | 0 | 0 | 2 | LOWIC |
| 040_11_sya_lowIC_ppo_early_reserve_plus_water_stress_response_reward | 4 | 0 | 0 | 4 | LOWIC |
| 040_11_sya_lowIC_ppo_early_reserve_plus_water_stress_response_reward_smoke2k | 2 | 0 | 0 | 2 | LOWIC |
| 040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask | 0 | 4 | 0 | 4 | ORIGIN |
| 040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_smoke2k | 0 | 2 | 0 | 2 | ORIGIN |
| 040_14_sya_lowIC_04013_ckpt25k_five_scenario_daily_plots | 2 | 0 | 0 | 2 | LOWIC |
| 040_16_sya_lowIC_ppo_online_dssat_snapshot_closure_audit | 1 | 0 | 0 | 1 | LOWIC |

## 输出

- 文件级表：`benchmark_results\040_18_sya_lowIC_rendered_template_family_audit\tables\040_18_rendered_template_family_files.csv`
- 任务级表：`benchmark_results\040_18_sya_lowIC_rendered_template_family_audit\tables\040_18_rendered_template_family_by_task.csv`
- JSON：`benchmark_results\040_18_sya_lowIC_rendered_template_family_audit\040_18_result.json`
