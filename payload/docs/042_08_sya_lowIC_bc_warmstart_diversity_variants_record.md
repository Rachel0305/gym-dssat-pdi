# 042_08 SYA lowIC BC warm-start 多样性保留审计

## 结论

- 分支：`C_no_bc_variant_preserves_diversity`
- 通过多样性最低标准的 BC 变体数：0
- next_step_allowed：`false`

## 审计口径

- 只做 BC init，不做 PPO finetune。
- 所有变体沿用同一份 041_02 teacher 数据、042_02 观测归一化/天气特征/奖励配置。
- 通过标准：unique nonzero signature >= 3，且总水/总氮/灌溉事件 DAP 都存在跨年差异。

## 变体结果

| variant                    |   unique_nonzero_action_signatures |   unique_irrigation_signatures |   unique_nitrogen_signatures |   sd_total_irrigation |   sd_total_nitrogen |   mean_irrigation_event_dap_sd |   mean_nitrogen_event_dap_sd |   mean_yield |   mean_wp_et |   mean_pfp_n |   any_metric_win_years |   all3_win_years | diversity_guardrail_pass   |
|:---------------------------|-----------------------------------:|-------------------------------:|-----------------------------:|----------------------:|--------------------:|-------------------------------:|-----------------------------:|-------------:|-------------:|-------------:|-----------------------:|-----------------:|:---------------------------|
| baseline_balanced_20ep_f50 |                                  1 |                              1 |                            1 |                     0 |                   0 |                              0 |                            0 |       9955   |      2.104   |        41.49 |                     10 |                2 | False                      |
| natural_weighted_20ep      |                                  1 |                              1 |                            1 |                     0 |                   0 |                              0 |                            0 |       1515.3 |      0.59625 |       nan    |                      0 |                0 | False                      |
| weak_balanced_5ep_f30      |                                  1 |                              1 |                            1 |                     0 |                   0 |                              0 |                            0 |       9955   |      2.104   |        41.49 |                     10 |                2 | False                      |

## 文件

- record_md: `docs/042_08_sya_lowIC_bc_warmstart_diversity_variants_record.md`
- summary: `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/evaluation/042_08_bc_variant_diversity_summary.csv`
- by_year: `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/evaluation/042_08_bc_init_action_signature_by_year.csv`
- event_positions: `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/evaluation/042_08_bc_init_event_position_variability.csv`
- eval_summary: `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/evaluation/042_08_bc_init_validation_summary.csv`
- bc_logs: `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/logs/042_08_all_bc_logs.csv`
- result_json: `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/042_08_result.json`
