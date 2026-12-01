# 206HLA HLA augmented-weather policy response audit

- 阶段：`smoke`；状态：`completed`。
- 读取 204HLA 已冻结 checkpoint；不训练、不改 reward、不改 action mask。
- 对同一源年的 5 个降雨扰动情景与 original 情景比较完整 DAP 动作序列。
- 这是闭环轨迹层面的天气响应审计；天气改变后 DSSAT 状态轨迹也会改变，因此不能替代固定基础状态的 causal swap。

## Checkpoint summary

|   checkpoint_step |   scenario_rows |   unique_full_action_sequences_across_60 |   action_change_pairs_vs_original |   action_change_rate_vs_original |   source_years_with_any_action_response |   irrigation_change_rate_vs_original |   nitrogen_change_rate_vs_original |   mean_abs_yield_delta_vs_original_kg_ha |   physical_yield_response_pairs_gt_1kg_ha |   mean_yield_kg_ha |   mean_irrigation_mm |   mean_nitrogen_kg_ha |   mean_PFP_N_kg_kg |
|------------------:|----------------:|-----------------------------------------:|----------------------------------:|---------------------------------:|----------------------------------------:|-------------------------------------:|-----------------------------------:|-----------------------------------------:|------------------------------------------:|-------------------:|---------------------:|----------------------:|-------------------:|
|             10000 |               6 |                                        1 |                                 0 |                                0 |                                       0 |                                    0 |                                  0 |                                  8074.59 |                                         5 |            1345.77 |                  240 |                   240 |             5.6074 |

## Reproduction

- Script: `src/audit_206HLA_hla_augmented_weather_policy_response.py`.
- Input split: `benchmark_results/204HLA_hla_lowIC_10y_six_weather_balanced_aug_maskableppo/configs/204HLA_training_validation_split.csv`.
- Model inventory: `benchmark_results/204HLA_hla_lowIC_10y_six_weather_balanced_aug_maskableppo/evaluation/204HLA_training_checkpoint_inventory.csv`.
- Detail: `benchmark_results/206HLA_hla_augmented_weather_policy_response_smoke2005/evaluation/206HLA_paired_weather_response.csv`.
