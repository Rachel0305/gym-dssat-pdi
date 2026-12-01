# YC DQN checkpoint selection feasibility

## Plain-language summary

本轮只测试 checkpoint selection：不改算法、不改契约、不重新训练。
primary 规则先在 2004–2013 上按每个 seed 的 deterministic mean episode return 选 checkpoint。
选择结果为：seed0->75K; seed1->100K; seed2->25K。
随后读取 2014–2023 held-out：selected mean yield=5603.462，100K mean yield=4313.885 kg/ha。
跨 seed SD：selected=2252.153，100K=108.075 kg/ha。
结论分类：PARTIALLY_EFFECTIVE。
这只能回答选择规则的可行性，不能把 held-out 结果反向用于选择。

## Scope and leakage guard

本轮只读取既有 227 formal checkpoints 和既有 validation summary；没有重新训练、调参、修改 reward/state/action/mask 或正式 checkpoint。
primary selection 只使用 2004–2013 selection-domain 的 epsilon=0 deterministic masked-greedy evaluation。
decision CSV 在读取 2014–2023 validation_summary.csv 之前已经写入；2014–2023 未参与 checkpoint 选择。
selection leakage status: NO_LEAKAGE_DETECTED

## Selection-domain evaluation

覆盖：3 seeds × 4 checkpoints × 10 training-domain years = 120 rows。
primary selector：每个 seed 选择 2004–2013 deterministic mean episode return 最高的 checkpoint。
yield-max checkpoint 仅作为 DIAGNOSTIC_ONLY，不替代 primary selector。

| seed | checkpoint | mean_episode_return | sd_episode_return | mean_yield | mean_I | mean_N | mean_PFP_N | mean_WP_ET | invalid_action_count | fallback_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 25000 | 0.318 | 0.632 | 4114.879 | 78.0 | 0.0 | unknown / insufficient evidence | 1.379 | 0 | 0 |
| 0 | 50000 | 0.379 | 0.501 | 4383.963 | 165.0 | 0.0 | unknown / insufficient evidence | 1.41 | 0 | 0 |
| 0 | 75000 | 0.424 | 0.391 | 4528.388 | 187.5 | 0.0 | unknown / insufficient evidence | 1.349 | 0 | 0 |
| 0 | 100000 | 0.394 | 0.386 | 4525.602 | 168.0 | 16.0 | 133.575 | 1.417 | 0 | 0 |
| 1 | 25000 | 0.198 | 0.781 | 4036.043 | 126.0 | 0.0 | unknown / insufficient evidence | 1.38 | 0 | 0 |
| 1 | 50000 | 0.211 | 0.781 | 4036.305 | 114.0 | 0.0 | unknown / insufficient evidence | 1.383 | 0 | 0 |
| 1 | 75000 | 0.18 | 0.774 | 4036.231 | 142.5 | 0.0 | unknown / insufficient evidence | 1.382 | 0 | 0 |
| 1 | 100000 | 0.219 | 0.756 | 4321.331 | 201.0 | 8.0 | 135.65 | 1.375 | 0 | 0 |
| 2 | 25000 | 0.675 | 0.522 | 7860.015 | 213.0 | 200.0 | 39.3 | 2.324 | 0 | 0 |
| 2 | 50000 | 0.467 | 0.191 | 4888.253 | 219.0 | 0.0 | unknown / insufficient evidence | 1.509 | 0 | 0 |
| 2 | 75000 | 0.492 | 0.164 | 4799.622 | 211.5 | 0.0 | unknown / insufficient evidence | 1.415 | 0 | 0 |
| 2 | 100000 | 0.335 | 0.163 | 4746.118 | 225.0 | 84.0 | 57.78 | 1.394 | 0 | 0 |

## Primary and diagnostic decisions

| seed | selected_checkpoint | selected_mean_episode_return | selected_mean_yield | diagnostic_yield_checkpoint | diagnostic_yield_mean | selection_domain_years | decision_written_before_heldout_read |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 75000 | 0.424 | 4528.388 | 75000 | 4528.388 | 2004-2013 | True |
| 1 | 100000 | 0.219 | 4321.331 | 100000 | 4321.331 | 2004-2013 | True |
| 2 | 25000 | 0.675 | 7860.015 | 25000 | 7860.015 | 2004-2013 | True |

## Held-out comparison

Held-out scope is existing formal validation for 2014–2023, read only after the selection decision was persisted.
| seed | selected_checkpoint | endpoint_checkpoint | selected_heldout_mean_yield | endpoint_100K_heldout_mean_yield | yield_difference_selected_minus_100K | selected_mean_I | endpoint_mean_I | selected_mean_N | endpoint_mean_N | selected_PFP_N | endpoint_PFP_N | selected_WP_ET | endpoint_WP_ET | selection_leakage_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 75000 | 100000 | 4256.229 | 4192.212 | 64.017 | 183.0 | 160.5 | 0.0 | 20.0 | unknown / insufficient evidence | 108.6 | 1.182 | 1.196 | NO_LEAKAGE_DETECTED |
| 1 | 100000 | 100000 | 4350.705 | 4350.705 | 0.0 | 213.0 | 213.0 | 16.0 | 16.0 | 107.225 | 107.225 | 1.259 | 1.259 | NO_LEAKAGE_DETECTED |
| 2 | 25000 | 100000 | 8203.451 | 4398.739 | 3804.712 | 210.0 | 220.5 | 192.0 | 88.0 | 43.24 | 51.4 | 2.301 | 1.238 | NO_LEAKAGE_DETECTED |

## Cross-seed summary

| classification | endpoint_100K_crossseed_mean_yield | endpoint_100K_seed_sd_yield | primary_selected_crossseed_mean_yield | primary_selected_seed_sd_yield | crossseed_mean_difference_selected_minus_100K | crossseed_sd_difference_selected_minus_100K | seeds_improved_over_100K | selection_domain_rule_consistency | selected_checkpoint_counts | seed2_selected_checkpoint | seed2_selected_25K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PARTIALLY_EFFECTIVE | 4313.885 | 108.075 | 5603.462 | 2252.153 | 1289.577 | 2144.078 | 2 | not same checkpoint on all seeds | {"100000": 1, "25000": 1, "75000": 1} | 25000 | True |

## Required answers

1. checkpoint selection 是否提高 cross-seed mean yield？True；差值 selected−100K = 1289.577 kg/ha。
2. 是否降低 seed spread？False；SD 差值 selected−100K = 2144.078 kg/ha。
3. 是否避免策略丢失？只能按既有 held-out 对比描述：改善 seed 数 = 2/3；不作因果解释。
4. seed2 是否在 25K 附近被选中？True；实际 selected checkpoint = 25K。
5. 三个 seed 是否一致？not same checkpoint on all seeds。

## Evidence paths

- selection-domain episode rows：results/yc_dqn_checkpoint_selection_domain_eval.csv
- selection decision：results/yc_dqn_checkpoint_selection_decision.csv
- held-out comparison：results/yc_dqn_checkpoint_selection_heldout_comparison.csv
- cross-seed summary：results/yc_dqn_checkpoint_selection_crossseed_summary.csv
- deterministic evaluation artifacts：benchmark_results/015_yc_dqn_checkpoint_selection_feasibility
- formal checkpoint source：benchmark_results/227_00_yc_mask_aware_dqn_formal

## Final classification

PARTIALLY_EFFECTIVE

## Status

YC_DQN_CHECKPOINT_SELECTION_TEST_COMPLETE
