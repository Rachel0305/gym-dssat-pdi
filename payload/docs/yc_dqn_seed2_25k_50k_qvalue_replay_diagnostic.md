# YC DQN seed2 25K vs 50K Q-value replay diagnostic

本报告只覆盖 seed2 的 25K 与 50K checkpoint；没有读取 75K/100K 做正式分析，没有训练、调参或修改科学契约。回放使用 formal runner 的 YC/YCA lowIC、原始 22D observation、16-action grid、同一 mask/safety/reward chain、2014–2023 validation、deterministic masked greedy。DSSAT runtime 输出被隔离到 `experiments/011_yc_dqn_seed2_25k_50k_qvalue_replay/runtime/`。

## Attempt history

- `attempt_01` 在首次回放首个 checkpoint-year 完成后、写 parity 比较行时失败；精确时间为 `unknown / insufficient evidence`。原因是审计脚本把 formal 的 `action_index` 字段名直接用于 replay row，触发 `KeyError: 'action_index'`。
- 修复是增加 formal `action_index/executed_action_index` 到 replay `selected_action/executed_action` 的工程字段映射；属于 audit-script engineering plumbing，不是正式 DQN 逻辑或科学契约修改。失败 attempt 未用于机制结论，记录见 `experiments/011_yc_dqn_seed2_25k_50k_qvalue_replay/attempt_01_script_failure.md`。

## 1. Replay reproducibility gate

- 结果：**PASS**；逐年记录数 `20`（要求 2 checkpoints × 10 years）。
- 逐年比较包含 yield、total irrigation、total nitrogen、selected/executed action sequence、invalid action 与 fallback；容差为 yield `0.0001`、资源 `1e-08`。
- daily Q-value 解释仅在 parity gate 通过时继续；本轮 daily replay rows = `2032`。

## 2. Observation and Q-value protocol

- 每个 daily state 保存 22D observation、frozen field order、live field names、16D mask、selected/executed action、reward、累计 I/N、SWFAC/NSTRES 与 16 个原始/ masked Q-values。
- `delta_Q_water = max(Q legal, I>0) - max(Q legal, I=0)`；`delta_Q_N = max(Q legal, N>0) - max(Q legal, N=0)`。不存在合法比较族时保留 NaN，而不是补值。
- stress 分类沿用项目 `0.05` convention：`swfac > 0.05` 与 `nstres > 0.05`；分类使用与 Q 输入相同的 action-before state。

## 3. Same-state cross-checkpoint result

- fixed states 优先从 25K rollout 取 N-stress、dual-stress、no-stress（每个类别优先每年一个，最多 10 个），并从 50K rollout 反向取同样类别；同一个 observation 与其 source mask 同时输入 25K/50K model。
- fixed-state rows = `31`；反向比较 50K source states 由 `source_checkpoint=50000` 标记。
- 允许的最终分类：**`CLEAR_Q_RANKING_REVERSAL`**。On the same 25K no-stress control states, N-positive relative Q changed from positive to negative in at least 80% of states.
- 该分类仅描述 Q-ranking/状态访问层现象，不是 reward、credit assignment、replay drift、bootstrap 或 state representation 的 root-cause causal claim。

## 4. 五个必答问题

1. **25K/50K replay 是否完全复现 formal evaluation？** **YES**；20/20 个 checkpoint-year 对照为 PASS。
2. **25K→50K 的 N-action 消失，在 Q-ranking 上是否可见？** **YES**；实际轨迹的 N-positive action rows 为 25K `28/1016`、50K `0/1016`；在 same-state 25K no-stress controls 中 `10/10` 个 state 出现 `delta_Q_N: positive -> negative`。
3. **在相同 22D state 下，50K 是否系统性降低 N>0 actions 的相对 Q？** 在 25K no-stress control basin 中 **YES**（`10/10`，top1 改变 `10/10`）；在 N-stress/dual-stress fixed states 中不作同样的系统性外推。
4. **delta_Q_N 是否在 N-stress / dual-stress states 中从正转负？** **NO / insufficient evidence**；fixed N-stress/dual rows `11`，其中 25K positive `0`、50K positive `0`，dual-stress rollout rows 为 0；这些 N-stress states 两个模型多数/全部已偏向 N=0，未观察到正转负。
5. **能否定位到明确的 policy-level failure transition？** **YES，限于 same-state 25K no-stress control basin**；最终分类为 `CLEAR_Q_RANKING_REVERSAL`。这定位的是 Q-ranking transition，不是 root cause。

## 5. Stress-state reading

- `results/yc_dqn_seed2_25k_50k_stress_qsummary.csv` 给出 25K/50K 各 stress class 的 delta-Q 均值、中位数、正向比例、Q margin 与 top1 distribution。
- N-stress-only 与 dual-stress 的同状态方向性证据应以 `results/yc_dqn_seed2_qpreference_transition_summary.csv` 和逐行 fixed-state CSV 为准；没有达到明确门槛的地方不升级为 reversal 结论。

## Evidence

- frozen config：`configs/yc_mask_aware_dqn_formal_227_00.json`
- checkpoint 25K：`benchmark_results/227_00_yc_mask_aware_dqn_formal/seed_2/checkpoints/dqn_checkpoint_025000.pt`；SHA256 `224c0fe0f4c27080d0d13eee52989bf2b5f9c5916bdda1e7f29618aeaac78d4c`
- checkpoint 50K：`benchmark_results/227_00_yc_mask_aware_dqn_formal/seed_2/checkpoints/dqn_checkpoint_050000.pt`；SHA256 `64ad04e39c7d97d09281458dc70dfcb9bc90a5beaaa139f77a92563e7ed602b8`
- replay parity：`results/yc_dqn_seed2_25k_50k_replay_parity.csv`；daily Q-values：`results/yc_dqn_seed2_25k_50k_daily_qvalues.csv`；stress summary：`results/yc_dqn_seed2_25k_50k_stress_qsummary.csv`；fixed-state comparison：`results/yc_dqn_seed2_fixed_state_crosscheckpoint_qvalues.csv`；transition summary：`results/yc_dqn_seed2_qpreference_transition_summary.csv`。

## Status

`SEED2_25K_50K_QVALUE_DIAGNOSTIC_COMPLETE`
