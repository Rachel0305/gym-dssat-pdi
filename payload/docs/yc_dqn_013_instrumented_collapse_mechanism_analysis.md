# YC DQN 013 instrumented collapse mechanism analysis

## Plain-language summary

25K 时，013 模型仍保留了 N-positive 的 sampled learning exposure；到 50K，这个 exposure 没有明显消失。
模型的 Q/TD 内部记录显示，N-positive 与 N=0 的 target/chosen Q 和 signed TD error 出现了 action-conditioned 分化。
bootstrap 记录和 opportunity-conditioned behavior 也提供了 N=0 偏好的辅助证据，但不是同一个因果结论。
最强支持的直接模式是：M4 N=0 bootstrap-branch dominance (PARTIALLY_SUPPORTED) 与 M5 Opportunity-conditioned greedy policy collapse (SUPPORTED)。
不支持的是：把 replay composition shift 单独作为解释，或仅凭 vanilla DQN 宣布 maximization bias 根因。
仍然不知道的是：是否存在唯一根因；M6: unresolved / multi-factor；一个直接模式最强，但这仍是机制层面的关联，不是因果证明。
本报告只解释 013 这个独立 collapse reproduction，不把它当作 formal seed2 的内部录像。

## Scope and evidence boundary

本轮只读取既有 013 attempt_02 文件；没有训练、重跑 DSSAT、改超参数、改 reward/state/action/mask、扩展 seed 或 checkpoint。
013 run status：`C:/Users/DELL/gym_workspace/gym_dssat_pdi_bingo/gym-dssat-pdi/benchmark_results/013_yc_dqn_seed2_instrumented_0_50k/attempt_02/seed_status.json`；formal exact parity 文件仍记录 `20/20` 行失败，但 014 不把 exact parity 当作分析准入条件。
raw TD source：`results/yc_dqn_seed2_per_sample_td_log.csv.gz`；按 8 个窗口、N>0/N=0、真实 sampled minibatch rows 分块复核。

## 1. Replay-sample composition

20–25K sampled N-positive fraction = `0.032616`；45–50K = `0.032820`；变化 = `0.000204`。
结论：N-positive replay samples 未显示明显减少；Replay-sample composition shift is not a strong explanation.
完整表：`results/yc_dqn_013_replay_composition_window.csv`。

## 2. N-positive versus N=0 TD/Q

45–50K Npos−Nzero mean chosen_Q = `16.2970`；mean target_Q = `15.8528`；mean signed TD = `-0.4442`；negative-TD-fraction difference = `0.0928`。
这些是 013 内部 action-conditioned observations；是否构成持续下压，以 mechanism evidence 表的跨窗口计数为准。
完整表：`results/yc_dqn_013_td_q_npos_vs_nzero.csv`。

## 3. Bootstrap branch

N=0 next-argmax branch fraction：20–25K `0.988401`，45–50K `0.998210`；变化为 `+0.009809`，但中间窗口不单调；45–50K 对应 mean next_max_target_Q：`-24.0327`。
结论为 `PARTIALLY_SUPPORTED`：consistent with N=0 bootstrap-branch dominance；但没有 branch-value dominance 证据，也不允许把 `double_dqn=false` 单独写成 maximization-bias 根因。
完整表：`results/yc_dqn_013_bootstrap_branch_window.csv`。

## 4. Fixed-state Q reversal alignment

013 fixed-state panel 中 25K→50K `delta_Q_N` positive→negative 为 `10/10`；这里只能定位到 `between 25K and 50K`，不能虚构精确 step。
证据：`results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv`。

## 5. Opportunity-conditioned behavior

当 N-positive 可选时，greedy N-positive probability：20–25K `0.355172`，45–50K `0.024814`。
actual/exploration/greedy-collection 分层见 `results/yc_dqn_013_opportunity_conditioned_behavior_window.csv`；这是辅助行为证据，不替代 TD/Q。

## Required five answers

1. N-positive replay samples 在 25K→50K 是否明显减少？**No / not materially**：`0.032616 → 0.032820`。
2. N-positive actions 是否持续收到比 N=0 更负的 TD updates？见 M2：`INSUFFICIENT_EVIDENCE`；这是 013 的支持程度，不是 formal 根因证明。
3. N-positive target_Q 是否相对 N=0 被系统性压低？见 M3：`INSUFFICIENT_EVIDENCE`。
4. next-state bootstrap argmax 是否越来越偏向 N=0？见 M4：`PARTIALLY_SUPPORTED`；焦点窗口有小幅增加，但不是单调趋势。
5. 最有证据支持的 learning-level mechanism：`M6: unresolved / multi-factor; one direct pattern is strongest, but this remains a mechanism-level association rather than a causal proof`；直接支持项：`M4 N=0 bootstrap-branch dominance (PARTIALLY_SUPPORTED)`、`M5 Opportunity-conditioned greedy policy collapse (SUPPORTED)`。

## Mechanism evidence

| mechanism                                                 | evidence_level        | observed                                                                                                                                                          | interpretation                                                                                             | limitation                                                                   |
|:----------------------------------------------------------|:----------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|
| M1 Replay-sample composition shift                        | NOT_SUPPORTED         | sampled N-positive fraction 20-25K=0.032616, 45-50K=0.032820, delta=0.000204                                                                                      | Replay-sample composition shift is not a strong explanation.                                               | direct sampled exposure is not causal proof                                  |
| M2 Repeated negative TD pressure on N-positive actions    | INSUFFICIENT_EVIDENCE | late windows with N-positive negative-TD fraction above N=0 by >5pp: 2/5; signed-TD lower windows: 2/5                                                            | no decisive persistent action-conditioned split                                                            | single independent reproduction; no root-cause upgrade                       |
| M3 Relative upward drift / dominance of N=0 target values | INSUFFICIENT_EVIDENCE | late windows with Npos target_Q below N=0: 2/5                                                                                                                    | target_Q does not show a consistent N-positive disadvantage                                                | relative Q level does not identify why the target changed                    |
| M4 N=0 bootstrap-branch dominance                         | PARTIALLY_SUPPORTED  | N=0 next-argmax fraction 20-25K=0.988401, 45-50K=0.998210; late mean next_max_target_Q N=0=-25.926487, N>0=-21.922698                                             | consistent with N=0 bootstrap-branch dominance, but the focal-window increase is modest/non-monotonic and does not establish branch-value dominance | descriptive bootstrap branch evidence; not proof of maximization bias        |
| M5 Opportunity-conditioned greedy policy collapse         | SUPPORTED             | greedy N-positive|available 20-25K=0.355172, 45-50K=0.024814, delta=-0.330359                                                                                     | greedy policy becomes less N-positive when N-positive actions are available                                | policy behavior is auxiliary to TD/Q evidence                                |
| M6 No single mechanism clearly dominates / unresolved     | PARTIALLY_SUPPORTED   | fixed-state Q_N reversal rows=10/10; parity status is intentionally not used as an exact-reproduction gate for 014, but formal parity file contains failures=True | M6: unresolved / multi-factor; one direct pattern is strongest, but this remains a mechanism-level association rather than a causal proof | 013 is an independent collapse reproduction, not formal seed2 internal video |

## Output index

- replay composition：`results/yc_dqn_013_replay_composition_window.csv`
- TD/Q N-positive versus N=0：`results/yc_dqn_013_td_q_npos_vs_nzero.csv`
- bootstrap branch：`results/yc_dqn_013_bootstrap_branch_window.csv`
- opportunity-conditioned behavior：`results/yc_dqn_013_opportunity_conditioned_behavior_window.csv`
- mechanism evidence：`results/yc_dqn_013_mechanism_evidence.csv`
- source run：`benchmark_results/013_yc_dqn_seed2_instrumented_0_50k/attempt_02`

## Status

`INSTRUMENTED_COLLAPSE_MECHANISM_ANALYSIS_COMPLETE`
