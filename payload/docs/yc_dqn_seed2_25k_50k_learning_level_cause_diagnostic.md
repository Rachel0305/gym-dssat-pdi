# YC DQN seed2 25K→50K learning-level cause diagnostic

本轮严格只读取已有训练证据，范围为 YC DQN seed2、training step 1–50,000；没有重训、调参、重跑 DSSAT、重放环境、修改 reward/state/action/mask/hyperparameter，也没有扩展到其他 seed 或 checkpoint。

## Evidence boundary

- formal training log：`benchmark_results/227_00_yc_mask_aware_dqn_formal/seed_2/training_log.csv`；读取 step 1–50,000，共 `50000` 行。
- formal config：`configs/yc_mask_aware_dqn_formal_227_00.json`；50K checkpoint metadata：`benchmark_results/227_00_yc_mask_aware_dqn_formal/seed_2/checkpoints/dqn_checkpoint_050000.json`。
- 未发现 replay buffer snapshot/replay composition log；因此 action log 只作为 `proxy_for_replay_input_distribution=True`，`actual_replay_composition=unknown / insufficient evidence`。
- 未发现 per-sample TD target、TD error、bootstrap term 或 action-conditioned update batch 记录；aggregate loss/mean Q/mean target 不被当作 action-conditioned TD 证据。

## H1. N-positive training transitions

**Observed:** collection proxy 的 N-positive fraction 为 20–25K `0.033200`（166/5000），45–50K `0.031800`（159/5000）；late-minus-early = `-0.001400`。
**Interpretation:** available collection proxy 显示稳定/轻微波动，不支持 N-positive transitions 在 25K→50K 渐进消失；但 actual replay composition 仍为 `unknown / insufficient evidence`。
**Evidence level:** `NOT_SUPPORTED`（针对 collection proxy）；不能升级为 replay-buffer 组成结论。

## H2. Action-conditioned TD target / TD error

**Observed:** step 1–50,000 的 training log 有 `12245` 个 aggregate update rows；保存了 aggregate `loss`、`mean_chosen_q`、`mean_target`，没有 per-sample TD target/error、bootstrap term 或 N-positive/N-zero batch split。
**Interpretation:** N>0 与 N=0 的 TD target/error 是否分化，当前无法直接检验；aggregate loss 不能替代该比较。
**Evidence level:** `INSUFFICIENT_EVIDENCE`。

## Vanilla DQN implementation fact

- frozen config 的 `double_dqn` = `False`。源码 target 为 `r + gamma * max_a' Q_target(s',a')`，并按 next mask 取合法动作最大值；terminal transition 不 bootstrap。
- 因此 maximization bias 只是理论上可能的 follow-up hypothesis；现有日志没有足够的 action-conditioned TD/Q 证据把 Q reversal 归因于 overestimation。

## H3. Actual epsilon schedule

**Observed:** requested points 的 runtime epsilon 与 frozen linear schedule 的 logged-row expectation 匹配；`epsilon_schedule = MATCH`，observed max absolute diff = `0`。step 0 没有 CSV row，step-0 数值是 code-derived，不是直接日志观测。
**Interpretation:** 没有证据显示 epsilon 比冻结配置衰减更快；50K 的 logged epsilon 约为 0.50001，对应 theoretical env-step value 0.50。
**Evidence level:** `NOT_SUPPORTED`（针对 faster-than-frozen decay）。

## 四个必答问题

1. **25K→50K，N-positive training transitions 是否明显减少？** collection proxy：**NO**（20–25K `0.033200` → 45–50K `0.031800`）；actual replay composition：`unknown / insufficient evidence`。
2. **是否有直接证据显示 N>0 与 N=0 的 TD target / TD error 系统性分化？** **NO direct evidence / unknown**。
3. **epsilon schedule 是否按冻结配置正常运行？** **MATCH**（step 0 为 code-derived，其余请求点来自 runtime training log）。
4. **目前最有证据支持的 learning-level cause 候选是哪一个？** **没有一个候选可被支持为 learning-level cause**：H1 的 collection proxy 不支持，H2 是 `INSUFFICIENT_EVIDENCE`，H3 不支持。当前最多只能说 Q-ranking reversal 已被上一轮 same-state replay 观察到，但其学习过程原因未由本轮 retained logs 定位。

## Hypothesis evidence table

| hypothesis | evidence level | conclusion |
| --- | --- | --- |
| H1 | NOT_SUPPORTED | available collection proxy is stable rather than progressively disappearing |
| H2 | INSUFFICIENT_EVIDENCE | action-conditioned TD divergence cannot be tested from retained logs |
| H3 | NOT_SUPPORTED | no evidence of faster-than-frozen epsilon decay through 50K |

## Output index

- collection proxy：`results/yc_dqn_seed2_training_action_distribution_0_50k.csv`
- TD diagnostic：`results/yc_dqn_seed2_td_diagnostic.csv`
- epsilon check：`results/yc_dqn_seed2_epsilon_schedule_check.csv`
- hypothesis evidence：`results/yc_dqn_seed2_learning_hypothesis_evidence.csv`
- reproducible audit script：`src/audit_yc_dqn_seed2_learning_level_cause_012.py`

## Status

`SEED2_25K_50K_LEARNING_LEVEL_DIAGNOSTIC_COMPLETE`
