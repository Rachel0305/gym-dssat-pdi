# YC DQN seed2 0–50K instrumented learning diagnostic

本轮是 mechanism reproduction：仅新增 optimizer-update logging，科学契约与 formal seed2 保持冻结；只运行 seed2、0–50K、25K/50K checkpoint。没有扩展 seed、75K/100K、PPO、Double DQN、reward/state/mask/action 或 hyperparameter。

## Gates

- config parity：`PASS`。
- instrumented reproduction parity：`INSTRUMENTED_REPRODUCTION_PARITY_FAILED`；逐年比较行 `20`。
- instrumented run status：`INSTRUMENTED_REPRODUCTION_PARITY_FAILED`；run directory：`benchmark_results/013_yc_dqn_seed2_instrumented_0_50k/attempt_02`。
- parity 比较使用 formal seed2 25K/50K daily yield、I、N、selected/executed action sequence、invalid action、fallback；未因 parity 调参。

## Attempt history

- `attempt_01`：2026-09-12，exact time `unknown / insufficient evidence`；阶段为 Docker/WSL container startup and environment probe，config parity 已 PASS 但训练尚未开始。失败原因是 Docker Desktop WSL engine 启动失败（HTTP 500、`DockerDesktop/Wsl/ExecError`、`0xc00000fd`，并报告 `/opt/docker-desktop/componentsVersion.json` 缺失）。证据保留于 `benchmark_results/013_yc_dqn_seed2_instrumented_0_50k/attempt_01/runtime_failure_record.json`，未删除。
- `attempt_02`：训练阶段完成 50,000 env steps，生成 25K/50K checkpoints 与 20 个 validation daily 文件；随后分析阶段首次因 011 fixed-state panel 使用 `mask_signature` 而不是 `mask_0…mask_15` 中断。修复仅是 013 分析脚本对既有 compact mask signature 的兼容读取，未重训。
- `attempt_02` 的 instrumented reproduction parity 最终为 `20/20 INSTRUMENTED_REPRODUCTION_PARITY_FAILED`；因此所有 TD/Q、replay、bootstrap 与 fixed-state 结果均保留为诊断记录，不作为 formal trajectory mechanism reproduction，也不作 learning-level root-cause 结论。

## Q1. Real sampled replay composition

**Observed:** `yc_dqn_seed2_replay_sample_composition.csv`（实际文件名见 Output index）逐 optimizer update 记录 sampled minibatch；不是 collection proxy。
**Interpretation:** H1 evidence level = `PARTIALLY_SUPPORTED`；应以窗口表中的 sampled N-positive fraction 直接判断 20–25K 到 45–50K 的变化。
**Limitation:** 单 seed、单 reproduction；composition change does not by itself prove why Q changed。

## Q2. Action-conditioned TD/Q

**Observed:** per-sample TD log 共由真实 optimizer target 产生；按 N>0/N=0、联合 action family 和窗口汇总。窗口表见 `results/yc_dqn_seed2_td_q_window_summary.csv`。
**Interpretation:** H2 evidence level = `INSUFFICIENT_EVIDENCE`；只有当 N-positive samples 的 signed TD error、chosen_Q/target_Q 与 N=0 对照形成持续分叉时，才支持 repeated negative TD pressure。
**Limitation:** 若 reproduction parity 未通过，本轮 TD/Q 不能作为 formal trajectory mechanism reproduction；不能做 root-cause 定论。

## Vanilla DQN / bootstrap branch

**Observed:** `double_dqn=false`，instrumentation 沿用源码的 vanilla target `r + gamma * max legal Q_target(next_state, action)`；terminal transition 不 bootstrap。
**Interpretation:** bootstrap branch drift / maximization-bias 只能作为 hypothesis；不得仅凭 vanilla DQN 宣布 overestimation 是根因。
**Branch evidence:** `results/yc_dqn_seed2_bootstrap_branch_summary.csv` 保存 actual next_argmax branch、next_max_target_Q、bootstrap_term、target_Q。

## Q3. Opportunity-conditioned behavior

**Observed:** 对 collection mask 中存在合法 N>0 action 的 steps，分别记录 actual/selected 与 greedy N-positive probability，避免把 opportunity rate 与 policy preference 混为一谈。
**Evidence:** `results/yc_dqn_seed2_opportunity_conditioned_behavior.csv`。

## Q4. Fixed-state reversal alignment

- known 011 fixed panel 中 instrumented 25K→50K `delta_Q_N` positive-to-negative = `10/10`；结果见 `results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv`。
- 该检查只对齐已保存的同一 observation/mask panel；不新增环境采样。

## Six required answers

1. **Instrumented run 是否复现 formal trajectory？** **NO**。
2. **sampled replay 中 N-positive 是否减少？** 见 sampled composition window summary；这是本轮直接测量，不使用 collection proxy。
3. **N>0 vs N=0 的 target/chosen Q/signed TD error 是否分化？** 由 per-sample TD summary 给出；任何没有持续 action-conditioned 分叉的字段均保持 `unknown / insufficient evidence`。
4. **是否存在 repeated negative TD error 对 N-positive Q 的持续下压？** 仅在 N>0 分组的 `fraction_td_error_signed_negative` 与 signed TD error 持续相对 N=0 分化时描述为 supported/partially supported；不作自动因果升级。
5. **next-state bootstrap argmax 是否偏向 N=0？** 以 actual branch summary 为准；只写 consistent with bootstrap-branch hypothesis，不写 root cause。
6. **最有证据的 learning-level explanation？** 由 `learning_cause_evidence.csv` 分级；在 reproduction parity 未通过时必须是 `F / unresolved`。当前 status = `INSTRUMENTED_REPRODUCTION_PARITY_FAILED`。

## Evidence level table

| candidate | evidence level | boundary |
| --- | --- | --- |
| A replay-sample composition shift | `PARTIALLY_SUPPORTED` | actual sampled minibatch only; no causal claim |
| B repeated negative TD updates on N-positive actions | `INSUFFICIENT_EVIDENCE` | requires action-conditioned TD comparison |
| C N=0 target/bootstrap branch upward drift | `INSUFFICIENT_EVIDENCE` | branch shift is descriptive, not root cause |
| D vanilla-DQN maximization-bias-consistent pattern | `NOT_SUPPORTED` | `double_dqn=false` alone is insufficient |
| E opportunity-conditioned policy preference collapse | `INSUFFICIENT_EVIDENCE` | interpret only with opportunity denominator and parity |
| F none of the above / unresolved | `SUPPORTED` if no A–E clears evidence gate | single-seed mechanism boundary |

## Output index

- config parity：`results/yc_dqn_seed2_instrumented_config_parity.csv`
- reproduction parity：`results/yc_dqn_seed2_instrumented_reproduction_parity.csv`
- per-sample TD log：`results/yc_dqn_seed2_per_sample_td_log.csv.gz`
- replay sample composition：`results/yc_dqn_seed2_replay_sample_composition.csv`
- opportunity behavior：`results/yc_dqn_seed2_opportunity_conditioned_behavior.csv`
- TD/Q summary：`results/yc_dqn_seed2_td_q_window_summary.csv`
- bootstrap branch：`results/yc_dqn_seed2_bootstrap_branch_summary.csv`
- fixed-state reversal：`results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv`
- cause evidence：`results/yc_dqn_seed2_learning_cause_evidence.csv`
- instrumented run artifacts：`benchmark_results/013_yc_dqn_seed2_instrumented_0_50k/attempt_02`

## Status

`INSTRUMENTED_REPRODUCTION_PARITY_FAILED`
