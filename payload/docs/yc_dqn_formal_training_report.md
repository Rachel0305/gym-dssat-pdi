# YC formal 3-seed mask-aware DQN training report

审计/训练日期：2026-09-11。正式训练已按冻结配置实际执行；本报告不替代逐年 CSV、daily 日志或 DSSAT Summary.OUT。

## Frozen contract and runtime boundary

- 唯一 formal 配置：`configs/yc_mask_aware_dqn_formal_227_00.json`；site/station：`YC/YCA`；lowIC；训练年份 `2004–2013`；验证年份 `2014–2023`。
- observation：current raw daily observation, 22 dim；no normalization、no forecast、no weather augmentation。
- action：I `[0,15,30,45]` × N `[0,40,80,120]`，16 个 row-major joint actions；mask/safety/reward 沿用 226 已通过的 current 055-style / 040_28 / 040_36 chain。
- 只做了 engineering parameter plumbing：QNetwork、Adam weight decay、显式 train/target/epsilon schedule，以及 provenance 持久化；没有改 scientific contract。
- WP_ET 仅在 episode 结束前通过 exact `Summary.OUT/ETCP` 解析并复制到 seed 的 `summary_outputs/`；不能解析时保留 `unknown / insufficient evidence`，不从 daily CSV 反推。

## Attempt history

- pre-training parity attempt_01：失败时间 `unknown / insufficient evidence`；阶段为 formal training 前的 runtime parity。字段 `epsilon` 被 runner 误用 029 静态默认调用记录为 `1.0 -> 0.05`，与冻结的 `1.0 -> 0.0 / 100000 steps` 不一致；该 parity 失败证据保留于 `benchmark_results/227_00_yc_mask_aware_dqn_formal/failed_attempts/attempt_01_formal_runtime_config_parity.csv`。修复仅是改用实例化 formal schedule 读取函数，随后 parity 18/18 PASS。
- formal `seed_0` attempt_01：`2026-09-11 / 25K checkpoint 后的 validation 日志序列化阶段`；精确墙上时刻 `unknown / insufficient evidence`。失败原因是 DSSAT `info` 中的 ndarray 不能被 JSON 默认序列化：`Object of type ndarray is not JSON serializable`。它发生在首个 validation daily 写盘前，不是 DSSAT 科学运行或 mask mismatch。证据见 `benchmark_results/227_00_yc_mask_aware_dqn_formal/seed_0/failed_attempt.json`。
- 从 formal attempt_01 到最终 PASS：只增加 ndarray→list 的日志序列化兼容，以及不可覆盖的 seed run 目录分配；此前已完成的 029 显式参数 plumbing 也只属于 engineering plumbing。没有改变 observation、reward、action space、mask 逻辑、灌溉/施肥约束、训练年份、IC、cultivar 或任何 DQN hyperparameters。
- 失败 attempt 未删除：原 `seed_0/` 的 failed_attempt、旧 25K checkpoint 和其状态均保留；最终通过结果位于 `seed_0/attempt_02/`。

## 1. 三个 DQN seed 是否都完成 100K？

**3/3 completed**。正式运行状态见 `seed_0/attempt_02/seed_status.json`、`seed_1/seed_status.json`、`seed_2/seed_status.json`；seed_0 根目录的 failed attempt 另行保留。

## 2. 12 个 checkpoint evaluations 是否都完成？

**True**：要求为 3 seeds × 4 checkpoints × 10 validation years = 120 个逐年 validation rows；实际已完成 `120/120`。

## 3. invalid action / fallback 是否为 0？

**invalid action = 0；fallback = 0**。collection 与 deterministic validation 都要求 selected action 与 wrapper-executed action 相等。

## 4. 100K 时三个 seed 的 yield/I/N/PFP_N/WP_ET

| seed | yield_100K | I_100K | N_100K | PFP_N_100K | WP_ET_100K | NUE_100K |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 4192.212 | 160.5 | 20.0 | 108.6 | 1.196 |  |
| 1 | 4350.705 | 213.0 | 16.0 | 107.225 | 1.259 |  |
| 2 | 4398.739 | 220.5 | 88.0 | 51.4 | 1.238 |  |

## 5. 是否存在 seed-dependent instability？

三个 seed 的 100K validation mean yield 为 `4313.885` kg/ha，跨 seed SD 为 `108.075` kg/ha；这支持报告 seed 间存在/不存在的数值 spread，但不设未经预注册的 instability threshold。

## 6. 是否出现“先学会后退化”？

**True**，判据仅是同一 seed 的 checkpoint mean yield 在后期低于该 seed 更早 checkpoint 的最高值；完整轨迹见 `results/yc_dqn_formal_checkpoint_summary.csv`。

## 7. 是否存在从未进入好 basin 的 seed？

`unknown / insufficient evidence`：本 formal prompt 没有预先定义可审计的 good-basin 数值阈值，因此不把某个 seed 主观标记为未进入 basin。

## 8. DQN vs Original PPO matched descriptive comparison

DQN 100K 跨 seed mean yield = `4313.885` kg/ha，seed SD = `108.075`；现有 Original PPO matched 100K mean yield = `6540.523` kg/ha，seed SD = `1482.729`。PPO source summary 的 exact WP_ET 不在本 matched CSV 中，标为 `unknown / insufficient evidence`。trajectory stability 以 checkpoint mean-yield trajectory 和逐年 daily/action logs 为证据，不能做因果归因。

## 9. 当前证据支持哪一种解释？

**mixed/inconclusive**：本轮已提供 DQN 三 seed、四 checkpoint 与 matched PPO 描述性轨迹，但没有为 PPO-specific 与 shared RL/task instability 预注册可识别的因果判据。

## 10. 是否值得继续 algorithm-specific stabilization？

**Yes, as a separate preregistered follow-up only**：结果可用于提出稳定性诊断问题，但不得回写本冻结配置、删改失败输出或据结果调参。

## Evidence index

- Runtime parity：`results/formal_runtime_config_parity.csv`。
- DQN checkpoint summary：`results/yc_dqn_formal_checkpoint_summary.csv`；seed summary：`results/yc_dqn_formal_seed_summary.csv`。
- 逐年结果：`results/yc_dqn_formal_validation_yearly.csv`；动作统计：`results/yc_dqn_formal_action_summary.csv`。
- Matched descriptive comparison：`results/yc_ppo_vs_dqn_matched_checkpoint_comparison.csv`。
- 每个正式运行目录的 checkpoint、training log、year schedule、daily、Summary.OUT、配置快照、git/code provenance 位于 `seed_0/attempt_02/`、`seed_1/`、`seed_2/`。
- 失败结果保留：首次 seed_0 失败的 `seed_0/failed_attempt.json`、旧 25K checkpoint，以及 parity 失败 CSV 均未删除或替换。

## Formal status

`FORMAL_DQN_3SEED_TRAINING_COMPLETE`
