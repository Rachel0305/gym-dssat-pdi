# YC DQN policy-level failure localization

审计日期：2026-09-11。此报告只读取既有 formal DQN/PPO 结果与 12 个 DQN checkpoint；没有训练、调参、环境回放或 DSSAT 重跑。

## Evidence boundary

- Formal DQN source：`benchmark_results/227_00_yc_mask_aware_dqn_formal/`；3 seeds × 4 checkpoints，模型加载核验 `12/12`。
- Retained daily logs contain `observation_dim=22`, stress scalars, masks and selected/executed actions, but not the 22-dimensional observation values.
- No reusable YC fixed-state vector was found. The existing 224 mechanism check retained state hashes and PPO outputs, not state vectors.
- Therefore all Q-dependent fields are explicitly `unknown / insufficient evidence`; no zero-vector or reconstructed DSSAT state is used.

## 1. PFP_N definition check

- `N_100K` is the mean of yearly sums of executed DQN action N over 2014–2023. It is agent-action N only; the selected rendered treatment has `FAMN=0`, while initial `SNH4/SNO3` are soil initial conditions and are not counted as fertilizer N.
- `PFP_N_100K` is the mean of per-year `PFP_N`. For positive-N years, the exact Summary.OUT `YPNAM` is used and matched to `NICM`; zero-agent-N years are missing, not zero.
- Thus `mean(yield)/mean(N)` and `mean(PFP_N)` need not agree. Full formula evidence is in `results/yc_dqn_pfpn_definition_check.csv`.

## 2. DQN checkpoint trajectory

| seed | checkpoint | mean_yield | sd_yield | mean_I | mean_N | mean_PFP_N | mean_WP_ET | yield_change_from_previous_checkpoint | best_earlier_checkpoint | drop_from_earlier_best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 25000.000 | 3779.507 | 875.586 | 75.000 | 0.000 |  | 1.187 |  | unknown / insufficient evidence |  |
| 0.000 | 50000.000 | 4291.957 | 493.712 | 168.000 | 0.000 |  | 1.218 | 512.449 | 25000 | 512.449 |
| 0.000 | 75000.000 | 4256.229 | 397.406 | 183.000 | 0.000 |  | 1.182 | -35.728 | 50000 | -35.728 |
| 0.000 | 100000.000 | 4192.212 | 436.141 | 160.500 | 20.000 | 108.600 | 1.196 | -64.017 | 50000 | -99.745 |
| 1.000 | 25000.000 | 3893.664 | 875.195 | 129.000 | 0.000 |  | 1.193 |  | unknown / insufficient evidence |  |
| 1.000 | 50000.000 | 3826.111 | 898.974 | 112.500 | 0.000 |  | 1.185 | -67.553 | 25000 | -67.553 |
| 1.000 | 75000.000 | 3872.280 | 849.164 | 141.000 | 0.000 |  | 1.194 | 46.169 | 25000 | -21.384 |
| 1.000 | 100000.000 | 4350.705 | 581.074 | 213.000 | 16.000 | 107.225 | 1.259 | 478.425 | 25000 | 457.041 |
| 2.000 | 25000.000 | 8203.451 | 1090.170 | 210.000 | 192.000 | 43.240 | 2.301 |  | unknown / insufficient evidence |  |
| 2.000 | 50000.000 | 4384.488 | 394.450 | 214.500 | 0.000 |  | 1.241 | -3818.963 | 25000 | -3818.963 |
| 2.000 | 75000.000 | 4418.204 | 389.875 | 205.500 | 0.000 |  | 1.257 | 33.716 | 25000 | -3785.247 |
| 2.000 | 100000.000 | 4398.739 | 396.636 | 220.500 | 88.000 | 51.400 | 1.238 | -19.466 | 25000 | -3804.712 |

数字定位：seed 0 在 50K→75K 开始低于 earlier best，并在 75K→100K 继续下降，100K 比 50K 低 99.745 kg/ha；seed 1 在 25K→50K 有短暂回落（-67.553 kg/ha），但 100K 比 75K 回升 478.425 kg/ha，因此没有持续的 late degradation；seed 2 在 25K→50K 出现最大区间跳变（-3818.963 kg/ha），之后 50K–100K 处于较窄的 yield 平台。这里没有自定义 collapse threshold。

seed2 的 N 行为从 25K 就与 seed0/1 分开：seed2 的 mean_N 为 192.0，而 seed0/1 均为 0；50K/75K seed2 回到 0，100K 为 88.0，而 seed0/1 仅为 20.0/16.0。

## 3. Q-value ranking localization

本轮无法定位 Q ranking failure。固定状态 panel 和真实 validation state 都缺失可直接输入 Q network 的 22D observation vector；因此无法证据化计算 `Q(action0..15)`、masked_Q、top1/top2、Q margin、`delta_Q_water` 或 `delta_Q_N`，也不能声称某个 stress state 出现了正负方向反转。

已生成的 Q-value CSV 保留了每个真实 validation daily state 的 mask、stress category、selected/executed action 和模型加载状态；Q 列为空并标记 `unknown / insufficient evidence`，避免将 action choice 误写成 Q ranking 证据。

## 4. Action behavior diagnostic, including seed2

| seed | checkpoint | no_op_frequency | I_positive_frequency | N_positive_frequency | both_positive_frequency | top_action_indices | top_N_action_indices |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 25000.000 | 0.951 | 0.049 | 0.000 | 0.000 | 0,4,1,2,3 | 1,2,3,5,6 |
| 0.000 | 50000.000 | 0.890 | 0.110 | 0.000 | 0.000 | 0,4,1,2,3 | 1,2,3,5,6 |
| 0.000 | 75000.000 | 0.880 | 0.120 | 0.000 | 0.000 | 0,4,1,2,3 | 1,2,3,5,6 |
| 0.000 | 100000.000 | 0.896 | 0.099 | 0.005 | 0.000 | 0,4,1,12,2 | 1,2,3,5,6 |
| 1.000 | 25000.000 | 0.954 | 0.046 | 0.000 | 0.000 | 0,8,4,12,1 | 1,2,3,5,6 |
| 1.000 | 50000.000 | 0.959 | 0.041 | 0.000 | 0.000 | 0,8,4,1,2 | 1,2,3,5,6 |
| 1.000 | 75000.000 | 0.953 | 0.047 | 0.000 | 0.000 | 0,8,4,12,1 | 1,2,3,5,6 |
| 1.000 | 100000.000 | 0.921 | 0.075 | 0.004 | 0.000 | 0,8,4,1,2 | 1,2,3,5,6 |
| 2.000 | 25000.000 | 0.946 | 0.054 | 0.028 | 0.028 | 0,8,13,15,12 | 13,15,1,2,3 |
| 2.000 | 50000.000 | 0.952 | 0.048 | 0.000 | 0.000 | 0,12,8,1,2 | 1,2,3,5,6 |
| 2.000 | 75000.000 | 0.952 | 0.048 | 0.000 | 0.000 | 0,12,8,1,2 | 1,2,3,5,6 |
| 2.000 | 100000.000 | 0.940 | 0.048 | 0.012 | 0.000 | 0,12,2,1,3 | 2,1,3,5,6 |

这些是已执行 action 的描述性频率，不是 Q-value 机制证据。seed2 的 N-positive/action-family 分离从 25K 已可见；不能据此预判 seed2 是坏 seed 或宣布 collapse。

## 5. Matched Original PPO checkpoint alignment

| seed | checkpoint | dqn_mean_yield | ppo_mean_yield | dqn_mean_I | ppo_mean_I | dqn_mean_N | ppo_mean_N | dqn_mean_PFP_N | ppo_mean_PFP_N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 25000.000 | 3779.507 | 8201.599 | 75.000 | 228.000 | 0.000 | 240.000 |  | 34.173 |
| 0.000 | 50000.000 | 4291.957 | 6825.946 | 168.000 | 75.000 | 0.000 | 240.000 |  | 28.441 |
| 0.000 | 75000.000 | 4256.229 | 6140.797 | 183.000 | 45.000 | 0.000 | 152.000 |  | 40.737 |
| 0.000 | 100000.000 | 4192.212 | 6072.489 | 160.500 | 45.000 | 20.000 | 160.000 | 108.600 | 37.953 |
| 1.000 | 25000.000 | 3893.664 | 8202.213 | 129.000 | 214.500 | 0.000 | 240.000 |  | 34.176 |
| 1.000 | 50000.000 | 3826.111 | 8203.169 | 112.500 | 214.500 | 0.000 | 240.000 |  | 34.180 |
| 1.000 | 75000.000 | 3872.280 | 8202.778 | 141.000 | 214.500 | 0.000 | 240.000 |  | 34.178 |
| 1.000 | 100000.000 | 4350.705 | 5348.288 | 213.000 | 45.000 | 16.000 | 40.000 | 107.225 | 133.707 |
| 2.000 | 25000.000 | 8203.451 | 8202.367 | 210.000 | 222.000 | 192.000 | 240.000 | 43.240 | 34.177 |
| 2.000 | 50000.000 | 4384.488 | 8202.400 | 214.500 | 223.500 | 0.000 | 240.000 |  | 34.177 |
| 2.000 | 75000.000 | 4418.204 | 8200.792 | 205.500 | 214.500 | 0.000 | 240.000 |  | 34.170 |
| 2.000 | 100000.000 | 4398.739 | 8200.792 | 220.500 | 214.500 | 88.000 | 240.000 | 51.400 | 34.170 |

PPO 的 `WP_ET` 在现有 matched checkpoint summary 中没有可直接对齐的 exact 字段，保留为 `unknown / insufficient evidence`。DQN 与 PPO 的 checkpoint 轨迹和资源行为不呈现可仅凭本表确认的同一种失败；由于 DQN 的 Q ranking 不可计算，本轮最终分类为 **D. insufficient evidence**，而不是 PPO-specific 或 shared task-level causal claim。

## 6. Follow-up hypotheses only

可作为下一层、另行预注册的候选假设：reward/credit assignment；state representation / partial observability；replay distribution；bootstrap/Q over- or under-estimation；function approximation/generalization；exploration path。

These are follow-up hypotheses, not conclusions from this diagnostic.

## Evidence index

- `results/yc_dqn_pfpn_definition_check.csv`
- `results/yc_dqn_checkpoint_trajectory_diagnostic.csv`
- `results/yc_dqn_fixed_state_qvalues.csv`
- `results/yc_dqn_validation_state_qvalues.csv`
- `results/yc_dqn_qranking_trajectory.csv`
- `results/yc_dqn_action_frequency_by_checkpoint.csv`
- `results/yc_dqn_vs_ppo_checkpoint_alignment.csv`
- Original PPO source summaries are the existing files recorded in the alignment CSV; no PPO model or environment was rerun.

## Final status

`POLICY_LEVEL_DIAGNOSTIC_COMPLETE`
