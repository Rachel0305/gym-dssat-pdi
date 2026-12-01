# YC seed1 evaluation mechanism check

日期：2026-09-11  
状态：`completed; read-only checkpoint and evaluation audit`  
本轮没有训练、没有修改 PPO/reward/action space/wrapper/mask/data，也没有重定义正式结果。

## 结论先行

判定：**Case D — mixed mechanism**。

The result is mixed: deterministic argmax exposes a strong common low-action preference, while the full distributions retain measurable policy differences; masking is an important state-dependent constraint but not the sole explanation.

在同一批 `1002` 个 shared observations 上，Original seed1 与 Augmented seed1 的 deterministic selected action 一致率为 `0.990`；原始 16-action probability 的平均 total variation 为 `0.152`、中位数 `0.135`、最大值 `0.712`。因此，不能把“validation 看起来同样退化”简单归结为 fallback；也不能只凭同一 argmax 宣称两个 policy 的完整分布相同。

关键分层：每年首次 DAP1 状态 `10` 个，均允许 16 个动作；重放中另有 `50` 个重复的有效 DAP1 早期状态，这些状态在首次施加资源后因最小间隔只允许 `1–1` 个动作；DAP2–10 状态 `90` 个；stress states=519, selected-action agreement=0.981。两个模型在 shared batch 上的 raw argmax 不同状态数为 `10`，masked selected action 不同状态数为 `10`。

## 1. validation action selection 机制

正式 YC five-scenario evaluation 在 `src/055_yca_lowIC_site_transfer/run_055_03_yca_lowIC_five_scenario_figures.py:217-226` 中加载 `MaskablePPO`，调用：

```python
mask = get_action_masks(env)
action, _ = model.predict(obs, action_masks=mask, deterministic=True)
```

所以 validation 是 deterministic=True 的 masked argmax，而不是 stochastic sampling。训练阶段 `MaskablePPO.learn()` 使用 rollout distribution 进行采样；当前评估阶段将采样噪声关闭，train-time 与 eval-time 的 action selection 不同。因而 validation 行为是策略分布经 mask 后 argmax 的结果，不能代表完整 stochastic policy 的平均行为。

## 2. action grid / index 映射

grid 由 `src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py:61-64` 的 `for i in I_LEVELS for n in N_LEVELS` 生成，index 为：

| index | irrigation (mm) | nitrogen (kg/ha) | label |
|---:|---:|---:|---|
| 0 | 0 | 0 | I0/N0 |
| 1 | 0 | 40 | I0/N40 |
| 2 | 0 | 80 | I0/N80 |
| 3 | 0 | 120 | I0/N120 |
| 4 | 15 | 0 | I15/N0 |
| 5 | 15 | 40 | I15/N40 |
| 6 | 15 | 80 | I15/N80 |
| 7 | 15 | 120 | I15/N120 |
| 8 | 30 | 0 | I30/N0 |
| 9 | 30 | 40 | I30/N40 |
| 10 | 30 | 80 | I30/N80 |
| 11 | 30 | 120 | I30/N120 |
| 12 | 45 | 0 | I45/N0 |
| 13 | 45 | 40 | I45/N40 |
| 14 | 45 | 80 | I45/N80 |
| 15 | 45 | 120 | I45/N120 |

因此 `(45,40)` = index 13，`(45,80)` = index 14，zero action `(0,0)` = index 0。45 mm 是最大 irrigation 档，不是第一个非零档。因为 irrigation 是外层、N 是内层，索引相邻性主要沿 N 变化；index 顺序本身没有把 45 mm 放到“第一个非零 irrigation”位置，也没有单独构造一个 45-mm fallback。

## 3. action mask / safety wrapper

wrapper 的 legal rule 位于 `src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py:67-145`：zero action 总是合法；正灌溉受 DAP 范围、季节剩余量、最小间隔和 040_26 staged reserve 约束；正施氮受 DAP 范围、季节剩余量和最小间隔约束。mask 最后强制 `mask[0] = True`，如果没有合法动作也保留 index 0。

当收到非法 action 时，wrapper 执行 `action_index = 0` 并记录 `mask_forced_noop=True`；这就是唯一确认的 fallback/default action，映射为 `(0,0)`。正式 validation 本身也传入 action mask，因此正常情况下 policy 不应选择 invalid index；已有 Original/Augmented seed1 100K daily logs 中 `mask_forced_noop` 均未出现 true。

本次同一 shared replay 的“每年首次 DAP1”mask 审计结果为：`16–16` 个合法动作，且每年首次 DAP1 都是全 16-action mask。故 DAP1 的 `(45,40)` 与 `(45,80)` 并非由初始 DAP1 mask 只剩下 45 mm，也不是由 fallback 生成。重放中出现的重复早期记录由 wrapper 的非正 DAP→DAP1 规则和最小间隔共同造成，应与真正的初始 DAP1 决策分开解释。后续状态的 mask 会随累计资源和最小间隔变化；其 Original/Augmented mask hash 在 shared states 上全部一致。

## 4. 两个 policy 的 raw/masked probabilities

比较使用 Original seed1 @100K 的既有 2014–2023 validation action trace 重放生成 shared observations；两个 checkpoint 读取同一 observation array、同一 mask，不比较两条独立 rollout 的状态。完整逐 action 结果见 `results/yc_seed1_policy_probability_comparison.csv`；state-level 汇总见 `results/yc_seed1_policy_state_comparison_summary.csv`。

| method | selected action | shared-state count |
|---|---|---:|
| Augmented | I0/N0 | 992 |
| Augmented | I45/N80 | 10 |
| Original | I0/N0 | 992 |
| Original | I45/N40 | 10 |

解释边界：`logit/probability` 是 action network 的 raw output/softmax；`masked_logit/masked_probability` 将 invalid action 的 logit 设为 `-1e8` 后重新归一化。`selected_action` 是实际 deterministic `model.predict(..., action_masks=mask)`，并逐行核对等于 masked argmax。

## 5. 45 mm 是否结构性偏好

没有证据表明 45 mm 是 index ordering 或 fallback 的结构性产物：index 13/14 只是普通联合动作，DAP1 全 16 动作可选，且 fallback 是 index 0 而不是 13/14。若某一 policy 在 DAP1 选择 index 13 或 14，那是该 policy 在全合法集合上的概率/argmax 结果。

后续 DAP 的固定动作可能受到共同 mask 约束，尤其是 DAP1 施肥/灌溉后最小间隔、staged irrigation reserve 和季节预算会压缩合法集合。这可以造成 argmax 的“动作压平”，但本次 shared-state probability 仍保留了 mask 前分布，因此其贡献可与 policy 本身区分。

## 6. 100K Augmented seed1 的渐进性辅助检查

已有 Augmented seed1 update log 可用；Original seed1 没有 update-level log，本报告不补造。下表按 update timesteps 分段，仅作辅助，不把 entropy/KL 单独当成根因：

| phase | updates | entropy first -> last | approx_kl max | clip_fraction max | explained_variance min | value_loss max |
|---|---:|---:|---:|---:|---:|---:|
| 0-25K | 173 | -0.2612 -> -0.2223 | 0.000457 | 0.0000 | -9.110 | 2.561 |
| 25-50K | 174 | -0.1862 -> -0.1876 | 0.000542 | 0.0000 | -1.221 | 2.185 |
| 50-75K | 173 | -0.2991 -> -0.1306 | 0.001711 | 0.0083 | -0.588 | 5.154 |
| 75-100K | 174 | -0.1686 -> -0.0709 | 0.000562 | 0.0014 | -0.944 | 5.040 |
| post-100K | 1 | -0.0864 -> -0.0864 | 0.000002 | 0.0000 | -0.899 | 0.012 |

请结合 `results/yc_seed1_augmented_internal_phase_summary.csv` 检查 75K→100K 的变化。此结果用于判断是否存在渐进确定性化或一次性跳变，不能替代直接的 policy-distribution 证据。

## 7. 对上一轮 seed-dependent local optimum / policy basin 判断的影响

本轮不推翻上一轮判断，但把机制表述收紧：Original seed1 与 Augmented seed1 的单次 DAP1/45-mm 现象不是一个已证实的 evaluation bug；shared DAP1 mask 为全 16，且两个 checkpoint 的完整概率分布可直接比较。与此同时，deterministic masked argmax 确实会把分布差异压缩为一个离散动作，后期共同 safety mask 也会进一步压缩选择空间。因此更准确的表述是：**seed-dependent policy basin/local optimum 是主要解释，deterministic evaluation 与 shared mask 是把该差异/相似性投影到少数执行动作上的次级机制；目前没有证据支持 fallback 是主因。**

## 8. 下一步建议

仍建议做最小化的 PPO exploration/optimization-stability 对照，但不应直接进入 G×E V2，也不应先改正式 evaluation 定义。下一步应保持 reward、action grid、wrapper、mask 和 validation contract 不变，预先固定 checkpoint selection 与 distribution diagnostics，再做小规模、低内存的稳定性对照；是否扩展训练必须等待该对照的响应证据。

## 9. 数据质量与复现检查

| result | check | evidence |
|---|---|---|
| PASS | Original model exists | benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt100000.zip |
| PASS | Augmented model exists | benchmark_results/222YCA_A1_yc_v1_augmented_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt100000.zip |
| PASS | Source daily files cover 2014-2023 | 10 |
| PASS | Probability rows are 2 methods x 16 actions per shared state | rows=32064, states=1002 |
| PASS | Every shared state has identical observation hash across methods | 1002 |
| PASS | Every shared state has identical mask hash across methods | 4 |
| PASS | Raw probabilities sum to one | group sums |
| PASS | Masked probabilities sum to one | group sums |
| PASS | Masked probabilities are zero for invalid actions | invalid_rows=6484 |
| PASS | Initial DAP1 state per year allows all 16 actions | initial_dap1_states=10 |
| PASS | Deterministic model.predict agrees with masked argmax | all policy rows |
| PASS | No recorded source action was forced to fallback noop | source daily files |

本轮主要产物：

- `docs/yc_seed1_evaluation_mechanism_check.md`
- `results/yc_seed1_policy_probability_comparison.csv`
- `results/yc_seed1_policy_state_comparison_summary.csv`
- `results/yc_seed1_mask_audit.csv`
- `results/yc_seed1_action_grid_mapping.csv`
- `results/yc_seed1_augmented_internal_phase_summary.csv`
- `results/yc_seed1_evaluation_mechanism_integrity_checks.csv`
- `experiments/224_yc_seed1_evaluation_mechanism_check/scripts/run_check.py`
- `experiments/224_yc_seed1_evaluation_mechanism_check/run_log.md`
