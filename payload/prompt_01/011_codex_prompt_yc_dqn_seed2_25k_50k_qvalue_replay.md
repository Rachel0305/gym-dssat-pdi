# Codex 任务：YC DQN Seed2 25K vs 50K Q-Value Replay Diagnostic

## 0. 本轮唯一目标

只分析这一组天然对照：

- DQN seed2 @ 25K：高产、较高 N
- DQN seed2 @ 50K：产量大幅下降、N 降为 0

目标：

> **在完全相同的 validation 环境中，只重放 evaluation，不重训模型；逐日记录 22D observation、16 个 action Q-values、mask、selected action，定位 25K→50K 之间施氮/灌溉偏好在 Q-ranking 层面发生了什么变化。**

本轮不扩大到其他 seed，不重训 DQN/PPO，不调参，不改环境。

---

# 1. 固定模型

只加载：

```text
seed2 @ 25K
seed2 @ 50K
```

来自：

```text
benchmark_results/227_00_yc_mask_aware_dqn_formal/
```

不要读取 75K/100K，除非仅用于确认路径，不做正式分析。

---

# 2. 固定 validation protocol

必须与 formal DQN 原始 validation 完全一致：

```text
validation years = 2014–2023
epsilon = 0
deterministic = true
masked greedy
same lowIC input
same YC cultivar/input
same observation
same action grid
same mask/safety wrapper
same reward chain
```

不得改变任何科学契约。

---

# 3. 先做 replay reproducibility gate

在开始 Q-value解释前，先确认 replay evaluation 与 formal 原结果一致。

对 25K 和 50K 分别比较：

```text
yearly yield
yearly total irrigation
yearly total nitrogen
selected action sequence
executed action sequence
invalid action count
fallback count
```

要求：

- invalid action = 0
- fallback = 0
- selected == executed
- yearly yield / I / N 与 formal validation 一致（允许明确的浮点容差）
- daily action sequence 与 formal logs 一致

输出：

```text
results/yc_dqn_seed2_25k_50k_replay_parity.csv
```

如果 replay 不能复现原 formal evaluation：

> 立即停止机制解释，输出 `REPLAY_PARITY_FAILED`，不要继续分析 Q-values。

---

# 4. 逐日记录完整 22D observation

对每个 validation year、每个 daily step，保存：

```text
checkpoint
year
step
dap
observation_dim
obs_0 ... obs_21
field names
swfac
nstres
mask_0 ... mask_15
selected_action
executed_action
reward
cumulative_I
cumulative_N
```

如果能直接写字段名，优先写字段名：

```text
cumsumfert
dap
dtt
ep
grnwt
istage
nstres
rtdep
srad
sw[0]...sw[5]
swfac
tmax
topwt
totir
vstage
wtdep
xlai
```

---

# 5. 逐日导出 16 个 Q-values

对每个 daily state，分别用对应 checkpoint 模型计算：

```text
Q_0 ... Q_15
```

同时计算：

```text
masked_Q_0 ... masked_Q_15
top1_action
top1_Q
top2_action
top2_Q
Q_margin
```

动作映射：

```text
0  = I0  N0
1  = I0  N40
2  = I0  N80
3  = I0  N120
4  = I15 N0
5  = I15 N40
6  = I15 N80
7  = I15 N120
8  = I30 N0
9  = I30 N40
10 = I30 N80
11 = I30 N120
12 = I45 N0
13 = I45 N40
14 = I45 N80
15 = I45 N120
```

---

# 6. 计算 water / N directional Q preference

对每个 daily state：

```text
best_Q_I_positive = max legal Q over I>0
best_Q_I_zero     = max legal Q over I=0
delta_Q_water     = best_Q_I_positive - best_Q_I_zero

best_Q_N_positive = max legal Q over N>0
best_Q_N_zero     = max legal Q over N=0
delta_Q_N         = best_Q_N_positive - best_Q_N_zero
```

解释：

```text
delta_Q_water > 0 => network prefers some irrigation action over no-irrigation family
delta_Q_water < 0 => network prefers no-irrigation family

delta_Q_N > 0 => network prefers some N action over no-N family
delta_Q_N < 0 => network prefers no-N family
```

这是直接机制层描述，不是 root-cause 结论。

---

# 7. 重点看 stress states

使用现有项目 reward threshold / stress convention，不新设阈值。

至少分类：

```text
no_stress
water_stress_only
N_stress_only
dual_stress
```

对 25K 与 50K 分别汇总：

```text
mean delta_Q_water
median delta_Q_water
fraction(delta_Q_water > 0)

mean delta_Q_N
median delta_Q_N
fraction(delta_Q_N > 0)

top1 action distribution
Q margin distribution
```

尤其重点：

> **N_stress_only 和 dual_stress 状态下，25K vs 50K 的 delta_Q_N 是否发生方向性变化。**

---

# 8. Same-state cross-checkpoint comparison

这是本轮最关键分析。

不要只比较各自 rollout 中不同的 endogenous states。

从 replay 中选定一套 fixed observed states，优先：

```text
25K rollout 中真实出现的 N-stress states
25K rollout 中真实出现的 dual-stress states
25K rollout 中真实出现的 no-stress controls
```

将这些完全相同的 22D observation：

```text
同时输入 25K model
同时输入 50K model
```

比较：

```text
Q_0...Q_15
top1 action
Q margin
delta_Q_N
delta_Q_water
```

再从 50K rollout 抽取同类真实 states，反向做一次：

```text
same 50K states -> 25K model vs 50K model
```

避免“25K 和 50K 因为走到了不同状态，所以 Q 不可直接比较”的混淆。

---

# 9. 只允许做以下结论

可以说：

```text
- 在同一 state 下，50K 相比 25K 将 N>0 action 的相对 Q 排名压低/抬高；
- delta_Q_N 从正转负；
- top1 从施氮动作变为不施氮动作；
- Q margin 增大，形成高置信错误偏好；
- 或没有出现明确反转，只是 margin 变小/排序混乱。
```

不可以直接说：

```text
reward 一定错了
credit assignment 一定失败
replay 一定导致 Q drift
bootstrap 一定是根因
state representation 一定不足
```

这些只能列为后续 root-cause hypotheses。

---

# 10. 输出文件

至少生成：

```text
docs/yc_dqn_seed2_25k_50k_qvalue_replay_diagnostic.md

results/yc_dqn_seed2_25k_50k_replay_parity.csv
results/yc_dqn_seed2_25k_50k_daily_qvalues.csv
results/yc_dqn_seed2_25k_50k_stress_qsummary.csv
results/yc_dqn_seed2_fixed_state_crosscheckpoint_qvalues.csv
results/yc_dqn_seed2_qpreference_transition_summary.csv
```

---

# 11. 最终必须回答 5 个问题

1. 25K 和 50K replay 是否完全复现 formal evaluation？
2. 25K→50K 的 N-action 消失，在 Q-ranking 上是否可见？
3. 在相同 22D state 下，50K 是否系统性降低 N>0 actions 的相对 Q？
4. `delta_Q_N` 是否在 N-stress / dual-stress states 中从正转负？
5. 这次能否定位到明确的 policy-level failure transition？

最终分类只允许：

```text
A. CLEAR_Q_RANKING_REVERSAL
B. Q_PREFERENCE_WEAKENING_WITHOUT_CLEAR_REVERSAL
C. DIFFERENT_STATE_VISITATION_DOMINATES
D. INSUFFICIENT_EVIDENCE
```

不要做 root-cause causal claim。

---

# 12. 停止规则

完成上述 25K vs 50K replay + Q-value 对照后立即停止。

不扩展到：
- seed0/seed1
- PPO 新诊断
- 75K/100K
- 新训练
- 新算法
- reward tuning
- state redesign

最终输出：

```text
SEED2_25K_50K_QVALUE_DIAGNOSTIC_COMPLETE
```
