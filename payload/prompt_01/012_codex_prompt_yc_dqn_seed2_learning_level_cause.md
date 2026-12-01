# Codex 任务：YC DQN Seed2 25K→50K Learning-Level Cause Diagnostic
## 只读现有训练证据；不重训、不调参、不重跑 DSSAT

## 0. 唯一目标

已知直接机制已经定位：

- seed2 @25K：yield ≈ 8203 kg/ha，N≈192
- seed2 @50K：yield ≈ 4384 kg/ha，N=0
- same-state no-stress controls：10/10 出现 `delta_Q_N > 0 -> < 0`
- 已分类为 `CLEAR_Q_RANKING_REVERSAL`

本轮只回答：

> **为什么 25K→50K 之间，N-positive actions 的相对 Q 排名会被压低？**

只检查三个候选学习过程：

1. `N>0` training transitions 是否明显变少；
2. `N>0` vs `N=0` 的 TD target / TD error 是否出现系统性分化；
3. actual epsilon schedule 是否按冻结的线性 schedule 正常运行。

本轮不是 root-cause 最终定论，只是从现有日志判断哪些候选机制有证据、哪些没有。

---

# 1. 严格禁止

禁止：

```text
重训 DQN
重训 PPO
重跑 DSSAT
修改 reward/state/action/mask
修改 hyperparameter
补跑 25K/50K
新建 stabilization experiment
为了“看清楚”而重新采样环境
```

只允许读取：

```text
formal training logs
training transition logs
replay-related logs/snapshots（如果真的存在）
optimizer/update logs
checkpoint metadata
epsilon logs
现有 25K/50K checkpoint 与正式报告
源码实现
```

如果某项证据不存在：

> 写 `unknown / insufficient evidence`

不要重建、猜测或补跑。

---

# 2. 分析范围

只分析：

```text
YC
DQN
seed2
training step 0–50K
重点区间 25K–50K
```

不要扩到：

```text
seed0
seed1
75K
100K
PPO 新诊断
```

---

# 3. Q1：N-positive training transitions 是否变少？

优先级：

## A. 如果有真实 replay buffer snapshot / replay composition log

直接统计：

```text
step/window
buffer_size
N_positive_count
N_zero_count
N_positive_fraction
I_positive_fraction
both_positive_fraction
noop_fraction
```

建议窗口：

```text
0–10K
10–20K
20–25K
25–30K
30–35K
35–40K
40–45K
45–50K
```

重点比较：

```text
20–25K vs 45–50K
25K 前后趋势
```

## B. 如果没有 replay buffer snapshot

不要假装这是 replay composition。

改用 training collection/action log 作为 proxy：

```text
collection_N_positive_fraction
collection_N_zero_fraction
```

并明确标注：

```text
proxy_for_replay_input_distribution = True
actual_replay_composition = unknown
```

因为 replay buffer 100K、uniform sampling，collection distribution 只能作为 buffer 进入样本来源的近似线索，不能当成 replay sample distribution 的直接证据。

输出：

```text
results/yc_dqn_seed2_training_action_distribution_0_50k.csv
```

必须回答：

> 25K→50K，N-positive training transitions 是下降、稳定、还是上升？

---

# 4. Q2：TD target / TD error 是否对 N>0 和 N=0 出现分化？

先查 formal runner / MaskAwareDQN 是否实际保存过：

```text
per-update TD target
per-sample TD error
loss
Q(s,a)
reward
next max-Q
action index
```

如果保存了，按执行 action 分组：

```text
N>0 action
N=0 action
```

并按 training step/window 汇总：

```text
mean TD target
median TD target
mean absolute TD error
median absolute TD error
mean signed TD error
mean Q(s,a)
mean reward
mean bootstrap term
sample count
```

重点看：

```text
20–25K
25–30K
30–35K
35–40K
40–45K
45–50K
```

并比较：

```text
N>0 vs N=0
```

希望回答：

- N>0 actions 的 target 是否系统性下降？
- N>0 actions 的 TD error 是否长期为负？
- N=0 actions 的 target/Q 是否相对上升？
- 25K→50K 是否出现明显分叉？

---

## 4.1 如果 formal logs 没有 per-sample TD target / TD error

不要重训，不要重新 replay environment。

只允许：

1. 读取现有训练日志能支持到的粒度；
2. 读取源码确认 Bellman target 公式；
3. 如果只有 aggregate loss，没有 action-conditioned TD 信息，则明确写：

```text
action-conditioned TD divergence = unknown / insufficient evidence
```

不要用 aggregate loss 代替 action-conditioned TD 结论。

---

# 5. Vanilla DQN 事实确认，但不要过度解释

确认 formal config / code：

```text
double_dqn = false
```

并记录 Bellman target 实现：

```text
r + gamma * max_a' Q_target(s', a')
```

只允许写：

> 当前实现使用 vanilla DQN max target，因此 maximization bias 是理论上可能的 follow-up hypothesis。

不允许仅凭 `double_dqn=false` 就宣布：

```text
Q reversal 是 overestimation 导致
```

除非现有 TD/Q 日志真的支持。

---

# 6. Q3：actual epsilon schedule 是否正常？

冻结 schedule：

```text
epsilon_start = 1.0
epsilon_end = 0.0
linear over 100000 env steps
```

理论值：

```text
0K   -> 1.00
10K  -> 0.90
20K  -> 0.80
25K  -> 0.75
30K  -> 0.70
40K  -> 0.60
50K  -> 0.50
```

从真实 training log / runner runtime state 提取：

```text
step
logged_epsilon
expected_epsilon
abs_diff
```

至少核对：

```text
0
10K
20K
25K
30K
40K
50K
```

输出：

```text
results/yc_dqn_seed2_epsilon_schedule_check.csv
```

如果 logs 没逐点保存 epsilon，但 runner 的 deterministic schedule 可由已冻结代码和 global step 唯一计算，则：

- 报告代码路径；
- 明确区分 `runtime logged` 与 `code-derived`;
- 不把 code-derived 写成直接日志观测。

最终回答：

```text
epsilon_schedule = MATCH / MISMATCH / INSUFFICIENT_EVIDENCE
```

---

# 7. 把三个候选机制分级

最终只允许以下证据等级：

```text
SUPPORTED
PARTIALLY_SUPPORTED
NOT_SUPPORTED
INSUFFICIENT_EVIDENCE
```

三个机制分别给等级：

### H1
```text
N-positive training transitions progressively disappear,
reducing corrective experience for N-positive Q estimates
```

### H2
```text
N-positive vs N=0 TD targets/errors diverge between 25K and 50K
```

### H3
```text
epsilon exploration decays faster than frozen schedule,
causing premature exploration loss
```

---

# 8. 必须区分“观测事实”与“机制解释”

报告中每条结论写成：

```text
Observed:
...

Interpretation:
...

Evidence level:
...
```

例如：

```text
Observed:
N-positive collection fraction fell from X to Y.

Interpretation:
This is consistent with reduced corrective experience for N-positive actions.

Evidence level:
PARTIALLY_SUPPORTED

Limitation:
No replay-buffer snapshots were retained, so actual replay composition is unknown.
```

---

# 9. 输出文件

至少生成：

```text
docs/yc_dqn_seed2_25k_50k_learning_level_cause_diagnostic.md

results/yc_dqn_seed2_training_action_distribution_0_50k.csv
results/yc_dqn_seed2_td_diagnostic.csv
results/yc_dqn_seed2_epsilon_schedule_check.csv
results/yc_dqn_seed2_learning_hypothesis_evidence.csv
```

---

# 10. 最终只回答四个问题

1. 25K→50K，N-positive training transitions 是否明显减少？
2. 是否有直接证据显示 N>0 与 N=0 的 TD target / TD error 系统性分化？
3. epsilon schedule 是否按冻结配置正常运行？
4. 目前最有证据支持的 learning-level cause 候选是哪一个？

---

# 11. 停止规则

完成上述三个候选机制检查后立即停止。

不要新增：

```text
新训练
新算法
Double DQN 实验
reward tuning
state redesign
seed0/seed1 扩展
PPO 扩展
```

最终输出：

```text
SEED2_25K_50K_LEARNING_LEVEL_DIAGNOSTIC_COMPLETE
```
