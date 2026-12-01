# Codex 任务：YC DQN Instrumented Collapse Mechanism Analysis
## 只分析现有 013 “装了摄像头”的 run，不再训练

## 0. 本轮定位

本轮不再追求 formal seed2 的 exact reproduction。

两条 run 的身份分开：

### Formal seed2
作用：
- 证明现象真实存在；
- 25K 高产、50K 低产/零 N；
- 011 replay 已证明 same-state `delta_Q_N` reversal。

局限：
- 当时没有记录 per-sample TD / target / replay sample composition；
- 因此看不见“训练内部怎么学坏”。

### 013 instrumented seed2
作用：
- 不是 formal seed2 的逐步一比一复刻；
- 但独立出现了相似 collapse phenotype；
- 并且记录了 replay sample、chosen Q、target Q、TD error、bootstrap branch 等内部学习信息。

因此本轮问题是：

> **在 013 这个同样经历“25K 高产 → 50K 零氮低产 + fixed-state Q_N reversal”的独立 instrumented run 中，模型内部到底发生了什么？**

本轮只解释 013 自己，不把 013 的内部机制直接宣称为 formal seed2 的已证实根因。

---

# 1. 严格禁止

禁止：

```text
重新训练
重新跑 DSSAT
修改任何超参数
修改 reward/state/action/mask
重新追 exact parity
扩展到 seed0/seed1
扩展到 PPO
扩展到 75K/100K
新建 Double DQN/其他算法实验
```

只读取 013 现有文件。

---

# 2. 数据来源

优先读取：

```text
results/yc_dqn_seed2_per_sample_td_log.csv.gz
results/yc_dqn_seed2_replay_sample_composition.csv
results/yc_dqn_seed2_opportunity_conditioned_behavior.csv
results/yc_dqn_seed2_td_q_window_summary.csv
results/yc_dqn_seed2_bootstrap_branch_summary.csv
results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv
results/yc_dqn_seed2_learning_cause_evidence.csv
benchmark_results/013_yc_dqn_seed2_instrumented_0_50k/attempt_02/
```

如文件名略有差异，以 013 output index 和实际存在文件为准。

不要因为某个汇总文件已有结论就停止；优先复核 per-sample 原始诊断日志。

---

# 3. 时间窗口

统一按以下窗口分析：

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

重点关注：

```text
20–25K
25–30K
30–35K
35–40K
40–45K
45–50K
```

因为 25K 是高产 checkpoint，50K 是 collapse checkpoint。

---

# 4. 第一问：真实 replay minibatch 里 N-positive 样本有没有变化？

不要再用 collection proxy。

直接基于真实 sampled minibatch 统计：

```text
sampled_N_positive_fraction
sampled_N_zero_fraction
sampled_I_positive_fraction
sampled_noop_fraction
```

按时间窗口输出。

特别比较：

```text
20–25K vs 45–50K
```

回答：

> N-positive samples 是减少、稳定还是增加？

如果变化很小，就明确说：

```text
Replay-sample composition shift is not a strong explanation.
```

如果明显下降，也只能说：

```text
consistent with reduced N-positive learning exposure
```

不能单凭比例变化宣布根因。

---

# 5. 第二问：N-positive 和 N=0 的 TD / Q 是否分叉？

这是本轮核心。

对每个时间窗口，把 sampled transitions 分成：

```text
N>0
N=0
```

至少比较：

```text
mean chosen_Q
median chosen_Q

mean target_Q
median target_Q

mean signed_TD_error = target_Q - chosen_Q
median signed_TD_error

fraction(td_error_signed < 0)

mean abs_TD_error
median abs_TD_error

mean reward
mean bootstrap_term
mean next_max_target_Q
```

再计算差值：

```text
Npos_minus_Nzero_chosen_Q
Npos_minus_Nzero_target_Q
Npos_minus_Nzero_signed_TD
Npos_minus_Nzero_negative_TD_fraction
```

重点回答：

### A
25K 之后，N-positive `chosen_Q` 是否持续下降，或相对 N=0 被压低？

### B
N-positive `target_Q` 是否持续低于 N=0，且差距扩大？

### C
N-positive 是否比 N=0 更经常收到：

```text
td_error_signed < 0
```

也就是：

> 当前 Q 估高了，训练更新会把它往下压。

如果存在持续模式，可以写：

> `Repeated negative TD updates are consistent with downward pressure on N-positive Q estimates.`

但不要直接写：

> “negative TD 就是唯一 root cause”。

---

# 6. 第三问：N=0 bootstrap branch 是否逐渐占优？

基于：

```text
next_argmax_valid_action
next_action_family_N_positive
next_max_target_Q
bootstrap_term
```

按窗口统计：

```text
fraction(next_argmax is N=0)
fraction(next_argmax is N>0)

mean next_max_target_Q | argmax N=0
mean next_max_target_Q | argmax N>0

mean bootstrap_term | argmax N=0
mean bootstrap_term | argmax N>0
```

重点看：

> 25K→50K，next-state 的 bootstrap argmax 是否越来越偏向 N=0 family？

如果是，再看：

> N=0 branch 的 next_max_target_Q 是否也相对变高？

允许结论：

```text
consistent with N=0 bootstrap-branch dominance
```

不允许仅凭：

```text
double_dqn=false
```

就宣布：

```text
maximization bias caused the collapse
```

---

# 7. 第四问：把“内部学习变化”和 fixed-state Q reversal 对上时间

读取：

```text
results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv
```

确认 013 自己的：

```text
25K -> 50K
delta_Q_N positive -> negative
```

然后尝试回答：

> replay / TD / bootstrap 中哪个变化，在时间上最接近这次 Q-ranking reversal？

不要虚构精细时间点。

如果只有窗口级证据，就只说：

```text
between 25K and 50K
```

不要声称：

```text
at exactly 31,240 steps
```

除非日志真的支持。

---

# 8. 第五问：opportunity-conditioned behavior 只作为辅助

读取：

```text
opportunity-conditioned behavior
```

统计：

```text
opportunity_rate
P(actual N>0 | N>0 available)
P(greedy N>0 | N>0 available)
```

如果有：

```text
was_exploration
```

再分：

```text
greedy
exploration
```

目的只是回答：

> 当 N 动作真的可选时，greedy policy 是否越来越偏 N=0？

这只是 policy-behavior evidence，不替代 Q / TD 证据。

---

# 9. 允许的机制分类

最终只在以下机制中分级：

### M1
```text
Replay-sample composition shift
```

### M2
```text
Repeated negative TD pressure on N-positive actions
```

### M3
```text
Relative upward drift / dominance of N=0 target values
```

### M4
```text
N=0 bootstrap-branch dominance
```

### M5
```text
Opportunity-conditioned greedy policy collapse
```

### M6
```text
No single mechanism clearly dominates / unresolved
```

每项只能给：

```text
SUPPORTED
PARTIALLY_SUPPORTED
NOT_SUPPORTED
INSUFFICIENT_EVIDENCE
```

---

# 10. 结论措辞边界

这轮可以说：

> `In the 013 instrumented reproduction, the collapse phenotype was accompanied by ...`

可以说：

> `The strongest learning-level pattern in this independent collapse reproduction is ...`

不可以说：

> `This definitively proves why the original formal seed2 collapsed.`

不可以把 013 当成 formal trajectory 的内部录像。

更准确：

> `013 is an independent collapse reproduction with internal diagnostics.`

---

# 11. 输出表

至少生成：

```text
results/yc_dqn_013_replay_composition_window.csv
results/yc_dqn_013_td_q_npos_vs_nzero.csv
results/yc_dqn_013_bootstrap_branch_window.csv
results/yc_dqn_013_opportunity_conditioned_behavior_window.csv
results/yc_dqn_013_mechanism_evidence.csv
```

并生成报告：

```text
docs/yc_dqn_013_instrumented_collapse_mechanism_analysis.md
```

---

# 12. 报告必须用“人话”总结

报告开头先给一个不超过 8 行的 plain-language summary，格式类似：

```text
25K 时模型还认为提前施 N 值得；
到 50K，这个偏好翻转。

我们检查了训练内部：
- replay 里的 N 样本有没有消失；
- N 动作有没有持续收到负 TD 更新；
- N=0 branch 有没有在 bootstrap 中越来越占优。

最强证据支持的是：XXX
不支持的是：XXX
仍然不知道的是：XXX
```

不要一上来堆公式。

---

# 13. 最终必须回答 5 个问题

1. N-positive replay samples 在 25K→50K 是否明显减少？
2. N-positive actions 是否持续收到比 N=0 更负的 TD updates？
3. N-positive target_Q 是否相对 N=0 被系统性压低？
4. next-state bootstrap argmax 是否越来越偏向 N=0？
5. 在 013 这个独立 collapse reproduction 中，最有证据支持的 learning-level mechanism 是什么？

---

# 14. 停止规则

完成上述分析后立即停止。

如果结果没有单一清晰机制：

> 结论写 `M6: unresolved / multi-factor`

然后停止。

不要继续创造新的假设树。

最终状态：

```text
INSTRUMENTED_COLLAPSE_MECHANISM_ANALYSIS_COMPLETE
```
