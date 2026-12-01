# Codex 任务：YC DQN Policy-Level Failure Localization（只分析现有结果，不重训）

## 0. 本轮目标

本轮只回答“直接机制层”问题：

> **DQN 最终决策为什么错？具体是哪些状态下、哪些动作的 Q-value 排序错了？这种错误从哪个 checkpoint 开始出现？**

这不是 root-cause 归因任务。

本轮不试图证明：
- reward 一定有问题；
- credit assignment 一定有问题；
- state representation 一定不足；
- replay / bootstrap / function approximation 一定是根因。

这些只能在本轮定位出“Q ranking 在哪里坏掉”之后，再作为下一层根因假设讨论。

---

# 1. 严格禁止

禁止：

```text
重新训练 PPO
重新训练 DQN
重新跑 100K
修改任何 hyperparameter
修改 reward/state/action space/mask
为了生成分析结果重新调模型
删除失败 seed/checkpoint
根据结果重新选 checkpoint
```

原则：

> **优先使用现有 checkpoint、validation daily logs、summary CSV、action logs、保存的 observation。**

如果某项现有产物不足以支持分析：
- 标记 `unknown / insufficient evidence`
- 不自行重跑 DSSAT
- 不自行补新训练

---

# 2. 第一小任务：先确认 PFP_N 口径，5 分钟内解决

不要推测。

直接查当前 formal DQN summary 生成代码 / yearly validation CSV / metric aggregation 代码，明确回答：

1. `N_100K` 是什么：
   - 10 年 validation 的 mean RL-applied N？
   - 是否包含 basal fertilizer / initial fertilizer / external fixed N？
   - 是否只统计 agent action N？

2. `PFP_N_100K` 是什么：
   - `mean(yearly yield_i / yearly total_N_i)`？
   - 还是 `mean(yield) / mean(N)`？
   - 分母 total_N 是否与 summary 表里的 `N_100K` 完全同一口径？

3. seed0/1/2 为什么可能出现：
   - `mean(yield)/mean(N) != mean(PFP_N)`

输出：

```text
results/yc_dqn_pfpn_definition_check.csv
```

字段至少：

```text
metric
exact_formula
aggregation_order
includes_agent_N
includes_basal_or_fixed_N
source_code
notes
```

完成后停止延伸，不追查无关历史 run。

---

# 3. DQN checkpoint trajectory 对齐

读取 formal DQN：

```text
seed 0 / 1 / 2
checkpoint 25K / 50K / 75K / 100K
validation 2014–2023
```

生成一张总表：

```text
results/yc_dqn_checkpoint_trajectory_diagnostic.csv
```

至少包含：

```text
seed
checkpoint
mean_yield
sd_yield
mean_I
mean_N
mean_PFP_N
mean_WP_ET
```

并自动标记：

```text
yield_change_from_previous_checkpoint
best_earlier_checkpoint
drop_from_earlier_best
```

只做描述，不自行定义“collapse threshold”。

明确回答：

- 哪些 seed 出现“先高后低”？
- 发生在哪个 checkpoint 区间？
- 哪些 seed 基本稳定？
- seed2 的 N 行为差异从哪个 checkpoint 开始出现？

---

# 4. 读取每个 DQN checkpoint 的 16-action Q-values

对：

```text
3 seeds × 4 checkpoints
```

全部加载模型。

不要只打印 selected action。

必须输出每个被分析 state 的：

```text
Q(action0) ... Q(action15)
mask(action0) ... mask(action15)
masked_Q
top1_action
top1_Q
top2_action
top2_Q
Q_margin = top1_Q - top2_Q
selected_action
```

16-action mapping 固定：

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

# 5. 两类 state 都要分析

## A. 固定状态 panel

优先复用项目里已经保存的 fixed-state/reference-state panel。

如果已有 223/224 或后续 fixed-state diagnostic 产物中存在可直接读取的 observation vector：
- 直接复用；
- 不重新定义新的 panel。

如果没有可复用的 fixed-state vector：
- 从现有 formal DQN validation daily logs 中抽取真实 observation；
- 只使用现有 reward threshold 定义 stress category；
- 不新增主观阈值。

至少覆盖：

```text
DAP1 anchor
no-stress
water-stress-only
N-stress-only
dual-stress
```

其中：
- DAP1 只作为 same-state anchor，看 Q 分布/集中度；
- 不把 DAP1 单独标成“农艺正确/错误”。

## B. 真实 validation trajectory states

从现有 formal validation daily logs 中抽取真实 state。

重点抽取：
- 实际发生 water stress 的日期
- 实际发生 N stress 的日期
- dual stress 日期
- no-stress 对照日期
- 发生明显 action choice 的 decision days

如果 daily log 中没有足够 observation vector：
- 明确写 `unknown / insufficient evidence`
- 不重跑 DSSAT

---

# 6. 对 DQN 不看“动作概率”，看 Q-value ranking

对每个 state 计算：

```text
best_Q_I_positive = max Q over legal actions with I>0
best_Q_I_zero     = max Q over legal actions with I=0
delta_Q_water     = best_Q_I_positive - best_Q_I_zero

best_Q_N_positive = max Q over legal actions with N>0
best_Q_N_zero     = max Q over legal actions with N=0
delta_Q_N         = best_Q_N_positive - best_Q_N_zero

best_Q_both       = max Q over legal actions with I>0 and N>0
best_Q_noop       = Q(I0,N0) if legal
```

解释规则：

```text
delta_Q_water > 0:
network prefers at least one irrigation action over no-irrigation actions

delta_Q_water < 0:
network prefers no-irrigation family over irrigation family

delta_Q_N > 0:
network prefers at least one fertilization action over no-N actions

delta_Q_N < 0:
network prefers no-N family over fertilization family
```

注意：
- 这是 policy-level / value-ranking 描述；
- 不直接等于 agronomic correctness；
- 只有结合 stress category 才解释方向是否合理。

---

# 7. 检查“Q ranking 什么时候坏掉”

对同一个 fixed state，跨 checkpoint 比较：

```text
25K -> 50K -> 75K -> 100K
```

至少输出：

```text
top1 action trajectory
top1 Q trajectory
top2 action trajectory
Q margin trajectory
delta_Q_water trajectory
delta_Q_N trajectory
```

模式分类只允许：

```text
STABLE
PROGRESSIVE_SHIFT
INTERVAL_JUMP
NON_MONOTONIC
DIFFUSE / LOW_MARGIN
```

不要仅凭 4 个 checkpoint 写“逐渐”除非真的单调。

重点寻找：

1. 正常 stress-response preference 是否从正变负；
2. top1 是否从 intervention action 变成 no-op / low-input action；
3. Q margin 是否越来越大，形成高置信错误；
4. 或者 Q margin 始终很小，说明 value ranking 不稳定/未分离。

---

# 8. seed2 专门检查，但不把它预判为异常机制

seed2 100K 的报告 N 与 seed0/1 明显不同。

只做以下检查：

```text
- seed2 各 checkpoint 的 action frequency
- N>0 action frequency
- I>0 action frequency
- both>0 frequency
- no-op frequency
- top N action indices
- 这些频率从哪个 checkpoint 开始与 seed0/1 分开
```

不要预设：
- seed2 是“坏 seed”
- seed2 一定发生 collapse
- seed2 一定效率低

只报告行为差异。

---

# 9. PPO checkpoint 对齐：只用现有结果

读取现有 Original PPO：

```text
seed 0/1/2
25K/50K/75K/100K
```

只做 matched descriptive alignment：

```text
yield
I
N
PFP_N
WP_ET
```

如果已有 PPO action-probability diagnostic：
- 可引用已有结果；
- 不重新训练 PPO；
- 不重新生成不存在的 probability evidence。

生成：

```text
results/yc_dqn_vs_ppo_checkpoint_alignment.csv
```

目的只是回答：

> DQN 的 trajectory pattern 和 PPO 的 trajectory pattern 是同一种失败，还是不同失败形态？

---

# 10. 本轮最终只回答三个核心问题

## Q1. DQN 哪些 seed 在哪个 checkpoint 区间发生退化？

必须用数字回答。

## Q2. DQN 的错误决策在 Q-value 层面长什么样？

例如只允许写成类似：

```text
在 N-stress fixed states 中，
seed X 从 50K 到 75K 出现
delta_Q_N 从正转负，
同时 top1 从 N>0 action 变为 N=0 action。
```

或者：

```text
没有观察到明确方向反转；
100K 仍是 low-margin / mixed ranking。
```

必须由 Q-value 支持。

## Q3. 和 PPO 并排后，目前更像什么？

只允许选择：

```text
A. PPO-specific instability 更强
B. shared task-level difficulty 更强
C. two algorithms fail differently; mixed
D. insufficient evidence
```

必须说明理由。

不要把这一步升级成 root-cause causal claim。

---

# 11. Root-cause hypothesis 只允许列候选，不允许宣布结论

在报告最后可以列：

```text
reward/credit assignment
state representation / partial observability
replay distribution
bootstrap/Q over- or under-estimation
function approximation/generalization
exploration path
```

但必须写：

> `These are follow-up hypotheses, not conclusions from this diagnostic.`

---

# 12. 输出文件

至少：

```text
docs/yc_dqn_policy_level_failure_localization.md

results/yc_dqn_pfpn_definition_check.csv
results/yc_dqn_checkpoint_trajectory_diagnostic.csv
results/yc_dqn_fixed_state_qvalues.csv
results/yc_dqn_validation_state_qvalues.csv
results/yc_dqn_qranking_trajectory.csv
results/yc_dqn_action_frequency_by_checkpoint.csv
results/yc_dqn_vs_ppo_checkpoint_alignment.csv
```

---

# 13. 停止规则

本轮完成以下四项后立即停止：

```text
1. PFP_N 公式/分母口径确认
2. DQN 25/50/75/100K trajectory 定位
3. Q-value ranking failure 定位
4. 与 PPO checkpoint trajectory 做描述性对齐
```

不新增训练。
不新增算法。
不继续历史 provenance 法医审计。
不做新的 stabilization experiment。

最终输出：

```text
POLICY_LEVEL_DIAGNOSTIC_COMPLETE
```
