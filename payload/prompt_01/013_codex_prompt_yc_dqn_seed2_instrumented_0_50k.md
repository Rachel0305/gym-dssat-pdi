# Codex 任务：YC DQN Seed2 0–50K Instrumented Reproduction
## 目标：追踪 25K→50K Q-ranking reversal 的 learning-level cause

## 0. 本轮唯一目标

已知：

- seed2 @25K：高产，N≈192 kg/ha
- seed2 @50K：yield 大幅下降，N=0
- same-state no-stress controls 中，25K→50K 出现明确 `delta_Q_N > 0 -> < 0`
- 已定位为 `CLEAR_Q_RANKING_REVERSAL`
- 旧 training log 没有 per-sample/action-conditioned TD target / TD error

因此本轮只做：

> **在完全冻结原 formal DQN 科学契约的前提下，重新训练 seed2 到 50K，并增加“只读式 instrumentation”，记录每次 optimizer update 的 action-conditioned Q / target / TD error 等信息，用于解释 25K→50K 的 Q-ranking reversal。**

这是一个 mechanism reproduction，不是调参实验。

---

# 1. 科学契约必须与 formal seed2 完全一致

必须复用 formal DQN 配置：

```text
site = YC/YCA
seed = 2
train years = 2004–2013
validation years = 2014–2023
raw 22D observation
16 joint actions:
I=[0,15,30,45]
N=[0,40,80,120]

Mask-aware DQN
network = [256,256,256]
lr = 1e-5
gamma = 0.99
batch_size = 1024
replay_buffer_size = 100000
learning_starts = 1024
train_freq = 4
gradient_steps = 1
target_update_interval = 120
epsilon = 1.0 -> 0.0 linearly over 100000 env steps
weight_decay = 0.001
grad_clip = 10
Double DQN = false
Huber / smooth_l1 loss
uniform replay
CPU engineering choice
```

所有：

```text
reward
mask
action space
state
IC
cultivar
weather-year sampling
physical constraints
random seed
optimizer
initialization
target-network behavior
```

必须与 original formal seed2 一致。

唯一允许新增的是：

> **logging / instrumentation**

不得改变训练行为。

---

# 2. 先做 configuration parity gate

在真正训练前，程序必须自动对比：

```text
formal frozen config
instrumented run config
```

输出：

```text
results/yc_dqn_seed2_instrumented_config_parity.csv
```

至少检查：

```text
seed
network
lr
gamma
batch_size
buffer_size
learning_starts
train_freq
gradient_steps
target interval
epsilon schedule
weight decay
grad clip
double_dqn
action mapping
observation dim
reward identifier/hash if available
mask identifier/hash if available
train years
```

如果任何科学参数不一致：

```text
CONFIG_PARITY_FAILED
```

立即停止。

---

# 3. 只训练到 50K

本轮：

```text
seed = 2 only
max_env_steps = 50000
```

必须保存：

```text
25K checkpoint
50K checkpoint
```

不要训练到 75K/100K。

---

# 4. 必须验证“instrumentation 没有改变训练轨迹”

这是核心 gate。

在：

```text
25K
50K
```

进行与 formal seed2 相同的 deterministic validation。

比较已有 formal seed2：

```text
yield
total I
total N
daily selected action sequence
daily executed action sequence
invalid action
fallback
```

输出：

```text
results/yc_dqn_seed2_instrumented_reproduction_parity.csv
```

优先要求 exact / floating tolerance parity。

如果不能复现：

```text
INSTRUMENTED_REPRODUCTION_PARITY_FAILED
```

则：

- 保留日志；
- 不继续做 root-cause 解释；
- 明确指出 instrumentation run 不能作为 formal trajectory 的机制复现。

不要为了过 parity 而调参。

---

# 5. 每次 optimizer update 保存 per-sample learning diagnostics

对于 sampled minibatch 中每一个 transition，保存：

```text
global_env_step
optimizer_update_index
batch_sample_index

action_index
I_amount
N_amount
N_positive
I_positive

reward
done

chosen_Q = Q_online(s,a)

target_Q
bootstrap_term
next_max_target_Q

td_error_signed = target_Q - chosen_Q
td_error_abs

loss_per_sample
```

Bellman target 必须来自训练中真实使用的 target 计算逻辑。

不要事后重新算一个“理论 target”替代真实训练 target。

---

# 6. 保存必要的 state / mask 信息

对 sampled transition 同时保存：

```text
obs_0 ... obs_21
next_obs_0 ... next_obs_21

current_mask_0 ... current_mask_15
next_mask_0 ... next_mask_15
```

并保存可解释字段：

```text
dap
swfac
nstres
cumulative_I
cumulative_N
```

如果这些字段可从 observation 正确映射，则写出字段名；
如果不能可靠映射，就保留原始 observation，不猜。

---

# 7. 额外记录 Q-family information

对于 sampled current state，至少计算：

```text
best_Q_N_positive_current
best_Q_N_zero_current
delta_Q_N_current

best_Q_I_positive_current
best_Q_I_zero_current
delta_Q_water_current
```

对于 next state，也记录训练 target 中实际用到的：

```text
next_argmax_valid_action
next_max_target_Q
next_action_family_N_positive
```

注意：

- 当前 formal 是 vanilla DQN；
- target action selection / evaluation 以源码真实逻辑为准；
- 不修改成 Double DQN。

---

# 8. 记录 replay sample composition，而不是只看 collection proxy

对每个 optimizer update / 5K窗口，统计真实 sampled minibatch：

```text
sampled_N_positive_fraction
sampled_N_zero_fraction
sampled_I_positive_fraction
sampled_noop_fraction
```

这样直接回答：

> replay training samples 里 N-positive transition 到底有没有变少。

不要只使用 environment collection fraction。

---

# 9. 同时记录 opportunity-conditioned behavior

Claude提出的分母问题本轮顺手解决，但不要单独扩成新实验。

对于 environment collection steps，统计：

```text
n_positive_available = whether any valid N>0 action exists
```

按窗口计算：

```text
opportunity_rate
P(selected N>0 | N>0 available)
```

如果 training runner 能区分：

```text
was_exploration
greedy_action
actual_action
```

再计算：

```text
P(greedy action N>0 | N>0 available)
P(actual action N>0 | N>0 available)
```

这样区分：

```text
Q-policy preference
epsilon exploration behavior
```

---

# 10. 时间窗口

正式汇总窗口固定为：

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

重点：

```text
20–25K
25–30K
30–35K
35–40K
40–45K
45–50K
```

---

# 11. TD / Q 分组分析

至少按以下 action family 分组：

```text
N>0
N=0
```

可进一步：

```text
I>0,N>0
I>0,N=0
I=0,N>0
I=0,N=0
```

每个窗口输出：

```text
sample_count

mean chosen_Q
median chosen_Q

mean target_Q
median target_Q

mean signed_TD_error
median signed_TD_error

mean abs_TD_error
median abs_TD_error

mean reward
mean bootstrap_term
mean next_max_target_Q

mean delta_Q_N_current
fraction(delta_Q_N_current > 0)
```

重点回答：

> 25K→50K 期间，是 N-positive chosen_Q/target 被压低，还是 N-zero family 被抬高，还是两者同时发生？

---

# 12. 特别检查“负 TD error 压低 N-positive Q”假设

对 N>0 samples：

```text
fraction(td_error_signed < 0)
mean td_error_signed
```

跨窗口画出/汇总。

如果 25K→50K：

```text
N>0 samples repeatedly receive negative TD errors
```

而 N=0 没有同样模式，则可描述为：

> repeated negative TD updates are consistent with downward pressure on N-positive Q estimates.

但不要自动升级为最终 root cause。

---

# 13. 特别检查“bootstrap branch 偏移”假设

因为：

```text
double_dqn = false
```

检查：

```text
next_argmax_valid_action
```

在 25K→50K 期间是否越来越偏向：

```text
N=0 family
```

并比较：

```text
mean next_max_target_Q when next argmax is N=0
mean next_max_target_Q when next argmax is N>0
```

如果有系统性变化，只写：

> consistent with bootstrap-branch drift / maximization-bias hypothesis

不要仅凭 vanilla DQN 就宣布 overestimation 是根因。

---

# 14. 与已知 fixed-state Q reversal 对齐

训练完成后，使用已知的 seed2 fixed-state no-stress panel：

```text
same 10 states from 011 diagnostic
```

分别输入：

```text
instrumented 25K
instrumented 50K
```

确认是否复现：

```text
10/10 delta_Q_N positive -> negative
```

输出：

```text
results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv
```

若 reproduction parity 成功但 fixed-state reversal 不复现：

必须报告，不得隐藏。

---

# 15. 输出文件

至少：

```text
docs/yc_dqn_seed2_0_50k_instrumented_learning_diagnostic.md

results/yc_dqn_seed2_instrumented_config_parity.csv
results/yc_dqn_seed2_instrumented_reproduction_parity.csv

results/yc_dqn_seed2_per_sample_td_log.csv
results/yc_dqn_seed2_replay_sample_composition.csv
results/yc_dqn_seed2_opportunity_conditioned_behavior.csv
results/yc_dqn_seed2_td_q_window_summary.csv
results/yc_dqn_seed2_bootstrap_branch_summary.csv
results/yc_dqn_seed2_instrumented_fixed_state_qreversal.csv
results/yc_dqn_seed2_learning_cause_evidence.csv
```

如果 per-sample log 太大，可以：

- CSV.gz
- parquet

但必须保证可读取并记录格式。

---

# 16. 最终必须回答六个问题

1. Instrumented run 是否复现 formal seed2 的 25K / 50K trajectory？
2. 真实 sampled replay minibatch 中，N-positive samples 在 25K→50K 是否减少？
3. N-positive vs N=0 的 target_Q / chosen_Q / signed TD error 是否发生系统性分化？
4. 是否存在 repeated negative TD error 对 N-positive Q 的持续下压？
5. next-state bootstrap argmax 是否逐渐偏向 N=0 branch？
6. 目前最有证据支持的 learning-level explanation 是什么？

---

# 17. 证据等级

每个候选解释必须标记：

```text
SUPPORTED
PARTIALLY_SUPPORTED
NOT_SUPPORTED
INSUFFICIENT_EVIDENCE
```

允许的候选：

```text
A. replay-sample composition shift
B. repeated negative TD updates on N-positive actions
C. N=0 target/bootstrap branch upward drift
D. vanilla-DQN bootstrap/maximization-bias-consistent pattern
E. opportunity-conditioned policy preference collapse
F. none of the above / unresolved
```

---

# 18. 最重要的边界

即使观察到：

```text
negative TD on N-positive
N=0 bootstrap dominance
```

也不要直接写：

```text
“root cause definitively proven”
```

因为这是一个单-seed mechanism reproduction。

更合适：

> `The instrumented reproduction supports X as the most plausible learning-level mechanism for the observed seed2 25K→50K Q-ranking reversal.`

---

# 19. 停止规则

完成 seed2 0–50K instrumented reproduction 后立即停止。

不要扩展到：

```text
seed0
seed1
75K
100K
PPO
Double DQN
reward redesign
state redesign
hyperparameter tuning
新算法
```

最终输出：

```text
SEED2_INSTRUMENTED_LEARNING_DIAGNOSTIC_COMPLETE
```
