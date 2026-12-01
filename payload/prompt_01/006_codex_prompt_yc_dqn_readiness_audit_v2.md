# Codex 任务：YC matched PPO–DQN 对照前的 DQN readiness audit（只读，不训练）

## 0. 背景与目的

当前 YC/YCA 联合水氮 PPO 已出现明显的 seed-dependent 策略差异、部分 checkpoint 后期退化和稀疏/no-op 行为。

已有文献 *A comparative study of deep reinforcement learning for crop production management*（Balderas et al., 2025）在 gym-DSSAT 中报告：PPO 在单独施肥/灌溉任务上优于 DQN，但在 mixed fertilization + irrigation task 中 DQN 优于 PPO；该研究同时明确存在两个限制：
1. 使用默认/未系统调优的超参数；
2. 没有做 training-seed 层面的系统稳定性比较。

因此我们下一步想做的不是“PPO 不行就换 DQN”，而是一个干净的算法诊断：

> 在完全相同的 YC state / reward / action grid / constraints / train-validation contract 下，未特殊修复的 PPO 与 DQN 是否表现出相同的 seed instability / late degradation？

但在训练 DQN 前，先审计代码库里是否已有可复用的 DQN 管线，以及它是否真的与当前 YC PPO 契约兼容。

本轮 **只读审计，不训练模型，不修改正式代码**。

---

# 1. 优先审计现有 DQN 路径

重点检查但不限于：

```text
src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py
```

以及它 import / 调用的所有 DQN 相关模块、wrapper、env、reward、evaluation 脚本。

请搜索代码库中：

```text
DQN
dqn
q_network
replay_buffer
epsilon
target_network
action_mask
mask
032
```

回答：

- 当前是否已有可运行 DQN；
- 用的是 SB3 DQN、项目自定义 DQN，还是其他实现；
- 是否曾在 YC/YCA 上跑过；
- 是否保存过 checkpoint / evaluation / daily outputs；
- 是否能直接复用当前 gym-DSSAT + YC 环境。

输出所有关键文件路径和依赖关系。

---

# 2. 与当前 YC PPO 实验契约逐项对齐

把“当前正式 YC Original PPO”作为 reference contract。

逐项比较 DQN 现有实现是否一致。

至少审计：

```text
site = YC/YCA
train years = 2004–2013
validation years = 2014–2023
IC contract = 当前 YC lowIC
cultivar = 当前 YC calibrated cultivar
observation schema
observation preprocessing
SWFAC/NSTRES direction/flip
reward function
reward scale
action grid
daily action caps
seasonal budgets
minimum interval
I action window
N action window
staged irrigation reserve / guardrail
episode termination
weather selection
seed handling
evaluation years
evaluation deterministic/stochastic policy
output metrics
daily-output format
checkpoint format
```

生成：

```text
results/yc_dqn_readiness_contract_audit.csv
```

字段至少：

```text
component
ppo_reference
dqn_current
match_status
evidence_file
evidence_code
required_change
```

`match_status` 只能用：

```text
MATCH
PARTIAL
MISMATCH
NOT_IMPLEMENTED
UNKNOWN
```

不要靠文件名猜一致。

---

# 3. 重点审计 16-action 联合动作空间

当前 matched comparison 必须保持 PPO 的动作空间不变：

```text
I = [0, 15, 30, 45] mm
N = [0, 40, 80, 120] kg/ha
16 joint actions
```

确认现有 DQN：

- 是否原生支持这个 16-action discrete grid；
- action index → `(I,N)` 是否与 PPO 完全一致；
- 是否存在旧 9-action / 25-action / continuous-discretization 逻辑；
- 若存在旧 grid，不能直接拿来做 matched comparison；
- 需要改动多少代码才能严格共享当前 16-action mapping。

输出完整映射对照。

---

# 4. 最关键：DQN 与 action masking 是否真正兼容

不要只检查 evaluation 时能不能 mask。

DQN 若用于当前 constrained YC 环境，必须审计以下三个阶段：

## 4.1 ε-greedy exploration

当随机探索时：

- 是否只从 `valid actions` 中采样？
- 还是可能采到 invalid action 后再由 wrapper fallback/no-op？

如果会采 invalid action，这会改变训练分布，不能视为与 MaskablePPO 公平匹配。

## 4.2 greedy action selection

当选：

```text
argmax Q(s,a)
```

时：

- 是否对 invalid actions 做 mask？
- 如何处理 mask？
- 是否可能让一个 invalid action 因 Q 值最高而被 wrapper 强制成 no-op？

## 4.3 Bellman target

计算：

```text
max_a' Q_target(s', a')
```

时必须特别检查：

- max 是否只在 next-state valid actions 上计算；
- 还是把 invalid next actions 也放进 max；

如果 invalid actions 参与 target max，则即使最终执行时有 wrapper mask，Q-learning target 仍可能被非法动作污染。

这是本轮 readiness audit 的最高优先级之一。

明确给出：

```text
exploration_mask_safe = yes/no/unknown
greedy_mask_safe = yes/no/unknown
bellman_target_mask_safe = yes/no/unknown
```

如果任何一项为 no，不要训练 matched DQN；先报告需要的最小 adapter。

---

# 5. Reward 完全一致性

matched PPO–DQN 对照必须用**当前 YC PPO 正在用的同一 reward**，不能因为旧 DQN 脚本有自己的 reward 就直接复用旧版本。

审计：

- DQN 当前 reward 来源；
- PPO 当前 reward 来源；
- 每一步的 reward 是否完全相同；
- terminal yield reward 是否相同；
- irrigation / N cost 是否相同；
- stress-aware bonus/penalty 是否相同；
- SWFAC guardrail 是否相同；
- reward normalization / clipping 是否存在；
- γ 不同不算 reward function 不同，但必须单独记录。

如果 reward 不一致，标记：

```text
MISMATCH — must share PPO environment reward for matched comparison
```

不要自动改。

---

# 6. Observation / state 一致性

核对 DQN 能否读取与 PPO 完全相同的 observation vector。

尤其确认：

```text
dap
istage
swfac
nstres
topwt
grnwt
xlai
totir
cumsumfert
```

以及当前实际代码中所有其他字段。

检查：

- 维数；
- 顺序；
- scaling；
- raw vs normalized；
- SWFAC/NSTRES flip；
- missing/default values；
- 是否含历史/累积量。

如果 DQN 使用另一套 state，不算 matched comparison。

---

# 7. 训练预算能否公平匹配

不要强迫 PPO 与 DQN 使用相同“超参数数字”，但要尽量匹配 **environment interaction budget**。

审计当前 DQN 是按：

```text
timesteps
episodes
gradient updates
```

哪个单位训练。

回答：

- 是否能精确保存到约 25K / 50K / 75K / 100K environment steps；
- replay-buffer learning-starts 会导致多少步之前不更新；
- 每个 env step 的 gradient updates 数量；
- target network 更新周期；
- 是否支持固定训练 seed；
- 100K env interactions 是否对 DQN 足以形成一个有意义的第一轮 comparator，还是现有实现/历史配置明确需要不同预算。

不要根据 YC 结果调训练长度。

如果推荐不同训练 budget，必须给出**算法机制/已有配置**依据，而不能看到结果后再加步数。

---

# 8. DQN 自身超参数来源与冻结原则

列出现有 DQN 的关键参数：

```text
learning_rate
gamma
batch_size
buffer_size
learning_starts
train_freq
gradient_steps
target_update_interval
exploration_initial_eps
exploration_final_eps
exploration_fraction / decay
network architecture
optimizer
```

并标记每项来源：

```text
existing_project_config
SB3_default
prior_project_experiment
literature
unknown
```

目标不是调参，而是找到一个**事前可辩护、冻结的 DQN configuration**。

优先顺序：

1. 当前项目已有、与 16-action YC 契约兼容且曾通过 smoke test 的配置；
2. 若没有，再考虑 SB3 / 既有文献配置；
3. 不允许根据这次 YC 结果做后验调参。

---

# 9. Evaluation contract

matched DQN 的正式 validation 要尽量和 PPO 对齐。

审计能否做到：

```text
validation years = 2014–2023
same weather files
same IC/cultivar
same physical constraints
same metrics
same 25K/50K/75K/100K checkpoints
same three seeds
same daily outputs
same Summary.OUT efficiency replay
```

DQN 的 greedy evaluation 可以作为算法自然的 deterministic policy，但必须清楚记录：

```text
DQN eval = epsilon 0 / greedy argmax Q
PPO eval = current frozen deterministic masked argmax
```

不要为了表面一致而把 PPO 或 DQN 的正式 evaluation 定义临时改掉。

---

# 10. 旧 DQN 历史实验只做 inventory，不当作已确认旁证

Claude/ChatGPT 过去都曾有“旧 DQN 好像也前期好、后期崩”的印象。

本轮不要采信这个印象。

请在代码库中搜索旧 DQN runs：

- run ID；
- site；
- seed；
- checkpoint；
- reward；
- yield；
- irrigation；
- N；
- training logs；
- daily outputs。

生成：

```text
results/yc_historical_dqn_inventory.csv
```

只回答：

```text
historical evidence available = yes/no
sufficient for checkpoint re-audit = yes/no
```

如果数据足够，可指出未来能否复用来做只读回顾。

**本轮不要直接下结论说旧 DQN 也有 late collapse，除非现成数据已经明确支持。**

---

# 11. 最终 readiness 分类

只能给出以下之一：

## READY

现有 DQN 已能在不改变核心实验契约的情况下直接进行 matched YC comparison。

## READY_WITH_MINIMAL_ADAPTER

核心 DQN 可复用，但需要少量工程适配，例如：

- 16-action mapping；
- mask-safe ε-greedy；
- masked Bellman target；
- checkpoint/evaluation output adapter。

必须逐项列出适配内容。

## NOT_READY

现有 DQN 与当前 YC PPO contract 差异太大，不能直接作为 matched comparator。

必须说明卡点。

---

# 12. 若可行，给出“下一轮 matched PPO–DQN 实验设计草案”，但不要执行

如果分类为 READY 或 READY_WITH_MINIMAL_ADAPTER，报告最后给一个简短的 next-run plan。

原则：

```text
PPO = 当前 Original PPO，完全不修
DQN = 事前冻结配置，不针对 YC 结果调参

same site
same train years
same validation years
same lowIC
same cultivar
same observation
same reward
same 16-action grid
same constraints
same weather domain（先用 Original domain，不加 augmentation）
same 3 training seeds
same environment interaction budget 尽可能匹配
same checkpoint evaluation points
```

核心研究问题只允许是：

> 在同一任务契约下，PPO 与 DQN 是否表现出不同的 seed robustness、late-training stability 和管理策略行为？

不要同时测试 augmentation。
不要同时修 PPO。
不要同时调 reward。
不要同时换 state。
不要同时换 action space。

---

# 13. matched comparison 后未来要看的核心指标（仅规划）

若后续真的训练，预先建议记录：

```text
Yield
Irrigation
N
PFP_N
WP_ET
Reward
seed variance
best vs final checkpoint
late degradation
action sparsity
stress-response behavior
```

PPO 侧额外：

```text
policy entropy
action probabilities
state discrimination
```

DQN 侧对应记录：

```text
Q-value margins
top1-top2 Q gap
epsilon
TD loss
mean/max Q
target Q
action frequencies
```

这样才能比较：

- PPO 是不是过度 concentration；
- DQN 是不是 Q 值也错误锁定；
- 两者是否都出现 state-discrimination 丢失。

---

# 14. 输出

新建独立只读审计目录，例如：

```text
experiments/<new_id>_yc_dqn_readiness_audit/
```

至少生成：

```text
docs/yc_dqn_readiness_audit.md
results/yc_dqn_readiness_contract_audit.csv
results/yc_dqn_action_mask_audit.csv
results/yc_dqn_hyperparameter_inventory.csv
results/yc_historical_dqn_inventory.csv
```

如果有必要再生成：

```text
results/yc_dqn_action_grid_mapping.csv
results/yc_dqn_code_dependency_map.csv
```

不要覆盖任何正式 PPO/DQN 历史结果。

---

# 15. 最终报告必须回答的 12 个问题

```text
1. 代码库里是否已有真正可运行的 DQN 管线？
2. 032 系列 DQN 现在还能否接 YC？
3. 它是否能严格共享当前 PPO observation？
4. 它是否能严格共享当前 PPO reward？
5. 它是否支持当前 16-action I×N grid？
6. ε-greedy exploration 是否 mask-safe？
7. greedy argmax 是否 mask-safe？
8. Bellman target max 是否 mask-safe？
9. replay buffer 记录的 action 是否与 wrapper 真正执行并产生 reward/next_state 的 action 一致？
10. DQN 与 PPO 是否能按 environment interactions 做合理预算匹配？
11. 现有 DQN 超参数能否在看结果前冻结？
12. 旧 DQN 数据是否足够做历史只读复核？
13. readiness = READY / READY_WITH_MINIMAL_ADAPTER / NOT_READY？
```

最后给一句明确建议：

```text
Proceed to matched PPO–DQN comparison: YES / NO
```

并给理由。

---

# 16. 最后强调

这不是“PPO 做不出来所以换算法”。

本轮要建立的是一个可发表、可解释的实验逻辑：

> 已有 gym-DSSAT 文献报告 PPO 在联合水氮任务下可能出现极端稀疏动作，而 DQN 在同一类 mixed task 中表现更好；但该文献未系统检验 training-seed robustness，也未回答这种失败究竟是 PPO-specific 还是 task/formulation-level。我们因此先审计并建立严格 matched 的 PPO–DQN 对照条件，再决定是否值得训练。

只做 readiness audit。
不要训练。
不要改正式实验。

---

# 4.4 Replay buffer action–effect consistency

除 exploration mask、greedy mask、Bellman target mask 外，再检查 replay buffer 中 transition 的动作与环境真实执行动作是否一致。

DQN 的 replay buffer 通常记录：

```text
(state, action, reward, next_state, done)
```

需要确认：

- policy proposal action 是什么；
- wrapper / safety layer 是否可能把该 action 改成 fallback/no-op 或其他动作；
- replay buffer 最终存入的 action 是“原始 proposal action”还是“wrapper 实际执行 action”；
- daily log 中记录的 executed action 是否与 replay buffer action 一致；
- reward 和 next_state 是否确实由 replay buffer 里记录的那个 action 产生。

至少抽取若干现有 smoke-test / historical DQN transitions 做逐步核对；如果现有历史 replay buffer 不可直接读取，则通过代码路径静态审计确认 action 写入位置和 wrapper 生效顺序。

必须给出：

```text
buffer_action_matches_executed_action = yes/no/unknown
```

并附：

```text
evidence_file
evidence_function
proposal_action
executed_action
buffer_action
daily_log_action
fallback_triggered
```

如果发现：

```text
buffer action != executed action
```

则 readiness 直接不得判为 READY；至少标记为：

```text
READY_WITH_MINIMAL_ADAPTER
```

并要求后续 DQN 训练前修复 action–effect mismatch。

如果前面的 exploration/greedy mask 已保证训练期间只可能选择 valid action，且历史记录中 fallback 从未触发，则本项可基于代码路径 + 日志证明判定 PASS，不需要无限扩大审计。



## Audit 封板条件

本轮 readiness audit 只要求把以下 4 个底层一致性问题查清：

```text
1. exploration 只从合法动作中采样
2. greedy argmax 只在合法动作中选择
3. Bellman target 的 max Q 只在 next-state 合法动作中计算
4. replay buffer action 与真实 executed action / reward / next_state 一致
```

这 4 条 + state/reward/action-grid/训练验证契约审计完成后，**停止扩展新的 readiness 检查项**。

若达到 READY 或 READY_WITH_MINIMAL_ADAPTER，则下一步直接进入 matched PPO–DQN 实验设计，不再继续无限递归式审计。
