# Codex 任务：YC Formal DQN Config Freeze（正式训练前参数冻结）

## 0. 本轮目的

上一轮已经完成：

- DQN readiness audit：`READY_WITH_MINIMAL_ADAPTER`
- YC 16-action daily adapter + smoke：`READY_FOR_FORMAL_CONFIG_FREEZE`
- attempt provenance gap：`closed`

因此本轮**不再审计 adapter，不再重跑 smoke，不训练 DQN**。

本轮唯一目标：

> **在看到任何正式 YC DQN 训练结果之前，把 formal DQN 的配置、训练预算、seed、checkpoint 和评估口径全部写死。**

完成后，下一轮才允许正式跑 3-seed DQN。

---

# 1. 严格禁止

本轮禁止：

```text
正式 DQN training
任何 25K/50K/75K/100K 训练
PPO-vs-DQN 结果比较
根据 YC reward/yield 调参
搜索“哪个超参数跑得最好”
augmentation / G×E
修改 reward
修改 observation
修改 action space
修改 safety/mask contract
修改 PPO
```

可以：

```text
读取历史配置/runner/manifest
读取 031_13 / 031_15 的具体超参数
读取 032 / 029 的超参数作为 provenance
生成 formal config / manifest / report
为后续训练准备 runner，但不得启动正式训练
```

---

# 2. 固定 matched-comparison 科学契约

Formal DQN 必须继续使用已经 smoke PASS 的 YC adapter contract：

```text
Site: YCA / YC
IC: lowIC
Train years: 2004–2013
Validation years: 2014–2023
Observation: current raw daily observation
Forecast: none
Normalization: none

Actions:
I = [0, 15, 30, 45] mm
N = [0, 40, 80, 120] kg/ha
16 joint actions, row-major

Daily cap:
I <= 45 mm/day
N <= 120 kg/ha/day

Minimum intervals:
I = 7 days
N = 7 days

Windows:
I DAP 1–120
N DAP 1–90

I constraints:
DAP<=30: cumulative I <=75
DAP<=60: cumulative I <=150
DAP<=90: cumulative I <=195
full season I <=240
late reserve =45

N season cap:
<=250 kg/ha

Reward/safety:
exact same current PPO wrapper chain already validated in smoke
```

不要重新实现这些契约；直接复用 226 smoke 已验证的 adapter / wrapper chain。

---

# 3. Formal comparison budget 现在冻结

为了与当前 PPO trajectory 对齐，formal DQN 固定：

```text
formal env interaction budget = 100,000 env steps per seed
seeds = [0, 1, 2]
checkpoints = [25,000, 50,000, 75,000, 100,000]
formal report checkpoint = 100,000
```

如果当前 PPO 的正式 seed ID 并非 `[0,1,2]`：

> 读取现有 PPO 3-seed manifest，使用完全相同的 seed IDs，并在报告中说明。

不要根据 DQN 表现增加训练步数。

---

# 4. 第一任务：核对 031_13 / 031_15 的 “literature_dqn” 标签

读取：

```text
031_13
031_15
```

以及与它们关联的 config / runner / manifest / result metadata。

提取至少：

```text
learning_rate
gamma
batch_size
network_architecture
optimizer
replay_buffer_capacity
learning_starts
train_frequency
gradient_steps
target_update_frequency
epsilon_start
epsilon_end
epsilon_decay rule/fraction/steps
weight_decay
gradient_clip
loss
device
```

然后与我们已经核实过的 Balderas et al. 2025 DQN 明确报告值逐项比较。

已核实的 Balderas 2025 明确值：

```text
learning_rate = 1e-5
gamma = 0.99
batch_size = 1024
network = [256, 256, 256]
exploration = epsilon-greedy
training = 4000 episodes in that paper
```

重要：

- 不要把论文没明确报告的参数硬说成“来自文献”。
- `4000 episodes` 是论文自己的训练预算，**本项目 formal matched comparison 不采用它**；本项目为了和 PPO 同口径，使用 100K env steps。
- 如果 031_13 / 031_15 只有部分参数与文献一致，必须写“partial match”，不能写“literature config fully matched”。

生成：

```text
results/yc_dqn_literature_config_crosscheck.csv
```

字段至少：

```text
parameter
031_13_value
031_15_value
Balderas_2025_value
match_status
source_status
notes
```

`source_status` 只能使用：

```text
EXPLICITLY_REPORTED_IN_PAPER
HISTORICAL_PROJECT_VALUE
ALGORITHM_DEFAULT
ENGINEERING_CHOICE
UNKNOWN
```

---

# 5. Formal 超参数选择规则：必须按预注册优先级执行

不要现场凭感觉挑参数。

按下面优先级冻结。

## Tier A：论文明确报告且与当前 custom mask-aware DQN 兼容

直接采用 Balderas 2025 已明确报告值：

```text
learning_rate = 1e-5
gamma = 0.99
batch_size = 1024
network = [256, 256, 256]
exploration family = epsilon-greedy
```

原因：

> 这是已发表的 crop water–N mixed-task DQN 配置来源，不是根据当前 YC 表现后调出来的。

如果 custom `MaskAwareDQN` 当前不支持其中某项，只允许做实现适配，不允许换成“看起来更好”的值。

---

## Tier B：论文未明确报告，但 031_13 / 031_15 有稳定历史值

对于论文未明确给出的参数：

```text
replay buffer
learning starts
train frequency
gradient steps
target update
epsilon start/end/decay details
weight decay
gradient clip
loss
```

优先使用 `031_13 / 031_15` 的共同历史值，前提：

1. 两个 run 值一致；
2. 代码含义明确；
3. 与当前 mask-aware DQN 实现兼容；
4. 不需要看 YC 正式结果决定。

此类参数必须标记：

```text
HISTORICAL_PROJECT_VALUE
```

除非仓库中有明确 provenance 证明来自某篇论文，否则不能标记为 literature。

---

## Tier C：031_13 / 031_15 不一致或缺失

如果某个参数：

```text
031_13 != 031_15
```

或根本没有记录，则：

1. 不训练；
2. 查现有 `032` historical config 是否有一个固定、已长期使用的工程默认值；
3. 如果有，使用它并标记 `HISTORICAL_PROJECT_VALUE`；
4. 如果没有，再使用 `MaskAwareDQN 029` 当前算法默认值，并标记 `ALGORITHM_DEFAULT`；
5. 如果仍无法决定，标记 `UNRESOLVED`，本轮最终 verdict 必须为 `NO`。

禁止因为“哪个更可能表现好”来选。

---

# 6. 关键：epsilon schedule 必须明确写死

Formal config 里不能只写：

```text
epsilon-greedy
```

必须明确：

```text
epsilon_start
epsilon_end
decay_type
decay_duration_steps or decay_fraction
epsilon_after_decay
```

如果历史 031_13/031_15 使用：

```text
1.0 -> 0.0 over full training
```

则按实际代码核实后写死。

如果不是，则记录真实值。

禁止留成 runtime 默认值。

---

# 7. Replay / update schedule 必须明确写死

必须冻结：

```text
replay_capacity
learning_starts
batch_size
train_frequency
gradient_steps_per_update
target_sync_frequency
```

并检查一个基本工程条件：

```text
learning_starts >= batch_size
```

如果历史配置不是这样，但实现允许正常工作，记录真实逻辑，不要擅自“优化”。

---

# 8. Network / optimizer 必须明确写死

Formal manifest 中必须包含：

```text
network layers
activation
optimizer
learning rate
weight decay
loss function
gradient clipping
device
```

如果某项来自代码默认值，也必须显式展开，不能留成隐式 default。

---

# 9. 训练数据调度必须冻结

Formal DQN 必须和 Original PPO 使用相同的训练年份池：

```text
2004–2013
```

需要明确：

```text
year sampling/cycling order
whether shuffled
whether balanced
whether episode resets at year boundaries
seed controls what randomness
```

原则：

> DQN 与 Original PPO 应共享相同的 training-domain contract，不引入额外 weather augmentation。

如果 PPO 的 actual year scheduling 能直接复用，优先复用。

---

# 10. Evaluation protocol 必须冻结

Formal DQN 的 validation：

```text
2014–2023
```

每个 checkpoint、每个 seed 均用同一套 deterministic evaluation：

```text
epsilon = 0
masked greedy
same action mask
same reward/safety wrapper
same validation years
same metrics
```

至少输出：

```text
yield
irrigation
nitrogen
PFP_N
WP_ET
NUE（如果当前 pipeline 可一致计算）
```

禁止因为某 seed 表现不好改 stochastic/deterministic evaluation。

---

# 11. Formal output protocol

每个 seed：

```text
seed_0/
seed_1/
seed_2/
```

每个 checkpoint：

```text
25K
50K
75K
100K
```

至少保留：

```text
model checkpoint
training provenance
training log
validation daily logs
validation summary
action distribution / action sequence
config snapshot
code hash / git hash if available
```

失败 seed 也必须保留，禁止删除。

---

# 12. Formal config 文件

生成唯一正式配置，例如：

```text
configs/yc_mask_aware_dqn_formal_227_00.json
```

或项目编号按当前仓库顺延。

这个 config 必须包含：

```text
scientific contract
DQN hyperparameters
seed list
100K budget
checkpoint schedule
training year schedule
validation years
evaluation mode
output paths
source/provenance per parameter
```

同时生成：

```text
results/yc_dqn_formal_hyperparameter_freeze.csv
```

字段：

```text
parameter
formal_value
source_type
source_reference
rationale
locked_before_formal_training
```

所有行：

```text
locked_before_formal_training = True
```

---

# 13. 生成 freeze report

生成：

```text
docs/yc_dqn_formal_config_freeze_report.md
```

必须回答：

1. `031_13 / 031_15` 是否真的完整匹配 Balderas 2025？
2. 哪些参数来自论文明确报告？
3. 哪些参数只是历史项目值？
4. 哪些参数来自算法默认值？
5. 是否存在任何 unresolved 参数？
6. 正式 training budget 是否固定为 100K/seed？
7. seeds 是否与 PPO 对齐？
8. checkpoints 是否固定为 25/50/75/100K？
9. train/validation 年份是否固定？
10. deterministic masked-greedy evaluation 是否固定？
11. 是否在看到任何 formal YC DQN 结果之前完成冻结？
12. 是否允许进入正式训练？

---

# 14. 最终 readiness gate

只有同时满足：

```text
all formal hyperparameters explicit
all hyperparameters have provenance
no unresolved parameter
100K budget frozen
seed list frozen
checkpoint list frozen
train/validation years frozen
evaluation protocol frozen
adapter contract unchanged
no formal DQN training performed
```

才输出：

```text
READY_FOR_FORMAL_DQN_TRAINING
Proceed to formal 3-seed DQN training: YES
```

否则：

```text
FORMAL_CONFIG_NOT_READY
Proceed to formal 3-seed DQN training: NO
```

---

# 15. 本轮最重要的科学纪律

Formal config freeze 的目的不是选“最可能赢 PPO”的 DQN。

而是：

> **在不知道正式结果的情况下，选择一个来源清楚、事前固定、可辩护的 DQN 配置。**

以后如果 DQN 表现差，也不能回头偷偷换参数把它调赢；
如果未来要做 DQN tuning，必须作为一个新的、明确标注的 algorithm-specific stabilization experiment，而不能覆盖这次 baseline comparison。

本轮完成后停止，不启动训练。
