# Codex 任务：YC Formal 3-Seed Mask-Aware DQN Training（正式训练）

## 目标

这次不是 audit、smoke 或 config freeze。

> **这次必须真正完成 YC Formal DQN 的 3-seed 正式训练。**

前置条件已经完成：
- readiness audit：PASS
- 16-action daily adapter smoke：PASS
- provenance：closed
- formal config freeze：`READY_FOR_FORMAL_DQN_TRAINING`

唯一权威配置：
`configs/yc_mask_aware_dqn_formal_227_00.json`

本任务必须：
1. 把 frozen formal parameters 接进 mask-aware DQN；
2. 做最小 runtime parity 检查；
3. parity PASS 后，**同一任务中立即训练 seed 0/1/2，各 100K env steps**；
4. 保存 25K/50K/75K/100K checkpoints；
5. 每个 checkpoint 在 2014–2023 做 deterministic masked-greedy validation；
6. 输出完整结果和 matched PPO descriptive comparison。

不得再次停在“READY，可以下一步训练”。

---

## 1. Scientific contract 不得改

固定使用 freeze config：

- Site: YC/YCA
- lowIC
- train: 2004–2013
- validation: 2014–2023
- raw daily observation，22 dim
- no normalization
- no forecast
- no weather augmentation
- actions: I=[0,15,30,45] × N=[0,40,80,120]，16 joint actions，row-major
- I daily max=45
- N daily max=120
- I/N min interval=7 days
- I DAP window=1–120
- N DAP window=1–90
- staged I caps=75/150/195/240 mm
- late reserve=45 mm
- N season cap=250 kg/ha
- reward/safety：沿用已通过 226 smoke 的 current 055-style wrapper / 040_28 / 040_36 chain

禁止改 state、reward、action space、mask、safety、年份域。

---

## 2. Frozen formal DQN 参数

严格使用：

```text
learning_rate = 1e-5
gamma = 0.99
batch_size = 1024
network = [256,256,256]
activation = ReLU
optimizer = Adam

replay_capacity = 100000
learning_starts = 1024

train_frequency = 4 env steps
gradient_steps_per_update = 1
target_sync_frequency = 120 env steps

epsilon_start = 1.0
epsilon_end = 0.0
epsilon_decay_type = linear
epsilon_decay_duration = 100000 env steps
epsilon_after_decay = 0.0

weight_decay = 0.001
gradient_clip_norm = 10.0
loss = smooth_l1_huber
replay_sampling = uniform_with_replacement
double_dqn = false
device = cpu
```

不得根据结果改参数。

---

## 3. 只允许做 parameter plumbing

如果现有 029 core 还固定为 32→32 或没有暴露正式参数，只允许做机械接线：

- QNetwork 支持 `[256,256,256]`
- Adam 传入 `weight_decay=0.001`
- 显式传入 lr/gamma/batch/replay/learning_starts
- 显式实现 train_frequency=4
- gradient_steps=1
- target_sync=120
- 100K epsilon linear schedule
- 保存 formal config / git / code provenance

优先保持向后兼容，不破坏历史 029/226 行为。

这些是 engineering plumbing，不是调参。

---

## 4. Runtime parity：PASS 后必须立即训练

正式训练前做一次极小检查，比较实际 runtime 与 freeze config：

```text
network == [256,256,256]
lr == 1e-5
gamma == 0.99
batch == 1024
replay_capacity == 100000
learning_starts == 1024
train_frequency == 4
target_sync == 120
epsilon == 1.0 -> 0.0 over 100000
weight_decay == 0.001
action_dim == 16
observation_dim == frozen config
mask-safe exploration active
mask-safe greedy active
masked Bellman target active
```

生成：
`formal_runtime_config_parity.csv`

只有 mismatch 才停止。

**全部 PASS 后，不得返回 READY；立即在同一任务启动正式训练。**

---

## 5. 正式训练

Seeds：
`[0,1,2]`

每 seed：
`100000 env interaction steps`

Checkpoints：
`25000, 50000, 75000, 100000`

训练年份：
`2004–2013`

年份调度：
- uniform random with replacement per episode
- episode reset at year boundary
- seed-controlled RNG
- no augmentation

seed 至少控制：
- network initialization
- year sampling
- epsilon exploration
- replay sampling

---

## 6. 每个 checkpoint 都正式验证

总共：
`3 seeds × 4 checkpoints = 12 evaluations`

Validation：
`2014–2023`

固定：
- epsilon=0
- deterministic=true
- masked greedy
- same action mask
- same safety/reward wrapper
- same validation years

不得因为 seed 表现差改成 stochastic evaluation。

---

## 7. 必须保存的结果

每个 seed × checkpoint × year：

- yield
- total irrigation
- total nitrogen
- PFP_N
- WP_ET
- NUE if consistently available

同时保留 daily：
- action index
- I/N action
- masks
- fallback
- cumulative I/N
- stress
- reward

WP_ET 必须走现有 Summary.OUT / ETCP 一致口径，不从 daily CSV 猜。

---

## 8. 失败结果必须保留

不准：
- 换 seed
- 重跑到满意
- 删除失败 checkpoint
- 只报最好 seed
- 坏 seed 延长训练
- 根据结果重新调参

如果发生纯工程 runtime error：
- 保留 failed attempt
- 只修工程 bug
- 记录修改
- scientific/hyperparameter freeze 不变

---

## 9. 输出目录

使用：

`benchmark_results/227_00_yc_mask_aware_dqn_formal/`

至少：

```text
seed_0/
seed_1/
seed_2/
```

每 seed 保存：
- checkpoints
- training log
- provenance
- validation daily logs
- validation summary
- config snapshot
- code/git state
- failed attempt log if any

---

## 10. 汇总文件

训练结束后生成：

- `results/yc_dqn_formal_checkpoint_summary.csv`
- `results/yc_dqn_formal_seed_summary.csv`
- `results/yc_dqn_formal_validation_yearly.csv`
- `results/yc_dqn_formal_action_summary.csv`
- `docs/yc_dqn_formal_training_report.md`

checkpoint summary 至少：

```text
seed
checkpoint
mean_yield
sd_yield
mean_irrigation
mean_nitrogen
mean_PFP_N
mean_WP_ET
mean_NUE_if_available
invalid_action_count
fallback_count
```

seed summary 至少：

```text
seed
yield_25K
yield_50K
yield_75K
yield_100K
I_100K
N_100K
PFP_N_100K
WP_ET_100K
```

可以描述 best checkpoint，但不得拿它代替正式 100K report checkpoint。

---

## 11. 只读 PPO matched comparison

DQN 全部训练完成后，可读取现有 Original PPO 3-seed results 做 matched descriptive comparison。

不得：
- 重训 PPO
- 修改 PPO
- 重新挑 PPO checkpoint
- cherry-pick seed

优先按：
- same seed
- same 25/50/75/100K
- same validation years
- same 100K report checkpoint

生成：
`results/yc_ppo_vs_dqn_matched_checkpoint_comparison.csv`

---

## 12. 最终报告必须直接回答

1. 三个 DQN seed 是否都完成 100K？
2. 12 个 checkpoint evaluations 是否都完成？
3. invalid action / fallback 是否为 0？
4. 100K 时三个 seed 的 yield/I/N/PFP_N/WP_ET 分别是多少？
5. DQN 是否存在 seed-dependent instability？
6. 是否出现“先学会后退化”？
7. 是否存在从未进入好 basin 的 seed？
8. DQN vs Original PPO：
   - mean yield
   - seed variance
   - trajectory stability
9. 当前证据更支持：
   - PPO-specific instability
   - shared RL/task instability
   - mixed/inconclusive
10. 是否值得继续 algorithm-specific stabilization？

---

## 13. 允许提前停止的唯一情况

只有：
- runtime config 无法与 frozen config 一致
- 无法恢复的代码错误
- DSSAT/env 不可恢复错误
- 磁盘/系统资源阻断

才允许输出：

`FORMAL_DQN_TRAINING_BLOCKED`

并报告已完成进度和阻断原因。

不得因为：
- “还需要再审计”
- “已经准备好，下一步可以训练”
- “建议先做另一个 smoke”

而停止。

正常结束必须输出：

`FORMAL_DQN_3SEED_TRAINING_COMPLETE`

> **这次任务就是正式训练本身。**
