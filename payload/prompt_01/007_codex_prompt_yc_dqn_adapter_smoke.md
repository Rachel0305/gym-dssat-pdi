# Codex 任务：YC 16-action Mask-Aware DQN Adapter + Smoke Test

## 0. 任务目的

上一轮 `225_yc_dqn_readiness_audit` 已完成，只读结论为：

- readiness = `READY_WITH_MINIMAL_ADAPTER`
- 标准 SB3 DQN（032/031）不能直接用于 matched YC comparison，因为训练期：
  - epsilon exploration 不保证 mask-safe
  - greedy action selection 不保证 mask-safe
  - Bellman target max 不使用 next-state mask
- 自定义 `src/mask_aware_dqn_029.py` 已经实现：
  - mask-safe exploration
  - mask-safe greedy
  - masked Bellman target
  - replay 中保存 current/next mask
- 但 029 仍是旧的 9-action / stage-based contract，不能直接用于当前 YC 正式 PPO 的 daily 16-action contract。

本轮目标只有一个：

> **把 029 的 mask-aware DQN 核心接到当前 YC 055-style daily / 16-action / reward / safety contract 上，并通过一个短 smoke test。**

本轮不是正式 DQN 训练，不评价 DQN 性能，不调超参数，不与 PPO 比结果。

---

# 1. 冻结当前 YC reference contract

适配器必须严格复用当前正式 YC Original PPO contract。

至少固定：

```text
Site: YCA / YC
IC: lowIC
Cultivar: 当前 YC calibrated cultivar
Train years contract: 2004–2013
Validation years contract: 2014–2023

Observation:
current raw daily observation
same field order as PPO
no normalization unless PPO uses it

Actions:
I = [0, 15, 30, 45] mm
N = [0, 40, 80, 120] kg/ha
16 joint actions
row-major:
index = irrigation_index * 4 + nitrogen_index

Daily caps:
I <= 45 mm/day
N <= 120 kg/ha/day

Minimum interval:
I = 7 days
N = 7 days

Action windows:
I DAP 1–120
N DAP 1–90

Season / staged irrigation constraints:
DAP <= 30: cumulative I <= 75 mm
DAP <= 60: cumulative I <= 150 mm
DAP <= 90: cumulative I <= 195 mm
full season I <= 240 mm
late reserve = 45 mm

Season N cap:
N <= 250 kg/ha

Reward / safety:
exactly reuse current YC PPO reward and safety wrapper chain
do not reimplement from memory
do not simplify
```

如果代码中的正式数值与以上文字存在差异：

> 以当前正式 YC PPO source/config/manifest 为准，并在报告中记录差异。

---

# 2. 实现原则

## 2.1 复用 029 核心，不从零重写 DQN

优先复用：

```text
src/mask_aware_dqn_029.py
```

尤其复用：

- replay buffer structure
- mask-aware epsilon exploration
- mask-aware greedy
- masked Bellman target
- target network logic

不要直接使用标准 SB3 DQN 作为本轮正式 smoke agent。

## 2.2 新建独立 adapter / runner

不要覆盖 029、032、055 原始代码。

建议新建类似：

```text
src/run_yc_daily_16action_mask_aware_dqn_smoke_<new_id>.py
```

或独立目录：

```text
experiments/<new_id>_yc_dqn_adapter_smoke/
```

保持所有正式历史结果只读。

---

# 3. 16-action mapping 必须唯一、共享

建立一个唯一 action mapping：

| index | I | N |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 40 |
| 2 | 0 | 80 |
| 3 | 0 | 120 |
| 4 | 15 | 0 |
| 5 | 15 | 40 |
| 6 | 15 | 80 |
| 7 | 15 | 120 |
| 8 | 30 | 0 |
| 9 | 30 | 40 |
| 10 | 30 | 80 |
| 11 | 30 | 120 |
| 12 | 45 | 0 |
| 13 | 45 | 40 |
| 14 | 45 | 80 |
| 15 | 45 | 120 |

这个 mapping 必须同时用于：

```text
action mask
epsilon exploration
greedy selection
replay buffer action
env.step input
daily log
evaluation
```

禁止不同模块自己各建一套 mapping。

生成：

```text
results/yc_dqn_adapter_action_mapping.csv
```

---

# 4. 四个底层安全 gate

## Gate 1 — Exploration mask safety

epsilon 随机探索时：

```text
sample only from valid actions
```

禁止：

```text
sample full action space -> wrapper fallback
```

必须做自动断言：

```python
assert selected_action in valid_actions
```

至少在 smoke 中覆盖：

- full 16-action mask
- only-noop-valid mask
- several partially valid masks

输出：

```text
exploration_mask_safe = PASS/FAIL
```

## Gate 2 — Greedy mask safety

greedy 时：

```text
argmax only over valid actions
```

非法动作 Q 值即使最高，也不能被选。

设计一个人工 Q-value smoke case：

- 给一个 invalid action 人为最高 Q
- 给一个 valid action 次高 Q
- 断言最终选择 valid action

输出：

```text
greedy_mask_safe = PASS/FAIL
```

## Gate 3 — Bellman target mask safety

计算：

```text
max_a' Q_target(s', a')
```

时必须只在 `next_mask == True` 的动作中取 max。

设计人工 next-Q smoke：

```text
invalid next action has highest Q
valid next action has second-highest Q
```

断言 target 使用 valid action 的 Q，而不是 invalid action。

terminal state：

```text
no bootstrap
```

输出：

```text
bellman_target_mask_safe = PASS/FAIL
```

## Gate 4 — Replay action-effect consistency

每条 transition 必须满足：

```text
buffer_action
==
wrapper actually executed action
==
daily log action
```

并且：

```text
reward / next_state / next_mask
```

必须来自同一次 `env.step(executed_action)`。

smoke 中至少逐步记录：

```text
proposal_action
valid_by_mask
executed_action
buffer_action
daily_log_action
reward
next_state_hash
next_mask_hash
fallback_triggered
```

必须断言：

```python
assert buffer_action == executed_action
assert daily_log_action == executed_action
```

如果当前设计保证 proposal 永远合法，那么：

```text
proposal_action == executed_action
fallback_triggered == False
```

应该在正常 smoke 路径中成立。

输出：

```text
replay_action_effect_consistency = PASS/FAIL
```

---

# 5. YC staged irrigation safety 必须显式 assertion

不要只检查单日 I<=45。

必须专门构造/覆盖以下边界：

```text
DAP <= 30 cumulative I <= 75
DAP <= 60 cumulative I <= 150
DAP <= 90 cumulative I <= 195
full season cumulative I <= 240
late reserve = 45
```

至少做以下 smoke assertions：

## A. DAP30 boundary

当累计 I 已达到 75 mm 时：

```text
任何会使 DAP<=30 累计 I >75 的正灌溉动作必须 masked
```

## B. DAP60 boundary

累计 I 达到 150 mm 时：

```text
任何会使 DAP<=60 累计 I >150 的动作必须 masked
```

## C. DAP90 boundary

累计 I 达到 195 mm 时：

```text
任何会使 DAP<=90 累计 I >195 的动作必须 masked
```

## D. Season cap

累计 I 达到 240 mm：

```text
all positive irrigation actions masked
```

## E. Late reserve

在需要保留 45 mm late reserve 的阶段：

```text
mask 必须保留后期 45 mm 机会
```

不能只靠文字确认。

输出：

```text
results/yc_dqn_staged_irrigation_assertions.csv
```

字段：

```text
test_case
dap
cum_irrigation_before
candidate_action
expected_valid
actual_valid
result
```

---

# 6. N constraints smoke

同样检查：

```text
daily N <=120
season N <=250
minimum N interval =7 days
N window = DAP1–90
```

至少覆盖：

- DAP90 内/外
- 间隔刚好 6/7 天
- 接近 250 kg/ha season cap
- candidate action 会超过 cap 的情况

生成：

```text
results/yc_dqn_n_constraint_assertions.csv
```

---

# 7. Observation contract smoke

打印并核对 DQN 收到的 observation：

```text
dimension
field order
dtype
raw/scaled status
SWFAC/NSTRES direction
```

与当前 PPO reference 完全对齐。

尤其确认：

```text
0 ≈ no stress
larger value ≈ stronger stress
```

如果当前项目通过 preprocessing flip 实现，必须复用相同逻辑。

生成：

```text
results/yc_dqn_observation_contract.csv
```

---

# 8. Reward contract smoke

DQN 必须调用与 PPO 同一个 reward implementation。

不要复制一份“看起来一样”的 reward。

至少选若干相同 `(state, action, next_state)` case，确认：

```text
reward_from_ppo_path
reward_from_dqn_adapter
abs_diff
```

要求：

```text
abs_diff == 0
```

或浮点容差内完全一致。

生成：

```text
results/yc_dqn_reward_parity_check.csv
```

---

# 9. 短 smoke training

在前述静态断言全部 PASS 后，才允许做非常短的 DQN smoke。

目标：

> 验证 collection → replay → gradient update → target sync → checkpoint save/load → evaluation 的工程闭环。

不要评价产量。

建议：

```text
one YC training year or smallest reproducible environment
1 seed
small environment interaction budget
enough to:
- fill minimum replay
- perform several optimizer updates
- perform at least one target sync
- save one checkpoint
- reload checkpoint
```

不要为了性能增加训练量。

必须记录：

```text
env_steps
optimizer_updates
target_sync_count
invalid_action_attempts
fallback_count
replay_size
checkpoint_saved
checkpoint_reload_success
```

通过条件：

```text
invalid_action_attempts = 0
fallback_count = 0
optimizer_updates > 0
target_sync_count >= 1
checkpoint_reload_success = True
```

---

# 10. Smoke evaluation

checkpoint reload 后跑一个短 deterministic greedy evaluation。

要求：

```text
epsilon = 0
greedy over valid actions only
same 16-action mapping
same YC constraints
```

输出 daily log。

核对：

```text
selected_action valid
executed_action == selected_action
no forced fallback
cumulative I/N satisfy all constraints
```

---

# 11. 超参数：本轮只用于 smoke，不做 formal freeze

本轮不要决定正式 DQN 最终超参数。

smoke 只需要一个轻量、可完成工程闭环的配置。

要求：

```text
document every smoke hyperparameter
label = engineering_smoke_only
not_for_formal_comparison
```

不要因为 smoke reward/yield 调参。

formal DQN config 等 smoke PASS 后再单独 freeze。

---

# 12. 禁止事项

本轮禁止：

```text
正式 3-seed training
正式 PPO-vs-DQN comparison
augmentation
G×E V2
PPO 修复
reward 修改
state 修改
action space 修改
根据 smoke 性能调 DQN
根据 YC 结果选超参数
```

---

# 13. 输出目录

新建：

```text
experiments/<new_id>_yc_dqn_adapter_smoke/
```

至少生成：

```text
docs/yc_dqn_adapter_smoke_report.md

results/yc_dqn_adapter_action_mapping.csv
results/yc_dqn_staged_irrigation_assertions.csv
results/yc_dqn_n_constraint_assertions.csv
results/yc_dqn_observation_contract.csv
results/yc_dqn_reward_parity_check.csv
results/yc_dqn_transition_consistency.csv
results/yc_dqn_smoke_summary.csv
```

保留 smoke daily log 与 checkpoint。

---

# 14. 最终报告必须回答

```text
1. 029 mask-aware core 是否成功接入当前 YC daily environment？
2. observation 是否与 PPO 完全一致？
3. reward 是否与 PPO 完全一致？
4. 16-action mapping 是否完全一致？
5. exploration 是否 mask-safe？
6. greedy 是否 mask-safe？
7. Bellman target 是否 mask-safe？
8. replay action 是否与真实 executed action 一致？
9. staged irrigation 75/150/195/240 + late reserve 45 是否全部 assertion PASS？
10. N constraints 是否全部 PASS？
11. smoke collection/update/target-sync/save/reload/eval 是否闭环？
12. 是否出现任何 invalid action / fallback？
13. readiness 是否升级为：
    - READY_FOR_FORMAL_CONFIG_FREEZE
    - STILL_NOT_READY
```

最终只允许输出：

```text
Proceed to formal DQN config freeze: YES/NO
```

不要自动开始正式训练。

---

# 15. 最后强调

本轮不关心 DQN 产量高不高。

唯一目标是：

> **证明 DQN 已经正确地、无污染地接入与 PPO 完全一致的 YC 决策环境。**

只有这一步 PASS，下一步才讨论正式 DQN 超参数冻结与 matched PPO–DQN 三 seed 对照。
