# Codex 纠偏任务：018B — 必须真正执行 YC PPO Original Seed1 KL-Guard paired continuation
## 禁止再次退回 017 只读诊断

# 0. 强制执行声明

上一次 018 执行错误：实际只重复了 017 的 read-only diagnostic，没有执行 stabilization intervention。

本任务只有两种合法终点：

```text
A. 真正完成 CONTROL vs KL-GUARD paired continuation experiment
并输出：
YC_PPO_SEED1_KL_GUARD_SCREEN_COMPLETE

或

B. 在 resume audit 后确认 75K checkpoint 无法可靠恢复 optimizer/timestep/schedule
并输出：
PPO_75K_RESUME_UNAVAILABLE
```

除此之外都算执行失败。

特别禁止：

```text
再次只读旧 TensorBoard
再次只输出 LARGE_UPDATE_INSTABILITY
再次生成 017 diagnostic 报告
再次说“未重训、未调参、未执行 stabilization”
```

本任务的目的不是继续证明 collapse 存在，而是：

> 真正测试 KL guard 能不能阻止 collapse。

---

# 1. 已知事实，不需要重复诊断

以下结论已经由 017 完成，不得重新作为本任务主体：

```text
Original PPO seed1:
75K yield ≈ 8202.778 kg/ha
100K yield ≈ 5348.288 kg/ha

Primary mechanism = LARGE_UPDATE_INSTABILITY
H1 policy concentration = PARTIALLY_SUPPORTED
H3 value instability precedence = INSUFFICIENT_EVIDENCE
H4 quiet drift = NOT_SUPPORTED

late-window approx_kl / clip_fraction abnormal displacement mainly in 85–95K
```

这些只是本次 intervention 的依据。

---

# 2. 第一步：Resume audit，必须先做

检查 Original PPO seed1 @75K checkpoint 是否能够恢复：

```text
policy weights
value weights
optimizer state
num_timesteps
learning-rate schedule position
clip-range schedule position
任何训练继续所需 metadata
```

同时记录：

```text
Python RNG state 是否原样保存
NumPy RNG state 是否原样保存
PyTorch RNG state 是否原样保存
environment/year-sampling RNG 是否原样保存
```

输出：

```text
results/yc_ppo_s1_75k_resume_feasibility.csv
```

---

# 3. Resume gate

## 3.1 如果 optimizer / timestep / schedule 无法可靠恢复

立即停止。

不得：

```text
只加载 policy weights 继续训练
从头训练替代
伪装成 continuation
```

最终输出：

```text
PPO_75K_RESUME_UNAVAILABLE
```

并生成：

```text
docs/yc_ppo_seed1_kl_guard_screen_blocked_by_resume.md
```

---

## 3.2 如果 optimizer/timestep/schedule 可恢复，但 RNG 不能 exact replay

允许继续。

但必须明确：

```text
This is a paired continuation from the same 75K training state,
not an exact replay of the original formal 75K→100K stochastic trajectory.
```

然后：

- CONTROL 和 KL-GUARD 都从同一个 75K checkpoint 出发
- 两条分支在 resume 后使用相同的重新初始化 RNG
- 除 KL guard 外，其他全部一致

---

# 4. 两条训练分支，必须真的训练

从同一个 75K checkpoint fork：

```text
A. CONTROL
B. KL-GUARD
```

每条都训练：

```text
75K -> 100K
即新增 25K env steps
```

总预算：

```text
50K env steps
```

---

# 5. CONTROL 分支

CONTROL 必须保持原始 PPO 训练逻辑：

```text
原 learning rate
原 clip range
原 entropy coefficient
原 n_steps
原 batch size
原 n_epochs
原 gamma
原 GAE lambda
原 network
原 reward/state/action/mask
```

不要增加任何 KL guard。

---

# 6. KL-GUARD 分支

KL-GUARD 的唯一科学差异：

> 如果当前 PPO optimization 过程中的 approximate KL 超过固定有效阈值，则停止该 rollout 剩余 optimization epochs，进入下一 rollout。

固定有效阈值：

```text
EFFECTIVE_KL_GUARD_THRESHOLD = 1.0e-4
```

不得调参。

---

# 7. 必须检查 MaskablePPO target_kl 实际语义

先读当前库源码。

如果 early stop 条件是：

```text
approx_kl > target_kl
```

则：

```text
target_kl = 1.0e-4
```

如果条件是：

```text
approx_kl > 1.5 * target_kl
```

则必须设置：

```text
target_kl = 1.0e-4 / 1.5
```

总之，真正触发 early stop 的有效阈值必须是：

```text
1.0e-4
```

输出：

```text
results/yc_ppo_s1_kl_guard_logic_test.csv
```

至少记录：

```text
source code condition
configured target_kl
effective threshold
PASS/FAIL
```

如果 effective threshold 不是 1e-4：

```text
KL_GUARD_LOGIC_FAILED
```

停止，不训练。

---

# 8. Dense checkpoints

CONTROL 和 KL-GUARD 都保存：

```text
80K
85K
90K
95K
100K
```

保留 75K 起点。

---

# 9. 训练日志

两条分支都必须记录：

```text
global_step
approx_kl
clip_fraction
entropy_loss
policy_gradient_loss
value_loss
explained_variance
learning_rate
clip_range
epochs_attempted
epochs_completed
kl_guard_triggered
kl_at_trigger
```

如果当前实现没有某字段，明确写 unavailable，不得伪造。

输出：

```text
results/yc_ppo_s1_control_training_metrics.csv
results/yc_ppo_s1_klguard_training_metrics.csv
```

---

# 10. Validation

对：

```text
75K
80K
85K
90K
95K
100K
```

分别做 deterministic masked validation，年份：

```text
2014–2023
```

报告：

```text
mean yield
sd yield
mean I
mean N
PFP_N
WP_ET
invalid/fallback
```

输出：

```text
results/yc_ppo_s1_control_checkpoint_validation.csv
results/yc_ppo_s1_klguard_checkpoint_validation.csv
```

注意：

```text
held-out validation 不能用于调 threshold
不能根据中间结果修改训练
```

---

# 11. Stress-response policy monitoring

复用 017 的 fixed-state panel。

比较：

```text
75K
85K
90K
95K
100K
```

在 CONTROL 和 KL-GUARD 下的：

```text
top1 action
top1 probability
probability margin
entropy
P(I>0)
P(N>0)
```

按：

```text
early-no-stress
N-stress
water-stress
dual-stress
other
```

汇总。

输出：

```text
results/yc_ppo_s1_control_fixed_state_policy.csv
results/yc_ppo_s1_klguard_fixed_state_policy.csv
results/yc_ppo_s1_klguard_stress_policy_summary.csv
```

核心问题：

> KL-GUARD 是否阻止 stress-state policy 在 85–95K 出现大范围高置信切换？

---

# 12. Primary decision gate

## `KL_GUARD_GO`

必须同时满足：

```text
1. CONTROL 表现出明显 degradation tendency：
   CONTROL 100K yield < 6500
   OR
   CONTROL own-best(75–95K) -> 100K drop > 1500

2. KL-GUARD 100K yield >= 7500

3. KL-GUARD own-best(75–95K) -> 100K drop <= 700

4. KL-GUARD 并非通过“几乎完全停止更新”冻结策略：
   必须检查 completed epochs 与 guard trigger rate
```

满足：

```text
KL_GUARD_GO
```

---

## `KL_GUARD_NO_GO`

如果 CONTROL 确实退化，但 KL-GUARD：

```text
100K yield < 7000
OR
own-best -> 100K drop > 1500
```

输出：

```text
KL_GUARD_NO_GO
```

---

## `PAIRED_CONTROL_NONCOLLAPSE`

如果 CONTROL 本身没有明显退化：

```text
CONTROL 100K >= 7000
AND
own-best -> 100K drop <= 700
```

输出：

```text
PAIRED_CONTROL_NONCOLLAPSE
```

这意味着本次 paired continuation 未复现 collapse，不能判断 KL guard 是否解决问题。

不得自动换 seed 或调 threshold。

---

# 13. 必须生成的新报告

这次不能覆盖或返回旧的 017 diagnostic 文档。

必须新建：

```text
docs/yc_ppo_original_seed1_kl_guard_stabilization_screen.md
```

报告第一页必须明确写：

```text
This task executed a stabilization intervention.
It is not a repeat of diagnostic 017.
```

---

# 14. 最终必须回答

1. 75K 是否可恢复 optimizer/timestep/schedule？
2. CONTROL 是否真的训练了 25K steps？
3. KL-GUARD 是否真的训练了 25K steps？
4. effective KL threshold 是否等于 1e-4？
5. CONTROL 是否出现 late degradation？
6. KL-GUARD 是否压低 85–95K approx_kl / clip displacement？
7. KL-GUARD 是否保住 stress-response policy？
8. KL-GUARD 是否保住高产？
9. 最终只能输出以下之一：

```text
KL_GUARD_GO
KL_GUARD_NO_GO
PAIRED_CONTROL_NONCOLLAPSE
PPO_75K_RESUME_UNAVAILABLE
KL_GUARD_LOGIC_FAILED
```

---

# 15. 强制停止规则

完成以上之一后立即停止。

禁止：

```text
重新做 017 诊断
改 KL threshold
试其他 threshold
改 entropy
改 clip
改 lr
扩 seed
扩 Augmented
扩站点
```

合法完成状态：

```text
YC_PPO_SEED1_KL_GUARD_SCREEN_COMPLETE
```

若未进入训练、又不是 resume/logic gate 阻止，则本任务视为未执行成功。
