# Codex 任务：YC PPO Original Seed1 75K→100K KL-Guard 稳定化筛查
## 目的：直接测试“限制后期过大的 PPO policy update，能否阻止已学好策略坍缩”

## 0. 已知背景

Original PPO seed1 是目前最干净的 PPO collapse case：

```text
75K:
yield ≈ 8202.778 kg/ha
I ≈ 214.5 mm
N ≈ 240 kg/ha

100K:
yield ≈ 5348.288 kg/ha
I ≈ 45 mm
N ≈ 40 kg/ha
```

017 只读诊断得到：

```text
Primary classification = LARGE_UPDATE_INSTABILITY
H1 policy concentration = PARTIALLY_SUPPORTED
H3 value-instability precedence = INSUFFICIENT_EVIDENCE
H4 quiet drift = NOT_SUPPORTED
```

关键训练指标：

```text
pre-75K approx_kl median ≈ 4.23e-05
pre-75K approx_kl q75    ≈ 9.14e-05

85–90K approx_kl median ≈ 3.998e-04
90–95K approx_kl median ≈ 6.310e-04
95–100K approx_kl median ≈ 2.988e-04
```

同时，stress-state fixed-state policy 在 100K 发生大范围高置信切换。

因此本轮不再继续诊断，而是做一个**单因素稳定化干预**：

> **只增加 KL-based policy-update guardrail；其余 PPO 科学契约全部不变。**

---

# 1. 核心实验思想

不要直接拿一个新 continuation 和原 formal 75→100K 硬比。

优先做一个**paired continuation**：

从同一个 Original PPO seed1 @75K checkpoint 出发，复制成两条分支：

```text
A. CONTROL
   原 PPO 更新规则，不加 KL guard

B. KL-GUARD
   唯一差异：增加 KL-based update early-stop
```

两条分支：

```text
同一个 75K checkpoint
同一个 seed
同一个 optimizer state（若可恢复）
同一个 num_timesteps
同一训练年份采样逻辑
同一环境配置
同一 reward/state/action/mask
同一 PPO 超参数
同一恢复后 RNG 初始化方案
```

只训练：

```text
75K -> 100K
即每条分支再跑 25K env steps
```

总新增训练预算最多：

```text
2 × 25K = 50K env steps
```

---

# 2. 第一关：Resume feasibility audit

在训练前先检查 75K checkpoint 是否能够恢复至少：

```text
policy/value network weights
optimizer state
num_timesteps
learning-rate schedule position
clip-range schedule position
running normalization state（若有；当前应无）
必要的 PPO training metadata
```

并记录：

```text
Python / NumPy / PyTorch RNG state 是否被 checkpoint 原样保存
environment RNG / year-sampling RNG 是否可恢复
```

输出：

```text
results/yc_ppo_s1_75k_resume_feasibility.csv
```

## 2.1 如果 full exact RNG state 不可恢复

不要伪装成 original formal trajectory 的 exact continuation。

允许继续做 paired experiment，但必须：

1. CONTROL 与 KL-GUARD 从**同一个 75K checkpoint**启动；
2. resume 后人为设置**相同的 RNG initialization**；
3. 两条分支除 KL guard 外所有代码路径和随机初始化相同；
4. 报告明确写：

```text
This is a paired continuation from the same 75K model state,
not an exact replay of the original formal 75K→100K stochastic trajectory.
```

这仍然可以用于测试 KL guard 的相对效果。

## 2.2 如果连 optimizer / timestep / schedule 都不能可靠恢复

立即停止训练，输出：

```text
PPO_75K_RESUME_UNAVAILABLE
```

不要退化成“只加载模型权重继续训练”。

---

# 3. 唯一干预：KL-based update guardrail

CONTROL：

```text
保持原 PPO 更新流程
```

KL-GUARD：

```text
在一次 PPO rollout 的 epoch/minibatch 更新过程中，
如果当前 approximate KL 超过固定 guard threshold，
则停止该次 rollout 剩余的 PPO optimization epochs，
进入下一次 rollout。
```

不得改变：

```text
learning rate
clip range
entropy coefficient
n_epochs 上限
batch size
n_steps
GAE lambda
gamma
network
reward
```

---

# 4. KL threshold 预注册

固定：

```text
KL_GUARD_THRESHOLD = 1.0e-4
```

依据：

```text
017 中 pre-75K approx_kl q75 ≈ 9.14e-05
```

使用一次性、预先写死的近似正常上界：

```text
1.0e-4
```

不要在看到新实验结果后调整 threshold。

## 4.1 注意 SB3 / MaskablePPO target_kl 语义

先检查当前 MaskablePPO 实现：

- 如果已有 `target_kl`，确认实际 early-stop 条件；
- 有些实现可能用：
  `approx_kl > 1.5 * target_kl`

如果是这样，不能直接把：

```text
target_kl = 1e-4
```

然后声称 guard threshold 是 1e-4。

必须保证**实际触发 early-stop 的 KL 阈值**等于：

```text
1.0e-4
```

例如若代码条件是 `approx_kl > 1.5 * target_kl`，则实验参数应设置为：

```text
target_kl = 1.0e-4 / 1.5
```

并在报告中同时记录：

```text
configured target_kl
effective early-stop threshold
source-code condition
```

不得偷偷修改 threshold。

---

# 5. 干预实现 gate

在正式训练前做最小测试：

确认：

```text
CONTROL 不触发 KL guard
KL-GUARD 在 approx_kl > 1e-4 时停止当前 rollout 剩余 optimization epochs
下一 rollout 正常继续
optimizer 其余逻辑不变
```

输出：

```text
results/yc_ppo_s1_kl_guard_logic_test.csv
```

如果逻辑不符合预注册定义：

```text
KL_GUARD_LOGIC_FAILED
```

立即停止。

---

# 6. Dense checkpoints

两条分支均保存：

```text
80K
85K
90K
95K
100K
```

保留：

```text
75K 起始 checkpoint
```

这样可以同时观察：

> collapse / divergence 是否主要出现在 85–95K。

不得根据中间结果提前调整参数。

---

# 7. Training logging

两条分支必须记录相同字段：

```text
global_step
approx_kl
clip_fraction
entropy_loss / entropy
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

如果可以，额外记录：

```text
rollout index
minibatch index
```

输出：

```text
results/yc_ppo_s1_control_training_metrics.csv
results/yc_ppo_s1_klguard_training_metrics.csv
```

---

# 8. Validation

对以下 checkpoint：

```text
75K
80K
85K
90K
95K
100K
```

在既有：

```text
2014–2023
```

做 deterministic masked validation。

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

- validation 只用于评估；
- 不允许根据 80/85/90/95K validation 结果调整 KL threshold；
- 不允许 early stopping training based on held-out yield。

---

# 9. Stress-response policy monitoring

复用 017 的 fixed-state panel。

至少在：

```text
75K
85K
90K
95K
100K
```

比较 CONTROL vs KL-GUARD 的：

```text
top1 action
top1 probability
probability margin
entropy
P(I>0)
P(N>0)
```

按 stress category 汇总：

```text
early-no-stress
N-stress
water-stress
dual-stress
other
```

重点看：

> KL-GUARD 是否阻止 stress states 中出现 017 观察到的“大范围高置信动作切换”。

输出：

```text
results/yc_ppo_s1_control_fixed_state_policy.csv
results/yc_ppo_s1_klguard_fixed_state_policy.csv
results/yc_ppo_s1_klguard_stress_policy_summary.csv
```

---

# 10. Primary screen criterion

本轮是一个 seed1 最小稳定化 screen。

## `KL_GUARD_GO`

必须同时满足：

```text
1. CONTROL branch 能显示明显 degradation tendency：
   CONTROL 100K yield < 6500 kg/ha
   或从其 own best 75–95K checkpoint 到 100K drop > 1500 kg/ha

2. KL-GUARD 100K held-out mean yield >= 7500 kg/ha

3. KL-GUARD 100K 相比其 own best 75–95K checkpoint：
   yield drop <= 700 kg/ha

4. KL-GUARD 没有通过完全停止学习“冻结”在75K：
   必须报告实际 completed epochs / KL-trigger rate；
   若几乎所有更新都被立刻截断，则即使 yield 高也只能判：
   GUARD_TOO_RESTRICTIVE
```

满足后：

```text
KL_GUARD_GO
```

含义：

> 限制 update size 在 paired seed1 continuation 中明显提高了策略保留能力，
> 值得扩展到 3 seeds 验证。

## `KL_GUARD_NO_GO`

若：

```text
CONTROL 确实退化，
但 KL-GUARD 100K < 7000
或仍出现 >1500 kg/ha 的大幅 late degradation
```

则：

```text
KL_GUARD_NO_GO
```

## `PAIRED_CONTROL_NONCOLLAPSE`

如果 CONTROL branch 本身没有复现明显 degradation tendency：

```text
CONTROL 100K >= 7000
且 own-best->100K drop <=700
```

则不能据此判断 KL guard 是否解决 collapse。

输出：

```text
PAIRED_CONTROL_NONCOLLAPSE
```

此时停止，不要自动换 seed / threshold。

---

# 11. Secondary evidence

不改变 primary gate，但报告：

```text
CONTROL vs KL-GUARD:
approx_kl window medians
clip_fraction
entropy
policy_gradient_loss
value_loss
explained_variance
KL-guard trigger frequency
completed epochs per rollout
stress-state top1 change fraction
stress-state entropy
```

重点回答：

> KL guard 是否真的压低了 85–95K update displacement，
> 同时保留 stress-response policy？

---

# 12. 禁止的后续动作

本轮不得自动：

```text
调 KL threshold
再试 5e-5 / 2e-4 / 5e-4
改 entropy coefficient
改 clip range
改 learning rate
增加 checkpoint-selection 规则
扩 Original seed0/2
扩 Augmented
扩其他 site
```

无论结果如何，先报告并停止。

---

# 13. 输出

至少：

```text
docs/yc_ppo_original_seed1_kl_guard_stabilization_screen.md

results/yc_ppo_s1_75k_resume_feasibility.csv
results/yc_ppo_s1_kl_guard_logic_test.csv

results/yc_ppo_s1_control_training_metrics.csv
results/yc_ppo_s1_klguard_training_metrics.csv

results/yc_ppo_s1_control_checkpoint_validation.csv
results/yc_ppo_s1_klguard_checkpoint_validation.csv

results/yc_ppo_s1_control_fixed_state_policy.csv
results/yc_ppo_s1_klguard_fixed_state_policy.csv
results/yc_ppo_s1_klguard_stress_policy_summary.csv

results/yc_ppo_s1_klguard_screen_decision.csv
```

---

# 14. 最终必须回答

1. 75K checkpoint 是否能可靠恢复 optimizer/timestep/schedule？
2. paired CONTROL 是否再次表现出 late degradation？
3. KL-GUARD 是否把 85–95K approx_kl / clip displacement 压低？
4. KL-GUARD 是否保住 stress-response policy？
5. KL-GUARD 100K yield 是否仍维持高产？
6. 最终决策：

```text
KL_GUARD_GO
KL_GUARD_NO_GO
PAIRED_CONTROL_NONCOLLAPSE
PPO_75K_RESUME_UNAVAILABLE
```

---

# 15. 停止规则

完成上述 paired 75K→100K screen 后立即停止。

不要自动进入 3-seed 实验。

最终输出：

```text
YC_PPO_SEED1_KL_GUARD_SCREEN_COMPLETE
```
