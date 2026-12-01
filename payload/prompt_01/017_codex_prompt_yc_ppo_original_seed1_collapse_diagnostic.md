# Codex 任务：YC PPO Original Seed1 75K→100K Collapse Mechanism Localization
## 目标：定位 PPO 如何把一个高产好策略训练成高置信坏策略

## 0. 背景与本轮唯一问题

当前 DQN 路线已经结束，主线回到 PPO。

Original PPO seed1 是目前最干净的 PPO collapse case：

```text
75K:
yield ≈ 8202.8 kg/ha
I ≈ 214.5 mm
N ≈ 240 kg/ha

100K:
yield ≈ 5348.3 kg/ha
I ≈ 45 mm
N ≈ 40 kg/ha
```

此前已有证据表明，100K policy 在 DAP1 对 `I45/N40` 呈高置信偏好（约 0.97 量级），因此这不是单纯“策略很犹豫”，而更像是：

> **一个原本表现良好的 PPO policy，在 75K→100K 之间漂移成了高置信坏策略。**

本轮唯一目标：

> **定位 75K→100K 之间，policy distribution、PPO update metrics 和 value function 指标发生了什么变化；判断 collapse 更像是 policy concentration / update instability / value instability / gradual drift 中哪一类。**

本轮不做 stabilization，不调参，不重训。

---

# 1. 严格禁止

禁止：

```text
重新训练 PPO
修改 reward/state/action/mask
调 entropy/clip/lr/GAE/n_epochs/network
跑新 seed
跑新 site
拿 held-out 表现去调参数
```

允许：

```text
读取 Original seed1 既有 checkpoints
读取既有 training logs
读取既有 validation logs
如缺少完整 observation/probability，可做 deterministic evaluation replay 以导出 state + policy distribution
```

如果需要 replay：

- 只允许 deterministic evaluation；
- 不允许训练；
- 必须验证 replay 与既有 75K/100K validation 的 yield/I/N/action sequence 一致后，才使用 replay state/probability 做机制解释。

---

# 2. 分析对象

只分析：

```text
variant = Original PPO
seed = 1
checkpoints = 75K, 100K
focus training interval = 75K -> 100K
```

50K checkpoint可作为“collapse前仍正常”的辅助参考，但不是正式分析主对象；不要扩展到其他 seed 或 Augmented PPO。

---

# 3. 第一步：确认行为层 collapse

读取既有 75K / 100K held-out validation（2014–2023）。

输出：

```text
results/yc_ppo_orig_s1_75k_100k_behavior_summary.csv
```

至少包括：

```text
checkpoint
year
yield
I
N
selected action sequence
first non-noop action
number of I-positive actions
number of N-positive actions
invalid/fallback if applicable
```

汇总回答：

1. 75K 的高产策略在 10 个年份上是什么行为模式？
2. 100K 的低产策略在 10 个年份上是什么行为模式？
3. 100K 是否接近“所有年份都走同一种早期动作模板”？
4. collapse 主要来自 I、N，还是二者同时收缩？

这一层只描述，不做 root-cause 解释。

---

# 4. 第二步：同一 state 下比较完整 policy distribution

## 4.1 State 来源

优先级：

### A. 若已有可复用完整 22D observation
直接使用。

### B. 若没有完整 state vector
对 75K 和 100K 分别做 deterministic validation replay，并保存每天完整 22D observation。

在使用 replay 结果前必须做 parity gate：

```text
yield
I
N
daily selected action sequence
```

与既有 formal validation 对齐。

若 parity 失败：

```text
PPO_REPLAY_PARITY_FAILED
```

停止使用 replay state 做机制解释，但仍可分析原 training logs。

---

## 4.2 Same-state cross-checkpoint comparison

建立 fixed-state panel，优先从：

```text
75K rollout 中真实出现的 states
```

抽取，并将同一个 observation + mask 同时输入：

```text
75K policy
100K policy
```

至少覆盖：

```text
DAP1 anchor
early no-stress decision states
N-stress states（若真实出现）
water-stress states（若真实出现）
dual-stress states（若真实出现）
```

如果某类不存在，写 `insufficient evidence`，不要人为构造。

再从 100K rollout 反向抽取同类真实 states，做一次交叉输入。

---

# 5. 对每个 fixed state 导出完整 PPO policy 信息

保存：

```text
raw_logits_0 ... raw_logits_15
masked_probability_0 ... masked_probability_15
mask_0 ... mask_15

top1_action
top1_probability
top2_action
top2_probability
probability_margin = top1 - top2

masked_policy_entropy
effective_action_count if useful

P(I>0)
P(N>0)
P(I>0 and N>0)
P(no-op)
```

输出：

```text
results/yc_ppo_orig_s1_fixed_state_policy_distribution.csv
```

并计算同一 state 上：

```text
KL(75K || 100K)
KL(100K || 75K)
Jensen-Shannon divergence
```

如 mask 导致某动作不可选，必须在合法动作集合上计算并明确归一化方式。

---

# 6. 第三步：判断 policy 是“突然跳坏”还是“逐渐变尖”

对 fixed states 比较 75K vs 100K：

重点看：

```text
top1 action 是否发生改变
top1 probability 是否明显升高
probability margin 是否明显增大
entropy 是否明显下降
P(N>0) 是否明显下降
P(I>0) 是否明显下降
```

特别关注 DAP1 / early no-stress states：

> 100K 是否从“多动作仍有竞争”变成“几乎单一动作统治”？

允许分类：

```text
POLICY_CONCENTRATION_INCREASED
POLICY_SHIFT_WITHOUT_CONCENTRATION
DIFFUSE_POLICY_DEGRADATION
MIXED / INSUFFICIENT_EVIDENCE
```

不要把“高置信错误”自动等同于 root cause；这只是 policy-level mechanism。

---

# 7. 第四步：读取 75K→100K PPO training update metrics

从既有 training logs 中提取所有 update-level / rollout-level 指标。

优先字段：

```text
global_step / timestep
approx_kl
clip_fraction
entropy_loss or policy entropy
policy_gradient_loss
value_loss
explained_variance
learning_rate
clip_range
```

如有：

```text
ratio statistics
advantage statistics
value prediction statistics
```

也可保存，但不要创造不存在的字段。

输出原始对齐表：

```text
results/yc_ppo_orig_s1_75k_100k_training_metrics.csv
```

按以下窗口汇总：

```text
75–80K
80–85K
85–90K
90–95K
95–100K
```

生成：

```text
results/yc_ppo_orig_s1_training_metric_windows.csv
```

---

# 8. 只检查四类 collapse hypothesis

## H1. Policy concentration / entropy collapse

证据关注：

```text
policy entropy 持续下降
fixed-state entropy 下降
top1 probability / margin 上升
100K 高置信集中在坏动作
```

分类：

```text
SUPPORTED / PARTIALLY_SUPPORTED / NOT_SUPPORTED / INSUFFICIENT_EVIDENCE
```

---

## H2. Large / unstable policy updates

证据关注：

```text
approx_kl spike
clip_fraction spike
policy_gradient_loss anomaly
```

重点：

> 75K→100K 是否存在明显 update-level jump，而不是平滑漂移？

不要自行设异常阈值来过拟合结果。
优先：
- 与该 seed 75K 前自身历史分布比较；
- 或使用 robust descriptive statistics（median/IQR/upper quantile）；
- 报告相对变化，不强行二分类。

---

## H3. Value-function instability precedes collapse

证据关注：

```text
value_loss spike
explained_variance 明显下降/转负
value diagnostics 在 policy collapse 前先恶化
```

若没有足够时间分辨率证明“先于”，只写：

```text
co-occurs with
```

不要写 precedes。

---

## H4. Quiet gradual drift

定义：

> policy distribution 明显从好策略漂移到坏策略，但 KL/clip/value 等 aggregate training metrics 没有明显异常警报。

如果：
- fixed-state policy shift 很大；
- 但 training metrics 平稳；
则 H4 可以得到支持。

这类结果非常重要，因为它意味着：

> collapse 可能不是一次数值爆炸，而是训练目标允许的渐进策略漂移。

---

# 9. 时间对齐边界

如果只有 75K / 100K 两个 model checkpoints：

- 可以定位“变化发生在 75K→100K”；
- 不得虚构具体在哪个 update 开始 policy 翻转。

training metrics 可以显示某些异常窗口，但除非有中间 policy snapshot，否则不要声称：

```text
"collapse exactly began at 87.3K"
```

---

# 10. 最终机制分类

最终只允许下面一种主分类：

### A. `HIGH_CONFIDENCE_POLICY_CONCENTRATION`
policy 明显集中到坏动作，entropy/margin证据一致。

### B. `LARGE_UPDATE_INSTABILITY`
collapse 与 KL/clip 等大更新异常高度一致。

### C. `VALUE_INSTABILITY_ASSOCIATED`
value loss / explained variance 明显恶化并与 collapse 对齐。

### D. `QUIET_POLICY_DRIFT`
policy shift 很明显，但 aggregate training metrics 没有明显警报。

### E. `MIXED_OR_UNRESOLVED`

可以有 secondary mechanism，但必须明确 primary/secondary。

---

# 11. 输出文件

至少：

```text
docs/yc_ppo_original_seed1_75k_100k_collapse_diagnostic.md

results/yc_ppo_orig_s1_75k_100k_behavior_summary.csv
results/yc_ppo_orig_s1_fixed_state_policy_distribution.csv
results/yc_ppo_orig_s1_fixed_state_policy_shift_summary.csv
results/yc_ppo_orig_s1_75k_100k_training_metrics.csv
results/yc_ppo_orig_s1_training_metric_windows.csv
results/yc_ppo_orig_s1_collapse_hypothesis_evidence.csv
```

如果做 deterministic replay，再额外保存：

```text
results/yc_ppo_orig_s1_replay_parity.csv
results/yc_ppo_orig_s1_daily_policy_distribution.csv
```

---

# 12. 最终必须回答 6 个问题

1. 75K→100K，策略行为具体从什么变成了什么？
2. 同一 fixed state 下，100K 是否比 75K 更高置信、更集中地偏向坏动作？
3. entropy / probability margin 是否支持 policy concentration？
4. approx_kl / clip_fraction 是否显示大更新异常？
5. value_loss / explained_variance 是否显示 value-function instability？
6. 最符合证据的 collapse 类型是哪一个：
   - concentration
   - large update
   - value instability
   - quiet drift
   - mixed/unresolved

---

# 13. 停止规则

完成机制定位后立即停止。

不要自动：
- 调 entropy
- 调 clip
- 调 lr
- 改 reward
- 重训 PPO
- 扩 seed
- 扩 Augmented
- 扩其他 site

下一步必须根据本轮最强机制证据，预注册**一个**最小 stabilization intervention。

最终状态：

```text
YC_PPO_ORIG_S1_COLLAPSE_DIAGNOSTIC_COMPLETE
```
