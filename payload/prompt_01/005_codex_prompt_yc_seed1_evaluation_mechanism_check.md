# Codex 任务：YC seed1 退化动作是否由 deterministic evaluation / action masking 造成

## 0. 任务目的

当前观察到：

- Original seed1 @100K
- Augmented seed1 @100K

在 validation 行为上几乎完全一致：

- zero_action_frequency ≈ 0.9894957983
- unique_action_pairs = 2
- unique_nonzero_action_pairs = 1
- irrigation events = 1
- irrigation dose = 45 mm
- irrigation DAP ≈ 1
- mean total irrigation = 45 mm

两者主要差异在 N：
- Original seed1: N ≈ 40 kg/ha
- Augmented seed1: N ≈ 80 kg/ha

但它们来自独立训练、独立 checkpoint、独立 validation 文件。

本轮只回答：

> 这种“几乎相同的退化动作”到底是两个 policy 真正学得很像，
> 还是 deterministic evaluation / action masking / fallback 机制把不同 policy 映射成了相同动作？

本轮禁止训练新模型、修改 PPO、修改 reward、修改 action space、修改 wrapper、修改数据。

---

## 1. 查 validation 的 action selection 机制

定位当前 YC checkpoint evaluation 使用的代码。

必须确认：

```text
model.predict(..., deterministic=?)
```

并明确：

- 是否 deterministic=True；
- 是否 stochastic sampling；
- validation 是否始终使用 argmax；
- train-time 和 eval-time 的 action selection 是否不同。

输出具体代码文件、函数和关键行。

---

## 2. 查 action grid/index 映射

打印完整 action index → (irrigation, nitrogen) 映射。

当前预期动作空间：

```text
I = [0, 15, 30, 45]
N = [0, 40, 80, 120]
```

共 16 个联合动作。

确认：

- `(45,40)` 对应哪个 action index；
- `(45,80)` 对应哪个 action index；
- `0 action` 对应哪个 index；
- 45 mm 不是“第一个非零灌溉档”，而是最大 irrigation dose；
- 是否存在动作排序造成结构性偏好。

---

## 3. 查 action mask / safety wrapper

定位 action mask 和 safety wrapper。

必须回答：

1. mask 在 DAP1 时允许哪些动作？
2. 如果 policy 最高概率动作被 mask，系统如何处理？
3. 是否存在 fallback/default action？
4. fallback 如果存在，对应哪个 action index / (I,N)？
5. 是否有逻辑会把非法动作映射到 0 action 或某个固定非零动作？
6. DAP1 是否因为初始条件、budget、interval 或 wrapper 规则导致可行动作集合特殊？

特别检查：

```text
Original seed1 @100K
Augmented seed1 @100K
```

在 DAP1 的 mask 是否完全相同。

---

## 4. 直接比较两个 policy 的 action probabilities / logits

这是本轮最关键的一步。

使用现有 checkpoint，不重新训练。

至少对以下两个模型：

```text
Original seed1 @100K
Augmented seed1 @100K
```

在同一批 validation states 上，提取：

```text
policy logits
masked logits（如果框架可直接取得）
action probabilities
argmax action
valid action set
selected action
```

优先检查：

```text
DAP1
DAP2–10
出现明显 SWFAC/NSTRES stress 的若干代表性状态
```

如果无法直接复现同一 state 给两个模型，至少分别从相同 validation year / DAP 抽取并说明限制。

输出：

```text
results/yc_seed1_policy_probability_comparison.csv
```

字段至少：

```text
method
seed
checkpoint
year
dap
action_index
irrigation
nitrogen
valid_by_mask
logit
probability
is_argmax
selected_action
```

---

## 5. 判定逻辑

最终只能归入以下之一：

### Case A — truly similar policy

如果：

- 两个 policy 在关键状态下 probability 分布高度相似；
- 同一 action 或相邻 action 都获得明显最高概率；
- deterministic argmax 只是如实暴露了两个相似 policy；

结论：

```text
The two seed1 policies genuinely converged to very similar low-action policies.
```

### Case B — evaluation artifact / argmax compression

如果：

- 两个 policy 的完整 action probability 分布差异明显；
- 但 deterministic argmax 最终选到了同一个动作；
- 或 mask/fallback 把不同 policy 映射成同一动作；

结论：

```text
Observed action similarity is partly or mainly an evaluation artifact.
```

### Case C — shared wrapper/mask constraint

如果：

- DAP1 的可行动作集合被 wrapper/mask 强烈限制；
- 两个模型即使 logits 不同，也只能落到少数相同动作；

结论：

```text
Observed similarity is mainly driven by shared action constraints/masking.
```

### Case D — mixed mechanism

如果以上因素同时存在，明确分别说明贡献，不强行单选。

---

## 6. 额外检查：100K 的退化是渐进还是突然

利用已有 Augmented update logs（若 Original seed1 无 update-level logs，不补造）。

对 Augmented seed1：

- 检查 entropy_loss 后期是否持续下降；
- 检查 approx_kl 是否始终很小；
- 看 75K→100K 期间是否是“逐渐变得确定性”还是某次 update 突然跳变。

这里只做辅助判断，不把 entropy/KL 当成唯一根因证据。

---

## 7. 最终报告

生成：

```text
docs/yc_seed1_evaluation_mechanism_check.md
```

必须回答：

```text
1. validation 是否 deterministic=True？
2. action grid/index 如何映射？
3. DAP1 mask 允许哪些动作？
4. 是否存在 fallback/default action？
5. 45 mm 是否由动作排序、mask 或 fallback 结构性偏好造成？
6. Original seed1 和 Augmented seed1 的 logits/probabilities 是否真正相似？
7. 两者看起来相同，是 policy 真相似，还是 evaluation 把差异压平？
8. 这是否改变上一轮 “seed-dependent local optimum / policy basin” 的判断？
9. 下一步是否仍需要 PPO exploration/stability experiment？
```

---

## 8. 禁止事项

本轮禁止：

```text
重新训练
增加 seed
修改 deterministic 设置后重新定义正式结果
修改 action mask
修改 fallback
修改 reward
修改 PPO 参数
修改 action space
修改 weather augmentation
进入 G×E V2
进入其他站点
```

如果发现 evaluation 机制确实有问题，只报告：

```text
recommended fix
```

不要自动修改正式 pipeline。

---

## 9. 最终目标

这轮只解决一个问题：

> **Original seed1 和 Augmented seed1 在 100K 近乎相同的单次 DAP1/45mm 灌溉行为，究竟是两个 policy 真正收敛到相似坏策略，还是 deterministic evaluation / action masking / fallback 造成的表观一致。**

先把这个机制查清，再决定是否做 PPO stability/exploration 对照实验。
