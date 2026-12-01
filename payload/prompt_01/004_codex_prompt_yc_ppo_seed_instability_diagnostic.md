# Codex 任务：YC PPO seed instability 诊断（不训练新模型）

## 0. 任务目的

当前 YC/YCA V1 training-domain augmentation 的 3-seed 复核已经完成。

已知现象：

- Augmented 100K 三种子均值 Yield = 7076.3 kg/ha，高于 Original 的 6540.6 kg/ha，但仍明显低于 Expert；
- Original 与 Augmented 的三种子平均 N 都是 146.667 kg/ha；
- 该 N 均值相同已经确认不是简单数据复制现象，而是不同 seed 的结果平均后巧合相同；
- Original seed1 已出现管理动作多样性不足 / policy collapse 风险；
- seed0 的 Augmented 曾达到约 8200 kg/ha，但 seed1/2 未稳定复现；
- 目前无法区分：
  1. PPO 训练过程本身是否不稳定；
  2. 不同 seed 是否从早期就进入不同局部策略；
  3. Original 与 Augmented 的坏 seed 是否都收敛到同一个“低投入、低产量”退化策略；
  4. augmentation 是否仍然具有稳定的“减缓后期退化”作用。

因此本轮任务只做**诊断**。

> 不训练新模型，不修改任何 PPO / reward / action / constraints / weather augmentation，不做 G×E V2，不进入其他站点。

---

# 1. 数据完整性确认

先做一个最小数据审计。

## 1.1 N = 146.667 的来源核实

明确打印 100K 下每个 method × seed 的 nitrogen：

```text
Original seed0
Original seed1
Original seed2
Augmented seed0
Augmented seed1
Augmented seed2
```

并输出：

```text
mean
sum
source file
source column
```

确认：

- Original 与 Augmented 是否来自各自独立 validation 输出；
- 不存在 method 之间误引用同一中间表；
- 不存在 merge / groupby key 错误；
- 不存在 seed 标签错位；
- 不存在某组结果被覆盖或复制。

如果确认只是不同 seed 数值平均后的巧合，记录：

```text
N duplication status = arithmetic coincidence, no pipeline bug found
```

如果发现任何数据问题，STOP，不继续后续诊断，先修复数据管道并重新生成正式 summary。

---

# 2. Checkpoint 轨迹诊断

使用现有：

```text
Original × seeds 0/1/2
Augmented × seeds 0/1/2
```

四个 checkpoint：

```text
25K
50K
75K
100K
```

validation years：

```text
2014–2023
```

不要重新训练。

## 2.1 每个 seed 单独输出以下指标

对每个 method × seed × checkpoint 输出：

```text
mean Yield
mean Irrigation
mean N
mean PFP_N
mean WP_ET
mean Reward
```

不要只报三 seed 平均。

生成表：

```text
results/yc_seed_instability_checkpoint_metrics.csv
```

## 2.2 核心问题

对每个 seed 回答：

### Q1
Augmented 是否从 25K 到 100K 保持稳定，还是也出现明显下降？

### Q2
Original 的下降是在：

```text
25K→50K
50K→75K
75K→100K
```

哪个阶段最明显？

### Q3
Augmented 相对 Original 的优势：

- 是从早期就存在；
- 还是只在中期出现；
- 还是到后期才出现？

### Q4
seed0/1/2 的分叉发生在什么时候？

如果可能，明确标出：

```text
first divergence checkpoint
```

---

# 3. PPO 内部训练指标诊断

优先使用现有训练日志，不重新训练。

检查：

```text
policy entropy / entropy_loss
approx_kl / KL divergence
value_loss
explained_variance
policy_gradient_loss
clip_fraction
loss
learning_rate
```

如果某些指标项目里没有保存，明确写：

```text
not available in existing logs
```

不要补造。

## 3.1 对比范围

分别比较：

```text
Original seed0 / seed1 / seed2
Augmented seed0 / seed1 / seed2
```

重点关注：

```text
0–25K
25K–50K
50K–75K
75K–100K
```

## 3.2 需要回答

### Q5
Original seed1 是否存在明显优化异常？

例如：

- entropy 突然塌缩；
- KL 异常尖峰；
- explained variance 明显恶化；
- value loss 突然放大；
- clip fraction 长期异常；
- policy gradient 基本失去变化。

### Q6
Augmented seed1/2 是否出现与 Original seed1 相似的内部训练异常？

### Q7
如果内部指标没有明显异常，但最终策略差异仍很大，记录：

> 更像是不同随机初始化 / 探索路径导致落入不同 policy basin，而不是显式 numerical training failure。

---

# 4. 动作分布与策略行为诊断

这是本轮最重要的诊断之一。

直接比较不同 seed 的策略行为，而不是只比较最终 yield。

## 4.1 每个 method × seed × checkpoint 统计

至少统计：

```text
zero-action frequency
nonzero irrigation action frequency
nonzero N action frequency
joint nonzero water+N action frequency
unique action pairs
multiple_nonzero_action_pairs
action pair histogram
mean irrigation dose per intervention
mean N dose per intervention
number of irrigation events
number of N events
total irrigation
total N
mean DAP of irrigation events
mean DAP of N events
```

如果有 daily action log，再统计：

```text
cumulative irrigation trajectory by DAP
cumulative N trajectory by DAP
```

输出：

```text
results/yc_seed_instability_action_summary.csv
results/yc_seed_instability_action_histogram.csv
```

---

# 5. “同一个退化吸引子”假设检验

重点比较：

```text
Original seed1
Augmented seed1
Augmented seed2
```

因为这些是当前最值得怀疑的低投入 / 低产策略。

## 5.1 比较内容

对比：

```text
最终总水
最终总 N
nonzero action counts
action pair frequencies
动作 DAP 分布
累计水轨迹
累计 N 轨迹
yield
WP_ET
reward
```

并定性判断三者是否：

### A. 高度相似
说明它们可能收敛到同一个“保守低投入”策略区域。

### B. 表面都低投入，但动作结构不同
说明不是同一个 attractor，只是不同失败策略最终资源总量相近。

### C. 完全不同
说明 seed variance 更可能来自多个不同局部最优，而不是单一退化解。

不要仅凭最终总 N 相同就判定属于同一个 attractor。

---

# 6. 胁迫响应诊断

如果 daily state/output 已保存，则对 100K 至少比较：

```text
Original seed1
Augmented seed0
Augmented seed1
Augmented seed2
```

提取：

```text
DAP
SWFAC
NSTRES
irrigation action
N action
yield trajectory if available
```

重点看：

- 坏 seed 是否长期处于高水分胁迫却不灌溉；
- 是否长期处于高氮胁迫却不施氮；
- 是否动作窗口内“有胁迫但无响应”；
- seed0 的高产策略与 seed1/2 的主要行为差异出现在什么生育阶段。

如果数据量允许，输出一张代表性的 daily trajectory figure。

---

# 7. 图形输出

生成最多 5 张图，不要做无关图。

## Figure 1
每个 seed 的 checkpoint Yield 轨迹：

```text
Original vs Augmented
25K / 50K / 75K / 100K
```

## Figure 2
每个 seed 的 checkpoint Irrigation 和 N 轨迹。

## Figure 3
PPO 内部训练指标：

优先展示最有诊断价值的 2–4 个：

```text
entropy
approx_kl
explained_variance
value_loss
```

如果日志缺失则不强行生成。

## Figure 4
100K action-pair 分布对比：

```text
Original seed0/1/2
Augmented seed0/1/2
```

## Figure 5
代表性 daily cumulative water/N trajectory：

优先：

```text
Augmented seed0
Augmented seed1
Augmented seed2
Original seed1
```

---

# 8. 最终诊断分类

本轮不要做任何新训练。

根据现有证据，把 YC 当前问题归到以下一个或多个类别：

## Type A — PPO optimization instability
证据示例：

- entropy / KL / value diagnostics 出现明显异常；
- 某 seed 中后期突然失去有效动作；
- checkpoint 中明显发生 policy collapse。

## Type B — seed-dependent local optimum / policy basin
证据示例：

- PPO 内部训练指标没有明显数值异常；
- 但不同 seed 从较早阶段开始走向不同策略；
- 最终形成高投入高产 vs 低投入低产等不同 attractor。

## Type C — shared conservative attractor
证据示例：

- Original seed1 与 Augmented seed1/2 在动作分布、事件时间和累计水氮轨迹上高度相似；
- 表明 augmentation 没有阻止策略进入同一低投入退化解。

## Type D — insufficient training-domain coverage
只有在以下情况下才支持：

- Augmented 在多数 seed 上确实比 Original 更稳定；
- PPO 内部训练指标正常；
- 但所有 Augmented seed 的最终上限都明显低于 Expert；
- 且没有明显 policy collapse / attractor 证据。

不要在没有证据时自动把问题归因于 G×E 不足。

---

# 9. 最终决策

最终只允许给出以下建议之一：

### Recommendation 1
先解决 PPO training stability，再谈 G×E V2。

### Recommendation 2
PPO 本身基本稳定，但存在 seed-dependent local optimum，需要针对探索 / optimization stability 做最小改动实验。

### Recommendation 3
PPO 训练总体稳定，augmentation 也稳定改善，但最终性能上限不足，因此才进入 G×E / training-domain V2。

### Recommendation 4
存在数据 / evaluation pipeline 问题，先修数据。

不要自动执行推荐。

---

# 10. 输出文件

新建独立诊断目录，例如：

```text
experiments/<new_id>_yc_ppo_seed_instability_diagnostic/
```

至少生成：

```text
docs/yc_ppo_seed_instability_diagnostic.md

results/yc_seed_instability_checkpoint_metrics.csv
results/yc_seed_instability_action_summary.csv
results/yc_seed_instability_action_histogram.csv
```

如果训练日志可解析，再生成：

```text
results/yc_seed_instability_ppo_internal_metrics.csv
```

图放入：

```text
figures/
```

不要覆盖 055 / 221YCA / 222 的正式结果。

---

# 11. 最终报告必须回答的 10 个问题

```text
1. N=146.667 相同是否确认不是 pipeline bug？
2. 每个 seed 的 25K→100K Yield 轨迹是什么？
3. Augmented 是否在 3 seeds 下都减缓了 late-training degradation？
4. Original seed1 是何时开始塌缩的？
5. Original seed1 是否存在 PPO 内部训练异常？
6. Augmented seed1/2 是否存在同类内部异常？
7. Original seed1 与 Augmented seed1/2 的动作分布是否高度相似？
8. 坏 seed 是否都表现为“有胁迫但不施水/氮”的保守策略？
9. 当前主要问题更像 training instability、local optimum、shared attractor，还是 training-domain coverage？
10. 下一步应该优先修 PPO，还是进入 G×E V2？
```

---

# 12. 最后强调

本轮是纯诊断。

**禁止：**

```text
重新训练 seed
增加 seed 数量
改 reward
改 action space
改 PPO 参数
加 weather scenario
加 IC
加 genotype
做 G×E V2
进入其他站点
```

目标不是把结果“调好看”，而是先回答：

> **为什么同一套 YC PPO 在不同 seed 下会学出完全不同的水氮管理策略？**

只有把这个问题定位清楚，才决定下一轮实验。
