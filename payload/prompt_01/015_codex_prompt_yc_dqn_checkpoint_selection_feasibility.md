# Codex 任务：YC DQN Checkpoint Selection / Early-Stopping Feasibility Test
## 目标：不改算法，先检验“防止学会后又学坏”能否通过模型选择解决

## 0. 背景

已知 YC formal DQN 出现明显 learned-policy degradation：

- 部分 checkpoint 已经达到高产；
- seed2 @25K ≈ 8203 kg/ha；
- 继续训练到 50K 后降到 ≈4384 kg/ha，并出现 N-action Q-ranking reversal；
- 因此当前问题已从“DQN 学不会”转为：
  > **DQN 会学会，但可能在后续训练中把好策略弄丢。**

本轮不继续追 root cause。

本轮只回答：

> **如果不用固定 100K 最终模型，而是在训练过程中用一个不看 held-out validation 的规则选择 checkpoint，能否避免 policy degradation？**

这是一个 checkpoint-selection / early-stopping feasibility test。

---

# 1. 严格禁止

禁止：

```text
重新训练 DQN
调参
修改 reward/state/action/mask
修改 formal checkpoint
使用 2014–2023 validation 年份参与 checkpoint 选择
事后根据 validation yield 挑 checkpoint
```

允许：

```text
读取既有 25K/50K/75K/100K checkpoints
对这些 checkpoint 做 deterministic evaluation
使用训练域 2004–2013 作为 checkpoint-selection domain
最后再读取已有 2014–2023 validation 结果做 held-out comparison
```

---

# 2. 分析对象

Formal YC DQN：

```text
seed 0
seed 1
seed 2
```

每个 seed：

```text
25K
50K
75K
100K
```

共 12 个 checkpoint。

---

# 3. Selection-domain evaluation

对每个 checkpoint，在：

```text
2004–2013
```

10 个 training-domain weather years 上做：

```text
epsilon = 0
deterministic masked greedy
```

使用与 formal validation 完全相同的：

```text
YC/YCA lowIC
22D observation
16-action grid
mask/safety/reward chain
physical constraints
```

不要加入 augmentation。

每个 checkpoint 输出：

```text
mean episode return
sd episode return
mean yield
sd yield
mean I
mean N
mean PFP_N (if valid)
mean WP_ET (if exact metric available)
invalid action count
fallback count
```

---

# 4. Primary checkpoint-selection rule

### 必须在看 held-out 2014–2023 结果之前完成选择。

Primary selector：

> **对每个 seed，选择 2004–2013 deterministic mean episode return 最高的 checkpoint。**

如果 episode return 无法可靠从 evaluation 中得到：

- 明确报告；
- 不自行替换规则；
- 停止 primary selector，并输出 `PRIMARY_SELECTOR_UNAVAILABLE`。

不要使用 held-out yield 参与选择。

---

# 5. Diagnostic selector（只作为补充，不作为正式选择）

可额外计算：

> 2004–2013 mean yield 最高的 checkpoint

但必须标记：

```text
DIAGNOSTIC_ONLY
```

用途：

> 看“train-domain reward selector”和“train-domain yield selector”是否一致。

不能把哪个在 held-out 上表现更好就事后升级成 primary。

---

# 6. Held-out comparison

完成 checkpoint 选择后，再读取已有：

```text
2014–2023
```

held-out validation 结果。

对每个 seed 比较：

```text
formal 100K endpoint
vs
primary-selected checkpoint
```

报告：

```text
selected checkpoint
100K held-out mean yield
selected held-out mean yield
yield difference

100K mean I
selected mean I

100K mean N
selected mean N

100K PFP_N
selected PFP_N

100K WP_ET
selected WP_ET
```

---

# 7. Cross-seed summary

计算：

```text
100K endpoint:
mean held-out yield
seed SD

primary-selected:
mean held-out yield
seed SD
```

重点回答：

1. checkpoint selection 是否提高 cross-seed mean yield？
2. 是否降低 seed spread？
3. 是否能避免某些“好策略后续被训练弄丢”的情况？
4. seed2 是否会被 selection-domain rule 在 25K 附近选中？
5. selection rule 是否在三个 seed 上具有一致性，还是只救了单个 seed？

---

# 8. 防止数据泄漏

报告必须明确：

```text
checkpoint selection used only 2004–2013
2014–2023 was held out from the selection rule
```

如果任何代码路径意外读取 2014–2023 来决定 checkpoint：

```text
DATA_LEAKAGE_DETECTED
```

立即停止结论。

---

# 9. 输出文件

至少：

```text
docs/yc_dqn_checkpoint_selection_feasibility.md

results/yc_dqn_checkpoint_selection_domain_eval.csv
results/yc_dqn_checkpoint_selection_decision.csv
results/yc_dqn_checkpoint_selection_heldout_comparison.csv
results/yc_dqn_checkpoint_selection_crossseed_summary.csv
```

---

# 10. 最终分类

只允许：

### A
```text
CHECKPOINT_SELECTION_EFFECTIVE
```

含义：
训练域规则能够明显保留/恢复更好的 held-out policy，说明 learned-policy degradation 可通过模型选择显著缓解。

### B
```text
PARTIALLY_EFFECTIVE
```

含义：
部分 seed 改善，但跨 seed 不一致。

### C
```text
NOT_EFFECTIVE
```

含义：
训练域 checkpoint-selection rule 无法可靠改善 held-out performance。

### D
```text
INSUFFICIENT_EVIDENCE
```

---

# 11. 停止规则

本轮只检验：

> **“不改算法，仅通过 checkpoint selection / early stopping，能否解决已学策略丢失？”**

完成后立即停止。

不要继续：

```text
Double DQN
target-network tuning
reward redesign
new algorithm
seed expansion
site expansion
```

最终状态：

```text
YC_DQN_CHECKPOINT_SELECTION_TEST_COMPLETE
```
