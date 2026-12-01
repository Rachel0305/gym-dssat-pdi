# Codex 任务：028 — YC PPO online pre-collapse warning signal diagnostic
## 目的：从现有 CONTROL 轨迹中寻找“什么时候该开 KL guard”的在线预警信号
## 核心原则：只做只读诊断，不训练、不调 KL threshold、不实现 conditional guard

# 0. 背景与当前科学问题

027 已确认：

1. fixed always-on KL guard 不是通用 retention 工具；
2. CRNG2 CONTROL 是真正发生 collapse 的轨迹；
3. CRNG1/3 CONTROL 最终 retained；
4. CRNG2 CONTROL 后期存在明显 critic/value instability：
   - value_loss 后期升高
   - explained_variance 后期下降并转负
5. CRNG1/3 CONTROL 没有同等级别的持续恶化；
6. 当前 KL early-stop 会同时减少 policy/value 后续 optimizer steps；
7. 但 CRNG1/3 guard-side harm 并没有一致的 critic 恶化证据，因此：
   - `ACTOR_ONLY_GUARD_NEXT = INSUFFICIENT_EVIDENCE`
   - `CONDITIONAL_GUARD_NEXT = YES`
8. 027 最终状态：
   `KL_GUARD_HARM_MECHANISM_PARTIAL`

现在真正要回答的是：

> **在不看未来结果的前提下，训练进行到某个时刻时，能不能从在线可见的 PPO diagnostics 中识别“CRNG2 正在进入危险状态”，同时不误报 CRNG1/3？**

也就是说，本轮寻找的是：

> **online warning signal / trigger candidate**

不是新方法，不是 guard 调参。

---

# 1. 本轮严格只读

禁止：

- 新 PPO 训练
- 重跑 026
- 新增 continuation RNG
- 修改 PPO/MaskablePPO
- 实现 conditional guard
- 调 KL threshold
- 调 actor/critic
- 跑 seed2
- 跑 Augmented
- 跑其他 site

允许：

- 读取 026 的 CRNG1/2/3 CONTROL training metrics
- 读取 026 CONTROL validation/checkpoint 结果
- 读取 027 已生成诊断
- 读取源码确认 logging timing / metric semantics
- 写只读分析脚本
- 生成新的 CSV / Markdown

---

# 2. Primary evidence 只用 CONTROL 轨迹

主分析只使用：

- CRNG1 CONTROL
- CRNG2 CONTROL
- CRNG3 CONTROL

不要使用 KL-GUARD 分支来设计预警器。

理由：

> 目标是识别“原本什么时候需要 guard”，因此 trigger discovery 必须来自未干预 CONTROL 训练。

KL-GUARD 数据最多只能在报告最后作为 context，不得参与 trigger threshold 的定义。

---

# 3. 先验证 metrics 是否真能“在线”获得

对以下指标逐项确认：

- approx_kl
- clip_fraction
- entropy_loss
- policy_gradient_loss
- value_loss
- explained_variance
- learning_rate
- clip_range

必须回答：

1. 该指标在 PPO update 的什么时点产生？
2. 是否在该 update 完成后、下一次 rollout/update 前已经可用？
3. 是否依赖未来 rollout / validation / future checkpoint？
4. 是否存在未来信息泄漏？

输出：

`results/yc_ppo_online_metric_availability_audit.csv`

分类：

- `ONLINE_AVAILABLE`
- `NOT_ONLINE_AVAILABLE`
- `AMBIGUOUS`

只有 `ONLINE_AVAILABLE` 的指标才能进入 primary warning trigger。

---

# 4. 构建逐-update CONTROL timeline

把 CRNG1/2/3 CONTROL training metrics 转成统一逐-update时间轴。

输出：

`results/yc_ppo_seed0_25k_control_per_update_timeline.csv`

至少字段：

- continuation_rng
- global_step
- update_index
- approx_kl
- clip_fraction
- entropy_loss
- policy_gradient_loss
- value_loss
- explained_variance
- learning_rate
- clip_range

不得只保留窗口平均。

---

# 5. Performance anchors：只用于事后定位，不允许参与在线 trigger

已知 deterministic validation checkpoints：

- 25K
- 35K
- 50K
- 75K
- 100K

CRNG2：
- 25K ≈ 8201.6
- 35K ≈ 6827.1
- 50K ≈ 6827.1
- 75K ≈ 6682.2
- 100K ≈ 6034.6

CRNG1/3 最终 retained。

定义两个事后 anchor：

## A. `FIRST_OBSERVED_PERFORMANCE_DROP`
CRNG2 第一个明显低于起点的 validation checkpoint：

`35K`

这是“最严格预警目标”。

## B. `FINAL_COLLAPSE_ENDPOINT`
CRNG2：

`100K`

这是“至少能在最终彻底 collapse 前识别”的宽松目标。

注意：

> validation yield 只能用于事后计算 lead time；
> 不能作为在线 trigger 输入。

---

# 6. 固定 primary rolling scheme，禁止 threshold fishing

## 6.1 Primary rolling window

Primary：

`rolling_window = 10 PPO updates`

对所有 `ONLINE_AVAILABLE` 指标计算：

- rolling mean
- rolling median
- rolling min
- rolling max

Sensitivity only：

- 5 updates
- 20 updates

5/20 只用于检查方向是否极度依赖窗口长度，
不得从三者里挑最漂亮的一个当 primary。

---

# 7. Baseline normalization：只能使用 continuation 开始后的早期过去数据

Primary baseline：

> 每条 CONTROL trajectory 自己的前 10 个完整 PPO updates

对每个指标计算 baseline：

- median
- MAD
- mean
- SD

然后生成在线 anomaly features。

要求：

- 任何时刻 t 的 anomaly 只能使用 <= t 的数据；
- 不允许用整条 trajectory 的均值/SD 来标准化；
- 不允许用 CRNG2 的未来 collapse 区间反推 baseline。

输出：

`results/yc_ppo_seed0_25k_control_online_features.csv`

---

# 8. 预先冻结候选 warning families

不要做大规模 grid search。

只评估以下预定义候选家族。

## Family A — critic deterioration

### A1
`rolling_median(explained_variance) < 0`

### A2
`rolling_median(explained_variance) < baseline_median - 2*MAD`

### A3
`rolling_median(value_loss) > baseline_median + 2*MAD`

### A4
A2 AND A3

---

## Family B — policy/update instability

### B1
`rolling_median(approx_kl) > 1e-4`

这里的 `1e-4` 不是新调参，
它是之前已经冻结的 KL guard effective threshold。

### B2
`rolling_median(approx_kl) > baseline_median + 2*MAD`

### B3
`rolling_max(approx_kl) > baseline_median + 3*MAD`

---

## Family C — combined critic + policy signal

### C1
(A2 OR A3) AND (B1 OR B2)

### C2
至少满足以下 3 类异常中的 2 类：

1. explained_variance anomaly（A2）
2. value_loss anomaly（A3）
3. approx_kl anomaly（B1 或 B2）

---

# 9. Persistence：避免单次 spike 误报

Primary persistence：

> 候选条件连续满足 `2` 个 rolling evaluation points 才算 trigger。

同时报告但不作为 primary：

- persistence = 1
- persistence = 3

禁止看到结果后改 primary persistence。

---

# 10. 每个候选 trigger 必须输出什么

输出：

`results/yc_ppo_seed0_25k_online_trigger_evaluation.csv`

每个候选（A1-A4, B1-B3, C1-C2）至少记录：

- trigger_name
- rolling_window
- persistence
- CRNG1_first_trigger_step
- CRNG2_first_trigger_step
- CRNG3_first_trigger_step
- CRNG1_triggered_yes_no
- CRNG2_triggered_yes_no
- CRNG3_triggered_yes_no
- CRNG2_lead_vs_35K
- CRNG2_lead_vs_100K
- false_positive_count_on_CRNG1_CRNG3
- trigger_count_CRNG1
- trigger_count_CRNG2
- trigger_count_CRNG3

其中：

`lead_vs_35K = 35000 - first_trigger_step`

`lead_vs_100K = 100000 - first_trigger_step`

正值 = 提前预警；
负值 = 事后触发。

---

# 11. Trigger 分类

每个 candidate 必须归类为以下之一：

## `STRICT_PREWARNING`

必须同时满足：

1. CRNG2 触发；
2. first trigger step < 35K；
3. CRNG1/3 均不触发；
4. trigger 只依赖 online-available metrics；
5. primary rolling=10, persistence=2 下成立。

---

## `LATE_BUT_DISCRIMINATIVE_WARNING`

必须同时满足：

1. CRNG2 触发；
2. 35K <= first trigger step < 75K；
3. CRNG1/3 均不触发；
4. 可在 final collapse 前提供明显 lead time；
5. primary rolling=10, persistence=2 下成立。

说明：

> 这不能叫“prevent first degradation”，
> 但可能适合“prevent further deterioration / late collapse”。

---

## `NON_DISCRIMINATIVE`

若：

- CRNG1/3 也频繁触发
或
- CRNG2 不触发
或
- 只在 >=75K 后才首次触发
或
- 依赖未来信息

---

# 12. 不允许把三条轨迹“拟合到完美分开”

非常重要：

禁止：

- 自动优化 MAD multiplier
- 自动搜索 KL threshold
- 自动搜索 persistence
- 自动搜索 rolling window
- decision tree / random forest / logistic regression
- supervised classifier
- 用 yield label 拟合 trigger
- 使用 CRNG1/2/3 全部未来结果后再反推阈值

本轮目标是：

> **看预先定义、可解释的 online diagnostics 是否已经包含可用预警信息。**

不是训练一个三样本分类器。

---

# 13. Change-point 辅助诊断

允许做一个 purely descriptive change-point 分析，
但不得用于 primary trigger decision。

可使用：

- rolling slope
- cumulative sum / CUSUM
- first sustained sign change

对象：

- explained_variance
- value_loss
- approx_kl

输出：

`results/yc_ppo_seed0_25k_control_change_point_descriptive.csv`

目的：

> 帮助判断 CRNG2 的 critic/policy instability 是否存在连续恶化过程。

禁止根据 change-point 结果重新设计阈值。

---

# 14. 重点回答：CRNG2 最早什么时候“可被识别为危险”

生成：

`results/yc_ppo_seed0_25k_crng2_warning_timeline.csv`

至少包含：

- global_step
- rolling explained_variance
- rolling value_loss
- rolling approx_kl
- A-family states
- B-family states
- C-family states
- persistence state
- earliest strict warning
- earliest late warning

并在报告里明确区分：

### 如果 <35K：
> 真正 pre-first-drop warning

### 如果 35–75K：
> first degradation 已经发生，但能在进一步 collapse 前识别

### 如果 >=75K：
> 太晚，作为 conditional guard trigger 价值有限

---

# 15. False-positive audit：CRNG1 / CRNG3

生成：

`results/yc_ppo_seed0_25k_crng1_crng3_false_positive_audit.csv`

重点看：

- 哪些候选在健康轨迹触发
- 是偶发 spike 还是持续 trigger
- persistence=2 是否能过滤掉
- CRNG1/3 的 trigger 是否集中在它们后来仍 retained 的时期

这一步直接决定 conditional guard 是否可能避免 always-on guard 的误伤。

---

# 16. Sensitivity：只检查稳健性，不用于挑结果

Primary：
- rolling=10
- persistence=2

Sensitivity：
- rolling=5 / 20
- persistence=1 / 3

只回答：

> primary candidate 的方向是否完全依赖一个任意窗口设置？

若 primary STRICT/LATE warning 只在一个非常特殊设置下成立，
应降级证据强度。

---

# 17. Primary decision

最终只能输出以下四类之一。

## A. `ONLINE_WARNING_STRICTLY_FEASIBLE`

必须存在至少一个预定义 candidate：

- primary rolling=10
- persistence=2
- CRNG2 first trigger <35K
- CRNG1/3 zero false positives
- online-only metrics
- sensitivity 不完全崩溃

含义：

> 已存在一个可解释、在线可计算、在首次性能下降前出现的候选预警信号。

---

## B. `ONLINE_WARNING_LATE_BUT_DISCRIMINATIVE`

若没有 STRICT，但至少一个 candidate：

- primary rolling=10
- persistence=2
- CRNG2 first trigger 在 35–75K
- CRNG1/3 zero false positives
- online-only metrics
- sensitivity 方向基本保留

含义：

> 不能预防第一次退化，但可能在进一步 collapse 前进行条件干预。

---

## C. `ONLINE_WARNING_NOT_DISCRIMINATIVE`

若：

- candidate 在 CRNG1/3 也触发
或
- CRNG2 没有可靠触发
或
- 首次触发太晚
或
- sensitivity 非常脆弱

---

## D. `ONLINE_WARNING_LOGGING_INSUFFICIENT`

若现有 TensorBoard / metrics 的时序或字段不足以做真正 online 判断。

---

# 18. Conditional guard 下一步判据

本轮不实现 conditional guard，只判断是否值得。

## `CONDITIONAL_GUARD_IMPLEMENT_NEXT = YES`

仅当：

- Primary decision 为
  `ONLINE_WARNING_STRICTLY_FEASIBLE`
  或
  `ONLINE_WARNING_LATE_BUT_DISCRIMINATIVE`

并且：

- 至少一个 candidate 在 CRNG1/3 无 false positive；
- 使用 online-available metrics；
- 不需要未来 validation yield。

否则：

`CONDITIONAL_GUARD_IMPLEMENT_NEXT = NO`

或：

`INSUFFICIENT_EVIDENCE`

如果是 LATE warning，
报告必须明确：

> 目标是避免进一步恶化，而不是预防第一次性能下降。

---

# 19. 输出文件

新建报告：

`docs/yc_ppo_seed0_25k_online_pre_collapse_warning_diagnostic.md`

至少生成：

- `results/yc_ppo_online_metric_availability_audit.csv`
- `results/yc_ppo_seed0_25k_control_per_update_timeline.csv`
- `results/yc_ppo_seed0_25k_control_online_features.csv`
- `results/yc_ppo_seed0_25k_online_trigger_evaluation.csv`
- `results/yc_ppo_seed0_25k_control_change_point_descriptive.csv`
- `results/yc_ppo_seed0_25k_crng2_warning_timeline.csv`
- `results/yc_ppo_seed0_25k_crng1_crng3_false_positive_audit.csv`
- `results/yc_ppo_seed0_25k_online_warning_decision.csv`

---

# 20. 最终必须回答

1. 哪些 PPO diagnostics 真正可在线获得？
2. CRNG2 最早在多少 step 出现可持续异常？
3. 是否早于 35K 第一次 observed performance drop？
4. 是否至少早于 75K / 100K 的进一步退化？
5. CRNG1/3 是否出现同样 trigger？
6. 哪个预定义 candidate 最有区分度？
7. primary rolling=10 / persistence=2 下结果是什么？
8. 5/20 window 与 persistence 1/3 sensitivity 是否保持方向？
9. 是否存在 `STRICT_PREWARNING`？
10. 是否存在 `LATE_BUT_DISCRIMINATIVE_WARNING`？
11. `CONDITIONAL_GUARD_IMPLEMENT_NEXT` = YES / NO / INSUFFICIENT_EVIDENCE？
12. 最终只能输出：
   - `ONLINE_WARNING_STRICTLY_FEASIBLE`
   - `ONLINE_WARNING_LATE_BUT_DISCRIMINATIVE`
   - `ONLINE_WARNING_NOT_DISCRIMINATIVE`
   - `ONLINE_WARNING_LOGGING_INSUFFICIENT`

最终状态：

`YC_PPO_ONLINE_PRECOLLAPSE_WARNING_DIAGNOSTIC_COMPLETE`

---

# 21. Stop boundary

本轮结束后禁止自动：

- 实现 conditional guard
- 修改 PPO/MaskablePPO
- 新增 CRNG
- 重跑 seed0
- 跑 seed2
- 跑 Augmented
- 扩其他 site
- 调 KL threshold
- 调 anomaly threshold
- 自动搜索 trigger

先停止并报告。
