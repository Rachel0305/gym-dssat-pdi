# Codex 任务：027 — YC PPO KL-GUARD harm mechanism diagnostic
## 目的：解释为什么同一个 fixed KL guard 能救 CRNG2，却伤害 CRNG1/CRNG3

# 0. 已知背景

026 已完成 seed0@25K 的 3-RNG paired retention screen。

共同起点：
- Original PPO training seed0
- 025 CONTROL seed0@25K checkpoint
- deterministic masked validation mean yield ≈ `8201.599 kg/ha`

3 对 continuation 结果：

- CRNG1:
  - CONTROL 100K = `8201.28`
  - KL-GUARD 100K = `6843.75`
  - Δyield = `-1357.53`
  - CONTROL class = `RETAINED`
  - GUARD class = `PARTIAL_DEGRADATION`
  - material harm = `True`

- CRNG2:
  - CONTROL 100K = `6034.56`
  - KL-GUARD 100K = `8202.48`
  - Δyield = `+2167.92`
  - CONTROL class = `COLLAPSE`
  - GUARD class = `RETAINED`
  - material harm = `False`

- CRNG3:
  - CONTROL 100K = `8202.76`
  - KL-GUARD 100K = `7471.00`
  - Δyield = `-731.77`
  - CONTROL class = `RETAINED`
  - GUARD class = `PARTIAL_DEGRADATION`
  - material harm = `True`

026 primary decision：
`SEED0_RETENTION_GUARD_NOT_SUPPORTED`

已有一个待检验工作假设：

> CRNG2 的 CONTROL 本身存在明显 critic/value-function 恶化，因此 KL guard 的 update truncation 可能真正抑制了一次危险训练过程；
> CRNG1/3 的 CONTROL 本来稳定，而 KL guard 在没有真实 instability 的情况下反复 early-stop，可能对 actor/critic 学习造成副作用。

注意：这只是待检验假设，不得先验当成结论。

# 1. 本轮只做诊断，不跑新训练

本任务禁止新增任何 PPO 训练。

允许：
- 读取 026 已有 6 条 training metrics
- 读取 026 已有 validation/checkpoint 结果
- 读取 026 pairwise / update-window summary
- 读取当前 MaskablePPO / PPO training-loop 源码
- 读取 optimizer 定义、loss 计算、KL early-stop 实现
- 必要时写只读分析脚本生成诊断 CSV / Markdown

禁止：
- 重新训练 CRNG1/2/3
- 新增 CRNG
- 调 KL threshold
- 改源码
- 跑新的 intervention
- 跑 seed2 / Augmented / site expansion

# 2. 第一部分：三条 CONTROL 的 value-function health 对比

对 CRNG1/2/3 的 CONTROL，固定按窗口：

- 25–35K
- 35–50K
- 50–75K
- 75–100K

汇总至少：

- approx_kl mean / median / max
- clip_fraction mean / median / max
- entropy_loss mean / median
- policy_gradient_loss mean / median
- value_loss mean / median / max
- explained_variance mean / median / min
- learning_rate
- clip_range
- optimizer-step count

输出：

`results/yc_ppo_seed0_25k_control_value_health_by_window.csv`

重点回答：

1. CRNG2 的 CONTROL 是否在 collapse 前出现明显 value-function deterioration？
2. 这种 deterioration 是否在 CRNG1/3 CONTROL 中缺失？
3. value_loss / explained_variance 的恶化发生在 yield 明显下滑之前、同时还是之后？
4. CRNG2 是否有一个可识别的“pre-collapse critic instability”阶段？

不要只看 pooled 平均，必须保留每个 CRNG 的单独结果。

# 3. 第二部分：GUARD 分支相对 CONTROL 的偏离时间

对 CRNG1/2/3，构建 CONTROL vs KL-GUARD 的时间对照。

固定窗口仍为：

- 25–35K
- 35–50K
- 50–75K
- 75–100K

至少比较：

- approx_kl
- clip_fraction
- entropy_loss
- policy_gradient_loss
- value_loss
- explained_variance
- epochs_attempted
- epochs_completed
- optimizer_steps_completed
- kl_guard_triggered
- trigger rate

输出：

`results/yc_ppo_seed0_25k_guard_vs_control_divergence_by_window.csv`

对每个 CRNG，明确指出：

- GUARD 和 CONTROL 首次出现明显 training-diagnostic divergence 的窗口
- GUARD 和 CONTROL 首次出现明显 validation/yield divergence 的 checkpoint
- training divergence 是否先于 performance divergence

这里“明显”不要临时发明统计阈值。
只用：
- 数值差异
- 相对变化
- 时间顺序
做描述性判断。

# 4. 第三部分：重点审计 CRNG1 / CRNG3 的 harm 时间结构

CRNG1、CRNG3 是 material-harm 轨迹。

重点追踪：

## CRNG1
- GUARD 是否从某个窗口开始持续增加 trigger frequency？
- explained_variance 是否在 guard 高频触发后开始下降？
- value_loss 是否在 guard 高频触发后抬升？
- policy entropy / policy-gradient behavior 是否同时变化？
- yield / I / N 的恶化首次出现在哪个 checkpoint？

## CRNG3
特别关注：
- 75K 仍约 `8201.57`
- 100K 掉到约 `7471`
- 75–100K guard trigger rate 已知较高（约 `0.457`，请用实际 CSV 复核）
- 是否存在：
  1. trigger 增加
  2. completed epochs / optimizer steps 减少
  3. critic/value 指标随后恶化
  4. 100K yield / management behavior 再恶化
  的时间顺序

输出：

`results/yc_ppo_seed0_25k_guard_harm_timeline_crng1_crng3.csv`

# 5. 第四部分：重点审计 CRNG2 的 rescue 时间结构

CRNG2 是唯一 guard 明显成功的轨迹。

重点验证：

- CONTROL explained_variance 是否从正值持续恶化并在后期转负
- CONTROL value_loss 是否同步上升
- 这些信号是否早于或同步于 yield collapse
- GUARD trigger rate 是否在对应危险窗口明显上升
- GUARD 下 explained_variance / value_loss 是否相对 CONTROL 更稳定
- GUARD 下 yield / I / N 是否最终保持在正常高产区间

输出：

`results/yc_ppo_seed0_25k_guard_rescue_timeline_crng2.csv`

# 6. 第五部分：源码级 KL early-stop 审计

请定位当前实验实际使用的 MaskablePPO / PPO training loop，
不要根据印象回答。

必须给出实际代码路径、函数名、关键行号或代码片段位置。

回答以下问题：

## 6.1 KL stop 发生在哪个层级？

确认：

- 是停止当前 minibatch 后续计算？
- 停止当前 epoch？
- 停止剩余 epochs？
- 还是直接结束整个 train() call？

必须根据源码实际逻辑回答。

## 6.2 KL stop 是否会同时减少 critic/value updates？

检查：

- policy loss 和 value loss 是否在同一个 minibatch 内计算
- actor / critic 是否共享一个 optimizer
- optimizer.step() 是否同时更新 policy 与 value 参数
- early-stop 触发后，后续 minibatches / epochs 是否都不再执行
- 因此 future critic/value optimizer steps 是否也被一并减少

输出明确结论：

- `VALUE_UPDATES_REDUCED_BY_KL_STOP = YES/NO/PARTIAL/UNKNOWN`

## 6.3 shared / separate parameters

确认：

- actor 与 critic 是否共享 feature extractor
- policy head / value head 是否独立
- 是否使用一个 optimizer 覆盖全部 trainable parameters
- 如果 early stop，哪些参数未来更新次数被减少

## 6.4 optimizer/state correctness

检查是否存在真正的工程问题：

- partial epoch 结束后 optimizer state 是否被正确保留
- Adam moments 是否正常持续
- 下一个 rollout/update 是否会继续使用正常 optimizer state
- 是否有 optimizer reinitialize
- 是否有 scheduler reset
- 是否有 checkpoint/load 中断
- 是否存在某种“early stop 后状态未保存/恢复”的代码 bug

如果没有证据，明确写：

`NO_OBVIOUS_OPTIMIZER_STATE_BUG_FOUND`

不要把正常的 PPO early-stop 行为误判为 bug。

输出：

`results/yc_ppo_klguard_source_semantics_audit.csv`

# 7. 第六部分：将源码语义与轨迹结果连接起来

根据第 2–6 部分证据，判断以下候选解释。

## H1 — Dangerous trajectory suppression

> CRNG2 的 CONTROL 本身已出现 critic/value instability；
> guard 在危险窗口触发较多，并抑制进一步失控。

分类：
- SUPPORTED
- PARTIALLY_SUPPORTED
- NOT_SUPPORTED
- INSUFFICIENT_EVIDENCE

## H2 — Healthy-trajectory over-intervention

> CRNG1/3 CONTROL 本身健康；
> fixed KL threshold 在这些轨迹上仍频繁触发，
> 造成不必要的 update truncation。

分类同上。

## H3 — Critic update starvation / collateral truncation

> KL stop 的触发依据是 actor/policy KL，
> 但实现上 early stop 同时减少了后续 critic/value optimizer updates，
> 因而可能在 healthy trajectories 上产生 collateral harm。

分类同上。

注意：
- 即使源码确认 value updates 被减少，也不能仅凭此直接证明它造成了 harm；
- 必须结合时间序列证据判断。

## H4 — Optimizer/state bug

> harm 是由 early-stop 后 optimizer state / scheduler / save-load 工程 bug 引起。

分类同上。

除非有明确代码证据，否则不要支持 H4。

# 8. 关键判据：是否值得做“actor-only guard”下一轮实验

本任务不允许实施 actor-only guard，
但必须判断它是否值得成为下一个候选方法。

定义：

`ACTOR_ONLY_GUARD_NEXT = YES`

必须同时满足：

1. 源码确认当前 KL early-stop 会减少 critic/value updates；
2. CRNG1/3 harm 出现前后存在 value-function deterioration 或 critic-learning divergence 的描述性证据；
3. CRNG2 rescue 又与真实 instability signal 对齐；
4. 没有发现更直接的 optimizer/state bug 足以解释现象。

否则：

`ACTOR_ONLY_GUARD_NEXT = NO` 或 `INSUFFICIENT_EVIDENCE`

这只是候选方向判断，不是结果宣称。

# 9. 另一个候选：conditional guard

同时判断：

`CONDITIONAL_GUARD_NEXT = YES/NO/INSUFFICIENT_EVIDENCE`

只有在以下情况支持 YES：

- CRNG2 CONTROL 在真正 collapse 前存在 CRNG1/3 CONTROL 没有的可观察 instability signal
  （例如 explained_variance 明显下降 / 转负 + value_loss 上升 + KL异常）
- 该差异在时间上早于最终 yield collapse
- 因此存在“只在危险状态介入”的可观察依据

若只是事后现象，不能支持 conditional guard。

# 10. 禁止把本轮写成新方法成功

本轮只是机制诊断。

禁止结论：

- “actor-only guard 会成功”
- “conditional guard 会成功”
- “critic starvation 已被证明是 harm 根因”
- “KL 是唯一 collapse 根因”
- “adaptive guard 已经建立”

允许结论格式：

> Evidence is consistent with...
> Evidence suggests...
> Source semantics show...
> This motivates a future intervention...

# 11. 输出文件

生成：

`docs/yc_ppo_seed0_25k_klguard_harm_mechanism_diagnostic.md`

至少输出：

- `results/yc_ppo_seed0_25k_control_value_health_by_window.csv`
- `results/yc_ppo_seed0_25k_guard_vs_control_divergence_by_window.csv`
- `results/yc_ppo_seed0_25k_guard_harm_timeline_crng1_crng3.csv`
- `results/yc_ppo_seed0_25k_guard_rescue_timeline_crng2.csv`
- `results/yc_ppo_klguard_source_semantics_audit.csv`
- `results/yc_ppo_seed0_25k_klguard_hypothesis_classification.csv`
- `results/yc_ppo_seed0_25k_klguard_next_intervention_decision.csv`

# 12. 最终必须回答

1. CRNG2 CONTROL 是否存在明显的 pre-collapse value-function instability？
2. CRNG1/3 CONTROL 是否缺乏相同 instability？
3. CRNG1/3 GUARD 的 value-function 指标是否在 harm 前出现系统性恶化？
4. 当前 KL early-stop 到底停止什么：minibatch / epoch / remaining epochs / train call？
5. 当前 KL stop 是否会连带减少 critic/value updates？
6. actor / critic 是否共享 optimizer / feature extractor？
7. 是否存在 optimizer/state 工程 bug 证据？
8. H1/H2/H3/H4 分别是什么结论？
9. `ACTOR_ONLY_GUARD_NEXT` = YES / NO / INSUFFICIENT_EVIDENCE？
10. `CONDITIONAL_GUARD_NEXT` = YES / NO / INSUFFICIENT_EVIDENCE？
11. 哪个候选更值得下一步优先测试？
12. 最终只能输出以下之一：
   - `KL_GUARD_HARM_MECHANISM_LOCALIZED`
   - `KL_GUARD_HARM_MECHANISM_PARTIAL`
   - `KL_GUARD_HARM_MECHANISM_UNRESOLVED`

最终状态：

`YC_PPO_KLGUARD_HARM_MECHANISM_DIAGNOSTIC_COMPLETE`

# 13. Stop boundary

本轮结束后禁止自动：

- 修改 PPO / MaskablePPO 源码
- 实现 actor-only guard
- 实现 conditional guard
- 调 KL threshold
- 重跑 026
- 新增 CRNG
- 跑 seed2
- 跑 Augmented
- 跑其他 site

先停止并报告诊断结果。
