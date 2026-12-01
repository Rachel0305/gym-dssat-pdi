# Codex 任务：025 — YC PPO Original seed0 fixed KL-GUARD cross-training-seed replication
## 目的：在独立 PPO 训练 seed 上，验证固定 KL guard 是否仍能抑制后期策略退化/坍缩

# 0. 为什么本轮做 Original seed0

024 已在 Original PPO seed1 的同一个 75K 好策略起点上完成 5-RNG paired validation：

- CONTROL collapse = 1/5
- fixed KL-GUARD collapse = 0/5
- RNG2 从 full collapse 改善为 non-collapse / partial degradation
- RNG1/3/4/5 无 material harm
- fixed effective KL threshold = `1.0e-4`
- threshold 未调参

但这些证据仍然只来自：

> 同一个 Original PPO training seed1 + 同一个 75K checkpoint

因此下一步必须跨 **training seed**，而不是继续围绕 seed1 调 threshold。

Original seed0 的历史训练轨迹曾出现：

> 早期高产策略约 8200 kg/ha，之后明显退化，100K 约 6000 kg/ha

注意：
- seed0 的 75K 已经不是“好策略”起点；
- 因此本轮不从 75K continuation 做 rescue；
- 本轮使用 **完整的 seed0 训练复现实验**，从训练起点重新运行 CONTROL 和固定 KL-GUARD 两个分支。

本轮核心问题：

> **把在 seed1 上冻结下来的同一个 KL guard，直接移植到独立 training seed0 后，它还能不能减少策略退化，同时不破坏正常学习？**

# 1. 实验设计：seed0 paired full-training

新跑两个独立分支。

## Branch A — CONTROL

- Original PPO seed0
- 与原始 Original seed0 完全相同的训练配置
- `target_kl=None`
- 从训练起点运行到 100K

## Branch B — FIXED KL-GUARD

- Original PPO seed0
- 除 KL guard 外与 CONTROL 完全相同
- configured `target_kl = 6.666666667e-05`
- 若源码语义仍为 `approx_kl > 1.5 * target_kl`
- effective threshold 必须验证为 `1.0e-4`
- 从训练起点运行到 100K

两分支：

- 使用同一个 training seed = 0
- 使用同一个 Original 数据、IC、cultivar、训练年份、奖励、状态、动作、mask、网络、优化器超参数
- 分开隔离目录执行
- 记录完整配置与关键文件 hash

说明：

> 这是 paired-by-training-seed comparison。
> 一旦 KL guard 改变某次 update 的 epoch 数，两分支后续随机流可能发生分叉，因此不能声称它们在 intervention 之后共享逐步完全相同的随机序列。

# 2. 固定 intervention：不得再调

KL-GUARD 固定沿用 seed1 已冻结设置：

- effective threshold = `1.0e-4`
- configured `target_kl = 6.666666667e-05`

禁止：

- threshold sweep
- 根据 seed0 结果调 threshold
- entropy coefficient 修改
- clip range 修改
- learning rate 修改
- n_steps 修改
- batch size 修改
- n_epochs 上限修改
- gamma 修改
- GAE 修改
- network 修改
- reward 修改
- observation 修改
- action space 修改
- action mask 修改
- irrigation / fertilizer constraints 修改
- training years 修改
- IC / cultivar 修改
- augmentation
- DQN
- 新算法

本轮唯一科学 intervention：

`fixed KL-based update early stop`

# 3. Checkpoints

CONTROL 与 KL-GUARD 均至少保存：

- 25K
- 50K
- 75K
- 100K

如果现有训练框架自然产生更密集 checkpoint，可以保留，但不得因为看到结果后临时新增用于挑最好模型。

主要跨分支比较固定使用：

- 25K
- 50K
- 75K
- 100K

# 4. Validation

CONTROL 和 KL-GUARD 的上述 checkpoints 全部使用与既有 YC 实验一致的：

- deterministic masked validation
- validation years = 2014–2023
- 同一 validation code path

分别输出：

`results/yc_ppo_original_seed0_control_checkpoint_validation.csv`

`results/yc_ppo_original_seed0_klguard_checkpoint_validation.csv`

至少包括：

- branch
- checkpoint
- year
- yield
- I
- N
- PFP_N
- WP_ET
- invalid
- fallback

以及每 checkpoint 聚合：

- mean_yield
- sd_yield
- mean_I
- mean_N

# 5. Training metrics

分别输出：

`results/yc_ppo_original_seed0_control_training_metrics.csv`

`results/yc_ppo_original_seed0_klguard_training_metrics.csv`

至少记录：

- branch
- global_step
- approx_kl
- clip_fraction
- entropy_loss
- policy_gradient_loss
- value_loss
- explained_variance
- learning_rate
- clip_range
- epochs_attempted
- epochs_completed
- optimizer_steps_completed
- kl_guard_triggered
- kl_at_trigger

CONTROL 的 guard 字段可为空 / false，但字段结构保持一致。

KL-GUARD 必须汇总：

- overall trigger rate
- mean completed epochs
- mean optimizer steps
- optimizer-step fraction

用于确认不是靠冻结训练维持结果。

# 6. Guard 触发的时间结构

按固定窗口汇总：

- 0–25K
- 25–50K
- 50–75K
- 75–100K

比较 CONTROL vs KL-GUARD：

- approx_kl mean
- approx_kl median
- clip_fraction mean / median
- entropy
- policy_gradient_loss
- value_loss
- explained_variance

KL-GUARD 另外报告：

- trigger rate
- mean completed epochs
- mean optimizer steps

输出：

`results/yc_ppo_original_seed0_control_vs_klguard_update_windows.csv`

只做描述性比较，不声称 KL 是唯一因果根因。

# 7. Historical seed0 只做外部一致性核对

请读取既有 Original seed0 的历史 checkpoint validation / benchmark 结果，生成：

`results/yc_ppo_original_seed0_historical_vs_new_control.csv`

比较历史 seed0 与本轮新 CONTROL：

- 25K
- 50K
- 75K
- 100K mean yield
- I
- N

目的：

> 判断新 CONTROL 是否复现 seed0 历史上的“早期高产、后期退化”表型。

但注意：

- 历史 run 不是本轮 paired comparator；
- 本轮 primary paired comparator 是 **新 CONTROL vs 新 KL-GUARD**；
- 即使历史数值不逐点完全一致，也不要强行修复、调参或追逐 exact parity。

# 8. Collapse / degradation 判据

沿用 seed1 已冻结的 full-collapse 判据。

若满足任一：

A. `100K mean yield < 6500 kg/ha`

或

B. `best mean yield among {25K, 50K, 75K} - 100K mean yield > 1500 kg/ha`

则：

`full_collapse = True`

否则：

`full_collapse = False`

另外计算：

`pre100_best_drop = best_pre100_yield - yield_100K`

不得因 seed0 数据重新调阈值。

# 9. Material harm 判据

如果新 CONTROL 不发生 full collapse，则主要检查 guard 是否伤害正常学习。

定义：

`MATERIAL_HARM=True`

若满足任一：

1. CONTROL non-collapse，但 KL-GUARD full-collapse；
2. KL-GUARD 100K yield < CONTROL 100K yield 的 95%；
3. KL-GUARD pre100_best_drop > 700 kg/ha，而 CONTROL 不满足这一情况。

否则：

`MATERIAL_HARM=False`

# 10. Seed0 paired summary

输出：

`results/yc_ppo_original_seed0_control_vs_klguard_paired.csv`

至少包含：

- branch
- yield_25K
- yield_50K
- yield_75K
- yield_100K
- best_pre100_yield
- pre100_best_drop
- full_collapse
- I_100K
- N_100K
- approx_kl_75_100_mean
- approx_kl_75_100_median
- trigger_rate
- optimizer_step_fraction

并明确计算：

- `delta_yield_100K = KL-GUARD - CONTROL`
- `delta_drop = KL-GUARD drop - CONTROL drop`

# 11. Primary decision

最终只能从以下四类中选择。

## A. `SEED0_KL_GUARD_CROSSSEED_PROMISING`

必须同时满足：

1. 新 CONTROL `full_collapse=True`
2. KL-GUARD `full_collapse=False`
3. KL-GUARD 100K mean yield >= `7500 kg/ha`
4. KL-GUARD pre100_best_drop <= `700 kg/ha`
5. KL-GUARD 非冻结，存在真实 optimizer updates

## B. `SEED0_KL_GUARD_PARTIAL_RESCUE`

如果：

- 新 CONTROL `full_collapse=True`
- KL-GUARD 相比 CONTROL 100K yield 提高 >= `1000 kg/ha`
- 但未满足 A 的完全标准

## C. `SEED0_CONTROL_NONCOLLAPSE_INCONCLUSIVE`

如果：

- 新 CONTROL `full_collapse=False`
- 且 KL-GUARD `MATERIAL_HARM=False`

## D. `SEED0_KL_GUARD_NOT_SUPPORTED`

满足任一：

- 新 CONTROL collapse，但 KL-GUARD 仍 collapse 且 100K 改善 <1000 kg/ha；
- KL-GUARD 出现 MATERIAL_HARM；
- guard 实际冻结训练。

# 12. 解释边界

即使结果为 `SEED0_KL_GUARD_CROSSSEED_PROMISING`，也只能说：

> The fixed KL guard generalized from Original training seed1 to an independent Original training seed0 run under the YC setting.

不能说：

- 已经普遍解决 PPO collapse
- 已跨站点验证
- 已跨 augmentation 验证
- KL 是唯一根因
- collapse 概率已经精确估计
- seed0 与 seed1 的退化机制完全相同

# 13. 输出报告

新建：

`docs/yc_ppo_original_seed0_fixed_klguard_crossseed_replication.md`

至少输出：

- `results/yc_ppo_original_seed0_control_training_metrics.csv`
- `results/yc_ppo_original_seed0_klguard_training_metrics.csv`
- `results/yc_ppo_original_seed0_control_checkpoint_validation.csv`
- `results/yc_ppo_original_seed0_klguard_checkpoint_validation.csv`
- `results/yc_ppo_original_seed0_control_vs_klguard_update_windows.csv`
- `results/yc_ppo_original_seed0_historical_vs_new_control.csv`
- `results/yc_ppo_original_seed0_control_vs_klguard_paired.csv`
- `results/yc_ppo_original_seed0_klguard_decision.csv`

# 14. 禁止自动继续

本轮结束后禁止自动：

- 跑 Original seed2
- 跑 Augmented
- 扩其他 site
- 跑 RNG expansion
- 调 KL threshold
- 修改 PPO hyperparameters
- 跟进 RNG2 partial degradation
- 开新 intervention

无论结果如何，先停止并报告。

# 15. 最终必须回答

1. 新 CONTROL seed0 是否完整跑到 100K？
2. 新 KL-GUARD seed0 是否完整跑到 100K？
3. 新 CONTROL 是否复现“早期高产、后期退化/坍缩”表型？
4. 新 CONTROL 100K yield / full_collapse 状态是什么？
5. KL-GUARD 100K yield / full_collapse 状态是什么？
6. 100K yield improvement 是多少？
7. KL-GUARD 是否真实触发且未冻结？
8. 75–100K update magnitude 是否被降低？
9. historical seed0 与新 CONTROL 的关系是 exact-like / phenotype-consistent / nonreproduced 中哪一种？
10. 最终只能输出：
   - `SEED0_KL_GUARD_CROSSSEED_PROMISING`
   - `SEED0_KL_GUARD_PARTIAL_RESCUE`
   - `SEED0_CONTROL_NONCOLLAPSE_INCONCLUSIVE`
   - `SEED0_KL_GUARD_NOT_SUPPORTED`

最终状态：

`YC_PPO_ORIGINAL_SEED0_FIXED_KLGUARD_CROSSSEED_COMPLETE`
