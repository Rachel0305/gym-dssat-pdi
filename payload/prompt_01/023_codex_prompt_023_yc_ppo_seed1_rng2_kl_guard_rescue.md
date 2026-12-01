# Codex 任务：023 — YC PPO Original Seed1 RNG2 targeted KL-guard rescue test
## 目的：直接测试 KL guard 能否挽救一条“已知会 collapse”的 continuation 轨迹

# 0. 已知背景

当前最关键的 CONTROL 结果：

- 所有 continuation 都从同一个 Original PPO seed1 @75K checkpoint 出发
- 完整 CONTROL 轨迹：
  - RNG1：non-collapse
  - RNG2：collapse
  - RNG3：non-collapse
  - RNG4：non-collapse
  - RNG5：non-collapse
- RNG0：DSSAT infrastructure-censored，不纳入分母

其中 RNG2 是当前唯一完整、可用的已知 collapse trajectory：

- 75K ≈ 8202.778 kg/ha
- 80K ≈ 8202.972
- 85K ≈ 8202.759
- 90K ≈ 8203.224
- 95K ≈ 8202.241
- 100K ≈ 5348.288
- own-best→100K drop ≈ 2854.935 kg/ha

并且 RNG2 的 late `approx_kl` 在 95–100K 明显高于 non-collapse trajectories。

018B 已验证：
- KL guard 实现逻辑可用
- effective KL threshold = `1.0e-4`
- configured `target_kl = 6.6666667e-05`
- guard 不会把训练完全冻死

本任务不再估 collapse rate。
本任务只问：

> 同一个 75K 起点、同一个 continuation RNG=2，如果只增加 KL guard，这条原本会在 100K collapse 的轨迹能否被救回来？

# 1. 对照原则

CONTROL 直接复用已有 RNG2 CONTROL 结果，不重跑。

KL-GUARD 分支必须从：
`Original PPO seed1 @75K checkpoint`

重新开始，恢复：
- policy/value weights
- optimizer state
- num_timesteps
- learning-rate schedule
- clip-range schedule
- 其他可恢复 training metadata

重新初始化：
`continuation RNG = 2`

唯一科学差异：
`加入 KL-based update early stop`

除此之外全部与 RNG2 CONTROL 一致。

# 2. KL guard 固定设置

沿用 018B 已验证语义：

- effective guard threshold = `1.0e-4`
- 若当前 MaskablePPO 源码使用 `approx_kl > 1.5 * target_kl` 触发 early stop
- 则配置：
  `target_kl = 6.6666667e-05`

必须再次确认：
`effective threshold == 1.0e-4`

不得改 threshold。
不得尝试任何 sweep。

# 3. 严格保持其余科学合同不变

禁止修改：
- learning rate
- clip range
- entropy coefficient
- n_steps
- batch size
- n_epochs 上限
- gamma
- GAE lambda
- network
- reward
- observation
- action space
- action mask
- irrigation/fertilizer constraints
- training years
- IC
- cultivar
- augmentation

本轮只允许一个 intervention：
`KL guard`

# 4. 训练

从 75K 训练到 100K：
`+25K env steps`

保存：
- 80K
- 85K
- 90K
- 95K
- 100K

# 5. Training logging

输出：
`results/yc_ppo_s1_rng2_klguard_training_metrics.csv`

至少记录：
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
- kl_guard_triggered
- kl_at_trigger

并汇总：
- trigger rate
- mean completed epochs
- mean optimizer steps completed

用于确认 guard 不是靠“几乎不更新”来保持性能。

# 6. Validation

对 KL-GUARD 的：
- 75K
- 80K
- 85K
- 90K
- 95K
- 100K

使用原 2014–2023 deterministic masked validation。

输出：
`results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv`

至少记录：
- checkpoint
- mean_yield
- sd_yield
- mean_I
- mean_N
- PFP_N
- WP_ET
- invalid
- fallback

# 7. 与已有 RNG2 CONTROL 直接比较

CONTROL 使用已有结果，不重跑。

生成：
`results/yc_ppo_s1_rng2_control_vs_klguard.csv`

至少比较：
- 80K/85K/90K/95K/100K yield
- I
- N
- approx_kl
- clip_fraction
- entropy
- policy_gradient_loss
- value_loss
- explained_variance

重点看：
> CONTROL 在 95–100K collapse，而 KL-GUARD 是否保持高产。

# 8. Late-window update comparison

重点窗口：
- 85–90K
- 90–95K
- 95–100K

比较 CONTROL vs KL-GUARD：
- approx_kl median
- approx_kl mean
- clip_fraction median
- entropy
- completed epochs
- guard trigger rate

输出：
`results/yc_ppo_s1_rng2_control_vs_klguard_late_update_summary.csv`

# 9. 可逆不稳定 / transient disturbance 监测

由于 RNG5 显示“中间扰动后自恢复”，本轮除了终点 collapse 还要看：
- 中间 checkpoint 是否出现 I 明显下降
- yield 是否短暂下降
- 后续是否恢复

但只做描述，不新增分类阈值，不改变 primary decision。

# 10. Primary decision

## A. `RNG2_KL_GUARD_RESCUE_SUCCESS`

必须同时满足：
1. KL-GUARD 100K mean yield >= `7500 kg/ha`
2. KL-GUARD own-best(75–95K) → 100K drop <= `700 kg/ha`
3. KL-GUARD 没有明显冻结：
   - 仍有实际 optimizer updates
   - 不能是几乎所有 rollout 都在极早阶段被截断
4. CONTROL RNG2 既有 collapse 证据保持不变

则输出：
`RNG2_KL_GUARD_RESCUE_SUCCESS`

## B. `RNG2_KL_GUARD_PARTIAL_RESCUE`

若：
- KL-GUARD 100K yield >= 6500 且 < 7500

或：
- 相比 CONTROL 100K 至少提高 1000 kg/ha
- 但仍存在明显 late degradation

则输出：
`RNG2_KL_GUARD_PARTIAL_RESCUE`

## C. `RNG2_KL_GUARD_NO_RESCUE`

若：
- KL-GUARD 100K yield < 6500
或：
- own-best→100K drop >1500 kg/ha
且未达到 partial rescue 条件

则输出：
`RNG2_KL_GUARD_NO_RESCUE`

# 11. 解释边界

即使 `RESCUE_SUCCESS`，也只能说：
> KL guard rescued this known collapse trajectory under RNG2.

不能直接说：
- collapse rate 从20%降到0
- KL guard universally solves PPO collapse
- 已证明 KL causally causes collapse

成功后下一步才是多 RNG paired validation。

# 12. 输出报告

新建：
`docs/yc_ppo_original_seed1_rng2_kl_guard_rescue.md`

至少输出：
- `results/yc_ppo_s1_rng2_klguard_training_metrics.csv`
- `results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv`
- `results/yc_ppo_s1_rng2_control_vs_klguard.csv`
- `results/yc_ppo_s1_rng2_control_vs_klguard_late_update_summary.csv`
- `results/yc_ppo_s1_rng2_klguard_rescue_decision.csv`

# 13. 禁止自动继续

本轮结束后禁止自动：
- 跑其他 RNG 的 KL-GUARD
- 新增 RNG6+
- 调 KL threshold
- 改 entropy
- 改 clip
- 改 lr
- 扩 seed
- 扩 Augmented
- 扩 site

# 14. 最终必须回答

1. RNG2 KL-GUARD 是否完整跑到 100K？
2. effective KL threshold 是否仍为 1e-4？
3. guard 是否真正触发但没有冻结训练？
4. KL-GUARD 是否压低了 95–100K 的 update instability？
5. KL-GUARD 100K yield 是多少？
6. 相比 CONTROL 5348.288 提高多少？
7. 是否保住了 I/N 管理强度？
8. 最终只能输出：
   - `RNG2_KL_GUARD_RESCUE_SUCCESS`
   - `RNG2_KL_GUARD_PARTIAL_RESCUE`
   - `RNG2_KL_GUARD_NO_RESCUE`

最终状态：
`YC_PPO_SEED1_RNG2_KL_GUARD_RESCUE_COMPLETE`
