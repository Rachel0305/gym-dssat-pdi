# Codex 任务：019 — YC PPO Original Seed1 多 RNG CONTROL collapse reproducibility screen
## 目的：先测清楚 collapse 的自然复现率，再决定是否值得继续做 KL-guard 稳定化

# 0. 背景

已完成：

- 017：Original PPO seed1 75K→100K collapse diagnostic
  - formal trajectory: yield ≈ 8202.778 → 5348.288 kg/ha
  - primary classification = `LARGE_UPDATE_INSTABILITY`

- 018B：从同一个 75K checkpoint 做 paired continuation
  - CONTROL 100K ≈ 8205.290 kg/ha
  - KL-GUARD 100K ≈ 8201.719 kg/ha
  - CONTROL 未复现 collapse
  - 75K checkpoint 可恢复 weights / optimizer / timestep / schedules，但 RNG state 未保存；018B continuation 是重新初始化 RNG 后的一条新随机训练轨迹

因此当前核心问题：

> 从完全相同的 75K 好模型出发，只改变 continuation RNG，PPO collapse 到底有多容易复现？

本轮只测 CONTROL，不做任何 stabilization intervention。

# 1. 本轮只做 CONTROL

禁止：
- KL guard / target_kl
- entropy、clip、learning rate、GAE、gamma 调整
- network 调整
- reward/state/action/mask 修改
- augmentation
- 新 site / 新 PPO variant

所有 continuation 使用原始 PPO 训练逻辑。

# 2. 起点

所有 continuation 必须从同一个：

`Original PPO seed1 @75K checkpoint`

恢复：
- policy/value weights
- optimizer state
- num_timesteps
- learning-rate schedule
- clip-range schedule
- 其他已可恢复 training metadata

禁止只加载 policy weights。

# 3. RNG 设计

018B 已经有一条 CONTROL continuation：

`continuation RNG = 1`

该结果直接纳入本轮，不重跑：
`RNG1 CONTROL 100K yield ≈ 8205.290 kg/ha`

新增 4 条 CONTROL continuation：
- RNG = 0
- RNG = 2
- RNG = 3
- RNG = 4

最终 5 条 CONTROL：
`RNG = 0,1,2,3,4`

其中 RNG1 复用 018B 结果。

# 4. 严格保持除 RNG 外全部一致

所有新增 continuation 必须与 018B CONTROL 保持一致：

- same 75K checkpoint
- same optimizer state
- same num_timesteps
- same learning rate schedule
- same clip schedule
- same PPO hyperparameters
- same training years
- same IC
- same cultivar
- same action mask
- same irrigation/fertilizer constraints
- same reward
- same observation
- same action space
- same network
- same n_steps
- same batch size
- same n_epochs
- same gamma
- same GAE lambda
- same entropy coefficient

唯一允许变化：
`continuation RNG`

# 5. 训练长度

每条新增 CONTROL：
`75K -> 100K`

新增：
`25K env steps`

新增训练预算：
`4 × 25K = 100K env steps`

不要多跑。

# 6. Dense checkpoints

每条新增 continuation 保存：
- 80K
- 85K
- 90K
- 95K
- 100K

75K 起点作为 reference。

# 7. 训练日志

每条 continuation 至少记录：
- continuation_rng
- global_step
- approx_kl
- clip_fraction
- entropy_loss
- policy_gradient_loss
- value_loss
- explained_variance
- learning_rate
- clip_range

如果现有 logger 支持，也记录：
- rollout index
- optimizer epoch

输出：
- `results/yc_ppo_s1_control_rng0_training_metrics.csv`
- `results/yc_ppo_s1_control_rng2_training_metrics.csv`
- `results/yc_ppo_s1_control_rng3_training_metrics.csv`
- `results/yc_ppo_s1_control_rng4_training_metrics.csv`

RNG1 直接引用 018B：
`results/yc_ppo_s1_control_training_metrics.csv`

# 8. Validation

对每条 CONTROL 的：
`75K,80K,85K,90K,95K,100K`

在既有：
`2014–2023`

做 deterministic masked validation。

至少记录：
- continuation_rng
- checkpoint
- mean yield
- sd yield
- mean I
- mean N
- PFP_N
- WP_ET
- invalid
- fallback

输出：
- `results/yc_ppo_s1_control_rng0_checkpoint_validation.csv`
- `results/yc_ppo_s1_control_rng2_checkpoint_validation.csv`
- `results/yc_ppo_s1_control_rng3_checkpoint_validation.csv`
- `results/yc_ppo_s1_control_rng4_checkpoint_validation.csv`

RNG1 复用 018B 已有 validation。

# 9. Collapse 判据

对每条 continuation，若满足任一，则：
`COLLAPSE = True`

A. `100K mean yield < 6500 kg/ha`

或

B. `own-best checkpoint in {75K,80K,85K,90K,95K} minus 100K mean yield > 1500 kg/ha`

否则：
`COLLAPSE = False`

不得事后改阈值。

# 10. 每条轨迹汇总

生成：
`results/yc_ppo_s1_control_multirng_reproducibility.csv`

至少字段：
- continuation_rng
- yield_75K
- yield_80K
- yield_85K
- yield_90K
- yield_95K
- yield_100K
- best_pre100_checkpoint
- best_pre100_yield
- drop_best_to_100K
- collapse
- first_checkpoint_below_7000
- first_checkpoint_below_6500

未低于阈值则填 `NA`。

# 11. 复现率计算

计算：
- collapse_count / 5
- collapse_rate
- 100K yield mean
- 100K yield SD
- 100K yield min
- 100K yield max
- number of trajectories with >1000 kg/ha decline
- number of trajectories with >1500 kg/ha decline
- number ending <7000
- number ending <6500

# 12. Secondary diagnostic：只做最小必要比较

不要重新做 017 那种完整 fixed-state 分析。

只比较 collapsed vs non-collapsed trajectories 的：
- 85–90K approx_kl median
- 90–95K approx_kl median
- 95–100K approx_kl median
- 85–90K clip_fraction median
- 90–95K clip_fraction median
- 95–100K clip_fraction median

目的：
> collapse 是否再次和 late-window KL / clip displacement 同时出现。

不要升级成新的 causal claim。

输出：
`results/yc_ppo_s1_control_multirng_late_update_summary.csv`

# 13. Primary decision rule

## A. `COLLAPSE_REPRODUCIBLE`

若：
`collapse_count >= 2 out of 5`

则：
`COLLAPSE_REPRODUCIBLE`

含义：
collapse 在相同 75K 起点下具有足够的 stochastic reproducibility，下一步值得对同一组 continuation RNG 做 KL-GUARD paired test。

## B. `COLLAPSE_RARE_IN_5`

若：
`collapse_count = 0 out of 5`

则：
`COLLAPSE_RARE_IN_5`

含义：
从该 75K checkpoint 出发，collapse 在 5 条重新初始化轨迹中未复现；暂不值得继续用这个 setup 做 KL-guard efficacy test。

停止，不再补 RNG。

## C. `COLLAPSE_SPARSE_1_OF_5`

若：
`collapse_count = 1 out of 5`

则：
`COLLAPSE_SPARSE_1_OF_5`

含义：
collapse 有复现，但事件率太低，5 条样本不足。

下一步只允许：
`再补 5 条 CONTROL RNG`

本轮不要自动执行。

# 14. 注意事项

- RNG1 复用 018B，不允许重跑。
- 不得把 original formal 75K→100K collapse 算入这 5 条新 continuation 的 collapse rate。
- formal trajectory 只作为历史参考；它不是从“重新初始化 continuation RNG”的同一 protocol 得到的。
- 本轮目标是估计 reinitialized continuation protocol 下的 collapse reproducibility。
- 不得用 held-out validation 结果调整训练或 RNG 数量。
- 不得在中途看到 collapse 后提前终止其他 scheduled continuations。

# 15. 输出

至少：

- `docs/yc_ppo_original_seed1_multirng_control_reproducibility.md`
- `results/yc_ppo_s1_control_multirng_reproducibility.csv`
- `results/yc_ppo_s1_control_multirng_late_update_summary.csv`
- `results/yc_ppo_s1_control_rng0_training_metrics.csv`
- `results/yc_ppo_s1_control_rng2_training_metrics.csv`
- `results/yc_ppo_s1_control_rng3_training_metrics.csv`
- `results/yc_ppo_s1_control_rng4_training_metrics.csv`
- `results/yc_ppo_s1_control_rng0_checkpoint_validation.csv`
- `results/yc_ppo_s1_control_rng2_checkpoint_validation.csv`
- `results/yc_ppo_s1_control_rng3_checkpoint_validation.csv`
- `results/yc_ppo_s1_control_rng4_checkpoint_validation.csv`

并引用 RNG1 的既有 018B 文件。

# 16. 最终必须回答

1. 5 条 continuation 中有几条 collapse？
2. collapse rate 是多少？
3. 100K yield 分布是多少？
4. collapse 是否主要集中在 85–95K 后出现？
5. collapse trajectories 是否再次伴随更高的 late-window approx_kl / clip_fraction？
6. 最终决策只能是：

- `COLLAPSE_REPRODUCIBLE`
- `COLLAPSE_RARE_IN_5`
- `COLLAPSE_SPARSE_1_OF_5`

# 17. 停止规则

完成 5-RNG CONTROL screen 后立即停止。

禁止自动：
- 跑 KL-GUARD
- 补更多 RNG（除非未来新 prompt 明确要求）
- 调 KL threshold
- 改 PPO hyperparameters
- 扩 seed
- 扩 Augmented
- 扩 site

最终输出：

`YC_PPO_SEED1_MULTIRNG_CONTROL_SCREEN_COMPLETE`
