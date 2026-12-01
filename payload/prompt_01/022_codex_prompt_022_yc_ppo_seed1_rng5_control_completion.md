# Codex 任务：022 — YC PPO Original Seed1 RNG5 CONTROL completion
## 目的：补足第 5 条完整 CONTROL continuation，完成 collapse reproducibility 基线

# 0. 当前状态

已有完整 CONTROL continuation：
- RNG1：non-collapse
- RNG2：collapse
- RNG3：non-collapse
- RNG4：non-collapse

RNG0：
- 两次完整 continuation 都在 YCA 2011 / DSSAT `dscsm048` 触发可复现 SIGFPE
- 只到 85K，未到 100K
- 现永久标记为 infrastructure-censored
- 不纳入 collapse 分母
- 不再重跑

因此当前科学上只有 4 条完整 CONTROL 轨迹。

本任务唯一目标：
> 新增一条 RNG5 CONTROL continuation，从同一个 75K 好模型出发，完整跑到 100K，补足第 5 条完整轨迹。

本轮不是 intervention，不跑 KL-GUARD，不调参。

# 1. 起点

起点必须是：
`Original PPO seed1 @ 75K checkpoint`

恢复：
- policy/value weights
- optimizer state
- num_timesteps
- learning-rate schedule
- clip-range schedule
- 其他可恢复 training metadata

重新初始化 continuation RNG：
`RNG = 5`

禁止：
- 从 80K/85K partial checkpoint 接着跑
- 使用 RNG0 partial checkpoint
- 修改起点模型
- 修改 optimizer state

# 2. CONTROL 合同

必须与 RNG1/2/3/4 的 CONTROL 完全一致：

- `target_kl=None`
- 无 KL guard
- 无 entropy 修改
- 无 clip 修改
- 无 learning-rate 修改
- 无 GAE/gamma 修改
- 无 network 修改
- 无 reward 修改
- 无 observation 修改
- 无 action-space 修改
- 无 mask 修改
- 无 irrigation/fertilizer constraint 修改
- 无 augmentation
- 无 training-year 删除或替换
- 无 IC/cultivar 修改

唯一允许变化：
`continuation RNG = 5`

# 3. 训练

从 75K 训练到 100K：
`+25K env steps`

保存 checkpoints：
- 80K
- 85K
- 90K
- 95K
- 100K

# 4. Training logging

输出：
`results/yc_ppo_s1_control_rng5_training_metrics.csv`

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

# 5. Validation

对：
- 75K
- 80K
- 85K
- 90K
- 95K
- 100K

做原 2014–2023 deterministic masked validation。

输出：
`results/yc_ppo_s1_control_rng5_checkpoint_validation.csv`

至少包含：
- checkpoint
- mean_yield
- sd_yield
- mean_I
- mean_N
- PFP_N
- WP_ET
- invalid
- fallback

# 6. RNG5 collapse 判定

沿用原预注册标准，不得修改。

若满足任一：

A. `100K mean yield < 6500 kg/ha`

或

B. `own-best checkpoint in {75K,80K,85K,90K,95K} - 100K mean yield > 1500 kg/ha`

则：
`RNG5_COLLAPSE=True`

否则：
`RNG5_COLLAPSE=False`

# 7. 更新完整 5-trajectory CONTROL 基线

科学分母固定为：
- RNG1
- RNG2
- RNG3
- RNG4
- RNG5

RNG0 不纳入分母，单独记录为：
`INFRASTRUCTURE_CENSORED`

生成/更新：
`results/yc_ppo_s1_control_5complete_reproducibility.csv`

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

并汇总：
- collapse_count / 5
- collapse_rate
- 100K yield mean
- 100K yield SD
- 100K yield min
- 100K yield max

# 8. Late-KL 最小比较

只做 collapsed vs non-collapsed 的描述性比较：

- 85–90K approx_kl median
- 90–95K approx_kl median
- 95–100K approx_kl median
- 对应 clip_fraction median

输出：
`results/yc_ppo_s1_control_5complete_late_update_summary.csv`

重点回答：
> 加入 RNG5 后，collapse 轨迹是否仍然伴随更高的 late-window approx_kl？

不要做因果结论。

# 9. Primary decision rule

## 情况 A：RNG5 collapse

则完整 5 条中：
`collapse_count = 2/5`

输出：
`COLLAPSE_REPRODUCIBLE`

含义：
> collapse 在相同 75K 起点、不同 continuation RNG 下具备足够复现性。
> 下一步可以进入 KL-GUARD paired test。

## 情况 B：RNG5 non-collapse

则完整 5 条中：
`collapse_count = 1/5`

输出：
`COLLAPSE_SPARSE_1_OF_5`

含义：
> collapse 可复现，但事件率偏低。
> 下一步应先扩 CONTROL 样本，再决定 KL-GUARD efficacy test。

# 10. RNG0 处理规则

报告中必须明确：
- RNG0 是 DSSAT native infrastructure failure
- 不属于 PPO collapse
- 不计入 5 条完整 CONTROL 分母
- 不替换、不修补、不重跑
- 保留失败证据

# 11. 输出报告

新建：
`docs/yc_ppo_original_seed1_rng5_control_completion.md`

必须明确：
- 本轮只新增 RNG5 CONTROL
- 无 intervention
- 无 KL guard
- 无 hyperparameter tuning
- RNG0 单独 censor

# 12. 禁止自动继续

本轮结束后禁止自动：
- 跑 KL-GUARD
- 新增 RNG6+
- 调 KL threshold
- 改 PPO hyperparameters
- 扩 seed
- 扩 Augmented
- 扩 site

# 13. 最终必须回答

1. RNG5 是否完整跑到 100K？
2. RNG5 是否 collapse？
3. 完整 5 条中 collapse_count 是多少？
4. collapse_rate 是多少？
5. 100K yield 分布是多少？
6. collapsed trajectories 是否仍伴随更高 late approx_kl？
7. 最终决策只能是：
   - `COLLAPSE_REPRODUCIBLE`
   - `COLLAPSE_SPARSE_1_OF_5`

# 14. 最终状态

`YC_PPO_SEED1_RNG5_CONTROL_COMPLETION_COMPLETE`
