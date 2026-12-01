# Codex 任务：020 — 补完 YC PPO Original Seed1 RNG0 CONTROL continuation

## 目标
只补齐 019 中缺失的第 5 条 CONTROL 轨迹 RNG0，不开启新科学实验。

## 当前状态
019 已得到：
- RNG1：non-collapse
- RNG2：collapse
- RNG3：non-collapse
- RNG4：non-collapse
- RNG0：85K 后在 YCA 2011 触发 DSSAT `Floating point exception`，90K/95K/100K 缺失

因此 5-RNG screen 尚未完成。

## 1. 先做最小 infrastructure recheck
针对上次失败点：
- YCA 2011
- DSSAT dscsm048
- Floating point exception

用与原 protocol 完全相同的 YCA 2011 输入，检查：
- environment reset
- DSSAT launch
- first-step serving

禁止：
- 修改 IC / cultivar / weather / management
- 修改 reward / action / mask
- 跳过 2011
- 替换 weather year

输出：
`results/yc_ppo_s1_rng0_dssat_2011_recheck.csv`

至少记录：
`stage,status,exit_code,floating_point_exception,notes`

若该基础 probe 再次稳定复现 `Floating point exception`：
输出 `RNG0_INFRA_FAILURE_REPRODUCIBLE` 并停止。

## 2. 如果 recheck 通过
必须从原始同一个 75K checkpoint 重新跑 RNG0，不能从 85K 接着跑。

原因：原 RNG state 未保存；从 85K 重新初始化会变成另一条随机轨迹。

起点：
`Original PPO seed1 @75K checkpoint`

恢复：
- policy/value weights
- optimizer state
- num_timesteps
- learning-rate schedule
- clip-range schedule
- 已可恢复 training metadata

重新初始化：
`continuation RNG = 0`

训练：
`75K -> 100K`，新增 25K env steps。

## 3. CONTROL 合同
除 RNG=0 外，必须与 019 其他 CONTROL 完全一致：

- `target_kl=None`
- 无 KL guard
- 无 entropy 修改
- 无 clip 修改
- 无 lr 修改
- 无 GAE/gamma 修改
- 无 network 修改
- 无 reward/state/action/mask 修改
- 无 augmentation
- 无 site/year 删除

## 4. 保存 checkpoints
保存：
`80K,85K,90K,95K,100K`

75K 为 reference。

## 5. 训练日志
输出：
`results/yc_ppo_s1_control_rng0_training_metrics_retry.csv`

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

## 6. Validation
对：
`75K,80K,85K,90K,95K,100K`

使用原 2014–2023 deterministic masked validation。

输出：
`results/yc_ppo_s1_control_rng0_checkpoint_validation_retry.csv`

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

## 7. RNG0 collapse 判定
沿用 019 预注册标准，不得修改。

若满足任一：
A. `100K mean yield < 6500 kg/ha`

或

B. `own-best checkpoint in {75K,80K,85K,90K,95K} - 100K mean yield > 1500 kg/ha`

则：
`RNG0_COLLAPSE=True`

否则：
`RNG0_COLLAPSE=False`

## 8. 若 RNG0 完整到 100K，更新 5-RNG 汇总
复用已有 RNG1/2/3/4，加上 RNG0，更新：

- `results/yc_ppo_s1_control_multirng_reproducibility.csv`
- `results/yc_ppo_s1_control_multirng_late_update_summary.csv`

重新计算：
- collapse_count / 5
- collapse_rate
- 100K yield mean
- 100K yield SD
- 100K yield min
- 100K yield max

## 9. 最终决策
严格沿用 019：

若 `collapse_count >= 2/5`：
`COLLAPSE_REPRODUCIBLE`

若 `collapse_count = 1/5`：
`COLLAPSE_SPARSE_1_OF_5`

若 `collapse_count = 0/5`：
`COLLAPSE_RARE_IN_5`

若 RNG0 因相同 infrastructure failure 仍无法到 100K：
`RNG0_INFRA_FAILURE_REPRODUCIBLE`

不得新增其他科学分类。

## 10. Late-KL 最小检查
若 RNG0 成功完成，只做原 019 的 secondary diagnostic：

比较 collapsed vs non-collapsed 的：
- 85–90K approx_kl median
- 90–95K approx_kl median
- 95–100K approx_kl median
- 对应 clip_fraction median

只做描述，不做因果结论。

重点回答：
> 新补齐 RNG0 后，“collapse 轨迹 late-window approx_kl 更高”的模式是否仍存在？

## 11. 输出报告
新建：
`docs/yc_ppo_original_seed1_rng0_completion.md`

必须明确：
- 这是补完 019 的 RNG0
- 不是 KL-GUARD 实验
- 不是新 intervention
- 不是 hyperparameter test

## 12. 禁止自动继续
禁止：
- 跑 KL-GUARD
- 新增 RNG5+
- 修改 KL threshold
- 改 PPO hyperparameters
- 跳过 YCA 2011
- 修改 DSSAT scientific inputs
- 扩 seed
- 扩 Augmented
- 扩 site

## 13. 最终必须回答
1. YCA 2011 infrastructure failure 是否可复现？
2. RNG0 是否从 75K 完整跑到 100K？
3. RNG0 是否 collapse？
4. 完整 5 条中 collapse_count 是多少？
5. collapse_rate 是多少？
6. late approx_kl 模式是否仍与 collapse 同向？
7. 最终输出以下之一：
   - `COLLAPSE_REPRODUCIBLE`
   - `COLLAPSE_SPARSE_1_OF_5`
   - `COLLAPSE_RARE_IN_5`
   - `RNG0_INFRA_FAILURE_REPRODUCIBLE`

## 14. 停止规则
完成 RNG0 补齐与 5-RNG 汇总后立即停止。

最终状态：
`YC_PPO_SEED1_RNG0_COMPLETION_COMPLETE`
