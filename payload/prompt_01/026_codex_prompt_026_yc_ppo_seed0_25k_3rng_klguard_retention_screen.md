# Codex 任务：026 — YC PPO Original seed0@25K multi-RNG paired retention screen
## 目的：检验固定 KL guard 能否在独立 training seed0 上，保住“已经学会的好策略”不被后续训练破坏

# 0. 科学问题

目前已有两组关键信号。

## A. Original seed1
从一个已经达到约 8200 kg/ha 的好策略 checkpoint 出发，
固定 KL guard（effective threshold = `1e-4`）在 5 条 continuation 中：

- CONTROL collapse = `1/5`
- KL-GUARD collapse = `0/5`
- 唯一 full-collapse 的 RNG2 被明显缓解
- 原本稳定的 RNG1/3/4/5 无 material harm

这提示：

> KL guard 可能擅长“保住已经学会的好策略”。

## B. Original seed0 full training
025 中从训练起点全程开启 fixed KL guard：

- CONTROL 25K = `8201.6 kg/ha`
- CONTROL 50K = `6825.95`
- CONTROL 75K = `6140.8`
- CONTROL 100K = `6072.49`
- KL-GUARD 25K = `6418.45`
- KL-GUARD 100K = `6608.11`

说明 full-training guard 从很早期就改变了 acquisition 过程，
它并没有先达到 CONTROL 25K 的 ~8200 高产策略。

因此本轮不再问“guard 能不能从零开始帮助学习”，而只问：

> **当 seed0 已经学到一个 ~8200 的好策略以后，固定 KL guard 能不能帮助它 retention，避免后续退化/坍缩？**

这是真正的 cross-training-seed retention test。

# 1. 共同起点：必须使用 025 CONTROL seed0@25K

起点固定为：

> `025` 新 CONTROL seed0 的 25K checkpoint

该 checkpoint 的 deterministic masked validation 结果：

- mean yield ≈ `8201.6 kg/ha`
- mean I ≈ `228 mm`
- mean N ≈ `240 kg/ha`

必须从 025 的 training manifest / checkpoint files 中定位真实 25K 模型文件。

要求：

1. 记录 checkpoint 的真实路径；
2. 记录 SHA256；
3. 确认 `num_timesteps ≈ 25000`；
4. 确认 deterministic masked validation 可复现约 `8201.6 kg/ha`；
5. 若找不到可恢复 optimizer state 的 25K checkpoint，不得自行伪造 continuation，先停止并报告。

不得使用历史旧 seed0 25K 代替 025 新 CONTROL 25K。

# 2. 实验结构：3 个 continuation RNG × paired CONTROL / KL-GUARD

从完全相同的 seed0@25K checkpoint 出发，使用 3 个新的 continuation RNG：

- CRNG1
- CRNG2
- CRNG3

注意：

> 这里的 CRNG1/2/3 是 **25K 之后的 continuation RNG**，
> 不是 PPO training seed1/2/3。
> Training seed 仍然是 Original seed0。

每个 continuation RNG 跑一对：

## CONTROL
- same seed0@25K checkpoint
- same continuation RNG
- `target_kl=None`

## KL-GUARD
- same seed0@25K checkpoint
- same continuation RNG
- fixed `target_kl=6.666666667e-05`
- effective threshold 必须验证为 `1.0e-4`

总计：

- 3 CONTROL continuations
- 3 KL-GUARD continuations

每条从 25K 继续到 100K：

`+75K env steps`

总新增训练预算：

`6 × 75K = 450K env steps`

# 3. Pairing 原则

每一对 CONTROL / KL-GUARD 必须：

- 恢复同一个 policy/value weights
- 恢复同一个 optimizer state
- 恢复同一个 num_timesteps
- 恢复同一个 learning-rate / clip-range schedule
- 使用相同 continuation RNG 初始化
- 使用相同训练年份、环境、DSSAT配置、IC、cultivar
- 使用相同 observation / reward / action / mask / management constraints

唯一科学差异：

`fixed KL-based update early stop`

说明：

> 这是 paired-by-starting-checkpoint + continuation-RNG 的设计。
> 一旦 KL guard 改变某次 update 的 epoch 数，后续随机流可能分叉，
> 因此不能声称 intervention 后仍共享逐步完全相同的随机序列。

# 4. KL guard 固定，不得调参

沿用已经冻结的设置：

- configured `target_kl = 6.666666667e-05`
- source semantics 若仍为 `approx_kl > 1.5 * target_kl`
- effective threshold = `1.0e-4`

必须再次做 logic check。

禁止：

- threshold sweep
- 根据 seed0 结果改 threshold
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
- irrigation/fertilizer constraints 修改
- training years 修改
- IC/cultivar 修改
- augmentation
- DQN
- 新 intervention

# 5. Checkpoints

所有 6 条 continuation 保存：

- 25K（共同起点，只引用，不重复训练）
- 35K
- 50K
- 75K
- 100K

增加 35K 是因为 seed0 的退化在 25K→50K 已明显发生，
用于观察 early-retention divergence。

不得看到结果后再临时增加 checkpoint 作为主分析点。

# 6. Validation

对每个 branch 的：

- 25K
- 35K
- 50K
- 75K
- 100K

使用既有 YC：

- deterministic masked validation
- years = 2014–2023
- 同一 validation code path

每个 checkpoint 至少输出：

- year
- yield
- irrigation
- nitrogen
- PFP_N
- WP_ET
- invalid
- fallback

聚合至少输出：

- mean_yield
- sd_yield
- min_yield
- max_yield
- mean_I
- mean_N

分别输出：

`results/yc_ppo_seed0_25k_crng1_control_validation.csv`
`results/yc_ppo_seed0_25k_crng1_klguard_validation.csv`

`results/yc_ppo_seed0_25k_crng2_control_validation.csv`
`results/yc_ppo_seed0_25k_crng2_klguard_validation.csv`

`results/yc_ppo_seed0_25k_crng3_control_validation.csv`
`results/yc_ppo_seed0_25k_crng3_klguard_validation.csv`

# 7. Training metrics

每条 continuation 输出 training metrics，至少记录：

- branch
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
- epochs_attempted
- epochs_completed
- optimizer_steps_completed
- kl_guard_triggered
- kl_at_trigger

KL-GUARD 每条汇总：

- trigger rate
- mean completed epochs
- mean optimizer steps
- optimizer-step fraction

用于确认不是靠冻结训练来 retention。

# 8. Retention / degradation 分类

本轮 primary endpoint 不再只看 full-collapse，
而是直接看“是否保住 25K 的好策略”。

共同参考起点：

`start_yield = seed0@25K mean yield ≈ 8201.6 kg/ha`

对每条 continuation 的 100K：

## A. `RETAINED`

必须同时满足：

1. `100K mean yield >= 7500 kg/ha`
2. `start_yield - 100K mean yield <= 700 kg/ha`

## B. `COLLAPSE`

若满足任一：

1. `100K mean yield < 6500 kg/ha`
2. `start_yield - 100K mean yield > 1500 kg/ha`

## C. `PARTIAL_DEGRADATION`

既不满足 RETAINED，也不满足 COLLAPSE。

优先顺序：

1. 先判 COLLAPSE
2. 再判 RETAINED
3. 其余为 PARTIAL_DEGRADATION

不得根据结果改阈值。

# 9. 中间退化轨迹

除了 100K 分类，还必须计算每条 branch：

- drop_25_to_35
- drop_25_to_50
- drop_25_to_75
- drop_25_to_100
- worst_checkpoint_yield
- checkpoint_of_worst_yield

目的：

> 区分“持续保住”“中间下滑后恢复”“持续退化”。

不新增新的 primary 分类，
只做轨迹描述。

# 10. Pairwise retention comparison

生成：

`results/yc_ppo_seed0_25k_3rng_control_vs_klguard_paired.csv`

每个 CRNG 至少包含：

- continuation_rng
- control_yield_35K
- guard_yield_35K
- control_yield_50K
- guard_yield_50K
- control_yield_75K
- guard_yield_75K
- control_yield_100K
- guard_yield_100K
- delta_yield_100K
- control_drop_25_to_100
- guard_drop_25_to_100
- control_retention_class
- guard_retention_class
- control_I_100K
- guard_I_100K
- control_N_100K
- guard_N_100K
- control_sd_yield_100K
- guard_sd_yield_100K

# 11. Early / late update windows

由于 seed0 的历史退化从 25K→50K 就开始，
窗口固定为：

- 25–35K
- 35–50K
- 50–75K
- 75–100K

对每个 CRNG 比较 CONTROL vs KL-GUARD：

- approx_kl mean / median
- clip_fraction mean / median
- entropy
- policy_gradient_loss
- value_loss
- explained_variance

KL-GUARD 额外报告：

- trigger rate
- completed epochs
- optimizer steps

输出：

`results/yc_ppo_seed0_25k_3rng_control_vs_klguard_update_windows.csv`

只做描述性机制支持，不声称 KL 是唯一因果根因。

# 12. Group summary

输出：

`results/yc_ppo_seed0_25k_3rng_retention_summary.csv`

分别汇总 CONTROL / KL-GUARD：

- RETAINED count / 3
- PARTIAL_DEGRADATION count / 3
- COLLAPSE count / 3
- 100K yield mean
- 100K yield SD
- mean drop 25K→100K
- median drop 25K→100K

Paired 汇总：

- mean paired Δyield at 100K
- median paired Δyield
- minimum paired Δyield
- number of pairs where guard retention class is better
- number of pairs where guard retention class is worse
- number of guard branches with material harm
- number of guard branches frozen

n=3，仅做 screen，不做显著性检验。

# 13. Material harm

对每个 pair：

`MATERIAL_HARM=True`

若满足任一：

1. CONTROL = RETAINED，但 KL-GUARD != RETAINED；
2. KL-GUARD 100K yield < CONTROL 100K yield 的 95%；
3. KL-GUARD retention class 比 CONTROL 差一个或以上等级；
4. KL-GUARD 冻结训练。

否则：

`MATERIAL_HARM=False`

# 14. Primary decision

最终只能输出以下四类之一。

## A. `SEED0_RETENTION_GUARD_PROMISING`

必须同时满足：

1. 至少 `2/3` CONTROL 为 PARTIAL_DEGRADATION 或 COLLAPSE；
2. KL-GUARD 的 RETAINED count > CONTROL 的 RETAINED count；
3. 至少 `2/3` KL-GUARD 为 RETAINED；
4. `MATERIAL_HARM count = 0`；
5. 所有 guard 分支均有真实 optimizer updates。

含义：

> fixed KL guard 在独立 training seed0 的好策略 checkpoint 上显示出跨-seed retention 潜力。

## B. `SEED0_RETENTION_GUARD_PARTIAL`

若：

- 至少 `2/3` CONTROL 出现 PARTIAL_DEGRADATION / COLLAPSE；
- guard 在至少 1 个 pair 改善 retention class 或 100K yield 提高 >= 1000 kg/ha；
- 但未满足 PROMISING；
- 且 material harm < 2 条。

## C. `SEED0_CONTROL_RETENTION_STABLE_INCONCLUSIVE`

若：

- 至少 `2/3` CONTROL 自身就是 RETAINED；
- 且 KL-GUARD 没有 material harm。

解释：

> 当前 continuation 没有足够自然退化机会，因此无法检验 rescue/retention efficacy；只能提供 safety evidence。

## D. `SEED0_RETENTION_GUARD_NOT_SUPPORTED`

若满足任一：

- CONTROL 明显退化，但 guard 没有改善 retention；
- guard 至少 2 条出现 material harm；
- guard 频繁冻结；
- guard 使整体 retention class 更差。

# 15. Historical full-training seed0 只做背景核对

025 的 full-training CONTROL：

- 25K ≈ 8201.6
- 50K ≈ 6825.95
- 75K ≈ 6140.8
- 100K ≈ 6072.49

只作为“seed0 存在 retention failure 表型”的背景。

本轮 primary evidence 必须来自：

> 同一个 025 seed0@25K checkpoint 的 3-RNG paired continuations。

不得把历史 full-training run 当成本轮 CONTROL 分母的一部分。

# 16. 输出报告

新建：

`docs/yc_ppo_original_seed0_25k_3rng_klguard_retention_screen.md`

至少生成：

- 6 个 continuation training metrics CSV
- 6 个 checkpoint validation CSV
- `results/yc_ppo_seed0_25k_3rng_control_vs_klguard_paired.csv`
- `results/yc_ppo_seed0_25k_3rng_control_vs_klguard_update_windows.csv`
- `results/yc_ppo_seed0_25k_3rng_retention_summary.csv`
- `results/yc_ppo_seed0_25k_3rng_retention_decision.csv`

# 17. 禁止自动继续

本轮结束后禁止自动：

- 扩到 5 continuation RNG
- 跑 seed2
- 跑 Augmented
- 扩其他 site
- 调 KL threshold
- 修改 PPO hyperparameters
- 开新 intervention
- 专门优化 seed0 某个 RNG

无论结果如何，先停止并报告。

# 18. 最终必须回答

1. 025 seed0@25K checkpoint 是否成功定位并验证？
2. 3 个 continuation RNG 的 CONTROL 是否全部完成到 100K？
3. 3 个 continuation RNG 的 KL-GUARD 是否全部完成到 100K？
4. CONTROL 的 RETAINED / PARTIAL / COLLAPSE 数分别是多少？
5. KL-GUARD 的 RETAINED / PARTIAL / COLLAPSE 数分别是多少？
6. 3 个 paired 100K yield 差值分别是多少？
7. guard 是否在任何 pair 造成 material harm？
8. guard 是否真实触发且未冻结？
9. 25–50K 与 50–100K 的 update magnitude 是否出现一致方向变化？
10. 是否支持“KL guard 主要作用于 post-acquisition retention”这个工作假设？
11. 最终只能输出：
   - `SEED0_RETENTION_GUARD_PROMISING`
   - `SEED0_RETENTION_GUARD_PARTIAL`
   - `SEED0_CONTROL_RETENTION_STABLE_INCONCLUSIVE`
   - `SEED0_RETENTION_GUARD_NOT_SUPPORTED`

最终状态：

`YC_PPO_SEED0_25K_3RNG_RETENTION_SCREEN_COMPLETE`
