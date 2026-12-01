# Codex 任务：024 — YC PPO Original Seed1 5-RNG KL-GUARD paired validation
## 目的：验证固定 KL guard 是否“能救坏轨迹，同时不伤好轨迹”

# 0. 已知结果与本轮问题

现有完整 CONTROL continuation（均从同一个 Original PPO seed1 @75K checkpoint 出发）：

- RNG1：non-collapse，100K yield ≈ 8205.290 kg/ha
- RNG2：collapse，100K yield ≈ 5348.288 kg/ha
- RNG3：non-collapse，100K yield ≈ 8201.701 kg/ha
- RNG4：non-collapse，100K yield ≈ 8202.820 kg/ha
- RNG5：non-collapse，100K yield ≈ 8204.600 kg/ha

RNG0 为 DSSAT infrastructure-censored，不纳入科学分母。

023 已完成 RNG2 targeted KL-GUARD rescue：

- 同一个 75K 起点
- 同一个 continuation RNG=2
- 唯一科学差异：固定 KL guard
- effective KL threshold = `1.0e-4`
- CONTROL 100K yield = `5348.288`
- KL-GUARD 100K yield = `7472.490`
- improvement = `+2124.202 kg/ha`
- decision = `RNG2_KL_GUARD_PARTIAL_RESCUE`

KL guard 明显降低了 RNG2 的 95–100K update instability，但尚未证明它对其他 RNG 普遍有益，也尚未证明它不会伤害原本稳定的轨迹。

本轮核心问题：

> **保持同一个固定 KL threshold，不做任何调参，把 KL-GUARD 扩到 RNG1/3/4/5，形成 5 组 paired CONTROL vs KL-GUARD。**
>
> 目标不是继续优化 RNG2，而是验证：
> 1. guard 是否能降低 collapse 风险；
> 2. guard 是否会伤害本来稳定的高产轨迹。

---

# 1. 实验设计

已有：
- CONTROL：RNG1/2/3/4/5，全部完整
- KL-GUARD：RNG2，已完整

本轮新增 KL-GUARD：

- RNG1
- RNG3
- RNG4
- RNG5

每条都必须：

- 从同一个 Original PPO seed1 @75K checkpoint 出发
- 恢复同一 policy/value weights
- 恢复同一 optimizer state
- 恢复同一 num_timesteps
- 恢复同一 learning-rate / clip-range schedule
- 使用对应 continuation RNG
- 训练 75K -> 100K
- 新增 25K env steps

新增预算：

`4 × 25K = 100K env steps`

RNG2 KL-GUARD 直接复用 023，不重跑。

---

# 2. 唯一科学差异：固定 KL guard

对所有 KL-GUARD 分支固定：

- effective KL threshold = `1.0e-4`
- configured `target_kl = 6.6666667e-05`

若当前 MaskablePPO 源码语义仍为：

`approx_kl > 1.5 * target_kl`

则确认实际 early-stop threshold = `1.0e-4`。

不得重新调 threshold。

禁止：
- threshold sweep
- entropy 修改
- clip 修改
- learning-rate 修改
- n_steps 修改
- batch-size 修改
- n_epochs 上限修改
- gamma / GAE 修改
- network 修改
- reward/state/action/mask 修改
- management constraints 修改
- training-year 修改
- IC/cultivar 修改
- augmentation

---

# 3. Checkpoints

每条新增 KL-GUARD continuation 保存：

- 80K
- 85K
- 90K
- 95K
- 100K

75K 为共同起点。

---

# 4. Training logging

分别输出：

- `results/yc_ppo_s1_rng1_klguard_training_metrics.csv`
- `results/yc_ppo_s1_rng3_klguard_training_metrics.csv`
- `results/yc_ppo_s1_rng4_klguard_training_metrics.csv`
- `results/yc_ppo_s1_rng5_klguard_training_metrics.csv`

至少记录：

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
- kl_guard_triggered
- kl_at_trigger

每条汇总：
- trigger rate
- mean completed epochs
- mean optimizer steps completed
- optimizer-step fraction

用于确认 guard 没有通过“几乎不学习”维持性能。

---

# 5. Validation

对每条 KL-GUARD：

- 75K
- 80K
- 85K
- 90K
- 95K
- 100K

使用原 2014–2023 deterministic masked validation。

分别输出：

- `results/yc_ppo_s1_rng1_klguard_checkpoint_validation.csv`
- `results/yc_ppo_s1_rng3_klguard_checkpoint_validation.csv`
- `results/yc_ppo_s1_rng4_klguard_checkpoint_validation.csv`
- `results/yc_ppo_s1_rng5_klguard_checkpoint_validation.csv`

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

RNG2 使用 023 已有 validation。

---

# 6. Pairwise comparison

建立 5 组：

- RNG1 CONTROL vs KL-GUARD
- RNG2 CONTROL vs KL-GUARD
- RNG3 CONTROL vs KL-GUARD
- RNG4 CONTROL vs KL-GUARD
- RNG5 CONTROL vs KL-GUARD

输出：

`results/yc_ppo_s1_5rng_control_vs_klguard_paired.csv`

至少记录：

- rng
- control_yield_100K
- guard_yield_100K
- delta_yield
- control_best_pre100
- guard_best_pre100
- control_drop_to_100K
- guard_drop_to_100K
- control_I_100K
- guard_I_100K
- control_N_100K
- guard_N_100K
- control_collapse
- guard_collapse

---

# 7. Collapse 判据

CONTROL 和 KL-GUARD 两边都用完全相同的预注册规则：

若满足任一：

A. `100K mean yield < 6500 kg/ha`

或

B. `own-best checkpoint in {75K,80K,85K,90K,95K} - 100K mean yield > 1500 kg/ha`

则：

`collapse=True`

否则：

`collapse=False`

不得为 KL-GUARD 另设宽松标准。

---

# 8. “不伤好轨迹”判据

对 CONTROL 原本 non-collapse 的 RNG1/3/4/5，检查 KL-GUARD 是否造成 material harm。

定义：

`MATERIAL_HARM=True`

若任一：

1. KL-GUARD 新出现 collapse；
2. KL-GUARD 100K yield < 对应 CONTROL 100K yield 的 95%；
3. KL-GUARD own-best→100K drop > 700 kg/ha。

否则：

`MATERIAL_HARM=False`

这是固定安全性判据，不得事后调整。

---

# 9. Late-update comparison

对每个 RNG，比较 CONTROL vs KL-GUARD 的：

- 85–90K approx_kl median / mean
- 90–95K approx_kl median / mean
- 95–100K approx_kl median / mean
- clip_fraction median
- entropy
- completed epochs
- trigger rate

输出：

`results/yc_ppo_s1_5rng_control_vs_klguard_late_update_summary.csv`

重点回答：

1. guard 是否系统性压低 late-window update magnitude？
2. RNG2 的 95–100K 高-KL 是否继续被明显压低？
3. RNG5 的 transient disturbance 是否被改变？

只做描述，不做“KL因果导致collapse”的强因果结论。

---

# 10. Group-level summary

生成：

`results/yc_ppo_s1_5rng_klguard_summary.csv`

至少报告：

### CONTROL
- collapse_count / 5
- collapse_rate
- 100K yield mean / SD / min / max

### KL-GUARD
- collapse_count / 5
- collapse_rate
- 100K yield mean / SD / min / max

### Paired
- mean paired Δyield
- median paired Δyield
- minimum paired Δyield
- number of RNG with positive Δyield
- number of RNG with material harm
- RNG2 rescue status

注意：
n=5 很小，不做显著性检验，不声称 population-level collapse rate 已被精确估计。

---

# 11. Primary decision

## A. `KL_GUARD_MULTIRNG_PROMISING`

必须同时满足：

1. KL-GUARD collapse_count < CONTROL collapse_count；
2. RNG2 不再满足 full-collapse 判据；
3. RNG1/3/4/5 中 `MATERIAL_HARM=True` 的数量 = 0；
4. 所有 KL-GUARD 分支都有真实 optimizer updates，非冻结。

满足则输出：

`KL_GUARD_MULTIRNG_PROMISING`

含义：

> 固定 KL guard 在这 5 条 continuation 中减少了 collapse，并未明显伤害原本稳定轨迹；值得扩展到更多 seed / variant 做正式验证。

---

## B. `KL_GUARD_HARMS_STABLE_TRAJECTORIES`

若：
- RNG1/3/4/5 中任意 >=2 条出现 MATERIAL_HARM

则：

`KL_GUARD_HARMS_STABLE_TRAJECTORIES`

---

## C. `KL_GUARD_MULTIRNG_INSUFFICIENT`

若：
- collapse_count 没有下降
或
- RNG2 仍 full-collapse
或
- 结果混合，无法满足 PROMISING，但又未达到明显 harm

则：

`KL_GUARD_MULTIRNG_INSUFFICIENT`

---

# 12. 解释边界

即使结果为 `KL_GUARD_MULTIRNG_PROMISING`，也只能说：

> Under this YC Original seed1 75K continuation set, the fixed KL guard reduced observed collapse without materially harming the four originally stable trajectories.

不能说：
- 已经普遍解决 PPO collapse
- collapse rate 精确从20%降到0
- KL 是唯一根因
- 已经跨 seed / site 验证

这些必须后续实验才能支持。

---

# 13. RNG0 处理

RNG0 保持：

`INFRASTRUCTURE_CENSORED`

不：
- 纳入分母
- 重跑
- 修补
- 替换 scientific input

---

# 14. 输出报告

新建：

`docs/yc_ppo_original_seed1_5rng_klguard_paired_validation.md`

至少输出：

- 4 个新增 KL-GUARD training metrics CSV
- 4 个新增 KL-GUARD checkpoint validation CSV
- `results/yc_ppo_s1_5rng_control_vs_klguard_paired.csv`
- `results/yc_ppo_s1_5rng_control_vs_klguard_late_update_summary.csv`
- `results/yc_ppo_s1_5rng_klguard_summary.csv`
- `results/yc_ppo_s1_5rng_klguard_decision.csv`

并复用 023 的 RNG2 KL-GUARD 结果，不重跑。

---

# 15. 禁止自动继续

本轮结束后禁止自动：

- 新增 RNG6+
- 调 KL threshold
- 改 PPO hyperparameters
- 扩 Original seed0/2
- 扩 Augmented
- 扩 site
- 开新 intervention

无论结果如何，先停止并报告。

---

# 16. 最终必须回答

1. 5 条 KL-GUARD 是否全部完整到 100K？
2. CONTROL collapse_count / 5 是多少？
3. KL-GUARD collapse_count / 5 是多少？
4. RNG2 是否从 full collapse 变成 non-collapse / partial degradation？
5. RNG1/3/4/5 是否有任何 material harm？
6. guard 是否系统性降低 late-window approx_kl？
7. 5 条 paired 100K yield 差值是多少？
8. 最终只能输出：
   - `KL_GUARD_MULTIRNG_PROMISING`
   - `KL_GUARD_HARMS_STABLE_TRAJECTORIES`
   - `KL_GUARD_MULTIRNG_INSUFFICIENT`

最终状态：

`YC_PPO_SEED1_5RNG_KL_GUARD_VALIDATION_COMPLETE`
