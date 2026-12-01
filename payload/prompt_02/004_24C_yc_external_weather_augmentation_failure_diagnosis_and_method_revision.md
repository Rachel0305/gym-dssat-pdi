# 004_24C YC external weather augmentation failure diagnosis and fitting-only method revision

## 任务定位

004_24B 已完成，并得到明确结论：

- 20/20 candidate 按冻结 seed 生成并完整保留；
- external measured-weather runtime I/O 已通过；
- WGEN bypass 已通过；
- low-SRAD tail 已重新出现在新 candidate pool；
- internal weather-only QA：
  - candidate PASS/FAIL = `6/14`
  - metric-fence fail = `8/20`
  - seam fail = `12/20`
  - pool gate = `FAIL`
- 因此：
  - `augmentation_pilot_status = FAIL`
  - `weather_generation_method_status = NOT_VALIDATED`
  - PPO training 未启动。

本任务不是直接生成第二批正式 candidate，也不是直接把 28 天改成另一个数。

本任务目标是：

> 只使用 2004–2013 fitting weather、004_24A frozen diagnostics/config，以及 004_24B 已固定的 20 套 candidate 与内部 QA 结果，系统诊断 004_24B 为什么失败，并设计、比较、冻结一个新的 fitting-only weather generation method，为下一次独立 validation task 提供新方案。

---

# 1. 严格数据边界

本任务允许读取：

1. 2004–2013 fitting weather；
2. 004_24A 的：
   - `method_freeze.yaml`
   - fitting-only diagnostics
   - decision
3. 004_24B 的：
   - 20 套 frozen candidate
   - provenance
   - internal QA
   - candidate hashes
   - runtime I/O 结果

本任务禁止使用：

- 2014–2023 observed weather values；
- 004_24B 中任何 observed-derived 数值来选择方法、参数或阈值；
- observed external comparison 来决定 block length、transition rule、phase window、seed 或 QA 门槛。

如果 004_24B 报告中混合展示 fitting/candidate/observed 数值：

> 只允许读取 fitting 和 candidate 部分；observed 部分不得进入方法选择逻辑。

最终必须证明：

`observed_data_used_for_method_revision = NO`

---

# 2. 严格执行边界

1. 不运行 WGEN。
2. 不运行 DSSAT。
3. 不运行 Gym-DSSAT。
4. 不运行 PPO / MaskablePPO。
5. 不修改 reward。
6. 不修改 action mask。
7. 不修改 DSSAT / PDI。
8. 不使用 2014–2023 调参。
9. 不生成下一轮正式 validation 20 套 candidate。
10. 不自动 `git commit`。
11. 不自动 `git push`。

允许：

- fitting-only statistical diagnostics；
- 对 004_24B 已存在 20 套 candidate 做 failure decomposition；
- fitting-only development simulation；
- leave-one-year-out / pseudo-validation；
- 生成明确标记为 `DEVELOPMENT_ONLY_NOT_FOR_PPO` 的临时 synthetic weather，用于方法比较。

---

# 3. 第一阶段：对 004_24B failure 做 decomposition

不要一上来修改方法。

先回答：

> 004_24B 的 14/20 failure 主要来自哪里？

至少拆成以下几类。

## 3.1 Seam failure attribution

对每个变量：

- `RAIN`
- `SRAD`
- `TMAX`
- `TMIN`

分别统计：

1. fitting weather 中所有真实相邻日 delta 分布；
2. candidate 中 block 内部相邻日 delta 分布；
3. candidate 中 block seam 相邻日 delta 分布；
4. frozen P99 seam threshold；
5. violation count / rate。

必须回答：

> violation 是否明显集中在 seam，而不是 donor block 内部？

尤其针对 004_24B 已报告的：

- RAIN seam violation ≈ 1.54%
- SRAD ≈ 3.08%
- TMAX ≈ 11.54%
- TMIN ≈ 5.77%

需要判断：

- temperature seam 是否是主要失败源；
- SRAD seam 是否也是实质问题；
- rainfall seam 是否相对次要。

## 3.2 Metric-fence failure attribution

004_24B pool failure 至少涉及：

- `seasonal_rain_total`
- `rx5day`
- `srad_min`
- `srad_p10`
- `max_low_srad_spell_days`
- `tmax_mean`
- `tmin_min`
- `diurnal_range_mean`
- `srad_tmax_spearman`
- `acf_srad_lag7`
- `acf_tmin_lag3`

逐项判断其失败更可能来自：

A. seam discontinuity  
B. donor-year sampling imbalance  
C. block length  
D. calendar phase window  
E. finite 20-member Monte Carlo sampling variation  
F. frozen QA fence 过窄/定义问题  
G. 其他

注意：

> 不允许因为 QA 严格就直接放宽 threshold。

只有在 fitting-only evidence 证明 gate 本身定义不合理时，才允许在新方法中重新定义，并必须保留旧 gate 与新 gate 对照。

## 3.3 Rainfall total bias decomposition

004_24B candidate pool 出现年度降雨偏高现象。

请用 fitting-only candidate provenance 分解：

- candidate annual rain total
- wet-day frequency
- mean rain per wet day
- heavy-rain contribution
- donor-year contribution
- donor-block contribution
- source year usage share

判断偏高主要来自：

- wet days 过多；
- 单次降雨量偏大；
- 某些湿润 donor year / donor block 过度抽中；
- 少量 heavy-rain block 重复；
- 或纯 Monte Carlo 波动。

## 3.4 Low-SRAD success/failure decomposition

004_24B 已证明 low-SRAD tail 不再像旧 WGEN 那样消失。

本任务必须保留这一成功点。

分析：

- low-SRAD daily values 是否完整来源于 fitting donor；
- low-SRAD spell 是否因 block seam 被人工延长/截断；
- `srad_min`
- `srad_p10`
- `max_low_srad_spell_days`
- `acf_srad_lag7`

为什么仍有 gate failure。

目标是：

> 新方法不能为了修 seam，又把 low-SRAD tail 再次消掉。

---

# 4. 第二阶段：建立 fitting-only cross-validation

不要直接用全部 2004–2013 一边调方法一边评价。

优先建立：

## Leave-One-Year-Out (LOYO)

对每个 held-out year：

- donor years = 其余 9 年
- held-out year = 1 年
- held-out year 不允许参与 donor
- 用当前方法生成 synthetic realization
- 与 held-out fitting year 比较

重复 10 folds。

如果闰年/calendar 造成特殊情况，必须提前定义规则。

这样本任务可以在完全不使用 2014–2023 的情况下形成：

> 9-year donor -> 1-year pseudo-unseen validation

---

# 5. 必须保留的 baseline

## M0 — 004_24B 原方法

- multivariate block
- block length = 28 days
- calendar midpoint ±7 days
- uniform random donor selection
- raw concatenation
- no smoothing

M0 必须作为 baseline。

---

# 6. 首选修订方向：transition-aware multivariate block bootstrap

重点测试：

## M1 — Transition-aware block selection

保持：

- `[RAIN, SRAD, TMAX, TMIN]` 四变量整块搬运；
- donor daily values 不修改；
- no smoothing；
- no interpolation；
- no clipping；
- no independent-variable perturbation。

改变：

> 下一 donor block 不再从所有 phase-eligible blocks 中完全均匀随机，而是同时考虑 seam transition compatibility。

---

# 7. Transition compatibility score

必须只用 fitting weather 定义。

对前一个 synthetic block 最后一天：

`prev_last`

与候选 donor block 第一天：

`candidate_first`

计算至少：

- `delta SRAD`
- `delta TMAX`
- `delta TMIN`
- `RAIN/wet-dry transition`

连续变量 delta 需使用 fitting 中真实 adjacent-day delta scale 标准化，例如：

`abs(delta) / fitting_scale`

`fitting_scale` 可使用：

- IQR
- MAD
- P90 / P95 / P99 absolute adjacent-day delta

但必须只由 fitting data 决定。

RAIN 至少区分：

- dry -> dry
- dry -> wet
- wet -> dry
- wet -> wet

并可附加 amount difference。

最终形成明确可复现的：

`transition_score`

---

# 8. 不允许 deterministic nearest-neighbor

不要永远选择 `transition_score` 最小的 donor。

否则可能：

- diversity collapse；
- 某些 donor block 被反复使用；
- synthetic season 变成近确定性拼接。

至少测试一种 stochastic compatible selection，例如：

1. phase-eligible donor blocks；
2. 计算 transition_score；
3. 保留 top-K 或 top quantile；
4. 在 compatible subset 中随机抽样；

或：

`probability ∝ exp(-lambda * transition_score)`

具体方案和参数必须通过 fitting-only LOYO 冻结。

---

# 9. Block length 不得未经诊断直接修改

004_24A 的 28 天是 fitting-only 冻结结果，因此不能因为 004_24B FAIL 就直接换成 14 天。

先依据 failure decomposition 判断 block length 是否需要 reopen。

若需要比较，只允许一个小型预注册候选集合。

建议：

`[21, 28, 35]`

如果原 fitting persistence evidence 明确说明 21 天违反必要门槛，则使用：

`[28, 35, 42]`

必须记录为什么采用哪个集合。

禁止大范围 grid search。

---

# 10. Phase window 是否需要 reopen

当前：

`calendar midpoint ±7 days`

只有 failure decomposition 表明存在明显 seasonal mismatch 时，才允许测试小范围候选，例如：

- ±5
- ±7
- ±10

如果 phase mismatch 不是主要问题：

> 保持 ±7，不重新调。

---

# 11. Optional donor-balance correction

只有 rainfall / temperature bias decomposition 显示：

> uniform block sampling 导致某些 donor years / wet blocks 系统过度贡献

时，才允许测试 donor balancing。

可考虑：

- source-year usage cap
- inverse-frequency weighting
- stratified donor-year sampling

必须满足：

1. 不修改 donor daily values；
2. 不使用 observed；
3. 不强行把 synthetic annual mean 调成某个 observed target；
4. 不造成 donor diversity collapse。

没有证据时不要引入。

---

# 12. 禁止的方法修补

默认禁止：

- seam smoothing
- moving average
- interpolation
- artificial noise
- independent perturbation
- manual clipping
- post-hoc annual rainfall scaling
- post-hoc temperature shift
- observed-driven quantile mapping
- observed-driven bias correction

如果最终发现 block-resampling family 本身无法满足要求：

> 输出结论并另开新方法路线，不要在本任务中偷偷换模型。

---

# 13. Development-only simulation

对每个待比较方法：

- 使用固定 development seeds；
- 每个 LOYO fold 生成相同数量 realization；
- 方法之间 seed structure 可比；
- 保存 aggregate statistics；
- development candidates 标记：
  `DEVELOPMENT_ONLY_NOT_FOR_PPO`

无需生成正式 DSSAT `.WTH`。

---

# 14. 方法评价指标

至少覆盖 004_24B 已暴露的问题。

## Seam

- seam violation rate by variable
- worst seam delta
- seam vs within-block delta distribution

## Marginal / annual metrics

- annual rain total
- rx5day
- SRAD min/P10
- TMAX mean
- TMIN min
- DTR mean

## Persistence

- max dry spell
- max low-SRAD spell
- wet/dry persistence
- `acf_srad_lag7`
- `acf_tmin_lag3`
- 004_24A frozen key lags

## Dependence

- SRAD–TMAX Spearman
- TMAX–TMIN
- SRAD–RAIN
- frozen key dependence metrics

## Diversity

- donor-year usage
- donor-block reuse
- duplicate / near-duplicate
- effective donor diversity

---

# 15. 方法选择规则

不要构造任意综合分数。

按 gate 选择。

## Gate 1 — Structural validity

必须全部通过。

## Gate 2 — Seam

新方法必须明显降低主要 seam violation，尤其 TMAX/TMIN。

## Gate 3 — Persistence / dependence

不能为了 seam 好看而显著破坏：

- ACF
- spell
- multivariate dependence

## Gate 4 — Marginal/year metrics

LOYO held-out fitting years不能出现系统性偏移。

## Gate 5 — Diversity

不能发生 donor collapse。

只有全部 gate 满足，才可冻结新方法。

---

# 16. 优先比较顺序

按以下顺序执行，避免过度搜索：

1. `M0`: original uniform 28d ±7
2. `M1`: transition-aware 28d ±7
3. 仅当 M1 仍有明确 block-length-related failure：
   - 测试预注册相邻 block lengths
4. 仅当 decomposition 显示 donor imbalance：
   - 加 donor-balance variant
5. 仅当 seasonal mismatch 明确：
   - 测试小范围 phase-window variant

禁止同时全排列组合所有参数。

---

# 17. 新方法冻结

如果得到可靠改进方案，生成：

`results/yc_external_weather_augmentation_004_24C/method_revision_freeze.yaml`

至少记录：

```yaml
method:
  family:
  block_length_days:
  phase_alignment_rule:
  transition_aware:
  transition_score_definition:
  compatible_subset_rule:
  selection_probability_rule:
  donor_balance_rule:
  seam_policy:
  smoothing: false

development_validation:
  scheme: LOYO
  years: 2004-2013
  observed_2014_2023_used: false
  baseline_method:
  compared_methods:
  selection_rule:

qa:
  candidate_level:
  pool_level:
  seam:
  persistence:
  dependence:
  diversity:

next_validation:
  candidate_count:
  seed_schedule:
  observed_external_validation_mode: DESCRIPTIVE_ONLY
  parameter_retuning_allowed: false
```

---

# 18. 下一轮 validation seed

不要复用 004_24B 的 20 个 seed 作为正式下一轮 validation seed。

本任务提前冻结新的 validation seed schedule。

要求：

- 固定数量；
- 固定 seeds；
- 在看到下一轮结果前写入 config；
- 不因 FAIL 重抽。

候选数量默认继续 20，除非 fitting-only statistical reason 支持其他数量。

---

# 19. 004_24C 成功判据

如果：

- failure attribution 完成；
- observed 2014–2023 未用于方法修订；
- LOYO fitting-only comparison 完成；
- 新方法相较 M0 明显降低主要 seam failure；
- 同时未造成 persistence / dependence / diversity 明显退化；
- 所有关键方法参数和下一轮 validation seed 已冻结；

则：

`method_revision_status = FROZEN`

`observed_data_used_for_method_revision = NO`

`next_step = 004_24D_INDEPENDENT_VALIDATION_OF_REVISED_GENERATOR`

---

# 20. 失败判据

如果：

- 无法找到同时改善 seam 和保留统计结构的方法；
- transition-aware selection 导致 donor collapse；
- fitting-only LOYO 仍普遍失败；
- 必须依赖 smoothing / bias correction / observed tuning 才能过门；

则：

`method_revision_status = NOT_RESOLVED`

`next_step = STOP_AND_RECONSIDER_GENERATOR_FAMILY`

不要进入 PPO。

---

# 21. 输出文件

## 中文报告

`docs/yc_random_weather_004_24C_failure_diagnosis_and_method_revision.md`

至少包含：

1. 004_24B failure summary
2. seam attribution
3. metric-fence attribution
4. rainfall bias decomposition
5. low-SRAD preservation analysis
6. LOYO design
7. method variants
8. comparison results
9. selected method
10. frozen revision
11. limitations
12. next step

## results

`results/yc_external_weather_augmentation_004_24C/`

至少包含：

- failure attribution CSV/JSON
- seam decomposition
- donor usage diagnostics
- LOYO results
- method comparison table
- selected method evidence
- `method_revision_freeze.yaml`
- decision.json
- next validation seed schedule

---

# 22. 最终终端摘要

最终打印：

- observed 2014–2023 accessed for revision: YES/NO
- 004_24B dominant failure source
- seam violations concentrated at block boundaries: YES/NO
- rainfall bias dominant cause
- low-SRAD preservation retained: YES/NO
- baseline M0 result
- transition-aware M1 result
- block length reopened: YES/NO
- phase window reopened: YES/NO
- donor balancing added: YES/NO
- selected revised method
- frozen block length
- frozen phase window
- transition selection rule
- next validation candidate count
- next validation seed schedule
- `method_revision_status`
- `ppo_training_status = NOT_STARTED`
- `next_step`

完成后停止。

不要运行 2014–2023 external validation。
不要生成下一轮正式 candidate。
不要运行 DSSAT。
不要运行 PPO。
不要 commit。
不要 push。
