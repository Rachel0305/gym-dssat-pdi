# 004_24A YC external weather augmentation fitting-only method freeze

## 任务定位

本任务是 YC 外部天气增强主线的 **fitting-only 方法设计与参数冻结阶段**。

前置状态：

- 004_23B 已验证 external measured-weather `.WTH` 注入链路可用。
- runtime 使用的 `.WTH` 与输入文件 byte-identical。
- `random_weather=False`
- FileX `WTHER=M`
- WGEN 已绕过。
- 已通过 marker 与邻近日验证：
  `source_date = runtime_YRDOY - 1 day`
- 当前 external weather injection 可视为 runtime verified。
- 但跨多次运行的重复性仍未专门验证，因此 004_24B 仍需对代表性候选做一次最小实际注入核验。

本任务 **只使用 2004–2013 fitting weather**。

本任务目标不是生成最终 synthetic weather，而是：

> 在完全不查看 2014–2023 observed weather 的前提下，基于 2004–2013 fitting weather 冻结外部天气增强方法、calendar/phase 对齐规则、block length、随机种子、candidate 数量和 weather-only QA 的 PASS/FAIL 门槛，为 004_24B 提供不可再反向调参的固定方案。

---

# 1. 严格数据边界

## 1.1 唯一允许用于方法设计的数据

使用：

`results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv`

或仓库中经核实与其等价的 canonical fitting-weather 文件。

数据范围应为：

- 2004–2013
- daily
- `DATE`
- `SRAD`
- `TMAX`
- `TMIN`
- `RAIN`

如实际路径或字段存在差异，先核实并在报告中记录。

---

## 1.2 本任务禁止读取的数据

**不得读取、载入、统计、绘图、搜索或利用 2014–2023 observed weather。**

包括但不限于：

- 2014–2023 daily weather
- observed seasonal summary
- observed extreme-event summary
- 004_19 / 004_20 中已经包含 observed comparison 数字的文件，如果这些数字会影响本任务参数选择
- 任何基于 2014–2023 计算出的 threshold / target / tuning rule

如果某个现有文件同时包含 fitting 与 observed 信息，而无法安全隔离：

> 不使用该文件，直接从 2004–2013 canonical fitting weather 重新计算所需统计。

本任务所有参数必须能够证明：

> 只由 2004–2013 fitting data 和预先定义的方法规则决定。

---

# 2. 严格执行边界

1. 不读取 2014–2023 observed weather。
2. 不运行 WGEN。
3. 不运行 DSSAT。
4. 不运行 Gym-DSSAT episode。
5. 不运行 PPO / MaskablePPO。
6. 不修改 reward。
7. 不修改 action mask。
8. 不修改 PPO 超参数。
9. 不修改 DSSAT / gym-dssat-pdi 安装环境。
10. 不生成 20 套正式 candidate `.WTH`。
11. 不启动 paired retraining。
12. seed5 继续冻结为 incumbent/reference，不重新评估。
13. 不自动 `git commit`。
14. 不自动 `git push`。

允许：

- Python / R 等离线统计分析；
- 2004–2013 fitting-only diagnostics；
- 为选择 block length 计算自相关、持续性、季节结构和联合结构；
- 如果确有必要，可进行不落盘或明确标记为 diagnostic-only 的小规模内部模拟，但不得把它们作为 004_24B 的正式候选天气。

---

# 3. 需要冻结的方法框架

首选方法：

## Multivariate moving-block bootstrap

每个 daily block 必须整体搬运：

`RAIN / SRAD / TMAX / TMIN`

禁止：

- 四个变量独立重采样；
- 对单个变量分别 perturb；
- 先独立抽样再人工拼接变量。

目的：

> 最大限度保留 block 内真实存在的跨变量联合结构、短期自相关、wet/dry persistence、热过程和低辐射连续事件。

本任务需要判断并冻结的不是“是否使用 multivariate block bootstrap”，而是它的具体实现规则。

---

# 4. Calendar / phase alignment gate

必须先判断 2004–2013 fitting weather 是否具备可安全证明的 crop-season / planting-date / DAP 对齐信息。

## 4.1 如果 DAP alignment 可被明确证明

只有在能够从真实 YC experiment / FileX / verified planting calendar 中为每个 fitting year 建立可信的：

`calendar date -> DAP`

映射时，才允许使用 DAP-based matching。

必须在报告中写明：

- planting date source
- year-specific or fixed planting date
- DAP definition
- leap-year handling
- season start/end
- 为什么该 DAP mapping 可以被视为 verified

---

## 4.2 如果 DAP alignment 无法证明

不得臆造。

改用 calendar-based phase matching。

优先考虑：

- month
- month + within-month position
- day-of-year window
- season-relative calendar window

需要选择一个最简单且可重复的规则。

原则：

> donor block 的 calendar phase 不应与 target phase 相差过大，避免把盛夏天气搬到初秋、把明显季节不一致的温度/辐射结构拼接在一起。

最终必须冻结一个明确规则，例如：

`donor block start must fall within ±N calendar days of target block start`

或其他 fitting-only 可支持的规则。

---

# 5. Fitting-only diagnostics

至少计算以下诊断，用于方法和 block length 冻结。

## 5.1 基础分布

对 2004–2013 fitting weather 计算：

- `RAIN`
- `SRAD`
- `TMAX`
- `TMIN`

至少包括：

- min
- P1
- P5
- P10
- median
- P90
- P95
- P99
- max
- mean
- SD

---

## 5.2 自相关

分别计算：

- `SRAD`
- `TMAX`
- `TMIN`
- `RAIN`
- wet/dry indicator

至少检查：

- lag 1
- lag 2
- lag 3
- lag 5
- lag 7
- lag 10
- lag 14

wet day 定义必须在本任务中冻结。

例如可以使用：

`RAIN >= 0.1 mm`

但必须说明理由并保持后续一致。

---

## 5.3 persistence / spell length

统计 fitting period 内：

- consecutive dry-day length
- consecutive wet-day length
- low-SRAD spell length
- hot spell length
- cool spell length

low-SRAD 与 hot/cool threshold 必须由 fitting-only 分布定义，例如：

- fitting P5 / P10
- fitting P90 / P95

不要引用 observed thresholds。

---

## 5.4 multivariate dependence

至少检查：

- `SRAD` vs `RAIN`
- `SRAD` vs `TMAX`
- `SRAD` vs `TMIN`
- `TMAX` vs `TMIN`
- `RAIN` vs temperature variables

可使用：

- Pearson
- Spearman
- wet vs dry conditional summary
- low-SRAD vs non-low-SRAD conditional summary

目的不是建立复杂气候模型，而是确认后续 QA 应保护哪些联合关系。

---

## 5.5 seasonal/calendar structure

按 calendar phase 检查至少：

- monthly distribution
- seasonal trend of SRAD
- seasonal trend of TMAX/TMIN
- rainfall occurrence / amount by phase

目的是决定 donor block 的 phase matching window，而不是拟合 2014–2023。

---

# 6. Block length selection

不要拍脑袋固定一个 block length。

先定义一个小的候选集合，例如：

`[3, 5, 7, 10, 14] days`

如果根据 fitting-only diagnostics 有充分理由调整候选集合，可以调整，但必须在报告中说明。

比较候选 block length 时，只能使用 fitting-only criteria。

至少考虑：

1. 是否能保留主要 lag autocorrelation；
2. 是否能保留典型 dry/wet spell；
3. 是否能保留 low-SRAD 连续事件；
4. 是否能保留热过程；
5. block 太长是否导致 donor diversity 过低；
6. block 太短是否破坏 persistence 和联合结构；
7. calendar phase matching 后是否仍有足够 donor block 可抽。

最终冻结：

`block_length_days = N`

并解释：

> 为什么这个 N 在“保持连续结构”和“提供足够重组自由度”之间最合适。

如果无法得到唯一明显最优值，允许使用透明的预先规则选择，例如：

> 选能覆盖关键 persistence 特征、同时不明显降低 donor diversity 的最短 block。

不得留到 004_24B 看 observed 结果后再选。

---

# 7. Block resampling algorithm freeze

必须把算法写成可实现的固定步骤。

至少明确：

1. synthetic season 的开始与结束日期如何确定；
2. target date / target phase 如何定义；
3. donor block 如何筛选；
4. donor year 是否允许等于前一个 block 的 donor year；
5. 是否允许同一个 donor block 在一个 season 中重复出现；
6. 是否允许跨 calendar year block；
7. leap year 如何处理；
8. season 尾部不足一个完整 block 时如何处理；
9. random seed 如何控制；
10. block provenance 如何记录。

推荐 provenance 至少记录：

- candidate id
- synthetic date
- source year
- source date
- block id
- block start
- block end
- random seed

---

# 8. Seam policy freeze

block bootstrap 最大风险之一是拼接处。

本任务必须提前冻结 seam policy。

优先原则：

> 不做会改变原始 donor block 内 daily values 的 smoothing。

因为 smoothing 可能：

- 人工改变 SRAD low tail；
- 改变 rainfall amount；
- 破坏真实的变量联合关系；
- 形成“看起来平滑但气象上人为”的数据。

因此优先考虑：

### raw concatenation + seam QA

即：

- donor block 原值不修改；
- 拼接处允许自然跳变；
- 但必须通过预定义 seam diagnostics；
- 若 seam 太异常，则候选 weather 判 FAIL，而不是事后修平。

需要冻结 seam diagnostics。

至少包括相邻日变化：

- `abs(delta SRAD)`
- `abs(delta TMAX)`
- `abs(delta TMIN)`
- `RAIN transition`

seam threshold 应由 2004–2013 fitting weather 的真实相邻日差分分布定义。

例如：

- P99
- 或 max
- 或 robust upper threshold

具体采用哪个，需要在 004_24A 冻结。

---

# 9. Random seed freeze

004_24B 将生成 20 套 candidate weather。

004_24A 必须提前冻结：

- master random seed
- candidate-specific seed derivation rule
- candidate IDs
- candidate count = 20

例如：

`master_seed = ...`

`candidate_001 -> seed = ...`

...

`candidate_020 -> seed = ...`

不要等 004_24B 看到生成结果后重抽“更好看的”候选。

如果 candidate weather 因预先定义的 QA FAIL：

- 必须保留失败记录；
- 不允许偷偷换 seed 重抽直到通过；
- 如果方法整体失败，需要在 004_24B 如实报告。

---

# 10. 004_24B 内部 weather-only QA 门槛冻结

004_24A 必须提前定义 004_24B 的 PASS/FAIL 规则。

不能只写“看起来合理”。

至少包括以下类别。

## 10.1 structural validity

每套 candidate 必须：

- date continuous
- correct season length
- leap-year rule valid
- no missing date
- no duplicate date
- no NaN
- no sentinel
- valid units

---

## 10.2 physical validity

必须满足：

- `RAIN >= 0`
- `SRAD >= 0`
- `TMAX >= TMIN`

如需要额外 physical bounds，只能根据 fitting-only 数据或明确的 DSSAT physical parsing constraints 定义。

---

## 10.3 fitting-support preservation

因为本方法是 block resampling：

> candidate daily value 本身应来自 fitting donor rows。

因此原则上不应产生 donor support 之外的新单日值。

需要检查：

- candidate `RAIN/SRAD/TMAX/TMIN` 是否可追溯至 fitting donor row；
- provenance 是否完整。

---

## 10.4 low-SRAD preservation

这是旧 WGEN 已知缺陷对应的关键 internal QA。

但本任务不得参考 2014–2023 observed。

因此 004_24A 应基于 fitting distribution 冻结至少这些指标：

- fraction below fitting P5
- fraction below fitting P10
- seasonal minimum distribution
- low-SRAD spell frequency
- low-SRAD spell duration

目标是：

> candidate pool 不应像旧 WGEN 那样系统性丢失 fitting data 中真实存在的 low-SRAD tail。

---

## 10.5 rainfall structure

至少检查：

- total seasonal rainfall
- wet-day frequency
- dry-day frequency
- dry-spell length
- wet-spell length
- rainfall upper tail

阈值/acceptable range 必须在 004_24A 用 fitting-only 方式定义。

---

## 10.6 temperature structure

至少检查：

- mean TMAX/TMIN
- seasonal range
- P5/P95
- hot-spell duration
- cool-spell duration
- diurnal temperature range

---

## 10.7 multivariate dependence

candidate pool 应尽量保留 fitting 中主要联合关系。

至少检查：

- wet vs dry conditional SRAD
- wet vs dry conditional temperature
- SRAD–TMAX dependence
- TMAX–TMIN dependence

需要冻结用于判定严重失真的 tolerance。

---

## 10.8 autocorrelation / persistence

至少对：

- SRAD
- TMAX
- TMIN
- wet/dry indicator

比较 fitting 与 candidate 的关键 lag autocorrelation。

同时比较：

- dry-spell distribution
- wet-spell distribution
- low-SRAD spell distribution

---

## 10.9 seam QA

所有 block boundary 必须单独检查。

至少输出：

- seam count
- seam delta by variable
- number exceeding fitting-based threshold
- worst seam

必须提前冻结：

> 单套 candidate 允许多少个 seam violation；
> 整个 20 套 pool 允许多少比例 violation。

---

# 11. Pool-level 与 candidate-level gate

请明确区分：

## candidate-level FAIL

某一套天气自身是否无效。

## pool-level FAIL

即使每一套都物理合法，但整个 20 套 pool 是否存在系统性问题，例如：

- donor diversity 极低；
- 大量重复 season；
- low-SRAD tail 再次系统丢失；
- dependence 明显退化；
- 某些 donor year 被异常过度使用。

必须在 004_24A 冻结 candidate-level 和 pool-level 的 PASS/FAIL 判定逻辑。

---

# 12. Duplicate / diversity policy freeze

必须提前定义：

- exact duplicate candidate 是否允许；
- near-duplicate 如何衡量；
- donor-year usage balance 是否需要约束；
- 单个 source year 最大贡献比例是否限制；
- 单个 source block 最大重复次数是否限制。

原则：

> 不要为了追求“多样性”而人为创造 fitting support 之外的新天气；
> 但也不能让 20 套 candidate 只是少数历史年份的机械复制。

---

# 13. 004_24B 的 observed external QA 必须提前锁定

虽然本任务禁止读取 2014–2023，但必须现在就写清楚：

004_24B 在方法和 20 套候选全部冻结后，才允许读取 2014–2023。

observed external QA 只能是：

`descriptive external validation`

不能用于：

- 改 block length
- 改 calendar matching
- 改 seed
- 重抽 candidate
- 改 seam threshold
- 改 QA threshold
- 挑“更像 observed”的 subset

004_24B 可以描述：

- candidate 是否比旧 WGEN 更接近 observed support
- SRAD low tail 是否得到改善
- rainfall / temperature / persistence 是否覆盖更合理
- 哪些 observed extreme 仍然超出 fitting-support-based bootstrap 的能力

但不能因此回调 004_24A 参数。

如果 external QA 不理想：

> 记录为方法限制或进入新的、独立编号的方法修订实验。

不得静默修改本轮参数。

---

# 14. 结论边界

004_24A 必须明确写入报告：

> Multivariate moving-block bootstrap 可以保留并重组 2004–2013 fitting period 中已经真实出现的 daily weather values、短期连续结构和变量联合关系，但它本身不会创造超出 fitting sample support 的新 daily extremes。

因此：

004_24A/004_24B pilot 检验的是：

> 该外部天气增强机制是否可信、可追溯、结构合理，并能避免旧 WGEN 已发现的系统性信息损失。

不是检验：

- 是否覆盖 2014–2023 每一个极端；
- 是否已经是最终天气生成器；
- 20 套是否足够 PPO；
- PPO 是否会改善；
- seed5 是否会被击败。

---

# 15. 需要冻结并写入 machine-readable config 的字段

至少输出：

```yaml
method:
  name:
  variables:
  block_length_days:
  phase_alignment_rule:
  leap_year_rule:
  season_start_rule:
  season_end_rule:
  tail_block_rule:
  seam_policy:

randomization:
  master_seed:
  candidate_count: 20
  candidate_seed_rule:

wet_day_definition:
low_srad_definition:
hot_day_definition:
cool_day_definition:

qa:
  structural:
  physical:
  low_srad:
  rainfall:
  temperature:
  dependence:
  autocorrelation:
  persistence:
  seam:
  diversity:

external_validation:
  observed_period: "2014-2023"
  mode: "descriptive_only"
  parameter_retuning_allowed: false
```

字段可以扩展，但这些核心信息必须存在。

---

# 16. 输出文件

## 16.1 方法与冻结报告

生成：

`docs/yc_random_weather_004_24A_fitting_only_method_freeze.md`

报告使用中文。

文件名、路径、变量名、代码块、字段名保持英文原样。

---

## 16.2 frozen config

生成 machine-readable frozen config，例如：

`results/yc_external_weather_augmentation_004_24A/method_freeze.yaml`

---

## 16.3 fitting-only diagnostics

至少保存：

- fitting summary CSV
- autocorrelation CSV
- spell statistics CSV
- dependence summary CSV
- seasonal/calendar diagnostics CSV
- adjacent-day delta / seam-reference statistics CSV
- block-length comparison table CSV
- donor-availability diagnostics CSV

可生成必要图表，但不是必须。

---

# 17. Gate / status summary

任务结束必须给出明确状态。

如果成功冻结方案：

`fitting_only_data_gate = PASS`

`dap_alignment_status = VERIFIED` 或 `NOT_VERIFIED_USE_CALENDAR_ALIGNMENT`

`augmentation_method = MULTIVARIATE_MOVING_BLOCK_BOOTSTRAP`

`method_freeze_status = FROZEN`

`observed_data_used_for_tuning = NO`

`candidate_count_frozen = 20`

`ppo_training_status = NOT_STARTED`

`next_step = 004_24B_GENERATE_AND_VALIDATE_20_CANDIDATES`

如果任何核心规则仍未冻结：

`method_freeze_status = INCOMPLETE`

`next_step = STOP_INSUFFICIENT`

不得直接进入 004_24B。

---

# 18. 最终终端摘要

最终打印至少：

- fitting weather source
- fitting years
- observed 2014–2023 accessed: YES/NO
- DAP alignment status
- final phase alignment rule
- candidate block lengths evaluated
- frozen block length
- seam policy
- wet-day definition
- low-SRAD definition
- master seed
- candidate count
- candidate seed rule
- candidate-level QA gates frozen: YES/NO
- pool-level QA gates frozen: YES/NO
- observed external QA rule frozen: YES/NO
- `method_freeze_status`
- `next_step`

完成后停止。

不要生成正式 20 套 candidate weather。
不要运行 DSSAT。
不要运行 PPO。
不要 commit。
不要 push。
