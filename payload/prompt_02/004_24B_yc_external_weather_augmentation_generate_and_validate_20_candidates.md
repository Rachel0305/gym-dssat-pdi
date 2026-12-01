# 004_24B YC external weather augmentation: generate and validate 20 frozen candidates

## 任务定位

004_24A 已完成 fitting-only 方法设计与参数冻结。

本任务必须**严格执行 004_24A 已冻结的配置**，生成 20 套 YC external weather augmentation candidate，并完成：

1. candidate generation；
2. provenance / serialization / unit verification；
3. candidate-level internal weather-only QA；
4. pool-level internal weather-only QA；
5. 一个预先固定代表候选的 measured-weather runtime I/O 核验；
6. 在上述步骤完成且方法保持冻结之后，才读取 2014–2023 observed weather 做一次 `descriptive_only` external QA。

本任务仍然：

- 不训练 PPO；
- 不修改 PPO；
- 不修改 reward；
- 不修改 action mask；
- 不修改 WGEN；
- 不修改 DSSAT / Gym-DSSAT 安装环境；
- 不允许根据 2014–2023 observed QA 回调生成器参数。

---

# 1. 必须首先读取并锁定 004_24A frozen config

优先读取：

`results/yc_external_weather_augmentation_004_24A/method_freeze.yaml`

同时核对：

`results/yc_external_weather_augmentation_004_24A/decision.json`

以及：

`results/yc_external_weather_augmentation_004_24A/candidate_seed_schedule.csv`

004_24A 已冻结的关键状态应包括：

- `augmentation_method = MULTIVARIATE_MOVING_BLOCK_BOOTSTRAP`
- `block_length_days = 28`
- DAP 未验证，使用 calendar alignment
- calendar phase midpoint matching window = ±7 days
- donor source block 连续且不能跨 source-year boundary
- `seam_policy = RAW_CONCATENATION_WITH_FITTING_P99_SEAM_QA_NO_SMOOTHING`
- `candidate_count = 20`
- candidate seeds = `240425–240444`
- 004_24A candidate-level QA gates 已冻结
- 004_24A pool-level QA gates 已冻结
- observed external QA = `descriptive_only`
- parameter retuning = forbidden

如果实际 `method_freeze.yaml` 与上面摘要存在差异：

> 以 frozen config 为唯一权威，不自行重新设计。

必须在正式生成前计算并记录 frozen config SHA256。

---

# 2. 不可修改原则

004_24B 不允许修改：

- `block_length_days`
- phase matching rule
- candidate count
- candidate seed
- wet-day definition
- low-SRAD definition
- hot/cool definitions
- seam threshold
- QA threshold
- donor diversity rule
- duplicate rule
- observed external QA rule
- leap-year rule
- tail-block rule
- season/year construction rule

如果 frozen config 存在缺失、歧义或无法执行的字段：

> 停止，并报告 `FROZEN_CONFIG_NOT_EXECUTABLE`。

不得在 004_24B 临时补一个“看起来合理”的参数继续运行。

---

# 3. fitting weather 输入

candidate generation 只能使用 2004–2013 fitting weather：

`results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv`

或 004_24A frozen config 指向的实际 canonical source。

生成前核验：

- 2004–2013
- 3653 continuous daily rows
- required variables:
  - `DATE`
  - `RAIN`
  - `SRAD`
  - `TMAX`
  - `TMIN`
- no duplicate dates
- no unexpected missing values
- fitting source SHA256 与 004_24A 记录一致

若 hash 或记录数不一致：

> 停止，不生成 candidate。

---

# 4. 单位与 DSSAT WTH serialization gate

004_24A 已指出 fitting CSV 没有显式单位字段，因此本任务必须在生成 candidate `.WTH` 前做一次单位核验。

需要确认 source WTH / DSSAT YC measured-weather convention：

- `SRAD`
- `TMAX`
- `TMIN`
- `RAIN`

分别采用什么单位。

单位判断必须基于：

1. 已验证的 YC source `.WTH` header / format；
2. 004_23B 已成功注入的 measured-weather 文件；
3. fitting CSV 的量级与既有 canonical conversion/provenance。

不得仅凭常识默认为某个单位。

输出：

`unit_verification.json`

至少包括：

- variable
- fitting CSV interpreted unit
- WTH serialized unit
- conversion applied: YES/NO
- evidence/source
- status

如果单位无法可靠闭合：

> `serialization_unit_gate = FAIL`
> 停止，不进入 candidate runtime injection。

---

# 5. 严格生成 20 套 frozen candidates

按 frozen seed schedule 一次性生成：

- `candidate_001`
- ...
- `candidate_020`

seed 必须严格对应 004_24A：

`240425–240444`

禁止：

- candidate fail 后更换 seed；
- 删除“不好看”的 candidate；
- 额外生成 candidate_021 作为补位；
- 反复抽样直到 QA 通过。

每套 candidate 必须完整保存：

1. canonical daily CSV
2. DSSAT `.WTH`
3. block provenance
4. generation metadata
5. SHA256
6. QA result

---

# 6. Multivariate moving-block bootstrap 执行

每日四变量必须作为不可拆分向量：

`[RAIN, SRAD, TMAX, TMIN]`

一次从同一个真实 fitting donor date 搬运。

禁止任何：

- independent variable resampling
- independent perturbation
- interpolation
- smoothing
- post-hoc correction
- tail amplification
- extreme-value injection

必须严格执行 frozen：

`block_length_days = 28`

和 frozen calendar-phase donor eligibility。

---

# 7. Provenance 必须逐日可追溯

每个 synthetic day 至少记录：

- `candidate_id`
- `candidate_seed`
- `synthetic_date`
- `source_year`
- `source_date`
- `block_id`
- `block_start_source_date`
- `block_end_source_date`
- `target_block_start_date`
- `target_block_end_date`

另外建议记录：

- donor eligibility count
- selected donor index
- calendar-phase distance

必须能够做到：

> 对 candidate 任意一天，都可以回到 2004–2013 fitting source 中找到其原始 `RAIN/SRAD/TMAX/TMIN` 四变量日向量。

---

# 8. Candidate CSV ↔ WTH serialization equivalence

对每套 candidate：

1. 从 canonical CSV 生成 `.WTH`；
2. 再 parse `.WTH`；
3. 与 canonical CSV 比较；
4. 检查 `RAIN/SRAD/TMAX/TMIN`；
5. 使用明确 tolerance；
6. 记录最大绝对误差。

必须区分：

- generation values
- serialized WTH values
- parsed-back values

如果格式化导致精度变化，可以接受在 frozen/明确 tolerance 内的小误差，但不得发生单位变化、日期错位或变量错列。

---

# 9. Candidate-level internal QA

必须严格调用 004_24A frozen candidate-level QA gates。

至少核验：

## 9.1 Structural

- continuous dates
- expected date/year length
- leap-year handling
- no missing dates
- no duplicate dates
- no NaN
- no sentinel
- required variables complete

## 9.2 Physical

- `RAIN >= 0`
- `SRAD >= 0`
- `TMAX >= TMIN`
- 其他 frozen physical gates

## 9.3 Provenance

- every row traceable
- source row exists
- four-variable tuple matches donor row
- no source-year-boundary violation

## 9.4 Low-SRAD

严格使用 004_24A frozen definitions / thresholds：

- fraction below fitting P5
- fraction below fitting P10
- seasonal/year minimum
- low-SRAD spell frequency
- low-SRAD spell duration

## 9.5 Rainfall

- annual/seasonal total
- wet-day frequency
- dry-day frequency
- dry-spell length
- wet-spell length
- rainfall upper tail

## 9.6 Temperature

- mean TMAX/TMIN
- tails
- hot/cool spell
- DTR if frozen

## 9.7 Autocorrelation / persistence

按 frozen lag / threshold 比较。

## 9.8 Dependence

按 frozen dependence QA 比较。

## 9.9 Seam

所有 28-day block boundary 单独检查。

严格使用：

`RAW_CONCATENATION_WITH_FITTING_P99_SEAM_QA_NO_SMOOTHING`

不得因为 seam 超阈值而修改天气。

只能：

- PASS
- FAIL

并保留原 candidate。

---

# 10. Candidate failure handling

这是硬性要求。

如果某一 candidate FAIL：

1. 保留原 CSV；
2. 保留原 WTH；
3. 保留 provenance；
4. 保留 QA evidence；
5. 标记具体 fail reason；
6. 不重抽；
7. 不换 seed；
8. 不删除。

最终报告必须显示：

`20 generated = 20 retained`

即使其中存在 FAIL candidate。

---

# 11. Pool-level internal QA

生成 20 套后，严格运行 frozen pool-level gates。

至少报告：

- PASS candidate count
- FAIL candidate count
- exact duplicate count
- near-duplicate result
- donor-year contribution
- donor-block reuse
- source-year balance
- low-SRAD pool coverage
- rainfall distribution
- temperature distribution
- spell distributions
- autocorrelation summary
- dependence summary
- seam violation rate
- diversity metrics frozen in 004_24A

特别检查：

> 20 套天气是否又出现旧 WGEN 那种系统性 low-SRAD tail loss。

这里仍然只允许使用 fitting data 作为参考。

---

# 12. Internal QA decision gate

在读取 2014–2023 observed weather 之前，先冻结并落盘：

`internal_weather_qa_decision.json`

包含：

- all 20 candidate hashes
- candidate-level PASS/FAIL
- pool-level PASS/FAIL
- frozen config hash
- fitting weather hash
- internal QA status
- timestamp / software provenance

一旦该文件写入：

> 后续 observed external QA 不允许改变这些 candidate、seed 或 internal QA 判定。

如果 frozen config 要求 internal QA 必须 PASS 才允许进入 observed external QA，则严格遵守。

如果允许即使 internal FAIL 也做 descriptive diagnosis，则必须明确区分，不得把 external comparison 当作调参依据。

---

# 13. Representative candidate runtime I/O verification

004_23B 已经验证 measured-weather injection 和日期映射。

本任务不重新研究该机制，只验证：

> synthetic candidate `.WTH` 是否也能沿同一路径被 DSSAT 正确消费。

为避免 cherry-picking：

## 固定代表候选

使用：

`candidate_001`

不得根据 QA 结果改选“最好的一套”。

如果 `candidate_001` 发生 structural/physical/serialization fatal failure：

> runtime verification 不换候选，报告 `REPRESENTATIVE_CANDIDATE_NOT_INJECTABLE`。

---

# 14. Runtime I/O verification protocol

只运行 candidate_001：

- `random_weather=False`
- `WTHER=M`
- measured-weather injection
- constructor 后从 `raw._state` 开始
- 不调用 `raw.reset()`
- one no-op episode
- no PPO

至少核验：

1. candidate_001 WTH 与 runtime copied WTH byte-identical；
2. runtime date trajectory 单段连续；
3. duplicate runtime dates = 0；
4. 已验证日期映射：
   `source weather date = runtime YRDOY - 1 day`
5. runtime state `RAIN/SRAD/TMAX/TMIN` 与 candidate_001 `.WTH` 在该映射下逐日匹配；
6. tolerance 与 004_23B 一致或有明确兼容理由；
7. 不重新搜索其他 offset。

输出：

`runtime_io_verification_candidate_001.json`

如果 candidate_001 runtime injection FAIL：

> 不换 candidate 重试来获得 PASS。

可以排查纯工程错误并记录 attempt，但不得根据天气内容另选候选。

---

# 15. 2014–2023 observed external QA unlock gate

只有在以下内容全部已经固定并落盘后，才允许首次读取 observed 2014–2023：

- 20 candidates 已生成
- all hashes fixed
- all provenance fixed
- internal QA completed
- internal QA decision file written
- representative runtime I/O verification completed
- frozen config unchanged

需要在日志中记录：

`observed_external_qa_unlock = TRUE`

以及 unlock 前所有关键 hash。

---

# 16. Observed 2014–2023 external QA

这一步严格定义为：

`DESCRIPTIVE_EXTERNAL_VALIDATION_ONLY`

允许比较：

## 16.1 Marginal support

- min/max
- P1/P5/P10
- P90/P95/P99
- mean/SD

变量：

- RAIN
- SRAD
- TMAX
- TMIN

## 16.2 重点：SRAD low tail

比较：

- fitting 2004–2013
- old WGEN training weather（如现有 canonical audited result 可安全读取）
- new 20-candidate pool
- observed 2014–2023

至少回答：

> new block-bootstrap pool 是否恢复了 fitting 中真实存在、但 old WGEN 系统性丢失的 low-SRAD tail？

注意：

不能要求 candidate 必须完全覆盖 observed extremes。

需要明确区分：

- fitting-support-preserving improvement
- still-out-of-support observed extremes

---

## 16.3 Rainfall

比较：

- total
- wet-day fraction
- dry-spell
- wet-spell
- upper tail

---

## 16.4 Temperature

比较：

- TMAX/TMIN distribution
- heat/cool spell
- seasonal/calendar structure

---

## 16.5 Dependence / persistence

比较：

- autocorrelation
- wet/dry persistence
- SRAD–RAIN
- SRAD–TMAX
- TMAX–TMIN
- frozen dependence metrics

---

# 17. 禁止 observed-driven retuning

无论 2014–2023 external QA 结果如何，都禁止在本任务中：

- 改 `block_length_days`
- 改 ±7 day phase window
- 改 seed
- 重抽 candidate
- 删除 candidate
- 改 seam threshold
- 改 low-SRAD threshold
- 改 PASS/FAIL threshold
- 加 smoothing
- 加 perturbation
- 加极端事件
- 选更像 observed 的 subset

如果 external QA 暴露严重问题：

> 004_24B 如实判 FAIL / PARTIAL，并建议另开新编号方法修订任务。

不要在 004_24B 内悄悄修。

---

# 18. 004_24B 最终结论分类

至少允许以下三类。

## A. PASS

如果：

- frozen config 被严格执行；
- 20/20 candidate 都按 frozen seed 生成并保留；
- serialization/unit gate PASS；
- internal candidate/pool QA 达到 frozen PASS 标准；
- candidate_001 runtime I/O verification PASS；
- external descriptive QA 显示新方法没有产生明显不可接受结构失真；
- low-SRAD preservation 相较 old WGEN 的已知系统缺失得到实质改善。

则：

`augmentation_pilot_status = PASS`

`weather_generation_method_status = PILOT_VALIDATED`

`next_step = DESIGN_FORMAL_TRAINING_WEATHER_POOL`

注意：

> PASS 不等于“20 套已经够 PPO 正式训练”。

---

## B. PARTIAL

如果：

- generation / injection 正常；
- internal QA 大体可信；
- 但某些 pool structure / observed descriptive coverage 存在明显局限；

则：

`augmentation_pilot_status = PARTIAL`

明确列出限制。

不得启动 PPO training。

---

## C. FAIL

如果：

- frozen config 无法执行；
- 单位无法闭合；
- 大量 candidate internal QA fail；
- pool 结构失真；
- candidate_001 无法正确注入；
- provenance 不完整；
- 关键 low-SRAD 信息仍被系统性丢失；
- 或其他 frozen gate FAIL；

则：

`augmentation_pilot_status = FAIL`

`next_step = STOP_AND_REVISE_METHOD_IN_NEW_TASK`

不得 PPO training。

---

# 19. 输出目录

建议：

`results/yc_external_weather_augmentation_004_24B/`

结构至少包括：

```text
results/yc_external_weather_augmentation_004_24B/
  frozen_inputs/
  candidates/
    candidate_001/
      weather.csv
      weather.WTH
      provenance.csv
      generation_metadata.json
      qa.json
    ...
    candidate_020/
  internal_qa/
  runtime_io_candidate_001/
  external_qa_2014_2023/
  manifests/
  decision.json
```

实际文件名可适应现有项目规范，但必须清晰可追溯。

---

# 20. 文档

生成中文报告：

`docs/yc_random_weather_004_24B_generate_and_validate_20_candidates.md`

报告至少明确分成：

1. Frozen configuration
2. Generation
3. Unit/serialization verification
4. Candidate-level internal QA
5. Pool-level internal QA
6. Runtime I/O verification
7. Observed external QA
8. Limitations
9. Final decision
10. Next step

不要制作 PPT/PPTX。

---

# 21. Machine-readable final decision

保存：

`results/yc_external_weather_augmentation_004_24B/decision.json`

至少包含：

```json
{
  "task_id": "004_24B",
  "frozen_config_unchanged": "...",
  "candidate_count_requested": 20,
  "candidate_count_generated": 20,
  "candidate_count_retained": 20,
  "candidate_pass_count": "...",
  "candidate_fail_count": "...",
  "pool_internal_qa_status": "...",
  "serialization_unit_gate": "...",
  "representative_candidate": "candidate_001",
  "runtime_io_verification_status": "...",
  "observed_data_used_for_tuning": "NO",
  "observed_external_validation_mode": "DESCRIPTIVE_ONLY",
  "low_srad_recovery_status": "...",
  "augmentation_pilot_status": "...",
  "ppo_training_status": "NOT_STARTED",
  "next_step": "..."
}
```

---

# 22. 最终终端摘要

最后必须打印：

- frozen config path + SHA256
- fitting source path + SHA256
- block length
- phase alignment rule
- candidate seeds
- generated / retained candidate count
- candidate PASS / FAIL count
- exact duplicate count
- pool internal QA status
- unit verification status
- candidate_001 runtime WTH byte-identical: YES/NO
- candidate_001 runtime daily weather match: PASS/FAIL
- observed 2014–2023 accessed only after freeze/unlock: YES/NO
- observed data used for retuning: YES/NO
- old WGEN low-SRAD gap comparison status
- new candidate low-SRAD preservation status
- `augmentation_pilot_status`
- `ppo_training_status`
- `next_step`

完成后停止。

**不要启动 PPO。**
**不要决定最终 training weather pool 数量。**
**不要 commit。**
**不要 push。**
