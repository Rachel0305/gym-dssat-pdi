# 013 HLA 2013 次级 GHCN 候选站重新审计与最终缺口压缩

## 0. 任务背景

前序任务：

- `011_hla_ghcn50756_rain_fallback_audit.md`
- `012_hla_full_rain_source_consolidation.md`

已经确认：

1. HLA 拟合期为 `2004-01-01` 至 `2013-12-31`，共 3,653 天。
2. `CHM00050756`（HAILUN）已通过 011 的独立审计，可作为 HLA 本地/D222 缺测时的首选近邻 GHCN fallback。
3. 012 已按以下 source hierarchy 整合：
   - Priority 1：HLA 本地 / D222 真实数值；
   - Priority 2：GHCN `CHM00050756`；
   - Priority 3：008 已通过筛选的次级 GHCN 站；
   - 其他情况保持 unresolved。
4. 012 最终覆盖：
   - 本地/D222：962 天；
   - GHCN 50756：2,507 天；
   - 已批准次级 GHCN：73 天；
   - unresolved：111 天；
5. 111 天全部位于 2013 年。
6. 这 111 天中，已批准的三个 GHCN 站都为原始 `PRCP=-9999` 缺测，并非 QFLAG 淘汰。
7. NASA POWER 在这 111 天中：
   - 35 天为 0；
   - 76 天 > 0；
   但 NASA 只允许作为参考，不可直接升级为正式日降雨源。
8. 012 发现，已有缓存中还有一些“未批准但在 unresolved 日有有效 PRCP”的 GHCN 站，例如：
   - `RSM00031586`
   - `CHM00050953`
   - `CHM00050963`
   - `CHM00050564`
   - `CHM00050557`
   - `CHM00050745`
9. 这些站在 008 中未通过的一个重要方法学背景是：
   **008 的事件筛选曾把 HLA 本地 D222 空白按 0 mm 处理。**
10. 009/011 后续已经证明：
   **D222 三字段全空白 = `MIXED`，不能统一解释为 dry day。**
11. 因此，008 对部分次级 GHCN 候选的 FAIL 可能受到旧“blank=0”事件口径影响，值得按 011 的正确方法重新审计。

本任务只回答：

> **这些未批准但有数据的附近 GHCN 站，在只使用 HLA/D222 真实数值日作为本地 truth 的条件下，是否有站点能够通过重新审计并升级为 HLA 2013 次级 fallback，从而进一步闭合剩余 111 天？**

本任务不运行 fitting weather、CLI、WGEN、DSSAT 或 PPO。

---

# 1. 冻结边界

## 1.1 禁止事项

不得：

1. 修改任何原始 D222、GHCN、NASA、NESDC、`.WTH`、旧雨量表；
2. 修改 reward、action mask、IC、动作空间、训练/验证年份；
3. 使用 2014–2023 validation weather 来筛选候选站；
4. 再把 D222 三字段全空白解释为 0 mm；
5. 使用 NASA POWER 作为正式 source；
6. 直接把旧 FAIL 站升级为 PASS；
7. 仅因为某站能覆盖很多 unresolved 日期就降低门槛；
8. 为通过 QA 人为改变 80% wet/dry agreement 门槛；
9. 删除或裁剪极端雨量；
10. 用多个候选站平均/插值生成日降雨；
11. 处理 FQA；
12. 启动 WGEN、DSSAT、PPO。

## 1.2 正式审计期

仅使用 HLA fitting period：

`2004-01-01` 至 `2013-12-31`

其中：

- 候选站可靠性评估：使用 2004–2013 中 HLA/D222 **真实数值日**；
- unresolved coverage 目标：仅针对 012 的 111 个 2013 unresolved 日期；
- 2014–2023 禁止使用。

---

# 2. 候选站集合

优先重新审计 012 已识别为“未批准但在 unresolved 日有值”的缓存站：

- `RSM00031586`
- `CHM00050953`
- `CHM00050963`
- `CHM00050564`
- `CHM00050557`
- `CHM00050745`

如果 012 的 machine-readable candidate ranking 中还有其他 **已经缓存、且至少覆盖 1 个 unresolved 日期** 的未批准 GHCN 站，也可一并纳入。

但不得：

- 为本任务新下载更远站点来扩充候选；
- 纳入没有原始 `.dly` 或 provenance 不完整的站。

输出最终候选站清单：

`candidate_station_inventory.csv`

字段至少：

- station_id
- station_name
- latitude
- longitude
- elevation
- distance_to_HLA_km
- 008_original_status
- 008_original_fail_reason
- unresolved_days_with_valid_prcp
- raw_file_path
- raw_file_sha256

---

# 3. Truth 口径纠正

本任务最关键的改动：

## 3.1 可作为 HLA truth 的日期

只允许 HLA/D222/旧表中 **真实存在明确数值** 的日期参与事件一致性比较。

注意：

- D222 和项目旧 `HLLCYCFQ降雨数据.xls` 已确认来自同一站点观测数据链；
- 二者一致不能作为独立双重证据；
- 真实数值可以是明确 `0.0 mm` 或正降水；
- 三字段全空白不参加 wet/dry truth；
- 不得把 `.WTH` 中历史空白转零值当 truth。

## 3.2 wet/dry 定义

沿用 008/011 既有口径，不新调阈值。

至少明确：

- dry = 0 mm（若已有正式代码使用不同 epsilon，以正式代码为准并报告）
- wet = > 0 mm

若 008/011 存在已冻结的 trace precipitation / measurement flag 处理规则，原样复用。

---

# 4. 每个候选站重新做 provenance 与原始 QC

对每个候选 GHCN 站：

1. 记录原始 `.dly` SHA-256；
2. 核对 station metadata；
3. 经纬度；
4. elevation；
5. 与 HLA 距离；
6. PRCP 单位转换；
7. `-9999` 缺测；
8. MFLAG；
9. QFLAG；
10. SFLAG；
11. 2004–2013 总覆盖；
12. 2013 覆盖；
13. unresolved 111 天中有效 PRCP 覆盖数；
14. 非空 QFLAG 数；
15. 是否有重复日期；
16. 是否有负值；
17. 极端值范围。

只有：

- 原始 PRCP 有效；
- QFLAG 满足 NOAA 正式规则；
- provenance 可追溯；

的日值才允许进入后续比较。

---

# 5. 日期对齐审计

对每个候选站分别计算：

- shift = -1 day
- shift = 0 day
- shift = +1 day

只在 HLA 本地真实数值日上比较。

输出：

- comparable truth days
- wet/dry agreement
- hit rate
- false wet
- false dry
- MAE
- RMSE
- Pearson
- Spearman
- cumulative difference

### Date-alignment gate

候选站不得只因为某个 shift 数值最好就自动平移。

只有：

- `0-day` 明确最合理；
- 或 0-day 与最佳 shift 差异很小且不存在系统日期偏移证据；

才能继续。

若 ±1 日明显优于 0 日：

`DATE_ALIGNMENT = AMBIGUOUS_OR_FAIL`

该站不得升级。

---

# 6. 事件一致性 Gate

沿用已经冻结的最低门槛：

> `wet/dry agreement >= 80%`

但 PASS 必须同时满足：

1. comparable truth days 样本量足够；
2. 0-day 日期口径合理；
3. wet/dry agreement >= 80%；
4. 事件 hit rate 不出现明显退化；
5. 不存在系统性的 false wet / false dry；
6. 不存在明显 ×10 / ÷10 雨量错误；
7. 空间距离与地形不明显违背 HLA 代表性；
8. 月/年累计不出现无法解释的系统偏离。

不要仅以一个总分自动判定；逐项输出证据。

---

# 7. 多尺度量级 QA

对每个候选站，在可比较范围内做：

## 7.1 日尺度
- MAE
- RMSE
- correlation
- event hit
- max absolute difference

## 7.2 月尺度
对 HLA/D222 有足够真实观测的月份：

- local observed subtotal
- candidate observed subtotal
- ratio
- absolute difference
- wet-day count comparison

注意：
如果本地月份存在大量 blank，不得把 local observed subtotal 称为完整月总量。

## 7.3 年尺度
对 2004–2012 优先检查：

- candidate annual total
- HLA available-event subtotal
- major-event timing
- annual max daily rain

2013 因 HLA 缺口严重，仅作为 coverage target，不用于独立证明候选站年总量正确。

---

# 8. 空间代表性

对每站记录：

- distance_to_HLA_km
- elevation_difference_m
- station metadata
- 是否同一海伦区域 / 相邻区域（仅根据正式 metadata，不猜测）

判定：

`SPATIAL_REPRESENTATIVENESS = ACCEPTABLE / QUESTIONABLE / FAIL`

不要仅按固定距离阈值自动判。

但距离越远，必须要求更强 overlap 证据。

---

# 9. 极端降水 QA

对候选站 2004–2013：

列出：

- >=25 mm
- >=50 mm
- >=100 mm

事件。

字段：

- station_id
- date
- candidate_rain_mm
- HLA_D222_value_if_available
- GHCN50756_value_if_available
- NASA_reference
- qflag
- sflag

检查：

- 单位错误；
- 重复累计；
- 极端事件日期整体偏移；
- 与 HLA/50756 完全矛盾的孤立巨大值。

不因为 NASA 数值不同而自动剔除。

---

# 10. 候选站重新分类

每个站只能输出：

- `PASS_FOR_SECONDARY_FALLBACK`
- `FAIL_DATE_ALIGNMENT`
- `FAIL_EVENT_AGREEMENT`
- `FAIL_SPATIAL_REPRESENTATIVENESS`
- `FAIL_MAGNITUDE_QA`
- `FAIL_RAW_QC`
- `INSUFFICIENT_OVERLAP`
- `UNRESOLVED`

必须保留原 008 status 和新的 013 status，明确说明是否因为 truth 口径纠正而发生状态变化。

如果某站从 FAIL → PASS，必须在报告中明确：

> 旧 FAIL 使用了 D222 blank=0 的事件筛选口径；013 仅用真实本地数值日重新审计后，该站满足当前正式 fallback 条件。

不得声称 008 当时“代码错误”；这是方法口径被后续 provenance 审计修正。

---

# 11. 对 111 天进行新的 source selection

在 012 的 source hierarchy 基础上：

1. HLA local/D222
2. CHM00050756
3. 原 008 已批准次级 GHCN
4. **013 新批准次级 GHCN**
5. unresolved

只允许使用 `PASS_FOR_SECONDARY_FALLBACK` 的新站。

如果多个新 PASS 站同日有值：

- 优先距离最近；
- 若距离相近，优先 overlap evidence 更强者；
- 必须 deterministic；
- 保存 ranking。

不得平均多个站。

---

# 12. 输出新的 unresolved 清单

生成：

`unresolved_dates_after_013.csv`

至少包含：

- date
- previous_status_012
- selected_source_after_013
- selected_station
- rain_mm
- remaining_unresolved_reason
- NASA_reference
- all_candidate_station_status_for_date

统计：

- 012 unresolved = 111
- 013 solved days
- 013 remaining unresolved days
- monthly distribution
- longest consecutive run
- earliest / latest unresolved
- NASA=0 count
- NASA>0 count

不得预设必须全部解决。

---

# 13. 2013 降雨量 sanity check

013 之后，无论是否 111 天全部闭合，都必须重新计算：

- 2013 已闭合日降雨 subtotal
- 若全年闭合，则正式 annual total
- wet-day count（仅全年闭合）
- max daily rain（仅全年闭合）

并与：

- 2004–2012 HLA 拼接序列年降水范围
- GHCN50756 2013 可用部分
- NASA 2013
- 其他 PASS 候选站 2013

做 sanity comparison。

特别注意：

012 已有 2013 observed subtotal = 1149.8 mm。

不得因为这个值高就自动判错；但如果最终全年总量明显异常，必须标：

`HLA_2013_CLIMATE_SANITY = PASS / SUSPICIOUS / FAIL`

这只是气候合理性 QA，不得反向删除高雨量日以“修正”结果。

---

# 14. 最终 RAIN gate

## PASS

只有：

- 3653/3653 天全部有可信逐日 source；
- 所有 selected source 都来自已批准 source hierarchy；
- no duplicate；
- no missing；
- RAIN >= 0；
- 2013 climate sanity 未出现明确 FAIL；

才能输出：

`HLA_RAIN_PROVENANCE = PASS`
`READY_TO_RESUME_010 = TRUE`

并生成：

`hla_rain_provenance_candidate_2004_2013.csv`

## PARTIAL

若仍有 unresolved：

`HLA_RAIN_PROVENANCE = PARTIAL`
`READY_TO_RESUME_010 = FALSE`

并给出：

- exact remaining count
- exact dates
- 最小下一步数据需求

不得插值、填零或用 NASA 直接补。

---

# 15. 输出目录

所有新产物放：

`results/hla_random_weather_8seed/013_secondary_ghcn_reaudit/`

至少生成：

- `candidate_station_inventory.csv`
- `station_reaudit_summary.csv`
- `station_date_shift_metrics.csv`
- `station_event_metrics.csv`
- `station_monthly_qa.csv`
- `station_annual_qa.csv`
- `station_extreme_event_qa.csv`
- `station_spatial_qa.csv`
- `newly_approved_stations.json`
- `daily_source_selection_after_013.csv`
- `unresolved_dates_after_013.csv`
- `2013_climate_sanity.json`
- `hla_rain_provenance_candidate_2004_2013.csv`（仅 PASS）
- `final_gate.json`
- `findings.md`

---

# 16. 文档

生成：

`docs/hla_secondary_ghcn_reaudit_013.md`

必须明确回答：

1. 哪些站被重新审计；
2. 它们在 008 为什么 FAIL；
3. 013 truth 口径与 008 有什么不同；
4. 哪些站从 FAIL → PASS；
5. 每个新 PASS 站能解决多少个 111 天缺口；
6. 111 天最终还剩多少；
7. 2013 最终降雨 subtotal / total；
8. 2013 climate sanity；
9. `HLA_RAIN_PROVENANCE`
10. `READY_TO_RESUME_010`
11. 如果仍 BLOCKED，只需要什么最小证据。

---

# 17. PPT 留档

生成：

`docs/hla_secondary_ghcn_reaudit_013.pptx`

建议 5 页：

1. 012 后只剩 111 天；
2. 为什么旧 FAIL 站需要重新审计；
3. 候选站重新审计结果；
4. 111 天解决情况；
5. 最终 gate 与下一步。

PPT 不作为科学 gate；若生成工具不可用，不阻断主审计。

---

# 18. Git

1. 原始天气不 commit；
2. 可 commit：
   - 013 prompt
   - audit scripts
   - small CSV/JSON
   - md
   - PPT
3. 不混入其他工作区改动；
4. 完成后列出建议提交文件；
5. 未经用户明确确认不得 push。

建议 commit message：

`hla: reaudit secondary GHCN stations for 2013 rainfall gaps`

---

# 19. Machine-readable final gate

`final_gate.json` 至少：

```json
{
  "site": "HLA",
  "period": "2004-01-01/2013-12-31",
  "starting_unresolved_days": 111,
  "candidate_stations_reaudited": [],
  "newly_approved_stations": [],
  "days_solved_by_013": 0,
  "remaining_unresolved_days": 111,
  "hla_2013_climate_sanity": "PASS|SUSPICIOUS|FAIL|NOT_COMPLETE",
  "hla_rain_provenance": "PASS|PARTIAL|FAIL",
  "ready_to_resume_010": false,
  "resume_point_if_pass": "010_PHASE_B_FITTING_WEATHER"
}
```

---

# 20. 停止条件

本任务只做到：

> 次级 GHCN 重新审计 + 111 天 source compression + HLA RAIN gate

即使：

`READY_TO_RESUME_010 = TRUE`

也不要执行：

- TMAX/TMIN/SRAD fitting weather 拼接
- CLI
- WGEN
- DSSAT
- PPO

后续返回：

`010_hla_wgen_random_weather_8seed_resume.md`

从：

`Phase B：构建 HLA 2004–2013 fitting weather`

继续。

FQA 不处理。
