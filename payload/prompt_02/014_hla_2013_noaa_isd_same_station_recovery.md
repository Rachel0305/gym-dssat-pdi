# 014 HLA 2013 NOAA ISD 同站降水恢复审计

## 0. 目标

HLA 当前 2004–2013 降水来源已闭合 3542/3653 天，剩余 111 天全部位于 2013。
013 已证明继续使用更远的 GHCN 邻站无法通过冻结的事件一致率门槛。

本任务转向 **同一个海伦国家站 50756** 的另一套 NOAA 官方观测链：

- GHCN-Daily station：`CHM00050756`
- NOAA ISD / Global Hourly station：`507560-99999`
- 2013 官方原始文件：`507560-99999-2013.gz`

任务目标：

> **检查 NOAA ISD 2013 同站逐小时/天气报降水记录，能否可靠恢复当前 111 个 unresolved 日期中的一部分或全部。**

若某些日期能够从 ISD 建立无重叠、可追溯的日降水值，并通过与 GHCN / HLA 重叠日期验证，则允许正式补入 source hierarchy。

本任务不运行 fitting weather、CLI、WGEN、DSSAT 或 PPO。

---

# 1. 官方来源与文档

优先使用 NOAA/NCEI 官方来源：

1. ISD / Global Hourly 官方原始文件：
   `https://www.ncei.noaa.gov/pub/data/noaa/2013/507560-99999-2013.gz`

2. NOAA ISD 官方格式文档：
   `isd-format-document.pdf`

3. 如 NOAA 官方 Global Summary of the Day / GSOD 对 `507560-99999` 的 2013 日降水可访问，可下载作为 **同站官方派生日值参考/交叉核对**。
   - GSOD 来源于 ISD，不得把 GSOD 与 ISD 当作两个独立观测源；
   - 但如果 NOAA 已正式提供同站日 PRCP，可优先用于验证 ISD 聚合结果。

记录所有下载文件：

- URL
- download time
- SHA-256
- size
- station id
- year

原始文件放入：

`data/external/noaa_isd_hailun_50756/raw/`

不得覆盖已有原始文件。

---

# 2. 冻结边界

不得：

1. 修改 D222 / GHCN / NASA / `.WTH` / 012/013 已有源文件；
2. 把 ISD 中缺测解释为 0；
3. 把 overlapping accumulation period 直接相加；
4. 同一天重复使用多个重叠的 1h/3h/6h/12h/24h 累计降水；
5. 为闭合缺口而降低 QA；
6. 使用 2014–2023 validation weather；
7. 用 NASA 直接补值；
8. 用远距离 GHCN 站补这 111 天；
9. 删除、裁剪或人为修改高降雨值；
10. 处理 FQA；
11. 运行 WGEN / DSSAT / PPO。

---

# 3. 先确认站点身份

必须确认：

`507560-99999`

对应 NOAA / ISD 中的 HAILUN / 海伦站，并与：

`CHM00050756`

属于同一个 WMO / 国家站身份。

核对：

- station name
- USAF / WBAN
- WMO id
- latitude
- longitude
- elevation
- country
- begin/end period

如果站点身份不能闭合：

`ISD_STATION_IDENTITY = FAIL`

立即停止，不补任何日值。

---

# 4. 解析 ISD 降水字段

严格按 NOAA ISD 官方格式解析 additional data 中的液态降水：

`AA1`, `AA2`, `AA3`, `AA4`

每个 occurrence 至少保存：

- observation_datetime_utc
- observation_datetime_local
- accumulation_period_hours
- precipitation_depth_mm
- condition_code
- quality_code
- AA slot
- raw_record_id / raw line reference

注意：

- depth 的 NOAA scaling factor 必须按官方文档处理；
- period=99 视为缺测；
- depth=9999 视为缺测；
- condition code 必须保留；
- quality code 必须保留；
- trace 不得擅自变成任意正值；
- begin/end accumulated period 必须按官方语义处理。

输出：

`isd_precip_occurrences_2013.csv`

---

# 5. 时区与日界

海伦本地采用中国标准时间：

`UTC+08:00`

必须同时保留 UTC 和 local datetime。

日降水最终按 **local calendar day** 生成：

`00:00–24:00 Asia/Shanghai`

但不得简单按 observation timestamp 所在日归属所有累计值。

对于跨越午夜的 accumulation period：

- 必须判断其时间窗；
- 若无法唯一拆分到两个自然日，不得把整个累计量硬塞进某一天；
- 可标记该日 `AMBIGUOUS_CROSS_MIDNIGHT_ACCUMULATION`。

另外生成一版 UTC-day diagnostics 仅供比较，不作为正式 source。

---

# 6. 最关键规则：禁止重复累计

ISD 同一观测时刻可能同时存在不同 accumulation period：

例如：

- 1 h
- 3 h
- 6 h
- 12 h
- 24 h

这些时间窗可能重叠。

因此不得：

`daily_rain = 所有 AA1-AA4 depth 直接求和`

必须实现 deterministic interval-selection algorithm：

## 6.1 每条降水 occurrence 转为 interval

根据：

- observation end time
- accumulation_period_hours

构造：

`[interval_start, interval_end]`

## 6.2 每个自然日只接受“无重复覆盖”的 interval set

优先原则：

1. 优先选择能形成完整或最大覆盖的较短独立时间窗；
2. 若较短窗之间完整无缝，则优先短窗；
3. 若短窗缺失而一个较长窗能够合法覆盖，则使用长窗；
4. 不允许两个选中 interval 重叠；
5. 不允许同一降水事件被重复累计；
6. 若存在多种同样合理但产生不同 daily total 的方案：
   `DAILY_PRECIP = AMBIGUOUS`
   不自动补值。

保存：

`isd_interval_selection_2013.csv`

必须包含：

- selected / rejected
- rejection_reason
- overlap_group
- daily_assignment
- algorithm_version

---

# 7. 日值可接受条件

一个 ISD reconstructed daily rain 只有同时满足以下条件才可作为候选：

1. 所有 selected intervals 都通过 quality code 规则；
2. 无重复 interval；
3. 日界归属明确；
4. 当日 accumulation coverage 足够支持一个日总量；
5. 不存在 unresolved accumulated-period begin/end；
6. 不存在多解；
7. precipitation >= 0。

输出状态：

- `VALID_COMPLETE_DAY`
- `VALID_DRY_DAY`
- `INCOMPLETE_COVERAGE`
- `AMBIGUOUS_OVERLAP`
- `AMBIGUOUS_CROSS_MIDNIGHT`
- `QUALITY_FAIL`
- `NO_PRECIP_RECORD`
- `OTHER_UNRESOLVED`

不要为了增加覆盖率放宽规则。

---

# 8. GSOD / NOAA 派生日值交叉核对（如可用）

若 NOAA 官方能够提供 507560-99999 的 2013 Global Summary of the Day / GSOD precipitation：

逐日比较：

- ISD reconstructed daily PRCP
- GSOD daily PRCP

注意：

- 两者来自同一观测链，不是独立证据；
- 用于检查 NOAA 自己的 daily derivation 是否和本算法一致。

报告：

- overlap days
- exact / tolerance agreement
- MAE
- RMSE
- wet/dry agreement
- systematic offset
- possible day-boundary issue

如果 GSOD 与 ISD reconstructed 明显冲突，优先调查算法，不得直接选一个填值。

---

# 9. 与 GHCN 50756 重叠验证

这是正式 QA 的核心之一。

在 2013 年 GHCN-Daily `CHM00050756` 有有效 PRCP 的日期上：

比较：

- GHCN daily PRCP
- ISD reconstructed local-day PRCP

计算：

- comparable days
- wet/dry agreement
- MAE
- RMSE
- Pearson
- Spearman
- exact-zero agreement
- major-event comparison
- cumulative difference

同时测试：

- local day 0 shift
- ±1 day diagnostics

若 ±1 日明显优于 local 0-day：

`DAY_BOUNDARY_QA = FAIL_OR_AMBIGUOUS`

不得补值。

---

# 10. 与 HLA/D222 本地真实值重叠验证

再在 HLA/D222 962 个明确数值日中，挑出 ISD 能形成有效日值的日期：

比较：

- HLA local truth
- ISD reconstructed daily

计算：

- comparable days
- wet/dry agreement
- hit rate
- false wet
- false dry
- MAE
- RMSE
- correlations
- cumulative difference

注意：

D222 blank 不进入 truth。

这里不强制要求像远距离邻站一样机械达到 80% 才能使用，因为 ISD 与 GHCN 50756 是 **同一个海伦国家站**；但必须：

- 与 GHCN 50756 高度一致；
- 与 HLA overlap 不能出现明显系统冲突；
- 若 HLA wet/dry agreement <80%，必须给出原因并默认不升级，除非有强证据证明差异来自 local station spatial variability 而非 ISD reconstruction error。

默认安全规则：

> 若 ISD vs HLA wet/dry agreement <80%，则 `ISD_FALLBACK = NOT_ACCEPTED`，除非正式报告给出充分同站/GHCN证据支持并明确标记人工复核需求。

---

# 11. 专门检查 012/013 的 111 个 unresolved 日期

读取：

`results/hla_random_weather_8seed/013_secondary_ghcn_reaudit/unresolved_dates_after_013.csv`

逐日输出：

`isd_recovery_on_111_days.csv`

字段至少：

- date
- previous_status
- isd_daily_status
- isd_rain_mm
- selected_interval_count
- coverage_hours
- quality_status
- gsod_rain_if_available
- nasa_reference
- recovery_decision
- reason

统计：

- 111 total
- ISD 有任何降水信息的天数
- `VALID_COMPLETE_DAY` 天数
- 可正式恢复天数
- 仍 unresolved 天数
- NASA=0 / >0 仅作为参考

---

# 12. 如果 ISD 通过，可正式补多少就补多少

若：

`ISD_SAME_STATION_FALLBACK = ACCEPTED`

则只对当前 unresolved 日期中：

`VALID_COMPLETE_DAY` 或 `VALID_DRY_DAY`

进行补值。

source 字段固定：

`NOAA_ISD_507560_SAME_STATION_RECONSTRUCTED`

source_reason 至少写：

`GHCN_DAILY_MISSING_2013; SAME_WMO_STATION_ISD_RECOVERY; NO_OVERLAPPING_ACCUMULATION; QA_PASSED`

不得覆盖 012 已有：

- HLA/D222
- GHCN50756
- 已批准 secondary GHCN

值。

更新 source hierarchy 后输出：

`daily_source_selection_after_014.csv`

---

# 13. 2013 年 sanity check

重新计算：

- 已闭合天数
- unresolved 天数
- selected precipitation subtotal
- 如果 365/365 闭合，则 annual total
- wet-day count（仅完整年）
- max daily rain（仅完整年）

对照：

- 2004–2012 HLA 拼接年降水
- NASA 2013
- GHCN50756 2013 available subtotal
- ISD reconstructed 2013 available subtotal

013 已知：

`2013 selected subtotal = 1149.8 mm`

因此必须检查：

- 是否主要由少数极端日造成；
- 这些高雨量日来自哪个 source；
- ISD 是否支持相同事件；
- 是否出现重复累计或 source 拼接重复。

输出：

`HLA_2013_CLIMATE_SANITY = PASS / SUSPICIOUS / FAIL / NOT_COMPLETE`

不得为了让全年总量“看起来正常”而删雨。

---

# 14. 最终 Gate

## 情况 A：111 天全部补齐

如果：

- 3653/3653 日均有可信 source；
- ISD QA 通过；
- 2013 climate sanity 不是明确 FAIL；

输出：

`HLA_ISD_50756_FALLBACK = ACCEPTED`
`HLA_RAIN_PROVENANCE = PASS`
`READY_TO_RESUME_010 = TRUE`

生成：

`hla_rain_provenance_candidate_2004_2013.csv`

## 情况 B：只补了一部分

这是允许的，也是本任务的重要目标。

例如：

- starting unresolved = 111
- ISD recovered = 60
- remaining = 51

则输出：

`HLA_ISD_50756_FALLBACK = ACCEPTED`
`HLA_RAIN_PROVENANCE = PARTIAL`
`READY_TO_RESUME_010 = FALSE`

必须保留已经通过的 60 天，不因还有 51 天而丢弃。

## 情况 C：ISD 不可信

若 reconstruction 或 QA 失败：

`HLA_ISD_50756_FALLBACK = NOT_ACCEPTED`
`HLA_RAIN_PROVENANCE = PARTIAL`
`READY_TO_RESUME_010 = FALSE`

111 天保持不变。

---

# 15. 输出目录

所有新产物放：

`results/hla_random_weather_8seed/014_isd50756_recovery/`

至少生成：

- `input_provenance.json`
- `station_identity.json`
- `isd_precip_occurrences_2013.csv`
- `isd_interval_selection_2013.csv`
- `isd_daily_reconstruction_2013.csv`
- `isd_vs_ghcn50756_daily_qa.csv`
- `isd_vs_hla_truth_qa.csv`
- `gsod_crosscheck.csv`（若可用）
- `isd_recovery_on_111_days.csv`
- `daily_source_selection_after_014.csv`
- `unresolved_dates_after_014.csv`
- `2013_climate_sanity.json`
- `hla_rain_provenance_candidate_2004_2013.csv`（仅 PASS）
- `final_gate.json`
- `findings.md`

---

# 16. 中文报告

生成：

`docs/hla_isd50756_recovery_014.md`

必须回答：

1. 507560-99999 是否确认等同于 50756 海伦站；
2. 2013 ISD 原始记录覆盖情况；
3. AA1–AA4 如何解析；
4. 如何避免 overlapping accumulation 重复累计；
5. ISD 能形成多少个有效日降水；
6. 与 GHCN 50756 重叠一致性；
7. 与 HLA/D222 truth 一致性；
8. 111 天恢复了多少；
9. 还剩多少；
10. 2013 subtotal / total 与 sanity；
11. `HLA_RAIN_PROVENANCE`
12. `READY_TO_RESUME_010`

---

# 17. PPT 留档

生成：

`docs/hla_isd50756_recovery_014.pptx`

5页左右：

1. 为什么改用同站 ISD；
2. ISD 降水字段与避免重复累计；
3. ISD vs GHCN/HLA QA；
4. 111 天恢复结果；
5. 最终 gate。

PPT 不是科学 gate。

---

# 18. Git

不自动 push。

建议 commit：

`hla: audit same-station ISD recovery for 2013 rainfall gaps`

原始 NOAA `.gz` 不 commit；保存 hash 和 URL 即可。

---

# 19. Machine-readable gate

`final_gate.json` 至少包含：

```json
{
  "site": "HLA",
  "isd_station": "507560-99999",
  "ghcn_station": "CHM00050756",
  "year": 2013,
  "starting_unresolved_days": 111,
  "isd_same_station_identity": "PASS|FAIL",
  "isd_daily_valid_days_2013": 0,
  "isd_recovered_unresolved_days": 0,
  "remaining_unresolved_days": 111,
  "isd_same_station_fallback": "ACCEPTED|NOT_ACCEPTED|REVIEW",
  "hla_2013_climate_sanity": "PASS|SUSPICIOUS|FAIL|NOT_COMPLETE",
  "hla_rain_provenance": "PASS|PARTIAL|FAIL",
  "ready_to_resume_010": false,
  "resume_point_if_pass": "010_PHASE_B_FITTING_WEATHER"
}
```

---

# 20. 停止条件

本任务只做：

> 50756 同站 ISD 2013 降水恢复审计 + 对当前 111 天能补多少补多少

即使 `READY_TO_RESUME_010 = TRUE`，也不要执行：

- fitting weather 五变量拼接
- CLI
- WGEN
- DSSAT
- PPO

FQA 不处理。
