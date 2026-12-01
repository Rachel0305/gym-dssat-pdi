# 012 HLA 2004–2013 降雨来源整合与最终缺口压缩

## 0. 任务目标

前序任务已经确认：

- `011_hla_ghcn50756_rain_fallback_audit.md` 中，NOAA GHCN-Daily 海伦站 `CHM00050756` 已通过 HLA 近邻降雨补源审计；
- 2004-01-01 至 2004-08-31：
  - GHCN 50756 目标窗口 244/244 天完整；
  - 0-day 事件一致率 85.13%；
  - ±1 day 明显更差；
  - HLA 与 50756 距离约 5.38 km，高差约 6 m；
  - 因此该窗口 fallback 已被接受；
- 但 011 被 prompt 限制为只允许补 2004 年前 8 个月，不能自动扩大到其他 D222 空白日；
- HLA 的本地/D222 2004–2013 日降水仍有大量空白；
- 008 中曾对 300 km 内 GHCN 官方站做筛选，多站联合后预计仍有一批 2013 日期 unresolved；
- 本任务的目的不是重新证明 50756 是否可用，而是把已经通过审计的来源正式整合成一条逐日 source policy，并把真正最后剩余的日期压缩出来。

核心问题：

> **在不降低已冻结 QA 门槛的前提下，HLA 2004–2013 是否可以通过“本地/D222 优先 + GHCN 50756 首选 fallback + 其他已通过筛选的官方 GHCN 站次级 fallback”形成逐日可追溯 RAIN 序列？**

本任务不运行 CLI、WGEN、DSSAT 或 PPO。

---

## 1. 冻结边界

### 1.1 禁止事项

不得：

1. 修改任何原始 D222、GHCN、NASA、NESDC、`.WTH`、旧降水表；
2. 修改 reward、action mask、IC、动作空间、训练/验证年份；
3. 使用 2014–2023 validation weather 来决定本任务 source policy；
4. 将 D222 三字段全空白日直接解释为 0 mm；
5. 将 NASA POWER precipitation 升级为正式日降水 source；
6. 下载新的远距离站点来“凑满”3653天，除非 008 已经下载并完成过筛选；
7. 修改 008/009/010/011 已冻结的 QA 门槛；
8. 为了得到完整序列而删除、裁剪或改写极端降水；
9. 处理 FQA；
10. 启动 fitting-weather 五变量拼接、CLI、WGEN、DSSAT、PPO。

### 1.2 正式时间范围

仅使用：

`2004-01-01` 至 `2013-12-31`

HLA fitting period = 3653 天。

2014–2023 不得进入 source decision。

---

## 2. 数据源优先级

本任务建立一条明确、可重复的 HLA RAIN source hierarchy。

### Priority 1：HLA 本地 / CERN D222 真实数值

若 D222 / 项目本地降水表在某日存在明确数值，则优先保留本地站点值。

要求：

- 只认可真实数值；
- 三字段全空白不得视为 0；
- D222 和项目旧表已确认来自同一站点观测数据链，不得把二者互相当作独立验证；
- 若两者同日数值一致，只记录 shared provenance，不重复计证据。

### Priority 2：NOAA GHCN `CHM00050756` HAILUN

若 Priority 1 无明确数值，则优先尝试 `CHM00050756`。

理由来自 011 已通过审计：

- 官方 NOAA GHCN-Daily；
- 距 HLA 约 5.38 km；
- 高差约 6 m；
- 0-day date alignment 最合理；
- overlap wet/dry agreement 85.13%；
- 无系统 ×10/÷10 量级错误；
- 空间代表性判定 `ACCEPTABLE`。

本任务允许把 011 对 50756 的“可接受 fallback”结论扩大到整个 HLA fitting period 的本地空白日，但必须继续遵守以下条件：

- 只用该日存在且 QFLAG 可接受的 `PRCP`；
- 缺测不得解释为 0；
- 保留 MFLAG/SFLAG；
- 不覆盖已有 HLA 本地真实值。

### Priority 3：008 已通过筛选的其他官方 GHCN-Daily 站

只有在：

- HLA 本地/D222 无值；
- `CHM00050756` 当日也无可用 PRCP；

时，才允许使用 008 已经筛选通过的其他官方 GHCN 站。

必须复用 008 已保存的：

- candidate station list；
- station ID；
- 经纬度；
- 距离；
- wet/dry agreement；
- CMA/NMIC source flag占比；
- quality flag 筛选；
- 原始 `.dly` 文件；
- daily candidate gapfill。

不得重新放宽站点筛选。

当同一天有多个通过筛选的候选站时：

> 使用距离 HLA 最近且该日有合格 PRCP 的站。

并记录候选排序和实际选择。

### Priority 4：不自动补

如果以上三层都没有可靠日值，则该日：

`RAIN_STATUS = UNRESOLVED`

不得：

- 填 0；
- 用 NASA 直接替换；
- 用插值；
- 用月平均；
- 用前后日；
- 用 WTH 历史值反推。

NASA POWER 只可作为独立参考列保留。

---

## 3. 原始 provenance 复核

开始前重新只读核对以下文件/产物：

1. CERN D222 HLA 原始文件；
2. 项目旧 `HLLCYCFQ降雨数据.xls`；
3. 011 的：
   - `accepted_target_window_fallback.csv`
   - `ghcn_2004_coverage.csv`
   - `date_shift_comparison.csv`
   - `final_gate.json`
4. 008 的：
   - `ghcn_daily_raw/`
   - GHCN station candidate audit
   - daily gapfill candidates
   - station metadata
   - source-audit final JSON
5. 009 的 D222 blank / overlap audit；
6. 010 的 HLA 2004 monthly evidence，仅作为背景，不作为日值 source。

记录所有关键输入：

- path
- SHA-256
- size
- mtime

如果关键缓存缺失或哈希异常，停止并报告，不重建一个不同逻辑版本来替代。

---

## 4. 构建完整 3653 天日期骨架

生成 HLA：

`2004-01-01` 至 `2013-12-31`

完整日历 3653 天。

字段至少包括：

- `site`
- `date`
- `year`
- `month`
- `day`
- `local_d222_rain_mm`
- `ghcn_50756_rain_mm`
- `ghcn_50756_qflag`
- `secondary_ghcn_station`
- `secondary_ghcn_rain_mm`
- `nasa_reference_rain_mm`
- `selected_rain_mm`
- `selected_source`
- `selected_station_id`
- `source_priority`
- `source_reason`
- `qc_status`
- `rain_status`

不得因为源文件行序不同而丢日期。

---

## 5. Source selection 逻辑

逐日执行：

### Step A
若 HLA D222 / 本地旧表有明确数值：

- 选本地值；
- `selected_source = HLA_LOCAL_D222_CHAIN`
- `source_priority = 1`

### Step B
否则检查 `CHM00050756`：

若当天 PRCP 可用且 QFLAG 合格：

- 选 50756；
- `selected_source = NOAA_GHCN_DAILY`
- `selected_station_id = CHM00050756`
- `source_priority = 2`

### Step C
否则检查 008 已通过筛选的其他 GHCN：

从最近到最远找当天第一个合格 PRCP：

- 选最近可用站；
- `selected_source = NOAA_GHCN_DAILY_SECONDARY`
- `selected_station_id = <actual station>`
- `source_priority = 3`

### Step D
否则：

- `selected_rain_mm = NA`
- `selected_source = NONE`
- `rain_status = UNRESOLVED`

所有选择必须 deterministic，可重复。

---

## 6. 不得重复使用“空白=0”假设

特别强调：

D222 三个降雨字段都为空时：

- 只表示本地日降雨观测未闭合；
- 不得依据“日期行存在”写 0；
- 不得依据旧 `.WTH` 里写了 0 就写 0；
- 不得依据旧表与 D222 同源就互相佐证。

如果 GHCN 值为 `0.0 mm` 且该日记录有效，则可以选为正式 dry day，因为这是 GHCN 的显式有效日值，不是从 blank 推断。

---

## 7. 整合后的覆盖统计

完成 source selection 后，分别报告：

### 7.1 全拟合期

- total days = 3653
- Priority 1 days
- Priority 2 days
- Priority 3 days
- unresolved days
- unresolved percentage

### 7.2 按年份

2004–2013 每年：

- total days
- local days
- 50756 days
- secondary GHCN days
- unresolved days
- annual selected precipitation（仅在该年完整时才称 annual total）
- wet-day count（仅完整年）
- max 1-day rain（仅完整年）

若年内 unresolved > 0：

- 不得称 selected annual precipitation 为完整年总量；
- 只能标记 `observed subtotal`。

### 7.3 按月份

重点列出：

- 2013 每月 unresolved count；
- unresolved 日期是否集中成连续区段；
- 各 unresolved 日期周边的 secondary station coverage。

---

## 8. 最终 unresolved 日期审计

生成：

`unresolved_dates_final.csv`

每个 unresolved 日期至少包含：

- date
- D222 status
- GHCN 50756 status
- 50756 QFLAG / missing reason
- 每个 008 已通过 secondary GHCN 的当日状态
- NASA reference
- nearest available non-approved station（只作信息，不升级）
- unresolved_reason

同时总结：

- exact unresolved count
- 是否全部在 2013
- earliest unresolved date
- latest unresolved date
- longest consecutive unresolved run
- monthly distribution

不要预设一定是 111 天，以实际重算为准。

---

## 9. 对 011 的结论做正式扩展，但不篡改旧记录

011 原结论：

`HLA_2004_GHCN_FALLBACK = ACCEPTED`

本任务如果确认 50756 在其他本地 blank 日也满足相同 QC contract，则允许新增：

`HLA_GHCN50756_GENERAL_FALLBACK = ACCEPTED`

含义：

> `CHM00050756` 可作为 HLA 2004–2013 fitting period 中“本地 HLA/D222 日降水缺测”的首选近邻官方 fallback，只要该日存在合格 GHCN PRCP。

不得修改或删除 011 原文件。

在新报告中说明这是：

> 后续 source-policy consolidation 对已通过审计站点的适用范围扩展，而不是重新解释 011。

---

## 10. RAIN provenance gate

### PASS

只有当 3653 天全部有逐日可信 source：

`unresolved_days = 0`

才能输出：

`HLA_RAIN_PROVENANCE = PASS`
`READY_TO_RESUME_010 = TRUE`

并生成：

`hla_rain_provenance_candidate_2004_2013.csv`

### PARTIAL / BLOCKED

若仍有任何 unresolved 日期：

`HLA_RAIN_PROVENANCE = PARTIAL`
`READY_TO_RESUME_010 = FALSE`

但必须区分：

- 已解决多少天；
- 最后真正剩多少天；
- 哪些年份/月份；
- 最小剩余数据需求。

不得因为只剩少量日期就自动插值或填零。

---

## 11. 若仍有 2013 缺口

如果最终 unresolved 全部或主要集中在 2013：

单独输出：

`results/hla_random_weather_8seed/012_rain_source_consolidation/2013_unresolved_focus.csv`

并回答：

1. 有多少天；
2. 哪些日期；
3. 是否连续成段；
4. 50756 为什么缺；
5. secondary GHCN 为什么也缺；
6. NASA 在这些日子的参考值；
7. 哪些日子 NASA=0；
8. 哪些日子 NASA>0；
9. 是否存在可进一步调查的官方邻站；
10. 下一步最小可行补源建议。

这里只做信息整理，不自动使用 NASA。

---

## 12. 输出目录

所有新产物放：

`results/hla_random_weather_8seed/012_rain_source_consolidation/`

至少生成：

- `input_provenance.json`
- `source_hierarchy.json`
- `daily_source_selection_2004_2013.csv`
- `coverage_summary_by_year.csv`
- `coverage_summary_by_month.csv`
- `unresolved_dates_final.csv`
- `2013_unresolved_focus.csv`（如适用）
- `hla_rain_provenance_candidate_2004_2013.csv`（仅 3653/3653 PASS 时）
- `final_gate.json`
- `findings.md`

---

## 13. 文档

生成：

`docs/hla_rain_source_consolidation_012.md`

必须明确写出：

1. 为什么 011 已证明 50756 可用；
2. 为什么本任务允许扩大 50756 fallback 范围；
3. D222/旧表为何不能互相当独立证据；
4. source hierarchy；
5. 各 source 实际贡献天数；
6. unresolved 最终数量；
7. 是否仍集中在 2013；
8. `HLA_RAIN_PROVENANCE`
9. `READY_TO_RESUME_010`
10. 如果仍 BLOCKED，最小下一步只需解决什么。

---

## 14. PPT 留档

生成：

`docs/hla_rain_source_consolidation_012.pptx`

建议 5 页：

1. 原问题与 011 已解决部分；
2. source hierarchy；
3. 2004–2013 source coverage；
4. 2013 unresolved 日期分布；
5. 最终 gate 与下一步。

PPT 不作为科学 gate；若无法安全生成，不阻断 md/CSV/JSON 主任务。

---

## 15. Git

1. 不修改其他任务；
2. 原始天气数据不 commit；
3. 可 commit：
   - prompt
   - audit/consolidation scripts
   - small CSV/JSON
   - md
   - PPT
4. 不自动混入其他未提交改动；
5. 完成后列出建议提交文件；
6. 未经用户明确确认不得 push。

建议 commit：

`hla: consolidate rainfall provenance across local and GHCN sources`

---

## 16. Machine-readable final gate

`final_gate.json` 至少包含：

```json
{
  "site": "HLA",
  "period": "2004-01-01/2013-12-31",
  "total_days": 3653,
  "local_d222_days": 0,
  "ghcn_50756_days": 0,
  "secondary_ghcn_days": 0,
  "unresolved_days": 0,
  "unresolved_years": [],
  "ghcn50756_general_fallback": "ACCEPTED|NOT_ACCEPTED",
  "hla_rain_provenance": "PASS|PARTIAL|FAIL",
  "ready_to_resume_010": false,
  "resume_point_if_pass": "010_PHASE_B_FITTING_WEATHER"
}
```

---

## 17. 停止条件

本任务只做到 HLA RAIN source consolidation。

即使：

`READY_TO_RESUME_010 = TRUE`

也不要执行：

- TMAX/TMIN/SRAD 拼接
- fitting weather
- CLI
- WGEN
- DSSAT runtime smoke
- PPO

后续应回到 `010_hla_wgen_random_weather_8seed_resume.md`：

从 `Phase B：构建 HLA 2004–2013 fitting weather` 继续。

FQA 始终不处理。
