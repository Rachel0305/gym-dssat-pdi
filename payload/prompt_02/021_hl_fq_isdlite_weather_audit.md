# 021 HLA / FQA 2013 ISD-Lite 降水来源审计与缺口恢复评估

## 0. 任务目标

当前项目同时存在多条天气增强支线，因此本任务编号固定为：

`021`

用户已经下载 **2013 年中国区域 ISD-Lite 数据包及数据说明文件**，现有文件统一位于：

`C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi\data\external\cma_daily_weather\raw`

> 注意：该目录名称为历史命名。根据数据说明，当前数据实际来源为 NOAA/NCDC ISD-Lite，并非 CMA 日值产品。不得因为目录名中含 `cma_daily_weather` 就把数据写成 CMA 日值资料。

本任务目标：

1. 使用现有 2013 ISD-Lite 数据包，核查 HLA（海伦）是否存在同站 2013 降水观测，并评估其能否恢复 HLA 当前剩余的 111 个 2013 降水缺口；
2. 在同一 2013 数据包中搜索 FQA（封丘）本地或附近 ISD-Lite 站点，评估其是否能够为 FQA 2013 降水提供独立/补充证据；
3. 对 HLA 和 FQA 分别给出 **2013 ISD-Lite 可用性结论**；
4. 不把“2013 某些缺口得到恢复”自动等同于“整个站点已经具备 WGEN 条件”。

本任务只进行：

- 数据结构识别；
- 站点搜索；
- 降水重建；
- overlap QA；
- 缺口恢复评估；
- provenance 判断。

禁止运行：

- fitting weather；
- CLI；
- WGEN；
- DSSAT；
- PPO。

---

# 1. 原始数据位置与只读原则

直接读取：

`C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi\data\external\cma_daily_weather\raw`

禁止：

1. 移动原始数据；
2. 复制大型压缩包到其他目录；
3. 重命名原始压缩包；
4. 修改原始说明文件；
5. 解压后覆盖原文件；
6. 在项目中制造第二份 1GB 级原始数据副本。

允许：

- 只读查看压缩包目录；
- 在临时目录或流式方式读取单个站点文件；
- 将需要审计的小型提取结果写入 `results/`。

首先记录：

- 原始压缩包文件名；
- 数据说明文件名；
- 文件大小；
- SHA-256；
- 修改时间；
- 数据来源说明。

输出：

`results/hl_fq_isdlite_021/input_provenance.json`

---

# 2. 数据身份与格式确认

优先读取已有说明文件，例如：

- `_数据说明.docx`
- `isd-lite-format.txt`
- `isd-history.txt`
- `isd-history.csv`
- `country-list.txt`
- 站点表 PDF
- 其他 README / problems 文档

确认并在报告中明确：

1. 数据实际来源是否为 NOAA/NCDC ISD-Lite；
2. 是否为 2013 中国区域按年打包；
3. station ID 规则；
4. 时间基准是否为 GMT/UTC；
5. 每条记录的时间分辨率；
6. 降水字段位置；
7. 1 h precipitation 定义；
8. 6 h precipitation 定义；
9. scaling factor；
10. missing value；
11. trace precipitation 编码。

不得把 ISD-Lite 描述为 CMA 日值数据。

生成：

`docs/hl_fq_isdlite_data_format_021.md`

---

# 3. HLA：海伦 50756 / 507560 站点身份核查

搜索：

- `507560`
- `50756`
- `HAILUN`

必须确认：

- USAF / station id；
- station name；
- country；
- latitude；
- longitude；
- elevation；
- 2013 station file 是否存在。

将其与项目已有：

- HLA station metadata；
- GHCN `CHM00050756`；
- 014 中 NOAA ISD `507560-99999`

进行身份核对。

输出：

`results/hl_fq_isdlite_021/hla_station_identity.json`

若站点身份不能闭合：

`HLA_ISDLITE_STATION_IDENTITY = FAIL`

则 HLA 分支停止，不得补值。

---

# 4. FQA：站点发现（重点）

不要预设 ISD-Lite 数据包中存在封丘本站。

首先从项目已有配置或天气元数据读取 FQA 的正式：

- latitude；
- longitude；
- elevation（若有）。

禁止凭记忆硬编码坐标。

然后在 `isd-history.csv` 和 2013 压缩包中搜索：

- `FENGQIU`
- `FENG QIU`
- `FENGCHIU`
- `封丘`

若没有 exact-name station：

从所有 **2013 实际存在文件的中国 ISD-Lite 站** 中计算到 FQA 的大圆距离，并排序。

至少输出最近 20 个候选，重点标记：

- ≤25 km
- 25–50 km
- 50–100 km
- 100–200 km
- >200 km

不得只凭城市名称人工猜站。

输出：

`results/hl_fq_isdlite_021/fqa_station_candidates.csv`

字段至少：

- station_id
- station_name
- country
- latitude
- longitude
- elevation_m
- distance_to_FQA_km
- 2013_file_present
- raw_2013_record_count
- candidate_priority
- notes

---

# 5. ISD-Lite 降水解析原则

根据官方/随包说明解析固定字段。

重点识别：

- 1 h liquid precipitation；
- 6 h liquid precipitation。

但不得简单：

`daily_rain = 所有1h + 所有6h`

因为 1 h 和 6 h 时间窗可能重叠。

必须实现可审计的时间窗方法。

对每条降水观测保存：

- station_id
- observation_datetime_utc
- observation_datetime_local
- accumulation_hours
- rain_mm
- trace_flag
- missing_flag
- source_field
- raw_line_number

时区：

`Asia/Shanghai = UTC+08:00`

生成：

`results/hl_fq_isdlite_021/precip_occurrences_2013.csv`

---

# 6. 日降水重建规则

目标日界：

`00:00–24:00 Asia/Shanghai`

原则：

1. 优先使用能够形成无重叠、可解释的累计区间；
2. 1h 与 6h 数据若覆盖同一时段，不得重复求和；
3. 缺测 `-9999` 不得当作 0；
4. trace (`-1`) 不得擅自赋任意正毫米值；
5. 跨本地午夜的累计区间不得整段硬塞进单一自然日；
6. 如果一天无法唯一形成可信日总量，则保持 unresolved；
7. 不为了增加覆盖率而放宽规则。

日状态至少：

- `VALID_COMPLETE_DAY`
- `VALID_DRY_DAY`
- `INCOMPLETE_COVERAGE`
- `AMBIGUOUS_OVERLAP`
- `TRACE_ONLY`
- `NO_PRECIP_RECORD`
- `OTHER_UNRESOLVED`

分别生成：

`results/hl_fq_isdlite_021/hla_isdlite_daily_2013.csv`

以及每个进入正式 FQA QA 的候选：

`results/hl_fq_isdlite_021/fqa_<station_id>_daily_2013.csv`

---

# 7. HLA overlap QA

HLA 当前正式背景：

- 012/013 已将 2004–2013 RAIN 来源闭合到 3542/3653 天；
- 014 后仍有 **111 个 unresolved 日期**，全部在 2013；
- 014 原始 ISD AA1–AA4 路线恢复 0 天；
- 当前 2013 已选降水 subtotal 为 1149.8 mm，sanity = `SUSPICIOUS`。

优先读取最新缺口：

`results/hla_random_weather_8seed/014_isd50756_recovery/unresolved_dates_after_014.csv`

若该文件不存在，才回退到：

`results/hla_random_weather_8seed/013_secondary_ghcn_reaudit/unresolved_dates_after_013.csv`

### 7.1 与 GHCN 50756 比较

在 GHCN `CHM00050756` 2013 有有效 PRCP 的日期上比较：

- ISD-Lite reconstructed daily；
- GHCN daily PRCP。

计算：

- comparable days；
- wet/dry agreement；
- MAE；
- RMSE；
- Pearson；
- Spearman；
- cumulative difference；
- major-event agreement。

### 7.2 与 HLA/D222 比较

仅使用 D222 **明确数值日**。

D222 blank 不得当 0。

计算同样指标。

### 7.3 重点日期

必须核查至少：

- `2013-07-30`
- `2013-08-09`
- `2013-08-12`
- `2013-07-21`
- `2013-08-21`

尤其比较当前 HLA/D222 大雨与 ISD-Lite / GHCN 的量级。

---

# 8. HLA 111 天恢复评估

逐日检查 014 后的 111 个 unresolved 日期。

输出：

`results/hl_fq_isdlite_021/hla_recovery_on_111_days.csv`

字段至少：

- date
- previous_status
- isdlite_status
- isdlite_rain_mm
- interval_coverage
- recovery_decision
- reason

统计：

- starting unresolved = 111
- ISD-Lite valid reconstructed days
- recovered days
- remaining unresolved days

如果 ISD-Lite 只恢复一部分：

允许保留已通过的日期，但：

`HLA_RAIN_PROVENANCE = PARTIAL`

直到 3653 天全部闭合。

---

# 9. FQA overlap QA

## 9.1 重要 provenance 边界

FQA 当前问题不能简化成“只解决 2013 缺口即可进入 WGEN”。

已知：

- CERN D222 与项目旧 `HLLCYCFQ降雨数据.xls` 属于同一站点观测数据链；
- 二者不能互相作为独立验证；
- FQA 2011–2013 存在异常高降水量问题；
- 2013 缺口只是其中一部分问题；
- 本任务只有 2013 ISD-Lite 数据，因此最多只能为 **2013** 提供新证据；
- 本任务不能独立解决 2011/2012 provenance。

因此：

即使 FQA 2013 缺口全部恢复，也不得自动输出：

`FQA_WEATHER_READY_FOR_WGEN = TRUE`

除非前序所有 blocker 都已经被其他证据解除。

## 9.2 候选站比较

对距离合理、2013 数据存在的 FQA 候选站：

与 FQA/D222 2013 **明确数值日**比较：

- wet/dry agreement；
- hit rate；
- false wet；
- false dry；
- MAE；
- RMSE；
- correlation；
- cumulative difference；
- date shift -1/0/+1。

不得把 D222 blank 当 0。

### 9.3 空间代表性

记录：

- distance_to_FQA；
- elevation difference；
- station identity；
- overlap strength。

若候选站距离很远，则即使数值可用，也只能作为 reference，不得直接成为 fallback。

---

# 10. FQA 2013 缺口恢复评估

从前序 008/009 或当前项目机器结果中自动读取 FQA 2013 真正 unresolved 日期。

不要硬编码“157”作为事实，除非前序正式 artifact 确认当前仍是 157 天。

输出：

`results/hl_fq_isdlite_021/fqa_recovery_on_2013_gaps.csv`

字段：

- date
- previous_status
- candidate_station
- distance_km
- isdlite_status
- isdlite_rain_mm
- recovery_decision
- reason

必须区分：

- `RECOVERABLE_BY_ACCEPTED_STATION`
- `REFERENCE_ONLY`
- `UNRESOLVED`

---

# 11. FQA 2013 极端降水独立检查

ISD-Lite 2013 可以用于检查 FQA 2013 的异常量级，但不能证明 2011/2012。

至少比较：

- D222 2013 observed precipitation；
- 最近合理 ISD-Lite 站 2013；
- GHCN/NASA 已有参考（只读）；
- major rainfall events。

如果量级明显矛盾：

`FQA_2013_RAIN_SANITY = SUSPICIOUS`

不得擅自修改 D222。

如果量级相符：

只能写：

`2013 independent/auxiliary evidence supports plausibility`

不得外推为：

`2011–2013 all validated`

---

# 12. 数据来源关系说明

必须明确：

- ISD-Lite 来自 NOAA/NCDC ISD；
- GHCN-Daily 也是 NOAA 产品；
- 如果二者使用同一国家气象站/GTS 观测链，不能描述为完全独立的两套物理观测；
- HLA/FQA 的 CERN D222 是生态站观测链；
- 对 same-station NOAA 产品，主要作用是派生产品交叉核查/缺测恢复，而不是“两个完全独立站点互证”。

---

# 13. 最终状态

分别给出：

### HLA

- `HLA_ISDLITE_STATION_IDENTITY = PASS/FAIL`
- `HLA_ISDLITE_2013_STATUS = ACCEPTED/PARTIAL/NOT_ACCEPTED`
- `HLA_ISDLITE_RECOVERED_DAYS = n`
- `HLA_REMAINING_UNRESOLVED_DAYS = n`
- `HLA_2013_CLIMATE_SANITY = PASS/SUSPICIOUS/FAIL/NOT_COMPLETE`
- `HLA_RAIN_PROVENANCE = PASS/PARTIAL/FAIL`
- `HLA_READY_TO_RESUME_010 = TRUE/FALSE`

### FQA

- `FQA_EXACT_ISDLITE_STATION_FOUND = TRUE/FALSE`
- `FQA_BEST_ISDLITE_CANDIDATE = <station_id or NONE>`
- `FQA_ISDLITE_2013_STATUS = ACCEPTED/PARTIAL/REFERENCE_ONLY/NOT_ACCEPTED`
- `FQA_2013_RECOVERED_DAYS = n`
- `FQA_2013_RAIN_SANITY = PASS/SUSPICIOUS/FAIL/NOT_COMPLETE`
- `FQA_OVERALL_RAIN_PROVENANCE = PASS/PARTIAL/FAIL`
- `FQA_WEATHER_READY_FOR_WGEN = TRUE/FALSE`

其中：

`FQA_WEATHER_READY_FOR_WGEN` 必须考虑 2011–2013 全部既有 blocker，不能仅凭本任务 2013 结果放行。

---

# 14. 输出目录

所有新结果：

`results/hl_fq_isdlite_021/`

至少生成：

- `input_provenance.json`
- `dataset_identity.json`
- `hla_station_identity.json`
- `fqa_station_candidates.csv`
- `precip_occurrences_2013.csv`
- `hla_isdlite_daily_2013.csv`
- `hla_vs_ghcn_qa.csv`
- `hla_vs_d222_qa.csv`
- `hla_recovery_on_111_days.csv`
- `fqa_candidate_overlap_qa.csv`
- `fqa_candidate_spatial_qa.csv`
- `fqa_recovery_on_2013_gaps.csv`
- `gap_recovery_summary.csv`
- `final_gate.json`
- `findings.md`

---

# 15. 中文报告

生成：

`docs/hl_fq_isdlite_weather_audit_021.md`

必须回答：

1. 数据到底是什么来源；
2. HLA 507560 是否存在；
3. ISD-Lite 是否真的比 014 原始 ISD 更容易形成合法日雨量；
4. HLA 111 天恢复多少；
5. HLA 2013 高降水是否得到支持；
6. FQA 是否存在 exact station；
7. 最近 FQA ISD-Lite 站是谁、距离多少；
8. FQA 2013 overlap 是否通过；
9. FQA 2013 缺口恢复多少；
10. ISD-Lite 是否改变 FQA 2013 极端雨量判断；
11. 为什么 2013 结果不能自动解决 FQA 2011/2012；
12. HLA/FQA 是否可进入下一步天气增强。

---

# 16. Machine-readable final gate

`final_gate.json` 至少：

```json
{
  "task": "021",
  "dataset": "NOAA_ISD_LITE_CHINA_2013",
  "HLA": {
    "station_identity": "",
    "starting_unresolved_days": 111,
    "recovered_days": 0,
    "remaining_unresolved_days": 111,
    "isdlite_2013_status": "",
    "rain_provenance": "",
    "ready_to_resume_010": false
  },
  "FQA": {
    "exact_station_found": false,
    "best_candidate_station": "",
    "best_candidate_distance_km": null,
    "isdlite_2013_status": "",
    "recovered_2013_gap_days": 0,
    "rain_2013_sanity": "",
    "overall_rain_provenance": "",
    "weather_ready_for_wgen": false
  },
  "wgen_dssat_ppo_executed": false
}
```

---

# 17. Git

不要提交：

- 原始 2013 大压缩包；
- 大型解压文件；
- 原始说明文件副本。

可提交：

- 021 prompt；
- 审计脚本；
- 小型提取 CSV/JSON；
- 中文报告。

未经用户明确确认不得 push。

建议 commit：

`weather: audit 2013 ISD-Lite rainfall for HLA and FQA`

---

# 18. 停止条件

本任务只做到：

> HLA/FQA 2013 ISD-Lite 降水来源审计与缺口恢复评估

即使 HLA 得到：

`HLA_READY_TO_RESUME_010 = TRUE`

也不要运行：

- fitting weather；
- CLI；
- WGEN；
- DSSAT；
- PPO。

FQA 若仍有 2011/2012 provenance blocker，也必须继续保持：

`FQA_WEATHER_READY_FOR_WGEN = FALSE`
