# 011 HLA 2004 GHCN-50756 近邻逐日降水补源可接受性审计

## 0. 任务目标

前序 `010_hla_wgen_random_weather_8seed_resume.md` 已停止在 HLA Phase A：

- `HLA_RAIN_PROVENANCE = FAIL`
- `READY_FOR_HLA_WGEN = FALSE`
- 主要 blocker：CERN D222 的 HLA 2004-01-01 至 2004-08-31 连续 244 天降水字段全空白；
- 新下载的 NESDC 海伦 2000–2008 数据为月尺度，不能提供逐日 provenance；
- 但 NESDC 月数据证明 2004 年前 8 个月并非整体无雨，因此 D222 空白不能解释为 0 mm；
- 008/009 已缓存 NOAA GHCN-Daily 海伦站 `CHM00050756` 日降水候选，站点距 HLA 约 5.38 km，并覆盖 2004 年。

本任务只回答一个问题：

> **NOAA GHCN-Daily 海伦站 `CHM00050756` 是否可以作为 HLA 2004-01-01 至 2004-08-31 的近邻逐日降水补源？**

如果证据充分，则输出：

`HLA_2004_GHCN_FALLBACK = ACCEPTED`  
`READY_TO_RESUME_010 = TRUE`

如果证据不足，则输出：

`HLA_2004_GHCN_FALLBACK = REJECTED` 或 `UNRESOLVED`  
`READY_TO_RESUME_010 = FALSE`

本任务即使 PASS，也**不运行 WGEN、CLI、DSSAT、PPO**，只允许恢复 010 的后续 Phase B。

---

## 1. 冻结边界

### 1.1 禁止事项

不得：

1. 修改原始 D222、NESDC、GHCN、NASA、`.WTH` 或历史降水表；
2. 修改 reward、action mask、IC、动作空间、训练/验证年份；
3. 使用 2014–2023 validation weather 来决定 fallback 是否接受；
4. 为了通过门禁调整阈值、删除极端值或手工改雨量；
5. 把 NASA POWER precipitation 直接升级为正式补源；
6. 用远于当前已识别 GHCN 站的新站替换 `CHM00050756`，除非只是做附加对照且不改变主判断；
7. 运行 CLI/WGEN/DSSAT/PPO；
8. 处理 FQA；
9. 覆盖 008/009/010 已有审计文件。

### 1.2 正式审计范围

用于决定 GHCN fallback 的数据范围仅限 HLA fitting period：

`2004-01-01` 至 `2013-12-31`

其中：

- 目标补源窗口：`2004-01-01` 至 `2004-08-31`
- 直接重叠验证窗口优先使用：
  - `2004-09-01` 至 `2004-12-31`
  - `2005-01-01` 至 `2013-12-31`
- 2014–2023 不用于本任务。

---

## 2. 数据源

优先复用 008/009 已下载并缓存的官方 NOAA GHCN-Daily 数据，不重复下载。

主候选站：

- NOAA GHCN-Daily station ID：`CHM00050756`
- station name：`HAILUN`
- element：`PRCP`

若本地缓存不存在或哈希/原始文件不完整，允许仅从 NOAA/NCEI 官方 GHCN-Daily 源重新获取 `CHM00050756` 原始站点数据与 station metadata；不得从非官方镜像替代。

同时只读使用：

1. CERN D222 HLA 原始 Excel；
2. 项目原 `HLLCYCFQ降雨数据.xls`；
3. 010 中 NESDC HLA 2000–2008 月尺度数据；
4. 008/009 已缓存 NASA POWER precipitation 候选；
5. HLA 现有 `.WTH` 仅作历史实现参考，不作为独立真值。

---

## 3. GHCN 原始 provenance 与 QC

首先记录：

1. GHCN 原始文件路径；
2. SHA-256；
3. station metadata；
4. 经纬度、海拔；
5. HLA 实验站坐标；
6. 两者大圆距离；
7. `PRCP` 单位转换规则；
8. GHCN measurement / quality / source flag；
9. 缺测值编码；
10. 2004–2013 日覆盖率。

按 NOAA GHCN-Daily 官方格式解析：

- `PRCP` 原始值按 0.1 mm 转换为 mm；
- 缺测值排除；
- quality flag 非空的记录不得直接晋升；
- source/measurement flags 原样保留；
- 不要把缺测解释为 0。

输出：

`results/hla_random_weather_8seed/011_ghcn50756_fallback/source/ghcn_station_metadata.json`

---

## 4. 日期链和 2004 覆盖

检查 `CHM00050756`：

- 2004 是否 366 天日历完整；
- 2004-01-01 至 2004-08-31 是否每个日期都有可用 `PRCP`；
- 是否有 duplicate；
- 是否有 QC-flagged precipitation；
- 是否有 missing PRCP；
- 是否存在负值；
- 年/月最大值；
- wet-day count；
- 2004 1–8 月累计；
- 2004 全年累计。

如果目标窗口仍有不可解释缺日，则不能形成完整 fallback。

输出：

`ghcn_2004_coverage.csv`

---

## 5. 日界 / 日期标签核验

必须检验 GHCN 与 D222/项目旧降水的日期标签是否同日。

在可比较日期上分别做：

- GHCN date shift = -1 day
- shift = 0 day
- shift = +1 day

比较对象优先：

1. D222 `20-20合计(mm)` 的实际非空降雨日；
2. 项目旧 `HLLCYCFQ降雨数据.xls` 的实际数值日。

分别报告：

- comparable days；
- wet/dry agreement；
- event hit rate；
- false wet / false dry；
- MAE；
- RMSE；
- cumulative difference；
- Spearman/Pearson correlation（样本足够时）；
- 最大事件日期偏移。

冻结原则：

- 不允许为了取得更好数值静默移动日期；
- 若 ±1 日明显优于 0 日，必须判定日界存在歧义并 BLOCK；
- 只有 0-day 为最合理或至少不存在系统偏移时，才允许继续。

输出：

`date_shift_comparison.csv`

---

## 6. 重叠期事件一致性审计

### 6.1 冻结最低事件门槛

沿用 008 已使用的降水事件门槛：

> wet/dry agreement 至少 `80%`

该门槛用于判定近邻站是否具有足够事件代表性。

但 80% 不是唯一 PASS 条件，还必须满足：

- 不存在系统性日界偏移；
- 季节性累计没有明显失真；
- 极端事件数量级不表现为系统性 ×10 / ÷10；
- 站点距离和地形差异可接受；
- 目标 2004 窗口覆盖完整。

### 6.2 多尺度比较

对 `2004-09-01` 至 `2013-12-31` 中 D222/旧表有真实值的重叠日，报告：

#### 日尺度
- wet/dry agreement
- MAE
- RMSE
- correlation
- event detection

#### 月尺度
每月：
- GHCN cumulative rain
- D222/旧表 cumulative rain
- ratio
- absolute difference
- wet-day count difference

#### 年尺度
2005–2013：
- annual total
- annual wet days
- annual max 1-day rain
- total ratio

不要把 D222 三字段全空白日当成 dry day参与 wet/dry truth。

---

## 7. 2004 年独立三角核验

目标是判断 2004-01-01 至 2004-08-31 的 GHCN 日序列是否在独立证据上合理。

### 7.1 与 NASA POWER 对照

NASA 仅作为独立外部参考，不升级为正式 source。

比较 2004：

- monthly cumulative precipitation；
- wet-day count；
- major event timing；
- 1–8 月 total；
- 全年 total。

### 7.2 与 NESDC 月尺度数据对照

010 已证明 NESDC 产品只能作为月尺度证据。

仅使用其能解释的月字段，不擅自解释语义异常字段。

重点：

- 2004 1–9 月逐月数值；
- GHCN 月累计；
- D222 月累计（有值月份）；
- NASA 月累计。

特别说明：

- NESDC 2004-09 与 D222/GHCN/NASA 存在冲突；
- NESDC 原始“最高”字段 55/93 行大于“合计”，语义未闭合；
- 因此 NESDC 不能作为日尺度或唯一真值；
- 它只能用于证明 D222 前 8 个月全空白并非可靠的“无雨”解释，以及提供有限月尺度参照。

输出：

`hla_2004_multisource_monthly_comparison.csv`

---

## 8. 空间代表性审计

记录：

- HLA 实验站坐标；
- GHCN 50756 坐标；
- 距离；
- 高程差；
- 若可从已有正式 metadata 获得站点类型/位置说明，记录但不猜测。

判断：

`SPATIAL_REPRESENTATIVENESS = ACCEPTABLE / QUESTIONABLE / FAIL`

考虑：

1. 距离约 5 km 是否经 metadata 复核；
2. 是否属于同一海伦区域；
3. 是否存在明显高程/地形差；
4. 重叠期降雨事件与月/年累计是否支持其代表 HLA。

不得只凭“5.38 km 很近”自动 PASS。

---

## 9. 极端降水审计

对 2004–2013 GHCN：

- ≥25 mm
- ≥50 mm
- ≥100 mm

列出：

- date
- GHCN rain
- D222/old-table rain（若存在）
- NASA rain
- QC flag
- source flag

检查：

- 是否有明显单位错误；
- 是否存在与 HLA 原记录完全相反的极端事件；
- 是否有异常集中于单一年份；
- 2004 fallback 中是否包含孤立的可疑巨大值。

不因为极端值与 NASA 不同就自动删除。

---

## 10. Fallback 接受规则

### 10.1 ACCEPTED

只有以下全部成立时，才输出：

`HLA_2004_GHCN_FALLBACK = ACCEPTED`

条件：

1. `CHM00050756` provenance 清晰，官方 NOAA GHCN-Daily；
2. 目标窗口 2004-01-01 至 2004-08-31 有完整可用逐日 PRCP；
3. 无不可接受 QC flags；
4. 0-day 日期口径最合理，不存在系统 ±1 日偏移；
5. 与 HLA D222/旧表真实观测重叠的 wet/dry agreement ≥80%；
6. 月/年累计不存在无法解释的系统性严重偏差；
7. 空间代表性 `ACCEPTABLE`；
8. 2004 的月尺度与 NASA/NESDC 证据总体不矛盾到足以推翻 GHCN；
9. 未发现单位、重复、日期或极端值错误。

若 ACCEPTED，正式 source policy 必须是：

> **只用 GHCN `CHM00050756` 补 HLA 2004-01-01 至 2004-08-31 的 D222 缺测段。**

不得顺势替换：

- 2004-09 以后已有可信 D222/旧表观测；
- 2005–2013 的现有本地有效观测。

每个 fallback 日必须记录：

`site,date,rain_mm,source_station,source_file,source_reason,qc_flag,distance_km`

`source_reason` 固定说明：

`D222_HLA_DAILY_PRECIP_MISSING_2004_01_08; NEARBY_OFFICIAL_GHCN_FALLBACK_ACCEPTED_BY_OVERLAP_AUDIT`

### 10.2 UNRESOLVED / REJECTED

任一关键条件不满足：

`HLA_2004_GHCN_FALLBACK = UNRESOLVED` 或 `REJECTED`

并：

`READY_TO_RESUME_010 = FALSE`

必须给出最小恢复条件，不得降低门槛。

---

## 11. 若 PASS：生成 HLA RAIN provenance candidate

仅在 ACCEPTED 后生成：

`results/hla_random_weather_8seed/011_ghcn50756_fallback/hla_rain_provenance_candidate_2004_2013.csv`

要求：

- 2004-01-01 至 2004-08-31：accepted GHCN fallback；
- 其余日期：继续采用前序审计已认可的 HLA 本地/D222 source policy；
- 不修改原始文件；
- 每日带完整 provenance；
- 3653 天；
- no duplicates；
- no missing；
- RAIN >= 0。

然后仅执行 RAIN-level QC，不拼 TMAX/TMIN/SRAD，不生成 fitting weather。

输出：

`HLA_RAIN_PROVENANCE = PASS`

以及：

`READY_TO_RESUME_010 = TRUE`

---

## 12. 输出目录

所有新产物保存：

`results/hla_random_weather_8seed/011_ghcn50756_fallback/`

至少包括：

- `source/ghcn_station_metadata.json`
- `ghcn_2004_coverage.csv`
- `date_shift_comparison.csv`
- `overlap_daily_metrics.json`
- `overlap_monthly_comparison.csv`
- `overlap_annual_comparison.csv`
- `hla_2004_multisource_monthly_comparison.csv`
- `extreme_rain_audit.csv`
- `spatial_representativeness.json`
- `hla_rain_provenance_candidate_2004_2013.csv`（仅 PASS）
- `final_gate.json`
- `findings.md`

文档：

`docs/hla_ghcn50756_rain_fallback_audit_011.md`

如果 PASS，在 `docs/hla_random_weather_8seed_010_report.md` 追加版本化 supplement，说明 010 Phase A blocker 被 011 后续证据解除；不得删除 010 原 FAIL 记录。

---

## 13. PPT / 任务记录

生成简洁实验留档：

`docs/hla_ghcn50756_rain_fallback_audit_011.pptx`

内容只需 4–6 页：

1. 为什么需要 GHCN fallback；
2. 站点位置/距离与数据源；
3. overlap 事件与日期口径 QA；
4. 2004 多源月尺度比较；
5. fallback gate；
6. 是否可恢复 010。

PPT 不作为科学 gate；若生成工具不可用，不得因此阻断审计，md/CSV/JSON 为正式记录。

---

## 14. Git

1. 不修改其他研究任务；
2. 原始 GHCN/NESDC/D222 数据默认不 commit；
3. 可 commit 小型脚本、CSV/JSON、md、PPT；
4. 完成后列出建议 commit 文件；
5. 未获用户明确确认前不得 push；
6. 不因本任务自动提交历史工作区其他改动。

建议 commit message：

`hla: audit GHCN 50756 fallback for 2004 rainfall`

---

## 15. 最终 machine-readable 状态

`final_gate.json` 至少包含：

```json
{
  "site": "HLA",
  "candidate_station": "CHM00050756",
  "target_gap": "2004-01-01/2004-08-31",
  "ghcn_target_window_complete": false,
  "date_alignment": "0|-1|+1|AMBIGUOUS",
  "wet_dry_agreement": null,
  "spatial_representativeness": "ACCEPTABLE|QUESTIONABLE|FAIL",
  "hla_2004_ghcn_fallback": "ACCEPTED|UNRESOLVED|REJECTED",
  "hla_rain_provenance": "PASS|FAIL",
  "ready_to_resume_010": false,
  "resume_point_if_pass": "010_PHASE_B_FITTING_WEATHER"
}
```

---

## 16. 停止条件

本任务只到 HLA RAIN fallback gate。

如果：

`READY_TO_RESUME_010 = TRUE`

也不要在 011 中继续：

- TMAX/TMIN/SRAD 拼接
- fitting weather
- CLI
- WGEN
- DSSAT
- PPO

下一步应重新进入 010，并从：

`Phase B：构建 HLA 2004–2013 fitting weather`

继续。

FQA 始终不处理。
