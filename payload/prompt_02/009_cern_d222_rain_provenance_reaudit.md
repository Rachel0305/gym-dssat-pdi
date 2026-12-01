# 009 CERN D222 降水来源恢复审计：HLA / FQA WGEN 前置门禁

## 任务背景

`008_hl_fq_wgen_random_weather_8seed.md` 已执行到天气来源门禁，并因 HLA/FQA 2013 年降水 provenance 不完整而停止：

- HLA：仍有 111 个 2013 年 RAIN 日期无可核实来源；
- FQA：仍有 157 个 2013 年 RAIN 日期无可核实来源；
- 因此 `BLOCKED_BY_DATA_PROVENANCE`，尚未生成 fitting weather、CLI、WGEN weather pool，也未启动 PPO。

现在新增了从 CERN / 国家生态科学数据中心下载的原始 D222 数据：

- 数据资源：`人工大气观测降雨蒸发能见度日值`
- 代码：`D222`
- 官方元数据页面：`https://www.cnern.org.cn/data/meta?id=17043`
- 官方元数据说明：覆盖 1998–2023，包含封丘站、海伦站等；降水为每次降雨时测量、每日 2 次、雨量筒测量；共享方式为完全共享。
- 用户下载文件同时包含封丘站和海伦站 1998–2023 数据。

原始 Excel 必须放在：

`data/external/cern_d222/raw/excel.xls`

该文件视为只读原始证据，不得编辑、另存、覆盖或手工填值。开始任务前记录文件 SHA-256。

---

## 1. 任务目标

本任务只做 **CERN D222 降水来源恢复审计**，回答以下问题：

1. D222 中 HLA/FQA 拟合期日期是否完整、无重复、站点和字段是否正确；
2. 降水字段中的空白是否有充分证据解释为“该时段/该日无降水（0 mm）”，而不是缺测；
3. `20-8时降水量(mm)`、`8-20时降水量(mm)` 与 `20-20合计(mm)` 是否内部闭合；
4. D222 与项目原有站点降水记录是否采用一致或可解释的日界/日期口径；
5. FQA 2011–2013 的高累计降水与极端日是否为真实观测、日期错位、单位问题或数据异常；
6. HLA 2004 低累计降水是否存在记录不完整风险；
7. D222 是否足以解除 `008` 的 `BLOCKED_BY_DATA_PROVENANCE`；
8. 若来源门禁通过，明确给出 `READY_TO_RESUME_008`；若不通过，给出精确阻断原因和仍需的数据。

**本任务不运行 WGEN、DSSAT smoke 或 PPO。**
即使本任务 PASS，也在 fitting-weather/source gate 处停止，等待后续继续 `008`。

---

## 2. 冻结边界

### 2.1 禁止事项

不得：

1. 修改 `data/external/cern_d222/raw/excel.xls`；
2. 修改原 `HLLCYCFQ降雨数据.xls`、历史 `.WTH` 或其他原始气象文件；
3. 为了通过门禁而主观把未知值改成 0；
4. 使用 2014–2023 数据参与 WGEN fitting、偏差校正、阈值选择或参数调整；
5. 修改 reward、action mask、动作空间、IC、训练/验证年份；
6. 运行 WGEN、DSSAT、PPO；
7. 重跑 HL/FQ historical-weather baseline；
8. 下载新的外部气象源，除非只是访问已有官方元数据页面用于核实 D222 字段语义；不得用新下载数据替换 D222；
9. 覆盖 `008` 已有审计证据，所有新产物必须版本化保存。

### 2.2 允许使用的数据范围

D222 文件虽然覆盖 1998–2023，但本任务用于 fitting/source audit 的正式时间范围严格限定为：

- HLA：`2004-01-01` 至 `2013-12-31`
- FQA：`2005-01-01` 至 `2013-12-31`

2014–2023 只能用于确认文件总体结构、站点存在性或元数据范围，**不得进入拟合统计或决定门槛**。

---

## 3. 原始文件与 provenance 核验

首先检查：

1. `data/external/cern_d222/raw/excel.xls` 是否存在；
2. 记录 SHA-256、文件大小、mtime；
3. 记录工作表名、原始字段名、记录数；
4. 确认包含：
   - 封丘站 / FQA；
   - 海伦站 / HLA；
5. 记录站点在文件中的原始名称和代码字段，不根据猜测自行改名；
6. 保存官方 D222 元数据页面的关键说明和访问日期；
7. 不把本 prompt 中关于 D222 的描述当作最终证据，必须用实际 Excel + 官方元数据相互核对。

输出：

`results/hl_fq_random_weather_8seed/source_audit/cern_d222_reaudit/raw_file_metadata.json`

---

## 4. 日期链重建

不要相信 Excel 原始行序。

用原始年、月、日字段重建标准 `YYYY-MM-DD`，然后按站点、日期排序。

分别检查 HLA 和 FQA：

- 日期最小值、最大值；
- 拟合期应有日数；
- 实际日数；
- duplicate date；
- missing date；
- leap day；
- 同一天多条记录；
- 年/月/日非法值；
- 文件原始行序是否与日期排序一致。

冻结期预期：

- HLA 2004–2013：3,653 天；
- FQA 2005–2013：3,287 天。

若拟合期存在无法解释的日期缺口或重复，直接判定：

`D222_DATE_CHAIN = FAIL`

并停止把 D222 晋升为正式 RAIN 源。

---

## 5. 降水字段内部闭合审计

重点核对原 Excel 中实际存在的降水字段，尤其：

- `20-8时降水量(mm)`
- `8-20时降水量(mm)`
- `20-20合计(mm)`
- `8-8时降水量(mm)`（若存在）

不得仅凭字段名假定语义，先读取 Excel 和官方元数据。

至少完成以下统计：

### 5.1 半日值与 20-20 合计闭合

对两个半日值都为数值的日期：

`20-20合计 == 20-8 + 8-20`

报告：

- 可核对天数；
- exact match 数；
- 容差内 match 数；
- mismatch 数；
- 最大绝对误差。

### 5.2 单侧有雨、另一侧空白

分别检查：

- `20-8` 有值、`8-20` 空白；
- `20-8` 空白、`8-20` 有值。

若 `20-20合计` 等于已记录半日值，记录为支持“另一半日空白按 0 参与日合计”的证据。

### 5.3 三字段同时空白

统计每站每年：

- 两个半日字段都空白且 `20-20合计` 空白的天数；
- 两个半日字段都空白但 `20-20合计` 有值的天数；
- 至少一个半日字段有值但 `20-20合计` 空白的天数。

**不得因为三字段都空白就直接宣布 0 mm。**

只有在以下证据共同支持时，才允许将 D222 “全空白降水日”解释为候选 dry day：

1. 拟合期每日日期行完整存在；
2. 官方元数据明确降水按降雨事件/每日 2 次观测；
3. 半日值与合计字段的内部行为持续支持空白半日按 0 参与总量；
4. 与项目原有站点降水记录的 overlap/date-boundary 审计不出现系统冲突；
5. 没有独立证据表明这些空白代表缺测或停测。

将这一结论明确标成：

- `BLANK_SEMANTICS = DRY_DAY_SUPPORTED`
- `BLANK_SEMANTICS = MISSING_OR_AMBIGUOUS`
- `BLANK_SEMANTICS = MIXED`

不得使用模糊描述。

---

## 6. 与项目原有降水记录做 overlap 审计

读取项目原有：

`HLLCYCFQ降雨数据.xls`

以及 `008` 已保存的 source-audit 中间表、GHCN/NASA 候选表和现有 `.WTH`，但只用于审计，不覆盖原文件。

### 6.1 日期对齐

对 HLA/FQA 拟合期做：

- same-day comparison；
- D222 相对原记录 `-1 day` comparison；
- D222 相对原记录 `+1 day` comparison。

目的是判断 `20-20` 日界是否导致日期标签整体偏移。

必须报告：

- 每种 shift 下可比较日数；
- wet/dry agreement；
- 双方均为数值时 MAE/RMSE；
- 累计降水差；
- 哪一种日期口径最符合原站点记录。

不要事后挑最有利的 shift 后静默采用；必须把 0/-1/+1 三种结果同时保存。

### 6.2 原始非空观测优先核对

对原 `HLLCYCFQ降雨数据.xls` 明确有数值的日期，逐日核对 D222。

若出现大量系统冲突，不能因为 D222 是同站数据就自动覆盖。

若高度一致，则记录 D222 很可能与现有站点雨量属于同一站点/同一观测体系或至少高度兼容，但除非本地 provenance 文件明确证明，不得声称二者完全同源。

---

## 7. FQA 2011–2013 高降水专项审计

此前人工检查发现 FQA D222 的 `20-20合计` 年累计可能约为：

- 2011：约 1,614 mm
- 2012：约 1,378 mm
- 2013：约 1,144 mm

这些数字必须由 Codex从原文件重新计算，不得直接引用本 prompt 数值作为事实。

若复算确认明显偏高，则专项检查：

1. 年总量；
2. wet-day count；
3. ≥50 mm、≥100 mm、≥150 mm、≥200 mm 极端日；
4. 最大单日值和日期；
5. 这些极端日的两个半日值与 `20-20合计` 是否闭合；
6. 原项目降雨表对应日期是否有记录；
7. `008` 缓存的 NASA/GHCN 候选在这些日期是否也显示降雨事件；
8. 是否存在：
   - 单位 ×10/÷10 错误；
   - 月/日错位；
   - 重复累计；
   - 同一天重复记录；
   - 年份错位；
   - 20-20 日界标签偏移；
   - 明显录入异常。

不要仅因为“高于多年平均”就删除或裁剪极端值。

结论只能是：

- `FQA_EXTREME_RAIN = SUPPORTED`
- `FQA_EXTREME_RAIN = SUSPICIOUS_BUT_UNRESOLVED`
- `FQA_EXTREME_RAIN = DATA_ERROR_IDENTIFIED`

如果是后两者之一，不得将对应年份无条件晋升为 WGEN fitting source。

---

## 8. HLA 2004 低降水专项审计

同样重新计算 HLA 2004 D222 年累计和 wet-day count。

若明显低于其他年份：

1. 检查 2004 每日日期是否完整；
2. 检查是否存在整月/长时间所有降水字段空白；
3. 与原 `HLLCYCFQ降雨数据.xls`、已有 `.WTH`、008 缓存候选做逐日比较；
4. 判断是可能真实极干年，还是 D222 早期记录不完整。

结论：

- `HLA_2004_RAIN = SUPPORTED`
- `HLA_2004_RAIN = SUSPICIOUS_BUT_UNRESOLVED`
- `HLA_2004_RAIN = INCOMPLETE_RECORD`

不得因为 D222 覆盖 1998–2023 就默认所有年份同等完整。

---

## 9. 正式 RAIN source 的决策规则

不要预先规定“必须全部用 D222”或“只拿 D222 补 2013”。

根据审计证据决定每站最干净的 provenance 方案。

优先级原则：

1. 同站、可追溯、日尺度原始/长期观测优先于远距离替代站；
2. 已有明确本地观测不得被无理由覆盖；
3. 不把不同来源拼接后的序列伪装成单一来源；
4. 每一天最终 RAIN 都必须带 `source` 和 `source_reason`；
5. 如果 D222 blank 被判定为 dry day，必须在 machine-readable 输出中显式记录这是“基于 D222 数据结构 + 官方元数据验证后的 0 mm 解释”，而不是原 Excel 中存在数值 0；
6. GHCN/NASA 仅作为交叉审计或真正缺口的候选，不因本任务自动提升为正式源。

如能形成完整、可信、逐日可追溯 RAIN 序列，则输出候选：

`results/hl_fq_random_weather_8seed/source_audit/cern_d222_reaudit/rain_fitting_candidate.csv`

至少包含：

`site,date,rain_mm,source,raw_value,blank_interpreted_as_zero,source_reason,qc_status`

---

## 10. 与 008 的 TMAX/TMIN/SRAD 候选衔接

本任务不重新下载 NASA POWER。

读取并核验 `008` 已保存的：

- HLA TMAX/TMIN/SRAD 候选填补；
- FQA TMAX/TMIN/SRAD 候选填补；
- 偏差订正参数；
- 原始 source-audit JSON/CSV。

若这些文件哈希和逻辑未改变，则可沿用 `008` 已通过筛选的温度/辐射候选。

只有当 RAIN gate 也 PASS 后，才允许构建完整的：

`DATE / RAIN / SRAD / TMAX / TMIN`

**候选 fitting weather** 并执行完整物理 QC：

- 日期连续；
- 无重复；
- 无 NA；
- `TMAX >= TMIN`；
- `RAIN >= 0`；
- `SRAD >= 0`；
- 所有替换/填补均可追溯。

但本任务仍不生成 `.CLI`，不调用 WGEN。

---

## 11. 最终门禁

分别给 HLA、FQA 输出：

### PASS 条件

只有同时满足：

1. 拟合期日期链完整；
2. D222 blank 语义已明确，或所有日值可由可信源完整覆盖；
3. D222 与原有本地记录不存在无法解释的系统冲突；
4. FQA 2011–2013 极端降水已得到支持，或存在另一条更可信完整 source path；
5. HLA 2004 记录完整性已闭合；
6. 最终 RAIN 每日 provenance 完整；
7. 最终五列 fitting weather 物理 QC PASS；

才能输出：

`WEATHER_SOURCE_AUDIT = PASS`
`READY_TO_RESUME_008 = TRUE`

### BLOCK 条件

若任一关键问题未闭合，输出精确原因，例如：

- `BLOCKED_BY_D222_BLANK_SEMANTICS`
- `BLOCKED_BY_FQA_RAIN_INCONSISTENCY`
- `BLOCKED_BY_HLA_2004_INCOMPLETE_RECORD`
- `BLOCKED_BY_DATE_BOUNDARY_AMBIGUITY`
- `BLOCKED_BY_DATA_PROVENANCE`

并：

`READY_TO_RESUME_008 = FALSE`

不得为了继续实验而降低门槛。

---

## 12. 输出文件

所有新产物放在：

`results/hl_fq_random_weather_8seed/source_audit/cern_d222_reaudit/`

至少包括：

- `raw_file_metadata.json`
- `date_coverage_summary.csv`
- `rain_field_closure.csv`
- `blank_semantics_audit.csv`
- `overlap_same_day.csv`
- `overlap_shift_summary.csv`
- `fqa_extreme_rain_audit.csv`
- `hla_2004_rain_audit.csv`
- `rain_fitting_candidate.csv`（仅在来源足够时）
- `fitting_weather_qc.csv`（仅在五列候选形成后）
- `final_gate.json`
- `findings.md`

同时更新/新增中文报告：

- `docs/hl_fq_cern_d222_rain_reaudit.md`
- 若结论改变 `008` 的状态，则在原 `docs/hl_fq_wgen_weather_source_audit.md` 中追加一个**版本化补充说明**，不得删除旧结论；
- `docs/hl_fq_wgen_weather_generation_qc.md` 只更新 gate 状态，不得声称 WGEN 已运行。

---

## 13. 报告要求

最终回复必须明确回答：

1. D222 原始文件 SHA-256；
2. HLA/FQA 拟合期日期是否完整；
3. blank 能否解释为 0 mm，证据是什么；
4. D222 `20-20` 与半日值是否闭合；
5. 与原项目降水在 0/-1/+1 日 shift 下哪个最一致；
6. FQA 2011–2013 高降水是否可信；
7. HLA 2004 是否完整可信；
8. HLA/FQA 最终 RAIN source path；
9. 之前的 111 / 157 个 2013 blocker 是否解除；
10. `WEATHER_SOURCE_AUDIT`；
11. `READY_TO_RESUME_008`；
12. 若仍 BLOCKED，下一步只需要什么最小数据/证据。

---

## 14. 停止条件

本任务到 source/fitting-weather gate 为止。

即使：

`READY_TO_RESUME_008 = TRUE`

也**不要在本任务内启动 WGEN、DSSAT runtime smoke 或 PPO**。

后续由 `008_hl_fq_wgen_random_weather_8seed.md` 从 `.CLI / WGEN` 前的第一个未完成步骤继续执行。
