# HLA 2013 次级 GHCN 重新审计（013）

执行日期：2026-10-05。仅使用 HLA 2004–2013 fitting period。未处理 FQA。

## 结论

`HLA_GHCN50756_GENERAL_FALLBACK` 在 012 已接受。013 重新审计了 8 个有缓存原始 `.dly` 且覆盖至少 1 个剩余缺口的旧 FAIL 站，没有候选达到冻结的 `wet/dry agreement >= 80%`。

`HLA_RAIN_PROVENANCE = PARTIAL`  
`READY_TO_RESUME_010 = FALSE`

013 新解决 0 天，剩余 111 天，全部仍在 2013。012 的 2013 已选降雨 subtotal 为 1,149.8 mm；该年未闭合，不报告全年总雨量、wet-day count 或最大日雨量。

## Truth 口径

只把 HLA/D222 实际存在数值的 962 天作为 truth，明确的数值 0 作为 dry，正值作为 wet；D222 三字段全空白不进入事件比较。D222 与项目旧雨量表属于同一观测数据链，二者一致不算两份独立证据。未使用 `.WTH` 作 truth。

008 原事件筛选在后续来源审计修正前，把本地空白按 0 参与比较。013 不把这称为代码错误，而是按修正后的 truth 口径重审。8 个候选均为 008 原 FAIL；真值口径改为仅显式观测日后，事件一致率仍低于 80%，所以没有 FAIL→PASS。

## 候选站的事件比较

日期 shift 以 GHCN 日期移动后再连接 HLA truth。各站 0 日的一致率最高，±1 日均未提供更合理的整体日期对齐；但事件一致率均未过门槛。

| station_id | zero_day_comparable_days | zero_day_event_agreement | zero_day_hit_rate | date_alignment |
|---|---|---|---|---|
| CHM00050953 | 943 | 67.7% | 69.1% | ZERO_DAY_BEST |
| CHM00050963 | 940 | 67.8% | 72.2% | ZERO_DAY_BEST |
| CHM00050564 | 937 | 66.0% | 69.8% | ZERO_DAY_BEST |
| CHM00050745 | 921 | 61.9% | 62.0% | ZERO_DAY_BEST |
| CHM00050557 | 925 | 64.4% | 65.5% | ZERO_DAY_BEST |
| RSM00031586 | 962 | 63.2% | 65.0% | ZERO_DAY_BEST |
| CHM00050968 | 940 | 67.4% | 70.1% | ZERO_DAY_BEST |
| RSM00031587 | 405 | 73.6% | 83.9% | ZERO_DAY_BEST |

最低一致率为 61.9%，最高为 73.6%。其中 RSM00031587 仅有 405 个可比 truth 日，虽然命中率较高，其一致率仍低于门槛，且站点距离较远，不能升级。完整 MAE/RMSE、相关系数、false wet/false dry 和累计差见 `station_date_shift_metrics.csv`。

008 原 FAIL 原因如下：

| station_id | 008_original_fail_reason |
|---|---|
| CHM00050953 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO |
| CHM00050963 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO |
| CHM00050564 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO |
| CHM00050745 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO |
| CHM00050557 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO |
| RSM00031586 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO;CMA_SOURCE_FLAG_SHARE_BELOW_90_PERCENT |
| CHM00050968 | EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO |
| RSM00031587 | PAIRED_DAYS_BELOW_3000;EVENT_AGREEMENT_BELOW_80_PERCENT_USING_OLD_BLANK_AS_ZERO;CMA_SOURCE_FLAG_SHARE_BELOW_90_PERCENT |

013 新分类全部为 `FAIL_EVENT_AGREEMENT`。站点 metadata、原始 hash、PRCP 单位/缺测/flag、覆盖、极端值和距离见 inventory 与相关 QA CSV。所有入选日值均要求 QFLAG 为空；`-9999` 按缺测保留。未删除或裁剪极端值。

## 覆盖剩余111日

这些日期在 50756 及 012 已批准次级站均缺测。所有 013 候选即使有些日期有数值，也未通过正式一致率门槛，因此 013 新获批站为 0，对最终 source selection 不作升级。111 日原样保留 unresolved。

| 月份 | 未解决天数 |
|---|---:|
| 月份 | 未解决天数 |
|---|---|
| 2013-01 | 16 |
| 2013-02 | 11 |
| 2013-03 | 16 |
| 2013-04 | 4 |
| 2013-05 | 8 |
| 2013-06 | 4 |
| 2013-07 | 3 |
| 2013-08 | 3 |
| 2013-09 | 6 |
| 2013-10 | 15 |
| 2013-11 | 9 |
| 2013-12 | 16 |

最早日期 `2013-01-03`，最晚 `2013-12-28`，最长连续段 9 天。NASA 在这些日期有 35 天为 0、76 天大于 0，仅作参考。逐日的每站有效值/缺测/QFLAG状态见 `unresolved_dates_after_013.csv` 和 `new_candidate_ranking_on_111_days.csv`。

## 量级、空间和2013 sanity

月尺度只基于 2004–2012 的显式观测日，local subtotal 不当作完整月总量；年尺度排除2013，不用它评定候选站量级。各年候选可用降水小计、同日配对小计、最大日值见 `station_annual_qa.csv`。有些站离 HLA 约189–273 km，空间代表性为 QUESTIONABLE；坐标来自 GHCN inventory，HLA坐标来自既有天气站表头。没有正式地形/站点场址材料可证明空间等价。

`HLA_2013_CLIMATE_SANITY = SUSPICIOUS`。1,149.8 mm 是当前选中日值 subtotal，已高于 2004–2012 完整年总量范围 350.0–677.3 mm 和 NASA 2013 的 746.07 mm；但2013仍有111天未解决，不能称其为完整年总量或据此删改高雨量日。50756 与其他获准站的2013可用日数及小计见 `2013_climate_sanity.json`。

## 最小下一步

只需为准确列出的111天提供可追溯的逐日 HLA/邻站降水来源，或提供足以支持某个已缓存候选站通过冻结80%事件门槛及量级/空间审查的独立同站重叠资料。现有未批准邻站日值不能因为能填缺口而直接使用，NASA也不能升级为正式source。获得新证据后，对候选重新审计，再重建3653天来源表。

本次复核了012冻结日序列、D222/旧表/NESDC、011目标窗口证据、008 station audit 和各相关原始 `.dly` SHA-256。未修改源文件，未执行 fitting weather、CLI、WGEN、DSSAT 或 PPO。

建议提交：013 prompt、`run_reaudit.py`、`build_deliverables.py`、小型 CSV/JSON、中文报告和 PPT；不提交原始天气。建议 commit：`hla: reaudit secondary GHCN stations for 2013 rainfall gaps`。未 commit 或 push。
