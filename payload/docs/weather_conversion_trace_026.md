# 五站 D222 → 清洗天气 → WTH 降水转换追踪（026）

## 可核查的主流程

1. 五站当前 D222 原件为 `data/external/人工大气观测降雨蒸发能见度日值.xls`。022 重审已确认五站同在 Sheet0。其雨量列均为 `20-8时降水量(mm)`、`8-20时降水量(mm)`、`20-20合计(mm)`、`8-8时降水量(mm)`。
2. [`src/weather_preprocess.py`](../src/weather_preprocess.py) 的 `build_specs` 对 HLA/FQA/YCA/LCA 选择历史同链表 `my_data/HLLCYCFQ降雨数据.xls`，对 SYA 选择 `my_data/SYCS人工大气观测降雨蒸发能见度日值.xls`；`normalize_source` 为 RAIN 优先找同时含 `20-20` 和 `合计` 的列。现存 [`recognized_weather_fields.csv`](../weather_clean/recognized_weather_fields.csv) 明确记录两路选中列均为 **`20-20合计(mm)`**。这里的转换不是直接读取本次 022 五站新快照；022 已对可比较旧来源核验过版本一致。
3. 脚本把源表年、月、日组成同名日期；没有时区转换或日期平移。RAIN 空白在 `normalize_source` 中以 `fillna(0)` 变为零；`reindex_full_years` 插入缺日，`fill_missing` 对剩余缺值做站点月份/年均值处理；`add_calendar_columns` 将该日期变为 `year_doy`。输出 `weather_clean/{site}_weather_cleaned.csv`。源表空白编码仍未由 D222 官方字典证实，故已生成天气中的零不能反推为台站实测零雨。
4. `src/weather_preprocess.py` 自身**没有写 WTH**，其报告也说明 WTH 生成尚未执行。项目保留 `Leave_One_experiments/wth_generated_qc/wth_generation_summary_qc.csv` 以及各站年 WTH，现存源码中未定位到这一批 WTH 的原始写入脚本/运行命令。因此从 cleaned CSV 到 WTH 的最后一步采用**现存文件逐日期数值追踪**，不能声称已有完整命令级生成日志。
5. 本次主线 WTH 采用 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013/{HL,FQ,YC,SY,LC}/CN*.WTH` 的 2000–2023 年单年文件（SYA 为 2001–2023）。读取文件中 `DATE` 与 `RAIN`，按相同日期与 D222 原表对比，详情见 [`wth_numeric_trace.csv`](../results/five_site_rain_semantics_026/wth_numeric_trace.csv)。LCA 目录另有 `CNLC9816.WTH` 多年归档和不完整 `CNLC9901.WTH`，均未当作单年主线文件混入比较。

| 站点 | 主线单年 WTH | 原表非空日与 WTH 同日期一致 | 原表空白日 WTH=0 | 原表空白日 WTH>0 |
|---|---:|---:|---:|---:|
| HLA | 24 | 2,084/2,084 | 6,682/6,682 | 0 |
| FQA | 24 | 909/909 | 7,857/7,857 | 0 |
| YCA | 24 | 984/984 | 7,782/7,782 | 0 |
| SYA | 23 | 1,239/1,239 | 7,161/7,161 | 0 |
| LCA | 24 | 605/1,052；另 447 日不同 | 7,114/7,714 | 600 |

五站旧清洗 CSV 与新版 D222 的**全部原表非空日**同日期值吻合，LCA 也是 1,052/1,052。因此 LCA 主线 WTH 的 447 个原表非空日差异和 600 个原表空白日非零值产生在旧清洗输出之后的天气处理/替换链，**不能将 LCA 当前主线 WTH 全部 RAIN 称为直接 D222 `20-20` 值**。本任务未追认这 1,047 个不同日的逐日替代来源；既有 SYA/LCA provenance 缺口记录仍适用。

所有五站的旧清洗链均**未调整日期**。主线 WTH 数值对比证实 HLA/FQA/YCA/SYA 在 2000–2023 可用范围内保留同日期数值；LCA 至少对保留原值的 605 日也是如此。文件逐日数值一致不等同于已知 D222 记录日对应哪一个自然日区间。当前 WTH `DATE` 是日序标签，DSSAT [天气模块说明](https://dssat.net/development/model-development/)称 RAIN 为日降水（mm）；D222 `20–20` 区间和模型日序的对应关系需正式数据字典确认。
