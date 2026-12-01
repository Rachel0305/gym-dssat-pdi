# 023 HLA / FQA 全球逐日降水产品 sanity audit（GPCC + CPC）

## 任务性质

本任务只做只读审计与气候合理性检查。

禁止：
- 修改既有 D222；
- 修改任何 WTH；
- 修改 cleaned weather；
- 用 GPCC/CPC 自动填补 HLA/FQA 缺口；
- 生成 CLI；
- 运行 WGEN、DSSAT、PPO；
- 覆盖既有审计产物。

目标：
1. 判断 HLA 2013 的异常高降水量级是否得到区域尺度全球降水产品支持；
2. 判断 FQA 2011–2013 的异常年降水及极端事件是否得到区域尺度全球降水产品支持；
3. 比较 GPCC 与 CPC 对 HLA/FQA 的结论是否一致；
4. 评估是否值得后续设计“格点产品辅助填补敏感性方案”，但本任务绝不执行填补。

## 1. 输入位置

GPCC:
`C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi\data\external\gpcc_daily\raw`

预计文件：
- `full_data_daily_v2022_10_2011.nc.gz`
- `full_data_daily_v2022_10_2012.nc.gz`
- `full_data_daily_v2022_10_2013.nc.gz`

CPC:
`C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi\data\external\cpc_global_precip\raw`

预计文件：
- `precip.2011.nc`
- `precip.2012.nc`
- `precip.2013.nc`

只读使用，不移动、不改名、不复制大型原始文件。

记录文件名、文件大小、SHA256、NetCDF/gzip 元数据、变量名、单位、经纬度坐标、缺测值、时间维定义。

输出：
`results/hl_fq_global_precip_023/input_provenance.json`

## 2. 站点坐标

禁止凭记忆硬编码。

从项目现有正式站点配置、WTH 头部或经过审计的 station metadata 中读取 HLA 与 FQA 正式经纬度，并记录来源文件。

输出：
`results/hl_fq_global_precip_023/site_coordinates.json`

## 3. 数据产品身份核查

分别确认 GPCC 和 CPC 的：
- 产品名；
- 版本；
- 日分辨率；
- 空间分辨率；
- gauge-based / gridded 属性；
- precipitation 单位；
- 时间范围；
- 经纬度表示；
- 缺测值；
- 可用质量/站点数辅助变量。

必须明确：
- GPCC 和 CPC 都是格点降水产品，不是 HLA/FQA 本站逐日观测；
- 二者也不得描述为“完全独立观测”，因为可能部分共享国家气象站/GTS等底层雨量站来源。

输出：
`docs/hl_fq_global_precip_product_identity_023.md`

## 4. 格点提取策略

对 HLA 和 FQA、两个产品分别：
1. 找最近格点；
2. 记录格点中心与站点距离；
3. 同时提取周边 3×3 格点；
4. 主分析使用 nearest grid，3×3 只用于空间背景。

每日输出至少：
- date
- site
- product
- nearest_grid_precip_mm
- neighbor_mean_mm
- neighbor_median_mm
- neighbor_min_mm
- neighbor_max_mm
- nearest_grid_distance_km

禁止为了接近 D222 而挑最匹配格点。

输出：
- `hla_gpcc_daily_2011_2013.csv`
- `hla_cpc_daily_2011_2013.csv`
- `fqa_gpcc_daily_2011_2013.csv`
- `fqa_cpc_daily_2011_2013.csv`

统一放入：
`results/hl_fq_global_precip_023/`

## 5. 时间与日界审计

检查两个产品：
- NetCDF time units；
- calendar；
- 日期标签的含义；
- 是否为 UTC 日；
- 是否存在日界差异。

正式输出保持原始日期。

比较 D222 时额外计算 shift = -1 / 0 / +1 day，仅作诊断，不得自动平移数据。

## 6. D222 对照边界

HLA：
- 重点 2013；
- 当前 111 个 unresolved 日；
- 已知数值日和关键强降水日。
- D222 blank 不得当 0。

FQA：
- 重点 2011–2013；
- 当前 157 个 unresolved 日；
- `2012-09-02 = 240.0 mm`
- `2013-05-26 = 204.0 mm`
- D222 blank 不得当 0。

## 7. HLA 2013 sanity audit

HLA 2013 D222 不完整，因此不得把数值 subtotal 当成年总量。

仅在 D222 明确数值日比较：
- D222 vs GPCC；
- D222 vs CPC。

统计：
- overlap days；
- wet/dry agreement；
- MAE；
- RMSE；
- Pearson；
- Spearman；
- mean bias；
- median bias。

主湿日阈值 `RAIN > 0`，可附加 `RAIN >= 1 mm`。

重点事件至少：
- 2013-07-30
- 2013-08-09
- 2013-08-12
- 2013-07-21
- 2013-08-21

每个事件输出：
- D222；
- GPCC nearest；
- GPCC 3×3 range；
- CPC nearest；
- CPC 3×3 range；
- ±1 day 最大值；
- ±2 day 最大值。

月尺度输出：
- D222 numeric-day count；
- D222 missing-day count；
- D222 numeric subtotal；
- GPCC monthly total；
- CPC monthly total；
- D222 与格点共同有效日 subtotal。

对 111 个空白日，只记录 GPCC/CPC 区域信号，状态必须是：
`REFERENCE_ONLY`

不得标记：
- RECOVERED
- FILLED
- VALIDATED_D222

输出：
`results/hl_fq_global_precip_023/hla_2013_sanity.csv`

## 8. FQA 2011–2013 sanity audit

分别对 2011、2012、2013 输出：
- D222 numeric-day count；
- D222 missing-day count；
- D222 numeric subtotal；
- 仅在全年完整时才允许写 annual_total；
- GPCC annual total；
- CPC annual total；
- 共同有效日 subtotal；
- anomaly ratio。

重点核查当前 D222 数值小计：
- 2011 = 1614.4 mm
- 2012 = 1378.2 mm
- 2013 = 1144.4 mm

若 D222 不完整，继续称 `numeric subtotal`，不得称完整年总量。

月尺度输出各月 completeness、D222 subtotal、GPCC/CPC total、overlap subtotal、bias ratio。

重点极端事件：
### 2012-09-02 = 240.0 mm
### 2013-05-26 = 204.0 mm

每个事件输出：
- D222 当日；
- GPCC 当日；
- CPC 当日；
- ±1 / ±2 日；
- 3×3 邻域 min/max/mean；
- 区域是否存在强降水信号。

额外自动列出 FQA 2011–2013 D222 最大前20个数值事件并与 GPCC/CPC 对照。

输出：
`results/hl_fq_global_precip_023/fqa_2011_2013_sanity.csv`

## 9. GPCC vs CPC 一致性

对 HLA/FQA 分别统计：
- daily correlation；
- wet/dry agreement；
- monthly total correlation；
- major event agreement；
- annual total ratio。

输出：
`results/hl_fq_global_precip_023/gpcc_vs_cpc_comparison.csv`

## 10. 判定框架

HLA：
- `REGIONAL_PRODUCTS_SUPPORT_D222_MAGNITUDE`
- `REGIONAL_PRODUCTS_PARTIALLY_SUPPORT_D222`
- `REGIONAL_PRODUCTS_CONTRADICT_D222`
- `INCONCLUSIVE`

固定：
- `HLA_111_GAPS_GLOBAL_PRODUCTS = REFERENCE_ONLY`
- `HLA_GAPS_FILLED = FALSE`

FQA：
- `REGIONAL_PRODUCTS_SUPPORT_EXTREME_WETNESS`
- `REGIONAL_PRODUCTS_SUPPORT_EVENTS_BUT_NOT_MAGNITUDE`
- `REGIONAL_PRODUCTS_DO_NOT_SUPPORT_D222_EXTREMES`
- `MIXED_OR_INCONCLUSIVE`

固定：
- `FQA_GAPS_FILLED = FALSE`
- `FQA_WEATHER_READY_FOR_WGEN = FALSE`

## 11. Machine-readable final gate

输出：
`results/hl_fq_global_precip_023/final_gate.json`

至少包含：

```json
{
  "task": "023",
  "audit_only": true,
  "products": ["GPCC_FULL_DATA_DAILY_V2022", "CPC_GLOBAL_DAILY_PRECIP"],
  "existing_data_modified": false,
  "existing_wth_modified": false,
  "existing_results_modified": false,
  "wgen_executed": false,
  "dssat_executed": false,
  "ppo_executed": false,
  "HLA": {
    "global_product_sanity_status": "",
    "unresolved_days_before": 111,
    "unresolved_days_after": 111,
    "global_product_role": "REFERENCE_ONLY",
    "gaps_filled": false
  },
  "FQA": {
    "global_product_sanity_status": "",
    "extreme_event_2012_09_02_supported": null,
    "extreme_event_2013_05_26_supported": null,
    "global_product_role": "REFERENCE_ONLY",
    "gaps_filled": false,
    "weather_ready_for_wgen": false
  },
  "next_step": ""
}
```

## 12. 中文报告

生成：
`docs/hl_fq_global_precip_sanity_audit_023.md`

必须回答：
1. GPCC/CPC 分别是什么；
2. 对 HLA/FQA 最近格点距离多少；
3. HLA 2013 区域上是否异常湿；
4. HLA 关键事件是否被两个产品支持；
5. HLA 111 个空白日上两个产品给出了什么区域信号；
6. FQA 2011–2013 的高降水量级是否被两个产品支持；
7. 240 mm 与 204 mm 事件是否有同日或 ±1/±2 日区域强降水；
8. GPCC 与 CPC 自身是否一致；
9. 为什么这些结果仍不能直接替换 D222；
10. 是否值得设计下一步 gridded precipitation fill sensitivity 实验。

## 13. Git

不要提交原始 NetCDF / gzip 大文件。

可提交：
- 023 prompt；
- 审计脚本；
- 小型提取 CSV/JSON；
- 中文报告。

未经用户明确确认不得 push。

建议 commit：
`weather: audit GPCC and CPC precipitation sanity for HLA and FQA`

## 14. 停止条件

生成 sanity audit 后停止。

即使 GPCC/CPC 与 D222 高度一致，也不要：
- 填补 HLA 111 天；
- 填补 FQA 157 天；
- 修改现有天气；
- 进入 WGEN；
- 重新训练 PPO。

下一步是否做格点产品辅助填补敏感性实验，由用户阅读 023 结果后另行决定。
