# HLA 随机天气增强与 8-seed 恢复任务（010）

**执行日期：** 2026-10-04  
**执行范围：** HLA Phase A 降水 provenance 恢复  
**最终状态：** `STOPPED_AT_PHASE_A_RAIN_PROVENANCE_GATE`

## 1. 门禁结论

`HLA_RAIN_PROVENANCE = FAIL`  
`READY_FOR_HLA_WGEN = FALSE`

新增 NESDC 产品是月尺度汇总，不能为 HLA 2004-01-01 至 2004-08-31 建立逐日降水 provenance。依据 010 的逐 gate 停止规则，本任务未进入 fitting weather、CLI、WGEN、DSSAT runtime smoke、PPO 或 validation。

## 2. 原始文件与哈希

原下载文件原先位于 `data/external/nesdc_hla_2000_2008/`。执行时保留原文件不动，并复制到 010 要求的只读目录 `data/external/nesdc_hla_2000_2008/raw/`。

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `产品说明_DP2011_HLA_QXSJ_DQJC.pdf` | 418,013 bytes | `ADDF3CA0D95DDC4863151CDFBBE987BA6A7513C46606D11C3072F215DF463035` |
| `实体数据及关联说明文档_DP2011_HLA_QXSJ_DQJC.zip` | 2,402,684 bytes | `8939A1BE94F86F7FBC7178BDE84484671C1CFB997219A32F2E3A7A2A53BB134A` |

ZIP 内含两个关联说明 PDF 和四个 Excel。解包副本仅用于审计，保存在 `results/hla_random_weather_8seed/010/source_audit/package_extract/`；原始 PDF/ZIP 未编辑或覆盖。

## 3. 数据产品语义

产品说明给出的关键信息：

- 产品：2000–2008 年黑龙江海伦站农田气象监测数据。
- DOI：`10.12199/nesdc.ecodb.mon.2020.dp2011.hla.005`。
- 空间范围：黑龙江海伦站；时间范围：2000-01-01 至 2008-12-31。
- **时间分辨率：月**。
- 降水实体文件实际说明为 2001–2008 年。
- 关联文档列出的气象观测场代码包括 `HLAQX01`、`HLAQX02`，但降水 Excel 本身没有站点代码字段。

降水工作表原始字段为：

`年 / 月 / 合计 / 最高`

单位由表题给出为 mm。文件没有日字段、缺测编码或质量控制码，也没有说明 omitted month、blank 与 0 mm 的关系。

## 4. 2004 年完整性

降水工作表共有 93 条月记录。若按 2001-01 至 2008-12 计算应有 96 个月，缺少：

- 2004-10
- 2004-11
- 2004-12

2004 年只有 1–9 月九条月记录：

| 月 | 原始“合计” | 原始“最高” | D222 月累计 | NASA 月累计 | GHCN 月累计 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0 | 0.0 | 无数值 | 4.51 | 3.2 |
| 2 | 0.0 | 0.0 | 无数值 | 11.67 | 11.0 |
| 3 | 0.0 | 0.0 | 无数值 | 10.48 | 10.1 |
| 4 | 0.7 | 0.7 | 无数值 | 20.58 | 18.2 |
| 5 | 16.4 | 29.8 | 无数值 | 38.10 | 26.4 |
| 6 | 0.1 | 0.1 | 无数值 | 28.62 | 15.7 |
| 7 | 10.2 | 87.5 | 无数值 | 98.49 | 84.3 |
| 8 | 1.0 | 3.1 | 无数值 | 107.12 | 110.0 |
| 9 | 0.0 | 0.0 | 44.5 | 47.16 | 42.5 |

该产品支持“2004 年前八个月不能整体解释为无雨”，但不能确定每个降雨事件发生在哪一天。因此：

- 2004 年不存在 366 条逐日记录；
- 2004-01-01 至 2004-08-31 没有逐日 precipitation evidence；
- 无法形成要求的 `date, rain_mm, source, source_file, source_reason, qc_status`；
- 无法执行 same-day、−1/0/+1 日 shift 比较。

## 5. 额外一致性风险

1. **2004 年 9 月冲突：** NESDC 两个原始字段均为 0，D222 与项目旧降水表月累计均为 44.5 mm；NASA/GHCN 分别为 47.16/42.5 mm。该冲突不能由日界偏移解释，因为 NESDC 没有日字段。
2. **字段语义不闭合：** 93 条月记录中有 55 条原始“最高”大于原始“合计”。如果按字段字面解释，不符合“月最大日降水不超过月合计”的关系，需要原始数据字典解释字段含义。
3. **缺测语义缺失：** 文件没有缺测码或 QC 字段，缺失的 2004 年 10–12 月不能解释为 0。

## 6. Gate 状态

阻断代码：

- `BLOCKED_BY_NESDC_MONTHLY_NOT_DAILY`
- `BLOCKED_BY_2004_DAILY_PRECIPITATION_PROVENANCE`
- `BLOCKED_BY_NESDC_D222_2004_09_CONFLICT`
- `BLOCKED_BY_NESDC_FIELD_SEMANTICS`

机器证据见：

- `results/hla_random_weather_8seed/010/source_audit/phase_a_gate.json`
- `results/hla_random_weather_8seed/010/source_audit/hla_2004_monthly_crosscheck.csv`
- `results/hla_random_weather_8seed/010/source_audit/nesdc_precip_monthly.csv`
- `results/hla_random_weather_8seed/010/metadata/final_status.json`

## 7. 下游阶段状态

| 阶段 | 状态 |
|---|---|
| HLA rain provenance | `FAIL` |
| Fitting weather QC | `NOT_RUN` |
| HLA CLI | 未生成 |
| WGEN 100-member pool | `NOT_RUN` |
| Climate coverage | `NOT_RUN` |
| DSSAT runtime smoke | `NOT_RUN` |
| PPO 8 seeds × 100K | 0/8，`NOT_RUN` |
| 2014–2023 observed validation | `NOT_RUN` |
| Historical vs random comparison | `NOT_RUN` |

FQA 未读取、未修复、未训练，继续保持原阻断状态。

## 8. 最小恢复条件

需要一份权威的 **HLA 日尺度降水数据**，至少覆盖 2004-01-01 至 2004-08-31，并包含：

1. 年、月、日或完整日期；
2. 降水量及单位；
3. 缺测编码、0 mm 与 blank 的定义；
4. 质量控制字段或数据说明；
5. 与 D222 有足够重叠，可核对单位和 same-day/−1/+1 日界。

获得该证据后，应从 Phase A 重跑，不直接跳到 WGEN 或 PPO。

