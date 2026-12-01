# 026 五站 D222 降水字段语义一致性审计

## 任务目标

本任务对 HLA、FQA、YCA、SYA、LCA 五个站点进行只读审计。

目的：
1. 确认五站 D222 降水字段是否一致；
2. 确认当前项目 WTH 中 RAIN 的来源字段；
3. 判断 D222 日期标签与 DSSAT 日降水输入之间是否存在语义风险。

背景：
FQA 025 审计发现原始字段为 `20-20合计(mm)`，由 `20-8时降水量(mm)` 和 `8-20时降水量(mm)` 构成。

---

## 严格禁止

禁止：
- 修改 D222；
- 修改 WTH；
- 修改 weather preprocessing；
- 修改实验结果；
- 运行 WGEN；
- 运行 DSSAT；
- 运行 PPO。

任务类型：

`DATA_SEMANTICS_AUDIT_ONLY`

---

## 输入

读取五站：

- HLA
- FQA
- YCA
- SYA
- LCA

的 D222 原始数据。

读取：

- weather preprocessing 脚本；
- WTH生成脚本；
- 当前 WTH 文件；
- provenance记录。

---

## 1. 原始字段检查

记录：

- 文件名；
- sheet；
- 降水字段名称；
- 单位；
- 非空数量；
- 最大值；
- 是否存在：
  - `20-8`
  - `8-20`
  - `20-20`
  - `8-8`

输出：

`results/five_site_rain_semantics_026/rainfall_field_inventory.csv`

---

## 2. 五站字段一致性

比较：

五站是否均使用：

`20-20合计(mm)`

或者存在：

- 使用不同字段；
- 字段名称不同；
- 字段含义不同。

输出：

`results/five_site_rain_semantics_026/five_site_rain_field_comparison.csv`

---

## 3. 字段闭合检查

检查：

`20-8 + 8-20 = 20-20`

以及：

`8-8(d)=8-20(d)+20-8(d+1)`

记录：

- 样本数；
- mismatch数量；
- 最大误差。

---

## 4. 当前天气转换流程追踪

确认：

D222 → WTH

过程中：

- 使用哪个字段；
- 哪个脚本转换；
- 是否调整日期。

回答：

WTH 中 `RAIN` 来源：

- `20-20`
- `8-8`
- 其他

输出：

`docs/weather_conversion_trace_026.md`

---

## 5. 日期语义风险

检查：

D222 日期是否代表：

A:
`2019-12-31 20:00 → 2020-01-01 20:00`

或者：

B:
`2020-01-01 00:00 → 2020-01-01 24:00`

输出：

`results/five_site_rain_semantics_026/date_semantics_assessment.csv`

状态：

- `CONFIRMED`
- `INFERRED`
- `UNRESOLVED`

---

## 6. 影响评估

不重新运行实验。

说明：

如果 RAIN 为 20-20 人工观测：

可能影响：

- 日降水日期；
- 极端事件日期；
- WGEN雨日统计。

---

## 7. 输出

生成：

`results/five_site_rain_semantics_026/final_gate.json`

包含：

```json
{
  "task":"026",
  "sites":["HLA","FQA","YCA","SYA","LCA"],
  "audit_only":true,
  "weather_modified":false,
  "wgen_executed":false,
  "dssat_executed":false,
  "ppo_executed":false,
  "common_rain_field":"",
  "date_semantics_status":"",
  "recommendation":""
}
```

生成报告：

`docs/five_site_rain_semantics_audit_026.md`

必须回答：

1. 五站是否使用同一种降水字段；
2. 字段真实含义；
3. 当前 WTH RAIN 来源；
4. 日期语义风险；
5. 是否需要修改论文方法描述；
6. 是否需要重新处理历史实验。

---

## 停止条件

完成审计后停止。

禁止进入天气增强、WGEN、DSSAT 或 PPO。
