# 025 FQA D222 降水字段语义、单位与极端值专项审计

## 0. 任务目标

本任务只针对 FQA（封丘站）。

当前已知：

- 最新 CERN D222 与历史项目数据逐日一致；
- FQA 2011–2013 存在大量缺测；
- 当前数值日包含：
  - 2011 numeric subtotal = 1614.4 mm
  - 2012 numeric subtotal = 1378.2 mm
  - 2013 numeric subtotal = 1144.4 mm
- 极端事件：
  - 2012-09-02 = 240.0 mm
  - 2013-05-26 = 204.0 mm

022 已证明这些值不是旧文件错误，也不是本地处理产生。

023 已证明：
- 2012-09-02 的 240 mm 没有 GPCC/CPC 区域强降水支持；
- 2013-05-26 的 204 mm 有区域强降水背景，但格点量级低于站点值。

本任务目标：

1. 明确 D222 FQA 降水字段真实语义；
2. 判断这些值是否可以解释为标准日降水量；
3. 检查：
   - 单位误读；
   - 累计量误读；
   - 日界差异；
   - 字段映射错误；
   - 空白编码问题；
4. 不修改任何原始值；
5. 不进入 WGEN/PPO。

---

# 1. 严格禁止

禁止：

- 修改 D222；
- 修改任何 WTH；
- 修改 cleaned weather；
- 删除异常值；
- 将240 mm改成其他值；
- 用GPCC/CPC替换FQA；
- 生成天气增强数据；
- 运行WGEN；
- 运行DSSAT；
- 运行PPO。

任务类型：

`DATA_SEMANTICS_AUDIT_ONLY`

---

# 2. 输入数据

读取：

- 当前最新下载 D222 FQA 数据；
- 项目历史使用 FQA D222 文件；
- 022 五站版本审计结果；
- 023 FQA global precipitation sanity audit结果。

优先使用已有审计产物，不重复下载。

输出目录：

`results/fqa_d222_semantics_025/`

---

# 3. 字段结构审计

记录：

- 文件名；
- sheet名称；
- 字段名；
- 字段说明；
- 单位；
- 数据类型；
- 缺失编码；
- 小数位；
- 最大值；
- 最小值；
- 非零值数量；
- 零值数量；
- 空白数量。

重点关注降水字段。

输出：

`field_inventory.csv`

---

# 4. D222 元数据核查

收集官方说明。

必须回答：

D222中的日降水表示：

A. 00–24小时累计降水？

B. 两次人工观测合计？

C. 某个观测时段累计？

D. 其他？

如果无法确定：

标记：

`SEMANTICS_UNRESOLVED`

禁止猜测。

---

# 5. FQA 2011–2013 降水分布审计

对所有非空降水值计算：

- count
- mean
- median
- std
- max
- P90
- P95
- P99

输出：

`fqa_precip_distribution_2011_2013.csv`

---

# 6. 极端事件专项

## 2012-09-02

值：

`240.0 mm`

检查：

- 原始记录字段；
- 前一天；
- 后一天；
- 7天窗口累计；
- 月累计；
- 是否可能为累计量。

输出：

`event_20120902_audit.csv`

---

## 2013-05-26

值：

`204.0 mm`

同样检查。

输出：

`event_20130526_audit.csv`

---

# 7. 空白模式审计

分析：

- 2011–2013 空白日期；
- 连续空白长度；
- 月份分布；
- 与其他气象字段缺失关系。

输出：

`missing_pattern_analysis.csv`

---

# 8. 外部产品参考

读取023结果。

不得重新下载。

整理：

- D222；
- GPCC；
- CPC。

重点：

2012-09-02

2013-05-26

输出：

`external_reference_summary.csv`

注意：

GPCC/CPC 只能作为区域参考。

---

# 9. 最终输出

生成：

`results/fqa_d222_semantics_025/final_gate.json`

必须包含：

```json
{
  "task":"025",
  "site":"FQA",
  "purpose":"DATA_SEMANTICS_AUDIT_ONLY",
  "existing_data_modified":false,
  "wgen_executed":false,
  "dssat_executed":false,
  "ppo_executed":false,
  "precip_semantics_status":"",
  "extreme_event_status":"",
  "missing_pattern_status":"",
  "recommendation":""
}
```

---

# 10. 中文报告

生成：

`docs/fqa_d222_precipitation_semantics_audit_025.md`

必须回答：

1. FQA D222降水字段是什么？
2. 单位是什么？
3. 日界是什么？
4. 240 mm是否可以解释为标准日降水？
5. 204 mm是否可以解释为标准日降水？
6. 缺失模式是什么？
7. 是否有证据证明D222错误？
8. 是否有证据证明D222正确？
9. 是否值得继续寻找原始年报/台站记录？

---

# 11. 停止条件

完成报告后停止。

禁止：

- 修改FQA天气；
- 填补FQA缺测；
- 运行WGEN；
- 运行PPO。

下一步由用户根据025结果决定。
