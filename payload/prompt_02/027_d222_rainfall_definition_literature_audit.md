# 027 D222 降水日值定义文献与规范依据审计

## 任务目标

本任务针对 HLA、FQA、YCA、SYA、LCA 五站 D222 降水字段进行文献、规范和方法依据审计。

背景：

026 五站审计发现，所有站点原始降水字段均包含：
- `20-8时降水量(mm)`
- `8-20时降水量(mm)`
- `20-20合计(mm)`
- `8-8时降水量(mm)`

当前项目使用：
`20-20合计(mm)`

作为 RAIN 输入。

需要确认：

1. `20-20合计(mm)` 是否属于中国气象业务中的正式日降水定义；
2. 该字段是否可以作为农业模型日尺度天气输入；
3. DSSAT及类似作物模型如何处理人工气象站日降水；
4. 论文方法描述是否需要调整。

本任务只做文献和定义审计。

---

## 严格禁止

禁止：
- 修改任何天气数据；
- 修改 WTH；
- 修改 D222；
- 修改历史实验结果；
- 运行 WGEN；
- 运行 DSSAT；
- 运行 PPO。

任务类型：

`LITERATURE_AND_DEFINITION_AUDIT_ONLY`

---

## 检索范围

### 中国气象规范

查找：
- 地面气象观测规范；
- 降水量观测定义；
- 日降水量统计方法；
- 8时、20时观测制度；
- 20-20降水量含义。

关键词：

`地面气象观测规范 降水量 20时`

`日降水量 20-20合计`

`中国气象 日降水量 20-20`

---

### 中国生态站/农业气象数据

查找：
- CERN生态站；
- 中国农田生态系统观测；
- 农业气象站数据；
- DSSAT中国站点应用论文。

重点：
确认研究中如何描述：
- 日降水；
- 人工观测日值；
- 观测时次。

---

### DSSAT及农业模型文献

查找：
- DSSAT weather input definition；
- WTH文件说明；
- 农业模型天气数据来源。

重点回答：

DSSAT中的 `RAIN` 是否要求：

A. 严格00–24自然日降水；

B. 气象业务定义的日降水；

C. 其他。

---

## 文献记录

生成：

`results/d222_rainfall_definition_027/literature_inventory.csv`

字段：

- title
- year
- source
- document_type
- url_or_reference
- relevant_section
- rainfall_definition
- supports_20_20
- notes

---

## 核心问题

生成：

`docs/d222_rainfall_definition_literature_audit_027.md`

必须回答：

1. `20-20合计(mm)` 是否属于正式日降水量？
2. 它对应的时间窗口是什么？
3. Excel日期标签对应哪个时间？
4. DSSAT是否接受这种气象业务日值？
5. 论文方法应该如何描述？

避免直接写：

`calendar-day precipitation`

评估：

`daily precipitation from operational meteorological observations`

是否更准确。

---

## 五站影响评估

结合026结果：

如果20-20字段被确认合理，说明：
- HLA
- FQA
- YCA
- SYA
- LCA

无需因为日期定义问题重新处理。

注意：
不重新运行实验。

---

## final_gate.json

输出：

`results/d222_rainfall_definition_027/final_gate.json`

包含：

```json
{
  "task":"027",
  "purpose":"LITERATURE_AND_DEFINITION_AUDIT_ONLY",
  "weather_modified":false,
  "wgen_executed":false,
  "dssat_executed":false,
  "ppo_executed":false,
  "twenty_twenty_daily_definition_status":"",
  "date_anchor_status":"",
  "dssat_compatibility_status":"",
  "recommended_method_description":""
}
```

---

## 停止条件

完成：
- 文献整理；
- 规范依据；
- DSSAT兼容性分析；
- 中文报告。

禁止：
- 修改数据；
- 重新生成天气；
- 重新训练。
