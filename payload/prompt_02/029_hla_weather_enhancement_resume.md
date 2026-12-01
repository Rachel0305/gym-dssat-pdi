# 029 HLA 天气增强流程恢复任务

## 0. 任务目标

本任务恢复 HLA（海伦站）随机天气增强流程。

前序审计已经完成：

- HLA D222 降水字段确认；
- HLA GHCN 50756 补源审计；
- 111 天缺失降水敏感性分析；
- 五站 D222 降水语义审计；
- 20-20 气象日定义文献确认。

当前结论：

HLA 可以进入天气增强流程。

本任务目标：

按照 YC 天气增强流程，对 HLA 建立随机天气训练数据，并完成进入 PPO 前的全部天气门禁。

---

# 1. 严格禁止

禁止：

- 修改已有 PPO 结果；
- 覆盖历史实验目录；
- 修改原始 D222 数据；
- 修改历史 WTH；
- 删除已有审计产物。

必须：

- 新建独立结果目录；
- 保存完整 provenance；
- 保留机器可读门禁文件。

禁止运行 PPO，除非后续任务明确授权。

---

# 2. 输入数据

使用：

## HLA 原始天气

来源：

已有通过审计的数据链。

包括：

- D222 原始数据；
- 已确认的 rainfall source selection；
- HLA 2004–2013 fitting period。

---

## 天气增强配置

参考 YC 已验证流程：

包括：

- 2004–2013 fitting period；
- weather statistics fitting；
- CLI生成；
- WGEN candidate generation；
- candidate QA。

---

# 3. Phase A：天气源冻结

首先生成：

```
results/hla_weather_enhancement_029/source_freeze/
```

保存：

- 输入文件哈希；
- 来源说明；
- 日期范围；
- 缺失处理方式；
- rainfall source。

生成：

```
source_provenance.json
```

---

# 4. Phase B：天气统计拟合

基于：

2004–2013 HLA fitting weather

生成：

- 月统计参数；
- WGEN输入参数；
- CLI配置。

输出：

```
results/hla_weather_enhancement_029/weather_fitting/
```

---

# 5. Phase C：WGEN候选生成

生成随机天气候选。

要求：

- 保持已有随机天气方法一致；
- 不改变 YC 方法；
- 保存随机种子；
- 保存candidate编号。

输出：

```
results/hla_weather_enhancement_029/wgen_candidates/
```

---

# 6. Phase D：质量控制

逐候选检查：

## 完整性

检查：

- 日期连续；
- 无缺失；
- 文件格式正确。

## 气候统计

比较：

observed fitting period

vs

generated candidates

检查：

- precipitation；
- SRAD；
- Tmax；
- Tmin。

## 极端事件

检查：

- 极端降水；
- 长期干旱；
- 不合理常数天气。

---

# 7. Gate 输出

生成：

```
results/hla_weather_enhancement_029/final_gate.json
```

格式：

```json
{
  "task":"029",
  "site":"HLA",
  "purpose":"WEATHER_ENHANCEMENT_RESUME",

  "source_audit_pass":true,
  "weather_modified":false,
  "wgen_executed":false,
  "dssat_executed":false,
  "ppo_executed":false,

  "candidate_pool_status":"",
  "recommendation":""
}
```

---

# 8. 中文实验报告

生成：

```
docs/hla_weather_enhancement_029.md
```

必须说明：

1. HLA天气来源；
2. 为什么允许进入天气增强；
3. fitting weather构建方式；
4. WGEN配置；
5. candidate QA结果；
6. 是否允许进入下一阶段PPO。

---

# 9. 停止条件

本任务完成后停止。

禁止：

- 运行PPO；
- 修改实验参数；
- 推进FQ；
- 修改SY/LC冻结结果。

下一阶段需要单独授权。
