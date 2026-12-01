# 028 LCA WTH 天气来源追踪审计

## 0. 任务目标

本任务针对 LCA（栾城站）当前实验使用天气文件进行只读来源追踪。

026 五站降水语义审计发现：

- 五站原始 D222 均使用 `20-20合计(mm)` 字段；
- HLA、FQA、YCA、SYA 的主线 WTH 中，原始 D222 非空日降水值保持一致；
- LCA 存在特殊情况：

  - 447 个原始 D222 非空日期与当前 WTH 降水值不同；
  - 600 个原始 D222 空白日期在当前 WTH 中存在非零 RAIN。

目前未知：

这些变化是否来自：

1. 已记录的数据清洗；
2. 缺失值填补；
3. 天气增强；
4. 历史实验专用天气文件；
5. 其他处理步骤。

本任务目标：

追踪 LCA 从原始 D222 到最终实验 WTH 的完整 provenance。

---

# 1. 严格禁止

禁止：

- 修改任何天气文件；
- 修改 D222；
- 修改 WTH；
- 重新生成天气；
- 运行 WGEN；
- 运行 DSSAT；
- 运行 PPO。

只做：

`WEATHER_PROVENANCE_TRACE_ONLY`

---

# 2. 输入范围

优先读取：

## 原始数据

- LCA D222 原始文件

## 当前实验文件

查找：

- LCA 使用的 WTH；
- weather preprocessing 输出；
- weather cleaning 输出；
- weather augmentation 输出；
- provenance 文件；
- 实验配置文件。

## 项目记录

查找：

- `docs/`
- `results/`
- git history
- commit message
- 实验报告

关键词：

```
LCA
LCA weather
LCA WTH
LCA rainfall
LCA precipitation
weather preprocessing
clean
fill
augmentation
WGEN
```

---

# 3. 建立天气来源链

目标建立：

```
LCA D222
    ↓
中间处理文件1
    ↓
中间处理文件2
    ↓
最终 WTH
    ↓
实验使用版本
```

记录每一步：

- 文件名；
- 路径；
- 时间；
- git commit（如果存在）；
- 修改内容；
- 修改原因。

输出：

`results/lca_wth_provenance_028/lca_weather_chain.csv`

---

# 4. 数值差异定位

## A. 447个非空日期差异

逐日比较：

D222：

```
date
RAIN_d222
```

VS

WTH：

```
date
RAIN_wth
```

输出：

`results/lca_wth_provenance_028/lca_changed_nonmissing_days.csv`

统计：

- 最大差值；
- 平均差值；
- 差异日期范围；
- 是否集中年份。

---

## B. 600个空白日非零

检查：

D222：

```
RAIN = blank
```

WTH：

```
RAIN > 0
```

输出：

`results/lca_wth_provenance_028/lca_blank_to_rain_days.csv`

统计：

- 来源文件；
- 处理步骤；
- 是否有填补记录。

---

# 5. 查找填补/增强记录

重点检查：

是否存在：

- interpolation；
- gap filling；
- weather reconstruction；
- WGEN；
- synthetic weather；
- random weather。

如果发现：

必须记录：

- 方法；
- 参数；
- 日期范围；
- 是否用于最终实验。

---

# 6. 判断状态

生成：

`results/lca_wth_provenance_028/final_gate.json`

格式：

```json
{
  "task":"028",
  "site":"LCA",
  "purpose":"WEATHER_PROVENANCE_TRACE_ONLY",
  "weather_modified":false,
  "wgen_executed":false,
  "dssat_executed":false,
  "ppo_executed":false,
  "source_chain_status":"",
  "changed_values_explained":"",
  "blank_to_rain_explained":"",
  "final_recommendation":""
}
```

状态：

`source_chain_status`

- COMPLETE
- PARTIAL
- UNRESOLVED

---

# 7. 中文报告

生成：

`docs/lca_wth_provenance_trace_028.md`

必须回答：

1. LCA 当前实验 WTH 来自哪里？
2. 是否仍基于 D222？
3. 447个变化值来自哪里？
4. 600个空白转非零来自哪里？
5. 是否有实验记录支持？
6. 是否需要重新处理LCA？
7. 是否影响论文方法描述？

---

# 8. 停止条件

完成来源追踪后停止。

禁止：

- 修改数据；
- 修复数据；
- 重新训练；
- 重新运行模拟。
