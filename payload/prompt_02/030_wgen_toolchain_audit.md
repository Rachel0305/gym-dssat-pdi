# 030 WGEN WeatherMan 全年运行入口审计

## 0. 任务目标

本任务针对 HLA 天气增强流程中 WGEN 候选生成阶段进行只读工具链审计。

029 已完成：

- HLA 五种降水敏感性轨道冻结；
- 2004–2013 fitting weather生成；
- 月统计参数计算；
- `CNHL.CLI`生成；
- 静态质量检查。

当前阻断：

项目内没有找到可验证的全年 WGEN/WeatherMan运行入口。

本任务目标：

确认项目中是否存在完整的：

```
weather statistics / CLI
        ↓
WGEN 或 WeatherMan
        ↓
全年随机天气
        ↓
DSSAT WTH
```

运行链。

---

# 1. 严格禁止

禁止：

- 修改天气数据；
- 修改CLI；
- 修改D222；
- 修改历史WTH；
- 生成新的随机天气；
- 运行DSSAT；
- 运行PPO。

本任务类型：

`WGEN_TOOLCHAIN_AUDIT_ONLY`

---

# 2. 检查范围

## 项目文件

检查：

- `scripts/`
- `tools/`
- `external/`
- `dssat/`
- `weather/`
- `results/`
- `docs/`

关键词：

```
WGEN
WeatherMan
WEATHERMAN
CLI
CN*.CLI
WTH
random weather
generator
weather generator
```

---

# 3. 检查可执行程序

寻找：

- WGEN executable；
- WeatherMan executable；
- DSSAT附带天气工具；
- Python wrapper；
- batch/script入口。

记录：

- 文件路径；
- 文件版本；
- 哈希；
- 调用方式。

输出：

```
results/wgen_toolchain_audit_030/executable_inventory.csv
```

---

# 4. 检查YC已有流程

重点追踪：

YC天气增强中：

- candidate生成脚本；
- WGEN调用；
- seed设置；
- 输出文件。

回答：

YC是否真正使用：

```
CLI → WGEN → WTH
```

还是其他方法。

输出：

```
results/wgen_toolchain_audit_030/yc_pipeline_trace.csv
```

---

# 5. 检查历史记录

搜索：

- git commit；
- 实验报告；
- README；
- AGENTS.md；
- shell/bat脚本。

关键词：

```
WGEN
WeatherMan
candidate
seed
weather generation
```

记录：

- commit；
- 时间；
- 文件；
- 说明。

---

# 6. 输出判断

生成：

```
results/wgen_toolchain_audit_030/final_gate.json
```

格式：

```json
{
  "task":"030",
  "purpose":"WGEN_TOOLCHAIN_AUDIT_ONLY",
  "weather_modified":false,
  "wgen_executed":false,
  "dssat_executed":false,
  "ppo_executed":false,
  "full_year_wgen_entry_status":"",
  "yc_pipeline_status":"",
  "recommendation":""
}
```

状态：

`full_year_wgen_entry_status`

- FOUND
- PARTIAL
- NOT_FOUND

---

# 7. 中文报告

生成：

```
docs/wgen_toolchain_audit_030.md
```

必须回答：

1. 项目是否已有全年WGEN入口？
2. WeatherMan是否存在？
3. YC过去的天气增强到底使用什么流程？
4. 是否可以直接迁移到HLA？
5. 如果不存在，下一步需要补充什么？

---

# 8. 停止条件

完成工具链审计后停止。

禁止：

- 安装外部软件；
- 下载未知程序；
- 修改项目；
- 生成天气；
- 训练模型。
