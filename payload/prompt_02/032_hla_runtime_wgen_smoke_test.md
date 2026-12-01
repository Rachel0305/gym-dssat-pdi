# 032 HLA runtime WGEN isolated smoke test

## 0. 任务目标

本任务验证 HLA 是否可以在隔离环境中调用 DSSAT runtime WGEN。

031 已确认：

- HLA runtime WGEN 在机制上有条件可行；
- YC流程不能直接复制；
- 需要建立 HLA 专用 weather probe。

本任务目标：

验证最小闭环：

```
HLA FileX 副本
        ↓
WTHER=W
        ↓
CNHL.CLI
        ↓
DSSAT runtime WGEN
        ↓
逐日天气状态捕获
```

本任务不是正式天气增强训练。

---

# 1. 严格禁止

禁止：

- 修改正式 HLA FileX；
- 修改历史 WTH；
- 修改 D222；
- 修改 029 冻结天气情景；
- 运行 PPO；
- 开展大规模 seed 实验。

允许：

- 创建隔离测试目录；
- 修改测试副本；
- 单年份、单seed smoke。

---

# 2. 建立隔离测试环境

创建：

```
results/hla_runtime_wgen_smoke_032/
```

保存：

- 输入文件路径；
- SHA256；
- 修改前后 FileX；
- CLI哈希；
- seed配置。

---

# 3. HLA FileX 检查

检查：

- WSTA；
- WTHER；
- CLI路径；
- 作物年份；
- 土壤和站点绑定。

要求：

仅在测试副本中：

```
WTHER=W
```

原始文件保持不变。

---

# 4. runtime WGEN smoke

如果现有运行入口支持：

运行：

- 一个HLA作物年份；
- 一个weather seed；
- 一个隔离副本。

记录：

1. DSSAT是否启动WGEN；
2. 是否读取CNHL.CLI；
3. 是否生成runtime天气；
4. 是否捕获：

```
RAIN
SRAD
TMAX
TMIN
```

---

# 5. 坐标检查

重点检查：

HLA FileX：

- latitude
- longitude
- elevation

与：

CNHL.CLI

是否一致。

记录：

- 输入值；
- DSSAT实际解析值；
- 是否仍为 -99 占位。

---

# 6. seed复现性

检查：

同一：

- site
- seed
- CLI
- crop configuration

是否可以获得一致runtime天气。

记录：

- RSEED1；
- 输出天气摘要；
- hash。

---

# 7. 输出文件

生成：

```
docs/hla_runtime_wgen_smoke_032.md
```

以及：

```
results/hla_runtime_wgen_smoke_032/final_gate.json
```

格式：

```json
{
  "task":"032",
  "site":"HLA",
  "purpose":"RUNTIME_WGEN_SMOKE_TEST",
  "formal_training":false,
  "ppo_executed":false,
  "status":""
}
```

status:

- PASS
- PARTIAL
- FAIL

---

# 8. 停止条件

完成：

- runtime WGEN验证；
- 天气捕获检查；
- 坐标检查；
- seed检查。

之后停止。

禁止：

- 正式PPO训练；
- 大规模天气增强；
- 修改历史实验。
