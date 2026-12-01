# 037 HLA FIELD 坐标缺失的功能影响审计

## 0. 任务目标

本任务只回答一个问题：

> HLA 当前 runtime 中 `FIELD` 坐标被 native DSSAT 解析为 `-999 / -99 / -99`，这究竟只是 warning / metadata 问题，还是会实际影响 runtime WGEN、作物模拟或强化学习训练？

本任务**不修坐标、不重建环境、不编译、不打补丁**。

---

## 1. 已知背景

032/033 已确认：

- HLA 使用 `WTHER=W` 可以完成 runtime WGEN 作物季运行；
- `CNHL.CLI` 被实际读取；
- `RSEED1=101` 可生成并复现 135 天 RAIN / SRAD / TMAX / TMIN；
- HLA FileX 测试副本可以写入：
  - XCRD = 126.90000
  - YCRD = 47.45000
  - ELEV = 234.0
- 但 native `DSSAT48.INP/INH` 仍显示：
  - longitude = -999
  - latitude = -99
  - elevation = -99
- `WARNING.OUT` 有 FIELD 坐标读取/传递 warning；
- 现有 Python wrapper 并未丢失坐标，失效发生在 native FIELD 解析/传递层；
- 旧 YC runtime 也存在同类 warning，但 runtime WGEN 仍可运行。

035/036 已确认旧 PDI runtime 的精确源码和构建合同无法在当前项目边界内恢复。

因此本任务**不再修 runtime**，只判断该坐标 warning 是否阻塞 HLA 主线。

---

## 2. 严格边界

禁止：

- 修改现有 runtime；
- 修改 `/opt/dssat_pdi`；
- 修改正式 HLA FileX；
- 修改 WTH / CLI / D222；
- 编译；
- 打补丁；
- 运行 PPO；
- 多 seed；
- 大规模天气 QA；
- 重新审计旧 PDI 源码来源。

允许：

- 只读检查项目内保存的 DSSAT 上游源码；
- 只读检查已有运行日志、INP/INH、INFO/WARNING；
- 只读追踪变量引用；
- 必要时运行一次与 032 相同的极小 HLA smoke，仅用于确认运行输出，不做任何参数筛选。

---

## 3. 核心问题 A：FIELD 坐标是否进入 WGEN

在项目内已有 DSSAT 源码中，追踪：

```text
XCRD
YCRD
ELEV
```

以及可能的等价变量名。

重点检查：

1. `WEATHR`
2. `WGEN`
3. `WGENIN`
4. CLI读取逻辑
5. SRAD/TMAX/TMIN/RAIN 生成逻辑
6. 纬度/海拔参与的天气生成公式

回答：

- runtime WGEN 使用的是 FIELD 坐标，还是 `CNHL.CLI` 中的站点气候信息？
- `CNHL.CLI` 中的 LAT / ELEV 是否独立进入 WGEN？
- FIELD 坐标缺失是否会改变 RAIN/SRAD/TMAX/TMIN 的生成？

输出：

```text
results/hla_coordinate_impact_037/wgen_coordinate_dependency.csv
```

字段至少：

- variable
- source_file
- routine
- read_from
- used_by_wgen
- evidence
- conclusion

---

## 4. 核心问题 B：FIELD 坐标是否进入作物生长计算

追踪 `XCRD / YCRD / ELEV` 是否被下游模块使用，包括但不限于：

- 日长 / 光周期；
- 太阳高度 / 辐射；
- 温度修正；
- 蒸散；
- 作物发育；
- 水分平衡；
- 氮循环；
- 其他地理修正。

不要泛泛而谈，必须基于项目内保存的源码或运行证据。

输出：

```text
results/hla_coordinate_impact_037/crop_coordinate_dependency.csv
```

---

## 5. 核心问题 C：warning 的实际后果

读取 032/033 的：

- `WARNING.OUT`
- `INFO.OUT`
- `DSSAT48.INP`
- `DSSAT48.INH`
- daily weather capture
- season termination status

判断 warning 是否导致：

- 模型退化到默认坐标；
- 跳过某些计算；
- 使用 CLI/WTH 中替代信息；
- 仅记录缺失元数据；
- 触发任何 fatal / fallback / branch change。

如果源码不足以证明：

标记：

```text
UNRESOLVED_FROM_AVAILABLE_SOURCE
```

不要猜。

---

## 6. 允许的最小运行确认

只有在静态证据不足时，允许复用 032 配置做**一次** HLA 2007 / GPCC_RAW / seed101 smoke：

- 不改 runtime；
- 不改坐标；
- 不改 CLI；
- 不跑 PPO。

只记录：

- 是否出现 warning；
- 是否完整完成季节；
- 是否成功捕获四天气变量；
- 是否有 fatal/error；
- 是否有其它模块报告坐标依赖问题。

不做 A/B，不筛 seed。

---

## 7. 最终科学判定

输出：

```text
results/hla_coordinate_impact_037/final_gate.json
```

至少包含：

```json
{
  "task": "037",
  "purpose": "HLA_FIELD_COORDINATE_FUNCTIONAL_IMPACT_AUDIT",
  "runtime_modified": false,
  "build_executed": false,
  "patch_applied": false,
  "ppo_executed": false,

  "wgen_affected_by_field_coordinates": "",
  "crop_model_affected_by_field_coordinates": "",
  "warning_severity": "",
  "formal_training_blocked_by_coordinate_issue": "",
  "status": "",
  "recommended_next_step": ""
}
```

允许状态：

`warning_severity`

- `WARNING_ONLY`
- `FUNCTIONALLY_RELEVANT`
- `UNRESOLVED`

`formal_training_blocked_by_coordinate_issue`

- `true`
- `false`
- `unresolved`

---

## 8. 放行规则

### 若证据支持：

```text
warning_severity = WARNING_ONLY
formal_training_blocked_by_coordinate_issue = false
```

则：

```text
status = PASS
recommended_next_step = HLA_MULTI_SEED_WGEN_PILOT_AND_WEATHER_QA
```

并明确记录：

> FIELD 坐标 warning 保留为已知 runtime 限制，不再阻塞 HLA 天气增强主线。

### 若发现坐标实际影响 WGEN 或作物关键计算：

```text
status = BLOCKED
```

并明确指出具体受影响模块，不再泛化审计。

### 若源码证据不足：

```text
status = PARTIAL
```

但必须说明：

- 已确认不受影响的部分；
- 尚未确认的最小风险；
- 是否值得继续阻塞正式实验。

---

## 9. 中文报告

生成：

```text
docs/hla_field_coordinate_functional_impact_037.md
```

必须回答：

1. FIELD 的 `XCRD/YCRD/ELEV` 是否被 runtime WGEN实际使用？
2. `CNHL.CLI` 中的 LAT/ELEV 是否独立承担 WGEN 所需地理信息？
3. FIELD 坐标是否参与作物生长/水氮模拟关键计算？
4. 032/033 的坐标 warning 是否只是 warning？
5. 这个问题是否应该继续阻塞 HLA 多 seed WGEN pilot？
6. 是否可以停止坐标源码考古，直接进入天气 QA 主线？

---

## 10. 停止条件

完成上述功能影响判定后立即停止。

不要修坐标。
不要重新构建环境。
不要重新追踪旧 PDI 源码。
不要做 YC。
不要跑 PPO。
