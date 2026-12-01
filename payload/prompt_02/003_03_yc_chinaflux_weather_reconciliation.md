# 003_03 YC ChinaFLUX 多时间尺度气象数据对齐与 WGEN 拟合候选数据重建

## 任务背景

当前 YC/YCA 的 WGEN 路线在 `003_02` 停止于 `BLOCKED_WEATHER_INTEGRITY`。原因不是现有 `.WTH` 文件格式错误，而是用于构建这些 `.WTH` 的原始天气数据存在缺测和不可靠填补：

- 2004 年旧降雨源数据大量空白，被旧预处理流程转为 0，导致旧 `.WTH` 年降雨仅约 67.4 mm。
- 2004–2013 的 SRAD/TMAX/TMIN 原始源数据也存在不同程度缺测并被均值填补。
- 因此不能直接利用旧 `.WTH` 拟合 WGEN `.CLI`。

现在已取得国家生态科学数据中心 / ChinaFLUX 的 YC 气象数据：

- `YCA_M_30min.zip`
- `YCA_M_daily.zip`
- `YCA_M_monthly.zip`
- `YCA_M_yearly.zip`

这些文件覆盖 2003–2010。

本任务的目标不是立即生成 `.CLI`，而是先利用 ChinaFLUX 多时间尺度产品，对 2004–2010 的天气进行独立重建和质量核验，形成一个可追溯的 `YC weather for WGEN fitting` 候选数据集，并明确剩余缺测和可用的 WGEN 拟合年份窗口。

---

# 关键执行要求

## 1. 严格限制任务范围

1. 仅处理 YC/YCA 气象数据。
2. 不修改 LC、SY、HL、FQ。
3. 不修改 PPO 算法、reward、action space、observation、训练步数和现有生产配置。
4. 不覆盖现有 `CNYC*.WTH`、`.CLI`、FileX 或历史结果。
5. 本轮不运行 PPO。
6. 本轮原则上不生成最终 `.CLI`；只有完成本任务全部 QC 后提出下一步建议。
7. 所有新生成的数据必须进入独立目录，不得写回生产 DSSAT 输入目录。
8. 文档、实验记录、结论主体使用中文；文件名、路径、变量名、代码块、字段名保持英文。

---

## 2. 输入数据放置与来源登记

优先在项目内查找以下四个原始压缩包。如果尚未放入项目，请创建：

`data/external/yc_chinaflux/raw/`

并要求用户将以下文件原样放入该目录：

- `YCA_M_30min.zip`
- `YCA_M_daily.zip`
- `YCA_M_monthly.zip`
- `YCA_M_yearly.zip`

禁止修改原始压缩包。

对四个 zip 计算并记录：

- 文件大小
- SHA256
- 文件数量
- 年份覆盖
- 内部 Excel 文件名

输出：

`results/yc_chinaflux_weather_reconciliation/source_inventory.json`

来源信息记录为：

- 数据源：ChinaFLUX / 国家生态科学数据中心
- 站点：YC/YCA 禹城站
- 数据期：2003–2010
- 官方资源页：https://www.nesdc.org.cn/otherProject/index?menuId=station&projectId=1047

---

## 3. 先独立验证本任务已发现的两个重要现象

不要直接相信 prompt 中的数字，必须用代码重新计算并保存证据。

### 3.1 2004 年降水

分别计算：

1. `YCA_M_30min` 2004 年降水量的有效 30 min 记录之和。
2. `YCA_M_daily` 2004 年日降水有效值之和。
3. `YCA_M_monthly` 2004 年 12 个月降水之和。
4. `YCA_M_yearly` 2004 年年降水。
5. 旧 YC `CNYC0401.WTH` 的年降水。

报告各自结果及差异。

预期需要验证的现象是：

- ChinaFLUX 2004 年降水约 846 mm。
- 旧 YC `.WTH` 约 67.4 mm。

如果重新计算不支持该结论，以实际计算结果为准。

### 3.2 日值降水是否存在聚合异常

重点检查 2003–2010 每一年：

- `sum(daily RAIN)`
- `sum(monthly RAIN)`
- `yearly RAIN`
- `sum(30min RAIN valid values)`

生成：

`results/yc_chinaflux_weather_reconciliation/cross_scale_precipitation_check.csv`

特别检查 2007 年。当前预审发现 2007 日值降水可能与 30 min / monthly / yearly 严重不一致。

如果确认：

- 不得使用 `YCA_M_daily` 的日降水列作为统一主数据源；
- 必须在报告中记录该异常；
- 30 min 数据作为逐日降水重建的优先数据源；
- monthly/yearly 仅用于跨尺度 QC，不可反推并任意分配到每天。

---

## 4. 建立 30 min 数据完整性审计

对 2003–2010 每年检查：

- 理论记录数：365 × 48；闰年 366 × 48。
- 实际记录数。
- 日期时间是否连续。
- 是否有重复时间戳。
- 每个 DSSAT 候选变量的 `-99999`、空值、NaN 数量和比例。
- 缺测是否连续成段。

重点变量：

- `近地面空气温度`
- `冠层上方空气温度`
- `太阳辐射`
- `降水量`

输出：

`results/yc_chinaflux_weather_reconciliation/half_hour_integrity.csv`

另外输出逐日缺测清单：

`results/yc_chinaflux_weather_reconciliation/missing_daily_intervals.csv`

禁止把 `-99999` 当作 0。

---

## 5. 温度传感器选择必须先确认，禁止凭字段名猜测

DSSAT 需要每日 `TMAX`、`TMIN`。

ChinaFLUX 数据同时存在：

- `近地面空气温度`
- `冠层上方空气温度`

必须先调查并记录两个字段对应的测量高度和物理含义。

可参考：

- 国家生态科学数据中心元数据；
- ChinaFLUX 数据说明；
- 相关 ChinaFLUX 数据集文献/说明中 YC 的传感器安装高度。

已知公开资料曾记录 YC 常规气象系统存在约 2 m 和 1 m 两层空气温度观测，但必须自行核实本数据产品字段与高度的对应关系，不能直接假定。

输出：

`results/yc_chinaflux_weather_reconciliation/temperature_sensor_mapping.json`

### 决策规则

- 若能够确认某一字段对应标准或更适合 DSSAT 的约 2 m 气温，则将该字段作为主候选。
- 若映射无法被可靠确认：
  - 不擅自选字段；
  - 同时生成两套候选统计比较；
  - 最终状态标记 `BLOCKED_TEMPERATURE_SENSOR_MAPPING`；
  - 等用户确认后再进入最终天气文件构造。

---

## 6. 从 30 min 数据重建 DSSAT 日尺度候选变量

只在传感器映射明确后生成主候选。

### 6.1 TMAX / TMIN

对每天 48 个半小时记录：

```text
TMAX = 当日有效空气温度最大值
TMIN = 当日有效空气温度最小值
```

如果当天温度存在缺测：

- 不允许静默插值；
- 记录有效记录数和缺测数；
- 根据缺测位置决定该日是否可用；
- 本轮先保留 QC 标志，不自动补值。

### 6.2 RAIN

30 min `降水量` 单位为 mm。

候选日降水：

```text
RAIN = 当日有效 30 min 降水量之和
```

但：

- 任一日若存在 `-99999`，必须标记 `rain_incomplete=true`。
- 不得自动把缺测区间当作 0。
- 不得利用 monthly/yearly 降水总量随意按比例分配到日尺度。
- `YCA_M_daily` 降水仅作为参考，不作为绝对真值，因为需要先验证跨尺度聚合一致性。

### 6.3 SRAD

30 min `太阳辐射` 单位为 `W m-2`。

在确认该字段代表每 30 min 平均短波辐射通量后，将其积分成 DSSAT 所需的 `MJ m-2 d-1`：

```text
SRAD = Σ(SRAD_30min × 1800) / 1e6
```

即：

```text
SRAD = Σ(SRAD_30min) × 0.0018
```

同时独立用日值产品交叉检查：

```text
SRAD_check = 日平均太阳辐射(W m-2) × 0.0864
```

两种方法应基本一致。

如果元数据无法确认 30 min 数值的时间代表方式，不得直接完成转换，应报告阻塞。

---

## 7. 生成候选日天气表，但禁止覆盖正式 WTH

输出：

`results/yc_chinaflux_weather_reconciliation/yc_chinaflux_daily_candidate_2003_2010.csv`

至少包含：

- `date`
- `year`
- `doy`
- `TMAX`
- `TMIN`
- `SRAD`
- `RAIN`
- `temp_valid_count`
- `srad_valid_count`
- `rain_valid_count`
- `rain_incomplete`
- `source_temperature_field`
- `source_dataset`
- `qc_status`

对 2004–2010 另外输出：

`results/yc_chinaflux_weather_reconciliation/yc_wgen_candidate_2004_2010.csv`

注意：

- 这只是 WGEN fitting candidate。
- 不是正式 DSSAT `.WTH`。
- 不得覆盖旧天气文件。

---

## 8. 与旧 YC 天气逐日比较

针对 2004–2010：

将新的 ChinaFLUX 候选日天气与当前项目中的 `CNYCyy01.WTH` 按 `date/DOY` 对齐。

分别比较：

### RAIN

- 年总量
- 月总量
- 雨日数
- 最大日降雨
- 最大连续无雨天数
- 逐日差异

### TMAX / TMIN

- mean bias
- MAE
- RMSE
- Pearson correlation
- 每年差异分布

### SRAD

- mean bias
- MAE
- RMSE
- Pearson correlation

输出：

`results/yc_chinaflux_weather_reconciliation/old_vs_chinaflux_daily_comparison.csv`

并明确指出旧数据中哪些日期属于：

- 原观测一致
- 旧流程均值填补
- 旧降雨空白转 0
- ChinaFLUX 本身也缺测
- 无法判断

---

## 9. 不要马上“修复”所有缺值

本轮的目的首先是确定可靠数据范围。

特别对降水：

1. 列出 ChinaFLUX 30 min 中含 `-99999` 的所有日期和缺失半小时数量。
2. 查看 ChinaFLUX daily/monthly/yearly 同日/月/年是否提供有效信息。
3. 检查旧 YC 原始数据在这些日期是否有可信观测。
4. 只有存在独立、可追溯的有效观测，才能用来替换。
5. 如果没有可靠的日尺度证据，保持 missing，不得猜测。

输出：

`results/yc_chinaflux_weather_reconciliation/unresolved_weather_gaps.csv`

---

## 10. 评估 WGEN 拟合年份方案

当前训练年份是：

```text
2004–2013
```

ChinaFLUX 新数据只覆盖：

```text
2003–2010
```

因此本轮必须比较至少两个方案，但不得自行进入最终 `.CLI` 生成。

### Option A：ChinaFLUX-only train subset

```text
2004–2010
```

特点：

- 7 年。
- 全部属于原 PPO train 年份。
- 不使用 2014–2023 validation。
- 数据来源一致。
- 需要首先解决其中残余降水缺测日。

### Option B：Hybrid full train window

```text
2004–2013
```

特点：

- 2004–2010 使用 ChinaFLUX 重建。
- 2011–2013 仍需要另一个可信来源或可追溯修复方案。
- 在 2011–2013 未解决前不能宣称完整。

报告比较：

- 可用年份数
- 各变量缺测比例
- 是否满足 WGEN 参数估计需求
- 数据来源一致性
- 是否引入 validation/test 信息
- 实现成本和风险

输出：

`results/yc_chinaflux_weather_reconciliation/wgen_fit_window_options.json`

不得因为 2004–2010 有 7 年就自动生成 `.CLI`；先由用户确认拟合窗口。

---

## 11. Gate 与最终状态

本任务最终只允许以下状态之一：

### `PASS_CHINAFLUX_RECONCILIATION`

条件：

- 四套数据均成功解析；
- 跨尺度 QC 完成；
- 2004 年旧降雨问题获得清晰证据；
- 温度传感器映射确认；
- 30 min → 日尺度 TMAX/TMIN/SRAD/RAIN 方法验证；
- 残余缺测日期全部列明；
- 形成可信的 WGEN fitting candidate；
- 尚未覆盖生产天气、未生成最终 `.CLI`。

### `BLOCKED_TEMPERATURE_SENSOR_MAPPING`

无法确认气温字段测量高度/适用性。

### `BLOCKED_CHINAFLUX_INTERNAL_INCONSISTENCY`

ChinaFLUX 的 30min/daily/monthly/yearly 数据存在无法解释且会影响 DSSAT 变量构造的系统不一致。

### `BLOCKED_PRECIPITATION_GAPS`

降水缺测范围使候选 WGEN fitting 数据仍不具备可接受完整性。

任何 BLOCKED 状态都必须停止，不得为了完成任务人工猜值。

---

## 12. 需要生成的文档与结果

### docs

生成中文：

- `docs/yc_chinaflux_weather_reconciliation.md`
- `docs/yc_chinaflux_weather_reconciliation.pptx`

报告必须包含：

1. 数据来源和文件清单。
2. 2004 年降水证据链。
3. 四种时间尺度的内部一致性。
4. 温度传感器映射。
5. DSSAT 变量转换方法。
6. 缺测与异常记录。
7. 新旧天气比较。
8. WGEN 拟合窗口 Option A / B。
9. 最终 Gate 结论。
10. 下一步建议。

### 实验日志

- `results/yc_chinaflux_weather_reconciliation/experiment_log.md`

使用中文记录：

- 执行步骤
- 发现的问题
- 失败尝试
- 数据处理决策
- 尚未解决的问题

### 脚本

建议创建：

- `scripts/reconcile_yc_chinaflux_weather.py`

代码必须可重复运行，不得依赖手工修改 Excel。

---

## 13. Git 与 GitHub

1. 执行前记录当前 branch、HEAD、git status。
2. 只提交本任务新增/修改的文件。
3. 不把无关既有修改带入 commit。
4. 完成本地 commit，建议 message：

```text
chore: reconcile YC ChinaFLUX weather data for WGEN
```

5. 按项目 `AGENTS.md` 执行。
6. 未经用户明确许可，不得 push GitHub。
7. 在最终回复中给出待批准的 push 命令。
8. 若用户批准 push，再备份本轮关键脚本、报告和结果清单到 GitHub。

---

## 14. 本轮禁止事项

- 禁止启动 PPO。
- 禁止修改冻结 LC/SY。
- 禁止修改 HL/FQ。
- 禁止覆盖现有 YC `.WTH`。
- 禁止生成并部署最终 `.CLI`。
- 禁止把 `-99999` 当 0。
- 禁止使用 2014–2023 validation 来补 2004–2013。
- 禁止仅凭 yearly/monthly 总量反推缺失日期的日降水。
- 禁止只使用 `YCA_M_daily` 降水而跳过跨尺度 QC。
- 禁止在没有传感器高度证据时拍脑袋选择温度字段。

---

# 最终回复格式

Codex 执行完成后用中文简要汇报：

1. 四套 ChinaFLUX 文件是否全部成功解析。
2. 2004 ChinaFLUX 年降水与旧 WTH 年降水分别是多少。
3. 30min / daily / monthly / yearly 的降水是否一致；异常年份有哪些。
4. 最终采用哪个空气温度字段以及依据。
5. 2004–2010 能否生成完整的 DSSAT 日尺度候选天气。
6. 仍有哪些 unresolved gaps。
7. Option A（2004–2010）和 Option B（2004–2013）的可行性判断。
8. 最终 Gate 状态。
9. 新增/修改文件。
10. Git commit / push 状态。
11. 下一步最小任务。

