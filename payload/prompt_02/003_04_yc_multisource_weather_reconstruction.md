# 003_04 YC 多源官方气象数据重建 2004–2013 WGEN 拟合候选天气

## 一、任务背景

YC/YCA 的天气增强路线已经完成以下审计：

1. 当前 `055_00` 使用 2004–2013 历史 `.WTH` 年份抽样，未启用 WGEN。
2. 旧 YC 天气源存在缺测和不可靠填补，不能直接用于 WGEN `.CLI` 参数估计。
3. 003_03 已成功解析 ChinaFLUX 2003–2010 的 30 min / daily / monthly / yearly 四套数据。
4. ChinaFLUX 2004 年降水约 846.2 mm，而旧 `CNYC0401.WTH` 仅约 67.4 mm，旧 2004 降雨明显不完整。
5. ChinaFLUX 30 min 温度和 SRAD 基本完整；降雨有 43 天包含缺测，其中 8 天已有可追溯旧源观测，仍有 35 天未解决。
6. ChinaFLUX 导出温度字段与传感器高度尚未完成映射，因此 003_03 最终状态为：
   - `BLOCKED_TEMPERATURE_SENSOR_MAPPING`
   - 次级阻塞：`BLOCKED_PRECIPITATION_GAPS`
7. 目前已新增下载并放入：
   `data/external/yc_chinaflux/raw/`
   的两套禹城站官方同站点数据：
   - “1998–2006 年山东禹城站气象和太阳辐射监测数据”
   - “禹城站 2005–2022 年大气环境要素观测数据集”

这些新数据与 ChinaFLUX 2003–2010 存在重叠，可用于：
- 解析温度字段与高度的对应关系；
- 补充 ChinaFLUX 降雨缺口；
- 为 2011–2013 提供可信天气来源；
- 最终重建完整的 2004–2013 train-only WGEN fitting weather candidate。

本轮仍然**不生成最终 `.CLI`，不启用 WGEN，不启动 PPO**。先把天气数据本身做干净。

---

# 二、核心目标

构建一套可追溯、仅使用训练期 2004–2013 信息的：

`YC weather for WGEN fitting candidate`

包含 DSSAT/WGEN 所需的逐日：

- `RAIN`
- `TMAX`
- `TMIN`
- `SRAD`

并保证：

1. 2004–2013 每一天都有明确的数据来源或明确 unresolved 标记；
2. 每个变量都能追溯到具体官方数据源；
3. 不使用 2014–2023 validation 信息；
4. 不使用 monthly/yearly 总量人为拆分成日值；
5. 不把缺测自动当 0；
6. 不覆盖现有生产 `.WTH`；
7. 只有全部数据 Gate 通过后，才允许进入下一轮 `.CLI → WGEN pilot`。

---

# 三、关键执行要求

## 1. 范围保护

1. 仅处理 YC/YCA。
2. 不修改 LC、SY。
3. 不修改 HL、FQ。
4. 不修改 PPO、reward、action space、observation、训练步数。
5. 不修改/覆盖现有 `CNYC*.WTH`、FileX、SOL、CUL、旧 `.CLI`。
6. 不启动 DSSAT WGEN。
7. 不启动 PPO。
8. 新数据和候选 `.WTH` 只能写入：
   `results/yc_multisource_weather_reconstruction/`
9. 所有文档与实验记录主体使用中文；文件名、路径、变量名、字段名、代码块保持英文。

---

# 四、先做数据源自动盘点，禁止凭文件名猜

扫描：

`data/external/yc_chinaflux/raw/`

识别并分类至少以下数据产品：

A. ChinaFLUX 2003–2010：
- 30 min
- daily
- monthly
- yearly

B. 禹城站 1998–2006 气象和太阳辐射监测数据

C. 禹城站 2005–2022 大气环境要素观测数据

要求：

1. 读取 Excel/CSV/PDF/README/元数据说明。
2. 记录每个产品：
   - 文件名
   - SHA256
   - 时间覆盖
   - 时间分辨率
   - 变量名称
   - 变量单位
   - 缺测编码
   - 观测高度（如有）
   - 是否为原始观测、质控数据、插补数据或统计产品
3. 不得把“同一个站点不同产品”表述为“完全独立观测”，除非元数据明确支持。使用“同站点多源/多产品交叉验证”。

输出：

`results/yc_multisource_weather_reconstruction/source_inventory.csv`

`results/yc_multisource_weather_reconstruction/source_metadata.json`

---

# 五、Gate A：解决温度字段映射

当前 ChinaFLUX 30 min 中存在两个温度字段，但字段与具体观测高度未完成映射。

## 5.1 先读元数据

查明以下各产品中温度字段的：

- 字段名
- 传感器高度
- 单位
- 时间戳定义
- 观测方式

重点确认：

- ChinaFLUX 导出字段中的“近地面空气温度”
- ChinaFLUX 导出字段中的“冠层上方空气温度”
- 1998–2006 产品的温度字段
- 2005–2022 产品的温度字段

## 5.2 用重叠期做数值映射

禁止仅凭中文字段名猜测。

在至少一个完整重叠年份中，逐时间或逐日比较候选温度序列：

- Pearson correlation
- MAE
- RMSE
- mean bias
- 若时间分辨率一致，检查是否存在近乎逐值一致关系

如果新数据明确标出 2 m 温度：

1. 将两个 ChinaFLUX 温度字段分别与该 2 m 序列比较；
2. 判断哪个字段最符合 2 m；
3. 记录证据和阈值；
4. 只有证据清楚时才将该字段作为 DSSAT `TMAX/TMIN` 主来源。

输出：

`results/yc_multisource_weather_reconstruction/temperature_mapping_evidence.csv`

`results/yc_multisource_weather_reconstruction/temperature_sensor_mapping.json`

### Gate A 判定

允许：
- `PASS_TEMPERATURE_MAPPING`
- `BLOCKED_TEMPERATURE_MAPPING`

若无法可信映射，停止后续“最终候选天气”定稿，但仍可完成其他数据 QC。

---

# 六、Gate B：解决 35 天降雨缺口

以 003_03 的：

`unresolved_weather_gaps.csv`

为起点，重新定位所有 ChinaFLUX 2004–2010 降雨缺测日期。

对每个缺口日，按以下顺序查找**日尺度可追溯观测**：

1. ChinaFLUX 30 min：若该日所有 48 个半小时均有效，直接求和。
2. 1998–2006 禹城站官方数据：若该日存在明确 daily precipitation，作为候选。
3. 2005–2022 禹城站官方数据：若该日存在明确 daily precipitation，作为候选。
4. 旧 YC 原始降雨表：只在原始值明确存在、不是由 `NaN → 0` 生成时作为候选。
5. ChinaFLUX daily：由于 2007 已发现聚合异常，只能作为辅助证据，不得未经验证直接作为主补值来源。

严禁：

- 将 monthly/yearly 总量拆分为日值；
- 将半小时缺测视为 0；
- 线性插值降雨事件；
- 根据邻日前后降雨猜测当天降雨；
- 为了凑完整而人工填 0。

## 6.1 重叠观测一致性

当同一天两个或三个同站点产品都有有效降雨时：

- 比较日降雨量；
- 计算 absolute difference；
- 统计事件一致性（雨/无雨）；
- 统计月总量、年总量差异。

若两个候选源长期存在系统差异，必须调查单位/时间界限/观测口径后再决定优先级。

输出：

`results/yc_multisource_weather_reconstruction/precipitation_gap_resolution.csv`

字段至少包括：

- `date`
- `chinaflux_30min_status`
- `source_1998_2006`
- `source_2005_2022`
- `legacy_raw_source`
- `selected_value`
- `selected_source`
- `decision_reason`
- `qc_status`

### Gate B 判定

允许：
- `PASS_PRECIPITATION_GAPS_RESOLVED`
- `BLOCKED_PRECIPITATION_GAPS`

必须明确：
- 35 天中解决多少天；
- 仍剩多少天；
- 每一天用哪个来源解决。

---

# 七、Gate C：重建 2011–2013

重点使用“禹城站 2005–2022 年大气环境要素观测数据集”。

对 2011、2012、2013：

1. 检查是否能直接得到：
   - daily precipitation
   - TMAX
   - TMIN
   - solar radiation / global solar radiation
2. 若原始时间分辨率高于日：
   - 按元数据定义聚合成 daily；
3. 若只有日平均温度而无 TMAX/TMIN：
   - 不得用日平均温度代替；
   - 必须寻找更高时间分辨率或明确的极值字段；
4. SRAD 必须确认是 DSSAT 所需的入射太阳短波/总太阳辐射，而不是净辐射、PAR 或长波辐射；
5. 单位转换必须写清楚并测试。

输出：

`results/yc_multisource_weather_reconstruction/weather_2011_2013_reconstruction.csv`

以及：

`results/yc_multisource_weather_reconstruction/weather_2011_2013_qc.json`

---

# 八、构建 2004–2013 每日变量 provenance

不得只记录“一年来自哪个文件”。

需要做到**变量级、日级溯源**。

生成：

`results/yc_multisource_weather_reconstruction/yc_weather_provenance_daily_2004_2013.csv`

至少包含：

- `date`
- `year`
- `doy`
- `TMAX`
- `TMAX_source`
- `TMIN`
- `TMIN_source`
- `SRAD`
- `SRAD_source`
- `RAIN`
- `RAIN_source`
- `TMAX_qc`
- `TMIN_qc`
- `SRAD_qc`
- `RAIN_qc`
- `overall_qc`

推荐来源标签示例：

- `chinaflux_30min`
- `yucheng_1998_2006`
- `yucheng_2005_2022`
- `legacy_raw_observation`
- `unresolved`

不要使用模糊标签如 `filled`、`other`。

---

# 九、源优先级只能通过重叠期验证后确定

不要预先写死“ChinaFLUX 一定最好”或“2005–2022 一定最好”。

需要对 2005–2006（至少两个官方新产品与 ChinaFLUX 重叠）进行重点交叉验证。

针对：

- `RAIN`
- `TMAX`
- `TMIN`
- `SRAD`

计算：

- bias
- MAE
- RMSE
- correlation
- 年/月总量或均值
- 极值差异
- 降雨事件一致性

根据重叠期表现和元数据质量确定各变量的主来源和备用来源。

输出：

`results/yc_multisource_weather_reconstruction/source_priority_decision.json`

要求每一个优先级都有文字依据。

---

# 十、构建最终 WGEN fitting candidate

只有 Gate A、B、C 均通过，才允许生成：

`results/yc_multisource_weather_reconstruction/yc_wgen_fitting_weather_2004_2013.csv`

列至少为：

- `DATE`
- `YEAR`
- `DOY`
- `SRAD`
- `TMAX`
- `TMIN`
- `RAIN`
- `SRAD_source`
- `TMAX_source`
- `TMIN_source`
- `RAIN_source`
- `qc_status`

并生成一个**候选 DSSAT 格式**文件：

`results/yc_multisource_weather_reconstruction/CNYC_weather_candidate_2004_2013/`

可以按 DSSAT 所需格式输出年度 candidate `.WTH`，但：

- 文件必须明确带 candidate 标识或放在 candidate 专用目录；
- 禁止写入生产输入目录；
- 禁止替换当前 `CNYC*.WTH`；
- 本轮仍不用于 PPO。

---

# 十一、最终天气 QC

对最终 candidate 做完整 QC。

## 11.1 基础物理约束

- `RAIN >= 0`
- `SRAD >= 0`
- `TMAX >= TMIN`
- 日期完整
- 无重复
- 无 sentinel
- 无 NaN

## 11.2 年/月气候统计

逐年和逐月汇总：

- precipitation total
- rainy days
- max daily rainfall
- maximum consecutive dry days
- mean / min / max TMAX
- mean / min / max TMIN
- mean / min / max SRAD

## 11.3 与多个官方产品对照

对重叠期至少生成：

- candidate vs ChinaFLUX
- candidate vs 1998–2006
- candidate vs 2005–2022

注意：candidate 中某些值本来就来自这些来源，因此不能把相关性当作“独立验证”；这里只用于一致性和处理错误检查。

输出：

`results/yc_multisource_weather_reconstruction/final_candidate_qc.csv`

`results/yc_multisource_weather_reconstruction/final_candidate_monthly_summary.csv`

`results/yc_multisource_weather_reconstruction/final_candidate_annual_summary.csv`

---

# 十二、禁止数据泄漏

绝对禁止使用：

`2014–2023`

validation 年份的任何气象值、统计量、参数、月均值、插补关系来重建 2004–2013。

即使新下载的 2005–2022 数据集包含 2014–2022，也必须：

- 文件可以完整保留作为 source archive；
- 本轮实际计算严格裁剪到 `<= 2013`；
- 在代码中增加 assert，若 WGEN fitting candidate 或任何插补计算读取 `2014+` 数据则直接报错。

建议：

```python
assert max(training_weather_years) <= 2013
```

并将此检查写入报告。

---

# 十三、最终 Gate

本任务最终状态只能是以下之一：

## `PASS_YC_2004_2013_WEATHER_RECONSTRUCTION`

条件：

1. 温度字段映射完成；
2. 2004–2010 降雨缺口全部解决，或有明确证据证明残余缺口不影响 daily 值；
3. 2011–2013 的 `RAIN/TMAX/TMIN/SRAD` 全部有可信来源；
4. 2004–2013 每一天四变量均非缺测；
5. 所有 source provenance 完整；
6. 无 validation leakage；
7. candidate QC 全部通过；
8. 未覆盖生产天气文件。

通过后，下一轮才允许：

`003_05_yc_train_only_cli_and_wgen_pilot`

即：

`candidate weather → train-only .CLI → weather seed 101–105 → 3–5 WGEN realizations → DSSAT smoke`

---

允许的阻塞状态：

### `BLOCKED_TEMPERATURE_MAPPING`

### `BLOCKED_PRECIPITATION_GAPS`

### `BLOCKED_2011_2013_WEATHER`

### `BLOCKED_SOURCE_INCONSISTENCY`

### `BLOCKED_RADIATION_DEFINITION`

任何 BLOCKED 状态都必须明确：
- 哪一年；
- 哪些日期；
- 哪个变量；
- 哪个来源；
- 为什么不能继续。

不得为了获得 PASS 而猜值。

---

# 十四、代码与可复现性

建议创建：

`scripts/reconstruct_yc_multisource_weather.py`

要求：

1. 可从原始 source archive 重新生成全部中间结果。
2. 不依赖手工编辑 Excel。
3. 明确处理 sentinel。
4. 记录单位转换。
5. 所有 source file 保存 SHA256。
6. 关键结果 CSV/JSON 可机器读取。
7. 脚本支持 `--audit-only`，默认不写候选 `.WTH`。
8. 只有全部 Gate 通过后才允许 `--build-candidate`。

---

# 十五、中文文档与 PPT

生成：

- `docs/yc_multisource_weather_reconstruction.md`
- `docs/yc_multisource_weather_reconstruction.pptx`

全部主体使用中文。

报告至少包含：

1. 任务背景。
2. 新增两个官方数据集的来源和结构。
3. 三类/多类同站点数据的重叠关系。
4. 温度字段映射证据。
5. 35 天降雨缺口处理结果。
6. 2011–2013 重建方法。
7. 各变量 source priority。
8. 2004–2013 provenance。
9. 最终 candidate QC。
10. data leakage 检查。
11. Final Gate。
12. 下一步。

实验日志：

`results/yc_multisource_weather_reconstruction/experiment_log.md`

必须使用中文记录：
- 操作过程；
- 错误和纠正；
- 被拒绝的数据处理方法；
- 关键决策及依据。

---

# 十六、Git / GitHub

1. 开始前记录：
   - branch
   - HEAD
   - git status
2. 只提交本任务专属新增/修改文件。
3. 不纳入既有无关修改。
4. 本地 commit 建议：

```text
chore: reconstruct YC 2004-2013 weather from official sources
```

5. 遵守项目 `AGENTS.md`。
6. 未经用户明确批准不得 push。
7. 最终报告待批准 push 命令。
8. 如用户随后批准 push，再将关键脚本、报告、结果索引备份至 GitHub。

---

# 十七、最终回复格式

Codex 完成后，用中文按以下顺序汇报：

1. 新增两个官方数据集是否解析成功，实际时间范围和分辨率是什么。
2. ChinaFLUX 两个温度字段最终如何映射，证据是什么。
3. 原 35 个 unresolved precipitation days：
   - 解决多少；
   - 仍剩多少；
   - 分别由哪些来源解决。
4. 2011–2013 四个 DSSAT 天气变量是否全部重建。
5. 最终 source priority。
6. 是否形成完整的 2004–2013 `yc_wgen_fitting_weather_2004_2013.csv`。
7. candidate weather 是否通过 QC。
8. 是否确认不存在 2014+ validation leakage。
9. Final Gate 状态。
10. 新增/修改文件。
11. Git commit / push 状态。
12. 下一步最小任务。

