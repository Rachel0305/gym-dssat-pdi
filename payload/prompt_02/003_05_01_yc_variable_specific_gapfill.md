# 003_05_01 YC 变量级 gap-fill 放行与 2004 五天降雨补齐

## 一、任务背景

上一轮 `003_05` 最终状态为：

```text
BLOCKED_EXTERNAL_GAPFILL
```

但该结果存在一个需要修正的 Gate 设计问题：

- NASA POWER 对 `TMAX`、`TMIN`、`SRAD` 的 overlap validation 已达到本任务预设检验线；
- 只有 `RAIN` 的事件一致率为 **71.98%**，低于预设的 **80%**；
- 上一轮脚本却因为 `RAIN` 未通过而将全部 370 个外部 gap-fill 候选统一拒绝。

本轮需要将 Gate 改为**按变量独立判定**：

```text
TMAX_GATE = PASS
TMIN_GATE = PASS
SRAD_GATE = PASS
RAIN_GATE = BLOCKED
```

因此：

```text
NASA POWER:
TMAX  -> ACCEPT
TMIN  -> ACCEPT
SRAD  -> ACCEPT
RAIN  -> REJECT
```

80% 降雨事件一致率门槛保持不变，不得因为上一轮没有通过而事后降低标准。

当前真正剩余的降雨缺口，仅为：

```text
2004-10-16
2004-10-17
2004-10-18
2004-10-19
2004-10-20
```

本轮目标：

1. 修复上一轮“全变量一票否决”的 Gate 逻辑；
2. 正式接受 NASA POWER 对已经通过检验的 `TMAX/TMIN/SRAD` gap filling；
3. 为上述 5 天寻找可信的**日降雨**来源；
4. 如果 5 天全部解决，则生成完整：
   `yc_wgen_fitting_weather_2004_2013.csv`
5. 对最终 candidate 做完整 QC 和 leakage audit；
6. 本轮**不生成 `.CLI`、不运行 WGEN、DSSAT 或 PPO**；
7. 若 candidate 全部通过，下一任务才进入 train-only `.CLI`。

---

# 二、严格范围

1. 仅处理 YC/YCA。
2. 不修改 LC、SY、HL、FQ。
3. 不修改 PPO、reward、action space、observation、训练步数。
4. 不覆盖生产 `CNYC*.WTH`、FileX、SOL、CUL、旧 `.CLI`。
5. 不运行 WeatherMan。
6. 不运行 WGEN。
7. 不运行 DSSAT smoke。
8. 不运行 PPO。
9. 所有新结果写入：

```text
results/yc_weather_gapfill_finalize/
```

10. 中文报告、实验记录、PPT 主体必须使用中文；文件名、路径、变量名、字段名、代码块保持英文。

---

# 三、输入与上一轮结果复用

优先复用上一轮已经生成并验证的文件，不要重复下载或重新构建已有数据：

```text
results/yc_weather_finalize_and_cli/gaps_before_external_fill.csv
results/yc_weather_finalize_and_cli/external_gapfill_validation.json
results/yc_weather_finalize_and_cli/external_gapfill_values.csv
results/yc_weather_finalize_and_cli/leakage_audit.json
results/yc_weather_finalize_and_cli/run_manifest.json
```

以及主脚本：

```text
scripts/finalize_yc_weather_and_prepare_cli.py
```

本轮可以：

- 在新脚本中复用上一轮逻辑；
- 或创建补丁脚本：

```text
scripts/finalize_yc_variable_specific_gapfill.py
```

但不得修改生产 PPO/DSSAT 训练代码。

---

# 四、Gate A：修正为变量级独立判定

读取上一轮 `external_gapfill_validation.json`。

必须明确验证并记录：

## TMAX
上一轮已达到本任务预设检验线：

```text
PASS
```

NASA POWER 的 TMAX gap-fill 候选可接受。

## TMIN
上一轮已达到本任务预设检验线：

```text
PASS
```

NASA POWER 的 TMIN gap-fill 候选可接受。

## SRAD
上一轮已达到本任务预设检验线：

```text
PASS
```

NASA POWER 的 SRAD gap-fill 候选可接受。

## RAIN
上一轮：

```text
rain event agreement = 71.98%
threshold = 80%
```

因此：

```text
FAIL
```

NASA POWER RAIN 继续拒绝。

### 输出

生成：

```text
results/yc_weather_gapfill_finalize/variable_gate_status.json
```

并记录每个 Gate 使用的实际 overlap 指标。

禁止重新定义阈值。

---

# 五、正式接受 NASA POWER 对 TMAX/TMIN/SRAD 的缺口填补

只处理上一轮已经识别出的缺测/非法日期。

对于：

- `TMAX`
- `TMIN`
- `SRAD`

使用上一轮已经验证过的 NASA POWER：

- 原始外部值；
- 仅基于 `2005–2013` train overlap 计算的 bias correction；
- 上一轮相同校正方法和参数。

不得：

- 重新用 2014+ 计算偏差；
- 替换已有官方完整日值；
- 把 NASA 数据描述成实测站点数据；
- 对 RAIN 使用这一放行规则。

输出：

```text
results/yc_weather_gapfill_finalize/accepted_nasa_gapfill.csv
```

字段至少包括：

- `date`
- `variable`
- `official_original_value`
- `nasa_raw_value`
- `bias_correction`
- `accepted_value`
- `source`
- `qc_status`

source：

```text
nasa_power_train_overlap_bias_corrected
```

并统计：

- TMAX 接受多少天；
- TMIN 接受多少天；
- SRAD 接受多少天。

---

# 六、Gate B：仅解决 2004 五天降雨

目标日期固定为：

```text
2004-10-16
2004-10-17
2004-10-18
2004-10-19
2004-10-20
```

禁止扩大到其他天气变量或其他年份。

## 6.1 数据源优先级

优先寻找真实日尺度站点降雨：

### 第一优先级
项目目录内已有但上一轮未使用的可信逐日降雨来源。

### 第二优先级
NOAA / NCEI `GHCN-Daily` 中距离 YC 最近、且：

- 覆盖 2004；
- 这 5 天有 `PRCP`；
- 2005–2013 有足够 overlap 用于验证；

的地面气象站。

允许搜索多个候选站点。

### 第三优先级
其他公开、可重复获取、具有日尺度降雨的地面站数据。

NASA POWER RAIN 只能作为辅助交叉证据，不能作为主补值来源，因为上一轮已未通过 80% Gate。

---

# 七、附近站点选择规则

若使用 GHCN-Daily：

1. 获取 YC 坐标：
   - 约 `36.83 N, 116.57 E`
2. 搜索合理半径内候选站。
3. 对每个候选站记录：
   - station id
   - station name
   - latitude
   - longitude
   - elevation
   - distance to YC
   - PRCP coverage
   - 2004-10-16 至 20 是否完整

优先选择：

1. 距离更近；
2. 2004 五天记录完整；
3. 2005–2013 overlap 更完整；
4. 数据 QA 状态更好。

不得仅因为某站离得近就直接使用。

输出：

```text
results/yc_weather_gapfill_finalize/rain_station_candidates.csv
```

---

# 八、降雨 overlap validation

对每个候选站，使用：

```text
2005–2013
```

与禹城官方 QC 日降雨产品比较。

只比较双方都有有效值的日期。

至少计算：

- paired days
- rain/no-rain event agreement
- wet-day precision
- wet-day recall
- daily precipitation MAE
- wet-day amount MAE
- monthly total ratio
- annual total ratio
- Pearson correlation（仅作为参考，不作为唯一判断）

本轮保持上一轮预设操作门槛：

```text
rain/no-rain event agreement >= 80%
```

80% 不是 NOAA/NASA/DSSAT 官方标准，只是本项目预先采用的操作筛选标准。

禁止事后降低到 70% 或其他数值。

### 站点通过规则

候选站至少需要：

```text
event agreement >= 80%
```

并且：

- 2004-10-16 至 20 的 PRCP 全部可用；
- 无明显单位/缺测编码问题；
- 月/年尺度差异不存在明显数据处理错误。

若多个站点通过：

- 优先距离更近；
- 再考虑 overlap 指标；
- 保留所有候选比较结果。

输出：

```text
results/yc_weather_gapfill_finalize/rain_station_validation.json
```

---

# 九、五天降雨的最终采用规则

如果一个 GHCN-Daily / 地面站通过 Gate：

直接使用该站：

```text
PRCP
```

作为 5 天缺口的 gap-fill 来源。

source 标记：

```text
ghcn_daily_nearby_station_<station_id>
```

或对应实际来源标签。

不得做：

- 月总量按比例拆分；
- 邻日线性插值；
- 为了匹配 ChinaFLUX 年总量人为缩放这 5 天；
- 因 NASA 给 0 就直接填 0；
- 使用 2014+ 校准关系。

NASA POWER RAIN 可附在结果中作为辅助比较：

```text
nasa_power_rain_supporting_only
```

但不参与最终值决策。

输出：

```text
results/yc_weather_gapfill_finalize/five_day_rain_resolution.csv
```

至少包括：

- `date`
- `selected_rain_mm`
- `selected_source`
- `station_id`
- `distance_km`
- `station_raw_prcp`
- `nasa_power_prcp`
- `qc_status`
- `decision_reason`

---

# 十、若没有任何站点通过 80%

若没有候选地面站达到：

```text
rain event agreement >= 80%
```

则最终状态：

```text
BLOCKED_FIVE_DAY_RAIN
```

停止。

不要：

- 降低门槛；
- 用 NASA RAIN 强行填补；
- 用月总量反推；
- 猜测 0 mm。

必须报告：

- 搜索了哪些站；
- 最近站距离；
- 各站 overlap 指标；
- 五天原始降雨；
- 为什么拒绝。

---

# 十一、五天通过后立即生成最终 candidate

若 5 天 RAIN 全部解决：

使用正式 source hierarchy：

## 2004

- TMAX/TMIN：ChinaFLUX 30 min 近地面空气温度，consistency-based selection；
- SRAD：ChinaFLUX 30 min；
- RAIN：
  - 完整 30 min 日：ChinaFLUX；
  - 这 5 天：通过 Gate 的 nearby station。

## 2005–2013

- 完整官方值：
  `yucheng_official_daily_qc_product`
- 原官方缺口：
  - TMAX：accepted NASA POWER gap-fill
  - TMIN：accepted NASA POWER gap-fill
  - SRAD：accepted NASA POWER gap-fill
- RAIN：
  官方日产品值直接使用，包括正式发布的 0 mm。

生成：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

---

# 十二、Candidate QC

必须重新执行完整 QC。

## 12.1 日期完整性

2004-01-01 至 2013-12-31：

```text
3653 days
```

要求：

- 无缺日；
- 无重复。

## 12.2 变量完整性

每一天：

```text
TMAX != missing
TMIN != missing
SRAD != missing
RAIN != missing
```

## 12.3 物理 Gate

```text
TMAX >= TMIN
SRAD >= 0
RAIN >= 0
```

无：

- NaN
- sentinel
- inf

## 12.4 provenance

每一天、每变量必须有 source。

禁止：

```text
unresolved
```

## 12.5 gap-fill 数量

统计：

- TMAX NASA-filled days
- TMIN NASA-filled days
- SRAD NASA-filled days
- RAIN nearby-station-filled days

并按年份统计比例。

---

# 十三、年/月气候统计

生成：

```text
results/yc_weather_gapfill_finalize/candidate_annual_summary.csv
results/yc_weather_gapfill_finalize/candidate_monthly_summary.csv
```

至少包括：

- annual precipitation
- monthly precipitation
- rainy days
- max daily rainfall
- longest dry spell
- TMAX mean/min/max
- TMIN mean/min/max
- SRAD mean/min/max

重点打印：

```text
2004 annual precipitation
```

并比较：

- ChinaFLUX 年/月产品；
- 新 candidate。

禁止为了匹配年值修改 5 天 gap-fill。

---

# 十四、泄漏检查

严格保证：

```text
weather/calibration years <= 2013
```

允许：

- 文件级 SHA256 涵盖完整源文件；

禁止：

- 读取 2014+ 气象值用于计算；
- 使用 2014+ overlap；
- 使用 2014+ bias correction；
- 使用 2014+ precipitation event statistics。

代码中加入：

```python
assert max(source_weather_years_used_for_values_or_calibration) <= 2013
```

输出：

```text
results/yc_weather_gapfill_finalize/leakage_audit.json
```

---

# 十五、本轮最终状态

只允许：

## `PASS_YC_WEATHER_CANDIDATE`

条件：

1. TMAX/TMIN/SRAD 变量级 Gate 正确放行；
2. NASA gap-fill 仅用于这三个变量；
3. 五天 RAIN 有通过 80% overlap Gate 的地面站来源；
4. 2004–2013 3653 天全部完整；
5. candidate QC 全部通过；
6. provenance 完整；
7. 无 2014+ leakage。

通过后：

```text
下一任务 = 003_06_yc_train_only_cli_and_wgen_pilot
```

## `BLOCKED_FIVE_DAY_RAIN`
五天 RAIN 没有可信来源。

## `BLOCKED_CANDIDATE_QC`
五天解决，但 candidate 物理/日期/QC 不通过。

## `BLOCKED_NASA_VARIABLE_GATE_REPRODUCTION`
无法重现上一轮 TMAX/TMIN/SRAD 已通过的 overlap Gate。

---

# 十六、本轮明确不做的事情

即使 `PASS_YC_WEATHER_CANDIDATE`：

**本轮也停止。**

不得：

- 生成 `.CLI`
- 运行 WeatherMan
- 运行 WGEN
- 运行 DSSAT
- 运行 PPO

理由：

先冻结并审核最终 train weather candidate，再独立进入 WGEN 参数化流程。

---

# 十七、中文文档、PPT、实验记录

生成：

```text
docs/yc_weather_gapfill_finalize.md
docs/yc_weather_gapfill_finalize.pptx
results/yc_weather_gapfill_finalize/experiment_log.md
```

全部主体使用中文。

报告至少包含：

1. 为什么把 Gate 改为变量级；
2. TMAX/TMIN/SRAD 的上一轮验证指标；
3. NASA 三变量实际接受填补数量；
4. 5 天 RAIN 搜索的数据源；
5. 候选 GHCN/地面站列表；
6. overlap validation；
7. 最终五天降雨值；
8. candidate source hierarchy；
9. candidate 完整性与物理 QC；
10. 2004 最终年降雨；
11. gap-fill 比例；
12. leakage audit；
13. final status；
14. 下一步。

---

# 十八、Git / GitHub

1. 开始记录：
   - branch
   - HEAD
   - git status
2. 只提交本任务文件。
3. 不纳入原有用户修改。
4. 建议本地 commit：

```text
chore: finalize YC weather candidate with variable-specific gap filling
```

5. 遵守 `AGENTS.md`。
6. 未经用户明确批准不得 push。
7. 最终回复给出待批准 push 命令。

---

# 十九、Codex 最终回复格式

用中文依次汇报：

1. 是否成功复现 TMAX/TMIN/SRAD PASS、RAIN FAIL 的变量级 Gate。
2. NASA 实际接受填补：
   - TMAX 几天；
   - TMIN 几天；
   - SRAD 几天。
3. 搜索了哪些地面降雨站。
4. 哪个站通过 80% overlap Gate，距离 YC 多远。
5. 2004-10-16 至 20 五天最终降雨分别是多少。
6. 是否成功生成：
   `yc_wgen_fitting_weather_2004_2013.csv`
7. 是否为完整 3653 天。
8. candidate QC 是否全部通过。
9. 2004 最终年降雨。
10. gap-fill 占比。
11. 是否确认无 2014+ leakage。
12. Final status。
13. 新增/修改文件。
14. Git commit / push 状态。
15. 下一步最小任务。
