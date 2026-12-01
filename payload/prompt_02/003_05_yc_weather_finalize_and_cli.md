# 003_05 YC 2004–2013 天气定稿与 train-only `.CLI` 准备

## 1. 任务目标

上一轮 `003_04` 已证明：继续要求“每个日值都必须确认到原始传感器高度、每个官方产品值都必须有逐日实测/插补标志”会把项目长期卡在数据档案审计，而本项目真正目标是：

> 为 YC 的 PPO 天气增强训练构建一套**可信、可追溯、仅使用训练期信息**的 WGEN 拟合天气。

本轮采用经过用户确认的新原则：

1. **正式接受禹城站官方质控日产品作为可用主数据源**，不再要求每一个值必须证明为未经处理的原始观测。
2. 对官方产品中的少量真实缺测/非法值，再使用经过重叠期验证的外部参考数据做 gap filling。
3. 所有值必须保留清楚的 `source` 与 `qc_status`。
4. 本轮先定稿 2004–2013 WGEN fitting weather；若天气 Gate 通过，再尝试使用**官方 DSSAT/WeatherMan 方法**准备 train-only `.CLI`。
5. 不启动 WGEN 大规模随机天气，不启动 PPO。

---

# 2. 当前已确认的事实

来自 `003_04`：

- ChinaFLUX 2004 年降水约 846.2 mm；旧 `CNYC0401.WTH` 约 67.4 mm，旧 2004 降雨明显不完整。
- ChinaFLUX 30 min 的 2004–2010 温度和 SRAD 可用于日尺度聚合。
- 2005–2022 禹城站官方日值产品提供：
  - `TMAX`
  - `TMIN`
  - `RAIN`
  - `SRAD`
- 官方日值产品是经过 QC / 缺测处理的发布产品，但没有逐单元格“实测/插补”标志。
- 2005–2006 与 ChinaFLUX 重叠时，温度高度一致；“近地面空气温度”与官方日值 TMAX/TMIN 的 MAE 略小。
- 2005–2013 官方日值产品可作为主数据源，但 2011–2013 仍有少量 TMAX/TMIN/SRAD 缺测和负 SRAD。
- 2004 仍有 5 个降雨日缺少可靠日尺度值。

本轮不再把“温度高度没有完全配对”视为自动阻塞项；改为采用**一致性选择**并如实记录限制。

---

# 3. 硬性范围

1. 仅处理 YC/YCA。
2. 不修改 LC、SY。
3. 不修改 HL、FQ。
4. 不修改 PPO、reward、action space、observation 或训练步数。
5. 不覆盖现有生产 `CNYC*.WTH`、FileX、SOL、CUL、旧 `.CLI`。
6. 不使用 2014–2023 validation 的任何天气值、统计量、插补关系或偏差校正参数。
7. 不运行正式 PPO。
8. 不运行大规模 WGEN。
9. 文档、实验日志、PPT 主体使用中文；文件名、路径、变量名、字段名、代码块保持英文。

---

# 4. 正式 source hierarchy

本轮不要重新无限比较所有来源，而是按以下优先级构建 candidate。

## 4.1 2005–2013

主数据源：

`禹城站 2005–2022 年大气环境要素观测数据集`

只读取：

`2005–2013`

使用其官方发布日值：

- `TMAX`
- `TMIN`
- `RAIN`
- `SRAD`

来源标签：

`yucheng_official_daily_qc_product`

说明：

- 这是官方发布、经过 QC / 缺测处理的日产品。
- 不宣称每个值都是未经处理的原始观测。
- 无逐日实测/插补标志不再自动判为不可用。
- 只有真正空缺、非法或物理错误的日期才进入 gap filling。

## 4.2 2004

主数据源：

`ChinaFLUX 2004 30 min`

日尺度构建：

```text
TMAX = 近地面空气温度的日最大值
TMIN = 近地面空气温度的日最小值
SRAD = Σ(太阳辐射 W m-2 × 1800 s) / 1e6
RAIN = 30 min 降水逐日求和（仅当 48 个半小时均有效）
```

温度选择原则：

- 使用“近地面空气温度”不是因为已证明其精确对应 2 m；
- 而是因为它在 2005–2006 与官方日值产品对照中，对 TMAX/TMIN 的 MAE 更小；
- 在报告中明确写为：
  `consistency-based selection`
- 不得写成“已确认 2 m 传感器”。

来源标签：

`chinaflux_30min_near_surface_consistency_selected`

---

# 5. 官方质控产品中 0 mm 降雨的处理原则

对于 2005–2013 官方日产品：

- 数值 `0 mm` 直接视为**官方发布日降雨值**；
- 不再因为没有逐日 observed/imputed flag 而拒绝；
- provenance 标为：

`yucheng_official_daily_qc_product`

- 方法中写明：
  “官方发布产品经过质量控制与缺测处理，因此数值代表发布数据产品值，不等同于未经处理的原始逐日观测。”

不得再将这些官方 0 mm 日值全部标记为 unresolved。

---

# 6. 识别真正需要 gap filling 的日期

重新扫描 candidate 所需的 2004–2013。

仅以下情况进入 gap filling：

1. `None` / blank / missing sentinel；
2. `TMAX < TMIN`；
3. `RAIN < 0`；
4. `SRAD < 0`；
5. 2004 ChinaFLUX `RAIN` 当天 30 min 记录不完整且没有可信日值；
6. 其他明确物理错误。

输出：

`results/yc_weather_finalize_and_cli/gaps_before_external_fill.csv`

必须列出：

- `date`
- `variable`
- `original_source`
- `original_value`
- `reason`

预计重点包括：

- 2004-10-16 至 2004-10-20 的 `RAIN`
- 2011–2013 少量 `TMAX/TMIN/SRAD`
- 所有负 `SRAD`

---

# 7. 外部 gap-filling 数据源

## 7.1 原则

外部数据**只用于缺口日期**，不能替换完整的官方站点数据。

优先级：

1. 项目目录中已有的可信同站点/邻近站日尺度资料；
2. 若没有，则使用一个公开、可重复下载、覆盖 2004–2013 的外部日尺度数据源；
3. 推荐 NASA POWER 作为低门槛 fallback，变量可考虑：
   - `PRECTOTCORR`
   - `T2M_MAX`
   - `T2M_MIN`
   - `ALLSKY_SFC_SW_DWN`
4. 若项目中已有 ERA5-Land 或更高质量中国区域数据且无需新增复杂凭据，也可优先使用，但必须记录来源和版本。

不得使用 2014+ 数据来计算 bias correction。

## 7.2 外部数据使用前必须做 overlap validation

在 `2005–2013` 中，仅使用官方日值**非缺测**日期，比较外部数据：

### TMAX / TMIN / SRAD

计算：

- bias
- MAE
- RMSE
- Pearson r

若存在明显系统偏差，可以基于**2005–2013 train-only overlap**计算简单偏差校正，例如：

```text
corrected = external + mean(official - external)
```

但：

- 必须保存原始值、校正参数和校正后值；
- 不得使用 validation 年份；
- 不得使用复杂模型以免把 gap filling 变成新研究主题。

### RAIN

降雨不允许用简单均值偏差平移。

对外部降雨至少检查：

- rain/no-rain event agreement
- monthly total ratio
- annual total ratio
- event amount MAE

对于 2004 仅 5 个缺口日：

- 若外部数据明确为 0，且邻近日和月尺度背景合理，可作为 gap-fill 候选；
- 若外部数据给出降雨事件，保留其数值并明确来源；
- 不要为了让月总量匹配而人工调整这 5 天。

输出：

`results/yc_weather_finalize_and_cli/external_gapfill_validation.json`

以及：

`results/yc_weather_finalize_and_cli/external_gapfill_values.csv`

字段包含：

- `date`
- `variable`
- `external_raw_value`
- `correction_method`
- `correction_parameter`
- `filled_value`
- `external_source`
- `qc_status`

---

# 8. 生成最终 2004–2013 WGEN fitting weather

只有所有缺口均获得可接受值后，生成：

`results/yc_weather_finalize_and_cli/yc_wgen_fitting_weather_2004_2013.csv`

列至少包括：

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
- `SRAD_qc`
- `TMAX_qc`
- `TMIN_qc`
- `RAIN_qc`
- `overall_qc`

source 标签至少区分：

- `chinaflux_30min_near_surface_consistency_selected`
- `chinaflux_30min`
- `yucheng_official_daily_qc_product`
- `external_gapfill_<source>`
- `unresolved`

最终 candidate 中不得出现 `unresolved`。

---

# 9. Candidate QC Gate

## 9.1 基础完整性

必须通过：

- 2004–2013 共 3653 天；
- 无重复日期；
- 无缺日；
- `RAIN >= 0`
- `SRAD >= 0`
- `TMAX >= TMIN`
- 无 sentinel
- 无 NaN

## 9.2 年/月统计

生成：

`results/yc_weather_finalize_and_cli/candidate_annual_summary.csv`

`results/yc_weather_finalize_and_cli/candidate_monthly_summary.csv`

统计：

- annual/monthly rainfall
- rainy days
- max daily rainfall
- longest dry spell
- TMAX mean/min/max
- TMIN mean/min/max
- SRAD mean/min/max

特别报告：

- 2004 年降雨总量；
- 2005–2010 与 ChinaFLUX / 官方日值的差异；
- 2011–2013 gap-filled days 数量和比例。

## 9.3 Gap filling 比例

输出每年每变量：

```text
gap_filled_days / total_days
```

不得把少量 gap filling 描述成“完全实测”。

---

# 10. 数据泄漏 Gate

代码必须明确：

```python
assert max(source_weather_years_used_for_values_or_calibration) <= 2013
```

外部 gap-fill 的 bias correction 也只允许使用 `<=2013` 的 train overlap。

输出：

`results/yc_weather_finalize_and_cli/leakage_audit.json`

必须证明：

- 没读取 2014+ 单元格值用于 candidate；
- 没使用 2014+ 数据计算任何校正参数；
- validation 仍保持独立于天气参数估计。

---

# 11. Candidate 通过后：准备 train-only `.CLI`

只有天气 candidate 通过全部 Gate 后，才进入本节。

目标：

用：

`yc_wgen_fitting_weather_2004_2013.csv`

生成或准备：

`CNYC.CLI`

## 11.1 原则

1. `.CLI` 只能由 2004–2013 candidate 估计。
2. 禁止使用旧 `CNYC.CLI`。
3. 禁止使用 2014–2023。
4. 禁止手写/猜测 WGEN 参数。
5. 必须优先使用 DSSAT / WeatherMan 官方参数估计流程。
6. 记录：
   - WeatherMan / DSSAT 版本
   - 输入文件 hash
   - 输入年份
   - 生成时间
   - 输出 `.CLI` hash
   - `WSTA=CNYC` 映射

## 11.2 若 WeatherMan 只能 GUI 操作

Codex 不得伪造 `.CLI`。

应生成：

`docs/yc_weatherman_cli_manual_steps.md`

用中文逐步写明：

1. 打开什么程序；
2. 导入哪个 candidate 数据；
3. 如何设置站点 `CNYC`；
4. 如何限制 2004–2013；
5. 如何生成/保存 `.CLI`；
6. 输出应放在哪里；
7. 如何记录版本和 SHA256；
8. 用户完成后如何继续验证。

最终状态标为：

`PASS_WEATHER_CANDIDATE_CLI_MANUAL_REQUIRED`

这不是失败。

---

# 12. 若 `.CLI` 可自动生成

如果当前环境中存在经过验证的官方 WeatherMan / DSSAT 参数估计方式，并成功生成：

`results/yc_weather_finalize_and_cli/cli_candidate/CNYC.CLI`

则立即做：

- 文件结构检查；
- 站点码检查；
- 参数存在性检查；
- SHA256；
- provenance 记录。

**本轮仍不运行 WGEN。**

最终状态：

`PASS_WEATHER_AND_CLI_READY_FOR_WGEN_PILOT`

下一轮进入：

`003_06_yc_wgen_seed_pilot_and_dssat_smoke`

---

# 13. 最终状态只允许以下之一

## `PASS_WEATHER_AND_CLI_READY_FOR_WGEN_PILOT`

candidate 通过且可信 `.CLI` 已生成。

## `PASS_WEATHER_CANDIDATE_CLI_MANUAL_REQUIRED`

天气 candidate 已完整通过，但 `.CLI` 需要用户通过 WeatherMan GUI 生成。

## `BLOCKED_EXTERNAL_GAPFILL`

剩余缺口无法用可接受外部来源解决。

## `BLOCKED_CANDIDATE_QC`

完整天气已形成，但物理/统计 QC 不通过。

## `BLOCKED_CLI_GENERATION`

天气 candidate 已通过，但官方 `.CLI` 生成机制存在非 GUI 的技术阻塞且无法给出可靠操作路线。

禁止因为追求 PASS 而猜值或猜 WGEN 参数。

---

# 14. 脚本

建议创建：

`scripts/finalize_yc_weather_and_prepare_cli.py`

要求：

1. 默认 `--audit-only`。
2. `--build-weather-candidate` 仅在 gap filling Gate 通过后写 candidate。
3. `--prepare-cli` 仅在 candidate QC 通过后运行。
4. 不允许覆盖生产天气目录。
5. 所有输出写：
   `results/yc_weather_finalize_and_cli/`
6. 每次运行记录 source hashes 和参数。
7. 遇到网络下载时缓存原始外部文件，并保存下载 URL、日期、hash。
8. 网络失败必须停止并报告，不得伪造数据。

---

# 15. 中文文档、PPT 和实验记录

生成：

- `docs/yc_weather_finalize_and_cli.md`
- `docs/yc_weather_finalize_and_cli.pptx`
- `results/yc_weather_finalize_and_cli/experiment_log.md`

必须使用中文。

报告至少包括：

1. 新 source hierarchy。
2. 为什么接受官方 QC 产品。
3. 2004 数据构建方法。
4. 2005–2013 主数据源。
5. 实际需要 gap filling 的日期与变量。
6. 外部数据验证。
7. gap filling 方法和比例。
8. candidate QC。
9. 2004–2013 年/月气候统计。
10. leakage audit。
11. `.CLI` 生成结果或 GUI 操作步骤。
12. 最终 Gate。
13. 下一步。

PPT 至少包含：

- 旧阻塞为什么放宽；
- 新 source hierarchy；
- gap filling 日期规模；
- candidate QC；
- `.CLI` 状态；
- 下一步 WGEN pilot。

---

# 16. Git / GitHub

1. 开始前记录 branch、HEAD、git status。
2. 只提交本任务专属文件。
3. 不纳入已有无关修改。
4. 本地 commit 建议：

```text
chore: finalize YC training weather and prepare WGEN CLI
```

5. 遵守 `AGENTS.md`。
6. 未经用户明确批准，不得 push。
7. 最终报告待批准 push 命令。
8. 若用户后续批准 push，再备份关键脚本、报告、candidate weather、CLI provenance 到 GitHub。

---

# 17. 最终回复格式

执行完成后用中文汇报：

1. 最终 source hierarchy。
2. 2004 如何构建。
3. 2005–2013 是否直接采用官方日值产品。
4. 实际 gap-filled 日期数，按变量和年份统计。
5. 外部 gap-fill 数据源与 overlap validation 表现。
6. 是否成功生成完整 `yc_wgen_fitting_weather_2004_2013.csv`。
7. candidate QC 是否通过。
8. 2004 最终年降雨量。
9. 是否确认无 2014+ leakage。
10. `.CLI` 是否成功生成；若没有，是否输出 WeatherMan GUI 操作步骤。
11. Final Gate。
12. 新增/修改文件。
13. Git commit / push 状态。
14. 下一步最小任务。
