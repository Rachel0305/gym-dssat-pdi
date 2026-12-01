# 003_06_01 YC WeatherMan / train-only `CNYC.CLI` 生成路径专项

## 一、任务目的

上一轮 `003_06_yc_train_only_cli_and_wgen_pilot` 最终状态为：

```text
BLOCKED_CLI_GENERATION
```

已经确认：

- YC/YCA 2004–2013 weather candidate 已冻结；
- candidate SHA256：
  `4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34`
- 共 3653 天；
- `RAIN/TMAX/TMIN/SRAD` 完整；
- 物理 QC 通过；
- 2014–2023 validation 未进入 candidate；
- 当前真正阻塞点不是天气数据，而是缺少可审计、可复现的 train-only `CNYC.CLI` 生成路径。

本任务只解决这一件事：

> 找到并验证 WeatherMan / DSSAT 官方 `.CLI` 生成路径，并使用冻结的 2004–2013 candidate 生成或准备生成 `CNYC.CLI`。

本轮不运行 PPO。

若 `.CLI` 生成后，也不进入正式 WGEN pilot；只做最小 CLI 结构/来源验证。

---

# 二、官方依据

优先使用 DSSAT 官方资料核对流程。

已知官方说明：

1. WeatherMan 用于导入、分析、编辑和导出日天气数据，并支持建立/维护 climate station。
2. `.CLI` climate file 包含站点描述信息、weather generator 月尺度系数、range check 等信息。
3. DSSAT 官方 FAQ 说明：WeatherMan 可以在导入至少约 5–10 年日天气数据后创建 climate data file。
4. 当前 frozen candidate 为完整 2004–2013，共 10 年，满足这一数据长度前提。

必须从官方 DSSAT/WeatherMan 文档中再次核实实际导入和保存步骤。

不要凭记忆猜 `.CLI` 格式。

---

# 三、严格范围

仅处理：

```text
YC/YCA
WeatherMan
CNYC.CLI
```

禁止：

- 修改 frozen weather candidate；
- 使用旧 2008–2014 `CNYC.CLI`；
- 使用 2014–2023；
- 手写/猜测 WGEN 参数；
- 修改 PPO；
- 运行 PPO；
- 修改 LC/SY/HL/FQ；
- 覆盖生产 `WTH/FileX/SOL/CUL`；
- 直接把其他站点 `.CLI` 改名成 `CNYC.CLI`。

所有新结果放：

```text
results/yc_wgen_cli_pilot/003_06_01/
```

---

# 四、Gate A：再次冻结输入

唯一允许的参数估计天气输入：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

重新计算：

- SHA256
- 行数
- 日期范围

必须得到：

```text
SHA256 = 4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
days = 3653
start = 2004-01-01
end = 2013-12-31
```

否则：

```text
BLOCKED_FROZEN_CANDIDATE_MISMATCH
```

立即停止。

输出：

```text
results/yc_wgen_cli_pilot/003_06_01/input_freeze.json
```

---

# 五、Gate B：查清 WeatherMan 的真实可用路径

上一轮只检查了项目目录，因此无法确认机器上是否真的安装了 WeatherMan。

本轮在**不违反项目 `AGENTS.md` 和执行环境安全边界**的前提下，允许做只读工具链探测。

优先检查：

## Windows 常见位置

```text
C:\DSSAT48\
C:\DSSAT*
C:\Program Files\DSSAT*
C:\Program Files (x86)\DSSAT*
```

以及：

- 当前 PATH
- 已有 DSSAT shortcut / executable metadata（若工具可访问）
- 项目已有配置中记录的 DSSAT path

## WSL / Linux 常见位置

```text
/opt/
/usr/local/
/usr/bin/
```

以及当前 Python / Gym runtime 已引用的 DSSAT 路径。

### 只读原则

只允许：

- list
- stat
- version query
- help query
- inspect executable/file metadata

本轮不允许：

- 安装/卸载 DSSAT；
- 修改系统 PATH；
- 改 registry；
- 覆盖已有 DSSAT 安装。

如果 `AGENTS.md` 明确禁止项目外只读探测，则不要绕过。

此时输出：

```text
BLOCKED_TOOL_PATH_ACCESS
```

并给用户一份最小人工检查清单，说明需要用户提供哪个路径。

---

# 六、WeatherMan 工具识别

如果找到 WeatherMan：

必须记录：

- executable path
- executable filename
- version（若能查询）
- DSSAT parent installation
- DSSAT version（若能查询）
- CLI mode 是否存在
- GUI mode 是否存在
- help/about/version evidence

输出：

```text
results/yc_wgen_cli_pilot/003_06_01/weatherman_inventory.json
```

不能因为文件名像 WeatherMan 就直接认定版本。

尽可能使用：

- executable version info
- About/version output
- 安装目录 metadata
- DSSAT output/version evidence

进行交叉确认。

---

# 七、如果当前机器没有 WeatherMan

如果在允许检查的路径中确认没有 WeatherMan：

不要自己实现 `.CLI` 统计公式替代官方工具。

最终状态：

```text
BLOCKED_WEATHERMAN_NOT_FOUND
```

并生成：

```text
docs/yc_weatherman_install_or_locate_steps.md
```

中文写明：

1. 当前检查了哪些位置；
2. 为什么不能证明 WeatherMan 已安装；
3. DSSAT 官方下载/工具页面；
4. 建议优先使用与当前项目 DSSAT runtime 兼容的 WeatherMan；
5. 不建议在没有版本核对时直接切换项目运行 DSSAT 主版本；
6. 用户需要提供：
   - WeatherMan executable 路径
   - DSSAT 安装路径
   - About/version 截图或文本
7. 下一次任务如何继续。

本轮停止。

---

# 八、Gate C：核实 WeatherMan 导入格式

如果找到 WeatherMan，不要立即导入。

先使用：

- 当前版本 help；
- 官方 DSSAT WeatherMan 用户指南；
- 当前安装中的 sample weather/station files；

核实如何从现有 candidate 构建 WeatherMan 可导入的数据。

必须回答：

1. 当前 WeatherMan 接受哪些导入格式？
2. 是否接受 CSV？
3. 是否要求 `.WTH`？
4. 是否需要 `.WTD` archive？
5. 多年数据如何组织？
6. station code 是否为 4 字符 `CNYC`？
7. 日期字段如何表示？
8. 单位：
   - SRAD
   - TMAX
   - TMIN
   - RAIN
9. 缺失值编码是什么？
10. station latitude/longitude/elevation 如何录入？

输出：

```text
results/yc_wgen_cli_pilot/003_06_01/import_contract.json
```

禁止根据旧版本文档盲目假设当前版本行为。

---

# 九、Gate D：站点元数据

需要为 WeatherMan station `CNYC` 使用经过核实的站点元数据。

优先来源：

1. 当前 YC 官方/ChinaFLUX 数据文件自身 metadata；
2. 项目中此前已经核实并使用的 YC station metadata；
3. 官方站点产品 metadata。

至少确认：

```text
station_id = CNYC
latitude
longitude
elevation
```

若当前 WeatherMan 还需要：

- sensor heights
- institute
- country
- station name

也要按实际要求填写并保留来源。

禁止：

- 猜 elevation；
- 用济南站 elevation；
- 用附近 GHCN 站 metadata 替代 YC。

输出：

```text
results/yc_wgen_cli_pilot/003_06_01/station_metadata.json
```

如果关键 metadata 无法核实：

```text
BLOCKED_STATION_METADATA
```

---

# 十、构建 WeatherMan import package

只有 Gate A–D 全部通过后：

将 frozen candidate 转成**当前 WeatherMan 已核实接受的格式**。

建议输出目录：

```text
results/yc_wgen_cli_pilot/003_06_01/weatherman_import/
```

不得改动 frozen CSV。

转换后逐日检查：

```text
3653 days
2004-01-01 through 2013-12-31
RAIN identical
TMAX identical
TMIN identical
SRAD identical
```

对 candidate 与 import package 做数值 round-trip comparison。

允许仅发生当前格式要求的确定性数值格式化/小数位变化，但必须量化最大差异。

输出：

```text
import_conversion_qc.json
```

如果日期、单位或数值转换不可信：

```text
BLOCKED_IMPORT_CONVERSION
```

---

# 十一、WeatherMan 创建 station / climate data

## 情形 A：存在可靠命令行或自动化接口

若当前 WeatherMan 官方支持可靠 command-line / batch 流程：

使用该流程。

输入只能来自本轮 import package。

建立：

```text
station = CNYC
years = 2004–2013
```

生成 climate station/statistics。

最终导出：

```text
results/yc_wgen_cli_pilot/003_06_01/cli_candidate/CNYC.CLI
```

## 情形 B：只有可靠 GUI 流程

如果当前工具确认只有/主要依赖 GUI：

不要尝试 GUI 自动点击，不要猜参数。

生成：

```text
docs/yc_weatherman_cli_manual_steps.md
```

必须针对**当前实际安装版本和当前 import package**给出精确步骤：

1. 启动哪个 executable；
2. 选择什么菜单；
3. Create/New Station 如何操作；
4. station ID 输入 `CNYC`；
5. station metadata 填哪些值；
6. import 哪个具体文件；
7. import field mapping；
8. 日期和单位选项；
9. 如何确认仅有 2004–2013；
10. 如何检查 daily data；
11. 如何生成 climate statistics；
12. 如何保存 `.CLI`；
13. `.CLI` 默认生成到哪个目录；
14. 用户需要复制/保存到：
   `results/yc_wgen_cli_pilot/003_06_01/cli_candidate/CNYC.CLI`
15. 用户完成后应运行哪个验证脚本。

同时准备：

```text
scripts/validate_yc_cli_after_manual_generation.py
```

此时最终状态：

```text
PASS_CLI_MANUAL_GENERATION_READY
```

停止，不运行 WGEN。

---

# 十二、自动生成后的 `.CLI` QC

如果本轮成功自动生成：

```text
CNYC.CLI
```

检查：

- file exists
- non-empty
- station ID = CNYC
- station metadata 正确
- 无 NaN
- 无 sentinel
- climate/weather-generator 参数存在
- 所有参数来自 WeatherMan
- provenance 只指向 frozen 2004–2013 candidate

记录：

```text
CLI SHA256
candidate SHA256
WeatherMan version
DSSAT version
estimated years = 2004–2013
```

输出：

```text
results/yc_wgen_cli_pilot/003_06_01/cli_provenance.json
results/yc_wgen_cli_pilot/003_06_01/cli_qc.json
```

---

# 十三、禁止仅凭 `.CLI` 存在就宣称 WGEN 可用

即使 `.CLI` 成功生成，本轮仍只完成 CLI Gate。

本轮不要：

- 批量生成 WGEN weather；
- 跑 seed 101–105；
- 跑 PPO。

若 CLI 自动生成并通过 QC，可做**一个非常小的 runtime lookup check**：

> 只验证 DSSAT/当前 runtime 能否定位 `CNYC.CLI`，不要求生成完整 pilot。

如果该检查需要实际 WGEN season run，则留给下一轮，不在本轮扩展。

---

# 十四、最终状态

只允许以下之一：

## `PASS_CLI_READY_FOR_WGEN_SEED_GATE`

条件：

- WeatherMan 路径和版本已核实；
- import contract 已核实；
- 站点 metadata 已核实；
- frozen candidate 成功转换；
- `CNYC.CLI` 自动生成；
- `.CLI` QC/provenance 全部通过；
- 估计年份严格 2004–2013。

下一步：

```text
003_06_02_yc_wgen_seed_and_dssat_smoke
```

## `PASS_CLI_MANUAL_GENERATION_READY`

条件：

- WeatherMan 已找到并核实；
- import package 已构建并 QC；
- 当前版本必须通过 GUI 完成 climate station / `.CLI` 保存；
- 已生成精确 manual steps 和 post-generation validator。

用户只需执行一次 GUI 操作。

## `BLOCKED_TOOL_PATH_ACCESS`
项目执行边界不允许检查真实 WeatherMan 安装路径。

## `BLOCKED_WEATHERMAN_NOT_FOUND`
允许路径内没有 WeatherMan。

## `BLOCKED_IMPORT_FORMAT`
无法可靠核实当前 WeatherMan 导入格式。

## `BLOCKED_STATION_METADATA`
缺关键 YC station metadata。

## `BLOCKED_IMPORT_CONVERSION`
candidate → WeatherMan import package 转换 QC 不通过。

## `BLOCKED_CLI_GENERATION`
WeatherMan 已核实，但实际 climate/CLI 生成失败。

## `BLOCKED_CLI_QC`
CLI 已生成但结构/provenance/QC 不通过。

---

# 十五、报告与实验记录

生成：

```text
docs/yc_weatherman_cli_generation.md
results/yc_wgen_cli_pilot/003_06_01/experiment_log.md
```

若项目惯例要求 PPT，再生成：

```text
docs/yc_weatherman_cli_generation.pptx
```

主体使用中文。

至少报告：

1. frozen candidate；
2. WeatherMan path/version；
3. DSSAT path/version；
4. import format contract；
5. station metadata；
6. import conversion QC；
7. CLI generation method；
8. CLI hash/provenance；
9. final status；
10. 下一步。

---

# 十六、Git

1. 开始记录 branch / HEAD / status。
2. 保留用户已有修改。
3. 只提交本任务文件。
4. 建议 commit：

```text
chore: resolve YC WeatherMan CLI generation
```

5. 未经用户明确批准不得 push。

---

# 十七、最终回复格式

用中文依次汇报：

1. frozen candidate SHA256 是否一致。
2. 是否找到 WeatherMan。
3. WeatherMan path/version。
4. DSSAT path/version。
5. 当前版本 WeatherMan 的实际导入格式。
6. YC station metadata 是否完整。
7. 是否生成 import package，转换 QC 是否通过。
8. `.CLI` 是自动生成还是需要 GUI。
9. 若自动生成：`CNYC.CLI` SHA256、估计年份、QC。
10. 若 GUI：用户只需执行哪些最小步骤。
11. Final status。
12. 新增文件。
13. Git commit / push 状态。
14. 下一步最小任务。
