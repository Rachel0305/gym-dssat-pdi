# 003_06 YC train-only `.CLI` 与 WGEN pilot / DSSAT smoke

## 一、任务背景

YC/YCA 的 2004–2013 训练天气已经完成重建与审计。上一轮最终状态：

```text
PASS_YC_WEATHER_CANDIDATE
```

最终天气文件：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

已确认：
- 覆盖 2004-01-01 至 2013-12-31，共 3653 天；
- 无缺日、无重复；
- `RAIN/TMAX/TMIN/SRAD` 全部完整；
- `RAIN >= 0`、`SRAD >= 0`、`TMAX >= TMIN`；
- provenance 完整；
- 无 2014+ validation leakage；
- 2004 年最终降雨 846.2 mm；
- gap-fill 比例：TMAX 2.93%、TMIN 2.93%、SRAD 4.13%、RAIN 0.14%。

本任务开始后，不再修改这套 weather candidate。

## 二、核心目标

本轮只做四件事：

1. 冻结并登记当前 weather candidate；
2. 使用 2004–2013 train-only weather 生成可信 `CNYC.CLI`；
3. 验证 WGEN seed 可复现性并生成 3–5 套 pilot weather；
4. 使用 pilot weather 做 DSSAT 单季 smoke test。

本轮仍然：
- 不运行 PPO；
- 不比较 baseline；
- 不修改 reward/action/observation；
- 不修改 LC/SY/HL/FQ。

只有 WGEN pilot 和 DSSAT smoke 全部通过，下一任务才允许进入 YC PPO weather augmentation。

## 三、范围保护

1. 仅处理 YC/YCA。
2. 不修改 LC、SY、HL、FQ。
3. 不修改 PPO 网络、reward、action space、observation、training steps。
4. 不覆盖生产 `CNYC*.WTH`、FileX、SOL、CUL、旧 `.CLI`。
5. 所有本轮新文件写入：
   `results/yc_wgen_cli_pilot/`
6. 若需要临时 DSSAT 输入目录，只能复制到本任务独立 runtime/smoke 目录。
7. 所有报告、实验日志、PPT 主体使用中文；文件名、路径、变量名、字段名、代码块保持英文。

## 四、Gate A：冻结 weather candidate

对：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

计算并记录：
- SHA256
- 文件大小
- 行数
- 日期范围
- 变量完整性
- 物理 QC

读取上一轮 candidate QC、leakage audit、annual/monthly summary，但不要修改 candidate。

生成：

```text
results/yc_wgen_cli_pilot/weather_candidate_freeze.json
```

至少记录：
- site = YC/YCA
- start_date = 2004-01-01
- end_date = 2013-12-31
- days = 3653
- sha256
- candidate_status = FROZEN
- validation_years_excluded = 2014–2023

若与上一轮 `PASS_YC_WEATHER_CANDIDATE` 不一致，则：

```text
BLOCKED_WEATHER_CANDIDATE_CHANGED
```

并停止。

## 五、Gate B：确认 DSSAT / WeatherMan / WGEN 工具链

在生成 `.CLI` 前，先确认当前环境真实可用的官方工具链。

检查：
- 项目目录；
- 当前 DSSAT 安装目录；
- WeatherMan 可执行文件；
- DSSAT utilities；
- 现有 `.CLI` 示例；
- DSSAT 版本；
- `gym_dssat_pdi 0.0.5` 实际调用的 DSSAT / WGEN 路径。

记录：
- DSSAT version
- WeatherMan version（如可确认）
- executable path
- 是否有 command-line mode
- 是否只能 GUI
- `.CLI` 格式与当前 DSSAT 是否兼容

输出：

```text
results/yc_wgen_cli_pilot/toolchain_inventory.json
```

禁止：
- 因找不到 WeatherMan CLI 就自己猜 `.CLI` 参数；
- 用旧 `CNYC.CLI` 改名；
- 用其他站点 `.CLI` 替代；
- 使用 2014–2023 数据生成参数。

## 六、Gate C：生成 train-only `CNYC.CLI`

### 6.1 输入唯一来源

`.CLI` 参数估计只能使用：

```text
yc_wgen_fitting_weather_2004_2013.csv
```

年份严格为：

```text
2004–2013
```

禁止加入：
- 2000–2003
- 2014–2023

### 6.2 优先官方 WeatherMan / DSSAT 方法

如果当前环境存在可靠的 WeatherMan / DSSAT 参数估计流程：

1. 将 candidate 转换成 WeatherMan 可导入格式；
2. 设置站点 `CNYC`；
3. 仅导入 2004–2013；
4. 生成 climate statistics / WGEN parameters；
5. 导出：

```text
results/yc_wgen_cli_pilot/cli_candidate/CNYC.CLI
```

记录：
- 输入 candidate SHA256
- 输入年份
- 工具名称
- 工具版本
- 生成方式
- 命令或 GUI 操作
- 输出 `.CLI` SHA256

生成：

```text
results/yc_wgen_cli_pilot/cli_provenance.json
```

### 6.3 如果只能 GUI

如果 WeatherMan 只能可靠通过 GUI 操作：

不要伪造 `.CLI`。

生成中文：

```text
docs/yc_weatherman_cli_manual_steps.md
```

逐步写清：
1. 打开什么程序；
2. 导入哪个 candidate 文件；
3. 若需转换格式，使用哪个转换文件；
4. station id 如何填写；
5. 纬度/经度/海拔从哪个已核实元数据读取；
6. 如何限制 2004–2013；
7. WeatherMan 中选择哪些变量；
8. 如何生成 climate statistics / WGEN parameters；
9. 如何保存 `CNYC.CLI`；
10. 用户应把输出放到哪里；
11. 如何计算 SHA256；
12. 用户完成后重新运行哪个验证命令。

最终状态：

```text
PASS_WEATHER_CANDIDATE_CLI_MANUAL_REQUIRED
```

此时停止，不运行 WGEN。

## 七、`.CLI` 结构与 provenance QC

若成功生成 `.CLI`，检查：
- 文件非空；
- station code 为 `CNYC`；
- 参数结构符合当前 DSSAT 版本；
- 无明显缺失字段；
- 无 NaN / sentinel；
- provenance 明确；
- 输入年份严格为 2004–2013；
- SHA256 固定。

输出：

```text
results/yc_wgen_cli_pilot/cli_qc.json
```

失败则：

```text
BLOCKED_CLI_QC
```

## 八、Gate D：确认 `gym_dssat_pdi 0.0.5` WGEN 调用逻辑

针对当前安装版本确认：

1. `random_weather=True` 时 DSSAT 是否确实读取 `.CLI`；
2. `.CLI` 搜索路径；
3. `WSTA=CNYC` 如何映射到 `CNYC.CLI`；
4. DSSAT `RSEED` 如何设置；
5. Python/Gym RNG 如何传给 DSSAT；
6. 同一 weather seed 是否得到相同 WGEN weather；
7. 是否能在不改生产 PPO 代码的情况下控制 weather seed；
8. 是否可以捕获/导出生成后的逐日天气。

输出：

```text
results/yc_wgen_cli_pilot/wgen_runtime_contract.json
```

禁止假设新版 gym-dssat 文档适用于 `0.0.5`。

## 九、weather seed 与 PPO seed 分离

本轮不启动 PPO：

```text
ppo_seed = NOT_USED
```

weather pilot seeds：

```text
101
102
103
104
105
```

如果当前 wrapper 没有独立 `weather_generation_seed`，允许创建仅用于 pilot 的隔离 adapter，例如：

```text
scripts/run_yc_wgen_seed_pilot.py
```

要求：
- 不修改生产 PPO runner；
- 显式接收 `--weather-seed`；
- seed 只控制 WGEN / DSSAT weather RNG；
- 保存实际传给 DSSAT 的 `RSEED`；
- 记录 Python/Gym RNG 来源。

## 十、Gate E：seed reproducibility

先测试：

```text
seed = 101
```

连续运行两次：

```text
101-A
101-B
```

如果能捕获完整逐日天气，计算 `RAIN/TMAX/TMIN/SRAD` 全序列 hash。

通过条件：

```text
hash(101-A) == hash(101-B)
```

然后运行：

```text
seed = 102
```

要求：

```text
hash(101) != hash(102)
```

并且至少一个天气变量逐日序列不同。

输出：

```text
results/yc_wgen_cli_pilot/seed_reproducibility.json
```

若同 seed 不可复现：

```text
BLOCKED_WGEN_SEED_REPRODUCIBILITY
```

若不同 seed 完全相同：

```text
BLOCKED_WGEN_SEED_NOT_EFFECTIVE
```

## 十一、Gate F：生成 3–5 套 WGEN pilot weather

只有 seed Gate 通过后生成：

```text
101
102
103
104
105
```

若运行成本过高，至少生成 101、102、103，但优先完成 5 套。

这些必须是真正由：

```text
CNYC.CLI + DSSAT WGEN
```

生成的随机天气。

不得使用：
- 历史年份抽样；
- 217YCA deterministic scenario；
- 独立随机噪声；
- 简单乘法扰动；
- NASA/ERA5 替代；
- 复制原始 2004–2013 天气。

生成：

```text
results/yc_wgen_cli_pilot/weather_manifest.csv
```

字段至少包括：
- site
- seed
- cli_sha256
- candidate_weather_sha256
- dssat_version
- wgen_mode
- RSEED
- generated_weather_path
- weather_sha256

## 十二、WGEN pilot weather QC

对每个 seed 做基础物理与统计 QC。

基础物理：
- `RAIN >= 0`
- `SRAD >= 0`
- `TMAX >= TMIN`
- 日期完整
- 无重复
- 无 NaN
- 无 sentinel

统计比较基准：

```text
2004–2013 frozen candidate
```

每套 pilot 统计：

### RAIN
- annual total
- monthly total
- rainy days
- max daily rainfall
- longest dry spell
- wet-day amount quantiles

### TMAX / TMIN
- annual/monthly mean
- standard deviation
- min/max
- daily range

### SRAD
- annual/monthly mean
- standard deviation
- min/max

### 湿日/干日条件
- wet-day temperature
- dry-day temperature
- wet-day SRAD
- dry-day SRAD

输出：

```text
results/yc_wgen_cli_pilot/weather_qc_by_seed.csv
results/yc_wgen_cli_pilot/weather_qc_summary.json
```

## 十三、不要过度筛选随机天气

只有 3–5 个 pilot，因此禁止：
- 因某年降雨超过历史最大值就自动删除；
- 因某个 seed“不漂亮”就弃用；
- 只保留最接近历史平均的 seed；
- 根据 PPO 表现选 weather seed。

只有在明确存在以下问题时才失败：
- 物理不可能；
- 文件损坏；
- WGEN runtime error；
- 明显单位错误；
- 极端到足以说明参数/生成链路出错。

否则只记录差异。

## 十四、Gate G：DSSAT 单季 smoke

至少对：

```text
101
102
103
```

做 YC DSSAT 单季 smoke；104/105 成本可接受时也执行。

使用：
- 当前已校准 YC cultivar / soil / management 基础配置；
- 仅替换 weather；
- 不运行 PPO；
- 所有 pilot 使用相同非天气输入。

记录：
- exit code
- normal termination
- planting date
- anthesis date
- maturity date
- yield
- seasonal rainfall
- irrigation
- fertilizer
- warning/error log

输出：

```text
results/yc_wgen_cli_pilot/dssat_smoke_results.csv
```

通过条件：
1. 至少 3 个不同 seed 正常终止；
2. 无 weather parse error；
3. 无 `.CLI` lookup error；
4. 无明显日期越界；
5. 产量/物候可解析。

本轮不要求所有 seed 的 yield 都“好”。

## 十五、最终状态

只允许以下状态之一：

### `PASS_YC_WGEN_PILOT`

条件：
- candidate frozen；
- train-only `.CLI` 成功生成并通过 QC；
- seed 101 可复现；
- 101 与 102 有差异；
- 3–5 套 WGEN pilot 成功；
- pilot weather QC 无结构/物理错误；
- 至少 3 个 DSSAT smoke 正常完成。

通过后：

```text
下一任务 = 004_yc_ppo_weather_augmentation_experiment
```

### `PASS_WEATHER_CANDIDATE_CLI_MANUAL_REQUIRED`
candidate 没问题，但 WeatherMan 只能 GUI。

### `BLOCKED_CLI_GENERATION`
无法生成可信 `.CLI`，且无法提供可靠 GUI 路径。

### `BLOCKED_CLI_QC`
`.CLI` 已生成但结构/provenance 不可信。

### `BLOCKED_WGEN_RUNTIME`
`.CLI` 正常，但 WGEN 无法启动或读取。

### `BLOCKED_WGEN_SEED_REPRODUCIBILITY`
同 seed 不能复现。

### `BLOCKED_WGEN_SEED_NOT_EFFECTIVE`
不同 seed 未产生不同天气。

### `BLOCKED_WGEN_WEATHER_QC`
随机天气存在明确物理/结构错误。

### `BLOCKED_DSSAT_SMOKE`
天气生成正常，但至少 3 个 smoke 无法正常完成。

## 十六、本轮明确禁止 PPO

即使最终：

```text
PASS_YC_WGEN_PILOT
```

本轮也不得：
- 训练 PPO；
- 跑 baseline；
- 比较策略优劣；
- 调 reward；
- 根据 PPO 结果挑 weather seed。

## 十七、中文报告、PPT、实验记录

必须生成：

```text
docs/yc_train_only_cli_and_wgen_pilot.md
docs/yc_train_only_cli_and_wgen_pilot.pptx
results/yc_wgen_cli_pilot/experiment_log.md
```

全部主体使用中文。

报告至少包括：
1. frozen candidate SHA256；
2. DSSAT / WeatherMan / WGEN 工具链；
3. `.CLI` 生成方法；
4. `.CLI` provenance；
5. seed contract；
6. seed 101 重复结果；
7. 101 vs 102 差异；
8. 3–5 套 pilot weather；
9. pilot weather QC；
10. DSSAT smoke；
11. final Gate；
12. 下一步 PPO 实验设计。

## 十八、Git / GitHub

1. 开始前记录 branch、HEAD、git status。
2. 只提交本任务专属文件。
3. 不纳入既有用户修改。
4. 建议 commit：

```text
chore: validate YC train-only WGEN pilot
```

5. 遵守 `AGENTS.md`。
6. 未经用户明确批准不得 push。
7. 最终回复给出待批准 push 命令。

## 十九、Codex 最终回复格式

用中文依次汇报：

1. frozen weather candidate SHA256 是否与 003_05_01 一致。
2. 当前 DSSAT / WeatherMan / WGEN 版本和调用方式。
3. `.CLI` 是否成功生成；使用哪些年份。
4. `.CLI` SHA256 和 provenance。
5. weather seed 是否与 PPO seed 分离。
6. seed 101 两次是否完全复现。
7. seed 101 与 102 是否产生不同天气。
8. 实际生成多少套 WGEN pilot。
9. weather QC 是否通过。
10. 至少 3 个 DSSAT smoke 是否正常完成。
11. Final status。
12. 新增/修改文件。
13. Git commit / push 状态。
14. 下一步最小任务。
