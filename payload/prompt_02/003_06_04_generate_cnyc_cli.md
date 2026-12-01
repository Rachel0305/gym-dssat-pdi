# 003_06_04：实现可复现的 YC `CNYC.CLI` 生成器并生成 candidate

## 一、任务定位

当前 YC 随机天气增强项目已经完成：

```text
2004–2013 weather reconstruction
        ↓
frozen WGEN fitting candidate ✅
        ↓
DSSAT version history trace ✅
        ↓
CLI generation path audit ✅
        ↓
implement reproducible CLI fitter + generate CNYC.CLI candidate   ← CURRENT
        ↓
CLI static QC
        ↓
Gym-DSSAT WGEN seed pilot
        ↓
DSSAT smoke test
        ↓
formal PPO weather-augmentation experiment
```

本任务不再继续泛化审计 WeatherMan 版本。

本任务目标是：

> 基于 DSSAT 官方文档、官方/公开 DSSAT 源码及当前项目已有 `.CLI` 样本，明确 WGEN/CLI 必需字段的数学定义与计算规则；在定义充分的前提下，编写一个可复现的 Python 生成器，只读取冻结的 YC 2004–2013 daily weather，并生成新的 train-only `CNYC.CLI` candidate。

如果仅有个别必需字段仍缺乏可靠定义：

> 只在该具体字段处停止并报告 blocker，不得把整个任务退回成“DSSAT 版本未知”。

---

# 二、冻结输入

唯一允许用于气候统计拟合的天气输入：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

已冻结 SHA256：

```text
4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
```

范围：

```text
2004-01-01 ~ 2013-12-31
3653 days
```

核心天气变量：

```text
DATE
SRAD
TMAX
TMIN
RAIN
```

禁止使用：

```text
2014–2023
```

进行任何：

```text
parameter fitting
climatology calculation
bias correction
monthly statistics estimation
WGEN parameter estimation
```

---

# 三、已确认 YC metadata

当前已确认：

```text
station_id = CNYC
latitude = 36.830
longitude = 116.570
elevation = 22 m
```

来源是训练期 YC `.WTH` 头部一致记录。

当前目标文件：

```text
CNYC.CLI
```

已知公开 DSSAT `SECLI.for` 源码表明：

```text
WSTA=CNYC0801
weather mode=W
```

时 `.CLI` basename 静态推导为：

```text
CNYC.CLI
```

但本任务暂不运行正式 Gym-DSSAT/WGEN，只生成 candidate 并做静态 QC。

---

# 四、核心原则

## 4.1 不依赖人工 WeatherMan GUI 才能完成

优先目标是：

```text
frozen daily weather
        ↓
documented DSSAT/WGEN statistical definitions
        ↓
reproducible Python implementation
        ↓
CNYC.CLI
```

WeatherMan 可以作为算法/字段定义参考或未来交叉验证来源，但不要求本任务必须人工打开 GUI。

## 4.2 不允许“照着其他站点抄参数”

可以读取其他站点 `.CLI`：

```text
用于：
format reference
field order
decimal formatting
section structure
```

禁止用于：

```text
copy climate parameters
copy WGEN statistics
fill YC missing values
guess YC parameters
```

## 4.3 不允许凭字段名猜公式

每一个被写入 `CNYC.CLI` 的统计字段，必须有：

```text
field_name
definition
formula_or_algorithm
input_variables
time_scale
units
source_reference
implementation_function
```

如果字段定义不能从可靠资料确认：

```text
status = UNRESOLVED
```

不得编造。

---

# 五、第一阶段：建立 CLI/WGEN 参数字典

结合：

```text
DSSAT official documentation
DSSAT public source code
repository CLI samples
WeatherMan legacy documentation
```

建立机器可读参数字典：

```text
results/yc_wgen_cli_pilot/003_06_04/cli_parameter_definitions.json
```

至少覆盖当前项目样本中出现的以下区段：

```text
*CLIMATE
*MONTHLY AVERAGES
*WGEN PARAMETERS
*RANGE CHECK VALUES
*FLAGGED DATA COUNT
```

重点解释 WGEN 参数：

```text
SDMN
SDSD
SWMN
SWSD
XDMN
XDSD
XWMN
XWSD
NAMN
NASD
ALPHA
RTOT
PDW
RNUM
```

以及 monthly averages / climate metadata 中真正需要重新计算的字段。

对于每个字段至少记录：

```json
{
  "field_name": "",
  "section": "",
  "meaning": "",
  "unit": "",
  "time_scale": "",
  "required_for_wgen": true,
  "formula_or_algorithm": "",
  "source_type": "",
  "source_reference": "",
  "confidence": "",
  "implementation_status": ""
}
```

`confidence` 建议使用：

```text
DIRECT_OFFICIAL_DEFINITION
OFFICIAL_SOURCE_INFERRED
LEGACY_OFFICIAL_DEFINITION
PROJECT_FORMAT_ONLY
UNRESOLVED
```

---

# 六、必须优先核实的统计逻辑

不要先假定公式。

请从官方文档/源码中核实以下概念如何定义：

## 6.1 Wet / dry day

确认 DSSAT/WeatherMan 对：

```text
wet day
dry day
```

的阈值定义。

特别确认：

```text
RAIN > 0
RAIN >= threshold
或其他规则
```

不得自行决定。

## 6.2 Rain occurrence statistics

确认：

```text
PDW
```

的准确含义。

需要判断它是否表示例如：

```text
P(wet today | dry yesterday)
```

或其他定义。

如果还有与：

```text
P(wet today | wet yesterday)
```

相关的参数，请明确它是否直接存储、还是由其他 CLI 字段推导。

## 6.3 Rain amount distribution

确认：

```text
ALPHA
RTOT
RNUM
```

在 WGEN 中各自是什么。

重点确认：

```text
ALPHA
```

是否为湿日降雨量的 gamma/exponential distribution parameter，以及具体估计方法。

禁止仅根据通用 WGEN 文献自行选择 estimator。

必须尽量对齐 DSSAT/WeatherMan 的实现。

## 6.4 TMAX / TMIN conditional statistics

确认：

```text
XDMN
XDSD
XWMN
XWSD

NAMN
NASD
```

具体分别对应：

```text
dry-day TMAX
wet-day TMAX
TMIN
```

还是其他定义。

如果 TMIN 也区分 wet/dry，但当前 CLI 只保存某一组参数，需要从 DSSAT 逻辑解释原因。

## 6.5 SRAD conditional statistics

确认：

```text
SDMN
SDSD
SWMN
SWSD
```

分别对应的 dry/wet-day solar radiation statistics。

## 6.6 Monthly aggregation

确认所有 WGEN 参数是否：

```text
按 calendar month 1–12 独立统计
```

以及跨年边界的 wet/dry transition 如何处理。

例如：

```text
Dec 31 -> Jan 1
```

是否计入 transition。

必须根据 DSSAT/WeatherMan 规则实现，不要自己猜。

---

# 七、读取 DSSAT 官方/公开源码时的要求

如果需要通过 DSSAT public source 理解算法：

重点寻找与以下内容有关的模块：

```text
WGEN
Weather
SECLI
SIMMETEO
WeatherMan-related routines
CLI reader
climate parameter handling
```

优先追踪：

```text
parameter read
parameter use
parameter transformation
random generation
```

如果源码只展示“如何消费某参数”，但不展示“如何从历史天气估计该参数”，必须明确区分：

```text
generation/use formula
vs
parameter fitting formula
```

不能把前者误当后者。

---

# 八、允许使用公开文献补充，但必须满足条件

如果 DSSAT 官方文档没有给出完整 fitting formula，可以查找：

```text
DSSAT WeatherMan documentation
WGEN original documentation/paper
WeatherMan algorithm references
DSSAT-specific implementation references
```

只有当资料能够合理支持：

> “这就是 DSSAT/WeatherMan 所采用或明确继承的计算定义”

时才可实现。

如果只能找到一般 WGEN 理论，但无法证明 DSSAT/WeatherMan 使用同一 estimator：

```text
标记为 unresolved
```

不要偷偷替换为通用公式。

---

# 九、第二阶段：实现生成器

如果所有 `required_for_wgen=true` 的关键字段均已达到：

```text
DIRECT_OFFICIAL_DEFINITION
OFFICIAL_SOURCE_INFERRED
LEGACY_OFFICIAL_DEFINITION
```

且不存在影响数值的 `UNRESOLVED` 必需字段，则实现：

```text
scripts/build_dssat_cli.py
```

建议 CLI interface：

```bash
python scripts/build_dssat_cli.py   --weather results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv   --station CNYC   --latitude 36.830   --longitude 116.570   --elevation 22   --start-date 2004-01-01   --end-date 2013-12-31   --output results/yc_wgen_cli_pilot/003_06_04/generated/CNYC.CLI
```

具体参数可以按工程实际调整。

必须：

1. 默认只读输入；
2. 不修改 frozen candidate；
3. 明确检查 input SHA256；
4. 检查日期范围；
5. 检查 3653 rows；
6. 检查无 duplicate DATE；
7. 检查核心天气变量无 missing；
8. 检查：

```text
TMAX >= TMIN
RAIN >= 0
SRAD >= 0
```

9. 如果输入 hash 与 frozen hash 不一致：
   - 默认停止；
   - 不允许静默继续。

---

# 十、必须输出中间统计表

不能只吐一个 `CNYC.CLI`。

至少生成：

```text
results/yc_wgen_cli_pilot/003_06_04/generated/
```

下的：

```text
CNYC.CLI
monthly_wgen_statistics.csv
monthly_weather_summary.csv
cli_generation_metadata.json
cli_generation_log.txt
```

`monthly_wgen_statistics.csv` 应让人能够逐月检查：

```text
month
dry_day_count
wet_day_count
rain_total
rainy_day_count
transition counts
各 WGEN parameter
```

具体列根据最终确认算法设置。

`cli_generation_metadata.json` 至少记录：

```text
input_path
input_sha256
output_path
output_sha256
station
latitude
longitude
elevation
start_date
end_date
row_count
algorithm_sources
script_git_commit_if_available
generation_timestamp
unresolved_fields
warnings
```

---

# 十一、CLIMATE metadata 的处理

以下 metadata 已确认：

```text
INSI/CNYC
LAT
LONG
ELEV
```

对于：

```text
TAV
AMP
ANGA
ANGB
REFHT
WNDHT
GSST
GSDU
SOURCE
START
DURN
```

必须逐项分类：

```text
A. 可以直接由 frozen 2004–2013 weather 计算
B. 已有可信 YC train-only metadata
C. DSSAT/WGEN 可缺省/可用 missing sentinel
D. 必需但当前 unresolved
```

禁止：

```text
复制旧 CNYC.CLI
复制其他站点
直接使用参考期未知的旧 TAV/AMP
把 -99.0 当成真实值
猜 Angstrom coefficients
```

如果某些字段不影响 WGEN，且官方格式允许缺失/缺省：

可以按官方缺省规则写入。

但必须在：

```text
cli_generation_metadata.json
```

记录。

---

# 十二、关于 TAV / AMP

请专门核实：

```text
TAV
AMP
```

的 DSSAT 定义。

如果可由 frozen 2004–2013 daily TMAX/TMIN 直接按 DSSAT 定义计算：

则必须从当前 train-only 数据重新计算。

不得沿用旧 WTH header 中：

```text
TAV=14.0
AMP=28.9
```

除非能证明它们恰好是同一 2004–2013 train-only 窗口计算结果。

---

# 十三、关于 growing season 字段

对于：

```text
GSST
GSDU
```

先确认：

1. 它们是否属于 WGEN 必需字段；
2. 是否仅供其他 WeatherMan功能；
3. DSSAT internal WGEN 是否读取；
4. 是否允许 missing/default。

如果它们不是 WGEN 数值生成必需字段：

不要为了“文件看起来完整”而猜。

---

# 十四、关于 Angstrom A/B

对于：

```text
ANGA
ANGB
```

确认其用途。

如果它们仅用于从 sunshine hours 推 SRAD，而我们的输入已经有：

```text
SRAD
```

并且 WGEN/CLI 可不依赖它们，则按官方允许的 missing/default 规则处理。

不得猜经验系数。

---

# 十五、CLI 文本格式

必须以当前 repository 中完整 `.CLI` 样本为格式参考，例如：

```text
CNSY.CLI
```

只参考：

```text
section order
header labels
column alignment
numeric precision
line structure
```

禁止复制任何气候数值。

生成器应尽量保持：

```text
deterministic output
```

即：

```text
same input + same code
→ byte-identical CNYC.CLI
```

如果 timestamp 会破坏 byte reproducibility：

不要把动态时间写入 `CNYC.CLI` 本体；

timestamp 可写入 metadata JSON。

---

# 十六、实现单元测试

建议新增：

```text
tests/test_build_dssat_cli.py
```

至少测试：

1. frozen input hash check；
2. month partition；
3. wet/dry classification；
4. transition counting；
5. parameter calculation；
6. leap year handling；
7. `TMAX < TMIN` rejection；
8. negative rain/SRAD rejection；
9. deterministic output；
10. 12-month output completeness。

如果项目当前没有测试框架，可用最小 Python assertions 或现有测试方式。

---

# 十七、独立数值交叉检查

对于关键 WGEN 参数：

至少实现一个独立的 secondary calculation path 或 explicit audit calculation。

例如：

```text
主函数计算
vs
独立 pandas/groupby 检查
```

确认结果一致。

不要让：

```text
同一个函数算一次然后自己证明自己正确
```

---

# 十八、与已有 CLI 样本的结构 QC

对新生成的：

```text
CNYC.CLI
```

检查：

```text
sections present
12 months present
numeric parsing
station identifier
latitude/longitude/elevation
no NaN
no inf
no malformed rows
```

并与一个仓库内完整 `.CLI`：

```text
仅比较 schema/section structure
```

不得比较参数“应该接近”。

---

# 十九、如果定义足够：直接生成 candidate

如果必需字段定义全部解决：

必须在本任务中直接生成：

```text
results/yc_wgen_cli_pilot/003_06_04/generated/CNYC.CLI
```

并明确：

```text
cli_generated = YES
cli_status = CANDIDATE_READY_FOR_WGEN_SMOKE
```

本任务仍然不：

```text
启用正式 PPO
运行 formal training
```

---

# 二十、如果只有个别必需字段 unresolved

如果发现例如：

```text
ALPHA estimator unresolved
```

则：

1. 已完成的字段定义与代码可以保留；
2. 不能伪造 `CNYC.CLI`；
3. 必须明确列出：

```text
exact unresolved field
why unresolved
what source was checked
what evidence is missing
smallest next action needed
```

最终状态：

```text
cli_generated = NO
blocker = SPECIFIC_FIELD_DEFINITION_UNRESOLVED
```

禁止再次输出泛化的：

```text
DSSAT version unknown
WeatherMan unavailable
```

除非该版本差异确实直接改变该字段计算公式。

---

# 二十一、禁止再次把版本问题扩大化

已知历史运行：

```text
DSSAT 4.8.0.024
```

已获得直接历史证据。

本任务不要求先证明 active runtime 精确版本才能开始参数实现。

只有当：

```text
4.8.0.024 与 4.8.5 对某个具体 CLI/WGEN 字段算法存在实际差异
```

时，才允许把版本作为 blocker。

否则：

```text
active runtime version unknown
```

只能记录为后续 smoke-test context，不能阻止本轮生成器实现。

---

# 二十二、禁止事项

禁止：

1. 修改 frozen weather candidate；
2. 使用 2014–2023；
3. 复制其他站点 climate parameters；
4. 复制旧不满足 train-only provenance 的 `CNYC.CLI`；
5. 猜 WGEN parameter；
6. 猜 Angstrom coefficients；
7. 把 `-99` 当真实仪器高度；
8. 为了通过测试人为调整参数；
9. 修改 PPO reward；
10. 修改 action space；
11. 修改 observation space；
12. 修改 LC/SY/HL/FQ；
13. 删除 baseline code；
14. 正式 PPO training；
15. `git push`。

---

# 二十三、下一阶段接口准备

如果 `CNYC.CLI` 成功生成，本任务可以额外准备但不正式执行一个 isolated WGEN pilot 配置说明：

```text
CNYC.CLI
+ random_weather=True
+ weather_seed
```

并说明下一任务应如何：

```text
weather_seed = 101,102,103,104,105
```

验证：

```text
same seed -> identical weather
different seed -> different weather
```

但是本轮不要正式运行 PPO。

---

# 二十四、结果目录

本任务所有结果放入：

```text
results/yc_wgen_cli_pilot/003_06_04/
```

建议结构：

```text
results/yc_wgen_cli_pilot/003_06_04/
├── definitions/
├── generated/
│   ├── CNYC.CLI
│   ├── monthly_wgen_statistics.csv
│   ├── monthly_weather_summary.csv
│   ├── cli_generation_metadata.json
│   └── cli_generation_log.txt
├── validation/
│   ├── cli_schema_check.json
│   ├── parameter_crosscheck.json
│   └── test_results.txt
└── experiment_log.md
```

如果未生成 CLI：

```text
generated/CNYC.CLI
```

不得创建 fake/placeholder 文件。

---

# 二十五、文档记录

生成中文 Markdown：

```text
docs/yc_cli_generator_implementation.md
```

正文使用中文。

至少包括：

```text
1. task scope
2. frozen input
3. parameter definition sources
4. CLI field dictionary
5. wet/dry and transition definitions
6. precipitation parameter fitting
7. temperature parameter fitting
8. SRAD parameter fitting
9. climate metadata calculation
10. implementation architecture
11. tests and cross-checks
12. generated CNYC.CLI summary
13. unresolved items
14. readiness for WGEN smoke
15. files changed
16. git status
```

---

# 二十六、PPT 任务记录

生成中文 PPT：

```text
docs/yc_cli_generator_implementation.pptx
```

建议 6–8 页：

```text
1. 当前任务位置
2. historical weather -> CLI -> WGEN 逻辑
3. WGEN parameter definitions
4. 参数计算实现
5. CNYC.CLI 结构
6. QC / unit tests
7. blocker or generated candidate
8. 下一步 WGEN seed pilot
```

PPT 中不得声称尚未运行的 WGEN/PPO 结果。

---

# 二十七、Codex prompt 记录

本任务 prompt 应保存于：

```text
prompts/003_06_04_generate_cnyc_cli.md
```

如果当前任务本身由此 prompt 启动，则不要再创建重复编号文件。

---

# 二十八、Git 与 GitHub

完成后：

1. `git diff`；
2. 只 stage 本任务文件；
3. local commit；
4. commit message：

```text
feat: build reproducible YC DSSAT CLI generator
```

5. 关键代码、docs、results metadata 纳入 commit；
6. 大型临时构建产物不要提交；
7. 按项目规则记录 GitHub backup 状态；
8. **未经用户明确批准不得执行 `git push`**。

记录：

```text
GitHub backup pending explicit user approval
```

---

# 二十九、最终终端摘要

任务完成后必须直接返回：

```text
=== YC CNYC.CLI GENERATION SUMMARY ===

frozen_weather_candidate:
frozen_weather_sha256:
input_hash_verified:

station_id:
latitude:
longitude:
elevation:

parameter_definition_status:
required_wgen_fields_total:
required_wgen_fields_resolved:
required_wgen_fields_unresolved:

wet_day_definition:
transition_definition:
rain_amount_distribution:
temperature_conditioning:
srad_conditioning:

generator_script:
tests_status:
crosscheck_status:

cli_generated:
cli_path:
cli_sha256:
cli_status:

monthly_statistics_path:
metadata_path:

validation_data_used: NO
weather_candidate_modified: NO
other_site_parameters_copied: NO

remaining_blockers:
recommended_next_step:

next_stage:
WGEN_SEED_PILOT if cli_generated=YES

report_md:
report_pptx:
results_directory:

git_commit:
git_push: NO
github_backup_status:
```

如果成功：

```text
cli_generated: YES
cli_status: CANDIDATE_READY_FOR_WGEN_SMOKE
```

如果失败：

```text
cli_generated: NO
remaining_blockers:
- <具体 field>
```

不得只写：

```text
WeatherMan unavailable
DSSAT version unknown
```

除非它们确实直接阻止某个必需参数定义。

---

# 三十、完成标准

任务成功完成必须满足：

1. frozen input hash 已验证；
2. 没有使用 validation 数据；
3. WGEN 必需字段逐项有定义与来源；
4. 不凭字段名猜公式；
5. 实现可复现 Python generator；
6. 生成中间统计表；
7. 有 unit tests；
8. 有独立数值 cross-check；
9. 如果定义充分，直接生成 `CNYC.CLI` candidate；
10. 如果不能生成，只允许因具体 unresolved field 停止；
11. 不再因泛化“版本未知”停止；
12. 不修改 PPO；
13. 不修改其他站点；
14. 生成中文 Markdown + PPT；
15. 保存完整实验记录；
16. local git commit；
17. 未经用户批准不执行 `git push`。
