# 003_06_03：确认 YC `CNYC.CLI` 的实际生成路径

## 一、任务背景

当前 YC 随机天气增强项目已经完成以下阶段：

```text
2004–2013 weather reconstruction
        ↓
frozen WGEN fitting candidate ✅
        ↓
DSSAT version history trace ✅
        ↓
confirm actual CNYC.CLI generation path   ← CURRENT TASK
        ↓
generate CNYC.CLI
        ↓
CLI QC
        ↓
WGEN seed pilot
        ↓
DSSAT smoke test
        ↓
formal PPO weather-augmentation experiment
```

当前已经冻结的 WGEN fitting weather：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

冻结 SHA256：

```text
4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
```

时间范围：

```text
2004-01-01 ~ 2013-12-31
```

共：

```text
3653 days
```

该 candidate 已经完成数据 QC，本任务不得重新重建或修改。

---

# 二、已有关键结论

前序审计已经确认：

## 2.1 历史 DSSAT 版本

保存于 2026-07-02 的 YC 2014 运行存在直接版本证据：

```text
DSSAT 4.8.0.024
```

因此：

```text
historical YC DSSAT version = 4.8.0.024
status = CONFIRMED
```

DSSAT 4.8.5 有历史实验记录支持，但当前未找到对应原始 output header。

当前 active runtime 的实际 DSSAT version 仍然未知。

---

## 2.2 Gym-DSSAT 与 WGEN

前序源码审计确认：

Gym-DSSAT wrapper 支持：

```text
random_weather=True
```

并可将 DSSAT weather mode 设置为：

```text
W
```

以及传递：

```text
rseed1
```

因此源码层存在：

```text
existing .CLI
        ↓
WGEN
        ↓
synthetic weather
```

的调用接口。

但是：

> 当前 Gym-DSSAT wrapper 中没有发现“从 historical daily weather 拟合新的 `.CLI`”的功能。

必须严格区分：

```text
A. WGEN consumes an existing .CLI
```

与：

```text
B. historical weather → fitting → new .CLI
```

本任务解决的是 **B**。

---

# 三、本任务唯一核心问题

请确定：

> 如何把已经冻结的 YC 2004–2013 daily weather，以科研可复现、符合 DSSAT/WGEN 体系的方式转换为新的 train-only `CNYC.CLI`？

本轮重点是**确认生成方法和输入要求**。

如果路径和接口已经足够明确，可以准备下一步生成所需文件和命令。

但本轮默认：

```text
DO NOT generate final CNYC.CLI yet
```

除非现有 repository 中已经存在一个经过明确验证、没有任何不确定参数、无需额外猜测即可直接运行的官方生成流程。

如果仍存在 station metadata、format、tool version 或 algorithm uncertainty，则停在“路径确认完成”，不要强行生成。

---

# 四、优先级原则

候选方法优先级：

```text
1. DSSAT 4.8.x 官方 WeatherMan / 官方配套工具
2. DSSAT 4.8.x 官方或明确随发行版提供的 CLI/WGEN parameter utility
3. DSSAT 官方文档明确规定的可复现参数计算流程
4. 只有以上不可用时，才评估自行实现参数估计
```

本任务不得直接跳到第 4 项。

不能因为：

```text
WeatherMan 暂时无法访问
```

就自动决定：

```text
自己写 Python 拟合 CLI
```

---

# 五、首先检查 repository 内已有证据

只在当前允许访问的 repository 范围内，系统检查：

```text
docs/
results/
references/
src/
scripts/
prompts/
benchmark_results/
```

以及其他明显相关目录。

重点寻找：

```text
*.CLI
*.CLI*
WeatherMan
WGEN
climate generator
weather generator
CLI generation
CLI format
random_weather
rseed1
```

---

# 六、检查已有 `.CLI` 示例

repository 已知存在其他站点 `.CLI`，例如历史审计提到的：

```text
benchmark_results/027_07_site_specific_stage_maskable_ppo/LC/readiness/baseline_runs/dssat_auto/input/CNLC.CLI
```

可以检查现有 `.CLI` 文件的：

```text
header
station code
latitude
longitude
elevation
monthly parameters
field structure
format
number of columns
units
```

目的仅限：

> 理解 DSSAT 4.8.x 当前项目实际使用的 `.CLI` 格式。

其他站点的 climate parameter：

```text
不得复制
不得改名
不得作为 YC 参数
```

---

# 七、确认 `.CLI` 文件究竟包含什么参数

需要根据 repository 中已有 `.CLI`、DSSAT documentation/reference 或现有代码，明确列出：

```text
CNYC.CLI
```

至少需要哪些字段。

对于每一个字段，请记录：

```text
field_name:
meaning:
unit:
time_scale:
source:
how_generated:
required_or_optional:
```

特别区分：

## 7.1 Station metadata

例如可能包括：

```text
station code
station name
latitude
longitude
elevation
```

具体以实际 DSSAT 4.8.x 格式为准，不要根据记忆猜。

---

## 7.2 Climate/WGEN statistics

例如可能涉及：

```text
RAIN occurrence probability
RAIN amount distribution parameters
TMAX statistics
TMIN statistics
SRAD statistics
wet-day / dry-day conditional statistics
monthly parameters
```

以上只是需要调查的方向。

**不得预先假设实际 CLI 字段就是这些。**

必须以当前 DSSAT 4.8.x `.CLI` 格式证据为准。

---

# 八、确认 WeatherMan 在流程中的作用

需要回答：

1. WeatherMan 是否是 DSSAT 4.8.x 官方生成 `.CLI` 的标准工具？
2. WeatherMan 是否能够：
   - import daily weather；
   - 计算 climate statistics；
   - 输出 `.CLI`；
3. 如果可以，其实际流程是什么？
4. 是否为 GUI-only？
5. 是否存在 batch / CLI interface？
6. Windows WeatherMan 生成的 `.CLI` 是否可以直接供 Linux DSSAT 4.8.x / Gym-DSSAT runtime 使用？
7. `.CLI` 是否为普通文本格式，因此与 OS 无关？
8. 是否存在 DSSAT 4.8.0 与 4.8.5 在 `.CLI` 格式上的差异？

如果 repository 内证据不足，请明确记录：

```text
NOT_CONFIRMED_FROM_REPOSITORY
```

不要自行补全。

---

# 九、确认 historical daily weather 的导入格式

当前 frozen candidate 是：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

本任务需要确定 WeatherMan / 官方工具实际接受什么输入。

例如可能是：

```text
DSSAT .WTH
CSV
fixed-width text
WeatherMan import template
```

但不能猜。

需要回答：

```text
required_import_format:
required_columns:
date_encoding:
units:
missing_value_encoding:
station_metadata_requirements:
```

并判断当前：

```text
yc_wgen_fitting_weather_2004_2013.csv
```

需要：

```text
direct import
```

还是：

```text
deterministic format conversion
```

如果只是格式转换，可以规划转换脚本。

但禁止改变 weather values。

---

# 十、严格保护 frozen weather candidate

不得修改：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

如果 WeatherMan 需要其他格式：

必须：

```text
frozen CSV
        ↓
read-only conversion
        ↓
new import file
```

不能：

```text
overwrite frozen CSV
```

任何转换后的文件都必须保存为新文件，并记录：

```text
source SHA256
output SHA256
row count
date range
variable mapping
unit conversion
```

如果本轮还不能确定导入格式，则不要创建转换文件。

---

# 十一、严格限制训练数据范围

最终 `CNYC.CLI` 只能来源于：

```text
2004–2013
```

禁止使用：

```text
2014–2023
```

进行：

```text
parameter fitting
bias correction
climate statistics estimation
station climatology estimation
```

Validation 数据必须继续完全隔离。

---

# 十二、确认 YC station metadata

生成 `CNYC.CLI` 前必须确认实际需要的 station metadata。

请在 repository 内查找已经使用过的 YC：

```text
station code
station ID
latitude
longitude
elevation
weather station name
```

优先来源：

```text
existing YC .WTH
existing DSSAT experiment files
existing station tables
existing project configuration
```

如果存在多个不同数值：

不要自行选择。

请列出：

```text
value
source file
context
difference
recommended resolution
```

只有一致且有证据的 metadata 才可以标为：

```text
CONFIRMED
```

---

# 十三、确认 station code 与 `CNYC.CLI` 命名关系

需要明确：

```text
CNYC.CLI
```

中的：

```text
CN
YC
```

分别代表什么。

并检查 YC 当前：

```text
.WTH
FileX
environment configuration
```

实际使用的 weather station code。

必须确认：

```text
CLI filename
CLI station identifier
WTH station identifier
FileX weather station identifier
```

是否必须完全匹配，以及匹配规则是什么。

这一步非常重要。

不能仅因为我们计划把文件命名为：

```text
CNYC.CLI
```

就默认 DSSAT 会自动找到并正确使用。

---

# 十四、确认 Gym-DSSAT 如何把 `.CLI` 放进运行目录

继续检查已有 wrapper 调用逻辑：

```text
auxiliary_file_paths
temporary run directory
basename copying
random_weather
weather mode W
```

需要回答：

1. `CNYC.CLI` 应由谁传入 `auxiliary_file_paths`？
2. 它最终被复制到什么目录？
3. DSSAT/WGEN 如何寻找 `.CLI`？
4. 是否只凭 basename？
5. 是否还需要修改 FileX？
6. `random_weather=True` 后是否会自动读取 station-matched `.CLI`？
7. 是否需要额外 environment variable 或 config？

本轮不要修改正式 YC PPO pipeline。

只确认机制。

---

# 十五、判断实际生成路线

根据证据，对以下路线逐项判断：

## Route A：WeatherMan

```text
frozen YC weather
        ↓
WeatherMan import
        ↓
WeatherMan climate statistics
        ↓
CNYC.CLI
```

状态使用：

```text
READY
LIKELY_READY
BLOCKED_BY_TOOL_ACCESS
NOT_SUPPORTED
UNKNOWN
```

---

## Route B：其他 DSSAT official utility

如果发现明确官方工具：

记录：

```text
tool_name
version
input
output
evidence
availability
```

---

## Route C：manual / Python parameter fitting

只有前两项明确无法使用时，才讨论。

即便讨论，本轮也：

```text
DO NOT IMPLEMENT
```

只需要说明：

```text
which CLI parameters would need to be reproduced
what official formulas/distributions would be required
what documentation is missing
```

---

# 十六、本任务期望得到的“最小可执行流程”

最终请尽量给出一个非常具体的 next-step workflow，例如：

```text
1. Install/open DSSAT 4.8.x WeatherMan on Windows
2. Convert frozen YC CSV to <required import format>
3. Import YC 2004–2013 weather
4. Define station metadata
5. Run <specific WeatherMan function>
6. Export CNYC.CLI
7. copy generated CNYC.CLI into repository
8. verify file structure and provenance
9. run WGEN pilot
```

以上只是结构示意。

**具体步骤必须来自本轮确认的证据。**

不要照抄示例。

---

# 十七、明确 blocker

本轮必须最终判断：

```text
Can we generate CNYC.CLI now?
```

只能选择：

```text
YES
YES_AFTER_SIMPLE_FORMAT_CONVERSION
BLOCKED_BY_WEATHERMAN_ACCESS
BLOCKED_BY_UNKNOWN_IMPORT_FORMAT
BLOCKED_BY_UNKNOWN_STATION_METADATA
BLOCKED_BY_UNKNOWN_CLI_FORMAT
BLOCKED_BY_OTHER
```

如果有多个 blocker，可以同时列出。

---

# 十八、本任务禁止事项

本轮禁止：

1. 修改 frozen weather candidate；
2. 使用 2014–2023 validation 数据；
3. 猜测 `.CLI` climate parameters；
4. 从其他站点复制 climate parameters；
5. 手工拼接一个“看起来像” `CNYC.CLI` 的文件；
6. 修改 PPO；
7. 修改 reward；
8. 修改 action space；
9. 修改 observation space；
10. 开启正式 `random_weather=True`；
11. 运行正式 PPO；
12. 修改 LC；
13. 修改 SY；
14. 修改 HL；
15. 修改 FQ；
16. 删除 baseline code；
17. 绕过 `AGENTS.md`；
18. `git push`。

---

# 十九、结果目录

将本轮证据和结果保存到：

```text
results/yc_wgen_cli_pilot/003_06_03/
```

建议包括：

```text
cli_format_inventory.txt
cli_field_structure.json
yc_station_metadata_audit.json
weatherman_generation_path.txt
gym_dssat_cli_integration.txt
cli_generation_readiness.json
```

具体文件名可以合理调整。

---

# 二十、Markdown 报告

生成：

```text
docs/yc_cli_generation_path.md
```

正文使用中文。

至少包括：

```text
1. task scope
2. known starting point
3. existing CLI examples
4. CLI field structure
5. YC station metadata
6. station code / filename matching
7. WeatherMan role
8. required import format
9. Gym-DSSAT CLI integration
10. candidate generation routes
11. blockers
12. recommended executable workflow
13. readiness decision
14. next task
15. files changed
16. git status
```

技术名称、路径、字段名保持英文。

---

# 二十一、PPT 任务记录

同时生成中文 PPT：

```text
docs/yc_cli_generation_path.pptx
```

建议 5–7 页：

```text
1. 当前研究位置
2. CLI 在 WGEN 中的作用
3. CNYC.CLI 所需结构
4. YC station metadata
5. WeatherMan / official generation route
6. current blockers
7. next executable step
```

不得加入尚未产生的 WGEN 或 PPO 结果。

---

# 二十二、Git 与 GitHub 备份

完成后：

1. 检查 `git diff`；
2. 只 stage 本轮文件；
3. local commit；
4. commit message：

```text
chore: confirm YC CLI generation path
```

5. 按项目规范记录 GitHub backup 状态；
6. **未经用户明确批准不得执行 `git push`**。

如果需要 GitHub 备份但尚未授权：

```text
GitHub backup pending explicit user approval
```

---

# 二十三、最终终端摘要

任务完成后必须直接返回：

```text
=== YC CLI GENERATION PATH SUMMARY ===

frozen_weather_candidate:
frozen_weather_sha256:

historical_dssat_version:
historical_dssat_version_status:

target_cli:
target_station_code:

cli_format_status:
cli_required_fields:

yc_station_metadata_status:

weatherman_role:
weatherman_generation_capability:
weatherman_access_status:

official_alternative_cli_generator:

required_weather_import_format:
candidate_conversion_required:

gym_dssat_cli_integration_status:
random_weather_current_status:

preferred_generation_route:

can_generate_cnyc_cli_now:
blocking_items:

exact_next_step:

weather_candidate_modified: NO
validation_data_used: NO
cli_generated:
ppo_modified: NO
other_sites_modified: NO

report_md:
report_pptx:
results_directory:

git_commit:
git_push: NO
github_backup_status:
```

其中：

```text
can_generate_cnyc_cli_now:
```

应明确使用类似：

```text
YES
YES_AFTER_SIMPLE_FORMAT_CONVERSION
BLOCKED_BY_WEATHERMAN_ACCESS
BLOCKED_BY_UNKNOWN_IMPORT_FORMAT
BLOCKED_BY_UNKNOWN_STATION_METADATA
BLOCKED_BY_UNKNOWN_CLI_FORMAT
BLOCKED_BY_OTHER
```

不要只写模糊描述。

---

# 二十四、完成标准

只有满足以下条件，本任务才算完成：

1. 明确 `.CLI` 在当前 DSSAT/WGEN 流程中的作用；
2. 明确当前项目 `.CLI` 的实际格式结构；
3. 明确生成 `CNYC.CLI` 所需字段；
4. 明确 YC station metadata 状态；
5. 明确 station code / CLI filename / WTH / FileX 的匹配关系；
6. 明确 frozen candidate 是否需要格式转换；
7. 明确 WeatherMan 是否是优先生成工具；
8. 明确是否存在其他 DSSAT official generator；
9. 明确 Gym-DSSAT 如何消费 `CNYC.CLI`；
10. 给出 `can_generate_cnyc_cli_now` 的明确判断；
11. 给出下一步可执行操作；
12. 不修改 frozen candidate；
13. 不使用 validation 数据；
14. 不猜 climate parameters；
15. 不修改 PPO；
16. 生成中文 Markdown + PPT；
17. 保存本轮 evidence/results；
18. local git commit；
19. 未经用户批准不执行 `git push`。
