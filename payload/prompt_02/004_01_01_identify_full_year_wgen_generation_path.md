# 004_01_01：定位 YC 完整全年 WGEN 的官方可自动化生成路径

## 一、任务目标

当前 Gate A 已完成：

- `build_dssat_cli.py` 的 14 个 WGEN 参数已逐项审计；
- 12 个月 × 14 参数 = 168 个参数月值独立复算一致；
- 冻结 `CNYC.CLI` 保持不变；
- 当前湿日定义保持 `RAIN > 0.0 mm`；
- 不重新拟合 WGEN 参数。

当前 Gate B 的唯一 blocker 是：

> 现有 Gym-DSSAT + DSSAT WGEN 运行只捕获玉米单季模拟期（约 116–120 天），不能用于全年气候质量验证。

本轮只回答：

> **DSSAT 官方体系中，怎样在不修改当前 Gym-DSSAT 生产运行环境的前提下，自动、可审计地生成一个完整 365/366 天的 WGEN 随机天气年份？**

本轮不要生成 100 年。

---

# 二、硬性原则

## 不做

```text
NO PPO
NO reward changes
NO action/observation changes
NO WGEN refit
NO wet-day threshold change
NO DSSAT runtime rebuild
NO patch to current DSSAT binary
NO modification of current Gym-DSSAT environment
NO changes to CNYC.CLI
NO changes to frozen fitting weather
NO PPT/PPTX
```

## 允许

仅做：

```text
read-only inspection
source tracing
local installation discovery
official documentation inspection
isolated temporary smoke if a verified existing executable/path is found
```

不得为了尝试某条路径而安装编译器、重装 DSSAT、覆盖环境变量或修改现有容器。

---

# 三、已知输入

正式 CLI：

```text
results/yc_wgen_cli_pilot/003_06_05_02/final/CNYC.CLI
```

SHA256：

```text
65CF134600A5881706A5D435E1A09B276ED92A21FA5ABE2E18AAF63AF1E3A929
```

冻结拟合天气：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

SHA256：

```text
4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
```

当前 DSSAT：

```text
DSSAT 4.8.0.024
```

当前 Gym-DSSAT distribution：

```text
gym-dssat-pdi==0.0.5
```

---

# 四、优先调查的路径

按以下优先级调查。

## Path A：WeatherMan 是否已经安装并可自动化调用

检查 Windows / DSSAT 安装目录中是否存在：

```text
WeatherMan
weatherman
WeatherMan.exe
相关 batch / CLI / utility
```

记录：

```text
path
version
file hash
是否 GUI-only
是否支持 command line arguments
是否支持 batch generation
是否可以指定 climate/CLI file
是否可以指定 random seed
是否可以指定 generation start/end date
是否可以导出 WTH / CSV / TXT
```

如果存在帮助参数：

```text
--help
-h
/?
```

可以只读调用。

不要启动会修改配置的安装程序。

---

## Path B：官方 DSSAT 工具链是否有 standalone weather-generation utility

检查：

```text
DSSAT installation
DSSAT source tree
official docs
utilities
WeatherMan-related code
WGEN-related executables/scripts
```

寻找是否有：

```text
standalone generator
batch utility
simulation utility
weather export utility
```

必须区分：

```text
真正调用 DSSAT/WGEN
vs
我们自己重新实现 WGEN
```

本轮只接受前者。

---

## Path C：是否存在官方 DSSAT CSM 配置方式，使 WGEN 连续运行完整日历年

如果没有独立 utility，检查：

> 是否能利用现有 DSSAT executable 的官方 simulation configuration，让 weather module 从 1 月 1 日持续调用到 12 月 31 日，而不因作物成熟提前终止？

必须源码追踪：

```text
WGEN.for
Weather module caller
daily simulation loop
simulation start date
simulation end date
crop termination condition
SEASEND / ENDING / ENDRUN flow
```

回答：

```text
weather generation duration 是由什么变量控制？
是否必须绑定 crop lifecycle？
是否存在 fallow / no-crop / sequence / simulation-control 模式可让日循环跑满一年？
```

不要靠猜。

---

# 五、官方依据

优先使用：

```text
DSSAT v4.8.0.24 source
DSSAT official documentation
WeatherMan official documentation
DSSAT official website / manuals
```

如果使用网络资料，记录：

```text
URL
title
version/date
relevance
```

不要把论坛推测当作主要证据。

---

# 六、必须建立的候选路径表

输出：

```text
results/yc_wgen_cli_pilot/004_01/full_year_path_audit/full_year_wgen_path_candidates.csv
```

字段至少：

```text
path_id
path_name
official_or_third_party
existing_locally
requires_installation
requires_runtime_modification
supports_full_year
supports_seed_control
supports_batch
supports_export
uses_official_wgen
evidence
risk
status
```

`status`：

```text
VIABLE
VIABLE_WITH_NOTE
NOT_VIABLE
UNKNOWN
```

---

# 七、路径选择规则

优先选择同时满足：

```text
uses_official_wgen = YES
full_year = YES
seed_control = YES or auditable equivalent
batch/automation = YES
current_runtime_modified = NO
```

如果多个可用，排序标准：

```text
1. official
2. existing locally
3. non-invasive
4. batchable
5. deterministic seed control
6. easy export
7. easy audit
```

---

# 八、如果找到可用路径

如果找到一个明确可用且无需安装/改环境的路径：

可以在**隔离临时目录**中做一次最小 smoke：

```text
one seed only
one complete calendar year only
```

例如：

```text
seed = 1001
Jan 1 → Dec 31
```

要求捕获：

```text
DATE
DOY
RAIN
SRAD
TMAX
TMIN
```

验证：

```text
365/366 rows
continuous dates
no duplicate dates
no NaN/Inf
RAIN >= 0
SRAD >= 0
TMAX >= TMIN
```

并保存：

```text
results/yc_wgen_cli_pilot/004_01/full_year_path_audit/smoke/
```

如果需要用户手动操作 GUI 才能执行：

```text
不要自行假设点击流程已完成
```

只记录：

```text
manual_gui_required = YES
```

并写出最短手工验证步骤，但不要把“手工点 100 次”作为正式方案。

---

# 九、如果找不到可自动化路径

不要改环境。

报告：

```text
NO_VERIFIED_AUTOMATED_FULL_YEAR_WGEN_PATH
```

并按优先级给出下一步：

```text
A. one-time manual WeatherMan smoke
B. investigate an isolated official utility
C. only if necessary, design a minimal isolated wrapper around official DSSAT WGEN source
```

其中 C 必须是最后选择。

---

# 十、特别需要回答的问题

最终报告必须直接回答以下问题：

1. WeatherMan 是否安装？
2. 如果安装，版本和路径是什么？
3. WeatherMan 是否支持 command-line / batch？
4. 是否能控制 random seed？
5. 是否能生成完整 365/366 天？
6. 是否能导出逐日 RAIN/SRAD/TMAX/TMIN？
7. 是否能直接使用我们的 `CNYC.CLI`？
8. DSSAT CSM 本身是否存在不依赖 crop maturity 的全年 WGEN 调用方式？
9. 当前 116–120 天为什么会结束？
10. 推荐的正式全年生成路径是什么？
11. 这条路径是否需要修改当前 Gym-DSSAT/DSSAT 环境？
12. 是否已经完成单年 smoke？

---

# 十一、结果文件

目录：

```text
results/yc_wgen_cli_pilot/004_01/full_year_path_audit/
```

至少包含：

```text
full_year_wgen_path_candidates.csv
source_trace.md
local_installation_audit.txt
path_decision.json
```

若 smoke 成功：

```text
smoke/seed_1001_full_year.csv
smoke/smoke_qc.json
```

---

# 十二、中文报告

生成：

```text
docs/yc_full_year_wgen_generation_path_audit.md
```

内容：

```text
1. blocker definition
2. current known behavior
3. WeatherMan local audit
4. standalone utility audit
5. DSSAT CSM source trace
6. candidate paths
7. selected path
8. whether manual GUI is required
9. whether current runtime must change
10. optional one-year smoke
11. next step
12. files changed
13. tests
14. git status
```

---

# 十三、测试与 Git

如新增只读审计脚本或 smoke 工具：

运行对应测试。

local commit：

```text
test: identify full-year YC WGEN generation path
```

只提交本任务相关文件。

未经用户明确批准：

```text
git push = NO
```

---

# 十四、最终终端摘要

必须输出：

```text
=== YC FULL-YEAR WGEN PATH AUDIT SUMMARY ===

weatherman_found:
weatherman_path:
weatherman_version:
weatherman_gui_only:
weatherman_batch_supported:
weatherman_seed_control:
weatherman_full_year_supported:
weatherman_export_supported:

standalone_official_wgen_utility_found:

dssat_csm_full_year_path_found:
crop_maturity_is_current_stop_reason:

selected_path:
selected_path_uses_official_wgen:
selected_path_requires_installation:
selected_path_requires_runtime_modification:
selected_path_batchable:
selected_path_seed_control:
selected_path_full_year_export:

single_full_year_smoke_run:
single_full_year_smoke_status:
single_full_year_rows:
single_full_year_start:
single_full_year_end:

current_runtime_modified: NO
CNYC_CLI_modified: NO
WGEN_parameters_refit: NO
PPO_run: NO
ppt_created: NO

next_step:
report_md:
results_directory:

tests_status:
git_commit:
git_push: NO
github_backup_status:
```

### 成功情况

如果找到可自动化路径并完成 smoke：

```text
single_full_year_smoke_status: PASS
next_step: 004_01_02_generate_and_validate_100_synthetic_years
```

### 仅定位路径但未 smoke

```text
single_full_year_smoke_status: NOT_RUN
next_step: 004_01_02_single_full_year_smoke
```

### 找不到路径

```text
selected_path: NONE_VERIFIED
next_step: one-time manual WeatherMan smoke or isolated official utility investigation
```
