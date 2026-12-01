# 030 WGEN / WeatherMan 全年运行入口只读审计

## 结论

**项目内未找到已验证的 `CLI → WGEN/WeatherMan → 全年随机天气 → 新 WTH` 入口**，机器门禁 `full_year_wgen_entry_status=NOT_FOUND`。这里的“未找到”仅限本项目目录；项目外 DSSAT/WeatherMan 安装状态为**未知，未检查**。本轮没有调用 WGEN、DSSAT 或 PPO，没有生成天气，也没有改动天气、CLI、D222 或历史 WTH。结论见 [final_gate.json](../results/wgen_toolchain_audit_030/final_gate.json)。

## 检查边界、可执行程序与调用方式

审计了项目内 `scripts/`、`tools/`、`results/`、`docs/`，并补查实际保存 YC runner 的 `src/`、`references/`。任务列出的 `external/`、`dssat/`、`weather/` 在项目根目录不存在。另对项目目录做了包含隐藏及被忽略文件的名称检索：`*.exe`、`*.com`、`*.dll`、`*.so`、`WGEN.for` 以及 WeatherMan/WGEN 名称，未命中项目内官方独立可执行程序或 WeatherMan。项目外安装目录、系统 PATH、注册表、Docker 容器均未访问，不能由本轮证据推断“本机未安装”。

[executable_inventory.csv](../results/wgen_toolchain_audit_030/executable_inventory.csv)逐项记录找到的 Python 入口/源码快照、SHA-256、历史版本依据及调用角色。`scripts/build_dssat_cli.py` 可从拟合天气产生统计与 CLI；`scripts/run_yc_wgen_seed_pilot.py` 和 YC runner 通过 Gym-DSSAT/PDI 设置 `WTHER=W`、传入 `rseed1`，再启动 DSSAT 作物模拟。这些是**作物季运行入口**，不是独立全年天气生成器。项目历史记录引用 DSSAT 4.8.0.024、Gym-DSSAT 0.0.5 和外部 `/opt/dssat_pdi/run_dssat`；这些记录不构成本次对外部二进制版本、哈希或可用性的现场验证。可执行文件的路径、版本、哈希和独立调用方式因此均记为未取得。

## YC 实际使用的天气增强流程

YC 首先由 2004–2013 拟合天气计算月统计，形成冻结的 `CNYC.CLI`。实际生成发生在 DSSAT CSM 日循环：任务本地 FileX 设 `WTHER=W`，wrapper 经 PDI 将 `RSEED1` 传入运行时，`WEATHR` 调用内部 WGEN，每个模拟日产生 RAIN、SRAD、TMAX、TMIN。`004_03/004_05` 的天气种子同时带有作物年份上下文和缓存的同年运行进程；`004_17` 重放发现只给相同 seed、忽略此前的运行上下文，可能得到不同逐日序列。逐层输入、脚本和输出见 [yc_pipeline_trace.csv](../results/wgen_toolchain_audit_030/yc_pipeline_trace.csv)和已有的 [runtime_weather_generation_chain.md](../results/yc_random_weather_ppo/004_17_yc_runtime_weather_recovery/runtime_weather_generation_chain.md)。

正式 seed pilot 留有六次记录：101 两次、102–105 各一次；分别捕获 **116–120 天**、2008 年 6–9 月的作物季 PDI daily-state CSV。六次运行快照均无生成的 `.WTH`。`004_17` 的归档亦为作物季 daily-state CSV，并确认无新生成或变化的原始 WTH；历史 rendered-input WTH 是观测源文件副本，不能当成 WGEN 输出。`004_17` 的 100 个历史目标中 98 个逐日哈希精确匹配、2 个未匹配，故其历史天气恢复也只是部分核验。参见 [seed_105 的原始状态](../results/yc_wgen_cli_pilot/003_06_05_02/runtime/seed_105/wgen_status.json)、[004_17 判定](../results/yc_random_weather_ppo/004_17_yc_runtime_weather_recovery/decision.json)。

这说明 YC **确实在作物模拟中使用内部 WGEN**，并从运行状态捕获了随机日天气；证据不支持“YC 已有 `CLI → 独立 WGEN → 全年 WTH` 导出链”。CSM 的已审计日循环受季节结束 `YREND` 约束，现有记录没有验证不依赖作物季的 1 月 1 日至 12 月 31 日运行配置。此前 [全年路径审计](../results/yc_wgen_cli_pilot/004_01/full_year_path_audit/path_decision.json)同样给出 `NO_VERIFIED_AUTOMATED_FULL_YEAR_WGEN_PATH`。

## 历史记录交叉核对

以下时间是项目 Git 提交时间（Asia/Shanghai），用于定位历史决策；提交说明本身不替代运行证据。

| 提交 / 时间 | 相关文件与含义 |
| --- | --- |
| `cae83da`，2026-09-24 23:02 | `scripts/build_dssat_cli.py`：建立 YC 拟合与 CLI 生成代码。 |
| `5996642`，2026-09-25 00:28 | `scripts/run_yc_wgen_seed_pilot.py`：首次 YC seed pilot；首轮 CLI 解析失败记录被保留。 |
| `1e22525`，2026-09-25 10:35 | CLI 固定宽度解析修正；不能将首轮失败混为后续成功。 |
| `e721580`，2026-09-25 11:15 | `003_06_05_02/run_seed_pilot.py`：正式 CLI 和季节性多 seed pilot。 |
| `3a2c4ee`，2026-09-25 16:11 | `docs/yc_full_year_wgen_generation_path_audit.md`：全年独立入口未验证。 |
| `e3e285e`，2026-09-25 20:34 | `004_03/run_controlled_pilot.py`：作物季 WGEN 天气进入受控实验；初次 `WTHER=M` 无效尝试与修复分开保留。 |
| `7261654`，2026-09-27 12:29 | `src/run_004_17_yc_runtime_wgen_capture_and_weather_recovery.py`：归档实际运行天气及上下文重放证据。 |

项目 README/AGENTS 及已有实验报告没有提供一个经过验证的 WeatherMan 可执行文件、批处理命令或全年新 WTH 导出示例。旧版官方 WeatherMan 手册在既有 YC 审计中被列为“可手工生成全年”的概念证据；其当前版本、项目内可用性、`CNHL.CLI` 导入、seed 控制及导出格式均未验证。

## 对 HLA 的迁移判定与所需补充

029 的五份 `CNHL.CLI` 完成了静态拟合与格式核对，但 YC 的现有 wrapper 绑定 CNYC/YCA 作物运行、年份上下文和季节终点。直接照搬只能得到作物季运行状态，不能保证 HLA 全年候选或新 WTH；本轮也没有尝试迁移或修改任何输入。

若要恢复 029 的全年候选门禁，先需把可核实的**官方 WeatherMan 或 WGEN 全年工具**及其版本说明放入项目目录，并提供其输入契约（能否读取 `CNHL.CLI` 或所需参数格式）、显式种子/运行上下文、365/366 日输出与 WTH 导出方式。随后另立生成任务做单候选 smoke 和逐候选 QA，并继续保留 029 对 2013 年 111 天降水来源及全年量级的限制。本次 030 到工具链审计即停止。
