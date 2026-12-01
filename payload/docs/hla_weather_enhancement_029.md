# 029 海伦站天气增强恢复：五情景拟合完成，WGEN 候选未生成

## 结论与范围

本次仅处理 HLA，使用 2004-01-01 至 2013-12-31 的 3653 天拟合期。用户选择把 024 审计中的五种格点降水补缺方案作为**五条独立、限量的敏感性轨道**。已冻结来源，逐轨生成拟合天气、月统计及 `CNHL.CLI`，并完成拟合输入的静态质量检查。没有生成随机天气候选，没有运行 WGEN、DSSAT 或 PPO；候选质量门禁无法判定，**不允许进入 PPO**。

029 任务文本称已有“确认的 rainfall source selection”并可进入天气增强；核对 012、014、024 后，这只适用于有来源记录的 3542 天。剩余 111 天仍只有格点参考填补，024 没有选出正式单一来源。因此本次推进的是可追溯的拟合敏感性准备，不把这五条轨道称作正式 HLA 天气源或通过全部天气门禁。机器可读结论见 [final_gate.json](../results/hla_weather_enhancement_029/final_gate.json)。

## 1. HLA 天气来源与允许推进的边界

在 3653 天中，014 的逐日选源记录包括本地 D222 链 962 天、同站 NOAA GHCN-Daily 50756 共 2507 天、已审计的次级 GHCN 73 天，合计 3542 天。另有 111 天未获正式逐日降水源，均在 2013 年；本次分别沿用 024 的 `GPCC_RAW`、`CPC_RAW`、`GPCC_BIASCORR`、`CPC_BIASCORR`、`ENSEMBLE_BIASCORR` 五份完整参考情景。非降水变量沿用 024 冻结的 HLA SRAD/TMAX/TMIN 路径，包含此前 008 审计的 92 个缺测或无效值处理日。没有把 D222 空白一概当成零；D222 导出日期锚点和空白编码仍有文档限制。

五情景覆盖 111 天，因此可以分别做**拟合与 CLI 静态审计**。但 014、024 对 2013 年降水量级仍标为可疑：五种填补后全年降水约 1152.6–1152.9 mm，111 天格点填补仅增加约 2.84–3.10 mm，不能解释既有量级异常。这一风险阻止“正式源已通过”或“训练天气已可用”的结论。原始文件、024 情景和 YC 拟合程序的 SHA-256、日期范围及处理说明在 [source_provenance.json](../results/hla_weather_enhancement_029/source_freeze/source_provenance.json)。

## 2. 拟合天气与 WGEN 配置

五份 `fitting_weather.csv` 是 024 对应情景的逐字节复制；各 3653 天、日期连续，限于 2004–2013，没有引入 2014–2023 的观测天气。每条轨道单独统计 12 个月，沿用 YC 的 `scripts/build_dssat_cli.py` 拟合和 CLI 排版函数，不调整其统计方法。雨日规则为 `RAIN > 0`，每月 CLI WGEN 段有 14 个统计字段；站点采用 HLA 的 `CNHL`、北纬 47.450°、东经 126.900°、海拔 234 m。五份 CLI 的月段、字段宽度与参数独立复核均通过；验证的是**静态格式与数值一致性**，不是 WeatherMan/WGEN 运行兼容性。五轨道的文件名、哈希和概要指标见 [scenario_fitting_inventory.csv](../results/hla_weather_enhancement_029/weather_fitting/scenario_fitting_inventory.csv)，各目录另存月统计、月天气摘要与静态验证 JSON。

拟合输入质量检查：五轨道均有唯一且连续的 3653 个日期，变量有限值、非负降水与辐射、`TMAX >= TMIN`，各自通过输入门禁。2013 年最大单日降水 178.2 mm、全年降水约 1152.6–1152.9 mm，作为异常风险保留，不能因基本物理检查通过而消除。逐年雨量、雨日及最长连续干旱见 [fitting_weather_qc.json](../results/hla_weather_enhancement_029/weather_fitting/fitting_weather_qc.json)。

## 3. WGEN 候选和逐候选 QA

按照用户的选择，已为五轨道各登记一个初始候选编号 `candidate_001`；这只是限量运行计划，不是生成结果。由于项目内没有可核实的官方**全年** WGEN/WeatherMan 运行入口及其版本、种子和运行上下文，未分配随机种子，也未生成任何 `.WTH` 候选。项目内 YC 已知的 DSSAT 运行期 WGEN 路径只留有作物季片段；此前全年路径审计没有验证可导出全年天气。YC 的外部移动块自助采样是另一种方法，不能替代本任务要求的 WGEN。具体阻断记录见 [candidate_plan_and_blocker.json](../results/hla_weather_enhancement_029/wgen_candidates/candidate_plan_and_blocker.json)。

生成候选数为 **0**。因而逐候选日期连续、缺失、文件格式、降水/SRAD/温度分布及极端降雨、干旱、常数天气检查均为 **未运行**。上述拟合输入 QA 不代表候选 QA，通过静态 CLI 检查也不代表能生成或接受候选。没有挑选种子或剔除失败候选。

## 4. 门禁与后续所需条件

| 门禁 | 状态 |
| --- | --- |
| 五情景来源冻结 | 完成；正式单一降水源未通过 |
| 五情景拟合、月参数和 CLI 静态检查 | 通过 |
| 官方全年 WGEN 候选生成 | 阻断；0 个候选 |
| 逐候选天气 QA | 未运行 |
| DSSAT / PPO | 均未运行；PPO 不允许进入 |

恢复候选生成需要将**可验证的官方全年 WGEN/WeatherMan 程序、版本说明及种子/运行上下文**置于本项目内，符合项目 `AGENTS.md` 的只访问项目目录边界。先对五轨道各生成一个预先登记的候选并保存种子、运行日志与完整输出，再逐候选执行本任务规定的完整性、气候统计和极端事件 QA；任何失败都保留原始证据。2013 年降水量级及 111 天正式来源问题还需独立处理。只有来源与候选门禁均通过、且另有明确授权时，才可考虑 PPO。

本次所有新文件仅写入 `results/hla_weather_enhancement_029/` 与本报告，未覆盖原始 D222、历史 WTH、既有实验结果或 YC 方法。
