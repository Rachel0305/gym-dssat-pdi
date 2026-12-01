# 032 HLA runtime WGEN 隔离 smoke 记录

## 结论

本轮状态为 **PARTIAL**。HLA 的 2007 年单季、处理 1、`GPCC_RAW` CLI、`weather_seed/RSEED1=101` 在隔离副本中运行完成：DSSAT 实际输入指定 `WTHER=W`、`WEATHERC=CNHL.CLI`，运行目录 CLI 的 SHA-256 与 029 冻结候选一致；两次独立运行各捕获 135 日 RAIN、SRAD、TMAX、TMIN，逐日 CSV 字节及 SHA-256 完全相同。**但原生 FIELD 坐标没有通过门禁**：运行生成的 `DSSAT48.INP` 两次均为经度 `-999`、纬度 `-99`、海拔 `-99`，且 `WARNING.OUT` 报三个坐标的读取和传递错误。故不能把天气捕获成功解释为 HLA 空间输入有效，更不能进入正式天气增强或 PPO。机器结论见 [final_gate.json](../results/hla_runtime_wgen_smoke_032/final_gate.json)。

## 隔离输入与运行范围

原始 FileX 为 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0701_corrected_IC123.MZX`。测试目录保存了[原件副本](../results/hla_runtime_wgen_smoke_032/inputs/fileX_before.MZX)和[运行模板](../results/hla_runtime_wgen_smoke_032/inputs/fileX_after_W.jinja2)；逐行比较仅第 97 行处理 1 的 `WTHER` 从 `M` 改成 `W`，其余行未改。处理 1 为 `Sim2007`，`WSTA=CNHL0701`，土壤 `HL99001200`，品种 `HY0006`。辅助输入为同包的 `SOIL.SOL`、`MZCER048.CUL`，以及 029 `GPCC_RAW/CNHL.CLI`。选用 024/029 清单中的首条情景作为预设轨道，没有比较或挑选其他情景、年份或 seed。原件、副本、土壤、品种和 CLI 哈希见 [input_provenance.json](../results/hla_runtime_wgen_smoke_032/input_provenance.json)。原始 MZX 与 CLI 运行后哈希未变；原始 WTH、D222 和 029 情景均未修改。

使用既有容器 `nifty_taussig` 与 `/opt/gym_dssat_pdi/bin/python`，由独立[天气探针](../results/hla_runtime_wgen_smoke_032/run_probe.py)建立 Gym-DSSAT/PDI 环境，显式注入 `RSEED1=101`，所有可控动作固定为 0，不加载 PPO。最多 240 日步、120 秒、进程树 RSS 768 MB；两次有效运行各 135 日步、约 3.2/3.6 秒，峰值约 126.6/126.1 MB。DSSAT 日志标识为 v4.8.0.024；版本仅指本次 `INFO.OUT` 的运行标识。没有扩展 seed 实验。

第一条容器调用在**运行前**因 Windows 路径分隔符导致输入哈希路径无法解析；没有启动 DSSAT。错误与修复单独保存在 [preflight_failure_01.json](../results/hla_runtime_wgen_smoke_032/preflight_failure_01.json)，随后探针在读取冻结路径时规范化分隔符，再执行第一次有效 smoke。

## 运行证据与天气捕获

| 检查 | 第一次有效运行 | 同 seed 重复运行 |
| --- | --- | --- |
| 年份 / 处理 / 站号 | 2007 / 1 / `CNHL0701` | 相同 |
| 实际 FileX `WTHER` | `W` | `W` |
| 运行目录 `CNHL.CLI` | 存在；SHA-256 `AF957CD7C28D427E6B1319CF95D37B1EA8963770795C70B826F71FF2CB08F29F` | 相同 |
| PDI `RSEED1` | 101 | 101 |
| 日步 / 四变量完整行 | 135 / 135 | 135 / 135 |
| 逐日 CSV SHA-256 | `E8B3D1BDA90E7B514D85DA720A977F2853271BF4DC9DE786440B50E4858A8990` | 相同 |
| 原生 FIELD 坐标 | 经度 `-999`、纬度 `-99`、海拔 `-99` | 相同 |

两次运行的原始状态摘要、文件快照与逐日天气分别保存在 [`attempt_01`](../results/hla_runtime_wgen_smoke_032/runtime/attempt_01/result.json)和[`attempt_02_same_seed`](../results/hla_runtime_wgen_smoke_032/runtime/attempt_02_same_seed/result.json)。探针以模拟起日 2007-05-01 作为日期解析的回退基准，输出窗口至 2007-09-12；变量数值来自 PDI 状态。单季总雨量约 635.44 mm、雨日 62、最大单日雨量约 50.94 mm；这些只是本次生成序列的描述，基础物理筛查通过，**没有做气候分布或候选池 QA**。运行快照没有新 WTH；逐日 CSV 是 PDI 状态序列，不是全年 WTH。

`WTHER=W`、运行目录的 `CNHL.CLI`、`DSSAT48.INP` 中的 `WEATHERC=CNHL.CLI` 和随机日天气构成内部 WGEN 路径的运行证据；本次日志没有单独输出 WGEN 子程序调用轨迹，故不把它写成独立 WeatherMan/全年 WGEN 工具已验证。两次哈希相同只证明**这一年、同一 CLI、同一 seed 和新进程启动上下文**可复现；没有验证不同 seed 的多样性或缓存上下文下的逐次复现。[seed_reproducibility.json](../results/hla_runtime_wgen_smoke_032/seed_reproducibility.json)保存机器判定。

## 坐标门禁与后续判断

CLI 和原始观测 WTH 头部均标记 47.450°N、126.900°E、海拔 234 m，但原始 FileX 的 FIELD 坐标行是 `-99`。DSSAT 实际解析后的 `DSSAT48.INP` 保留经度 `-999`、纬度 `-99`、海拔 `-99`，两个 `WARNING.OUT` 都有读取及传递错误。因此[坐标门禁](../results/hla_runtime_wgen_smoke_032/coordinate_audit.json)失败；不能用 CLI 头部坐标代替实际 FIELD 坐标，也不能凭一次作物季运行成功来放行天气训练。

本轮按 032 停止条件结束，不修改历史实验。下一步若另行开展，应先在独立副本中查明和修复 FIELD 坐标传递，并继续处理 029 未解决的 2013 年 111 天降水正式来源及量级问题；完成坐标门禁、来源门禁和逐候选天气 QA 后，才可讨论训练。PPO 未运行。
