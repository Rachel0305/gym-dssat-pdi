# 034 Native DSSAT `IPFLD` 坐标修复隔离验证门禁

## 结论

**停在构建前置门禁，`build_status=BLOCKED_BY_BUILD_CONTRACT`。** 项目内有上游 `v4.8.0.24` 的选定源码文件、候选补丁和历史运行二进制 SHA-256，但没有足以把该上游文件与已安装的 **PDI-enabled** `dscsm048` 确认对应的源码/构建记录，也没有完整的 PDI 构建链。因此 034 未应用补丁、未编译、未执行新 A/B、未更换 runtime 或运行 PPO。机器结果见 [`final_gate.json`](../results/native_coordinate_fix_034/final_gate.json)。

## 运行时、源码和构建核查

项目内的[历史运行清单](../results/yc_wgen_cli_pilot/003_06_07_01/runtime_source_inventory.json)记载 `/opt/dssat_pdi/dscsm048` 为 10,630,088 字节，SHA-256 为 `a0714e0fe7cdc6dc62114647142d202286ed37fa2e4dfcded6e0a8b1c08637d5`；保存的 29 字节 `run_dssat` 启动脚本指向这个可执行文件。032 的 HLA `INFO.OUT` 显示 `4.8.0.024`，历史 HLA PDI 天气捕获完成 135 天。这些是**项目内历史记录**，本轮按照项目 `AGENTS.md` 的目录边界，没有访问项目外安装文件，也无法证明现在安装的二进制与历史哈希相同。[运行时清单](../results/native_coordinate_fix_034/runtime_binary_inventory.csv)将此标为 `PARTIAL_UNRESOLVED`。

项目内保存的上游 `v4.8.0.24` `CMakeLists.txt` 声明相同版本及 `dscsm048` 目标名，[候选源码清单](../results/native_coordinate_fix_034/source_inventory.csv)记录了哈希；但这只建立版本与文件名的一致性。项目内没有已安装二进制的源树提交、编译器/flags、依赖库与 PDI 原生 hooks 的构建记录。保存的上游 `CMakeLists.txt` 和 `CSM.for` 没有 PDI/ZMQ 集成标记；不能据此断言整个上游仓库完全没有 PDI 代码，只能说明这些现有片段不足以重建 Gym-PDI runtime。`runtime_source_match_status=UNRESOLVED`，详情见 [`runtime_source_match.json`](../results/native_coordinate_fix_034/runtime_source_match.json)。

[既有构建记录](../results/yc_wgen_cli_pilot/003_06_07_02/build/build_metadata.json)显示先前只保存了选定源码文件，没有完整 checkout，隔离构建没有启动；当时主机和容器缺 Fortran/CMake 等工具。这是历史工具链状态，本轮没有重新探测。当前阻断的核心是 PDI 源码及可复跑构建合同缺失；即使另有标准上游 CMake 命令，也不能保证候选二进制能保持 PDI 协议。[构建合同](../results/native_coordinate_fix_034/build_contract.json)冻结源码、补丁哈希及缺失项，且没有编造编译器版本、依赖版本或构建命令。按 prompt 034 的门禁，未创建候选二进制，所以没有 `candidate_binary_metadata.json`。

## 源码 bug 与补丁状态

保存的上游 `IPFLD` 源码在三次 `READ(...,IOSTAT=ERRNUM)` 后用 `.EQ. 0` 将成功解析的经度、纬度、海拔覆写成缺失值；坐标传递条件又要求最近一次海拔读取的 `ERRNUM .NE. 0`。既有补丁把三个错误分支改为 `.NE. 0`，并删除传递门禁上的错误状态要求。逻辑差异与适用边界见 [`ipfld_bug_analysis_034.md`](ipfld_bug_analysis_034.md)。历史静态记录证明补丁能应用到选定上游文件的隔离副本；**本轮没有应用或编译，更没有验证当前 PDI runtime 的实际 bug 因果**。候选状态为 `BLOCKED`。

## A/B 坐标与兼容性

| 站点 | A：已保存的旧 runtime 证据 | B：修复候选 |
| --- | --- | --- |
| HLA 2007、处理 1、`GPCC_RAW`、seed 101 | 033 的有效渲染 FileX 为 `126.9 / 47.45 / 234`；INP 与 INH 仍是 `-999 / -99 / -99`，坐标读取和 FIELD 传递警告仍在。PDI 作物季运行、135 日 `RAIN/SRAD/TMAX/TMIN` 捕获完成，记录峰值 RSS 约 126.7 MB。 | 未构建，未运行；修复后的 INP/INH、warning、天气及内存均未知。 |
| YC 历史坐标副本 | 有效渲染 FileX 为 `116.57 / 36.83 / 22`；已保存的 INP 仍是 `-999 / -99 / -99`，有同类坐标警告。现有对照未提供可独立核对的 YC INH 数值。 | 未构建，未运行；修复后的 INP/INH 和 PDI 状态均未知。 |

明细分别见 [`hla_ab_coordinate_gate.csv`](../results/native_coordinate_fix_034/hla_ab_coordinate_gate.csv)、[`yc_ab_coordinate_gate.csv`](../results/native_coordinate_fix_034/yc_ab_coordinate_gate.csv)、[`warning_comparison.csv`](../results/native_coordinate_fix_034/warning_comparison.csv)与[`runtime_compatibility.json`](../results/native_coordinate_fix_034/runtime_compatibility.json)。A 是历史记录引用，**不是 034 新运行**。目前不能回答“修复后”坐标是否保留、警告是否消失，或候选 PDI 握手和运行天气是否正常；这些门禁均未测试。

## 后续实验边界

目前**没有证据放行新的修复版 runtime 实验分支**。需要先把与历史二进制哈希相对应的 PDI-enabled 原生源树、PDI 协议 hooks/依赖、明确构建命令和可隔离的 Fortran 工具链放到项目允许的范围，再重新做源码对应核查。随后才可在项目目录隔离应用补丁和构建，用 HLA、YC 固定输入分别检查 `有效 FileX → native INP/INH`、坐标警告及 PDI 天气捕获；天气序列变化本身不作为失败条件。历史 YC 结果应保留，暂不宣布失效或自动重跑；若未来修复门禁通过，先评估坐标对天气和作物结果的敏感性，再决定是否以新版本重跑可比对照。029 的 HLA 2013 降水缺口仍是独立的天气增强限制。
