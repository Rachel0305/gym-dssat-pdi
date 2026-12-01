# 033 HLA FIELD 坐标传递审计与修复方案

## 结论

**HLA 的坐标问题有两层：正式 FileX 的 FIELD 行原本就是 `-99`；把正确坐标只写入隔离副本后，Gym-DSSAT 渲染文件保留了正确数值，但原生 DSSAT 的 `DSSAT48.INP/INH` 仍变成 `-999/-99/-99`。**本次已把可观测失效边界定位在渲染后 FileX 到原生 `IPFLD`/FIELD 传递或 INP 生成之间，未定位到已安装二进制的具体语句。原始 HLA 文件、历史 YC 实验及 wrapper 均未修改。见 [坐标追踪表](../results/hla_coordinate_audit_033/coordinate_trace.csv)与[最终门禁](../results/hla_coordinate_audit_033/final_gate.json)。

## 输入链与隔离验证

HLA 正式源 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0701_corrected_IC123.MZX` 的处理 1 使用 `WSTA=CNHL0701`，FIELD 第二行的 `XCRD/YCRD/ELEV` 均为 `-99`。032 仅把测试副本 `WTHER` 改为 `W`，两次 native `DSSAT48.INP` 均显示经度 `-999`、纬度 `-99`、海拔 `-99`，并有 `IPFLD` 坐标读取和 FIELD 变量传递警告。CLI 和观测 WTH 头部有 `126.9°E / 47.45°N / 234 m`，但这些头部数值并不自动写入 FileX 的 FIELD 行。

为区分“源文件缺值”和“运行时传递失败”，本轮从 032 已隔离的 `WTHER=W` 文件建立 033 新副本，只把处理 1 的 FIELD 坐标固定列改为 `XCRD=126.90000`、`YCRD=47.45000`、`ELEV=234.0`；其他行未变，列宽与 YC 既有有效坐标行一致。前后文本、哈希见 [输入冻结](../results/hla_coordinate_audit_033/input_provenance.json)。只运行一次 HLA 2007/处理 1/`GPCC_RAW`/seed 101 的小规模隔离验证；天气探针沿用 032 的运行方法，峰值进程树 RSS 约 126.7 MB，未运行 PPO 或天气增强训练。

033 的[实际渲染 FileX](../results/hla_coordinate_audit_033/runtime/attempt_01/runtime_snapshot/fileX.MZX)仍有 `126.90000 / 47.45000 / 234.0`，说明 Python 模板读取、Jinja 渲染与写入临时 FileX 没丢值；但[原生 INP](../results/hla_coordinate_audit_033/runtime/attempt_01/runtime_snapshot/DSSAT48.INP)和 INH 均仍为 `-999/-99/-99`，其[WARNING.OUT](../results/hla_coordinate_audit_033/runtime/attempt_01/runtime_snapshot/WARNING.OUT)继续记录纬度、经度、海拔读取错误及 FIELD 传递错误。天气捕获完成 135 日，天气哈希与 032 同 seed 运行相同；这不代表坐标修复成功，也不构成坐标对生成天气没有影响的通用结论。原件 FileX 和 CLI 哈希在运行后仍与冻结值一致。

## YC 对照及代码边界

YC **并未证明坐标成功传递**。YC 原始 `CNYC0801.MZX` 的 FIELD 行同样是 `-99`；历史任务副本曾有 `116.57000 / 36.83000 / 22.0`，但对应 native INP 仍是 `-999/-99/-99` 并伴随同类警告。逐站对照见 [yc_hla_coordinate_compare.csv](../results/hla_coordinate_audit_033/yc_hla_coordinate_compare.csv)。YC 的 WGEN 天气可运行与其 FIELD 坐标门禁通过是两回事。

项目内保存的 Gym-DSSAT/PDI Python 源码快照显示 `_make_fileX_template` 的 Jinja 上下文只有 `wther/ferti/irrig/plant`，没有坐标注入；`_write_fileX_template` 保存渲染文本，随后 `_launch_client` 启动原生进程。HLA 033 的实际渲染 FileX 已含正确坐标，因此现有证据**不支持修改 Python wrapper 来补坐标**。原生内存字段不可从当前 Python 接口读取，结论只能到“渲染后、原生 INP 前”的失效边界。

已有 YC 审计在项目内保存了 DSSAT 上游 v4.8.0.24 `InputModule/ipexp.for` 的 `IPFLD` 段与[隔离补丁提案](../results/yc_wgen_cli_pilot/003_06_07_02/patch/ipfld_coordinate_fix.patch)。该上游文本中，`READ(...,IOSTAT=ERRNUM)` 后的 `IF(ERRNUM .EQ. 0) THEN` 分支会把成功解析值改成缺失值，后续有效坐标条件又要求 `ERRNUM .NE. 0`；这与本轮现象一致，是**具体可审查的候选原因**。但既有[构建记录](../results/yc_wgen_cli_pilot/003_06_07_02/build/build_metadata.json)表明补丁没有编译，且上游标准 CSM 源码与当前 Gym-PDI 二进制的源码对应、协议兼容尚未证实。不能把候选补丁说成已修复已安装 runtime，也不应修改安装的二进制或事后改写 INP。

## 对五个问题的回答与最小方案

1. **HLA 坐标在哪里丢失？** 源 FileX 本来是 `-99`；在 033 有效坐标副本中，数值保留到实际渲染 `fileX.MZX`，随后原生 `IPFLD`/FIELD 传递或 INP 生成阶段失效。具体二进制内部语句未核定。
2. **YC 为什么可以传递？** 现有证据显示 YC 也**没有**通过 native 坐标门禁；只是作物季 WGEN 仍可运行。不能用 YC 运行成功推断坐标正确。
3. **需要修改 FileX 模板吗？** 真正使用 HLA 坐标时需要在将来获准的隔离/正式模板中提供 `XCRD=126.9`、`YCRD=47.45`、`ELEV=234`，因为正式源是 `-99`；本轮证明单改模板**不足以**修复原生传递。正式源本次保持不变。
4. **需要修改 wrapper 吗？** 当前无此证据。wrapper 已把正确数值原样渲染到临时 FileX；优先核对匹配的 PDI-enabled 原生源码与 `IPFLD` 解析逻辑。
5. **会影响已有实验吗？** 本次仅新增 033 目录和本报告，未改任何历史输入/结果。未来若修复坐标，可能改变原生运行条件，必须以新实验版本对照，不得覆盖或直接混比旧结果。

最小修复路线：先取得与已安装 `dscsm048` 对应且具 PDI 协议的源码/构建合同，核对上述 `IPFLD` 条件；在项目内隔离构建，不修改现有二进制。用同样固定列格式的 YC 与 HLA FileX 副本分别跑坐标门禁，要求 `DSSAT48.INP/INH` 数值与输入一致、坐标读/传警告消失，再考虑正式 HLA 模板及天气门禁。未解决的 029 降水来源仍独立阻止天气增强训练。033 到此停止。
