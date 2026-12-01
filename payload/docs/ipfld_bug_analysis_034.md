# 034 `IPFLD` 候选坐标错误复核

## 源码范围

复核对象是项目内保存的上游 DSSAT-CSM `v4.8.0.24` 单个 [`ipexp.for`](../results/yc_wgen_cli_pilot/003_06_07_02/upstream_source/v4.8.0.24/InputModule/ipexp.for) 文件（SHA-256 `ff2258ae95fa12765178a3f3b359d563b45ae22865506d16b288fb9117d9f4d4`），以及既有 [`ipfld_coordinate_fix.patch`](../results/yc_wgen_cli_pilot/003_06_07_02/patch/ipfld_coordinate_fix.patch)（SHA-256 `134d07023b0f48cbad55ec80ab4526e15a2a9e82cb1a6d815bb75756deb8fd63`）。上游版本/提交记录见 `003_06_07_02/validation/source_diff_audit.json`。这些文件尚未被证明与已安装 PDI 原生二进制源码完全对应。

## 静态逻辑

| 位置 | 原始上游逻辑 | 补丁逻辑 | 含义 |
| --- | --- | --- | --- |
| 1181–1184 经度 | `READ(CXCRD,...,IOSTAT=ERRNUM)` 后 `IF(ERRNUM .EQ. 0) THEN XCRD=-999.0` | `.NE. 0` | 原代码在读取成功（`IOSTAT=0`）时覆盖解析值；补丁只在读取失败时给缺失值。 |
| 1188–1191 纬度 | `IF(ERRNUM .EQ. 0) THEN YCRD=-99.0` | `.NE. 0` | 同上。 |
| 1195–1198 海拔 | `IF(ERRNUM .EQ. 0) THEN ELEV=-99.0` | `.NE. 0` | 同上。 |
| 1203–1208 坐标传递门禁 | 合法范围、非空、非全零之后还要求 `ERRNUM .NE. 0` | 删除末尾 `ERRNUM` 条件 | `ERRNUM` 此时是最近一次海拔读取的状态；成功读取为 0，却会被原门禁挡住。 |

这四处在保存的源码中确实可疑，而且与 HLA/YC “有效渲染 FileX、原生 INP 变为占位值”的现象方向一致。`003_06_07_02/validation/source_diff_audit.json` 记录此前在**隔离源码副本**上 `git apply --check` 和应用补丁均为 PASS；034 没有再次应用补丁或编译。此前的静态应用结果不能证明 PDI 构建可用，也不能证明已安装二进制恰好含这些语句。

## 限制与下一步

既有 033 验证只能把 HLA 失效定位到“有效渲染 FileX 后、原生 INP/INH 前”；不能从没有源码映射的已安装二进制反推出具体分支。标准上游 `CMakeLists.txt` 和 `CSM.for` 的保存副本没有 PDI/ZMQ 集成证据；完整 PDI 源码、编译器配置和依赖也不在项目内。只有先建立与 PDI 二进制对应的构建合同，才能在隔离副本上应用补丁、构建并做 HLA/YC A/B。不能把此静态分析称为运行时修复验证。
