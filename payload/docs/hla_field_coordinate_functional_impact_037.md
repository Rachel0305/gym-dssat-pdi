# 037 HLA FIELD 坐标缺失的功能影响审计

## 结论

**不能把坐标警告归类为 `WARNING_ONLY`，也不能证明它已经改变 HLA 天气或作物数值。** 本轮状态为 `PARTIAL`、`warning_severity=UNRESOLVED`、`formal_training_blocked_by_coordinate_issue=unresolved`。032/033 证明当前旧 runtime 在 FIELD 坐标缺失时仍能完成 **HLA 2007、GPCC_RAW、seed 101** 的 135 日运行及四变量天气捕获；它不证明完整天气分布、作物/水氮结果或修复坐标后的反事实不受影响。见[最终门禁](../results/hla_coordinate_impact_037/final_gate.json)。

本任务只读已有项目文件，**没有新 DSSAT smoke**。032/033 已提供与 037 允许的单次运行确认相同的成功、warning 和天气记录；重复同配置运行不能生成“原生 FIELD 坐标正确”的对照，因而不能解决核心因果问题。未改 runtime、正式 FileX、CLI/WTH，未编译、打补丁、跑 PPO 或扩 seed。

## A. FIELD 坐标与 WGEN

033 的隔离 FileX 在渲染后含 `XCRD=126.9`、`YCRD=47.45`、`ELEV=234`，但其 native `DSSAT48.INP/INH` FIELD 坐标仍是 `-999/-99/-99`。项目内保存的上游 `v4.8.0.24` `ipexp.for` 在 `IPFLD` 中确有成功 `READ(...,IOSTAT=0)` 后把三个数值覆写成缺失值、并使坐标传递受阻的可疑条件；当前 PDI 二进制的同一源码尚未找到，不能把上游语句当成已核实的安装版实现。

HLA `CNHL.CLI` 头部独立含 `LAT=47.450`、`LONG=126.900`、`ELEV=234`；033 的 INP 指向 `WEATHERC=CNHL.CLI`，032 的 CLI 读取门禁通过。项目现存的 004_21 上游 WGEN 静态审计记录 `WGENGN` 用 `RADA(DOY,XLAT)` 限定生成 `SRAD`：**纬度在上游 WGEN 机制中具有功能作用**。但项目内没有该 PDI 安装版的 `WEATHR/WGEN/WGENIN` 源码及 `XLAT` 初始化链，不能证明 `XLAT` 是来自 FIELD、CLI 还是别的天气站信息；CLI 有有效 LAT/ELEV 不等于证明二者已进入实际生成公式。也没有足够源码证明 ELEV 在生成中被使用或忽略。[WGEN 依赖表](../results/hla_coordinate_impact_037/wgen_coordinate_dependency.csv)逐项给出来源和置信边界。

032 与 033 固定相同 CLI、WGEN seed 和作物季，只修改 033 FileX FIELD 文本。两次原生 INP 和 INH 分别**逐字节相同**，四变量日天气 CSV 的 SHA-256 也同为 `E8B3D1BDA90E7B514D85DA720A977F2853271BF4DC9DE786440B50E4858A8990`。这证明**只改渲染 FileX 而 native FIELD 仍缺失时**，该 seed 的天气没有改变；两组都没有正确传递 FIELD 坐标，因此不能用它们判定有效 native FIELD 坐标是否会改变 WGEN 的 RAIN/SRAD/TMAX/TMIN。

## B. 作物、水氮计算与其他地理信息

033 的 `INFO.OUT` 在 2007 DOY 255 报告 `Normal end of run`，PDI 结果记录 `episode_done=true`、135 步。这排除了本次测试配置的 fatal 中止，但不是作物结果相同或水氮计算不受影响的证据。项目内保存的上游源文件只有 `ipexp.for`、`CSM.for` 等选定片段，没有可追踪 FIELD 坐标在日长/光周期、太阳几何、温度、蒸散、作物发育、水分平衡和氮循环中下游消费者的完整源码。INP 的 SOIL 段还列有 Hailun 的 `47.450 / 126.930`，但它们是否被作物计算用作替代也未知。[作物依赖表](../results/hla_coordinate_impact_037/crop_coordinate_dependency.csv)将这些风险记为 `UNRESOLVED_FROM_AVAILABLE_SOURCE`。

## C. warning 的实际后果

033 `WARNING.OUT` 除三条 `IPFLD` 坐标读取警告，还反复报告 `PUT_Integer` 的 FIELD 变量未保存；季末 `GET_INTEGER` 对 `CYCRD/CXCRD/CELEV` 报告“Value set to zero”。因此这不只是屏幕上一个无后果的提示：**FIELD 传递确实失败**。原生 INP/INH 的占位值和季末 GET 警告支持这一点。但无法从现有材料判断下游模块是否采用零、缺失哨兵、CLI/WTH/土壤坐标或其它 fallback，也无法断言有没有跳过某项计算或改变分支。[warning 后果表](../results/hla_coordinate_impact_037/warning_consequence.csv)把已观察与未解决的环节分开。

## 主线决策

**037 不放行 `HLA_MULTI_SEED_WGEN_PILOT_AND_WEATHER_QA` 作为通过坐标门禁的正式路线，也不放行天气增强 PPO。** 现有运行可用于继续审阅 seed 101 已捕获天气、规划有限的探索性天气 QA；若开展新的多 seed 工作，必须明确记录 native FIELD 缺失与未验证的 `XLAT` 来源，不能把结果当作正确地理输入的正式天气池。029 尚未解决的 HLA 2013 年 111 天降水来源，也是独立的正式训练阻断项。

不建议继续泛化地寻找旧包来源。与本问题直接相关的**最小剩余证据**是安装版 WGEN/WEATHR 的 `XLAT` 初始化及 FIELD 坐标下游引用；若旧源码不可获得，需要可隔离且实际让 native FIELD 正确传递的反事实运行，才可能判断量化影响。此前 034–036 未建立这样的构建合同。旧 YC 结果不因本审计自动失效，也不在 037 范围内重跑。
