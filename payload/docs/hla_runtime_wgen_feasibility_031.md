# 031 HLA 复用 DSSAT runtime WGEN 的静态可行性评估

## 判定

**HLA 作物季 runtime WGEN 在机制上有条件可行，但当前没有 HLA 运行验证；不能直接复用 YC 脚本，也不能据此进入天气增强训练或 PPO。**030 未找到项目内独立全年 WGEN/WeatherMan → 新 WTH 入口，故本评估仅讨论 DSSAT 作物模拟日循环中的天气生成。031 文件仅给出“评估可否复用”及“不修改数据、不运行正式 PPO”两个约束；本次按静态只读审计执行，未运行 WGEN/DSSAT/PPO，未生成天气。机器结论见 [final_gate.json](../results/hla_runtime_wgen_feasibility_031/final_gate.json)。

## YC 哪部分可以借鉴

已留档的 YC 流程先从 2004–2013 天气拟合 `CNYC.CLI`，然后在任务本地 FileX 中设置 `WTHER=W`，把 CLI 作为辅助输入复制到运行目录，经 Gym-DSSAT/PDI 将显式 `RSEED1` 送入 CSM。内部 `WEATHR → WGEN` 在**作物季**逐日产生 RAIN、SRAD、TMAX、TMIN；runner 从 PDI daily state 捕获并哈希化天气。seed pilot 的六条记录各为 116–120 天，均未导出新的 WTH；004_17 的上下文重放进一步表明同一 seed 还依赖作物年份和此前同进程运行顺序。证据见 [YC 流程追踪](../results/wgen_toolchain_audit_030/yc_pipeline_trace.csv)、[004_17 链路](../results/yc_random_weather_ppo/004_17_yc_runtime_weather_recovery/runtime_weather_generation_chain.md)。

这个 WGEN 调用机制没有文档证据表明只服务 YC；HLA 也有 `CNHL` 气候参数和既有 DSSAT 站点输入。因此**可以设计隔离的 HLA 作物季天气 smoke**来检验机制。这个推论不是 HLA 已成功运行的证据，更不表示可产出全年 WTH。

## HLA 静态输入核对

029 冻结了 `GPCC_RAW`、`CPC_RAW`、`GPCC_BIASCORR`、`CPC_BIASCORR`、`ENSEMBLE_BIASCORR` 五条独立敏感性轨道。每条有 2004–2013 共 3653 天拟合天气与 `CNHL.CLI`，12 个月、14 个 WGEN 参数的固定宽度格式静态检查均通过；未有任何 HLA runtime 的 `WGENIN` 读取结果。清单及 SHA-256 见 [029 拟合清单](../results/hla_weather_enhancement_029/weather_fitting/scenario_fitting_inventory.csv)。

HLA 现有低 IC FileX 位于 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0701_corrected_IC123.MZX`，SHA-256 为 `384937C36487217BCA7A33BF5E64D1DE3D9E8A841408F638E77CAD71B06C0A04`。其处理 1 的 `WSTA=CNHL0701`，`METHODS/WTHER=M`，田间坐标及海拔字段为 `-99` 占位。029 CLI 气候行是 `CNHL`、47.450°N、126.900°E、234 m；**CLI 站点坐标不能证明 FileX 的原生坐标传递正确**。YC 历史坐标审计曾在运行输出中看到占位值，故 HLA 首次运行必须独立检查实际解析坐标，不能只看模板文本。相关已有 [YC 坐标门禁](../results/yc_wgen_cli_pilot/003_06_07_01/dssat48_coordinate_gate.json)。

029 的来源门禁仍为 `source_audit_pass=false`：2013 年有 111 天降水只有五种格点参考填补，没有正式单一来源；2013 年降水量级仍可疑。即使 HLA runtime 能读取 CLI 并产出作物季天气，也不会自动解决拟合源可信度或逐候选气候 QA。见 [029 门禁](../results/hla_weather_enhancement_029/final_gate.json)。

## 不能直接照搬 YC runner 的原因

`scripts/run_yc_wgen_seed_pilot.py` 使用 `CNYC.CLI`、`CNYC0801.MZX` 及 YC 固定输出路径。`004_03/run_controlled_pilot.py` 还写死 YCA 站点、YCA 年份查找、CNYC CLI、YC 训练配置及 PPO 调度。直接执行会运行 YC，或把 HLA CLI 与错误的 FileX/站点上下文混用。应在独立任务目录建立专用 HLA **天气探针**，只借鉴如下机制，不覆盖现有脚本和输入：

1. 对预先指定的一条 029 情景和一个 HLA 作物年份制作隔离运行副本；在副本中设置 `WTHER=W`，保持原始 MZX、WTH 和 CLI 不变。
2. 在运行前验证 `WSTA=CNHL…` 与 `CNHL.CLI` 的 basename/查找路径、输入 CLI 哈希、显式 `RSEED1`、FileX/站点/土壤/年份绑定及坐标预期值。
3. 若以后单独启动极小天气 smoke，只读取运行时实际 FileX、CLI、PDI seed、坐标与逐日天气状态；记录成功和失败及资源峰值。将作物季 daily-state CSV 与新生成的 WTH 明确区分。
4. 五种来源情景分别留档，不能合并选 seed 或据单次物理值检查宣布天气候选池合格。必须完成来源审计与各情景候选 QA 后，另行判断是否有训练价值。

本次没有执行第 3 步。**当前决策：作物季可做隔离探索性 smoke 的静态设计，HLA runtime 可用性未验证，全年 WTH 仍无入口，正式 PPO 不放行。**
