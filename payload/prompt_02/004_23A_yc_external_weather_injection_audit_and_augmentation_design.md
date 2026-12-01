# 004_23A — YC 外部天气接入路径审计与增强设计

## 任务目标

在不重新配置或修改 DSSAT/WGEN runtime 的前提下，审计现有 YC/Gym-DSSAT 是否有静态可追踪的外部 `.WTH` 输入路径，并为后续 weather-only augmentation pilot 设计一个受控方案。当前任务只审计代码、已归档材料和输入 provenance；不实际制作候选天气，也不启动模拟。

## 背景

- 004_19/004_20 将当前 WGEN 天气覆盖判断收敛为有条件的 coverage gap，SRAD 低尾尤其值得处理；不能据此直接推断“再增加同分布 WGEN seed 就会解决”。
- 004_21 的 runtime 机制结论为部分核实；004_22 因精确匹配安装 binary 的源码/build provenance 不足而在 source gate 停止。此限制仅阻止修改 DSSAT 内部 WGEN，不意味着必须重新配置环境，也不等于外部天气文件输入路径已验证。
- 004_17 保存了 runtime-state canonical daily series；历史 runtime 没有输出可作为权威原始文件的 `.WTH`，不得把恢复出的 canonical CSV 冒称为旧 raw WTH。
- YC 当前阶段性策略/incumbent 与 weather pool 是不同对象。本任务不得改变或重评 PPO 策略。

## 严格边界

1. 不运行 WGEN、DSSAT、Gym-DSSAT、PPO，也不加载 checkpoint。
2. 不生成、变换、重命名或复制任何天气文件；不运行 crop/weather simulation。
3. 不修改 CLI、FileX 模板、wrapper、runtime、reward、mask、observation、PPO 配置或历史实验结果。
4. 不用 2014–2023 Observed 拟合、选择或调节候选生成参数。只可引用已有诊断作为未来独立 QA 背景，并注明这些年份已有 exposure。
5. 不 commit、不 push。
6. 新文件仅写到本任务的 prompt、runner、results、report 路径；如果目标文件已存在且不是本次文件，不覆盖。

## 阶段 A：静态接入路径审计

追踪以下代码链并给出文件、函数、行号、SHA256 与 VERIFIED/INFERRED/UNKNOWN：

`004_03 runner / YC renderer`
`→ FileX WTHER 与 WSTA`
`→ auxiliary_file_paths 中的 WTH`
`→ Gym-DSSAT 临时目录复制`
`→ DSSAT runtime 工作目录`

至少检查：

- 004_03 如何选择 `random_weather`、将 WGEN FileX 设置为 `W`、传递 `RSEED1` 与 frozen CLI。
- `src/ppo_safe_rendering.py` 如何按站点/年份命名 WTH、渲染 WSTA、复制天气文件、把 weather path 放入 auxiliary inputs。
- 项目保存的 Gym-DSSAT source snapshot 如何将 `random_weather=False` 映射到 measured-weather FileX mode，以及如何将 auxiliary files 复制到 runtime 临时工作目录。
- 004_03 的 WTHER=M 无效 WGEN 首轮与修正后 WTHER=W 证据能证明什么、不能证明什么。
- 004_17 对 runtime WTH 是否实际生成/输出的记载；不得混淆 static input WTH、runtime-generated WTH 和 state-derived canonical weather。
- 最终判断外部 WTH 路径为：`STATICALLY_SUPPORTED_UNSMOKED`、`PARTIALLY_SUPPORTED`、`NOT_SUPPORTED` 或 `INSUFFICIENT_EVIDENCE`。

不调用 runtime 来“确认”。如果源 snapshot 与安装 runtime 的完全一致性未验证，应明确列为后续 smoke 的风险。

## 阶段 B：候选天气增强设计

仅以 2004–2013 frozen fitting weather 为参数/供体来源；2014–2023 不参与拟合或选择。比较至少：

1. 完整 season/year donor resampling。
2. 对齐 season/date context 的 multivariate moving-block bootstrap，整块搬运 `RAIN/SRAD/TMAX/TMIN` 日向量；只有 fitting 年的播种/季节起点可核验时才映射 DAP，否则按月份匹配，不得臆造 DAP。
3. 由 fitting-only 数据估计的条件多变量 residual synthesis，作为较复杂备选，不默认采用。

评价每种方法：保留的变量/结构、可新增的天气支持、时间连续性、block seam 风险、跨变量关系、物理约束、参数量、复现性、验证方案与 leakage 风险。

优先级：先核验 fitting 日期与 YC planting/season context 的映射；映射不能证明时按固定月份匹配，不得臆造 DAP。随后评估整块多变量重采样；禁止独立逐变量随机扰动。若重采样不能达到目标覆盖，再依据 fitting-only evidence 考虑最小条件多变量方案。任何参数化方法都必须在方法冻结后，才用已暴露的 Observed 年份作描述性外部 QA，不得据此反复调参。

天气-only 后续阶段应先完成：

- 一个既有 YC WTH 的接入回环 smoke：被消费的逐日 `DATE/SRAD/TMAX/TMIN/RAIN` 与输入文件逐日核对；
- 再制作小批候选（提议 20–40 套，不是本任务生成）；
- 所有 candidate 从生成第一刻起保存 raw WTH、canonical daily CSV、seed/source block map、hash、FileX WSTA、CLI/config/runtime provenance；
- 对年份内日期完整性、单位、缺测、`RAIN>=0`、`SRAD>=0`、`TMAX>=TMIN`、solar plausibility、持续事件、变量依赖、时间自相关、重复率及 DSSAT 文件解析做 weather-only QA；
- fitting-only leave-one-year-out 检查作为内部稳健性诊断；不把 10 年样本夸大成独立气候验证。

## 输出

- `prompt_02/004_23A_yc_external_weather_injection_audit_and_augmentation_design.md`
- `src/run_004_23A_yc_external_weather_injection_audit_and_augmentation_design.py`
- `results/yc_random_weather_ppo/004_23A_yc_external_weather_injection_audit_and_augmentation_design/`
- `docs/yc_random_weather_004_23A_external_weather_injection_audit_and_augmentation_design.md`

结果目录至少包括：

- `source_hashes.csv`
- `external_weather_injection_evidence.csv`
- `augmentation_candidate_design.csv`
- `injection_path_audit.json`
- `decision.json`
- `execution_record.json`

## 结论字段

必须输出：

```text
external_weather_injection_status = STATICALLY_SUPPORTED_UNSMOKED / PARTIALLY_SUPPORTED / NOT_SUPPORTED / INSUFFICIENT_EVIDENCE
augmentation_design_status = DESIGN_ONLY / INSUFFICIENT
weather_generation_started = false
dssat_started = false
ppo_started = false
next_step = WEATHER_ONLY_INJECTION_SMOKE / CLOSE_EXTERNAL_WEATHER_ROUTE / INSUFFICIENT
```

最终报告区分静态源码事实、项目历史运行证据、尚未验证的 runtime 行为和设计建议。完成后停止，不自动进入 smoke 或天气生成。
