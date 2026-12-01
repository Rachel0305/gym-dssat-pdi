# 004_10：YC 固定 PPO action-mask 规则归因审计

## 目标

沿用 004_09 已闭合的 2014–2023 年、seed 3/4/5 的逐步 trace，找出每个被 mask 屏蔽的 unmasked actor argmax 的具体禁用条件、动作类型、DAP、seed 和 year，并判断有效 mask 的实现与约束是否一致、规则是否有充分的 YC 适用证据。

## 边界

- 只读 004_09 正式修订版 `decision_trace_seed345.csv`、manifest、004_05 冻结配置与项目中的真实 mask 实现。不得使用 `superseded_v*` 作为正式数据。
- 不训练、不做 evaluation replay、不改 PPO、reward、mask、约束、DSSAT、输入或冻结结果。
- CPU 单进程做 CSV 后处理。完整保留研究数据；新建专属输出目录，失败时记录原因，不覆盖既有结果。
- 先确认 004_09 的 formal/revision manifest 通过、30 个 seed-year 和 3048 个 step 完整、逐步 action 与正式 trace 一致。

## 规则追踪

1. 从有效调用链确认 `LateIrrigationReserveMaskWrapper -> I240SwfacGuardrailWrapper -> I240StagedIrrigationReserveMaskWrapper -> StressAwareDiscreteWrapper`，并读取 004_05 冻结的 16 个 I/N 组合及 `action_safety`。早/中期灌溉上限来自 040_26 源码常量；晚期预留来自 040_36 与冻结配置。
2. 按每个 episode 的 timestep 重建决策前累计 I、累计 N、上次灌溉 DAP、上次施氮 DAP。使用源码 `_dap()` 的口径处理 observation DAP 0；用记录的实际施用量更新状态。
3. 对每一步全部 16 个动作按源码顺序复算 mask，要求 3048×16 个 boolean 全部与 004_09 实录一致。若不闭合，停止规则合理性判断，输出差异和原因。
4. 对被屏蔽的 raw argmax 逐条报告：seed/year/timestep、原始及有效 DAP、动作索引、I/N 剂量及动作类型、实际选择、合法动作数、决策前水氮状态、首个禁用规则与同时满足的其他禁用条件。区分源码短路后的首个规则与离线独立测试得到的并发条件；后者不表示运行时逐条执行过。
5. 统计全步与“仍有其他合法动作”的两个分母；逐 seed/year、DAP、规则、动作类型和关键施用事件汇总。单合法动作的 step 不能混进“有替代选择时”的百分比。

## 判断口径

- 机械一致性：全量 mask、实际动作合法性、预算与间隔状态重建是否闭合；是否有未知禁用原因或意外单合法动作。
- 配置透明度：冻结 `action_safety` 是否显式列出所有真正生效的阈值；指出继承但未明列的规则。
- DAP 语义：源码把非正 DAP 映射为 1，说明 DAP 0 当日动作与配置中 `allowed_dap_range=[1,...]` 的关系。
- 农艺合理性：只能基于约束目的、被挡动作结构和现有验证结果作有限判断。复算一致不能证明这些阈值对 YC 的产量/水氮权衡最合适；不能假称放宽规则后会增产。

## 输出

- 脚本：`src/run_004_10_yc_action_mask_rule_audit.py`
- 结果目录：`results/yc_random_weather_ppo/004_10_action_mask_rule_audit/`
- 中文报告：`docs/yc_random_weather_004_10_action_mask_rule_audit.md`
- 至少保存 `decision_mask_reconciliation.csv`、`blocked_raw_argmax_decisions.csv`、`blocked_rule_hits.csv`、`seed_year_rule_summary.csv`、`dap_rule_summary.csv`、`action_type_summary.csv`、`analysis_summary.json`、`provenance.json`、manifest 与 PNG 图。

绘图继承 004_09 和 YC 055_03 正式图的白底、紧凑轴、浅网格及 seed 颜色。报告明确给出：

```text
mask_reconstruction = EXACT / MISMATCH / INSUFFICIENT
blocked_raw_argmax_attribution = COMPLETE / PARTIAL / INSUFFICIENT
mask_rule_reasonableness = REASONABLE / CONDITIONAL / QUESTIONABLE / INSUFFICIENT
next_step = ...
```

记录 Git 状态；不 commit、不 push。
