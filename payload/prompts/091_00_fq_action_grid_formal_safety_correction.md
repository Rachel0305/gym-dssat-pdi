# 091_00 FQ formal-safety action-grid correction

你是实验执行代理。请在 `nifty_taussig` 容器内使用 `/opt/gym_dssat_pdi/bin/python`，完成一次隔离、只读的 FQ 水氮动作格 DSSAT 反事实审计。

## 目的

090 初步审计沿用了通用 smoke 的 160 mm 季节灌溉上限，导致计划中的 I210/I240 被截成 I150，因此不能用于正式的水分比较。本任务是 090 的校正版：采用 FQ 正式 PPO（051/042_10）一致的 I240 分阶段灌溉上限与后期保留安全层，重新评估低氮策略信号。090 输出必须保留，不覆盖、不删除。

## 严格范围

- 站点 FQA/FQ，originIC；代表年份 2014、2016、2018、2020、2022。
- 2018 只能使用 088 隔离修正天气副本；其他年份使用原始 FQ 输入。
- 灌溉总量 150、210、240 mm；氮总量 80、120、160、240 kg/ha，共 60 个 DSSAT 前向情景。
- 使用正式 FQ PPO 的 I240 staged irrigation + late reserve safety；不得使用通用 160 mm 上限作为正式结论。
- 不训练 PPO，不加载或写入新 checkpoint，不运行 `dssat_auto_external_n`，不修改原始 WTH/MZX/SOL/CUL。

## 预注册低氮信号闸门

逐年寻找实际施氮不超过 160 kg/ha、产量至少达到同年 PPO 100K 的 98%，且 WP_ET 或 PFP_N 严格更高的候选；接口传输、动作格和 2018 天气来源必须全部通过。至少 2 个代表年份满足，才允许后续设计一个单因素 2K FQ PPO smoke；本任务不批准 25K/100K。

## 交付

- 隔离输出：`benchmark_results/091_00_fq_action_grid_formal_safety_correction/`；
- 60 行情景汇总、Pareto 候选、逐年判断、manifest/result JSON；
- `docs/091_00_fq_action_grid_formal_safety_correction_record.md`，明确指出 090 是灌溉上限不匹配的 preliminary，正式结论以 091 为准。

任一输入缺失、实际 I210/I240 仍被错误截断、接口或网格不通过、2018 未使用修正天气、容器资源异常时，立即停止并记录，不放宽容差。
