# 090_00 FQ 代表年份水氮动作格反事实审计

## 目标

在不训练 PPO、不改变原始天气/MZX/SOL/CUL、不运行 `dssat_auto_external_n` 的前提下，判断 FQ 是否存在“降低施氮而基本保持产量、同时改善 WP_ET/PFP_N”的可行水氮策略。

## 设计

- 站点：FQA/FQ，originIC。
- 代表年份：2014、2016、2018、2020、2022。
- 2018 使用 088 隔离修正后的 `CNFQ1801.WTH`；其他年份使用原始输入。
- 灌溉总量候选：150、210、240 mm；施氮总量候选：80、120、160、240 kg/ha。
- 每个总量由固定、可复现的 DAP 计划拆分到 15/40/80 kg/ha 动作档位，保持最小间隔和安全传输链路。
- 共 5 年 × 3 个灌溉档位 × 4 个氮档位 = 60 个 DSSAT 前向情景。
- 只使用 native DSSAT 管理和动作安全；没有外部自动施氮。

## 预注册判断

对每个年份，寻找 `N<=160` 的候选：

1. 产量不低于同年 PPO 100K 的 98%；
2. WP_ET 或 PFP_N 至少一项严格高于同年 PPO 100K；
3. DSSAT 管理事件、动作网格和摘要传输全部通过。

若至少 2 个代表年份满足，则认为存在继续做一次 FQ 专用 PPO 变体的实证信号；若没有，则不再扩大调参范围，保留 FQ 的负筛选结论。该审计本身不批准任何 25K/100K 训练。

## 输出

隔离输出根：`benchmark_results/090_00_fq_action_grid_counterfactual_audit/`。

- `tables/090_00_fq_action_grid_summary.csv`：60 个情景的 DSSAT 指标；
- `tables/090_00_fq_action_grid_pareto_candidates.csv`：逐年 Pareto 候选；
- `tables/090_00_fq_action_grid_year_decision.csv`：逐年是否出现低氮可行候选；
- `090_00_result.json`、`090_00_manifest.json`：输入来源、哈希、闸门和运行状态；
- `docs/090_00_fq_action_grid_counterfactual_audit_record.md`：解释边界和下一步建议。

如输入缺失、出现 external-N、2018 未使用修正副本、接口传输不一致或输出根已存在，应停止，不放宽条件。

