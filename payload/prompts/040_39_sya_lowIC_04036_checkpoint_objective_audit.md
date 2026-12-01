# 040_39 SYA lowIC PPO checkpoint 指标目标复查

## 背景

040_36 在 corrected lowIC 输入、DSSAT 管理链路修正、自由时序 MaskablePPO、粗动作档位和晚期灌溉保留约束下，得到了一套措施上相对可接受的 PPO 策略。040_37 已抽样绘制五情景日尺度过程图，040_38 已对 100K checkpoint 绘制 2014–2023 验证年份五情景指标柱状图。

当前观察是：040_36 的 100K checkpoint 在措施合理性上明显改善，PFP_N 表现较好，但产量和 WP_ET 相对四情景最高值仍不够稳定，尤其 2017 年产量缺口较大。

## 本任务目的

本任务不训练新模型、不修改奖励函数、不重跑 DSSAT。仅复查 040_36 已有 checkpoint，回答：

1. 25K/50K/75K/100K 之间是否已经存在比 100K 更适合作为“保产 + 节水氮”的候选 checkpoint？
2. 040_36 的问题主要是 checkpoint 选择问题，还是需要进入新的 PPO reward v3 训练？
3. 若需要 reward v3，问题应定位为“保产优先不足”还是“水分胁迫/资源分配不足”？

## 输入

- PPO checkpoint 验证摘要：
  - `benchmark_results/040_36_sya_lowIC_ppo_late_irrigation_reserve_mask/evaluation/040_36_checkpoint_validation_summary.csv`
- 四情景基线：
  - `benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_baseline_summary.csv`
- 100K checkpoint 已补 ETCP/WP_ET 的五情景表：
  - `benchmark_results/040_38_sya_lowIC_04036_ckpt100k_validation_five_scenario_metric_bars/tables/040_38_sya_lowIC_04036_ckpt100k_metric_gaps_vs_four_max.csv`

## 审计指标

对每个 checkpoint 汇总 2014–2023 验证年份：

- 平均产量；
- 相对四情景最高产量的缺口；
- 产量超过四情景最高值的年份数；
- PFP_N 超过四情景最高值的年份数；
- 总灌溉量均值；
- 总施氮量均值；
- 最大水分胁迫均值；
- 水分胁迫天数均值；
- 是否违反晚期灌溉保留约束；
- DAP91+ 灌溉使用情况；
- 是否仍有 15mm 小灌或 40kg 小肥。

WP_ET 只有 040_38 已 replay 的 100K checkpoint 有精确值。本任务不得为其他 checkpoint 现场重跑 DSSAT 补 WP_ET；如果其他 checkpoint 仅凭已有指标显示很有潜力，应另开任务补 replay。

## 预注册判定

### A 分支：已有 checkpoint 足够

若存在某个 checkpoint 同时满足：

- 措施合理性未退化：无 late reserve violation，无 15mm 小灌/40kg 小肥；
- 平均产量不低于 100K checkpoint；
- 平均施氮不高于 100K checkpoint；
- 平均灌溉不高于 100K checkpoint 或产量提升足以解释水量增加；
- 2017 年产量缺口明显小于 100K；

则不新增 reward v3，优先补该 checkpoint 的 WP_ET replay 和五情景图。

### B 分支：需要 reward v3

若没有已有 checkpoint 同时改善产量和资源效率，且高产 checkpoint 主要靠更高水氮投入，或节约 checkpoint 牺牲明显产量，则进入 PPO reward v3 设计。v3 的方向应是：

> 保产优先：产量接近/超过 expert 或四情景高值后，再奖励节水节氮；避免单纯追求 PFP_N 导致减产。

### C 分支：当前 040_36 仍可作为阶段性资源效率候选

若 100K checkpoint 仍是措施合理性和资源效率之间的最佳折中，但产量优势不足，则记录其为“节氮/资源效率型候选”，不得包装成“全面高产最优策略”。

## 输出

- `docs/040_39_sya_lowIC_04036_checkpoint_objective_audit_record.md`
- `benchmark_results/040_39_sya_lowIC_04036_checkpoint_objective_audit/tables/040_39_checkpoint_year_metric_gaps.csv`
- `benchmark_results/040_39_sya_lowIC_04036_checkpoint_objective_audit/tables/040_39_checkpoint_summary.csv`
- `benchmark_results/040_39_sya_lowIC_04036_checkpoint_objective_audit/figures/040_39_checkpoint_tradeoff_summary.png`
- `benchmark_results/040_39_sya_lowIC_04036_checkpoint_objective_audit/figures/040_39_yearly_yield_gap_by_checkpoint.png`

