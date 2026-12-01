# 040_27 SYA lowIC PPO checkpoint 产量底线筛选

## 目的

040_26 训练显示：把灌溉上限从 160 mm 放宽到 240 mm 后，PPO 并没有主动使用更多水，反而在后期 checkpoint 转向低投入、低产策略。

本任务不重训、不改 reward，只对 040_26 已有 checkpoint 做一个严格的 checkpoint guardrail 审计，回答：

> 040_26 训练过程中是否曾经路过一个“产量不明显牺牲”的 checkpoint？

如果没有，则说明单靠 checkpoint 选择救不了 040_26，下一步才考虑把产量/水分胁迫底线接入 reward 或训练过程。

## 数据来源

- PPO 候选：`benchmark_results/040_26_sya_lowIC_ppo_i240_staged_reserve/evaluation/040_26_checkpoint_validation_summary.csv`
- official expert 基线：`benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_baseline_summary.csv`

## Guardrail 规则

以 official expert 为产量参照：

1. 平均产量必须 ≥ official expert 平均产量的 95%；
2. 至少 8/10 个验证年份中，PPO 产量必须 ≥ 同年 official expert 产量的 90%；
3. 不把 PFP_N 虚高作为通过依据，因为低施氮低产可能导致 PFP_N 数字好看但农学上不可接受。

## 判定

- A：存在至少一个 checkpoint 通过 guardrail，则按平均产量、WP_ET、PFP_N 和资源投入排序，选出候选 checkpoint。
- B：没有 checkpoint 通过 guardrail，则冻结结论：040_26 的失败不是“没挑对 checkpoint”，而是训练目标本身需要更强产量/胁迫约束。

