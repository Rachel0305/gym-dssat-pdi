# 040_12 SYA lowIC PPO reward variant mechanism audit

## 目的

040_10 和 040_11 已经完成训练，但结果不是明显胜利：新奖励项降低了早期灌溉倾向的一部分，却没有稳定超过 040_00 主线。因此本任务不再修改奖励、不训练、不调用 DSSAT，只读取已有评估 CSV，对 040_00 与 040_11 的候选 checkpoint 做逐年机制对比。

## 对比对象

- baseline：040_00，checkpoint 75000。原因：040_09 审计确认这是 040_00 中综合表现最好的 checkpoint。
- candidate A：040_11，checkpoint 25000。原因：040_11 中均值产量接近 040_00，最小产量和最大水分胁迫天数略有改善。
- candidate B：040_11，checkpoint 50000。原因：040_11 中平均灌溉量更低，平均水分胁迫天数接近 040_00，但产量下降，需要逐年确认代价。

## 输入文件

- `benchmark_results/040_00_sya_lowIC_free_timing_maskableppo/evaluation/040_00_checkpoint_validation_summary.csv`
- `benchmark_results/040_11_sya_lowIC_ppo_early_reserve_plus_water_stress_response_reward/evaluation/040_11_checkpoint_validation_summary.csv`

## 输出

- 逐年对比表：产量、灌溉量、施氮量、水分胁迫天数、氮胁迫天数、早期灌溉、事件数、动作序列、相对 040_00 的差值。
- checkpoint 汇总表：均值产量、最低产量、均值灌溉、均值施氮、均值/最大水分胁迫、改善/恶化年份数。
- 自动生成中文实验记录。

## 预注册判定

- 若 040_11 某候选在均值产量、最低产量、水分胁迫、资源用量上同时优于或接近 040_00，则可考虑作为下一轮训练配置候选。
- 若 040_11 只改善个别年份而显著损害其他年份，则不替换 040_00，不继续在该奖励项上调系数。
- 本任务只用于解释 040_11，不产生新的训练结论。

