# 040_29 SYA lowIC PPO SWFAC guardrail checkpoint 审计

本任务不训练，只复用 040_27 的产量底线规则，审计 040_28 的四个 checkpoint。

规则：

- 平均产量 ≥ official expert 平均产量的 95%；
- 至少 8/10 个验证年份中，PPO 产量 ≥ 同年 official expert 产量的 90%；
- PFP_N 不作为通过底线，避免低施氮低产导致的虚高 PFP_N。

数据：

- PPO：`benchmark_results/040_28_sya_lowIC_ppo_i240_swfac_guardrail_reward/evaluation/040_28_checkpoint_validation_summary.csv`
- expert：`benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_baseline_summary.csv`

