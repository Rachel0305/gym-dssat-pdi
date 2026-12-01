# 040_37 SYA lowIC 040_36 checkpoint100k 五情景日过程图

## 任务说明

- 本任务不训练模型，只绘制 040_36 的 checkpoint100000 代表年份日过程图。
- 代表年份：2014、2017、2022。
- 四基线沿用 039_02 lowIC 快照；recorded farmer 沿用现有模板复用路径。
- PPO 候选来自 040_36 validation daily CSV。

## 输出图

- `benchmark_results/040_37_sya_lowIC_04036_ckpt100k_sample_five_scenario_daily_plots/figures/040_37_lowIC_04036_ckpt100k_sy2014_five_scenario_daily.png`
- `benchmark_results/040_37_sya_lowIC_04036_ckpt100k_sample_five_scenario_daily_plots/figures/040_37_lowIC_04036_ckpt100k_sy2017_five_scenario_daily.png`
- `benchmark_results/040_37_sya_lowIC_04036_ckpt100k_sample_five_scenario_daily_plots/figures/040_37_lowIC_04036_ckpt100k_sy2022_five_scenario_daily.png`

## 输出表

- 日值表：`benchmark_results/040_37_sya_lowIC_04036_ckpt100k_sample_five_scenario_daily_plots/tables/040_37_sya_2014_2017_2022_lowIC_04036_ckpt100k_five_scenario_daily.csv`
- 终值表：`benchmark_results/040_37_sya_lowIC_04036_ckpt100k_sample_five_scenario_daily_plots/tables/040_37_sya_2014_2017_2022_lowIC_04036_ckpt100k_five_scenario_summary.csv`
- PPO 管理事件表：`benchmark_results/040_37_sya_lowIC_04036_ckpt100k_sample_five_scenario_daily_plots/tables/040_37_sya_2014_2017_2022_lowIC_04036_ckpt100k_ppo_management_events.csv`

## 解释边界

- 本图用于人工检查 040_36 的灌溉/施氮措施是否比 040_33 更合理。
- 不能根据本图现场更换 checkpoint 或新增约束；如需继续改，应另立任务。
