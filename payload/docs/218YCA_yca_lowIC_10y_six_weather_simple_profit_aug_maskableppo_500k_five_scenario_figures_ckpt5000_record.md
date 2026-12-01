# 218YCA YC 逐年五情景日过程图记录

## 口径

- 五情景：四个已冻结的 YC 非 PPO 基线 + 218YCA checkpoint 5,000 PPO。
- PPO 使用天气增强训练线的保存模型，在原始 2014--2023 YC 天气上逐年确定性回放；没有重新训练。
- 图的 4×2 面板、DAP 横轴、情景顺序和配色沿用 HL/054_03 五情景日过程图。
- PPO 重新回放并保存 DSSAT snapshot，因此五条线使用相同的 Weather/PlantGro/SoilWat 字段和 WP_ET 计算口径。
- 218YCA formal 500K 训练在约 223,776 步处因内存保护提前停止；本包选用目前保存 checkpoint 中验证期平均 simple profit 最好的 5K。
- 旧冻结 PPO（055 checkpoint 100K）不放入五情景图，以保持“五情景”结构；其逐年对照单独写入比较表。
- 新旧 PPO 的训练奖励定义不同，因此新旧差值是描述性比较，不是纯粹的天气增强因果效应。

## 文件

- 逐年图和汇总图：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/figures`。
- 日过程源数据：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/tables/218YCA_five_scenario_daily.csv`。
- 管理动作源数据：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/tables/218YCA_five_scenario_management_events.csv`。
- 五情景季节汇总：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/tables/218YCA_five_scenario_season_summary.csv`。
- 与旧冻结 PPO 的逐年比较：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/tables/218YCA_ppo5k_vs_frozen055_ppo100k_by_year.csv`。
- 与四个基线最大值的差值：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/tables/218YCA_metric_gaps_vs_four_baseline_max.csv`。
- 机器可读清单：`benchmark_results/218YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k_five_scenario_figures_ckpt5000_attempt2/218YCA_five_scenario_figure_manifest.json`。
