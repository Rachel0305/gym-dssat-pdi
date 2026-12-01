# 215HLA HL 逐年五情景日过程图记录

## 口径

- 四个非 PPO 情景沿用冻结的 054 lowIC 基线；PPO 使用 215HLA checkpoint 2000。
- PPO 在原始 2014--2023 HLA 天气上逐年回放；没有重新训练。
- 图的 4×2 面板、DAP 横轴、情景顺序和配色沿用 054_03 五情景日过程图。
- 最后一面板是 054_03 的统一累计得分，用于过程对照，不等同于 215HLA 训练时的简单奖励定义。
- 215HLA 仅完成 2K smoke，因此本图不是正式冻结结果，也不据此宣称 PPO 优于基线。

## 文件

- 图：`benchmark_results/215HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_five_scenario_figures_ckpt2000/figures`。
- 日过程源数据：`benchmark_results/215HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_five_scenario_figures_ckpt2000/tables/215HLA_five_scenario_daily.csv`。
- 管理动作源数据：`benchmark_results/215HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_five_scenario_figures_ckpt2000/tables/215HLA_five_scenario_management_events.csv`。
- 季节汇总：`benchmark_results/215HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_five_scenario_figures_ckpt2000/tables/215HLA_five_scenario_season_summary.csv`。
- 机器可读清单：`benchmark_results/215HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_five_scenario_figures_ckpt2000/215HLA_five_scenario_figure_manifest.json`。
