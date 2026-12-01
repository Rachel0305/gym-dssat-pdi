# 045_02 SYA lowIC 042_15 汇报补图记录

## 结论先说

- 本任务只补图，不训练模型、不改 reward、不改 DSSAT 输入、不重跑 DSSAT。
- 使用冻结候选：042_15 / 042_11 binary-timing MaskablePPO 25K checkpoint。
- 已输出两张汇报图：逐年产量与水肥投入五情景柱状图、站点五情景产量/WP_ET/PFP_N 均值±标准差图。

## 042_15 指标胜出计数

- 验证年份：10 年，2014–2023。
- 至少一项指标超过四基线最高值：10 / 10。
- 产量超过四基线最高值：7 / 10。
- WP_ET 超过四基线最高值：9 / 10。
- PFP_N 超过四基线最高值：10 / 10。

## 逐年产量和水肥投入差值表

| year | metric | unit | ppo_value | four_baseline_max | four_baseline_max_scenario | ppo_minus_four_baseline_max |
| --- | --- | --- | --- | --- | --- | --- |
| 2014 | yield | kg/ha | 10322.1619 | 10840.3467 | official_extension_expert | -518.1848 |
| 2014 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2014 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2015 | yield | kg/ha | 10932.5916 | 10857.8674 | official_extension_expert | 74.7241 |
| 2015 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2015 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2016 | yield | kg/ha | 7873.6041 | 7871.7786 | official_extension_expert | 1.8256 |
| 2016 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2016 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2017 | yield | kg/ha | 8916.944 | 10896.0376 | official_extension_expert | -1979.0936 |
| 2017 | irrigation | mm | 225.0 | 273.0 | dssat_auto | -48.0 |
| 2017 | nitrogen | kg/ha | 240.0 | 297.0 | official_extension_expert | -57.0 |
| 2018 | yield | kg/ha | 8246.4575 | 8094.176 | official_extension_expert | 152.2815 |
| 2018 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2018 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2019 | yield | kg/ha | 10417.5671 | 10364.5337 | official_extension_expert | 53.0334 |
| 2019 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2019 | nitrogen | kg/ha | 240.0 | 297.0 | official_extension_expert | -57.0 |
| 2020 | yield | kg/ha | 9997.1112 | 9870.6927 | official_extension_expert | 126.4185 |
| 2020 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2020 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2021 | yield | kg/ha | 10055.9906 | 10079.975 | official_extension_expert | -23.9844 |
| 2021 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2021 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2022 | yield | kg/ha | 11194.1504 | 10922.4487 | official_extension_expert | 271.7017 |
| 2022 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2022 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |
| 2023 | yield | kg/ha | 11141.8567 | 10936.7651 | official_extension_expert | 205.0916 |
| 2023 | irrigation | mm | 225.0 | 266.0 | official_extension_expert | -41.0 |
| 2023 | nitrogen | kg/ha | 240.0 | 586.0 | recorded_farmer_template | -346.0 |

## 五情景均值 ± 标准差表

| scenario | scenario_label | metric | unit | n_valid_years | mean | std |
| --- | --- | --- | --- | --- | --- | --- |
| null | Null | yield | kg/ha | 10 | 1515.1004 | 1079.3238 |
| null | Null | WP_ET | kg/m3 | 10 | 0.477 | 0.3108 |
| null | Null | PFP_N | kg/kg | 0 |  |  |
| recorded_farmer_template | Recorded farmer | yield | kg/ha | 10 | 4131.7446 | 3037.8259 |
| recorded_farmer_template | Recorded farmer | WP_ET | kg/m3 | 10 | 1.163 | 0.7522 |
| recorded_farmer_template | Recorded farmer | PFP_N | kg/kg | 8 | 8.825 | 4.099 |
| dssat_auto | DSSAT auto | yield | kg/ha | 10 | 2911.7962 | 554.3125 |
| dssat_auto | DSSAT auto | WP_ET | kg/m3 | 10 | 0.68 | 0.1314 |
| dssat_auto | DSSAT auto | PFP_N | kg/kg | 0 |  |  |
| official_extension_expert | Official expert | yield | kg/ha | 10 | 10073.4622 | 1166.046 |
| official_extension_expert | Official expert | WP_ET | kg/m3 | 10 | 2.129 | 0.2483 |
| official_extension_expert | Official expert | PFP_N | kg/kg | 10 | 33.92 | 3.9231 |
| rl_candidate | PPO 042_15 | yield | kg/ha | 10 | 9909.8435 | 1181.762 |
| rl_candidate | PPO 042_15 | WP_ET | kg/m3 | 10 | 2.203 | 0.2638 |
| rl_candidate | PPO 042_15 | PFP_N | kg/kg | 10 | 41.3 | 4.9112 |

## 输出图

- `benchmark_results/045_02_sya_lowIC_04215_reporting_bars/figures/045_02_sya_lowIC_04215_validation_five_scenario_yield_management_inputs.png`
- `benchmark_results/045_02_sya_lowIC_04215_reporting_bars/figures/045_02_sya_lowIC_04215_validation_five_scenario_yield_management_inputs.svg`
- `benchmark_results/045_02_sya_lowIC_04215_reporting_bars/figures/045_02_sya_lowIC_04215_site_mean_sd_yield_wp_pfp.png`
- `benchmark_results/045_02_sya_lowIC_04215_reporting_bars/figures/045_02_sya_lowIC_04215_site_mean_sd_yield_wp_pfp.svg`

## 数据来源

- `benchmark_results/042_12_sya_lowIC_binary_timing_25k_candidate_audit/tables/042_12_sya_lowIC_binary_timing_ckpt25k_five_scenario_metric_summary.csv`
- `benchmark_results/042_12_sya_lowIC_binary_timing_25k_candidate_audit/tables/042_12_sya_lowIC_binary_timing_ckpt25k_metric_gaps_vs_four_max.csv`
