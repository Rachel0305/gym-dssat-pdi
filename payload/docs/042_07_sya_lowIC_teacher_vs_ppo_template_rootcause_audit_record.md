# 042_07 SYA lowIC teacher-vs-PPO 模板化根因审计

## 结论

- 分支：`B_ppo_collapsed_diverse_teacher`
- 解释：teacher 跨年有差异，但 PPO 75K 压成模板。下一步应修改训练目标/BC 约束，使 PPO 保留或学习天气响应性。
- next_step_allowed：`true`

## 关键数字

- teacher 年份数：10
- teacher 非零动作签名唯一数：9
- teacher 总灌溉标准差：34.728
- teacher 总施氮标准差：26.533
- teacher 灌溉事件 DAP 平均标准差：19.215
- teacher 施肥事件 DAP 平均标准差：8.000
- PPO 75K 非零动作签名唯一数：1
- PPO 75K 总灌溉标准差：0.000
- PPO 75K 总施氮标准差：0.000
- PPO 75K 灌溉事件 DAP 平均标准差：0.000
- PPO 75K 施肥事件 DAP 平均标准差：0.000

## 解释边界

- 本任务只做离线审计，不训练模型，不调用 DSSAT。
- 本任务不能证明具体哪一个 loss 项导致模板化，只能排除“teacher 本身完全模板化”这个解释。
- 若后续进入训练修改，应作为新任务单独预注册，不应把本任务当作调参结果。

## 输出文件

- teacher_action_diversity_by_year: `benchmark_results\042_07_sya_lowIC_teacher_vs_ppo_template_rootcause_audit\tables\042_07_teacher_action_diversity_by_year.csv`
- teacher_event_position_variability: `benchmark_results\042_07_sya_lowIC_teacher_vs_ppo_template_rootcause_audit\tables\042_07_teacher_event_position_variability.csv`
- teacher_vs_ppo75k_template_metrics: `benchmark_results\042_07_sya_lowIC_teacher_vs_ppo_template_rootcause_audit\tables\042_07_teacher_vs_ppo75k_template_metrics.csv`
- result_json: `benchmark_results\042_07_sya_lowIC_teacher_vs_ppo_template_rootcause_audit\042_07_result.json`

## teacher 年度概览（前 10 行）

|   year | candidate_id                        |   teacher_total_irrigation |   teacher_total_nitrogen |   teacher_irrigation_events |   teacher_nitrogen_events | teacher_tier   |
|-------:|:------------------------------------|---------------------------:|-------------------------:|----------------------------:|--------------------------:|:---------------|
|   2014 | W240_mid_late__N240_three80         |                        240 |                      240 |                           6 |                         3 | strong_all3    |
|   2015 | W210_drop_dap8__N240_three80        |                        210 |                      240 |                           5 |                         3 | near_miss      |
|   2016 | W150_late_saving__N160_two80        |                        150 |                      160 |                           4 |                         2 | strong_all3    |
|   2017 | W240_mid_late__N240_three80         |                        240 |                      240 |                           6 |                         3 | near_miss      |
|   2018 | W240_late_balanced__N200_mid_late   |                        240 |                      200 |                           6 |                         2 | strong_all3    |
|   2019 | W225_ppo_like__N240_three80         |                        225 |                      240 |                           6 |                         3 | near_miss      |
|   2020 | W240_mid_late__N200_mid_late        |                        240 |                      200 |                           6 |                         2 | strong_all3    |
|   2021 | W150_late_saving__N240_three80      |                        150 |                      240 |                           4 |                         3 | strong_all3    |
|   2022 | W195_no_dap8_late_save__N240_two120 |                        195 |                      240 |                           5 |                         2 | near_miss      |
|   2023 | W240_ppo_plus_late__N240_three80    |                        240 |                      240 |                           6 |                         3 | near_miss      |

## teacher vs PPO 75K 对比

| source                    |   unique_nonzero_action_signatures |   sd_total_irrigation |   sd_total_nitrogen |   mean_irrigation_event_dap_sd |   mean_nitrogen_event_dap_sd |
|:--------------------------|-----------------------------------:|----------------------:|--------------------:|-------------------------------:|-----------------------------:|
| teacher_041_02            |                                  9 |               34.7275 |              26.533 |                        19.2148 |                            8 |
| ppo_042_02_checkpoint_75k |                                  1 |                0      |               0     |                         0      |                            0 |
