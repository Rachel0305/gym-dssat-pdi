# Task 186：SYA 平衡六情景训练与 PPO 决策过程诊断记录

## 1. 本次实验要回答的问题

Task 177 的 2K 训练中六个天气情景随机采样不均衡。本轮只把采样改为固定循环，检查在六情景都实际进入训练后，后期固定 `I45/N0` 是否仍然出现，以及 actor/value 日志如何变化。

## 2. 实际使用的代码、配置与运行命令

- prompt：`prompts/2026-08-20_sya_balanced_scenario_diagnostic_smoke2k.md`
- config：`configs/186_sya_balanced_scenario_diagnostic_smoke2k.json`
- 主脚本：`src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py`
- 复用环境/奖励/action mask：task 177 → task 174 → task 173 → task 172 → task 168；没有改 reward、RAIN observation、action grid 或 mask。
- 唯一训练因素：episode 情景按 `original → early_dry → mid_dry → late_dry → early_wet → mid_wet` 固定循环。

实际命令：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py --config configs/186_sya_balanced_scenario_diagnostic_smoke2k.json --output-root benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2
```

## 3. 输入数据

- 2005 年六情景 manifest：`benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv`。
- 物理 gate：task 167；六个情景的实际模拟年份均为 2005。
- task 177 的 PPO 设置：seed 0、2000 timesteps、checkpoint 1000/2000、daily `0.158 * ΔGRNWT` reward。

## 4. 运行问题、修正与最终运行

- 第一次运行：callback 直接读取 `DummyVecEnv.envs[0]`，实际对象是 SB3 的 `Monitor`；训练在第一个 episode 中止，inventory 标记为 `failed`。
- 第一次修正：callback 使用 `monitored_env.unwrapped` 取得 `BalancedScenarioEnv`。
- 第二次运行：当前容器版本的 `obs_as_tensor` 不在 `stable_baselines3.common.preprocessing`，训练再次在第一个 DAP97 诊断点中止。
- 第二次修正：改从 `stable_baselines3.common.utils` 导入 `obs_as_tensor`。
- 最终运行：使用独立输出目录 `benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2`，训练、checkpoint 保存、六情景 replay 和日志导出均完成；前两次失败目录保留，没有覆盖或删除。

## 5. 训练采样结果

- 训练状态：`completed`；实际 episode 数：`14`。
- 情景计数最小/最大：`2` / `3`。
- 0 次采样情景：`[]`。

| station_code   |   year |   episode_count |
|:---------------|-------:|----------------:|
| SYA            |   2005 |               3 |
| SYA            |   2006 |               3 |
| SYA            |   2007 |               3 |
| SYA            |   2008 |               2 |
| SYA            |   2009 |               2 |
| SYA            |   2010 |               2 |

## 6. DAP97/104 actor/value 诊断

- 诊断记录数：`28`；目标日：`[97, 104]`。
- `policy_value` 是当前 PPO critic 对 pre-action state 的 value 估计；`selected_action_probability` 是 mask 后 actor 对实际选择动作的概率；四个 `prob_action*` 是 no-op、I15/N0、I30/N0、I45/N0 的概率。

|   training_timestep |   scenario_key | weather_variant   |   dap |   selected_action_index |   selected_irrigation_mm |   selected_nitrogen_kg_ha |   selected_action_probability |   top_action_probability |   policy_value |   legal_policy_entropy_normalized |   prob_action0_noop |   prob_action4_i15_n0 |   prob_action8_i30_n0 |   prob_action12_i45_n0 |
|--------------------:|---------------:|:------------------|------:|------------------------:|-------------------------:|--------------------------:|------------------------------:|-------------------------:|---------------:|----------------------------------:|--------------------:|----------------------:|----------------------:|-----------------------:|
|                 102 |           2005 | original          |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.322298 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 109 |           2005 | original          |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |      -0.59404  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 242 |           2006 | early_dry         |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.601379 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 249 |           2006 | early_dry         |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |      -0.03115  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 382 |           2007 | mid_dry           |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.888286 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 389 |           2007 | mid_dry           |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.232983 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 522 |           2008 | late_dry          |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.16989  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 529 |           2008 | late_dry          |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.765604 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 662 |           2009 | early_wet         |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.39887  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 669 |           2009 | early_wet         |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.675864 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 802 |           2010 | mid_wet           |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.50835  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 809 |           2010 | mid_wet           |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.743893 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 942 |           2005 | original          |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.48112  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                 949 |           2005 | original          |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.783083 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1082 |           2006 | early_dry         |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.42299  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1089 |           2006 | early_dry         |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.735518 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1222 |           2007 | mid_dry           |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.43779  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1229 |           2007 | mid_dry           |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.873078 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1362 |           2008 | late_dry          |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.47511  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1369 |           2008 | late_dry          |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.10782  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1502 |           2009 | early_wet         |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.48116  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1509 |           2009 | early_wet         |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.855483 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1642 |           2010 | mid_wet           |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.46224  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1649 |           2010 | mid_wet           |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.864629 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1782 |           2005 | original          |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.39549  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1789 |           2005 | original          |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.841974 |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1922 |           2006 | early_dry         |    97 |                       0 |                        0 |                         0 |                             1 |                        1 |       1.32551  |                                 0 |                   1 |                     0 |                     0 |                      0 |
|                1929 |           2006 | early_dry         |   104 |                       0 |                        0 |                         0 |                             1 |                        1 |       0.873182 |                                 0 |                   1 |                     0 |                     0 |                      0 |

## 7. Episode reward 与 checkpoint 输出

|   episode_index |   scenario_key | weather_variant   |   episode_reward |   episode_length |   training_timestep_end |
|----------------:|---------------:|:------------------|-----------------:|-----------------:|------------------------:|
|               1 |           2006 | early_dry         |         0.76425  |              140 |                     140 |
|               2 |           2007 | mid_dry           |         0.814205 |              140 |                     280 |
|               3 |           2008 | late_dry          |         0.826432 |              140 |                     420 |
|               4 |           2009 | early_wet         |         0.945142 |              140 |                     560 |
|               5 |           2010 | mid_wet           |         0.803316 |              140 |                     700 |
|               6 |           2005 | original          |         0.729696 |              140 |                     840 |
|               7 |           2006 | early_dry         |         0.793559 |              140 |                     980 |
|               8 |           2007 | mid_dry           |         0.775971 |              140 |                    1120 |
|               9 |           2008 | late_dry          |         0.945834 |              140 |                    1260 |
|              10 |           2009 | early_wet         |         0.829648 |              140 |                    1400 |
|              11 |           2010 | mid_wet           |         0.836908 |              140 |                    1540 |
|              12 |           2005 | original          |         0.802122 |              140 |                    1680 |
|              13 |           2006 | early_dry         |         0.710095 |              140 |                    1820 |
|              14 |           2007 | mid_dry           |         0.932661 |              140 |                    1960 |

|   checkpoint_step | weather_variant   |   scenario_key |   matched_decision_states |   action_changed_rows |   action_change_rate |   action_change_rate_after_dap1 | all_actions_on_grid   |   final_grnwt |   total_irrigation |   total_n |
|------------------:|:------------------|---------------:|--------------------------:|----------------------:|---------------------:|--------------------------------:|:----------------------|--------------:|-------------------:|----------:|
|              1000 | original          |           2005 |                       160 |                     8 |              0.05    |                        0        | True                  |       9895.45 |                240 |       240 |
|              1000 | early_dry         |           2006 |                       160 |                     8 |              0.05    |                        0        | True                  |       9954.31 |                240 |       240 |
|              1000 | mid_dry           |           2007 |                       160 |                    18 |              0.1125  |                        0.074627 | True                  |       9935.21 |                240 |       240 |
|              1000 | late_dry          |           2008 |                       160 |                    18 |              0.1125  |                        0.074627 | True                  |       9908.46 |                240 |       240 |
|              1000 | early_wet         |           2009 |                       160 |                    18 |              0.1125  |                        0.074627 | True                  |       9769.5  |                240 |       240 |
|              1000 | mid_wet           |           2010 |                       160 |                    18 |              0.1125  |                        0.074627 | True                  |       9732.97 |                240 |       240 |
|              2000 | original          |           2005 |                       160 |                     8 |              0.05    |                        0        | True                  |       9480.25 |                240 |       240 |
|              2000 | early_dry         |           2006 |                       160 |                    30 |              0.1875  |                        0.164179 | True                  |       9633.15 |                240 |       240 |
|              2000 | mid_dry           |           2007 |                       160 |                    30 |              0.1875  |                        0.164179 | True                  |       9655.15 |                210 |       240 |
|              2000 | late_dry          |           2008 |                       160 |                    11 |              0.06875 |                        0.022388 | True                  |       9649.5  |                240 |       240 |
|              2000 | early_wet         |           2009 |                       160 |                    10 |              0.0625  |                        0.014925 | True                  |       9439.07 |                240 |       240 |
|              2000 | mid_wet           |           2010 |                       160 |                    10 |              0.0625  |                        0.014925 | True                  |       9117.09 |                240 |       240 |

## 8. 输出文件

- 结果 JSON：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/186_result.json`
- 情景覆盖：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/logs/186_training_year_reset_counts.csv`
- 情景切换顺序：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/logs/186_SYA_training_year_switch_log.csv`
- episode 诊断：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/logs/186_episode_diagnostics.csv`
- DAP97/104 actor/value：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/logs/186_decision_point_policy_values.csv`
- checkpoint inventory：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/evaluation/186_training_checkpoint_inventory.csv`
- 六情景 episode metrics：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/evaluation/186_scenario_episode_metrics.csv`
- 六情景 action summary：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/evaluation/186_action_change_summary.csv`

## 9. 本轮结论

- 平衡采样是否实现：`True`；这只说明六情景进入了训练，不说明 PPO 已学会天气条件策略。
- DAP97/104 是否有诊断记录：`True`。
- checkpoint replay 的 action-response gate：`True`；最大 post-DAP1 action change rate：`0.164179`。这说明平衡采样后天气情景已经能诱导一部分不同管理动作，但不是性能最优证明。
- 训练期 DAP97/104 的 legal action count：`[1]`；no-op probability range：`[1.0, 1.0]`。因此这 28 条训练期记录主要反映 action mask 已把后期限制为 no-op，不能解读为 actor 自由比较后的 no-op 偏好。
- 因而本轮同时发现两件事：情景均衡采样确实改善了 checkpoint replay 的天气响应；但训练期后期仍存在资源/安全 mask 把可选动作压缩为单一 no-op 的轨迹，后续必须审查早期灌溉/施肥策略与 mask 触发过程。
- 2K 只有 14 个 episode，不能据此判断 PPO 已经稳定学会最优策略；下一步仍需保留该日志结构，再做更长训练或专门的 mask 可行性审计。

## 10. 结论边界

本轮是 2K smoke，不能代表长训练最终性能，也不能证明 PPO 对所有真实年份泛化。它的作用是把“情景是否真的被看见”和“策略为何改变”这两个问题分开，并提供可复核的训练过程证据。
