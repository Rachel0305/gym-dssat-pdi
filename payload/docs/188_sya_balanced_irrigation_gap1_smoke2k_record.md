# Task 188：SYA 平衡六情景下灌溉最小间隔敏感性 smoke 记录

## 1. 结论先说

本轮只改变 action mask 中的最小灌溉间隔：7天（task186对照）改为1天（task188）。天气、奖励函数、PPO 参数、六情景固定轮换和动作网格均保持不变。
本轮是2K smoke，只能判断动作空间和短期结果是否对该规则敏感，不能据此认定1天灌溉间隔具有农艺合理性。
- 训练状态：`completed`；情景采样：`deterministic_round_robin`；间隔：`1`天。
- DAP97/104 pre-action mask 汇总：`[{'dap': 97, 'pre_action_mask_count': 1.0, 'no_op_only': True, 'rows': 12}, {'dap': 104, 'pre_action_mask_count': 1.0, 'no_op_only': True, 'rows': 12}]`。

## 2. 实验问题

Task187 已发现后期 no-op-only 主要由上一灌溉后未满7天造成。本轮检验：放宽这个规则后，合法灌溉动作是否增加，以及 PPO 是否产生不同的灌溉时序和收益。

## 3. 单因素设计

| 项目 | task186 对照 | task188 本组 |
|---|---:|---:|
| 天气情景 | 2005派生六情景 | 相同六情景 |
| 情景采样 | 固定轮换 | 固定轮换 |
| timesteps | 2000 | 2000 |
| seed | 0 | 0 |
| checkpoint | 1000/2000 | 1000/2000 |
| 最小灌溉间隔 | 7天 | 1天 |
| 最小施肥间隔 | 7天 | 7天 |
| reward/action grid/PPO参数 | 不变 | 不变 |

## 4. 代码、配置、输入和运行命令

- prompt：`prompts/2026-08-20_sya_balanced_irrigation_gap1_smoke2k.md`
- config：`configs/188_sya_balanced_irrigation_gap1_smoke2k.json`
- 主脚本：`src/run_188_sya_balanced_irrigation_gap1_smoke2k.py`
- 复用训练流程：`src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py`；本脚本只在运行时显式覆盖 `action_safety.min_days_between_irrigation`。
- 输入 manifest：`benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv`
- 对照输出：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2`

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_188_sya_balanced_irrigation_gap1_smoke2k.py --config configs/188_sya_balanced_irrigation_gap1_smoke2k.json --output-root benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k
```

## 5. PPO 训练和动作结果对照

| label                  |   gap |   metric_rows |   mean_final_grnwt |   min_final_grnwt |   max_final_grnwt |   mean_profit_simple |   min_profit_simple |   max_profit_simple |   mean_total_irrigation |   min_total_irrigation |   max_total_irrigation |   mean_total_n |   min_total_n |   max_total_n |   mean_PFP_N |   min_PFP_N |   max_PFP_N |
|:-----------------------|------:|--------------:|-------------------:|------------------:|------------------:|---------------------:|--------------------:|--------------------:|------------------------:|-----------------------:|-----------------------:|---------------:|--------------:|--------------:|-------------:|------------:|------------:|
| task186_control_gap7   |     7 |            12 |            9680.84 |           9117.09 |           9954.31 |              9040.39 |             8473.89 |             9311.11 |                   237.5 |                    210 |                    240 |            240 |           240 |           240 |      40.3368 |     37.9879 |     41.4763 |
| task188_candidate_gap1 |     1 |            12 |            9314.72 |           9181.3  |           9518.48 |              8671.52 |             8538.1  |             8875.28 |                   240   |                    240 |                    240 |            240 |           240 |           240 |      38.8113 |     38.2554 |     39.6604 |

与 gap=7 对照相比，gap=1 的平均 final_grnwt 下降 `366.12 kg/ha`，平均 profit_simple 下降 `368.87`，平均灌溉量增加 `2.5 mm`，平均 PFP_N 下降 `1.53`。逐日 action sequence 显示，gap=1 允许 PPO 在 DAP2–5、DAP31–35、DAP61–63 和 DAP91附近连续灌溉，并在 DAP91–93 左右提前达到240 mm季节灌溉上限。因此 DAP97/104 的 no-op 是“灌溉额度已经提前用完”的结果，而不是7天 cooldown仍然存在。

这说明本轮运行时的 gap=1 覆盖已经生效，但当前 PPO 没有因为动作空间放宽而学到更好的管理时序，反而形成了更早、更加固定的灌溉模板；六个天气情景在 DAP1 之后的 action change rate 仍为0。

## 6. DAP97/104 动作掩码结果

|   dap |   pre_action_mask_count | no_op_only   |   rows |
|------:|------------------------:|:-------------|-------:|
|    97 |                       1 | True         |     12 |
|   104 |                       1 | True         |     12 |

`pre_action_mask_count=1` 表示当天动作执行前只有一个合法动作，通常就是 no-op；它不是 PPO 自己比较所有动作后主动选择 no-op。这里使用上一行的 post-action mask 向前移动一天，避免把下一状态误当成当前决策状态。

本轮 DAP97/104 的 mask=1 与 Task187 的7天 cooldown 机制不同：gap=1 下，候选策略已经在更早阶段达到季节灌溉上限240 mm，因此后期仍然只剩 no-op。

## 7. 运行修正

第一次运行因配置漏写 `physical_gate_task` 在训练开始前停止，没有创建输出。补齐 `physical_gate_task=167_sya_weather_v2_fixed_format_gate` 后，第二次运行完成；已有 task186 输出未被覆盖。

## 8. 输出文件

- 结果 JSON：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/188_result.json`
- 对照比较：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/evaluation/188_gap_sensitivity_comparison.csv`
- DAP97/104 mask 明细：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/evaluation/188_target_mask_detail.csv`
- DAP97/104 mask 汇总：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/evaluation/188_target_mask_summary.csv`
- 六情景 episode metrics：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/evaluation/188_scenario_episode_metrics.csv`
- 六情景 action summary：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/evaluation/188_action_change_summary.csv`
- 逐日 replay：`benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k/daily_outputs/SYA`

## 9. 结论边界和下一步

本轮可以确认：7天规则确实影响了可行动作，但简单改成1天没有改善 PPO；它诱导了早期连续灌溉和提前耗尽240 mm上限，平均产量和 profit 反而下降。下一步不应直接采用 gap=1，而应继续检查奖励/critic 是否把“早期灌溉带来的即时收益”评价得过高，或做一个只放宽间隔但冻结动作序列的离线反事实分解。
