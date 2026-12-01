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
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py --config configs/186_sya_balanced_scenario_diagnostic_smoke2k.json
```

## 3. 输入数据

- 2005 年六情景 manifest：`benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv`。
- 物理 gate：task 167；六个情景的实际模拟年份均为 2005。
- task 177 的 PPO 设置：seed 0、2000 timesteps、checkpoint 1000/2000、daily `0.158 * ΔGRNWT` reward。

## 4. 训练采样结果

- 训练状态：`failed`；实际 episode 数：`0`。
- 情景计数最小/最大：`0` / `0`。
- 0 次采样情景：`[]`。

无记录。

## 5. DAP97/104 actor/value 诊断

- 诊断记录数：`0`；目标日：`[]`。
- `policy_value` 是当前 PPO critic 对 pre-action state 的 value 估计；`selected_action_probability` 是 mask 后 actor 对实际选择动作的概率；四个 `prob_action*` 是 no-op、I15/N0、I30/N0、I45/N0 的概率。

无记录。

## 6. Episode reward 与 checkpoint 输出

无记录。

无记录。

## 7. 输出文件

- 结果 JSON：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/186_result.json`
- 情景覆盖：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/logs/186_training_year_reset_counts.csv`
- 情景切换顺序：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/logs/186_SYA_training_year_switch_log.csv`
- episode 诊断：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/logs/186_episode_diagnostics.csv`
- DAP97/104 actor/value：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/logs/186_decision_point_policy_values.csv`
- checkpoint inventory：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/evaluation/186_training_checkpoint_inventory.csv`
- 六情景 episode metrics：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/evaluation/186_scenario_episode_metrics.csv`
- 六情景 action summary：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k/evaluation/186_action_change_summary.csv`

## 8. 本轮结论

- 平衡采样是否实现：`True`；这只说明六情景进入了训练，不说明 PPO 已学会天气条件策略。
- DAP97/104 是否有诊断记录：`False`。
- 如果平衡采样后仍然是相同后期动作，且各情景概率近似不变、critic value 不支持动作，则“随机采样遗漏”不是唯一原因，下一步应继续查 reward/action value/训练更新。
- 如果策略差异明显，说明 task177 的不均衡采样是一个实质性混杂因素；后续训练必须保留情景覆盖日志和 checkpoint gate。

## 9. 结论边界

本轮是 2K smoke，不能代表长训练最终性能，也不能证明 PPO 对所有真实年份泛化。它的作用是把“情景是否真的被看见”和“策略为何改变”这两个问题分开，并提供可复核的训练过程证据。
