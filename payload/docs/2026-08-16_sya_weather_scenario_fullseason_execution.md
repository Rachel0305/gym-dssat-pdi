# SY 天气情景全季 actionability oracle 执行记录

## 1. 目的

120 只观察候选动作后的 14 个环境步。本轮将候选动作后的重放延长到作物季结束，检查未来 7 天强降雨/强干旱是否会改变最终籽粒产量和最优灌溉动作。

## 2. 固定范围

- 站点：SYA/SY，`originIC`，seed=0。
- 参考轨迹：118 seed=0、2K checkpoint。
- 管理模式：PPO linked-management，`IRRIG=L, FERTI=L`；native DSSAT automatic irrigation 未启用；不使用 `dssat_auto_external_n`。
- 验证年份：2014、2018、2022。
- 决策时点：DAP 45、75，共 6 个状态。
- 动作：固定 N=0，只测试灌溉 I=[0,15,30,45] mm。
- 天气情景：目标日后 7 天原始天气、15 mm/day 强降雨、0 mm/day 无降雨。
- 候选动作后继续重放参考动作至作物季结束，最多 160 步。
- 只读、无训练、无正式五情景 replay、无 WP_ET 推断。

## 3. 执行完整性

| 项目 | 结果 |
|---|---:|
| 状态数 | 6 |
| 天气情景数 | 3 |
| 灌溉候选动作数 | 4 |
| 总轨迹数 | 72 |
| 合法动作记录 | 72/72 |
| 轨迹均到达季末 | 是，观测步数 50–95 |
| `scenario_switch_detected` | false |
| `next_step_allowed` | false |

高灌溉动作在部分轨迹中触发了后续安全限额导致的 continuation override；这不影响本轮的主要比较，因为每个天气情景下 0 mm 动作均为产量最高和诊断低胁迫动作。该现象已保留在逐轨迹 CSV 中，不把它隐藏成无约束结果。

## 4. 主要结果

六个状态和三种天气情景下，产量最高的灌溉动作全部为 0 mm：

| 年份 | DAP | 原始天气最佳 I | 强干旱最佳 I | 强降雨最佳 I |
|---:|---:|---:|---:|---:|
| 2014 | 45 | 0 | 0 | 0 |
| 2014 | 75 | 0 | 0 | 0 |
| 2018 | 45 | 0 | 0 | 0 |
| 2018 | 75 | 0 | 0 | 0 |
| 2022 | 45 | 0 | 0 | 0 |
| 2022 | 75 | 0 | 0 | 0 |

天气确实改变了最终产量，说明天气并不是没有作用。例如：

- 2022、DAP45：强干旱最佳产量约 11732.9 kg/ha，强降雨约 10576.3 kg/ha；
- 2018、DAP45：强干旱约 8277.1 kg/ha，强降雨约 7883.9 kg/ha；
- 2022、DAP75：强干旱约 11110.0 kg/ha，强降雨约 10225.1 kg/ha。

但是，在这些天气情景下，增加 15、30 或 45 mm 灌溉没有超过 0 mm 的最终产量。天气改变了作物结果，却没有改变当前候选灌溉动作的排序。

## 5. 结论

本轮不能得出“天气无法影响决策”。更准确的结论是：

> 在 SY 当前 PPO linked-management、固定 N=0、16 格动作框架、6 个状态和目标日后 7 天降雨扰动下，天气会影响全季产量，但没有稳定地把最优灌溉动作从 0 mm 切换到其他灌溉量。

这意味着当前问题不是“天气完全不起作用”，而是“天气造成的产量差异没有转化为额外灌溉动作的正收益”。可能原因包括当前状态水分并不构成灌溉瓶颈、候选灌溉量偏向过量、或者固定 N=0 与后续参考动作限制了可利用的水分响应。

因此暂不启动 forecast-aware PPO 长训练。若继续，应优先做：

1. 选择 DSSAT 已标记为明显水分胁迫/灌溉响应的状态；
2. 只比较灌溉动作的边际产量和用水成本，而不是只看天气情景本身；
3. 重新检查 0/15/30/45 mm 动作是否适合这些关键状态；
4. 仍然保持 native automatic irrigation 为独立比较情景，不能与 PPO linked-management 混用。

## 6. 文件

- Prompt：`prompts/2026-08-16_sya_weather_scenario_fullseason_oracle.md`
- 配置：`configs/121_00_sya_weather_scenario_fullseason_oracle.json`
- Runner：`src/run_120_sya_weather_scenario_actionability_oracle.py --config configs/121_00_sya_weather_scenario_fullseason_oracle.json`
- 汇总：`benchmark_results/121_00_sya_weather_scenario_fullseason_oracle_rerun1/121_00_summary.json`
- 情景动作表：`benchmark_results/121_00_sya_weather_scenario_fullseason_oracle_rerun1/121_00_best_action_scenario_pivot.csv`
- 逐轨迹结果：`benchmark_results/121_00_sya_weather_scenario_fullseason_oracle_rerun1/121_00_actionability_rows.csv`
