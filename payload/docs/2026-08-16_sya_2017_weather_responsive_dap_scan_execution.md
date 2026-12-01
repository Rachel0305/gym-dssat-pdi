# SY 2017 天气情景灌溉响应 DAP 扫描记录

## 1. 目的

122 从既有情景池筛选出 SY 验证范围内最明确的水分胁迫/灌溉响应年份：2017。本轮在 2017 年 DAP 30、45、60、75、90 扫描天气情景和灌溉动作，寻找下一轮滚动天气决策的候选阶段。

## 2. 固定条件

- PPO linked-management：`IRRIG=L, FERTI=L`；native DSSAT automatic irrigation 未启用；不使用 `dssat_auto_external_n`。
- 固定 N=0，只测试 I=[0,15,30,45] mm。
- 三种未来 7 天降雨情景：原始、15 mm/day 强降雨、0 mm/day 无降雨。
- 目标动作后沿用参考轨迹到作物季末；本轮不训练 PPO。
- 共 5 个 DAP × 3 个天气情景 × 4 个动作 = 60 条全季只读轨迹，全部合法并完成。

## 3. 关键结果

按全季最终 `grnwt` 选择每个状态的产量最优动作：

| DAP | 原始天气 | 强干旱 | 强降雨 |
|---:|---:|---:|---:|
| 30 | 45 | 45 | 15 |
| 45 | 30 | 30 | 0 |
| 60 | 30 | 45 | 0 |
| 75 | 45 | 0 | 15 |
| 90 | 0 | 0 | 0 |

5 个 DAP 中有 4 个出现天气情景动作切换。代表性结果：

- DAP45：原始/干旱最佳 30 mm，强降雨最佳 0 mm；
- DAP60：原始最佳 30 mm，干旱最佳 45 mm，强降雨最佳 0 mm；
- DAP75：原始最佳 45 mm，干旱最佳 0 mm，强降雨最佳 15 mm。

## 4. 解释边界

这是比 121 更有价值的天气可行动性证据：在一个已有灌溉响应证据的 SY 年份中，天气情景确实改变了“单次目标日灌溉动作”的全季产量排序。

但它仍不是 PPO 的天气响应结果，因为：

- 候选动作是逐个枚举的，不是 PPO 自己选择的；
- 目标动作之后仍沿用参考动作序列；
- 固定了 N=0；
- 还没有进行真正的逐日滚动重规划。

因此下一步应把 DAP30、45、60、75 作为候选阶段，做 PPO linked-management 的滚动天气 oracle/教师策略，再比较无 forecast PPO 与有 forecast PPO 的动作切换和全季指标。暂不进行 25K/100K 长训练。

## 5. 文件

- 配置：`configs/123_00_sya_2017_weather_responsive_dap_scan.json`
- Prompt：`prompts/2026-08-16_sya_2017_weather_responsive_dap_scan.md`
- 运行入口：`src/run_120_sya_weather_scenario_actionability_oracle.py --config configs/123_00_sya_2017_weather_responsive_dap_scan.json`
- 原始逐轨迹结果：`benchmark_results/123_00_sya_2017_weather_responsive_dap_scan_rerun1/123_00_actionability_rows.csv`
- 产量最优动作审计：`benchmark_results/123_00_sya_2017_weather_responsive_dap_scan_rerun1/123_00_yield_optimal_weather_switch_summary.json`
