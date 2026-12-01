# Task 188：SYA 平衡六情景下灌溉最小间隔敏感性 smoke

## 实验问题

Task 187 发现，DAP97/104 的 no-op-only 状态主要由“上一次灌溉后未满 7 天”触发。本轮只把灌溉最小间隔从 7 天改为 1 天，检查：

1. 后期动作空间是否不再频繁被压缩为 no-op；
2. PPO 是否因此产生不同的灌溉时序；
3. 产量、profit_simple、灌溉量和施氮量是否发生变化；
4. 这是否只是动作可行性变化，还是已经带来更好的管理结果。

## 单因素约束

- 对照组：task186，灌溉最小间隔 7 天。
- 本组：task186 的相同代码、相同六情景固定轮换、相同 seed=0、2000 timesteps、checkpoint=1000/2000。
- 唯一改变：`action_safety.min_days_between_irrigation: 7 -> 1`。
- 不改变：天气文件、RAIN 扰动、天气观测、reward、reward scale、action grid、施肥最小间隔7天、季节灌溉上限、季节氮上限、PPO 学习参数。
- 仍然只用2005年天气派生的六套情景；这不是跨真实年份泛化实验。

## 输入

- task186 的天气情景 manifest：`benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv`。
- task186 的环境、reward、action mask 和 PPO 训练流程。
- 对照结果：`benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2/`。

## 输出

- 训练 checkpoint、逐日 CSV、六情景 episode metrics、action summary；
- DAP97/104 pre-action mask 汇总；
- 与 task186 gap=7 的单因素比较表；
- 详细 Markdown 实验记录。

## 解释边界

如果 gap=1 后 no-op-only 减少，只能说明原来的7天规则确实造成动作限制；不能直接说明 gap=1 在农艺上更合理，也不能仅凭2K smoke 认定 PPO 性能更优。必须同时查看收益、产量、资源投入和动作时序。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_188_sya_balanced_irrigation_gap1_smoke2k.py --config configs/188_sya_balanced_irrigation_gap1_smoke2k.json --output-root benchmark_results/188_sya_balanced_irrigation_gap1_smoke2k
```
