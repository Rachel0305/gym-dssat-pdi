# SY 天气情景 actionability oracle 执行记录

## 1. 目的

本轮不是 PPO 训练，而是先检查一个更基础的问题：在同一个作物状态下，如果未来 7 天分别是原始天气、连续强降雨或连续无降雨，DSSAT 中的最优灌溉动作是否会改变。只有环境本身对天气具有可利用的动作差异，才值得继续训练 forecast-aware PPO。

## 2. 固定范围

- 站点：SYA/SY，`originIC`。
- 参考轨迹：118 seed=0、2K checkpoint 的 SY 日轨迹。
- 验证年份：2014、2018、2022。
- 决策时点：DAP 45、75，共 6 个状态。
- 动作：固定氮肥 N=0，只测试灌溉 I=[0,15,30,45] mm。
- 环境：PPO 的 DSSAT linked-management（`IRRIG=L, FERTI=L`），由 PPO 候选动作控制灌溉/施肥；native DSSAT automatic irrigation 是独立对比情景，本轮未启用；不使用 `dssat_auto_external_n`。
- 天气情景：
  - `actual`：保留原始 WTH；
  - `wet`：目标日后连续 7 天降雨设为 15 mm/day；
  - `dry`：目标日后连续 7 天降雨设为 0 mm/day。
- 目标动作后继续重放参考动作 14 个环境步。
- 只读、无训练、无正式五情景 replay、无 WP_ET 推断。

## 3. 执行修复

第一次 rerun1 在训练/模拟前发现 `actual` 情景目标目录未创建，未产生科学结果；该失败输出保留在 `benchmark_results/120_00_sya_weather_scenario_actionability_oracle_rerun1`。

随后发现情景 WTH 改写使用了错误的字段宽度，导致部分轨迹提前结束。已修复为 DSSAT 原始六字符定宽数值列，并在 rerun3 中重新执行。rerun3 所有情景均跑满 14 步，因此只有 rerun3 进入结果判定。

## 4. 结果

| 项目 | 结果 |
|---|---:|
| 状态数 | 6 |
| 天气情景数 | 3 |
| 灌溉动作数/状态/情景 | 4 |
| 总动作记录 | 72 |
| 合法动作记录 | 72/72 |
| 14 步完整轨迹 | 72/72 |
| continuation override | 0 |
| `scenario_switch_detected` | false |
| `next_step_allowed` | false |

每个状态的诊断最优灌溉动作如下：

| 年份 | DAP | 原始天气 | 强干旱 | 强降雨 |
|---:|---:|---:|---:|---:|
| 2014 | 45 | 0 | 0 | 0 |
| 2014 | 75 | 0 | 0 | 0 |
| 2018 | 45 | 0 | 0 | 0 |
| 2018 | 75 | 0 | 0 | 0 |
| 2022 | 45 | 0 | 0 | 0 |
| 2022 | 75 | 0 | 0 | 0 |

在全部 18 个状态—情景组合中，动作间 `swfac` 和 `nstres` 范围均为 0，`grnwt` 范围也为 0。`topwt` 在部分情景下有差异，但没有转化为水氮胁迫或籽粒产量差异，因此不把它单独解释为天气驱动的灌溉收益。

## 5. 结论

在 SY 当前的 PPO linked-management、16 格动作框架和现有作物状态下，即使人为构造连续 7 天 0 mm 与 15 mm/day 的明显降雨差异，诊断最优灌溉动作仍没有切换，且短期水氮胁迫和籽粒产量没有差异。

因此，本轮不批准继续进行 5K/10K forecast-aware PPO 训练、25K/100K 长训练或把天气特征强行加权。更谨慎的解释是：在 PPO linked-management 和当前 14 步评价窗口下，未来 7 天天气没有稳定地形成额外的可利用灌溉决策价值；这不是 native automatic irrigation 与 PPO 同时开启造成的结论。

如果导师仍要求继续研究天气预报，应先延长到全季评价窗口，或用 DSSAT/MPC 生成天气情景下的参考动作；native automatic irrigation 仍应作为独立比较情景，不能与 PPO linked-management 混用。

## 6. 文件

- Prompt：`prompts/2026-08-15_sya_weather_scenario_actionability_oracle.md`
- 配置：`configs/120_00_sya_weather_scenario_actionability_oracle.json`
- Runner：`src/run_120_sya_weather_scenario_actionability_oracle.py`
- 有效汇总：`benchmark_results/120_00_sya_weather_scenario_actionability_oracle_rerun3/120_00_summary.json`
- 最优动作表：`benchmark_results/120_00_sya_weather_scenario_actionability_oracle_rerun3/120_00_best_action_scenario_pivot.csv`
- 状态—情景表：`benchmark_results/120_00_sya_weather_scenario_actionability_oracle_rerun3/120_00_state_scenario_summary.csv`
