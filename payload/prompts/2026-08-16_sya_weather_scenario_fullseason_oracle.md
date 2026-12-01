# SY 天气情景全季 actionability oracle

## 目的

120 只观察候选动作后的 14 个环境步。本轮把同一状态下的天气情景比较延长到作物季结束，检查强降雨与强干旱是否会通过后续生长过程转化为不同的最终籽粒产量、灌溉收益或诊断动作。

## 固定条件

- SYA/SY、`originIC`、seed=0，参考轨迹来自 118 seed=0、2K checkpoint。
- 使用 PPO 的 DSSAT linked-management（`IRRIG=L, FERTI=L`），由候选 PPO 动作控制灌溉和施肥；native DSSAT automatic irrigation 是独立对比情景，本轮不启用；不使用 `dssat_auto_external_n`。
- 固定氮肥 N=0，只测试灌溉 I=[0,15,30,45] mm。
- 验证年份 2014、2018、2022，在 DAP 约 45、75 各取一个状态。
- 目标状态前完全重放参考动作；目标日后 7 天替换降雨；候选动作后继续重放参考动作至作物季结束（最多 160 步）。
- `actual` 保留原始天气；`wet` 将目标日后 7 天降雨设为 15 mm/day；`dry` 将目标日后 7 天降雨设为 0 mm/day。温度和辐射不改。

## 禁止事项

- 不训练 PPO，不保存模型，不跑 25K/50K/75K/100K。
- 不修改原始 WTH、MZX、SOL 或冻结结果；情景 WTH 只能写入 121 隔离输出目录。
- 不把本轮短期或全季 oracle 指标直接写成正式 PPO 性能，不推断 WP_ET。

## 判定

- 若天气情景下最终 `grnwt`、全季灌溉收益或低胁迫动作稳定不同，说明天气在全季尺度具有可行动性，下一步才考虑 forecast-aware PPO 或 MPC/教师动作实验。
- 若强降雨与强干旱下最终产量和诊断动作仍不变，则在当前 PPO linked-management、动作格和状态选择下，天气没有形成可检测的增量决策价值。
- 本轮仍是环境 actionability 诊断，不是 PPO 性能提升实验。
