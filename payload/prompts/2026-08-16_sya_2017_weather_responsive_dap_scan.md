# SY 2017 天气情景灌溉响应 DAP 扫描

## 目的

122 筛选出 2017 年是 SY 验证范围内最明确的水分胁迫/灌溉响应候选。本轮扫描 DAP 30、45、60、75、90，找出真正存在灌溉边际收益的生育阶段，为下一轮滚动天气决策选择状态。

## 固定条件

- SYA/SY、`originIC`、seed=0，参考轨迹来自 118 seed=0、2K checkpoint 的 2017 验证轨迹。
- 使用 PPO linked-management（`IRRIG=L, FERTI=L`）；native DSSAT automatic irrigation 为独立比较情景，本轮不启用；不使用 `dssat_auto_external_n`。
- 固定 N=0，只测试 I=[0,15,30,45] mm。
- 每个 DAP 构造原始、连续7天 15 mm/day 强降雨、连续7天 0 mm/day 强干旱三种天气情景。
- 候选动作后继续重放参考动作至季末；本轮不训练 PPO。

## 判定

- 记录每个 DAP/天气情景下最终 `grnwt`、`swfac`、`nstres` 和候选灌溉动作排序。
- 优先选择“动作间最终产量差异明显、且干旱/强降雨改变动作排序”的 DAP，进入下一轮滚动天气 oracle。
- 如果 2017 所有 DAP 仍无动作切换，则不继续盲目训练天气 PPO，转为记录环境层面的天气增量决策弱证据。
