# Task 187：SYA DAP0–120 action mask 时间过程审计

## 诊断问题

task 186 的训练期诊断显示，DAP97/104 的 28 条记录均只有一个合法动作，而且 no-op 概率为 1。需要确定这是不是永久性的策略坍缩，还是前面某次灌溉/施肥后触发的短期动作间隔限制。

## 数据来源

- 只读取 task 186 已完成的 12 个逐日 checkpoint replay CSV：2 个 checkpoint × 6 个天气情景。
- 只分析 DAP0–120；不重新训练 PPO，不重新运行 DSSAT，不修改任何输入或结果。
- 逐日 CSV 已包含：`mask_valid_action_count`、`safe_action_amir`、`safe_action_anfer`、累计管理量、action-safety/mask 参数和 DAP。注意：原始 wrapper 在 `step()` 之后写入 `mask_valid_action_count`，因此它描述下一状态；审计时必须向前移一天，才能得到当前动作执行前的 mask。

## 诊断逻辑

逐行重建每条 replay 轨迹在当前动作之前的：

- 最近一次灌溉 DAP 及距离当前 DAP 的天数；
- 最近一次施肥 DAP 及距离当前 DAP 的天数；
- 当前累计灌溉量和累计施氮量；
- 当前合法动作数；
- 是否为 no-op-only；
- no-op-only 是否可以由灌溉间隔、施肥间隔、季节上限或 DAP90 前的灌溉保留上限解释。

同时单独抽取 DAP97/104，并与 task186 训练期 callback 的 28 条记录对照。

## 需要输出的结论

1. 合法动作数何时从多个动作变为 1 个；
2. 这种状态持续多久、是否在满足间隔后恢复；
3. DAP97/104 的 no-op-only 是否由 7 天灌溉间隔导致；
4. 是否存在证据表明是 season cap、DAP90 reserve cap 或施肥间隔导致；
5. 当前是否已经找到后期动作被压缩的具体规则。

## 解释边界

如果 DAP97/104 只是在上一次灌溉后第 6 天出现 mask=1，而第 7 天恢复多个合法动作，则应表述为“短期 cooldown 约束”，不能表述为 PPO 永久坍缩。如果多个动作始终不恢复，才需要继续查季节上限或其他 mask 规则。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_187_sya_mask_timeline_audit.py --config configs/187_sya_mask_timeline_audit.json
```

实际本次成功运行使用独立输出目录：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_187_sya_mask_timeline_audit.py --config configs/187_sya_mask_timeline_audit.json --output-root benchmark_results/187_sya_mask_timeline_audit_retry2
```

运行修正记录：第一次运行发现情景编号实际保存在逐日 CSV 的 `year` 列；第一次重试又发现 `mask_valid_action_count` 是执行动作后的下一状态字段。最终脚本将该字段向前移一天，按 pre-action mask 重新审计。
