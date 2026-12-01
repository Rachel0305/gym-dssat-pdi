# Task 182：SYA PPO 实际灌水动作全季消融

## 实验问题

本实验只回答一个可证伪问题：

> task 177 的 PPO-2000 在 6 个 2005 天气扰动情景中实际执行的 DAP 97 和 DAP 104 两次 `I45/N0` 灌水，对最终收获产量、总 reward、总灌溉量和水氮胁迫是否有贡献？

## 实验设计

先在每个天气情景下完整重放 PPO-2000，生成一张全季确定性 PPO 动作表。然后重新初始化 DSSAT，从 DAP 0 开始按这张动作表推进到收获。

每个天气情景设置 4 个处理：

- `full_ppo`：完整 PPO 动作表，不删除任何动作；
- `drop_dap97`：只把 DAP 97 的 PPO 灌水动作替换为 action 0；
- `drop_dap104`：只把 DAP 104 的 PPO 灌水动作替换为 action 0；
- `drop_dap97_dap104`：同时把 DAP 97 和 DAP 104 的 PPO 灌水动作替换为 action 0。

删除动作后，后续动作不重新调用 PPO 决策，而是继续按原 PPO 动作表执行。这样可以隔离“被删除的那次灌水本身是否有贡献”，不把“PPO 是否会在后续补偿”混入本实验。

## 固定条件

- PPO 来源：task 177，checkpoint 2000，seed 0；
- 站点：SYA；
- 情景：original、early_dry、mid_dry、late_dry、early_wet、mid_wet；
- 真实模拟源年份：2005；内部 scenario key 2005-2010 只作为情景选择器；
- 不训练 PPO；
- 不改变天气、品种、土壤、基础管理、观测、reward、action mask、action grid；
- 保留 task 177 的 dense daily `0.158 * ΔGRNWT` reward、资源成本和原 7 天动作间隔。

## 输出

需要保存：

- baseline PPO 全季动作表；
- 24 个全季处理分支的逐日状态、动作和 reward 组成；
- 24 条 episode summary；
- 相对 `full_ppo` 的消融效应表；
- 删除事件是否真正发生、后续动作是否合法、分支是否完整的 QA 表；
- 详细实验记录。

## 解释边界

本实验是固定后续动作表的全季动作消融，不是闭环补偿实验，也不是重新训练实验。

如果删除 DAP 97 或 DAP 104 后产量下降，说明该实际 PPO 灌水事件在固定后续动作条件下有正贡献。

如果删除后最终产量和 reward 几乎不变，说明这两次灌水更可能是固定策略或无效动作，需要继续追查 reward、信用分配、action mask 或 PPO 坍缩原因。

如果不同天气情景下删除效应不同，说明天气扰动改变了管理动作的边际价值，但 PPO 是否学会利用这种差异仍需单独验证。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_182_sya_fullseason_ppo_action_ablation.py --config configs/182_sya_fullseason_ppo_action_ablation.json
```
