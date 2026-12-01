# Task 183：SYA PPO DAP97/104 决策点根因审计

## 实验问题

本实验只回答一个问题：

> task 177 的单一 PPO 为什么会在 6 个天气增强情景下固定选择 DAP 97 和 DAP 104 的 `I45/N0`，而 task 182 又显示删除这些灌水后 profit/reward 更好？

## 审计对象

- PPO 来源：task 177；
- checkpoint：1000 和 2000；
- seed：0；
- 站点：SYA；
- 情景：original、early_dry、mid_dry、late_dry、early_wet、mid_wet；
- 目标 DAP：97 和 104；
- 物理模拟源年份：2005。

## 审计内容

对每个 checkpoint、每个天气情景、每个目标 DAP：

- 重放 PPO 到目标 DAP 决策前；
- 保存当前 observation、RAIN、SWFAC、NSTRES、GRNWT、累计灌溉、累计施氮；
- 保存 action mask，判断 no-op 和 `I45/N0` 是否合法；
- 读取 PPO 对 16 个动作的 masked probability/logit；
- 保存确定性选择动作、top action、top probability、合法动作 entropy；
- 将 checkpoint 2000 的 DAP 97/104 选择与 task 182 的删除收益相连。

## 解释重点

本实验要区分：

- 是否是 mask 强迫 PPO 灌水；
- 是否是 PPO 策略概率坍缩或高度集中；
- checkpoint 1000 到 2000 是否发生策略转向；
- 天气/状态差异是否改变了动作概率排序；
- PPO 偏好的动作是否与 task 182 的真实全季收益相矛盾。

## 固定条件

本实验不训练 PPO，不修改 reward、observation、weather、action mask、action grid、品种、土壤或基础管理。所有结果都是只读审计。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_183_sya_ppo_decision_point_rootcause_audit.py --config configs/183_sya_ppo_decision_point_rootcause_audit.json
```
