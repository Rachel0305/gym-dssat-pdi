# Task 189：SYA gap=1 早期连续灌溉的 reward/critic 审计

## 诊断问题

Task188 把灌溉最小间隔从7天改为1天后，PPO 在 DAP2–5、31–35、61–63 和91附近连续灌溉，并提前达到240 mm季节上限，平均产量和 profit 反而下降。本轮要判断：

1. 早期连续灌溉是否获得了较高的即时 reward；
2. critic 的 state value 是否把这些状态评价得过高；
3. actor 选择的 I15/I45 是否得到局部 one-step TD proxy 支持；
4. 问题更像奖励/critic 信号偏置，还是 actor 在近似平局下的探索漂移。

## 方法

这是 read-only 审计，不训练 PPO。对 task188 的 gap=1 checkpoint 1000/2000，在六个2005天气派生情景中重放到 DAP2、31、61、91。每个目标状态分别执行合法的灌溉动作 `I0/N0`、`I15/N0`、`I30/N0`、`I45/N0` 一步，记录：

```text
TD(a) = reward_scaled(s,a) + gamma * V(s')
```

这里的 TD 是 critic 的局部代理，不是真正的 Q 函数，也不能替代整季收益评价。

## 输入与冻结因素

- 模型：task188 gap=1 的 checkpoint1000/2000；
- 环境：task188 gap=1 action mask；
- 天气：2005派生的 original、early_dry、mid_dry、late_dry、early_wet、mid_wet；
- reward、action grid、品种、土壤、管理文件保持 task188 不变；
- 不训练 PPO；只重新进行目标状态前缀重放和动作分支 DSSAT 模拟。

## 解释边界

- 若 I15/I45 的即时 reward 较高但长期 profit 较低，说明 reward 的短期信用分配可能鼓励早期灌溉；
- 若 critic value 明显偏高但 one-step TD 不支持实际动作，说明 critic/actor 不一致；
- 若 TD 支持实际动作，只能说明局部信号支持，不能证明整季策略最优。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_189_sya_gap1_early_irrigation_reward_critic_audit.py --config configs/189_sya_gap1_early_irrigation_reward_critic_audit.json
```
