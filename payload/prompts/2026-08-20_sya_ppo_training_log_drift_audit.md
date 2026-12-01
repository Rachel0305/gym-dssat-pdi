# Task 185：SYA PPO training-log drift audit

## 实验问题

本实验只回答一个问题：

> task 177 的 PPO 从 checkpoint 1000 的 no-op 后期策略漂到 checkpoint 2000 的固定 `I45/N0`，训练日志是否支持“训练过程不稳定/采样不足/更新信号过弱/缺少 checkpoint gate”等原因？

## 继承背景

- task 182：删除 checkpoint 2000 的 DAP97/104 灌水事件后，profit/reward 变好；
- task 183：DAP97/104 的 `I45/N0` 不是 mask 强迫，也不是高概率坍缩，而是近乎均匀概率下的 deterministic argmax 漂移；
- task 184：checkpoint 2000 的 `I45/N0` 大多数情况下不被 one-step critic TD proxy 支持。

## 本次方法

只读取 task 177 已有输出，不重新训练、不重新跑 DSSAT：

1. 解析 task 177 tensorboard event scalars；
2. 读取训练 episode 的天气情景采样日志；
3. 读取 task 177 的结果 JSON、scenario metrics、action summary；
4. 联合 task 183/184 的后处理解释；
5. 生成训练过程审计表和解释 JSON。

重点检查：

- `rollout/ep_rew_mean`
- `train/approx_kl`
- `train/clip_fraction`
- `train/entropy_loss`
- `train/explained_variance`
- `train/value_loss`
- `train/policy_gradient_loss`
- 训练 episode 数和 6 个天气情景采样覆盖
- checkpoint 1000 和 2000 附近的指标差异
- 是否存在 validation/action-response gate

## 解释边界

Tensorboard 只能反映训练过程汇总指标，不能直接还原 PPO rollout buffer 中每一步的 advantage。  
本实验不能证明某一个 batch 的 advantage 一定错误，只能判断已有训练证据是否支持某类原因。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_185_sya_ppo_training_log_drift_audit.py --config configs/185_sya_ppo_training_log_drift_audit.json
```
