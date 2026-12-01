# Task 181 初始运行失败记录

- 没有训练 PPO，也没有覆盖既有结果。
- DAP 96 的 original 情景 4 个候选动作已完成并保存在 `debug/*_partial.csv`。
- 运行在 DAP 110 的预注册 mask gate 主动停止：决策前只有 action 0 合法。
- 原因：PPO 前缀在 DAP 104 灌溉 45 mm，7 天最小灌溉间隔使 DAP 110 尚不能再次灌溉。
- 处理：保留失败目录作为证据；corrected 运行将第二个目标日顺延到 DAP 111，不绕过 action mask。
