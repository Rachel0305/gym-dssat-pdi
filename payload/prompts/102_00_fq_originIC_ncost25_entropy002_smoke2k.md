# 102_00 FQ originIC ncost=2.5 + entropy=0.02, seed=1 2K smoke

目标：在 seed=0 的 `nitrogen_cost=2.5` 早期 checkpoint 已显示潜力、但 seed=1 发生单一 signature 的背景下，测试熵正则能否改善跨 seed 稳定性。

唯一新增 PPO 变化是 `ent_coef: 0.01 -> 0.02`；保留已注册的 `nitrogen_cost=2.5`。其余学习率、gamma、GAE、n_steps、batch、n_epochs、clip、网络、观测、动作格、年份划分、输入根和安全规则均与 097/099 一致。使用 FQA originIC、raw observation、无天气预报、无 external-N、DSSAT 原生自动灌溉。

只运行 seed=1 的 2K（1K/2K checkpoint），单进程、隔离输出。不得运行五情景 replay、5K/10K/25K/100K。2018 修正天气只在后续通过 smoke 后的独立 replay 使用，本任务不混入训练输入。

2K gate：10/10 年 daily 完整；off-grid、request→safe、raw→safe、safe→DSSAT mismatch 均为 0；至少 3 个非零动作对；DAP1 后存在动作；跨年不能只有单一 action signature。WP_ET 不从 2K training summary 推断。
