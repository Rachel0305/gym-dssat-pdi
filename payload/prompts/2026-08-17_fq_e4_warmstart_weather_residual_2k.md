# FQ E4：no-forecast warm-start + weather residual 2K paired smoke

## 目的

检验 FQ 站点天气预报未能稳定改善 no-forecast 的主要原因，是否部分来自从零开始训练时天气分支和基础策略同时学习。使用同一份 FQ no-forecast 2K checkpoint 作为起点，分别进行 2K 适配：

1. forecast：接入既有 12 维 rolling-7d actionable weather encoding；
2. no-forecast control：保持同一 dual-branch 架构，但天气输入仍为 12 个零值。

## 固定项

- 站点：FQA/FQ；seed=1。
- source checkpoint：`175FQA_fqa_originIC_dual_branch_noforecast_control_5k_seed1` 的 checkpoint 2000。
- 训练：source checkpoint 之后各自继续 2,000 adaptation timesteps；不宣称与从零训练 2K 等价。
- 奖励函数、动作评价、安全 mask、DSSAT 输入、年份切分、16-action grid 全部保持不变。
- 仅改变天气分支输入；天气分支先初始化为对零天气输入保持 source policy 的常数输出，随后允许 PPO 联合微调。
- 使用 CPU/container 环境，避免并行环境和大规模缓存。

## 成功门槛

- 两个适配过程均完成且模型文件可加载；
- 所有验证年动作在 `[0,15,30,45] mm × [0,40,80,120] kg/ha` 网格上；
- forecast 非全零、非单一 DAP1 动作，且没有明显动作坍缩；
- 先比较 yield、WP_ET、PFP_N 与配对 no-forecast control；只有 smoke 通过后才讨论 5K。

## 禁止事项

- 本轮不改 reward、不改 action evaluation、不改 action grid、不改站点输入、不调 external-N 或 native DSSAT automatic irrigation；
- 不直接把单个 seed 或单个指标胜出写成普遍优越；
- 不自动扩展到 5K/10K，除非 paired 2K smoke 记录明确允许。
