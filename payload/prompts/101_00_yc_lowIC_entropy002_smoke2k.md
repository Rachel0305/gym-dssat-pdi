# 101_00 YC lowIC entropy=0.02 stability rescue, 2K smoke

目标：测试提高 PPO 熵系数是否能减缓 YC 后期策略塌缩和单一动作 signature。

唯一 PPO 变化是 `ent_coef: 0.01 -> 0.02`。奖励、学习率、clip、网络、观测、动作格、年份划分、输入根和安全规则均保持 055/079 基线不变。使用 YCA lowIC、raw observation、无天气预报、无 external-N、DSSAT 原生自动灌溉。

只运行 2K（1K/2K checkpoint），单进程、隔离输出。记录有效 YAML、加载模型 kwargs、逐年 daily audit、动作 signature、传输 mismatch、内存与耗时。

2K gate：10/10 年 daily 完整；off-grid、request→safe、raw→safe、safe→DSSAT mismatch 均为 0；至少 3 个非零动作对；DAP1 后存在动作；跨年不能只有单一 action signature。任何失败都禁止 5K/10K/25K/100K。

本任务不进行五情景 replay，不推断 WP_ET，不修改冻结 YC 结果，不覆盖旧脚本或输入。
