# 100_00 HL lowIC water-stress reward rescue, 2K smoke

目标：测试 HL 后期灌溉策略消失是否与水分胁迫 relief 信号不足有关。

唯一奖励变化是 `water_stress_relief_coef: 10.0 -> 15.0`。seed、观测、动作格、PPO 超参数、年份划分、输入根和安全规则均保持 054/078 基线不变。使用 HLA lowIC、raw observation、无天气预报、无 external-N、DSSAT 原生自动灌溉。

只运行 2K（1K/2K checkpoint），单进程、隔离输出。必须记录有效 YAML、加载模型 kwargs、逐年 daily audit、动作 signature、传输 mismatch、内存与耗时。

2K gate：10/10 年 daily 完整；off-grid、request→safe、raw→safe、safe→DSSAT mismatch 均为 0；至少 3 个非零动作对；DAP1 后存在动作；跨年不能只有单一 action signature。任何失败都禁止 5K/10K/25K/100K。

本任务不进行五情景 replay，不推断 WP_ET，不修改冻结 HL 结果，不覆盖旧脚本或输入。
