# 103_00 HL 阶段化水分胁迫奖励 2K smoke

目标：检验 HL 后期灌溉塌缩是否来自关键生育期水分反馈不足。

唯一 reward 改动：DAP45--90 内额外增加 `critical_stage_water_stress_relief_coef=10.0`；基础 `water_stress_relief_coef`、PPO、动作格、观测、输入、年份和安全规则均不变。使用 native DSSAT automatic irrigation、无 external-N、无天气预报。

只运行 2K（1K/2K checkpoint）。要求 daily、动作传输、动作格、DAP1 后动作和跨年 signature 全部审计。任何 gate 失败都禁止 5K/10K/25K/100K。WP_ET 不从 2K summary 推断。本任务不替换冻结结果。
