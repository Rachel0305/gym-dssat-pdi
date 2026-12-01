# 105_00 FQ checkpoint-only selection

只读复用 098 的 seed=0、`nitrogen_cost=2.5`、2K/5K/10K 五情景 replay，以及 089 的修正2018/native-auto十年口径；不训练、不修改输入、不运行 DSSAT。

选择规则预先固定为：在候选 checkpoint 中选择最早满足“修正/native五情景平均产量不低于官方专家均值，且 WP_ET 不低于官方专家均值”的 checkpoint；同时单独报告 PFP_N、逐年胜场、动作 signature 和 seed=1 gate。若跨 seed 未通过，结果只能作为探索性 checkpoint，不能冻结为正式 PPO 结果。
