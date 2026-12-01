# 108_00 FQ current-weather observation 5K/10K validation and corrected-2018 replay

107_00 的 seed=1 2K smoke 通过了本任务预注册机制 gate，因此继续同一单因素分支：不改变 reward、动作格、PPO 参数、训练/验证年份或随机种子，只训练到 10K，并保存 5K 与 10K checkpoint。

验证与 replay 规则：

- 对 5K、10K 分别检查 10 个验证年、动作格、DAP1 后动作、raw→safe、safe→DSSAT 传递和跨年 action signature。
- 对每个 checkpoint 做完整五情景 replay：`null`、`recorded_farmer_template`、DSSAT 原生 `dssat_auto`、`official_extension_expert`、PPO；不含 `dssat_auto_external_n`。
- 2014--2017、2019--2023 使用原输入做 endpoint oracle；2018 另外使用 `088_00` 修正输入做 provenance replay，不把原始 2018 的 0 产量和修正 2018 混成同一结果。
- 只追加当日 rain/srad/tmax/tmin；不加入 future forecast，不声称解决天气预报问题。
- 不启动 25K、50K、75K、100K，也不根据单一指标冻结正式论文 PPO。分别报告 yield、WP_ET、PFP_N、灌溉/N、逐年胜场和 action signature。

若 endpoint mismatch、输入 provenance 或五情景文件不完整，立即停止并记录，不放宽容差、不用替代解释器、不重跑旧 checkpoint。
