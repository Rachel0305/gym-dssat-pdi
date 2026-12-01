# 135_00 SY 5K/10K checkpoint 天气敏感性只读审计

## 目的

比较 SY 现有 5K 和 10K checkpoint 是否比 2K checkpoint 更能读取未来 7 天天气。不能因为 5K/10K 的产量变化就直接声称天气响应改善，必须在相同状态、相同 action mask 下做输入反事实。

## 固定条件

- 使用 126_00 已保存的 seed=0、5K 和 10K 模型，不重新训练。
- SYA / originIC / 验证年份 2014–2023。
- 保持每个年份的 SY 作物状态、DAP 和 action mask 不变。
- 只替换观测末尾的未来 7 天 28 个天气特征，不执行反事实 DSSAT 动作。

## 天气场景

对每个真实天气窗口生成：real、rain_half、rain_double、heat_minus3c、heat_plus3c、srad_half、srad_double、dry_hot_bright。扰动定义与 134_00 完全相同，超出观测空间 `[-5,5]` 时裁剪并记录裁剪比例。

## 输出和判定

- 分 checkpoint、分场景报告动作变化率、DAP>1 后变化率、变化次数、动作合法性和裁剪比例；
- 同时保留逐状态 CSV 和汇总 JSON；
- 这只是天气输入敏感性诊断，不报告产量、WP_ET 或 PFP_N 新结果；
- 不启动 25K/50K/75K/100K，也不修改既有 126 输出。

若 5K/10K 在强天气扰动下仍接近 0% 动作变化，说明训练后期没有获得天气响应；若变化率明显高于 2K，再考虑是否值得进行完整天气策略验证。
