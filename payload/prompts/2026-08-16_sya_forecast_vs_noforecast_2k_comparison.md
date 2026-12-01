# SY 2K：rolling-7d forecast 与无 forecast 对照审计

## 目的

在不重复训练的前提下，对比已经完成的两套 seed=0、2K checkpoint：

1. 无未来天气输入：`046_10_sya_originIC_expanded_action_maskableppo_smoke2k`；
2. 每次决策追加未来 7 天逐日天气：`111_00_sya_originIC_rolling7d_perfect_forecast_smoke2k_smoke2k`。

两套模型都使用 SYA/SY、originIC、相同训练/验证年份、相同 16 格动作和相同 PPO linked-management。DSSAT 原生自动灌溉不启用，不使用 `dssat_auto_external_n`。

## 审计内容

- 只读取两套 checkpoint=2000 的验证汇总和逐日 CSV，不进行训练或 DSSAT 重跑。
- 对每个验证年份比较季末产量、灌溉总量、总氮、PFP_N；若源文件没有 ET/WP_ET 字段，标记为 unavailable，禁止从 summary 猜测。
- 对齐 DAP，比较安全动作序列、2017 年动作序列、跨年份动作签名数和动作变化率。
- 核查 forecast 模型的 28 个 forecast 列是否存在且季内变化；核查两套模型动作是否仍在 I=[0,15,30,45]、N=[0,40,80,120] 网格上。

## 结论闸门

- 该审计不是新的 PPO 性能声明；它只能说明 forecast 2K 相对 no-forecast 2K 是否产生不同管理行为以及指标差异。
- 不能把 2K 小样本优势写成稳定优势；只有在动作响应、传输和指标均通过后，才允许下一步考虑 5K/10K。
- 若 forecast 2K 在 2017 仍与 no-forecast 完全相同，则说明当前 forecast 特征尚未转化为 PPO 动作信号。
