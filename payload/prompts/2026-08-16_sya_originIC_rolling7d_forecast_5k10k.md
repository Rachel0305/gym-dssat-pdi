# SY rolling-7d forecast 5K/10K 验证

## 目的

125 对照显示 rolling-7d forecast PPO 在 2K 时已经改变约 9.9% 的对齐动作，但平均产量和 PFP_N 低于无 forecast 基线。本轮只检验增加训练步数能否改善这一情况。

## 固定条件

- SYA/SY、originIC、seed=0；训练年 2005--2013，验证年 2014--2023。
- 每个决策日追加 date+1 到 date+7 的逐日 rain/srad/tmax/tmin perfect hindcast；不把当天天气放进 future window。
- 继承 046_02 的 raw observation、奖励、安全逻辑和 16 格动作；PPO linked-management（`IRRIG=L, FERTI=L`）。
- 不启用 DSSAT 原生自动灌溉，不使用 `dssat_auto_external_n`。
- 从头训练到 10,000 steps，保存并检查 2K、5K、10K checkpoint；不是继续跑 25K 或 100K。

## 2K 前置闸门

已有 111 的 2K forecast smoke 通过：10/10 验证年份、forecast 列齐全且变化、动作网格合法、DAP1 后有动作。若新的 126 preflight 或运行中出现输入/动作/传输问题，立即停止，不进入更长训练。

## 检查内容

- 每个 checkpoint 的 10 年产量、灌溉、总氮、PFP_N；WP_ET 若源汇总未提供则标记 unavailable。
- 动作签名数量、DAP1 后动作比例、跨年动作差异、forecast 列是否季内变化。
- off-grid、request→safe、raw→safe、safe→DSSAT mismatch 和 OOM。

## 停止与判定

- 禁止 25K/50K/75K/100K 和五情景正式 replay。
- 只有 5K/10K 同时通过动作与传输闸门，且产量/PFP_N 不再明显低于无 forecast 2K，才考虑下一步独立 seed 或更长验证。
- 如果 10K 仍动作变化但性能落后，则结论为“forecast 可改变行为，但当前奖励/训练框架未把天气信号稳定转化为收益”，不冻结 forecast 版本。
