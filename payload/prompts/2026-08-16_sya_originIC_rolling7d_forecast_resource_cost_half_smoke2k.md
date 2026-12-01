# SY rolling-7d forecast resource-cost 0.5 倍 2K smoke

## 目的

127 诊断发现 forecast PPO 在 5K 向低投入策略塌缩。本轮只测试一个奖励因素：将原 reward 中 `water_cost` 和 `nitrogen_cost` 同时乘以 0.5，观察是否减少塌缩并改善产量；不改变 forecast、动作、安全或 PPO 参数。

## 固定与改变

- 固定：SYA/SY、originIC、seed=0、9 个训练年、10 个验证年、rolling 7-day perfect hindcast、28 个 forecast 特征、16 格动作、PPO linked-management。
- 唯一改变：`water_cost: 1.1 → 0.55`，`nitrogen_cost: 1.58 → 0.79`。
- 仍不启用 DSSAT 原生自动灌溉，不使用 `dssat_auto_external_n`。
- 只训练 2K，保存 1K/2K；禁止 5K/10K/25K/100K。

## 闸门

- 容器 dry-run 必须确认有效 reward 参数确实为 0.55/0.79。
- 10/10 验证年份 daily 输出齐全，forecast 列存在且季内变化，动作在声明网格内，request→safe/raw→safe mismatch=0。
- 重点比较动作熵、跨年 signature、正动作比例、产量、灌溉和 PFP_N；WP_ET 缺失时不得推算。

## 判定

- 若动作熵和跨年 signature 改善，且产量不低于当前 forecast 2K 太多，才允许下一步 5K。
- 若仍塌缩或产量继续下降，停止 reward-scale 方向，不继续堆训练步数。
