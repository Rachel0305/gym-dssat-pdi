# 132_00 SY rolling-7d forecast: entropy coefficient 0.02 (2K smoke)

## 目的

检验提高 PPO 熵系数是否能减轻训练后期动作塌缩。以 111_00 为基线，只把实际 PPO 参数 `ent_coef` 从 `0.01` 改为 `0.02`；奖励、资源成本、动作安全、输入、年份切分和滚动 7 天观测全部不变。

## 固定内容

- SYA、originIC、seed=0；训练年 2005–2013，验证年 2014–2023；
- 每个决策使用当前日期之后第 1–7 天的 rain/srad/tmax/tmin；
- 16 组动作：灌溉 `[0,15,30,45]` mm × 施氮 `[0,40,80,120]` kg/ha；
- 终点产量奖励系数保持 111 基线，不采用 130 的 `yield_coef×2`；不启用 `dssat_auto_external_n`；
- 只跑 2K smoke（1K、2K checkpoint），禁止 5K/10K/25K/50K/75K/100K 和五情景 replay。

## 有效参数接入

runner 必须在进程内 patch 042 的 `load_config()`，使 `base03222.load_config()` 和实际 MaskablePPO 构造收到 `ppo.ent_coef=0.02`。dry-run 必须输出 baseline/effective `ent_coef` 和 baseline/effective `reward.yield_coef`，证明奖励没有被改动。

## 严格 2K 判断

记录 10 年 daily/forecast 字段、16-grid、request→safe/raw→safe/safe→DSSAT mismatch、动作熵、positive-action rate 和跨年正动作 signature。基础文件 gate 通过不等于策略成功；若 10 个年份仍只有 1 个正动作 signature，则严格非塌缩 gate 失败，不得进入长训练。

## 决策边界

只有严格非塌缩 gate 通过，才提出后续 5K；本轮不自动长训。`WP_ET` 没有同口径 ETCP 时不推断。
