# 130_00 SY rolling-7d forecast: terminal-yield credit ×2 (2K smoke)

## 目的

检验“训练后期动作塌缩是否来自终点产量信用过弱”。在 111_00 的 SY originIC、seed=0、滚动 7 天完美 hindcast 预报、16 组动作、年份切分和安全约束全部不变的条件下，只把实际使用的终点产量奖励系数 `reward.yield_coef` 从 `0.158` 固定改为 `0.316`（×2）。

## 严格不变项

- 站点 SYA，originIC 输入，seed=0。
- 训练年 2005–2013，验证年 2014–2023。
- 每次决策使用当前日期之后第 1–7 天的 rain/srad/tmax/tmin；不把当天天气放入未来窗口。
- 16 组动作：灌溉 `[0,15,30,45]` mm × 施氮 `[0,40,80,120]` kg/ha。
- 资源成本、stress-relief 系数、动作安全、PPO 超参数、DSSAT 输入和 native/external N 设置均不变；本轮不启用 `dssat_auto_external_n`。
- 只跑 2K smoke（1K、2K checkpoint），禁止 5K/10K/25K/50K/75K/100K 和五情景长回放。

## 实际接入要求

奖励修改必须作用于 `run_free_timing_stress_aware_ppo_dqn_smoke_032_00.StressAwareDiscreteWrapper` 实际收到的配置。不要只修改 `direct_ppo.build_env_config()`，因为该函数不承载这套 wrapper 的 reward 字典。runner 必须在进程内隔离地 patch 042 的 `load_config()`，并在 dry-run 输出 baseline/effective `yield_coef`。

## 2K gate

必须检查：10/10 验证年 daily 文件和字段齐全；动作在 16-grid；request→safe、raw→safe、safe→DSSAT mismatch=0；DAP1 后仍有动作；跨年动作 signature 不得只有 1 个；记录 action entropy、distinct action pairs、positive-action rate、mean yield、I、N、PFP_N 和 SY2017。`WP_ET` 若没有同口径 ETCP，不得推断。

## 决策

只有 2K gate 全部通过，才允许提出 5K/10K；本轮不自动进入长训练。若奖励未实际生效、dry-run 失败或发生 endpoint/provenance mismatch，立即停止并记录为 blocked。
