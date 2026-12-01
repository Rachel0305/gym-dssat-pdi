# YC 天气预报框架 seed2 paired 2K smoke

## 目的

复核 YC 既有 seed1 的 2K 结果，判断早期天气预报优势是否具有跨 seed 稳定性。forecast 与 matched no-forecast control 各自从零开始训练 2,000 timesteps。

## 固定项

- 站点：YCA/YC；input profile=lowIC；seed=2。
- forecast：12 维 rolling-7d actionable weather encoding；control：相同 dual-branch 架构但 12 维天气输入全为零。
- reward、动作评价、安全 mask、DSSAT 输入、16-action grid、训练/验证年份和 PPO 超参数全部保持既有迁移框架不变。
- 本轮只做 2K smoke，保留 1K/2K checkpoint；不扩展 5K，不改 reward，不改 action grid。

## 判定

- 比较 2K forecast 与 2K no-forecast 的 yield、WP_ET、PFP_N、资源量和动作多样性；
- 若 seed2 也改善，YC 可作为共享 PPO 框架下的跨 seed 天气预报成功案例；
- 若 seed2 不改善，YC 只能作为 checkpoint/seed 依赖的探索性结果。
