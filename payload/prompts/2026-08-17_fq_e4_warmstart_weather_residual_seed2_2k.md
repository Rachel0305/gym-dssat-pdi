# FQ E4 seed2：warm-start + weather residual paired 2K smoke

在 FQ seed2 上复现 E4。forecast 与 no-forecast control 均从同一份 seed2 no-forecast checkpoint 2000 warm-start，继续适配 2000 timesteps。奖励函数、动作评价、安全 mask、DSSAT 输入、16-action grid 和年份切分保持不变；仅 forecast arm 接入既有 12 维 rolling-7d actionable weather encoding。

本轮是最后一次低成本稳定性检查：不做 5K，不改 reward，不改 action grid，不改站点输入，不做跨站点迁移。比较 yield、WP_ET、PFP_N、灌溉/施氮总量和动作序列多样性；若 forecast 仍不优于配对 no-forecast，则冻结 FQ 天气预报方向。
