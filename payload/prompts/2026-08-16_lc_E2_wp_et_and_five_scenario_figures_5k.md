# LC-E2 5K WP_ET replay 与五情景查验图

## 目的

对已经完成的 LC-E2 dual-branch weather-reader 5K seed0 checkpoint 做只读回放，补齐 ETCP/WP_ET，并复用旧版五情景图样式检查策略行为。不重新训练，不修改 reward、动作空间、动作评价和原始实验结果。

## 固定输入

- 站点：LCA / LC。
- 输入：lowIC，验证年份 2014–2023。
- 策略：`156LC_lca_lowIC_dual_branch_weather_reader_5k_seed0`，seed0，checkpoint 5000。
- 天气：历史 WTH 作为 perfect rolling-7d hindcast；不把结果解释成真实预报误差验证。
- 四个基线：`053_02_lca_lowIC_four_baselines_static_level1` 中的 Null、Recorded template、DSSAT native automatic irrigation、Official expert；不纳入 external-N exploratory row。

## 回放要求

1. 逐年串行回放 10 个验证年，避免内存和容器竞争。
2. 保存紧凑 DSSAT snapshot、逐年动作序列、ETCP、WP_ET、PFP-N。
3. 与原始 156LC daily CSV 核对产量、灌溉、施氮和动作序列；不一致则停止汇总。
4. 生成逐年五情景日过程图、逐年管理量柱状图、逐年产量/WP_ET/PFP-N 柱状图，以及 2014–2023 汇总柱状图。

## 口径

- `WP_ET = grain_yield / (10 × ETCP)`，ETCP 单位为 mm。
- 实际施氮为 0 的情景，PFP-N 保持 N/A，不填 0。
- 只报告“逐年胜出次数、均值和资源量”，不写成 LC-E2 全面优于所有基线。

