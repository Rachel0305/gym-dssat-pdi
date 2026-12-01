# SY E2 天气预报版五情景策略查验图

- PPO policy: SY E2 dual-branch weather reader, seed0, 5K checkpoint.
- PPO/WP_ET/PFP-N 来源：`151E2N_wp_et_5k_replay/replays/e2_s0`，已完成 ETCP replay。
- 四个基线：Null、Recorded template、DSSAT native automatic irrigation、Official expert。未纳入 external-N exploratory row。
- 验证年份：2014–2023；每年一个五情景日过程图。
- E2 seed0 跨验证年份的不同 action sequence 数：`9`；固定 checkpoint 下策略是确定性的，但输入天气/状态不同会产生不同的逐年动作序列。
- WP_ET 定义：`grain yield / (10 × ETCP)`；PFP-N 在实际施氮为 0 的情景中保持 N/A。

## 图件

- `figures/155E2_syYYYY_five_scenario_daily.png`: 逐年五情景天气、土壤水、胁迫、动作、产量轨迹与累计奖励。
- `figures/155E2_five_scenario_management.png`: 逐年总灌溉/施氮柱状图，复用旧 046_05 样式。
- `figures/155E2_five_scenario_metrics.png`: 逐年产量、WP_ET、PFP-N 柱状图，复用旧 046_05 样式。
- `figures/155E2_total_irrigation_nitrogen_bar.png`: 2014–2023 累计资源量。
- `figures/155E2_mean_yield_efficiency_bar.png`: 2014–2023 平均产量与效率。

## 解释边界

这些图用于查验策略是否随年度状态、天气和胁迫变化而调整，不把某一年或某一指标的领先写成全面优于四基线。历史 WTH perfect hindcast 只说明框架可读到未来天气摘要，不等同于真实预报误差评估。
