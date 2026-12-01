# 004_11：YC seed 5 固定模型的 mask sensitivity

## 目标

基于 004_05 的固定 seed 5、100K checkpoint，对 2014–2023 十个验证年做 evaluation-only mask 反事实，判断 early / mid irrigation caps 如何改变完整季节的动作序列、用水、施氮和作物结果。

## 固定实验版本

- A `canonical`：引用 004_05 / 004_07_02 已有正式评估结果，不重复运行。
- B `no_early`：仅移除 DAP≤30、累计灌溉≤75 mm 上限。
- C `no_mid`：仅移除 DAP≤60、累计灌溉≤150 mm 上限。
- D `no_early_mid`：同时移除上述两个上限。

移除仅指让对应上限不再屏蔽动作；不得顺带更改任何其他约束。所有版本均保留 I/N 7 日间隔、季节 I 240 mm、季节 N 250 kg/ha、DAP 窗口、每日动作剂量范围、DAP≤90 的累计 I≤195 mm late reserve、16 个联合动作、observation、reward、DSSAT、checkpoint 和 2014–2023 weather。

## 硬约束

- 禁止训练、fine-tuning、更新 checkpoint、改 reward、改配置文件、改 wrapper 源码或 DSSAT 输入。
- 固定使用 `results/yc_random_weather_ppo/004_05/training/random_weather/ppo_seed_5/models/checkpoint_100000.zip`。每个 variant-year 必须从 episode 起点完整串行重放，轨迹变化后不得沿用 canonical 后续动作。
- A 版复用已有正式 seed 5 逐年端点、004_09 action trace 和 004_07_02 Summary.OUT / ETCP 结果。
- B/C/D 每版先对 2019 跑一个完整季节 smoke。检查 mask 仅按对应 cap 变化、模型及输入哈希匹配、动作是 mask 合法动作、季节预算/剂量/间隔/late reserve 未违反、Summary.OUT 和 MgmtEvent.OUT 与 episode 输出闭合、RSS<2048 MiB。通过后将 2019 smoke 作为正式年份结果复用，再串行执行其余年份。任何关键门槛失败就停止剩余季节并保留失败证据。
- 每次仅加载一个 CPU 模型、一个 DSSAT 环境，environment cache=1；每 10 步采样进程树 RSS，达到 2048 MiB 立即停止。不可并行执行。
- 不覆盖现有研究文件。只新增本任务 prompt、脚本、结果目录和中文报告。不 commit、不 push。

## 逐步记录

每个 B/C/D 决策保存 seed、year、timestep、DAP、原始 observation、raw policy argmax 和概率、当步 mask、合法动作数、最终动作及 I/N 剂量、决策前累计 I/N、reward、DAP occurrence。标注 raw argmax 是被早期 cap、中期 cap、其他既有规则屏蔽，还是合法。保留全部逐日动作，另导出每个年度正剂量 I/N 的 DAP 与剂量清单。

需用 variant-specific 独立运行进程暂时覆盖 cap 常量；不得修改配置或源文件。canonical 原始行为必须可复现地由既有 004_09 action trace 和 checkpoint hash 对齐。

## 指标

每年、每个 variant 报告 yield、总灌溉、总 N、PFP_N、ETCP、WP_ET、common reward、canonical reward、I/N 施用事件数、非零管理日数、动作签名。common reward 采用 004_07_02 口径 `0.158×yield − 1.1×irrigation − 1.58×N`；canonical reward 单列，不与 common reward 混用。PFP_N 与 WP_ET 使用项目 Summary.OUT 指标 helper；Summary.OUT / ETCP 缺失或闭合失败则记为 unavailable，不推算。

报告 B/C/D 相对 A 的逐年差值，并总结：是否增加灌溉、是否改变 N 总量/时序、额外水投入带来的产量变化、效率与 reward 变化、跨年 schedule 是否分化。区分相关的固定模型反事实与“若用新 mask 重新训练”的未知结果。

## 输出

- 脚本：`src/run_004_11_yc_seed5_mask_sensitivity.py`
- 结果：`results/yc_random_weather_ppo/004_11_seed5_mask_sensitivity/`
- 报告：`docs/yc_random_weather_004_11_seed5_mask_sensitivity.md`
- 结果目录至少含 `annual_metrics_A_B_C_D.csv`、`variant_differences_vs_A.csv`、`variant_differences_vs_A_refined.csv`、`decision_trace_BCD.csv`、规则归因后的 `decision_trace_BCD_rule_attributed.csv`、`blocked_raw_argmax_rule_summary.csv`、`action_events_BCD.csv`、smoke/formal manifests、provenance、logs 和逐年对比图。

## 结论格式

明确回答：

```text
early_mid_caps_change_irrigation = YES / NO / MIXED / INSUFFICIENT
early_mid_caps_change_nitrogen = YES / NO / MIXED / INSUFFICIENT
additional_irrigation_yield_return = ...
efficiency_response = ...
seed5_mask_counterfactual_verdict = caps appear beneficial / caps may constrain useful response / mixed / insufficient
next_step = retain current mask / targeted mask redesign study / retrain smoke candidate / no change yet
```

不得把固定 checkpoint 的 mask 反事实当作新 mask 下训练策略的最终证据，也不得据此直接改 canonical mask。
