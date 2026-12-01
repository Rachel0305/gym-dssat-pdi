# 040_38 SYA lowIC 040_36 checkpoint100k 验证年份五情景指标柱状图

## 目的

040_36 的措施已经通过人工检查，整体比前几轮更合理。本任务不训练、不换 checkpoint，只整理 2014–2023 验证年份中 PPO 与四个基线情景的指标表现。

导师当前判断方式不是要求 PPO 在产量、WP_ET、PFP_N 每个单项都超过四情景最高值，而是把五个情景都画出来，看 PPO 是否在产量和水氮利用效率之间处于总体较优位置。

## 数据来源

- PPO 候选：040_36 checkpoint100000。
- PPO 日程来源：`benchmark_results/040_36_sya_lowIC_ppo_late_irrigation_reserve_mask/evaluation/040_36_checkpoint_validation_summary.csv`
- 四基线：`benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_baseline_summary.csv`
  - null
  - recorded_farmer_template
  - dssat_auto
  - official_extension_expert

## 关键处理

040_36 validation daily CSV 不直接包含 DSSAT Summary.OUT 的 ETCP，因此无法直接计算 PPO 的 WP_ET。本任务需要对 PPO checkpoint100000 的 daily 动作序列做一次固定日程 DSSAT 重放：

- 不训练；
- 不重新选择策略；
- 只按 040_36 已输出的 PPO 动作序列逐年重放；
- 保存 DSSAT snapshot；
- 从 Summary.OUT 中提取 ETCP、WP_ET、PFP_N。

## 输出图

1. 五情景三指标柱状图：
   - 产量
   - WP_ET
   - PFP_N
2. 五情景资源投入柱状图：
   - 总灌溉
   - 总施氮

## 解释边界

- 本任务不修改 PPO 结果，只补齐 PPO 的 ETCP/WP_ET 指标并画图。
- recorded farmer 使用 040_21 中的 `recorded_farmer_template`，不是逐年真实 recorded 管理；图中保留这个标签，避免误读。
- PFP_N 在 N=0 时保持 NA，不用 0 代替。
