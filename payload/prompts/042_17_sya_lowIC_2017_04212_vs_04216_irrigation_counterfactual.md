# 042_17 SYA lowIC 2017: 042_12 vs 042_16 灌溉差异反事实审计

## 背景

042_16 在 25K checkpoint 下相比 042_12/042_15 冻结候选：

- 平均产量只小幅增加；
- 平均灌溉从 225 mm 增至 240 mm；
- 2017 年产量明显改善，水分胁迫天数下降；
- 但 2019/2022/2023 等年份出现退化，整体不适合作为新的冻结候选。

因此本任务不训练、不调参、不替换冻结模型，只针对 2017 年做反事实重放，回答：

> 042_16 之所以救回 2017，到底主要来自灌溉时机/剂量变化，还是来自施氮时机变化？具体哪几个事件最关键？

## 输入

- 042_12 2017 daily replay：
  `benchmark_results/042_12_sya_lowIC_binary_timing_25k_candidate_audit/daily_outputs/SYA_2017_04036_ckpt100k_replay_daily.csv`
- 042_16 2017 25K daily：
  `benchmark_results/042_16_sya_lowIC_ternary_irrigation_binary_nitrogen_maskableppo/daily_outputs/SYA/SYA_2017_seed0_ckpt25000_daily.csv`

## 固定条件

- 不训练 PPO；
- 不改 reward；
- 不改 lowIC 输入；
- 使用 040_36/042 主线的 lowIC 环境和安全配置做固定 schedule replay；
- 所有分支只改变 2017 年固定动作 schedule。

## 反事实分支

1. `baseline_04212_full`：完整重放 042_12 的 2017 动作；
2. `candidate_04216_full`：完整重放 042_16 的 2017 动作；
3. `04216_irrigation_04212_nitrogen`：只替换为 042_16 的灌溉，施氮保持 042_12；
4. `04212_irrigation_04216_nitrogen`：只替换为 042_16 的施氮，灌溉保持 042_12；
5. `04216_without_I_DAPx`：在完整 042_16 上逐个删除某次灌溉，观察产量/胁迫损失；
6. `04216_without_N_DAPx`：在完整 042_16 上逐个删除某次施氮，作为施氮贡献对照。

## 判读方式

- 如果 `04216_irrigation_04212_nitrogen` 接近完整 042_16，说明改善主要来自灌溉；
- 如果 `04212_irrigation_04216_nitrogen` 接近完整 042_16，说明改善主要来自施氮；
- 如果删除某次灌溉后产量大降/水分胁迫增加，则该灌溉事件是关键事件；
- 如果删除某次施氮后产量大降/氮胁迫增加，则该施氮事件是关键事件。

## 输出

- `docs/042_17_sya_lowIC_2017_04212_vs_04216_irrigation_counterfactual_record.md`
- `benchmark_results/042_17_sya_lowIC_2017_04212_vs_04216_irrigation_counterfactual/tables/`
- `benchmark_results/042_17_sya_lowIC_2017_04212_vs_04216_irrigation_counterfactual/daily_outputs/`
- `benchmark_results/042_17_sya_lowIC_2017_04212_vs_04216_irrigation_counterfactual/snapshots/`

