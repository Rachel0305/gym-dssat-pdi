# 088_00 FQ2018 输入质量诊断与隔离修正

## 目标

核查并修正 FQ 2018 年共同的 DSSAT 气象输入异常。该任务不训练 PPO，不改变原始 `.WTH/.MZX/.SOL/.CUL`，不覆盖既有结果。

## 已知问题与假设

- 原 `CNFQ1801.WTH` 在玉米生长季出现 `TMAX=30--37°C` 同时 `TMIN=-18--29°C` 的不可能组合。
- `my_data/T2.xls` 的 FQA2018 原始记录保留相同负号；日平均温度与 `TMAX`、`abs(TMIN)` 基本一致，故本轮只将满足条件的异常 `TMIN` 改为绝对值。
- 修正条件：目标文件为 2018 年，DOY 120--300，`TMIN<0` 且 `TMAX>15°C`；其他天气值不改。

## 执行顺序

1. 记录原始文件 SHA256、异常行、修正规则和输入副本路径。
2. 在 `benchmark_results/088_00_fq2018_input_quality_correction/corrected_input/FQ/` 创建隔离副本，只修改 `CNFQ1801.WTH`。
3. 容器 `nifty_taussig` 内使用 `/opt/gym_dssat_pdi/bin/python` 做 dry-run。
4. 仅运行 FQA2018 的四个原生 DSSAT 情景：`null`、`recorded_farmer_template`、`dssat_auto`、`official_extension_expert`。
5. 对照既有 `051_02` FQ2018 快照，比较 `HWAM`、`HDAT`、`ETCP`、灌溉和氮肥；检查 `WARNING.OUT` 是否仍有 `slowed grain filling`。
6. 只有四情景均完成且共同异常消失，才允许下一步将同一隔离天气用于既有 PPO checkpoint 的 FQ2018 replay；本任务不启动 PPO 训练、不跑 100K。

## 判定

- 修正成功：`TMIN` 异常行全部可追溯，四情景均有有效收获，且不再出现 2018 共享的零产量/`slowed grain filling` 端点。
- 修正失败：仍有异常、DSSAT 运行失败、或端点未恢复。此时停止，不通过修改奖励函数或删除 2018 来掩盖问题。

