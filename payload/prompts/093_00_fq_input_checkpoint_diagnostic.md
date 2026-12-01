# 093_00 FQ 输入链路与 checkpoint 塌缩诊断

请在 `nifty_taussig` 容器内使用 `/opt/gym_dssat_pdi/bin/python` 完成一次隔离、只读诊断。不得训练 PPO，不得修改 051/062/092 输出，不得运行 `dssat_auto_external_n`，不得启用天气预报。

## A. 2018 输入链路对照回放

使用已有 FQ seed=0 的 051 checkpoint（25K、50K、75K、100K），将同一个 PPO 模型分别在：

1. 原始 `multisite_new_cultivar_inputs_013`；
2. 088 隔离修正天气副本 `corrected_input`；

只回放 2018。记录每个 checkpoint 的最终产量、灌溉/施氮总量、动作序列、DSSAT 快照和输入来源。两种输入必须使用不同隔离输出目录，不能覆盖原结果。

## B. 既有 checkpoint 塌缩审计

只读分析 051 已保存的 25K/50K/75K/100K、10 个验证年份 daily CSV，计算每个 checkpoint 的：

- 跨年完整动作签名数量；
- 正动作对数量和动作熵（bit）；
- 灌溉/施氮总量、DAP1 后正动作比例；
- 逐年动作签名。

## 判定

- 输入对照必须完成 8 次回放且 raw/corrected 来源可追溯；
- 若 corrected 2018 将产量从 0 恢复且动作链路无 mismatch，判定 2018 主要是输入问题；
- 若任一 checkpoint 的跨年签名数 >1 且动作传输无问题，才允许后续考虑早期 checkpoint replay；
- 若所有 checkpoint 均为单一签名，则停止继续调 FQ PPO，保留“固定 DSSAT 计划有低氮可行性，但当前 PPO 跨年策略塌缩”的结论。

输出必须写入 `benchmark_results/093_00_fq_input_checkpoint_diagnostic/`，并生成独立 Markdown 记录。WP_ET 若未由本诊断直接计算，不得推断。
