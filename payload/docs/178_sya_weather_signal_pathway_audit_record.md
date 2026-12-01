# Task 178：SYA 天气信号通路审计记录

> 只读 inference audit；没有训练 PPO，也没有修改 task 177 的模型或输出。

> 本文件对应第一次 DAP 对齐版本，因同一 DAP 存在重复逐日行而被纠正版本取代；不得作为最终诊断。请使用 `docs/178_sya_weather_signal_pathway_audit_corrected_record.md` 和 `benchmark_results/178_sya_weather_signal_pathway_audit_corrected/`。

- checkpoint：`[1000, 2000]`；情景数：`6`；物理 gate：`True`。
- diagnosis：`weather_dependent_mask_or_state_path_requires_inspection`。
- rain 通道实际差异行数：`142`。
- 与 original 相比的 mask 差异行数：`10`。
- 固定 mask 下 rain swap 引起的 action 改变次数：`0`。
- 实际情景 action 与 original 的改变次数：`10`。

## 输出

- `benchmark_results/178_sya_weather_signal_pathway_audit/178_result.json`
- `benchmark_results/178_sya_weather_signal_pathway_audit/evaluation/178_stepwise_weather_signal_audit.csv`
- `benchmark_results/178_sya_weather_signal_pathway_audit/evaluation/178_pathway_summary.csv`
