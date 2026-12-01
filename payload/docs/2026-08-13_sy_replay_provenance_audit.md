# 071 SY seed1 replay provenance audit

## Actual result

The audit was run inside `nifty_taussig` with the project interpreter and no
training. For SYA/2014/checkpoint 25K:

- saved training endpoint: `10803.2568359375 kg/ha`
- 032/070 direct evaluator endpoint: `10803.2568359375 kg/ha`
- legacy 046_06 replay endpoint: `10901.0 kg/ha`
- saved-to-direct difference: `0.0 kg/ha` (pass)
- direct-to-legacy-replay difference: `97.7431640625 kg/ha` (fail)

The mismatch is therefore not checkpoint instability. Code inspection found
that the legacy replay imports the 042_10/040_36 wrapper (240-mm seasonal cap,
late-irrigation reserve mask, and SWFAC guardrail), whereas the saved/direct
evaluation uses the 032_22 raw 16-action wrapper (160-mm cap). The legacy
replay is consequently prohibited from producing paper metrics.

本记录对应 `071_00_sya_seed1_replay_provenance_audit`。仅审计已有 SY seed1 checkpoint 25000 在 SY2014 的两条评估路径：

1. 复用 032/070 的 direct evaluator 路径；
2. 复用 046_06 的 PPO snapshot/replay 路径。

审计只运行一个站点、一个年份、一个 checkpoint，不训练，不修改 046_10、070 或冻结结果。endpoint 容差固定为 0.5 kg/ha。只有 saved→direct 和 direct→replay 都通过，才允许恢复完整五情景 replay。

结果写入：`benchmark_results/071_00_sya_seed1_replay_provenance_audit/071_00_result.json`。
