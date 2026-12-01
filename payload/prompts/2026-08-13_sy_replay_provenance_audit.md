# 071 SY seed1 replay provenance audit

目标：解释 070 SY seed1 checkpoint 25000、SY2014 在训练评估路径与 046_06 图形 replay 路径之间出现的终值差异。

约束：

- 只读既有 070 checkpoint；不训练、不修改 046_10、070 或冻结结果。
- 只运行 SYA/2014/checkpoint 25000 一个季节；单进程、CPU、容器 `/opt/gym_dssat_pdi/bin/python`。
- 严格保留 0.5 kg/ha endpoint 容差，不得放宽。
- 分别保存 direct evaluator 与 046_06 replay 的终值、输入 jinja/WTH 哈希、Summary.OUT/PlantGro.OUT 摘要和可见管理序列。
- 若 mismatch 仍存在，停止完整五情景 replay；不得生成或宣称 WP_ET、PFP-N、胜场或 PPO 性能结论。

判定：

1. direct evaluator 与已保存 070 2014/25K 行一致，说明 070 评估路径可复现。
2. replay snapshot 与 direct evaluator endpoint 在 0.5 kg/ha 内一致，才允许下一步恢复完整 replay。
3. 若输入哈希或 Summary.OUT/PlantGro.OUT 仍不一致，记录具体 provenance blocker，不修改旧脚本。
