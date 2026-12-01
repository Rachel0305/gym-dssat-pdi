# 040_17 SYA lowIC 输入版本溯源审计

## 背景

040_15/040_16 暴露出一个关键不一致：040_13 记录的 PPO ckpt25k 高产 daily 结果，无法被当前 lowIC 输入条件下的在线 DSSAT replay 复现。040_16 已确认当前 replay 中 PPO 动作确实进入 DSSAT，且 daily 输出与 `Summary.OUT` 闭合；因此下一步不是继续训练，而是审计 040_13 与当前 replay 的输入版本是否一致。

## 目标

只做输入版本和渲染模板审计，不训练、不改 DSSAT 输入、不重跑 DSSAT。

重点回答：

1. 040_13 当时渲染出的 SYA 2014/2017 输入模板，与 040_16 当前 replay 渲染模板是否一致；
2. 差异是否集中在初始土壤条件 `ICBL/SH2O/SNH4/SNO3`；
3. 040_13 高产结果是否应暂时隔离为“输入版本未闭合结果”，不能继续用于汇报或机制解释。

## 输入

- 040_13 rendered input：
  - `benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask/rendered_inputs/SYA/<year>/SYA_<year>_032_10_ckpt25000_eval/*.jinja2`
- 040_16 rendered input：
  - `benchmark_results/040_16_sya_lowIC_ppo_online_dssat_snapshot_closure_audit/rendered_inputs/SYA/<year>/SYA_<year>_040_16_online_snapshot/*.jinja2`
- 当前 lowIC 源模板：
  - `DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/SY/CNSY1201.MZX`

## 输出

- IC 逐层对比表；
- 文件哈希对比表；
- 简短中文记录；
- 明确结论：是否允许继续使用 040_13/040_14 高产 daily 结果。

## 判定规则

- 若 040_13 与 040_16 的 IC 条件不一致，且 040_16 已经证明当前动作-DSSAT链路闭合，则判定为 `B_input_version_drift_confirmed`。
- 在该分支下，040_13/040_14 结果必须标记为 quarantined，不能作为当前 lowIC 条件下的可信 PPO 结果继续汇报。
- 后续需要在固定输入版本和保存 DSSAT 原始快照的条件下重跑 PPO 评估。
