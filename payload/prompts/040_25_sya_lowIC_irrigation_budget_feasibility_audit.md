# 040_25 SYA lowIC 灌溉预算可行性审计任务书

## 这一步要回答的问题

040_24 已经把 PPO 的早期灌水约束修掉了：水不再全部集中到 DAP1–38，而是能保留一部分到 DAP61–90。但产量仍明显低于 official expert。

因此本任务只回答一个机制问题：

> 040_24 PPO 产量低，主要是因为时机仍然不合理，还是因为当前 150–160 mm 的灌溉总预算本身太低？

## 固定边界

- 不训练 PPO/DQN。
- 不改 PPO 网络。
- 不改施氮。
- 不改奖励函数。
- 只把 040_24 checkpoint 100000 的确定性动作序列作为基础，额外在中后期补水。
- 输入源固定为：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/`
- 比较年份固定为：SYA 验证年 2014–2023。

## 预注册水量分支

由于灌溉动作档位是 15/30/45 mm，不能精确补到 200 或 266，因此使用可执行档位近似：

- `original_150`：040_24 原始 PPO 动作重放，总灌溉约 150 mm
- `plus45_to_195`：在 DAP82 补 45 mm，总灌溉约 195 mm
- `plus90_to_240`：在 DAP82、DAP89 各补 45 mm，总灌溉约 240 mm
- `plus120_to_270`：在 DAP82、DAP89、DAP96 各补 40/45 mm 中可执行的 45 mm，总灌溉约 270 mm，用来近似 official expert 的 266 mm 水量

所有补水均发生在 DAP60 以后，目的是专门检验“中后期水量是否不足”。

## 判读方式

- 如果水量增加后 2014、2015、2017、2020 产量明显恢复，说明旧 PPO 的主要问题是灌溉总预算不足或后期水不足。
- 如果水量增加后产量仍不恢复，说明问题不只是水量，还可能是更早期的生长轨迹、施氮时机或 reward 学习信号。
- 本任务不把任何补水分支当作新 PPO 训练结果，只是机制审计。

## 输出

- `benchmark_results/040_25_sya_lowIC_irrigation_budget_feasibility_audit/tables/040_25_counterfactual_summary.csv`
- `benchmark_results/040_25_sya_lowIC_irrigation_budget_feasibility_audit/tables/040_25_counterfactual_daily.csv`
- `benchmark_results/040_25_sya_lowIC_irrigation_budget_feasibility_audit/snapshots/`
- `docs/040_25_sya_lowIC_irrigation_budget_feasibility_audit_record.md`

