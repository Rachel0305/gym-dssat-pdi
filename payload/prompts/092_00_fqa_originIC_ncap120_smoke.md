# 092_00 FQ N-cap 120 single-factor 2K smoke

在 `nifty_taussig` 容器内使用 `/opt/gym_dssat_pdi/bin/python`，对 FQA/FQ originIC 运行一次隔离的 2K MaskablePPO smoke。

## 唯一干预

仅将继承的 `action_safety.season_n_soft_limit` 从 250 改为 120 kg/ha。保持 FQ 051/046_10 的输入根、训练/验证年份、raw observation、16 动作格、reward、seed=0、native DSSAT 自动灌溉和其他安全规则不变。不修改原始输入，不使用 `dssat_auto_external_n`，不运行 25K/100K。

选择 120 kg/ha 是因为 091 formal-safety 固定动作格审计中，2016/2018/2020 的低氮候选分别为 N120/N80/N120；本 smoke 只检验 PPO 是否能在统一低氮约束下保持动作适应性，不能把固定计划结果当成 PPO 性能证明。

## 2K 闸门

- 1K/2K checkpoint 均生成，10 个验证年 daily 文件齐全；
- 请求→安全动作、动作→DSSAT 累计传输 mismatch=0；动作仍在 I[0,15,30,45]×N[0,40,80,120]；
- 季节累计 N 不超过 120 kg/ha；DAP1 后仍有正动作；
- 2K 至少 3 个非零动作对，且 10 个验证年的完整动作签名不应全部相同（跨年 distinct signature > 1）。

任一闸门失败即停止，不启动长训练；WP_ET 未由 2K evaluator 导出时不得推断。输出必须写入新的 `benchmark_results/092_00_fqa_originIC_action_grid_ncap120_smoke_smoke2k/`，不得覆盖 062 或 051。
