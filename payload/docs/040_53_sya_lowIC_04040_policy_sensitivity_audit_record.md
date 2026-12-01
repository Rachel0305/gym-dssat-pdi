# 040_53_sya_lowIC_04040_policy_sensitivity_audit

## 结论先说

- 分支：`no_deterministic_action_sensitivity_detected`。
- 本任务没有训练模型，也没有重跑 DSSAT 反事实季节；只是检查冻结 PPO 在同一 action mask 下对观测扰动的动作响应。

## 固定对象

- 模型：`benchmark_results/040_40_sya_lowIC_ppo_yield_guardrail_v3/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt100000.zip`
- 年份：`2014–2023`
- 关键 DAP：`[1, 8, 31, 38, 43, 50, 61, 91]`
- 已解析扰动维度：`{'cumsumfert': 0, 'dap': 1, 'dtt': 2, 'ep': 3, 'istage': 5, 'nstres': 6, 'rtdep': 7, 'srad': 8, 'sw': 9}`

## 按扰动类型汇总

| scenario | n_states | n_changed | change_rate | n_irrigation_action | n_n_action |
| --- | --- | --- | --- | --- | --- |
| high_nstres | 90 | 0 | 0.0 | 60 | 4 |
| high_srad | 90 | 0 | 0.0 | 60 | 4 |
| high_sw | 90 | 0 | 0.0 | 60 | 4 |
| low_srad | 90 | 0 | 0.0 | 60 | 4 |
| low_sw | 90 | 0 | 0.0 | 60 | 4 |

## 按 DAP 与扰动类型汇总

| dap | scenario | n_states | n_changed | change_rate |
| --- | --- | --- | --- | --- |
| 1 | high_nstres | 20 | 0 | 0.0 |
| 1 | high_srad | 20 | 0 | 0.0 |
| 1 | high_sw | 20 | 0 | 0.0 |
| 1 | low_srad | 20 | 0 | 0.0 |
| 1 | low_sw | 20 | 0 | 0.0 |
| 8 | high_nstres | 10 | 0 | 0.0 |
| 8 | high_srad | 10 | 0 | 0.0 |
| 8 | high_sw | 10 | 0 | 0.0 |
| 8 | low_srad | 10 | 0 | 0.0 |
| 8 | low_sw | 10 | 0 | 0.0 |
| 31 | high_nstres | 10 | 0 | 0.0 |
| 31 | high_srad | 10 | 0 | 0.0 |
| 31 | high_sw | 10 | 0 | 0.0 |
| 31 | low_srad | 10 | 0 | 0.0 |
| 31 | low_sw | 10 | 0 | 0.0 |
| 38 | high_nstres | 10 | 0 | 0.0 |
| 38 | high_srad | 10 | 0 | 0.0 |
| 38 | high_sw | 10 | 0 | 0.0 |
| 38 | low_srad | 10 | 0 | 0.0 |
| 38 | low_sw | 10 | 0 | 0.0 |
| 43 | high_nstres | 10 | 0 | 0.0 |
| 43 | high_srad | 10 | 0 | 0.0 |
| 43 | high_sw | 10 | 0 | 0.0 |
| 43 | low_srad | 10 | 0 | 0.0 |
| 43 | low_sw | 10 | 0 | 0.0 |
| 50 | high_nstres | 10 | 0 | 0.0 |
| 50 | high_srad | 10 | 0 | 0.0 |
| 50 | high_sw | 10 | 0 | 0.0 |
| 50 | low_srad | 10 | 0 | 0.0 |
| 50 | low_sw | 10 | 0 | 0.0 |
| 61 | high_nstres | 10 | 0 | 0.0 |
| 61 | high_srad | 10 | 0 | 0.0 |
| 61 | high_sw | 10 | 0 | 0.0 |
| 61 | low_srad | 10 | 0 | 0.0 |
| 61 | low_sw | 10 | 0 | 0.0 |
| 91 | high_nstres | 10 | 0 | 0.0 |
| 91 | high_srad | 10 | 0 | 0.0 |
| 91 | high_sw | 10 | 0 | 0.0 |
| 91 | low_srad | 10 | 0 | 0.0 |
| 91 | low_sw | 10 | 0 | 0.0 |

## 输出文件

- 详细表：`benchmark_results/040_53_sya_lowIC_04040_policy_sensitivity_audit/tables/040_53_policy_sensitivity_detail.csv`
- 扰动汇总：`benchmark_results/040_53_sya_lowIC_04040_policy_sensitivity_audit/tables/040_53_policy_sensitivity_by_scenario.csv`
- DAP 汇总：`benchmark_results/040_53_sya_lowIC_04040_policy_sensitivity_audit/tables/040_53_policy_sensitivity_by_dap.csv`

## 边界

- 这些扰动是局部 observation perturbation，不等同于真实 DSSAT 物理反事实。
- 如果动作不变，只能说明当前 checkpoint 对这些已解析维度的 deterministic action 局部敏感性不足；不能说明 DSSAT 不重要。
- 如果动作改变，仍需后续真实季节回放验证这些改变是否提高产量或资源效率。
