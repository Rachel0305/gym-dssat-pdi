# FQ 单因素奖励消融：早期水分压力奖励减半（2K smoke）

## 目的

诊断并缓解 FQ 在 10K 之后“DAP1 做一次动作、后期不再行动”的策略坍缩。只检验一个改动：将 `water_stress_relief_coef` 从 10.0 降为 5.0，避免早期压力缓解奖励压过后期决策。

## 固定条件

- 站点：FQ / FQA，originIC 输入，seed=1。
- 训练年份：2004–2013；验证年份：2014–2023。
- 观测：046_02 原始观测 + 当日 rain/srad/tmax/tmin 四项；不使用天气预报。
- 动作：灌溉 `[0,15,30,45]` mm × 施氮 `[0,40,80,120]` kg/ha。
- PPO、学习率、熵系数、网络结构、动作 mask、DSSAT 自动灌溉均保持 107/108 不变。
- 不使用 `dssat_auto_external_n`，不进行 25K/50K/75K/100K 训练，不进行五情景论文 replay。

## 唯一干预

`water_stress_relief_coef: 10.0 -> 5.0`。

不得同时修改氮奖励、资源成本、产量奖励、熵系数、观测归一化、动作空间或 PPO 框架。

## 执行顺序

1. 在 nifty_taussig 容器中用 `/opt/gym_dssat_pdi/bin/python` 做 py_compile 和 dry-run。
2. 确认有效 YAML 中水分压力奖励系数为 5.0，其他 PPO 和输入契约正确。
3. 单进程运行 2K，保存 1K/2K checkpoint 和每日动作审计。
4. 若出现 OOM、输入/维度错误、动作传输 mismatch 或结果目录覆盖，立即停止并记录。

## 2K 通过标准

- 10/10 验证年份 daily/字段完整；
- off-grid、request→safe、raw→safe、safe→DSSAT mismatch 均为 0；
- DAP1 后至少一半验证年份仍有有效动作；
- 记录跨年份动作签名、动作对数量、平均产量、灌溉、施氮和 PFP_N；WP_ET 不从缺失字段推断。

## 决策

- 通过：只允许另行申请 5K，不自动长训。
- 失败：停止，不进入 5K/25K/100K；比较 107/108 与本实验，判断减半奖励是否有效。
