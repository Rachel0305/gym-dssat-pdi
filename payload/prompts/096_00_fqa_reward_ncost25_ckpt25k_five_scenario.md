# 096_00 FQ ncost=2.5 25K checkpoint and native-auto five-scenario replay

在 `nifty_taussig` 容器中使用 `/opt/gym_dssat_pdi/bin/python`，对 FQA/FQ originIC 运行一次隔离的 25K MaskablePPO 验证，并在训练完成后做完整的五情景 replay。

## 训练条件

- seed=0；训练年份 2005--2013；验证年份 2014--2023。
- raw observation、无天气预报、16 个动作组合：I=[0,15,30,45] mm，N=[0,40,80,120] kg/ha。
- 唯一 reward 干预：`nitrogen_cost=2.5`，其余 reward、安全层和 PPO 参数沿用 095。
- PPO：lr=3e-4、gamma=1、gae=1、n_steps=batch=144、n_epochs=5、ent_coef=.01、net=[64,64]。
- 总步数 25,000；只保存并评估 25K checkpoint；不得运行 50K/75K/100K。
- 禁止 `dssat_auto_external_n`、外部施氮和天气预报；DSSAT baseline 只使用原生自动灌溉 `dssat_auto`。

## 25K 验证与 provenance

- 10 个验证年 daily、动作格、raw→safe→DSSAT 传输全部审计。
- 原始输入下的 PPO replay 必须与训练 validation summary 的终点产量在 0.5 kg/ha 内一致。
- FQ 2018 原始天气的负 TMIN 符号异常只在隔离副本中修正。2018 corrected replay 不与原始 summary 的 0 产量做 endpoint 等值比较；必须单独记录原始/修正输入、WTH hash、产量差和动作是否一致。
- 修正后的 2018 只替换五情景表中的 2018 baseline/PPO；不得覆盖原始输入或旧结果。

## 五情景

对 2014--2023 生成 PPO 与四个 native-DSSAT 情景的 season summary、management events 和必要 daily 表：

1. null
2. recorded_farmer_template
3. dssat_auto（DSSAT 原生自动灌溉、N=0）
4. official_extension_expert
5. PPO（25K）

2018 四个 baseline 使用 088 corrected isolated output；其余年份使用 051_02 baseline output。禁止把 external-N 情景放入论文五情景表。

## 停止条件

- 训练、daily、输入或 endpoint 出错：停止，不重跑旧任务，不放宽容差。
- `WP_ET` 只有在五情景 season summary 真实输出后才报告；2K/训练 summary 缺失时不得推断。
- 该任务只验证 25K；即使机制闸门通过，也不得自动启动 50K/75K/100K。
