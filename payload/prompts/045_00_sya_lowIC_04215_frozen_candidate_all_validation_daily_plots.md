# 045_00 SYA lowIC 042_15 冻结候选全年验证五情景日过程图

## 目的

把 SYA/SY 站点当前阶段性最好候选策略整理成可汇报材料。

本任务只做结果整理，不训练、不改 reward、不改 DSSAT 输入、不重新选择 checkpoint。

## 冻结候选

- 站点：SYA / SY
- 输入：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 策略：binary-timing MaskablePPO
- 来源：`042_11_sya_lowIC_binary_timing_training_length_curve`
- checkpoint：25,000
- 定性来源：`042_15_sya_lowIC_binary_timing_flow_freeze_record.md`

## 验证年份

2014--2023 全部验证年份：

```text
2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023
```

## 输出

每一年输出一张五情景日过程图，情景包括：

1. null
2. recorded farmer
3. DSSAT auto
4. official extension expert
5. binary-timing PPO 042_11 ckpt25k

每张图包含：

- 降雨、最高/最低气温；
- 土壤水分；
- 水分胁迫指数 WSPD；
- 氮胁迫指数 NSTD；
- 灌溉事件；
- 施肥事件；
- grain yield 与 biomass 轨迹；
- 统一口径累计 reward。

同时输出：

- 全年日值表；
- 五情景终值总结表；
- PPO 管理事件表；
- 失败记录；
- 中文记录文档。

## 纪律

- 不改旧的 042 系列脚本；
- 不重跑训练；
- 不事后挑 checkpoint；
- 只复用 042_11 的 25K checkpoint；
- 如果某一年缺少四基线或 PPO daily CSV，记录失败，不现场补数据。

