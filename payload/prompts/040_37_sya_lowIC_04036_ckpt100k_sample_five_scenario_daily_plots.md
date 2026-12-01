# 040_37 SYA lowIC 040_36 checkpoint100k 代表年份五情景日过程图

## 目的

040_36 加入了宽泛的晚期灌溉保留 mask：DAP90 前最多使用 195mm，至少给 DAP91+ 保留 45mm。该任务已完成 100k 训练并在验证年输出 daily CSV。

本任务不训练、不改策略、不改 checkpoint，只把 040_36 的代表年份画成和前面一致的五情景日过程图，用于人工检查措施是否更合理。

## 绘图年份

- 2014：040_33/040_35 中发现晚期水分胁迫，040_35 反事实中 DAP96 补水有小幅改善。
- 2017：040_33/040_35 中最关键的失败年，DAP96 补水反事实改善最大。
- 2022：040_33 中无水分胁迫的对照年，用于检查新增 late reserve 是否在无胁迫年份引入额外问题。

## 使用数据

- PPO 候选：`benchmark_results/040_36_sya_lowIC_ppo_late_irrigation_reserve_mask/evaluation/040_36_checkpoint_validation_summary.csv`
- PPO checkpoint：100000
- 四基线：沿用 039_02 lowIC 快照和 recorded farmer 模板路径
- 输入路径：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`

## 输出

每个年份输出一张完整五情景日过程图，包含：

1. 降雨、Tmax、Tmin
2. 土壤水分
3. WSPD
4. NSTD
5. 灌溉事件
6. 施氮事件
7. 籽粒产量和生物量
8. 统一累计奖励

同时输出：

- 五情景 daily CSV
- 五情景终值 summary CSV
- PPO 管理事件表
- 实验记录 MD

## 解释边界

- 本任务只是可视化审计，不重新训练。
- 若图中仍有不合理措施，只说明 040_36 仍需继续改进，不能现场更换 checkpoint 或新增约束。
