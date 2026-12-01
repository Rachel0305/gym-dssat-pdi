# 040_21 SYA lowIC 四情景基线重建任务书

## 本任务回答的问题

040_20 已经在 SYA 站点、lowIC 输入条件下重新运行了自由时序 MaskablePPO，但该结果还缺少同一输入条件下的四情景基线，因此不能公平判断 PPO 相对 null、recorded farmer、official expert、DSSAT auto 的表现。

本任务只重建四情景基线，不训练 PPO/DQN，不选择 checkpoint，不修改奖励函数。

## 固定边界

- 输入源固定为：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/`
- 站点固定为：`SYA`
- 主比较年份固定为：SYA 验证年 2014–2023
- 四情景：
  - `null`
  - `recorded_farmer_template`
  - `official_extension_expert`
  - `dssat_auto`
- 静态管理表沿用 037_07 的 level-1 修正逻辑，确保多次灌溉/施肥事件真正进入 DSSAT。
- 每次运行前记录 rendered template 的 IC 来源家族，必须为 LOWIC；若出现 ORIGIN，本任务结果不能用于 lowIC 比较。

## 执行顺序

1. 先跑 2014 年 smoke：

```bash
python run_sya_lowIC_four_baseline_rebuild_040_21.py --mode smoke --year 2014
```

2. 若 smoke 的四情景全部成功，且 rendered template 全部为 LOWIC，再跑验证年全集：

```bash
python run_sya_lowIC_four_baseline_rebuild_040_21.py --mode full
```

## 成功判据

- smoke：4/4 情景成功，0 个失败，rendered template 全部 LOWIC。
- full：2014–2023 共 10 年 × 4 情景 = 40 个 DSSAT 运行全部成功；若失败，需要记录失败情景和 traceback，不得静默跳过。

## 输出

- `benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_baseline_summary.csv`
- `benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_baseline_daily.csv`
- `benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_management_event_audit.csv`
- `benchmark_results/040_21_sya_lowIC_four_baseline_rebuild/evaluation/040_21_render_check.csv`
- `docs/040_21_sya_lowIC_four_baseline_rebuild_record.md`

