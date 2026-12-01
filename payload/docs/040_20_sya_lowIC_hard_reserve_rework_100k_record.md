# 040_20 SYA lowIC hard-reserve PPO 100K 返工记录

## 结论先说

- 状态：`completed_input_path_verified`。
- 本任务是 040_13 hard-reserve mask 分支的正式返工，目的不是调新参数，而是在确认输入链后，用当前 lowIC 源输入重新跑 100K。
- 训练前 source preflight 已通过。
- 训练后容器内抽查 SYA2014 checkpoint 25K/50K/75K/100K 的 rendered template 均为 `LOWIC`。
- 因此本任务不再重复 040_13 的 ORIGIN IC 错误。

## 执行前检查

preflight 命令：

```bash
python src/preflight_dssat_input_gate_000.py \
  --input-root DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual \
  --stations SYA \
  --mzx-name CNSY1201.MZX \
  --task 040_20_sya_lowIC_hard_reserve_rework_100k_source_preflight
```

结果：`passed=true`，问题数 0。

记录文件：

- `docs/040_20_sya_lowIC_hard_reserve_rework_100k_source_preflight_dssat_input_preflight_record.md`

## 训练命令

在容器 `b2fd6726c8c1` 内运行：

```bash
cd /workspace/src
source /opt/gym_dssat_pdi/bin/activate
python run_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_040_13.py \
  --timesteps 100000 \
  --checkpoint-steps 25000,50000,75000,100000 \
  --suffix lowic_rework_04020_100k
```

## 训练配置

- 算法：MaskablePPO。
- 站点：SYA。
- 训练年份：2005–2013。
- 验证年份：2014–2023。
- 训练步数：100000。
- checkpoint：25000、50000、75000、100000。
- 输入根目录：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`。
- hard-reserve mask：DAP1–30 早期灌溉累计不超过 90 mm。

## 输入路径闭合检查

容器内抽查：

```text
SYA_2014_SYA_2014_032_10_ckpt100000_eval.jinja2 LOWIC
SYA_2014_SYA_2014_032_10_ckpt25000_eval.jinja2 LOWIC
SYA_2014_SYA_2014_032_10_ckpt50000_eval.jinja2 LOWIC
SYA_2014_SYA_2014_032_10_ckpt75000_eval.jinja2 LOWIC
```

## 结果摘要

任务输出目录：

- `benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/`

关键表：

- `benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/evaluation/040_13_lowic_rework_04020_100k_validation_summary_by_station_checkpoint.csv`
- `benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04020_100k/evaluation/040_13_lowic_rework_04020_100k_checkpoint_validation_summary.csv`

按 checkpoint 汇总：

| checkpoint | 验证年数 | 平均产量 | 平均灌溉 | 平均施氮 | 平均 PFP_N | 最大水分胁迫 | 最大氮胁迫 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25000 | 10 | 7598.1084 | 135.0 | 240.0 | 31.6588 | 1.0 | 0.0170 |
| 50000 | 10 | 7598.1084 | 135.0 | 240.0 | 31.6588 | 1.0 | 0.0170 |
| 75000 | 10 | 7598.1084 | 135.0 | 240.0 | 31.6588 | 1.0 | 0.0170 |
| 100000 | 10 | 7794.6720 | 150.0 | 240.0 | 32.4778 | 1.0 | 0.0170 |

## 解释边界

- 本任务已经修正了 040_13 输入路径错误，证明当前结果确实来自 lowIC。
- 但本任务汇总表中的 `any_metric_win_four` 为空，因为当前 lowIC 四情景基线尚未接入该 040_13 wrapper 的比较表。
- 因此当前只可解释 PPO 自身的验证结果，不可直接声称相对四情景成功或失败。
- 下一步需要使用同一当前 lowIC 输入版本补齐/接入 SYA 2014–2023 四情景基线，再做五情景比较和图。
