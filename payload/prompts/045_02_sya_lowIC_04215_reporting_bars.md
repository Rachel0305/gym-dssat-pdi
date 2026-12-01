# 045_02 SYA lowIC 042_15 汇报补图

## 目的

本任务只为当前冻结的 SYA lowIC binary-timing MaskablePPO 候选结果补齐汇报图，不训练模型、不改奖励函数、不改 DSSAT 输入、不重新运行 DSSAT。

当前冻结候选口径：

- 站点：SYA / SY
- 输入：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 模型来源：`042_11_sya_lowIC_binary_timing_training_length_curve`
- 冻结 checkpoint：25,000 steps
- 展示口径：`042_15` 阶段性冻结结果
- 验证年份：2014–2023
- 五情景：null、recorded farmer template、DSSAT auto、official extension expert、PPO candidate

## 需要输出的两张图

### 图 1：逐年产量与水肥投入五情景柱状图

每年展示五情景的：

- 产量，单位 kg/ha
- 总灌溉量，单位 mm
- 总施氮量，单位 kg/ha

在 PPO 柱子上方标注 PPO 相对于四基线最高值的差值：

```text
Δ = PPO - max(null, recorded, dssat_auto, official_expert)
```

因此：

- 对产量：Δ > 0 表示 PPO 超过四基线最高产量；
- 对灌溉/施氮：Δ < 0 表示 PPO 比四基线最高投入更少。

注意：水肥投入量图不直接等同于优劣判断；节水节氮解释还要结合产量、WP_ET 和 PFP_N。

### 图 2：站点五情景均值 ± 标准差对比图

对 2014–2023 十个验证年份，按情景汇总：

- 产量均值 ± 标准差
- WP_ET 均值 ± 标准差
- PFP_N 均值 ± 标准差

PFP_N 遇到 N=0 或空值时不强行填 0，按已有 Summary.OUT 补齐结果中的有效值计算均值和标准差。

## 数据来源

直接读取：

```text
benchmark_results/042_12_sya_lowIC_binary_timing_25k_candidate_audit/tables/042_12_sya_lowIC_binary_timing_ckpt25k_five_scenario_metric_summary.csv
benchmark_results/042_12_sya_lowIC_binary_timing_25k_candidate_audit/tables/042_12_sya_lowIC_binary_timing_ckpt25k_metric_gaps_vs_four_max.csv
```

## 输出位置

```text
benchmark_results/045_02_sya_lowIC_04215_reporting_bars/
docs/045_02_sya_lowIC_04215_reporting_bars_record.md
```

## 停止条件

- 如果输入表不存在或不是 50 行五情景结果，停止并报告。
- 如果五情景缺项，停止并报告。
- 如果图中仍出现旧标签 `040_36` 或 `040_40`，停止并修正标签。
