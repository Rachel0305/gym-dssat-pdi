# 004_19 YC formal climate coverage audit: EXACT78 primary + FULL80 sensitivity

## 目标与边界

正式评估 004_05 当前 WGEN weather pool 对 YCA Observed 2014–2023 的气候支持。PRIMARY 为 training seeds 1001–1080 排除 1003、1036 的 EXACT78；SENSITIVITY 为包含 provisional 的 FULL80 candidate。held-out seeds 1081–1100 单独分析，永久不回到 training。

只读取 004_17 权威 canonical daily archive、004_18A 冻结的统计定义和 observed WTH/FileX 输入。禁止运行 WGEN、DSSAT、PPO，禁止修改 archive 和旧实验，禁止 commit/push。缺失或 hash 不一致时停止正式分析并记录。

## 冻结的指标与对齐

直接复用 `src/run_004_18A_yc_weather_summary_for_reporting.py` 的 `season_window`、`metrics`、`observed_rows` 和 `STAGES`：按 DATE 排序，从最后一个 DAP=0 到最终 DAP；阶段为 DAP 0–30、31–60、61–90、91+；湿日 `RAIN>0`，干日 `RAIN<=0`；Rx1 是 scope 内最大日雨量，Rx5 是 scope 内不跨边界的连续 5 日最大降雨总量；热日/热浪阈值为 `TMAX>32°C`，并同时报告 >30/>35°C 日数。整季和各阶段均计算 004_18A 的 17 项指标。

复合指标在 004_18A 中没有已有数值定义，因此在查看本轮结果前固定如下扩展定义：

- `hot_dry_days`: `TMAX>32°C` 且当日 `RAIN<=0` 的天数。
- 合格干段为连续至少 3 天 `RAIN<=0`；`hotspell_dry_overlap_days` 是 `TMAX>32°C` 热日中也落入合格干段的天数；`hotspell_count_overlapping_dryspell` 是与至少一个合格干段相交的连续热浪段数。
- `lowrain7_hot_days`: 当日为 `TMAX>32°C`，且当日及此前 6 天（共 7 天）的降雨合计 `<=10 mm`。窗口不跨 season 或 DAP-stage 边界，stage 内不足 7 天的前置窗口不计。
- stage-specific 复合量在 stage 子序列内重新计算，不借用 stage 外数据。

## 分类规则

每个 observed year × metric × scope，在 EXACT78 和 FULL80 分别计算经验百分位 `100 × mean(training_value <= observed_value)`、P5/P95、min/max、越界距离及 tail：outside support 优先归 `OUTSIDE_SUPPORT`；否则在 P5/P95 外为 `TAIL_BUT_INSIDE_SUPPORT`；其余为 `WELL_COVERED`。两套分类不同时综合标记 `PROVISIONAL_SENSITIVE`。

覆盖汇总以 004_18A 的 17 项指标 × 5 个 scope（整季 + 4 阶段）× 10 年，共 850 个主格子计算：0 个 min/max 越界为 `GOOD`；1–84 个为 `PARTIAL`；≥85 个（至少 10%）为 `POOR`。复合指标单列，不替换 850 格主分析。

如果任一 training branch 的某阶段 realization 没有足够日记录计算固定指标，不填零、不外推；该 realization 指标写为缺失，并将对应 observed year×metric×scope 标为 `INSUFFICIENT`。覆盖率分母使用可计算格数，同时报告850格总数、有效格数和 insufficient 格数。

Robust gap 仅指 EXACT78 与 FULL80 分类一致且可计算；扩池结论优先依据 robust evidence。gap type 规则：无 robust gap 为 `NONE`（若仍有 provisional 分类翻转则为 `PROVISIONAL_SENSITIVE`）；若同一指标在至少8/10 observed 年份 robust 越界且 held-out 也至少8年不含这些值，判为 `SYSTEMATIC_GENERATOR_GAP`；若 held-out 或同分布样本支持 training 缺少的天气尾部，判为 `RANDOM_SAMPLING_GAP`；若缺口局限于特定生育阶段/复合条件且常规随机抽样支持不足，判为 `TARGETED_TAIL_GAP`。报告给出逐项证据，统计检验仅作探索，不把“不显著”解释为分布等价。

## 执行

运行 `src/run_004_19_yc_formal_climate_coverage_audit.py`。Runner 必须先核验 100 个 canonical 文件的 manifest SHA、training/held-out 数量和 provisional 列表，再生成 CSV、PNG、JSON 和中文报告。任何 provenance gate 失败则停止，不做 WEATHER/DSSAT/PPO replay。
